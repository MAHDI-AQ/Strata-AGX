// src/agx/cuda/vulcan_sparsity_qsa_s4_agx.cu - Sub-Byte INT4 x INT4 Tensor-Core Stage-1 Coarse
// QSA Block Pre-Filter (`IMMA.8832.S4.S4`, 72 B/blk split-plane, 0 SMEM for keys, ZERO `.nc` on
// mutable buffers) + Exact Stage-2 FP32 Rescore (`STRATA_QSA_COARSE_S4=1|2`, default=0).
//
// Self-contained `-rdc=false` CUDA TU compiled into `strata_kernels` (NO `-use_fast_math`):
//   - 0 B ptxas reg-spills on both Ampere sm_86 and Ada sm_89.
//   - Split-Plane 72 B/blk (`64 B` [tid][grp] pre-transposed s4 codes + `8 B` 4x FP16 scales).
//   - Streaming loads use `ld.global.L1::evict_first.L2::cache_hint` (NO `.nc` / NO `LDG.E.CONSTANT`).
//   - 100% CUDA-Graph-capture safe (self-zeroing 10-bit histogram, pre-allocated scratch).

#include "strata/agx/vulcan_sparsity_qsa_s4.hpp"
#include "strata/agx/cuda_capture_guard.hpp"
#include "strata/agx/env.hpp"
#include "strata/core/on_device.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <vector>

namespace strata::agx::cuda {
namespace {

constexpr int   kD        = kVulcanQsaS4Dim;        // 128
constexpr int   kH        = kVulcanQsaS4Heads;      // 4
constexpr int   kR        = kVulcanQsaS4Block;      // 4
constexpr int   kHistBins = kVulcanQsaS4HistBins;   // 1024
constexpr int   kMaxCand  = kVulcanQsaS4MaxCand;    // 4096
constexpr int   kMagicI   = 0x4B400000;             // 1.5 * 2^23 (exact for |d| <= 32*7*7 = 1568)
constexpr float kMagicF   = 12582912.0f;
constexpr int   kMaxDevs  = 32;

// =================================================================================================
// Device Primitives (Zero `.nc`, Real IMMA.8832.S4.S4, 0 B ptxas reg-spills)
// =================================================================================================

__device__ __forceinline__ uint32_t s4_order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

/// Monotonic 10-bit (0..1023) non-negative score bin: 6-bit exponent [104..167] (1.2e-7..1e12)
/// + 4-bit mantissa (6.25% relative resolution -> 16x finer than raw IEEE top-10 bits).
__device__ __forceinline__ uint16_t s4_score_bin(float s) {
    if (!(s > 0.0f)) return 0u;
    const uint32_t u = __float_as_uint(s);
    const int exp = static_cast<int>((u >> 23) & 0xFFu);
    if (exp < 104) return 0u;
    if (exp > 167) return static_cast<uint16_t>(kHistBins - 1);
    return static_cast<uint16_t>(((exp - 104) << 4) | static_cast<int>((u >> 19) & 15u));
}

struct alignas(16) S4QueryMeta {
    int32_t cut_bin;
    int32_t above_cnt;
    int32_t above_pos;
    int32_t cut_pos;
    int32_t active;
    int32_t k_coarse;
    int32_t admit_all_cut;  // 1 if above_cnt + hist[cut_bin] <= kMaxCand (100% order-independent)
    int32_t pad1;
};

__device__ __forceinline__ float s4_warp_sum(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    return x;
}

__device__ __forceinline__ uint64_t s4_evict_first_policy() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
#else
    return 0ull;
#endif
}

// STRICTLY NO `.nc` / `__ldg` on mutable KV/pooled buffers (coherency law)
__device__ __forceinline__ uint4 s4_ld_ef_u4(const uint4* ptr, uint64_t policy) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 r;
    asm volatile("ld.global.L1::evict_first.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(ptr), "l"(policy));
    return r;
#else
    (void) policy;
    return *ptr;
#endif
}

__device__ __forceinline__ uint2 s4_ld_ef_u2(const uint2* ptr, uint64_t policy) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint2 r;
    asm volatile("ld.global.L1::evict_first.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;"
                 : "=r"(r.x), "=r"(r.y)
                 : "l"(ptr), "l"(policy));
    return r;
#else
    (void) policy;
    return *ptr;
#endif
}

__device__ __forceinline__ void mma_s4_m8n8k32(int32_t& d0, int32_t& d1, uint32_t a0, uint32_t b0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m8n8k32.row.col.s32.s4.s4.s32 "
        "{%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(d0), "+r"(d1)
        : "r"(a0), "r"(b0));
#else
    (void) d0; (void) d1; (void) a0; (void) b0;
#endif
}

__device__ __forceinline__ uint32_t pack8_s4_sym(float4 v0, float4 v1, float inv) {
    auto q4 = [&](float x) -> uint32_t {
        const float xf = isfinite(x) ? x : 0.0f;
        const int q = max(-7, min(7, __float2int_rn(xf * inv)));
        return static_cast<uint32_t>(q) & 0xFu;
    };
    return (q4(v0.x) << 0)  | (q4(v0.y) << 4)  | (q4(v0.z) << 8)  | (q4(v0.w) << 12) |
           (q4(v1.x) << 16) | (q4(v1.y) << 20) | (q4(v1.z) << 24) | (q4(v1.w) << 28);
}

/// Quantize a single FP32 [128] row into split-plane 72 B/blk `[tid][grp]` layout using 16 lanes
/// (4 groups x 4 tids = 16 lanes; 2 rows per warp). Zero SMEM, zero barriers, 0 B ptxas reg-spills.
__device__ __forceinline__ void quantize_row_s4_16lanes(const float* src_row,
                                                        VulcanQsaS4CodesRow* dst_codes,
                                                        VulcanQsaS4ScaleRow* dst_scales,
                                                        int sub_lane) {
    const int g   = sub_lane >> 2;  // 0..3 (K_GRP=32)
    const int tid = sub_lane & 3;   // 0..3 (8 dims per tid)
    const float4 v0 = *reinterpret_cast<const float4*>(src_row + g * 32 + tid * 8);
    const float4 v1 = *reinterpret_cast<const float4*>(src_row + g * 32 + tid * 8 + 4);
    float amax = fmaxf(fmaxf(isfinite(v0.x) ? fabsf(v0.x) : 0.f, isfinite(v0.y) ? fabsf(v0.y) : 0.f),
                       fmaxf(isfinite(v0.z) ? fabsf(v0.z) : 0.f, isfinite(v0.w) ? fabsf(v0.w) : 0.f));
    amax = fmaxf(amax, fmaxf(fmaxf(isfinite(v1.x) ? fabsf(v1.x) : 0.f, isfinite(v1.y) ? fabsf(v1.y) : 0.f),
                             fmaxf(isfinite(v1.z) ? fabsf(v1.z) : 0.f, isfinite(v1.w) ? fabsf(v1.w) : 0.f)));
    // Quad-scoped 4-lane shuffle mask (100% synccheck-clean even when half-warp lane<16 is active)
    const uint32_t qmask = 0xFu << ((threadIdx.x & 31) & ~3);
    amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 2));

    const float sc  = (amax > 1e-30f) ? (amax * (1.0f / 7.0f)) : 0.0f;
    const float inv = (amax > 1e-30f) ? (7.0f / amax) : 0.0f;
    dst_codes->words[tid][g] = pack8_s4_sym(v0, v1, inv);
    if (tid == 0) dst_scales->scales_f16[g] = __half_as_ushort(__float2half_rn(sc));
}

// =================================================================================================
// 1. Incremental Split-Plane 72 B/blk Quantizer Kernels
// =================================================================================================

__global__ void __launch_bounds__(256, 4)
vulcan_qsa_s4_quant_range_kernel(const float* pooled_fp32,
                                 VulcanQsaS4CodesRow* codes_s4,
                                 VulcanQsaS4ScaleRow* scales_f16,
                                 int64_t row_begin, int64_t row_count) {
    const int64_t local_row = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 4;
    if (local_row >= row_count) return;
    const int64_t b = row_begin + local_row;
    quantize_row_s4_16lanes(pooled_fp32 + b * kD, codes_s4 + b, scales_f16 + b, threadIdx.x & 15);
}

__global__ void __launch_bounds__(32, 4)
vulcan_qsa_s4_quant_steps_kernel(const float* pooled_fp32,
                                 VulcanQsaS4CodesRow* codes_s4,
                                 VulcanQsaS4ScaleRow* scales_f16,
                                 const int32_t* pos_dev, int pos_stride,
                                 int n_steps, int64_t max_cells, int64_t cap_rows) {
    const int lane = threadIdx.x & 31;
    for (int i = 0; i < n_steps; ++i) {
        const int pos = pos_dev[static_cast<size_t>(i) * pos_stride];
        if (pos >= 0 && pos < max_cells && (pos == 0 || (pos % kR) == (kR - 1))) {
            const int64_t b = pos / kR;
            if (b < cap_rows && lane < 16) {
                quantize_row_s4_16lanes(pooled_fp32 + b * kD, codes_s4 + b, scales_f16 + b, lane);
            }
            if (pos != 0 && (b + 1) < cap_rows && lane < 16) {
                quantize_row_s4_16lanes(pooled_fp32 + (b + 1) * kD, codes_s4 + (b + 1), scales_f16 + (b + 1), lane);
            }
        }
    }
}

struct VulcanS4QuantGroupArgs {
    const float*         pooled[32]    = {};
    VulcanQsaS4CodesRow* codes[32]     = {};
    VulcanQsaS4ScaleRow* scales[32]    = {};
    const int32_t*       pos_ptr[32]   = {};
    int                  first[32]     = {};
    int                  ntok[32]      = {};
    int                  max_cells[32] = {};
    int                  cap_rows[32]  = {};
    int                  ng            = 0;
};

__global__ void __launch_bounds__(32, 4)
vulcan_qsa_s4_quant_groups_kernel(VulcanS4QuantGroupArgs args, const int32_t* global_pos,
                                  int pos_stride) {
    const int g = static_cast<int>(blockIdx.x);
    if (g >= args.ng) return;
    const int lane = threadIdx.x & 31;
    const int32_t* pos_base = (args.pos_ptr[g] != nullptr) ? args.pos_ptr[g] : global_pos;
    const int stride = (args.pos_ptr[g] != nullptr) ? 1 : pos_stride;
    const int ntok = args.ntok[g];
    const int first = args.first[g];
    const int max_cells = args.max_cells[g];
    const int cap_rows = args.cap_rows[g];
    for (int t = 0; t < ntok; ++t) {
        const int pos = pos_base[static_cast<size_t>(first + t) * stride];
        if (pos >= 0 && pos < max_cells && (pos == 0 || (pos % kR) == (kR - 1))) {
            const int b = pos / kR;
            if (b < cap_rows && lane < 16) {
                quantize_row_s4_16lanes(args.pooled[g] + static_cast<size_t>(b) * kD,
                                        args.codes[g] + b, args.scales[g] + b, lane);
            }
            if (pos != 0 && (b + 1) < cap_rows && lane < 16) {
                quantize_row_s4_16lanes(args.pooled[g] + static_cast<size_t>(b + 1) * kD,
                                        args.codes[g] + (b + 1), args.scales[g] + (b + 1), lane);
            }
        }
    }
}

// =================================================================================================
// 2. Stage-1 Coarse Scorer (`IMMA.8832.S4.S4`, 0 SMEM for keys, 0 `.nc`, 10-bit Self-Zeroing Hist)
// =================================================================================================

__global__ void __launch_bounds__(128, 4)
vulcan_qsa_s4_score_hist_kernel(VulcanQsaS4PairDesc desc,
                                const float* q_idx,
                                const int32_t* steps,
                                int64_t max_blocks,
                                uint16_t* scratch_bin,
                                int32_t* g_hist) {
    const int pair = static_cast<int>(blockIdx.y);
    if (pair >= desc.n_pairs) return;

    const int gx  = static_cast<int>(blockIdx.x);
    const int G_x = static_cast<int>(gridDim.x);
    const int tid_cta = static_cast<int>(threadIdx.x);
    const int warp = tid_cta >> 5;
    const int lane = tid_cta & 31;
    const int gid  = lane >> 2;  // 0..7 (8 blocks per warp tile; also 8 query-head cols)
    const int tid  = lane & 3;   // 0..3 (8 dims per lane)

    const int q0 = static_cast<int>(desc.q0[pair]);
    const int q1 = static_cast<int>(desc.q1[pair]);

    const int32_t* st0 = steps + static_cast<size_t>(q0) * strata::kernels::kStepCount;
    const int nkv0   = st0[strata::kernels::kStepNKv];
    const int nbid0  = st0[strata::kernels::kStepNBid];
    const int width0 = st0[strata::kernels::kStepWidth];
    const bool active0 = (nkv0 > width0) && (nbid0 > 0);

    int nkv1 = 0, nbid1 = 0, width1 = 0;
    bool active1 = false;
    if (q1 >= 0) {
        const int32_t* st1 = steps + static_cast<size_t>(q1) * strata::kernels::kStepCount;
        nkv1 = st1[strata::kernels::kStepNKv];
        nbid1 = st1[strata::kernels::kStepNBid];
        width1 = st1[strata::kernels::kStepWidth];
        active1 = (nkv1 > width1) && (nbid1 > 0);
    }

    if (!active0 && !active1) return;
    const int top_nbid = max(active0 ? nbid0 : 0, active1 ? nbid1 : 0);
    if (top_nbid <= gx * 32) return;

    __shared__ float   s_qsc[8][4];           // 128 B
    __shared__ int32_t s_hist[2][kHistBins];  // 8,192 B

    for (int i = tid_cta; i < kHistBins; i += 128) {
        s_hist[0][i] = 0;
        if (active1) s_hist[1][i] = 0;
    }

    // Quantize 2 queries x 4 heads = 8 columns ONCE into persistent registers b_q[0..3]
    const int my_q = (gid < 4) ? (active0 ? q0 : -1) : (active1 ? q1 : -1);
    const int my_h = gid & 3;
    const float* q_row = (my_q >= 0) ? (q_idx + (static_cast<size_t>(my_q) * kH + my_h) * kD) : nullptr;
    uint32_t b_q[4] = {0u, 0u, 0u, 0u};

#pragma unroll
    for (int g = 0; g < 4; ++g) {
        float amax = 0.0f;
        float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 v1 = make_float4(0.f, 0.f, 0.f, 0.f);
        if (q_row != nullptr) {
            v0 = *reinterpret_cast<const float4*>(q_row + g * 32 + tid * 8);
            v1 = *reinterpret_cast<const float4*>(q_row + g * 32 + tid * 8 + 4);
            amax = fmaxf(fmaxf(isfinite(v0.x) ? fabsf(v0.x) : 0.f, isfinite(v0.y) ? fabsf(v0.y) : 0.f),
                         fmaxf(isfinite(v0.z) ? fabsf(v0.z) : 0.f, isfinite(v0.w) ? fabsf(v0.w) : 0.f));
            amax = fmaxf(amax, fmaxf(fmaxf(isfinite(v1.x) ? fabsf(v1.x) : 0.f, isfinite(v1.y) ? fabsf(v1.y) : 0.f),
                                     fmaxf(isfinite(v1.z) ? fabsf(v1.z) : 0.f, isfinite(v1.w) ? fabsf(v1.w) : 0.f)));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        const float qsc = (amax > 1e-30f) ? (amax * (1.0f / 7.0f)) : 0.0f;
        const float inv = (amax > 1e-30f) ? (7.0f / amax) : 0.0f;
        b_q[g] = pack8_s4_sym(v0, v1, inv);
        if (warp == 0 && tid == 0) s_qsc[gid][g] = qsc;
    }
    __syncthreads();

    const int c0_col = tid << 1;
    const int c1_col = c0_col | 1;
    const float sq0_0 = s_qsc[c0_col][0], sq0_1 = s_qsc[c0_col][1], sq0_2 = s_qsc[c0_col][2], sq0_3 = s_qsc[c0_col][3];
    const float sq1_0 = s_qsc[c1_col][0], sq1_1 = s_qsc[c1_col][1], sq1_2 = s_qsc[c1_col][2], sq1_3 = s_qsc[c1_col][3];

    const VulcanQsaS4CodesRow* const codes_base  = desc.codes_s4[pair];
    const VulcanQsaS4ScaleRow* const scales_base = desc.scales_f16[pair];
    const uint64_t l2_pol = s4_evict_first_policy();

    uint16_t* const bin_out0 = active0 ? (scratch_bin + static_cast<size_t>(q0) * max_blocks) : nullptr;
    uint16_t* const bin_out1 = active1 ? (scratch_bin + static_cast<size_t>(q1) * max_blocks) : nullptr;

    const int cta_stride = G_x * 32;
    for (int cta_b = gx * 32; cta_b < top_nbid; cta_b += cta_stride) {
        const int b_tile = cta_b + (warp << 3);
        if (b_tile >= top_nbid) break;
        const int gb = b_tile + gid;

        // ONE 100%-coalesced uint4 load per lane -> 8 blocks x 64B = 512B (4 contiguous 128B sectors), 0 SMEM.
        uint4 kv = make_uint4(0u, 0u, 0u, 0u);
        uint2 sv = make_uint2(0u, 0u);
        if (gb < top_nbid) {
            kv = s4_ld_ef_u4(reinterpret_cast<const uint4*>(&codes_base[gb].words[tid][0]), l2_pol);
            sv = s4_ld_ef_u2(reinterpret_cast<const uint2*>(&scales_base[gb]), l2_pol);
        }
        const float2 sk01 = __half22float2(*reinterpret_cast<const __half2*>(&sv.x));
        const float2 sk23 = __half22float2(*reinterpret_cast<const __half2*>(&sv.y));

        float acc0 = 0.0f, acc1 = 0.0f;
        int32_t d0 = kMagicI, d1 = kMagicI;
        mma_s4_m8n8k32(d0, d1, kv.x, b_q[0]);
        acc0 = fmaf(__int_as_float(d0) - kMagicF, sk01.x * sq0_0, acc0);
        acc1 = fmaf(__int_as_float(d1) - kMagicF, sk01.x * sq1_0, acc1);

        d0 = kMagicI; d1 = kMagicI;
        mma_s4_m8n8k32(d0, d1, kv.y, b_q[1]);
        acc0 = fmaf(__int_as_float(d0) - kMagicF, sk01.y * sq0_1, acc0);
        acc1 = fmaf(__int_as_float(d1) - kMagicF, sk01.y * sq1_1, acc1);

        d0 = kMagicI; d1 = kMagicI;
        mma_s4_m8n8k32(d0, d1, kv.z, b_q[2]);
        acc0 = fmaf(__int_as_float(d0) - kMagicF, sk23.x * sq0_2, acc0);
        acc1 = fmaf(__int_as_float(d1) - kMagicF, sk23.x * sq1_2, acc1);

        d0 = kMagicI; d1 = kMagicI;
        mma_s4_m8n8k32(d0, d1, kv.w, b_q[3]);
        acc0 = fmaf(__int_as_float(d0) - kMagicF, sk23.y * sq0_3, acc0);
        acc1 = fmaf(__int_as_float(d1) - kMagicF, sk23.y * sq1_3, acc1);

        // Single-shuffle 4-head ReLU reduction: tid==0 gets q0, tid==2 gets q1
        const float r = fmaxf(acc0, 0.0f) + fmaxf(acc1, 0.0f);
        const float sc = r + __shfl_xor_sync(0xffffffffu, r, 1);

        if (tid == 0 && bin_out0 != nullptr && gb < nbid0) {
            const uint16_t bn = s4_score_bin(sc);
            bin_out0[gb] = bn;
            atomicAdd(&s_hist[0][bn], 1);
        } else if (tid == 2 && bin_out1 != nullptr && gb < nbid1) {
            const uint16_t bn = s4_score_bin(sc);
            bin_out1[gb] = bn;
            atomicAdd(&s_hist[1][bn], 1);
        }
    }

    __syncthreads();
    if (active0) {
        int32_t* gh0 = g_hist + static_cast<size_t>(q0) * kHistBins;
        for (int i = tid_cta; i < kHistBins; i += 128) {
            const int v = s_hist[0][i];
            if (v != 0) atomicAdd(&gh0[i], v);
        }
    }
    if (active1) {
        int32_t* gh1 = g_hist + static_cast<size_t>(q1) * kHistBins;
        for (int i = tid_cta; i < kHistBins; i += 128) {
            const int v = s_hist[1][i];
            if (v != 0) atomicAdd(&gh1[i], v);
        }
    }
}

// =================================================================================================
// 3. Stage-2 Parallel 128-CTA Fused Gather + Exact FP32 Rescore & Top-K Emit (0 B ptxas reg-spills, 0 .nc)
// =================================================================================================

__device__ __forceinline__ void s4_bitonic_sort_asc_smem(int32_t* arr, int n_pow2, int tid, int n_threads) {
    // Fast warp-local bitonic sort for k <= 32 (zero __syncthreads() across the first 15 stages)
    const int lane = tid & 31;
    for (int base = (tid & ~31); base < n_pow2; base += n_threads) {
        int32_t val = arr[base + lane];
        const bool block_asc = ((base & 32) == 0);
#pragma unroll
        for (int k = 2; k <= 32; k <<= 1) {
#pragma unroll
            for (int j = k >> 1; j > 0; j >>= 1) {
                const int32_t other = __shfl_xor_sync(0xffffffffu, val, j);
                const bool dir = (k == 32) ? block_asc : (((lane & k) == 0) == block_asc);
                const bool take_lo = ((lane & j) == 0);
                const bool want_min = (dir == take_lo);
                val = want_min ? min(val, other) : max(val, other);
            }
        }
        arr[base + lane] = val;
    }
    __syncthreads();

    for (int k = 64; k <= n_pow2; k <<= 1) {
        for (int j = k >> 1; j >= 32; j >>= 1) {
            for (int i = tid; i < n_pow2; i += n_threads) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const int32_t a = arr[i];
                    const int32_t b = arr[ixj];
                    const bool asc = ((i & k) == 0);
                    if ((asc && a > b) || (!asc && a < b)) {
                        arr[i] = b;
                        arr[ixj] = a;
                    }
                }
            }
            __syncthreads();
        }
        // Final 5 stages (j = 16, 8, 4, 2, 1) stay 100% inside a single warp -> zero __syncthreads()
        for (int base = (tid & ~31); base < n_pow2; base += n_threads) {
            int32_t val = arr[base + lane];
            const bool asc = ((base & k) == 0);
#pragma unroll
            for (int j = 16; j > 0; j >>= 1) {
                const int32_t other = __shfl_xor_sync(0xffffffffu, val, j);
                const bool take_lo = ((lane & j) == 0);
                const bool want_min = (asc == take_lo);
                val = want_min ? min(val, other) : max(val, other);
            }
            arr[base + lane] = val;
        }
        __syncthreads();
    }
}

/// Parallel descending prefix scan over 256 buckets in s_hist[0..255] -> finds highest bin `d`
/// where sum_{b=d..255} s_hist[b] >= target (and `cum_above` = sum_{b=d+1..255} s_hist[b]).
__device__ __forceinline__ void s4_find_desc_cut_256(const int32_t* s_hist, int target,
                                                     int tid, int32_t* s_warp_tot,
                                                     int32_t& out_bin, int32_t& out_above) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int b = 255 - tid;  // tid=0 -> bin 255 (highest), tid=255 -> bin 0
    int v = s_hist[b];
    int inc = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int prev = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += prev;
    }
    if (lane == 31) s_warp_tot[warp] = inc;
    __syncthreads();
    if (warp == 0) {
        int wt = (lane < 8) ? s_warp_tot[lane] : 0;
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) {
            const int prev = __shfl_up_sync(0xffffffffu, wt, o);
            if (lane >= o) wt += prev;
        }
        if (lane < 8) s_warp_tot[lane] = wt;
    }
    __syncthreads();
    const int warp_base = (warp > 0) ? s_warp_tot[warp - 1] : 0;
    const int total_inc = warp_base + inc;
    const int total_exc = total_inc - v;
    if (total_exc < target && total_inc >= target) {
        out_bin = b;
        out_above = total_exc;
    } else if (tid == 255 && total_inc < target) {
        out_bin = 0;
        out_above = total_exc;
    }
}

/// Stage-2a: Parallel self-zeroing 10-bit histogram cutoff (`grid = nq`, 256 threads, ~2 us).
__global__ void __launch_bounds__(256, 4)
vulcan_qsa_s4_find_cut_kernel(const int32_t* steps, int32_t* g_hist, int k_coarse_cap,
                              S4QueryMeta* qmeta) {
    const int qi = static_cast<int>(blockIdx.x);
    const int t  = static_cast<int>(threadIdx.x);
    const int warp = t >> 5;
    const int lane = t & 31;

    int32_t* gh = g_hist + static_cast<size_t>(qi) * kHistBins;
    const int32_t* st = steps + static_cast<size_t>(qi) * strata::kernels::kStepCount;
    const int n_kv  = st[strata::kernels::kStepNKv];
    const int n_bid = st[strata::kernels::kStepNBid];
    const int width = st[strata::kernels::kStepWidth];

    // Each thread reads & self-zeroes 4 descending bins [b0, b0-1, b0-2, b0-3]
    const int b0 = (kHistBins - 1) - (t << 2);
    const int h0 = gh[b0];     gh[b0]     = 0;
    const int h1 = gh[b0 - 1]; gh[b0 - 1] = 0;
    const int h2 = gh[b0 - 2]; gh[b0 - 2] = 0;
    const int h3 = gh[b0 - 3]; gh[b0 - 3] = 0;

    const int k_coarse = min(kMaxCand, max(1024, k_coarse_cap));
    if (n_kv <= width || n_bid <= 0) {
        if (t == 0) {
            S4QueryMeta m{};
            m.k_coarse = k_coarse;
            m.active = 0;
            qmeta[qi] = m;
        }
        return;
    }
    if (n_bid <= k_coarse) {
        if (t == 0) {
            S4QueryMeta m{};
            m.k_coarse      = n_bid;
            m.active        = 1;
            m.cut_bin       = -1;
            m.above_cnt     = n_bid;
            m.above_pos     = 0;
            m.cut_pos       = n_bid;
            m.admit_all_cut = 1;
            qmeta[qi]       = m;
        }
        return;
    }

    __shared__ int32_t s_warp_tot[8];
    const int v4 = h0 + h1 + h2 + h3;
    int inc = v4;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int prev = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += prev;
    }
    if (lane == 31) s_warp_tot[warp] = inc;
    __syncthreads();
    if (warp == 0) {
        int wt = (lane < 8) ? s_warp_tot[lane] : 0;
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) {
            const int prev = __shfl_up_sync(0xffffffffu, wt, o);
            if (lane >= o) wt += prev;
        }
        if (lane < 8) s_warp_tot[lane] = wt;
    }
    __syncthreads();
    const int warp_base = (warp > 0) ? s_warp_tot[warp - 1] : 0;
    const int tot_inc = warp_base + inc;
    const int tot_exc = tot_inc - v4;
    if (tot_exc < k_coarse && tot_inc >= k_coarse) {
        int cum = tot_exc;
        int cut_bin = b0;
        int cut_cnt = h0;
        if (cum + h0 >= k_coarse)           { cut_bin = b0;     cut_cnt = h0; }
        else if (cum + h0 + h1 >= k_coarse) { cum += h0;        cut_bin = b0 - 1; cut_cnt = h1; }
        else if (cum + h0 + h1 + h2 >= k_coarse) { cum += h0 + h1; cut_bin = b0 - 2; cut_cnt = h2; }
        else                                { cum += h0 + h1 + h2; cut_bin = b0 - 3; cut_cnt = h3; }
        // Determinism law: if the entire cut_bin fits inside kMaxCand (4096), admit ALL of it so
        // the candidate set is 100% CTA-schedule-independent. Otherwise (degenerate >4096 tie),
        // admit only lowest block indices deterministically on CTA 0 warp 0.
        const bool all_fit = (cum + cut_cnt <= kMaxCand);
        S4QueryMeta m{};
        m.k_coarse      = all_fit ? (cum + cut_cnt) : kMaxCand;
        m.active        = 1;
        m.cut_bin       = cut_bin;
        m.above_cnt     = cum;
        m.above_pos     = 0;
        m.cut_pos       = cum;
        m.admit_all_cut = all_fit ? 1 : 0;
        qmeta[qi]       = m;
    } else if (t == 255 && tot_inc < k_coarse) {
        const int cum = tot_inc - h3;
        const bool all_fit = (tot_inc <= kMaxCand);
        S4QueryMeta m{};
        m.k_coarse      = all_fit ? tot_inc : kMaxCand;
        m.active        = 1;
        m.cut_bin       = 0;
        m.above_cnt     = cum;
        m.above_pos     = 0;
        m.cut_pos       = cum;
        m.admit_all_cut = all_fit ? 1 : 0;
        qmeta[qi]       = m;
    }
}

/// Stage-2b: Parallel 128-CTA Fused Candidate Gather + Exact FP32 4-Head ReLU Rescore.
/// All SMs scan uint16 bins + warp-ballot + full-warp coalesced float4 FP32 rescore in parallel (0 B SMEM).
__global__ void __launch_bounds__(256, 4)
vulcan_qsa_s4_gather_rescore_kernel(VulcanQsaS4PairDesc desc,
                                    const float* q_idx,
                                    const int32_t* steps,
                                    const uint16_t* scratch_bin,
                                    S4QueryMeta* qmeta,
                                    int64_t max_blocks,
                                    int32_t* cand_ib_all,
                                    uint32_t* cand_ok_all) {
    const int qi = static_cast<int>(blockIdx.y);
    const S4QueryMeta m = qmeta[qi];
    if (m.active == 0) return;

    const int32_t* st = steps + static_cast<size_t>(qi) * strata::kernels::kStepCount;
    const int n_bid = st[strata::kernels::kStepNBid];
    const int cut_bin = m.cut_bin;
    const int k_coarse = m.k_coarse;
    const bool admit_all_cut = (m.admit_all_cut != 0);

    const float* pooled_fp32 = nullptr;
    for (int p = 0; p < desc.n_pairs; ++p) {
        if (desc.q0[p] == qi || desc.q1[p] == qi) {
            pooled_fp32 = desc.pooled_fp32[p];
            break;
        }
    }
    if (pooled_fp32 == nullptr) return;

    const int tid_cta = static_cast<int>(threadIdx.x);
    const int warp = tid_cta >> 5;
    const int lane = tid_cta & 31;

    // Load 4-head FP32 query vector once into registers for warp-level exact FP32 dot products.
    const float* q_base = q_idx + static_cast<size_t>(qi) * kH * kD + lane * 4;
    const float4 q0 = *reinterpret_cast<const float4*>(q_base + 0 * kD);
    const float4 q1 = *reinterpret_cast<const float4*>(q_base + 1 * kD);
    const float4 q2 = *reinterpret_cast<const float4*>(q_base + 2 * kD);
    const float4 q3 = *reinterpret_cast<const float4*>(q_base + 3 * kD);

    auto score_key_fp32 = [&](const float* key_row) -> float {
        const float4 k4 = *reinterpret_cast<const float4*>(key_row + lane * 4);
        const float d0 = s4_warp_sum(k4.x * q0.x + k4.y * q0.y + k4.z * q0.z + k4.w * q0.w);
        const float d1 = s4_warp_sum(k4.x * q1.x + k4.y * q1.y + k4.z * q1.z + k4.w * q1.w);
        const float d2 = s4_warp_sum(k4.x * q2.x + k4.y * q2.y + k4.z * q2.z + k4.w * q2.w);
        const float d3 = s4_warp_sum(k4.x * q3.x + k4.y * q3.y + k4.z * q3.z + k4.w * q3.w);
        return (d0 > 0.0f ? d0 : 0.0f) + (d1 > 0.0f ? d1 : 0.0f) +
               (d2 > 0.0f ? d2 : 0.0f) + (d3 > 0.0f ? d3 : 0.0f);
    };

    const uint16_t* bin_in = scratch_bin + static_cast<size_t>(qi) * max_blocks;
    int32_t*  cand_ib = cand_ib_all + static_cast<size_t>(qi) * kMaxCand;
    uint32_t* cand_ok = cand_ok_all + static_cast<size_t>(qi) * kMaxCand;
    S4QueryMeta* qm_ptr = &qmeta[qi];

    const int global_warp = static_cast<int>(blockIdx.x) * 8 + warp;
    const int total_warps = static_cast<int>(gridDim.x) * 8;
    const int stride_b = total_warps * 32;

    for (int base_b = global_warp * 32; base_b < n_bid; base_b += stride_b) {
        const int b = base_b + lane;
        const bool in_rng = (b < n_bid);
        const int bn = in_rng ? static_cast<int>(bin_in[b]) : -2;
        const bool is_above = in_rng && (bn > cut_bin);
        const bool is_cut   = in_rng && (bn == cut_bin);

        uint32_t mask_above = __ballot_sync(0xffffffffu, is_above);
        if (mask_above != 0u) {
            const int cnt = __popc(mask_above);
            int pos = 0;
            if (lane == 0) pos = atomicAdd(&qm_ptr->above_pos, cnt);
            pos = __shfl_sync(0xffffffffu, pos, 0);
            while (mask_above != 0u) {
                const int bit = __ffs(mask_above) - 1;
                mask_above &= (mask_above - 1u);
                const int b_hit = base_b + bit;
                const float sc = score_key_fp32(pooled_fp32 + static_cast<size_t>(b_hit) * kD);
                if (lane == 0 && pos < k_coarse) {
                    cand_ib[pos] = b_hit;
                    cand_ok[pos] = s4_order_key(sc);
                }
                ++pos;
            }
        }

        if (admit_all_cut) {
            uint32_t mask_cut = __ballot_sync(0xffffffffu, is_cut);
            if (mask_cut != 0u) {
                int pos = 0;
                if (lane == 0) pos = atomicAdd(&qm_ptr->cut_pos, __popc(mask_cut));
                pos = __shfl_sync(0xffffffffu, pos, 0);
                while (mask_cut != 0u) {
                    const int bit = __ffs(mask_cut) - 1;
                    mask_cut &= (mask_cut - 1u);
                    const int b_hit = base_b + bit;
                    const float sc = score_key_fp32(pooled_fp32 + static_cast<size_t>(b_hit) * kD);
                    if (lane == 0 && pos < k_coarse) {
                        cand_ib[pos] = b_hit;
                        cand_ok[pos] = s4_order_key(sc);
                    }
                    ++pos;
                }
            }
        }
    }

    // Degenerate tie fallback (>4096 blocks inside cut_bin): CTA 0 warp 0 deterministically selects
    // the lowest block indices in strictly ascending order (0 race, 100% 8/8 Cold-Drop SHA safe).
    if (!admit_all_cut && blockIdx.x == 0 && warp == 0) {
        int pos = m.above_cnt;
        for (int base_b = 0; base_b < n_bid && pos < k_coarse; base_b += 32) {
            const int b = base_b + lane;
            const bool hit = (b < n_bid) && (static_cast<int>(bin_in[b]) == cut_bin);
            uint32_t m_cut = __ballot_sync(0xffffffffu, hit);
            while (m_cut != 0u && pos < k_coarse) {
                const int bit = __ffs(m_cut) - 1;
                m_cut &= (m_cut - 1u);
                const int b_hit = base_b + bit;
                const float sc = score_key_fp32(pooled_fp32 + static_cast<size_t>(b_hit) * kD);
                if (lane == 0) {
                    cand_ib[pos] = b_hit;
                    cand_ok[pos] = s4_order_key(sc);
                }
                ++pos;
            }
        }
        if (lane == 0) qm_ptr->cut_pos = pos;
    }
}

/// Stage-2c: Exact 4-Pass 8-bit Radix Select & Ascending Cell Emit over L2-resident candidates (~12 us).
__global__ void __launch_bounds__(256, 4)
vulcan_qsa_s4_topk_emit_kernel(VulcanQsaS4PairDesc desc,
                               const float* q_idx,
                               const int32_t* steps,
                               const S4QueryMeta* qmeta,
                               const int32_t* cand_ib_all,
                               const uint32_t* cand_ok_all,
                               int64_t cap,
                               int32_t* ids) {
    const int qi = static_cast<int>(blockIdx.x);
    const int t  = static_cast<int>(threadIdx.x);

    const int32_t* st = steps + static_cast<size_t>(qi) * strata::kernels::kStepCount;
    const int n_kv  = st[strata::kernels::kStepNKv];
    const int n_bid = st[strata::kernels::kStepNBid];
    const int width = st[strata::kernels::kStepWidth];
    int32_t* out = ids + static_cast<size_t>(qi) * cap;

    if (n_kv <= width) {
        for (int j = t; j < n_kv; j += 256) out[j] = j;
        return;
    }

    const S4QueryMeta m = qmeta[qi];
    const int n_cand = min(m.k_coarse, max(m.above_pos, m.cut_pos));
    const int w_tail = n_kv - n_bid * kR;
    const int total_cand = n_cand + ((w_tail > 0) ? 1 : 0);

    const int32_t*  cand_ib = cand_ib_all + static_cast<size_t>(qi) * kMaxCand;
    const uint32_t* cand_ok = cand_ok_all + static_cast<size_t>(qi) * kMaxCand;

    // Compact SMEM: 9,280 B (< 10 KiB -> 4+ CTAs/SM)
    __shared__ int32_t  s_hist[256];      // 1,024 B
    __shared__ int32_t  s_warp_tot[8];    //    32 B
    __shared__ int32_t  s_sel[1024];      // 4,096 B
    __shared__ int32_t  s_tie[1024];      // 4,096 B
    __shared__ uint32_t s_tail_ok;
    __shared__ int32_t  s_meta[8];        //    32 B

    // Score the single odd dead-tail block (if w_tail > 0) using warp 0
    if (w_tail > 0 && t < 32) {
        const float* dead = nullptr;
        for (int p = 0; p < desc.n_pairs; ++p) {
            if (desc.q0[p] == qi || desc.q1[p] == qi) { dead = desc.dead[p]; break; }
        }
        const int lane = t;
        const float* q_base = q_idx + static_cast<size_t>(qi) * kH * kD + lane * 4;
        const float4 q0 = *reinterpret_cast<const float4*>(q_base + 0 * kD);
        const float4 q1 = *reinterpret_cast<const float4*>(q_base + 1 * kD);
        const float4 q2 = *reinterpret_cast<const float4*>(q_base + 2 * kD);
        const float4 q3 = *reinterpret_cast<const float4*>(q_base + 3 * kD);
        const float4 k4 = *reinterpret_cast<const float4*>(dead + lane * 4);
        const float d0 = s4_warp_sum(k4.x * q0.x + k4.y * q0.y + k4.z * q0.z + k4.w * q0.w);
        const float d1 = s4_warp_sum(k4.x * q1.x + k4.y * q1.y + k4.z * q1.z + k4.w * q1.w);
        const float d2 = s4_warp_sum(k4.x * q2.x + k4.y * q2.y + k4.z * q2.z + k4.w * q2.w);
        const float d3 = s4_warp_sum(k4.x * q3.x + k4.y * q3.y + k4.z * q3.z + k4.w * q3.w);
        const float sc = (d0 > 0.0f ? d0 : 0.0f) + (d1 > 0.0f ? d1 : 0.0f) +
                         (d2 > 0.0f ? d2 : 0.0f) + (d3 > 0.0f ? d3 : 0.0f) + 1e9f;
        if (lane == 0) s_tail_ok = s4_order_key(sc);
    }
    __syncthreads();

    const uint32_t tail_ok = (w_tail > 0) ? s_tail_ok : 0u;

    // 4-pass 8-bit Radix Select with warp-aggregated __match_any_sync + parallel prefix scan.
    const int lane_t = t & 31;
    uint32_t prefix = 0u;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        s_hist[t] = 0;
        __syncthreads();
        const uint32_t hi_mask = (shift == 24) ? 0u : (0xFFFFFFFFu << (shift + 8));
        const int loop_end = (total_cand + 255) & ~255;
        for (int idx = t; idx < loop_end; idx += 256) {
            const bool valid = (idx < total_cand);
            const bool is_tail = valid && (idx == n_cand);
            const uint32_t k = valid ? (is_tail ? tail_ok : cand_ok[idx]) : 0u;
            const bool match = valid && ((k & hi_mask) == (prefix & hi_mask));
            const int dig = (match && !is_tail) ? static_cast<int>((k >> shift) & 255u) : -1;
            const uint32_t peers = __match_any_sync(0xffffffffu, dig);
            if (dig >= 0 && lane_t == (__ffs(peers) - 1)) {
                atomicAdd(&s_hist[dig], __popc(peers) * kR);
            }
            if (match && is_tail) {
                atomicAdd(&s_hist[(k >> shift) & 255u], w_tail);
            }
        }
        __syncthreads();
        s4_find_desc_cut_256(s_hist, width - above, t, s_warp_tot, s_meta[2], s_meta[3]);
        __syncthreads();
        prefix |= static_cast<uint32_t>(s_meta[2]) << shift;
        above += s_meta[3];
        __syncthreads();
    }

    const uint32_t thr = prefix;
    if (t == 0) {
        s_meta[4] = 0;
        s_meta[5] = 0;
        s_meta[6] = 0;
    }
    __syncthreads();

    const int loop_end_col = (total_cand + 255) & ~255;
    for (int idx = t; idx < loop_end_col; idx += 256) {
        const bool valid = (idx < total_cand);
        const bool is_tail = valid && (idx == n_cand);
        const uint32_t k = valid ? (is_tail ? tail_ok : cand_ok[idx]) : 0u;
        const int b = valid ? (is_tail ? n_bid : cand_ib[idx]) : 0;
        const bool gt = valid && (k > thr);
        const bool eq = valid && (k == thr);

        const uint32_t m_gt = __ballot_sync(0xffffffffu, gt);
        if (m_gt != 0u) {
            const int cnt = __popc(m_gt);
            const int w_add = cnt * kR - (__ballot_sync(0xffffffffu, gt && is_tail) ? (kR - w_tail) : 0);
            int base = 0;
            if (lane_t == 0) {
                base = atomicAdd(&s_meta[4], cnt);
                atomicAdd(&s_meta[5], w_add);
            }
            base = __shfl_sync(0xffffffffu, base, 0);
            if (gt) {
                const int pos = base + __popc(m_gt & ((1u << lane_t) - 1u));
                const int take = is_tail ? w_tail : kR;
                if (pos < 1024) s_sel[pos] = (b << 3) | take;
            }
        }
        const uint32_t m_eq = __ballot_sync(0xffffffffu, eq);
        if (m_eq != 0u) {
            const int cnt = __popc(m_eq);
            int base = 0;
            if (lane_t == 0) base = atomicAdd(&s_meta[6], cnt);
            base = __shfl_sync(0xffffffffu, base, 0);
            if (eq) {
                const int pos = base + __popc(m_eq & ((1u << lane_t) - 1u));
                if (pos < 1024) s_tie[pos] = b;
            }
        }
    }
    __syncthreads();

    int n_sel = min(s_meta[4], 1024);
    int cells_sel = s_meta[5];
    const int n_tie_raw = s_meta[6];
    __syncthreads();  // Prevent WAR hazard if n_tie_raw == 1 skips bitonic sort before t==0 writes s_meta[4]

    if (cells_sel < width && n_tie_raw > 0) {
        if (n_tie_raw <= 1024) {
            if (n_tie_raw > 1) {
                for (int i = n_tie_raw + t; i < 1024; i += 256) s_tie[i] = 0x7FFFFFFF;
                __syncthreads();
                s4_bitonic_sort_asc_smem(s_tie, 1024, t, 256);
            }
            if (t == 0) {
                for (int i = 0; i < n_tie_raw && cells_sel < width && n_sel < 1024; ++i) {
                    const int b = s_tie[i];
                    const int avail = (b < n_bid) ? kR : w_tail;
                    const int take = min(avail, width - cells_sel);
                    if (take > 0) {
                        s_sel[n_sel++] = (b << 3) | take;
                        cells_sel += take;
                    }
                }
                s_meta[4] = n_sel;
            }
            __syncthreads();
            n_sel = s_meta[4];
        } else {
            // Degenerate >1024-way tie at `thr`: exact ascending 4-pass 8-bit radix select on
            // inverted block ID `~b` (guaranteed exact lowest block IDs with ZERO arrival-order truncation).
            const int need_cells = width - cells_sel;
            uint32_t inv_pfx = 0u;
            int inv_above = 0;
            for (int shift = 24; shift >= 0; shift -= 8) {
                s_hist[t] = 0;
                __syncthreads();
                const uint32_t hi_mask = (shift == 24) ? 0u : (0xFFFFFFFFu << (shift + 8));
                for (int idx = t; idx < loop_end_col; idx += 256) {
                    const bool valid = (idx < total_cand);
                    const bool is_tail = valid && (idx == n_cand);
                    const uint32_t k = valid ? (is_tail ? tail_ok : cand_ok[idx]) : 0u;
                    const int b = valid ? (is_tail ? n_bid : cand_ib[idx]) : 0;
                    const uint32_t inv_b = ~static_cast<uint32_t>(b);
                    const bool match = valid && (k == thr) && ((inv_b & hi_mask) == (inv_pfx & hi_mask));
                    const int dig = (match && !is_tail) ? static_cast<int>((inv_b >> shift) & 255u) : -1;
                    const uint32_t peers = __match_any_sync(0xffffffffu, dig);
                    if (dig >= 0 && lane_t == (__ffs(peers) - 1)) {
                        atomicAdd(&s_hist[dig], __popc(peers) * kR);
                    }
                    if (match && is_tail) {
                        atomicAdd(&s_hist[(inv_b >> shift) & 255u], w_tail);
                    }
                }
                __syncthreads();
                s4_find_desc_cut_256(s_hist, need_cells - inv_above, t, s_warp_tot, s_meta[2], s_meta[3]);
                __syncthreads();
                inv_pfx |= static_cast<uint32_t>(s_meta[2]) << shift;
                inv_above += s_meta[3];
                __syncthreads();
            }
            const int b_thr = static_cast<int>(~inv_pfx);
            if (t == 0) s_meta[6] = 0;
            __syncthreads();
            for (int idx = t; idx < loop_end_col; idx += 256) {
                const bool valid = (idx < total_cand);
                const bool is_tail = valid && (idx == n_cand);
                const uint32_t k = valid ? (is_tail ? tail_ok : cand_ok[idx]) : 0u;
                const int b = valid ? (is_tail ? n_bid : cand_ib[idx]) : 0;
                const bool take = valid && (k == thr) && (b <= b_thr);
                const uint32_t m_tk = __ballot_sync(0xffffffffu, take);
                if (m_tk != 0u) {
                    int base = 0;
                    if (lane_t == 0) base = atomicAdd(&s_meta[6], __popc(m_tk));
                    base = __shfl_sync(0xffffffffu, base, 0);
                    if (take) {
                        const int pos = base + __popc(m_tk & ((1u << lane_t) - 1u));
                        if (pos < 1024) s_tie[pos] = b;
                    }
                }
            }
            __syncthreads();
            const int n_tk = min(s_meta[6], 1024);
            if (n_tk > 1) {
                for (int i = n_tk + t; i < 1024; i += 256) s_tie[i] = 0x7FFFFFFF;
                __syncthreads();
                s4_bitonic_sort_asc_smem(s_tie, 1024, t, 256);
            }
            if (t == 0) {
                for (int i = 0; i < n_tk && cells_sel < width && n_sel < 1024; ++i) {
                    const int b = s_tie[i];
                    const int avail = (b < n_bid) ? kR : w_tail;
                    const int take = min(avail, width - cells_sel);
                    if (take > 0) {
                        s_sel[n_sel++] = (b << 3) | take;
                        cells_sel += take;
                    }
                }
                s_meta[4] = n_sel;
            }
            __syncthreads();
            n_sel = s_meta[4];
        }
    }

    for (int i = n_sel + t; i < 1024; i += 256) s_sel[i] = 0x7FFFFFFF;
    __syncthreads();
    s4_bitonic_sort_asc_smem(s_sel, 1024, t, 256);

    if (t == 0) {
        int off = 0;
        for (int i = 0; i < n_sel; ++i) {
            s_tie[i] = off;
            off += (s_sel[i] & 7);
        }
    }
    __syncthreads();
    for (int i = t; i < n_sel; i += 256) {
        const int packed  = s_sel[i];
        const int b       = packed >> 3;
        const int take    = packed & 7;
        const int off     = s_tie[i];
        const int base_id = b * kR;
        for (int c = 0; c < take; ++c) {
            if (off + c < width) out[off + c] = base_id + c;
        }
    }
}

// =================================================================================================
// 4. Thread-Safe 72 B/blk Split-Plane Shadow Registry & Per-Device Scratch
// =================================================================================================

struct S4ShadowEntry {
    const float*         pooled_ptr = nullptr;
    VulcanQsaS4CodesRow* codes_s4   = nullptr;
    VulcanQsaS4ScaleRow* scales_f16 = nullptr;
    int64_t              cap_rows   = 0;
    int                  device     = 0;
};

struct S4DevScratch {
    uint16_t*    scratch_bin = nullptr;  // [nq_cap * blocks_cap] (2 B/blk -> half DRAM)
    int32_t*     g_hist      = nullptr;  // [nq_cap * 1024] self-zeroing
    S4QueryMeta* qmeta       = nullptr;  // [nq_cap]
    int32_t*     cand_ib     = nullptr;  // [nq_cap * kMaxCand]
    uint32_t*    cand_ok     = nullptr;  // [nq_cap * kMaxCand]
    int64_t      nq_cap      = 0;
    int64_t      blocks_cap  = 0;
};

struct S4Registry {
    std::mutex mu;
    std::vector<S4ShadowEntry> entries;
    S4DevScratch dev[kMaxDevs]{};
    int cc[kMaxDevs]{};
};

S4Registry& s4_reg() noexcept {
    static S4Registry r;
    return r;
}

inline bool s4_ptr_aligned16(const void* p) noexcept {
    return p != nullptr && (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

bool s4_stream_is_capturing(cudaStream_t st) noexcept {
    if (st == nullptr) return false;
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &cap_st) == cudaSuccess) {
        return cap_st != cudaStreamCaptureStatusNone;
    }
    (void) cudaGetLastError();
    return false;
}

int s4_device_cc(int dev) noexcept {
    if (dev < 0 || dev >= kMaxDevs) return 0;
    auto& r = s4_reg();
    std::lock_guard<std::mutex> lk(r.mu);
    if (r.cc[dev] != 0) return r.cc[dev];
    int maj = 0, min = 0;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
        r.cc[dev] = maj * 10 + min;
    } else {
        (void) cudaGetLastError();
    }
    return r.cc[dev];
}

bool s4_ensure_scratch_locked(int dev, int64_t nq_need, int64_t blocks_need, bool capturing,
                              S4DevScratch& out) noexcept {
    if (dev < 0 || dev >= kMaxDevs || nq_need <= 0 || blocks_need <= 0) return false;
    auto& ds = s4_reg().dev[dev];
    if (ds.scratch_bin != nullptr && ds.g_hist != nullptr && ds.qmeta != nullptr &&
        ds.cand_ib != nullptr && ds.cand_ok != nullptr &&
        ds.nq_cap >= nq_need && ds.blocks_cap >= blocks_need) {
        out = ds;
        return true;
    }
    if (capturing) return false;
    const strata::core::OnDevice on(dev);
    const int64_t alloc_nq  = std::max<int64_t>(std::max<int64_t>(nq_need, ds.nq_cap), 32);
    const int64_t alloc_blk = std::max<int64_t>(blocks_need, ds.blocks_cap);
    uint16_t*    new_bin  = nullptr;
    int32_t*     new_hist = nullptr;
    S4QueryMeta* new_meta = nullptr;
    int32_t*     new_cib  = nullptr;
    uint32_t*    new_cok  = nullptr;
    const size_t bin_bytes  = static_cast<size_t>(alloc_nq) * static_cast<size_t>(alloc_blk) * sizeof(uint16_t);
    const size_t hist_bytes = static_cast<size_t>(alloc_nq) * static_cast<size_t>(kHistBins) * sizeof(int32_t);
    const size_t meta_bytes = static_cast<size_t>(alloc_nq) * sizeof(S4QueryMeta);
    const size_t cand_bytes = static_cast<size_t>(alloc_nq) * static_cast<size_t>(kMaxCand) * sizeof(int32_t);
    if (cudaMalloc(&new_bin, bin_bytes) != cudaSuccess ||
        cudaMalloc(&new_hist, hist_bytes) != cudaSuccess ||
        cudaMemset(new_hist, 0, hist_bytes) != cudaSuccess ||
        cudaStreamSynchronize(nullptr) != cudaSuccess ||
        cudaMalloc(&new_meta, meta_bytes) != cudaSuccess ||
        cudaMalloc(&new_cib, cand_bytes) != cudaSuccess ||
        cudaMalloc(&new_cok, cand_bytes) != cudaSuccess) {
        if (new_bin)  (void) cudaFree(new_bin);
        if (new_hist) (void) cudaFree(new_hist);
        if (new_meta) (void) cudaFree(new_meta);
        if (new_cib)  (void) cudaFree(new_cib);
        if (new_cok)  (void) cudaFree(new_cok);
        (void) cudaGetLastError();
        return false;
    }
    if (ds.scratch_bin || ds.g_hist || ds.qmeta || ds.cand_ib || ds.cand_ok) {
        (void) cudaDeviceSynchronize();
        if (ds.scratch_bin) (void) cudaFree(ds.scratch_bin);
        if (ds.g_hist)      (void) cudaFree(ds.g_hist);
        if (ds.qmeta)       (void) cudaFree(ds.qmeta);
        if (ds.cand_ib)     (void) cudaFree(ds.cand_ib);
        if (ds.cand_ok)     (void) cudaFree(ds.cand_ok);
        (void) cudaGetLastError();
    }
    ds.scratch_bin = new_bin;
    ds.g_hist      = new_hist;
    ds.qmeta       = new_meta;
    ds.cand_ib     = new_cib;
    ds.cand_ok     = new_cok;
    ds.nq_cap      = alloc_nq;
    ds.blocks_cap  = alloc_blk;
    out = ds;
    return true;
}

bool s4_lookup_or_create_shadow(const float* pooled, int64_t cap_rows, int dev, bool capturing,
                                S4ShadowEntry& out, bool& created) noexcept {
    created = false;
    if (!s4_ptr_aligned16(pooled) || cap_rows <= 0) return false;
    auto& r = s4_reg();
    std::lock_guard<std::mutex> lk(r.mu);
    for (const auto& e : r.entries) {
        if (e.pooled_ptr == pooled && e.device == dev && e.cap_rows >= cap_rows) {
            out = e;
            return true;
        }
    }
    if (capturing) return false;
    const strata::core::OnDevice on(dev);
    VulcanQsaS4CodesRow* codes = nullptr;
    VulcanQsaS4ScaleRow* scales = nullptr;
    if (cudaMalloc(&codes, static_cast<size_t>(cap_rows) * sizeof(VulcanQsaS4CodesRow)) != cudaSuccess ||
        cudaMalloc(&scales, static_cast<size_t>(cap_rows) * sizeof(VulcanQsaS4ScaleRow)) != cudaSuccess) {
        if (codes)  (void) cudaFree(codes);
        if (scales) (void) cudaFree(scales);
        (void) cudaGetLastError();
        return false;
    }
    S4ShadowEntry ne{};
    ne.pooled_ptr = pooled;
    ne.codes_s4   = codes;
    ne.scales_f16 = scales;
    ne.cap_rows   = cap_rows;
    ne.device     = dev;
    r.entries.push_back(ne);
    out = ne;
    created = true;
    return true;
}

bool s4_lookup_shadow(const float* pooled, int dev, S4ShadowEntry& out) noexcept {
    if (pooled == nullptr) return false;
    auto& r = s4_reg();
    std::lock_guard<std::mutex> lk(r.mu);
    for (const auto& e : r.entries) {
        if (e.pooled_ptr == pooled && e.device == dev) {
            out = e;
            return true;
        }
    }
    return false;
}

int s4_choose_gx(int64_t max_blocks, int n_pairs) noexcept {
    int gx = (n_pairs <= 1) ? 256 : ((n_pairs <= 2) ? 128 : ((n_pairs <= 4) ? 64 : ((n_pairs <= 8) ? 32 : 16)));
    const int max_useful = static_cast<int>(std::max<int64_t>(1, (max_blocks + 31) / 32));
    return std::max(1, std::min(gx, max_useful));
}

bool s4_launch_select(const VulcanQsaS4PairDesc& desc, const float* q_idx, const int32_t* steps,
                      int64_t nq, int64_t max_blocks, int64_t cap, int oversample,
                      int32_t* ids, int dev, bool capturing, cudaStream_t st) noexcept {
    if (desc.n_pairs <= 0 || nq <= 0 || nq > kQsaTcMaxQueries || max_blocks <= 0) return false;
    S4DevScratch ds{};
    {
        std::lock_guard<std::mutex> lk(s4_reg().mu);
        if (!s4_ensure_scratch_locked(dev, nq, max_blocks, capturing, ds)) return false;
    }
    const int G_x = s4_choose_gx(max_blocks, desc.n_pairs);
    const dim3 grid1(static_cast<unsigned>(G_x), static_cast<unsigned>(desc.n_pairs));
    vulcan_qsa_s4_score_hist_kernel<<<grid1, 128, 0, st>>>(
        desc, q_idx, steps, max_blocks, ds.scratch_bin, ds.g_hist);
    if (cudaGetLastError() != cudaSuccess) return false;

    const int k_coarse = std::clamp(oversample * kVulcanQsaS4BaseTopBlks, 1024, kMaxCand);
    vulcan_qsa_s4_find_cut_kernel<<<static_cast<unsigned>(nq), 256, 0, st>>>(
        steps, ds.g_hist, k_coarse, ds.qmeta);
    if (cudaGetLastError() != cudaSuccess) return false;

    const int g_rescore = std::max(1, std::min(32, static_cast<int>(128 / std::max<int64_t>(1, nq))));
    const dim3 grid2(static_cast<unsigned>(g_rescore), static_cast<unsigned>(nq));
    vulcan_qsa_s4_gather_rescore_kernel<<<grid2, 256, 0, st>>>(
        desc, q_idx, steps, ds.scratch_bin, ds.qmeta, max_blocks, ds.cand_ib, ds.cand_ok);
    if (cudaGetLastError() != cudaSuccess) return false;

    vulcan_qsa_s4_topk_emit_kernel<<<static_cast<unsigned>(nq), 256, 0, st>>>(
        desc, q_idx, steps, ds.qmeta, ds.cand_ib, ds.cand_ok, cap, ids);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace

int vulcan_qsa_s4_mode() noexcept { return env().vulcan_qsa_coarse_s4; }
// Fail-closed whenever Zero-Shadow owns b.pooled in-place at 144 B/blk (prevents 512 B/blk OOB).
bool vulcan_qsa_s4_enabled() noexcept {
    const auto& e = env();
    return e.vulcan_qsa_coarse_s4 > 0 && e.qsa_indexer_tc_zeroshadow == 0;
}
int vulcan_qsa_s4_oversample() noexcept { return env().vulcan_qsa_coarse_s4_oversample; }

bool vulcan_qsa_s4_prepare_scratch(int device, int64_t nq_cap, int64_t max_blocks) noexcept {
    if (!vulcan_qsa_s4_enabled() || s4_device_cc(device) < 80) return false;
    S4DevScratch ds{};
    std::lock_guard<std::mutex> lk(s4_reg().mu);
    const bool ok = s4_ensure_scratch_locked(device, nq_cap, max_blocks, /*capturing=*/false, ds);
    if (ok) {
        static std::atomic<bool> s_logged_qsa_s4{false};
        if (!s_logged_qsa_s4.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr, "[strata-agx] qsa_coarse_s4: active (dev=%d)\n", device);
        }
    }
    return ok;
}

void vulcan_qsa_s4_release_device(int device) noexcept {
    if (device < 0 || device >= kMaxDevs) return;
    auto& r = s4_reg();
    std::lock_guard<std::mutex> lk(r.mu);
    const strata::core::OnDevice on(device);
    for (auto it = r.entries.begin(); it != r.entries.end(); ) {
        if (it->device == device) {
            if (it->codes_s4)   (void) cudaFree(it->codes_s4);
            if (it->scales_f16) (void) cudaFree(it->scales_f16);
            it = r.entries.erase(it);
        } else {
            ++it;
        }
    }
    auto& ds = r.dev[device];
    if (ds.scratch_bin) (void) cudaFree(ds.scratch_bin);
    if (ds.g_hist)      (void) cudaFree(ds.g_hist);
    if (ds.qmeta)       (void) cudaFree(ds.qmeta);
    if (ds.cand_ib)     (void) cudaFree(ds.cand_ib);
    if (ds.cand_ok)     (void) cudaFree(ds.cand_ok);
    ds = S4DevScratch{};
    (void) cudaGetLastError();
}

void vulcan_qsa_s4_release_pooled(const float* pooled) noexcept {
    if (pooled == nullptr) return;
    auto& r = s4_reg();
    std::lock_guard<std::mutex> lk(r.mu);
    for (auto it = r.entries.begin(); it != r.entries.end(); ) {
        if (it->pooled_ptr == pooled) {
            const strata::core::OnDevice on(it->device);
            if (it->codes_s4)   (void) cudaFree(it->codes_s4);
            if (it->scales_f16) (void) cudaFree(it->scales_f16);
            it = r.entries.erase(it);
        } else {
            ++it;
        }
    }
    (void) cudaGetLastError();
}

bool vulcan_qsa_s4_quantize_range(const float* d_pooled_fp32, VulcanQsaS4CodesRow* d_codes,
                                  VulcanQsaS4ScaleRow* d_scales, int64_t row_begin, int64_t row_count,
                                  void* stream) noexcept {
    if (d_pooled_fp32 == nullptr || d_codes == nullptr || d_scales == nullptr || row_count <= 0) return false;
    const unsigned blocks = static_cast<unsigned>((row_count * 16 + 255) / 256);
    vulcan_qsa_s4_quant_range_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        d_pooled_fp32, d_codes, d_scales, row_begin, row_count);
    return cudaGetLastError() == cudaSuccess;
}

void vulcan_qsa_s4_on_zero_pooled(const float* pooled, void* stream) noexcept {
    if (!vulcan_qsa_s4_enabled() || pooled == nullptr) return;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return; }
    S4ShadowEntry sh{};
    if (!s4_lookup_shadow(pooled, dev, sh)) return;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    (void) cudaMemsetAsync(sh.codes_s4, 0, static_cast<size_t>(sh.cap_rows) * sizeof(VulcanQsaS4CodesRow), st);
    (void) cudaMemsetAsync(sh.scales_f16, 0, static_cast<size_t>(sh.cap_rows) * sizeof(VulcanQsaS4ScaleRow), st);
    (void) cudaGetLastError();
}

void vulcan_qsa_s4_on_resync_pooled(const float* pooled, int64_t row_begin, int64_t row_count,
                                    void* stream, bool sync_stream) noexcept {
    if (!vulcan_qsa_s4_enabled() || pooled == nullptr || row_count <= 0) return;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return; }
    S4ShadowEntry sh{};
    if (!s4_lookup_shadow(pooled, dev, sh)) return;
    const int64_t count = std::min(row_count, sh.cap_rows - row_begin);
    if (count <= 0) return;
    (void) vulcan_qsa_s4_quantize_range(pooled, sh.codes_s4, sh.scales_f16, row_begin, count, stream);
    if (sync_stream) (void) cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
}

void vulcan_qsa_s4_on_append_steps(const int32_t* relative_pos_device, int pos_stride, int n_steps,
                                   const strata::kernels::QsaIndexerBuffers& b, int64_t max_cells,
                                   void* stream) noexcept {
    if (!vulcan_qsa_s4_enabled() || !s4_ptr_aligned16(b.pooled) || b.page_table != nullptr ||
        n_steps <= 0 || stream == nullptr) return;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || s4_device_cc(dev) < 80) { (void) cudaGetLastError(); return; }
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const bool capturing = s4_stream_is_capturing(st);
    S4ShadowEntry sh{};
    bool created = false;
    if (!s4_lookup_or_create_shadow(b.pooled, max_cells / kR + 1, dev, capturing, sh, created)) return;
    if (created && !capturing) {
        (void) vulcan_qsa_s4_quantize_range(b.pooled, sh.codes_s4, sh.scales_f16, 0, sh.cap_rows, stream);
        return;
    }
    vulcan_qsa_s4_quant_steps_kernel<<<1, 32, 0, st>>>(
        b.pooled, sh.codes_s4, sh.scales_f16, relative_pos_device, pos_stride, n_steps, max_cells, sh.cap_rows);
    (void) cudaGetLastError();
}

void vulcan_qsa_s4_on_append_batch(int64_t n, int64_t p0,
                                   const strata::kernels::QsaIndexerBuffers& b, int64_t max_cells,
                                   void* stream) noexcept {
    if (!vulcan_qsa_s4_enabled() || !s4_ptr_aligned16(b.pooled) || b.page_table != nullptr ||
        n <= 0 || stream == nullptr) return;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || s4_device_cc(dev) < 80) { (void) cudaGetLastError(); return; }
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const bool capturing = s4_stream_is_capturing(st);
    S4ShadowEntry sh{};
    bool created = false;
    if (!s4_lookup_or_create_shadow(b.pooled, max_cells / kR + 1, dev, capturing, sh, created)) return;
    if (created && !capturing) {
        (void) vulcan_qsa_s4_quantize_range(b.pooled, sh.codes_s4, sh.scales_f16, 0, sh.cap_rows, stream);
        return;
    }
    if (p0 == 0) (void) vulcan_qsa_s4_quantize_range(b.pooled, sh.codes_s4, sh.scales_f16, 0, 1, stream);
    const int64_t first = (p0 <= kR - 1) ? 0 : (p0 - (kR - 1) + kR - 1) / kR;
    const int64_t hi    = (p0 + n - 1 >= kR - 1) ? (p0 + n - 1 - (kR - 1)) / kR : -1;
    if (hi >= first) {
        const int64_t count = std::min(hi - first + 1, sh.cap_rows - first);
        if (count > 0) (void) vulcan_qsa_s4_quantize_range(b.pooled, sh.codes_s4, sh.scales_f16, first, count, stream);
    }
}

void vulcan_qsa_s4_on_append_groups(const int32_t* pos, int pos_stride,
                                    const strata::kernels::QsaIndexerAppendGroups& groups,
                                    void* stream) noexcept {
    if (!vulcan_qsa_s4_enabled() || groups.ng <= 0 || stream == nullptr) return;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || s4_device_cc(dev) < 80) { (void) cudaGetLastError(); return; }
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const bool capturing = s4_stream_is_capturing(st);
    VulcanS4QuantGroupArgs qargs{};
    for (int i = 0; i < groups.ng && qargs.ng < 32; ++i) {
        const auto& g = groups.group[i];
        if (!s4_ptr_aligned16(g.buffers.pooled) || g.buffers.page_table != nullptr) continue;
        S4ShadowEntry sh{};
        bool created = false;
        if (!s4_lookup_or_create_shadow(g.buffers.pooled, g.max_cells / kR + 1, dev, capturing, sh, created)) continue;
        if (created && !capturing) {
            (void) vulcan_qsa_s4_quantize_range(g.buffers.pooled, sh.codes_s4, sh.scales_f16, 0, sh.cap_rows, stream);
            continue;
        }
        const int k = qargs.ng++;
        qargs.pooled[k]    = g.buffers.pooled;
        qargs.codes[k]     = sh.codes_s4;
        qargs.scales[k]    = sh.scales_f16;
        qargs.pos_ptr[k]   = g.pos_ptr;
        qargs.first[k]     = g.first;
        qargs.ntok[k]      = g.ntok;
        qargs.max_cells[k] = static_cast<int>(g.max_cells);
        qargs.cap_rows[k]  = static_cast<int>(sh.cap_rows);
    }
    if (qargs.ng <= 0) return;
    vulcan_qsa_s4_quant_groups_kernel<<<static_cast<unsigned>(qargs.ng), 32, 0, st>>>(qargs, pos, pos_stride);
    (void) cudaGetLastError();
}

void vulcan_qsa_s4_on_commit_groups(const strata::kernels::QsaIndexerCommitGroups& groups,
                                    void* stream) noexcept {
    if (!vulcan_qsa_s4_enabled() || groups.ng <= 0 || stream == nullptr) return;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || s4_device_cc(dev) < 80) { (void) cudaGetLastError(); return; }
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const bool capturing = s4_stream_is_capturing(st);
    VulcanS4QuantGroupArgs qargs{};
    for (int i = 0; i < groups.ng && qargs.ng < 32; ++i) {
        const auto& g = groups.group[i];
        if (!s4_ptr_aligned16(g.buffers.pooled) || g.buffers.page_table != nullptr) continue;
        S4ShadowEntry sh{};
        bool created = false;
        if (!s4_lookup_or_create_shadow(g.buffers.pooled, static_cast<int64_t>(g.max_cells) / kR + 1, dev, capturing, sh, created)) continue;
        if (created && !capturing) {
            (void) vulcan_qsa_s4_quantize_range(g.buffers.pooled, sh.codes_s4, sh.scales_f16, 0, sh.cap_rows, stream);
            continue;
        }
        const int k = qargs.ng++;
        qargs.pooled[k]    = g.buffers.pooled;
        qargs.codes[k]     = sh.codes_s4;
        qargs.scales[k]    = sh.scales_f16;
        qargs.pos_ptr[k]   = g.pos;
        qargs.first[k]     = 0;
        qargs.ntok[k]      = g.ntok;
        qargs.max_cells[k] = g.max_cells;
        qargs.cap_rows[k]  = static_cast<int>(sh.cap_rows);
    }
    if (qargs.ng <= 0) return;
    vulcan_qsa_s4_quant_groups_kernel<<<static_cast<unsigned>(qargs.ng), 32, 0, st>>>(qargs, nullptr, 1);
    (void) cudaGetLastError();
}

void vulcan_qsa_s4_on_append_layers(const int32_t* relative_pos_device, int pos_stride, int n_steps,
                                    const strata::kernels::QsaIndexerLayers& layers, int n_layers,
                                    int64_t max_cells, void* stream) noexcept {
    if (!vulcan_qsa_s4_enabled() || n_layers <= 0 || n_steps <= 0 || stream == nullptr) return;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || s4_device_cc(dev) < 80) { (void) cudaGetLastError(); return; }
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const bool capturing = s4_stream_is_capturing(st);
    VulcanS4QuantGroupArgs qargs{};
    for (int i = 0; i < n_layers && qargs.ng < 32; ++i) {
        if (!s4_ptr_aligned16(layers.pooled[i]) || layers.page_table[i] != nullptr) continue;
        S4ShadowEntry sh{};
        bool created = false;
        if (!s4_lookup_or_create_shadow(layers.pooled[i], max_cells / kR + 1, dev, capturing, sh, created)) continue;
        if (created && !capturing) {
            (void) vulcan_qsa_s4_quantize_range(layers.pooled[i], sh.codes_s4, sh.scales_f16, 0, sh.cap_rows, stream);
            continue;
        }
        const int k = qargs.ng++;
        qargs.pooled[k]    = layers.pooled[i];
        qargs.codes[k]     = sh.codes_s4;
        qargs.scales[k]    = sh.scales_f16;
        qargs.pos_ptr[k]   = nullptr;
        qargs.first[k]     = 0;
        qargs.ntok[k]      = n_steps;
        qargs.max_cells[k] = static_cast<int>(max_cells);
        qargs.cap_rows[k]  = static_cast<int>(sh.cap_rows);
    }
    if (qargs.ng <= 0) return;
    vulcan_qsa_s4_quant_groups_kernel<<<static_cast<unsigned>(qargs.ng), 32, 0, st>>>(
        qargs, relative_pos_device, pos_stride);
    (void) cudaGetLastError();
}

bool vulcan_qsa_s4_select_direct(const float* d_pooled_fp32, const VulcanQsaS4CodesRow* d_codes,
                                 const VulcanQsaS4ScaleRow* d_scales, const float* d_dead,
                                 const float* d_q_idx, const int32_t* d_steps,
                                 int64_t nq, int64_t max_blocks, int64_t cap,
                                 int oversample, int32_t* d_ids, void* stream) noexcept {
    if (d_pooled_fp32 == nullptr || d_codes == nullptr || d_scales == nullptr ||
        d_dead == nullptr || d_q_idx == nullptr || d_steps == nullptr || d_ids == nullptr ||
        nq <= 0 || nq > kQsaTcMaxQueries || max_blocks <= 0 ||
        cap <= 0 || cap > kVulcanQsaS4MaxSafeTopK) {
        return false;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || s4_device_cc(dev) < 80) {
        (void) cudaGetLastError();
        return false;
    }
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const bool capturing = s4_stream_is_capturing(st);
    VulcanQsaS4PairDesc desc{};
    for (int64_t q = 0; q < nq; q += 2) {
        const int p = desc.n_pairs++;
        desc.pooled_fp32[p] = d_pooled_fp32;
        desc.codes_s4[p]    = d_codes;
        desc.scales_f16[p]  = d_scales;
        desc.dead[p]        = d_dead;
        desc.q0[p]          = static_cast<int16_t>(q);
        desc.q1[p]          = (q + 1 < nq) ? static_cast<int16_t>(q + 1) : -1;
    }
    return s4_launch_select(desc, d_q_idx, d_steps, nq, max_blocks, cap, oversample,
                            d_ids, dev, capturing, st);
}

bool try_vulcan_qsa_s4_select_single(const float* pooled, const float* dead, const float* q_idx,
                                     const int32_t* steps, int64_t nq, int64_t max_blocks,
                                     int64_t cap, const strata::kernels::QsaShapes& s,
                                     int32_t* ids, void* stream) noexcept {
    if (!vulcan_qsa_s4_enabled() || s.idx_dim != kD || s.idx_n_head != kH || s.idx_block != kR ||
        !vulcan_qsa_s4_width_supported(s.idx_top_k, cap) ||
        nq <= 0 || nq > kQsaTcMaxQueries || max_blocks <= 0 || !s4_ptr_aligned16(pooled)) {
        return false;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || s4_device_cc(dev) < 80) { (void) cudaGetLastError(); return false; }
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const bool capturing = s4_stream_is_capturing(st);
    S4ShadowEntry sh{};
    bool created = false;
    if (!s4_lookup_or_create_shadow(pooled, max_blocks, dev, capturing, sh, created)) return false;
    if (created && !capturing) {
        (void) vulcan_qsa_s4_quantize_range(pooled, sh.codes_s4, sh.scales_f16, 0, sh.cap_rows, stream);
    }
    VulcanQsaS4PairDesc desc{};
    for (int64_t q = 0; q < nq; q += 2) {
        const int p = desc.n_pairs++;
        desc.pooled_fp32[p] = pooled;
        desc.codes_s4[p]    = sh.codes_s4;
        desc.scales_f16[p]  = sh.scales_f16;
        desc.dead[p]        = dead;
        desc.q0[p]          = static_cast<int16_t>(q);
        desc.q1[p]          = (q + 1 < nq) ? static_cast<int16_t>(q + 1) : -1;
    }
    return s4_launch_select(desc, q_idx, steps, nq, max_blocks, cap, vulcan_qsa_s4_oversample(),
                            ids, dev, capturing, st);
}

bool try_vulcan_qsa_s4_select_slots(const float* const* pooled, const float* const* dead,
                                    const float* q_idx, const int32_t* steps, int64_t nq,
                                    int64_t max_blocks, int64_t cap,
                                    const strata::kernels::QsaShapes& s,
                                    int32_t* ids, void* stream) noexcept {
    if (!vulcan_qsa_s4_enabled() || s.idx_dim != kD || s.idx_n_head != kH || s.idx_block != kR ||
        !vulcan_qsa_s4_width_supported(s.idx_top_k, cap) ||
        nq <= 0 || nq > kQsaTcMaxQueries || max_blocks <= 0) {
        return false;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || s4_device_cc(dev) < 80) { (void) cudaGetLastError(); return false; }
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const bool capturing = s4_stream_is_capturing(st);

    VulcanQsaS4PairDesc desc{};
    for (int64_t q = 0; q < nq; ) {
        if (!s4_ptr_aligned16(pooled[q])) return false;
        S4ShadowEntry sh{};
        bool created = false;
        if (!s4_lookup_or_create_shadow(pooled[q], max_blocks, dev, capturing, sh, created)) return false;
        if (created && !capturing) {
            (void) vulcan_qsa_s4_quantize_range(pooled[q], sh.codes_s4, sh.scales_f16, 0, sh.cap_rows, stream);
        }
        if (desc.n_pairs >= kQsaTcMaxPairs) return false;
        const int p = desc.n_pairs++;
        desc.pooled_fp32[p] = pooled[q];
        desc.codes_s4[p]    = sh.codes_s4;
        desc.scales_f16[p]  = sh.scales_f16;
        desc.dead[p]        = dead[q];
        desc.q0[p]          = static_cast<int16_t>(q);
        if (q + 1 < nq && pooled[q + 1] == pooled[q] && dead[q + 1] == dead[q]) {
            desc.q1[p] = static_cast<int16_t>(q + 1);
            q += 2;
        } else {
            desc.q1[p] = -1;
            q += 1;
        }
    }
    return s4_launch_select(desc, q_idx, steps, nq, max_blocks, cap, vulcan_qsa_s4_oversample(),
                            ids, dev, capturing, st);
}

bool try_vulcan_qsa_s4_select_groups(const strata::kernels::QsaScoreGroups& groups,
                                     const float* q_idx, const int32_t* steps,
                                     int64_t max_blocks, int64_t cap,
                                     const strata::kernels::QsaShapes& s,
                                     int32_t* ids, void* stream) noexcept {
    if (!vulcan_qsa_s4_enabled() || s.idx_dim != kD || s.idx_n_head != kH || s.idx_block != kR ||
        !vulcan_qsa_s4_width_supported(s.idx_top_k, cap) ||
        groups.ng <= 0 || !s4_ptr_aligned16(q_idx) || steps == nullptr || ids == nullptr ||
        stream == nullptr || max_blocks <= 0) {
        return false;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || s4_device_cc(dev) < 80) { (void) cudaGetLastError(); return false; }
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const bool capturing = s4_stream_is_capturing(st);

    VulcanQsaS4PairDesc desc{};
    int64_t total_nq = 0;
    bool covered[kQsaTcMaxQueries] = {};
    int64_t covered_cnt = 0;
    for (int gi = 0; gi < groups.ng; ++gi) {
        const float* pooled = groups.pooled[gi];
        const float* dead   = groups.dead[gi];
        const int first     = groups.first[gi];
        const int ntok      = groups.ntok[gi];
        if (!s4_ptr_aligned16(pooled) || !s4_ptr_aligned16(dead) || first < 0 || ntok <= 0) return false;
        if (static_cast<int64_t>(first) + static_cast<int64_t>(ntok) > kQsaTcMaxQueries) return false;
        total_nq = std::max<int64_t>(total_nq, static_cast<int64_t>(first + ntok));
        for (int q = first; q < first + ntok; ++q) {
            if (covered[q]) return false;
            covered[q] = true;
            ++covered_cnt;
        }
        S4ShadowEntry sh{};
        bool created = false;
        if (!s4_lookup_or_create_shadow(pooled, max_blocks, dev, capturing, sh, created)) return false;
        if (created && !capturing) {
            (void) vulcan_qsa_s4_quantize_range(pooled, sh.codes_s4, sh.scales_f16, 0, sh.cap_rows, stream);
        }
        for (int off = 0; off < ntok; off += 2) {
            if (desc.n_pairs >= kQsaTcMaxPairs) return false;
            const int p = desc.n_pairs++;
            desc.pooled_fp32[p] = pooled;
            desc.codes_s4[p]    = sh.codes_s4;
            desc.scales_f16[p]  = sh.scales_f16;
            desc.dead[p]        = dead;
            desc.q0[p]          = static_cast<int16_t>(first + off);
            desc.q1[p]          = (off + 1 < ntok) ? static_cast<int16_t>(first + off + 1) : -1;
        }
    }
    if (total_nq <= 0 || covered_cnt != total_nq) return false;
    return s4_launch_select(desc, q_idx, steps, total_nq, max_blocks, cap, vulcan_qsa_s4_oversample(),
                            ids, dev, capturing, st);
}

}  // namespace strata::agx::cuda
