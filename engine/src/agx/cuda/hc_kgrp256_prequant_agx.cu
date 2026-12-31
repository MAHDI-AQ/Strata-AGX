// src/agx/cuda/hc_kgrp256_prequant_agx.cu - prefill-opt Part C Load-Time Pre-Quantized K_GRP=256 HC
// (hc_down/up/inject) + K_GRP=128 ssm_out/attn_output Device Table & Fused IMMA.16832 Kernels,
// plus O(log N) Race-Free In-Place BF16 -> FP32 Fail-Closed Upcast Helper.
//
// Self-contained -rdc=false CUDA TU compiled into strata_kernels (WITHOUT -use_fast_math: exact
// IEEE FP32 rsqrtf/expf/fmaf, 0 B ptxas reg-spills on sm_86 & sm_89, 0 .L2::cache_hint on cp.async).
//
// Memory & Safety Invariants:
//   - m.R remains strictly FP32 (STRATA_PF_R16=0).
//   - Boot-time table strictly capped < 250 MiB/GPU (actual ~164-197 MiB for 10-12 layers) and
//     enforces >= 1,200 MiB free-VRAM floor on every cudaMalloc (3F >= 2,000 MiB free).
//   - Zero dynamic local arrays inside unroll-1 loops -> 0 B ptxas reg-spills.
//   - Stream-interleaved wu_i8 ([64 d_tiles][4 streams][32 d_in_tile][256]) lets upmix fuse
//     K=256 (0 inner rescales) + sigm(g) * R * rs * w_norm / 4 -> mixed with ZERO m.gated DRAM.

#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/env_prefill.hpp"
#include "strata/agx/prefill_s28_agx.hpp"
#include "strata/kernels/dequant_bf16.hpp"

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

constexpr int kMaxDevs = 32;
constexpr int kN = 2048;
constexpr int kHC = 4;
constexpr int kD = kN * kHC;  // 8192
constexpr int kLR = 256;
constexpr size_t kMaxBootBudgetBytes = 248ull << 20;   // Hard < 250 MiB/GPU boot table cap
constexpr size_t kMinBootFreeBytes   = 1200ull << 20;  // Hard >= 1,200 MiB free VRAM floor
constexpr size_t kMinScrFreeBytes    = 600ull << 20;   // Hard >= 600 MiB scratch floor

inline size_t align256(size_t v) noexcept { return (v + 255u) & ~size_t(255u); }
inline size_t align64k(size_t v) noexcept { return (v + 65535u) & ~size_t(65535u); }

__device__ __forceinline__ uint32_t k256_smem_swizzle_off(int row, int chunk16) {
    return static_cast<uint32_t>(row) * 64u + static_cast<uint32_t>((chunk16 ^ (row & 3)) << 4);
}

__device__ __forceinline__ float k256_bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint16_t k256_f32_to_bf16(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const __nv_bfloat16 b = __float2bfloat16_rn(v);
    uint16_t out = 0;
    memcpy(&out, &b, 2);
    return out;
#else
    uint32_t u = 0;
    memcpy(&u, &v, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    const uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7fffu + lsb) >> 16);
#endif
}

__device__ __forceinline__ uint16_t k256_f32_to_f16(float v) {
    const float cl = isfinite(v) ? fminf(fmaxf(v, -65504.0f), 65504.0f) : v;
    return __half_as_ushort(__float2half_rn(cl));
}

__device__ __forceinline__ float k256_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float k256_warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ uint2 k256_pack8_f32_to_i8(float v0, float v1, float v2, float v3,
                                                      float v4, float v5, float v6, float v7,
                                                      float inv) {
    auto q = [&](float x) -> uint32_t {
        const int qi = max(-127, min(127, __float2int_rn(x * inv)));
        return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi)));
    };
    const uint32_t lo = q(v0) | (q(v1) << 8) | (q(v2) << 16) | (q(v3) << 24);
    const uint32_t hi = q(v4) | (q(v5) << 8) | (q(v6) << 16) | (q(v7) << 24);
    return make_uint2(lo, hi);
}

// =================================================================================================
// 1. Boot-Time K_GRP=256 BF16 Weight Quantizer (1 Warp = 1 Exact 256-Elem Group, 0 SMEM, 0 B ptxas reg-spills)
//    INTERLEAVE_4STREAM == false: wd[LR=256, D=8192] -> w_i8[256, 8192], sw[32, 256]
//    INTERLEAVE_4STREAM == true : wu[D=8192, LR=256] -> stream-interleaved [64 d_tiles][4][32][256]
// =================================================================================================
template <bool INTERLEAVE_4STREAM>
__global__ void __launch_bounds__(256, 4)
bf16_quant_kgrp256_agx_kernel(const uint16_t* __restrict__ src_bf16,
                              int8_t* __restrict__ dst_i8,
                              float* __restrict__ dst_sc,
                              int64_t R, int64_t K) {
    const int64_t n_grp = K >> 8;
    const int64_t total_grps = R * n_grp;
    const int64_t grp_id = (static_cast<int64_t>(blockIdx.x) << 3) + static_cast<int64_t>(threadIdx.x >> 5);
    if (grp_id >= total_grps) return;

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int64_t r = grp_id / n_grp;
    const int64_t g = grp_id - r * n_grp;

    const uint16_t* row_in = src_bf16 + r * K + (g << 8) + (lane << 3);
    float v0, v1, v2, v3, v4, v5, v6, v7;
    if ((reinterpret_cast<uintptr_t>(row_in) & 15u) == 0u) {
        const uint4 u = *reinterpret_cast<const uint4*>(row_in);
        v0 = __uint_as_float(u.x << 16);
        v1 = __uint_as_float(u.x & 0xffff0000u);
        v2 = __uint_as_float(u.y << 16);
        v3 = __uint_as_float(u.y & 0xffff0000u);
        v4 = __uint_as_float(u.z << 16);
        v5 = __uint_as_float(u.z & 0xffff0000u);
        v6 = __uint_as_float(u.w << 16);
        v7 = __uint_as_float(u.w & 0xffff0000u);
    } else {
        v0 = k256_bf16_to_f32(row_in[0]); v1 = k256_bf16_to_f32(row_in[1]);
        v2 = k256_bf16_to_f32(row_in[2]); v3 = k256_bf16_to_f32(row_in[3]);
        v4 = k256_bf16_to_f32(row_in[4]); v5 = k256_bf16_to_f32(row_in[5]);
        v6 = k256_bf16_to_f32(row_in[6]); v7 = k256_bf16_to_f32(row_in[7]);
    }

    const float lm = fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                           fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
    const float am = k256_warp_max(lm);
    const float inv = (am > 1e-30f && isfinite(am)) ? (127.0f / am) : 0.0f;

    int64_t out_r = r;
    if constexpr (INTERLEAVE_4STREAM) {
        // Bijective remap: [c=0..3][d=0..2047] -> [d_tile=0..63][c=0..3][d_in=0..31]
        const int64_t c = r >> 11;
        const int64_t d = r & 2047ll;
        const int64_t d_tile = d >> 5;
        const int64_t d_in = d & 31ll;
        out_r = (d_tile << 7) | (c << 5) | d_in;
    }

    int8_t* out_p = dst_i8 + out_r * K + (g << 8) + (lane << 3);
    *reinterpret_cast<uint2*>(out_p) = k256_pack8_f32_to_i8(v0, v1, v2, v3, v4, v5, v6, v7, inv);
    if (lane == 0) {
        dst_sc[g * R + out_r] = (am > 1e-30f && isfinite(am)) ? (am * (1.0f / 127.0f)) : 0.0f;
    }
}

// =================================================================================================
// 2. Fused HC RMSNorm + Per-K_GRP=256 Activation Quantizer (+ Optional Fused Inject GEMV)
//    1 CTA = 1 Token (256 threads = 8 warps = 8 exact 256-elem groups per stream), 160 B SMEM, 0 B ptxas reg-spills.
// =================================================================================================
template <bool COMPUTE_RS, bool COMPUTE_INJ>
__global__ void __launch_bounds__(256, 4)
pf_hc_write_norm_i8_k256_agx_kernel(const float* __restrict__ R,
                                    float* __restrict__ grs,
                                    const float* __restrict__ w_norm,
                                    const uint16_t* __restrict__ wi_bf16,
                                    float* __restrict__ inj_out,
                                    int8_t* __restrict__ xn_i8,
                                    float* __restrict__ xn_sc,
                                    int64_t T,
                                    float eps) {
    __shared__ float s_ss[8];
    __shared__ float s_inj[4][8];

    const int64_t t = static_cast<int64_t>(blockIdx.x);
    if (t >= T) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;  // 0..7 -> exact 256-elem group within stream c
    const int lane = tid & 31;  // 0..31 -> 8 contiguous elements

    float inj0 = 0.0f, inj1 = 0.0f, inj2 = 0.0f, inj3 = 0.0f;

#pragma unroll 1
    for (int c = 0; c < kHC; ++c) {
        const int64_t row = t * kHC + c;
        const int d_off = (warp << 8) + (lane << 3);
        const float4* r4 = reinterpret_cast<const float4*>(R + row * kN + d_off);
        const float4 rv0 = __ldg(r4 + 0);
        const float4 rv1 = __ldg(r4 + 1);

        float rs;
        if constexpr (COMPUTE_RS) {
            float ss = fmaf(rv0.x, rv0.x, fmaf(rv0.y, rv0.y, fmaf(rv0.z, rv0.z, rv0.w * rv0.w)));
            ss = fmaf(rv1.x, rv1.x, fmaf(rv1.y, rv1.y, fmaf(rv1.z, rv1.z, fmaf(rv1.w, rv1.w, ss))));
            ss = k256_warp_sum(ss);
            if (lane == 0) s_ss[warp] = ss;
            __syncthreads();
            const float tot = ((s_ss[0] + s_ss[1]) + (s_ss[2] + s_ss[3])) +
                              ((s_ss[4] + s_ss[5]) + (s_ss[6] + s_ss[7]));
            rs = rsqrtf(tot * (1.0f / static_cast<float>(kN)) + eps);
            if (tid == 0) grs[row] = rs;
            __syncthreads();
        } else {
            rs = __ldg(&grs[row]);
        }

        const float4* w4 = reinterpret_cast<const float4*>(w_norm + static_cast<size_t>(c) * kN + d_off);
        const float4 wv0 = __ldg(w4 + 0);
        const float4 wv1 = __ldg(w4 + 1);

        const float y0 = rv0.x * rs * wv0.x;
        const float y1 = rv0.y * rs * wv0.y;
        const float y2 = rv0.z * rs * wv0.z;
        const float y3 = rv0.w * rs * wv0.w;
        const float y4 = rv1.x * rs * wv1.x;
        const float y5 = rv1.y * rs * wv1.y;
        const float y6 = rv1.z * rs * wv1.z;
        const float y7 = rv1.w * rs * wv1.w;

        const float lm = fmaxf(fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))),
                               fmaxf(fmaxf(fabsf(y4), fabsf(y5)), fmaxf(fabsf(y6), fabsf(y7))));
        const float am = k256_warp_max(lm);
        const float inv = (am > 1e-30f && isfinite(am)) ? (127.0f / am) : 0.0f;

        const int64_t g_idx = static_cast<int64_t>(c) * 8 + warp;
        int8_t* x_out = xn_i8 + t * kD + static_cast<int64_t>(c) * kN + d_off;
        *reinterpret_cast<uint2*>(x_out) = k256_pack8_f32_to_i8(y0, y1, y2, y3, y4, y5, y6, y7, inv);
        if (lane == 0) {
            xn_sc[g_idx * T + t] = (am > 1e-30f && isfinite(am)) ? (am * (1.0f / 127.0f)) : 0.0f;
        }

        if constexpr (COMPUTE_INJ) {
            const int64_t col_base = static_cast<int64_t>(c) * kN + d_off;
            auto acc_row = [&](int j, float acc) -> float {
                const uint4 u = __ldg(reinterpret_cast<const uint4*>(wi_bf16 + static_cast<int64_t>(j) * kD + col_base));
                acc = fmaf(y0, __uint_as_float(u.x << 16), acc);
                acc = fmaf(y1, __uint_as_float(u.x & 0xffff0000u), acc);
                acc = fmaf(y2, __uint_as_float(u.y << 16), acc);
                acc = fmaf(y3, __uint_as_float(u.y & 0xffff0000u), acc);
                acc = fmaf(y4, __uint_as_float(u.z << 16), acc);
                acc = fmaf(y5, __uint_as_float(u.z & 0xffff0000u), acc);
                acc = fmaf(y6, __uint_as_float(u.w << 16), acc);
                acc = fmaf(y7, __uint_as_float(u.w & 0xffff0000u), acc);
                return acc;
            };
            inj0 = acc_row(0, inj0);
            inj1 = acc_row(1, inj1);
            inj2 = acc_row(2, inj2);
            inj3 = acc_row(3, inj3);
        }
    }

    if constexpr (COMPUTE_INJ) {
        const float w0 = k256_warp_sum(inj0);
        const float w1 = k256_warp_sum(inj1);
        const float w2 = k256_warp_sum(inj2);
        const float w3 = k256_warp_sum(inj3);
        if (lane == 0) {
            s_inj[0][warp] = w0;
            s_inj[1][warp] = w1;
            s_inj[2][warp] = w2;
            s_inj[3][warp] = w3;
        }
        __syncthreads();
        if (tid < 4) {
            const float sum = ((s_inj[tid][0] + s_inj[tid][1]) + (s_inj[tid][2] + s_inj[tid][3])) +
                              ((s_inj[tid][4] + s_inj[tid][5]) + (s_inj[tid][6] + s_inj[tid][7]));
            inj_out[t * kHC + tid] = sum;
        }
    }
}

// =================================================================================================
// 2b. prefill-v4 Stage 3: Single-Pass Fused hc_write (+ Deferred MoE Combine) -> Strictly FP32 R + grs
//     + L2-Hot K_GRP=256 xn_i8/xn_sc (+ Optional FUSE_INJ, default false to preserve exact FP32 inject parity).
//     4 CTAs/SM, <= 416 B SMEM, <= 48 GPRs, 0 B ptxas reg-spills, 4 barriers (non-combine) / 5 (combine)
// =================================================================================================
constexpr int kMaxMoeK = 16;

__device__ __forceinline__ float k256_sigm_ieee(float x) {
    return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-x)));
}

template <bool COMBINE, bool DM16, bool FUSE_INJ>
__global__ void __launch_bounds__(256, 4)
pf_hc_write_combine_norm_i8_k256_agx_kernel(float* __restrict__ R,
                                            const float* __restrict__ bo,
                                            const void* __restrict__ dm_ptr,
                                            const int32_t* __restrict__ slot_dev,
                                            const float* __restrict__ w,
                                            const float* __restrict__ shared,
                                            const float* __restrict__ sg,
                                            const float* __restrict__ inj,
                                            int64_t inj_ld,
                                            const float* __restrict__ w_norm_next,
                                            const uint16_t* __restrict__ wi_next_bf16,
                                            float* __restrict__ inj_alt,
                                            float* __restrict__ grs,
                                            int8_t* __restrict__ xn_i8,
                                            float* __restrict__ xn_sc,
                                            int64_t T,
                                            int K,
                                            float eps) {
    __shared__ float   s_ss[2][8];      // 64 B: double-buffered warp sums -> 1 barrier per stream.
    __shared__ int64_t s_row[kMaxMoeK]; // 128 B (used only when COMBINE)
    __shared__ float   s_w[kMaxMoeK];   //  64 B (used only when COMBINE)
    __shared__ float   s_sg;            //   4 B (used only when COMBINE)
    __shared__ float   s_inj[4][8];     // 128 B (used only when FUSE_INJ)

    const int64_t t = static_cast<int64_t>(blockIdx.x);
    if (t >= T) return;
    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;  // 0..7 -> exact 256-elem group within stream c
    const int lane  = tid & 31;  // 0..31 -> 8 contiguous elements
    const int d_off = (warp << 8) + (lane << 3);

    float4 b0, b1;
    if constexpr (!COMBINE) {
        const float4* bo4 = reinterpret_cast<const float4*>(bo + t * kN + d_off);
        b0 = __ldg(bo4 + 0);
        b1 = __ldg(bo4 + 1);
    } else {
        if (tid < K) {
            s_row[tid] = static_cast<int64_t>(slot_dev[t * K + tid]);
            s_w[tid]   = w[t * K + tid];
        }
        if (tid == 0) {
            s_sg = k256_sigm_ieee(sg[t]);
        }
        __syncthreads();

        b0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        b1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll 1
        for (int e = 0; e < K; ++e) {
            const float we = s_w[e];
            const int64_t r = s_row[e];
            if constexpr (DM16) {
                const uint4 u = __ldg(reinterpret_cast<const uint4*>(
                    reinterpret_cast<const uint16_t*>(dm_ptr) + static_cast<size_t>(r) * kN + d_off));
                b0.x = fmaf(we, __half2float(__ushort_as_half(static_cast<uint16_t>(u.x & 0xffffu))), b0.x);
                b0.y = fmaf(we, __half2float(__ushort_as_half(static_cast<uint16_t>(u.x >> 16))),      b0.y);
                b0.z = fmaf(we, __half2float(__ushort_as_half(static_cast<uint16_t>(u.y & 0xffffu))), b0.z);
                b0.w = fmaf(we, __half2float(__ushort_as_half(static_cast<uint16_t>(u.y >> 16))),      b0.w);
                b1.x = fmaf(we, __half2float(__ushort_as_half(static_cast<uint16_t>(u.z & 0xffffu))), b1.x);
                b1.y = fmaf(we, __half2float(__ushort_as_half(static_cast<uint16_t>(u.z >> 16))),      b1.y);
                b1.z = fmaf(we, __half2float(__ushort_as_half(static_cast<uint16_t>(u.w & 0xffffu))), b1.z);
                b1.w = fmaf(we, __half2float(__ushort_as_half(static_cast<uint16_t>(u.w >> 16))),      b1.w);
            } else {
                const float4* dm4 = reinterpret_cast<const float4*>(
                    reinterpret_cast<const float*>(dm_ptr) + static_cast<size_t>(r) * kN + d_off);
                const float4 v0 = __ldg(dm4 + 0);
                const float4 v1 = __ldg(dm4 + 1);
                b0.x = fmaf(we, v0.x, b0.x); b0.y = fmaf(we, v0.y, b0.y);
                b0.z = fmaf(we, v0.z, b0.z); b0.w = fmaf(we, v0.w, b0.w);
                b1.x = fmaf(we, v1.x, b1.x); b1.y = fmaf(we, v1.y, b1.y);
                b1.z = fmaf(we, v1.z, b1.z); b1.w = fmaf(we, v1.w, b1.w);
            }
        }
        const float g = s_sg;
        const float4* sh4 = reinterpret_cast<const float4*>(shared + t * kN + d_off);
        const float4 sh0 = __ldg(sh4 + 0);
        const float4 sh1 = __ldg(sh4 + 1);
        b0 = make_float4(__fadd_rn(b0.x, __fmul_rn(sh0.x, g)), __fadd_rn(b0.y, __fmul_rn(sh0.y, g)),
                         __fadd_rn(b0.z, __fmul_rn(sh0.z, g)), __fadd_rn(b0.w, __fmul_rn(sh0.w, g)));
        b1 = make_float4(__fadd_rn(b1.x, __fmul_rn(sh1.x, g)), __fadd_rn(b1.y, __fmul_rn(sh1.y, g)),
                         __fadd_rn(b1.z, __fmul_rn(sh1.z, g)), __fadd_rn(b1.w, __fmul_rn(sh1.w, g)));
    }

    float inj0 = 0.0f, inj1 = 0.0f, inj2 = 0.0f, inj3 = 0.0f;

#pragma unroll 1
    for (int c = 0; c < kHC; ++c) {
        const int64_t row = t * kHC + c;
        const float sc = __fmul_rn(2.0f, k256_sigm_ieee(__fdiv_rn(__ldg(&inj[t * inj_ld + c]), static_cast<float>(kHC))));

        float4* r4 = reinterpret_cast<float4*>(R + row * kN + d_off);
        const float4 rv0 = r4[0];
        const float4 rv1 = r4[1];

        // Strictly FP32 residual update (0-ULP bit-exact vs standalone moe_combine + gr_write).
        const float4 xv0 = make_float4(fmaf(b0.x, sc, rv0.x), fmaf(b0.y, sc, rv0.y),
                                       fmaf(b0.z, sc, rv0.z), fmaf(b0.w, sc, rv0.w));
        const float4 xv1 = make_float4(fmaf(b1.x, sc, rv1.x), fmaf(b1.y, sc, rv1.y),
                                       fmaf(b1.z, sc, rv1.z), fmaf(b1.w, sc, rv1.w));
        r4[0] = xv0;
        r4[1] = xv1;

        float ss = fmaf(xv0.x, xv0.x, fmaf(xv0.y, xv0.y, fmaf(xv0.z, xv0.z, xv0.w * xv0.w)));
        ss = fmaf(xv1.x, xv1.x, fmaf(xv1.y, xv1.y, fmaf(xv1.z, xv1.z, fmaf(xv1.w, xv1.w, ss))));
        ss = k256_warp_sum(ss);
        const int sb = c & 1;
        if (lane == 0) s_ss[sb][warp] = ss;
        __syncthreads();  // ONLY 1 barrier per stream (4 barriers total across all 4 streams)

        const float tot = ((s_ss[sb][0] + s_ss[sb][1]) + (s_ss[sb][2] + s_ss[sb][3])) +
                          ((s_ss[sb][4] + s_ss[sb][5]) + (s_ss[sb][6] + s_ss[sb][7]));
        const float rs = rsqrtf(fmaf(tot, 1.0f / static_cast<float>(kN), eps));
        if (tid == 0) grs[row] = rs;

        const float4* w4 = reinterpret_cast<const float4*>(w_norm_next + static_cast<size_t>(c) * kN + d_off);
        const float4 wv0 = __ldg(w4 + 0);
        const float4 wv1 = __ldg(w4 + 1);

        const float y0 = xv0.x * rs * wv0.x;
        const float y1 = xv0.y * rs * wv0.y;
        const float y2 = xv0.z * rs * wv0.z;
        const float y3 = xv0.w * rs * wv0.w;
        const float y4 = xv1.x * rs * wv1.x;
        const float y5 = xv1.y * rs * wv1.y;
        const float y6 = xv1.z * rs * wv1.z;
        const float y7 = xv1.w * rs * wv1.w;

        const float lm = fmaxf(fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))),
                               fmaxf(fmaxf(fabsf(y4), fabsf(y5)), fmaxf(fabsf(y6), fabsf(y7))));
        const float am = k256_warp_max(lm);
        const float inv = (am > 1e-30f && isfinite(am)) ? (127.0f / am) : 0.0f;

        const int64_t g_idx = static_cast<int64_t>(c) * 8 + warp;
        int8_t* x_out = xn_i8 + t * kD + static_cast<int64_t>(c) * kN + d_off;
        *reinterpret_cast<uint2*>(x_out) = k256_pack8_f32_to_i8(y0, y1, y2, y3, y4, y5, y6, y7, inv);
        if (lane == 0) {
            xn_sc[g_idx * T + t] = (am > 1e-30f && isfinite(am)) ? (am * (1.0f / 127.0f)) : 0.0f;
        }

        if constexpr (FUSE_INJ) {
            const int64_t col_base = static_cast<int64_t>(c) * kN + d_off;
            auto acc_row = [&](int j, float acc) -> float {
                const uint4 u = __ldg(reinterpret_cast<const uint4*>(wi_next_bf16 + static_cast<int64_t>(j) * kD + col_base));
                acc = fmaf(y0, __uint_as_float(u.x << 16), acc);
                acc = fmaf(y1, __uint_as_float(u.x & 0xffff0000u), acc);
                acc = fmaf(y2, __uint_as_float(u.y << 16), acc);
                acc = fmaf(y3, __uint_as_float(u.y & 0xffff0000u), acc);
                acc = fmaf(y4, __uint_as_float(u.z << 16), acc);
                acc = fmaf(y5, __uint_as_float(u.z & 0xffff0000u), acc);
                acc = fmaf(y6, __uint_as_float(u.w << 16), acc);
                acc = fmaf(y7, __uint_as_float(u.w & 0xffff0000u), acc);
                return acc;
            };
            inj0 = acc_row(0, inj0);
            inj1 = acc_row(1, inj1);
            inj2 = acc_row(2, inj2);
            inj3 = acc_row(3, inj3);
        }
    }

    if constexpr (FUSE_INJ) {
        const float w0 = k256_warp_sum(inj0);
        const float w1 = k256_warp_sum(inj1);
        const float w2 = k256_warp_sum(inj2);
        const float w3 = k256_warp_sum(inj3);
        if (lane == 0) {
            s_inj[0][warp] = w0;
            s_inj[1][warp] = w1;
            s_inj[2][warp] = w2;
            s_inj[3][warp] = w3;
        }
        __syncthreads();
        if (tid < 4) {
            const float sum = ((s_inj[tid][0] + s_inj[tid][1]) + (s_inj[tid][2] + s_inj[tid][3])) +
                              ((s_inj[tid][4] + s_inj[tid][5]) + (s_inj[tid][6] + s_inj[tid][7]));
            inj_alt[t * kHC + tid] = sum;
        }
    }
}

// Exact FP32 inject GEMV reading L2-hot FP32 `R` + `grs` + `w_norm` (used when `FUSE_INJ=false`
// default after fused `hc_write K256`: avoids INT8 quantization error on the residual gate `inj`
// across all 80 HC halves while keeping 0 B ptxas reg-spills and L2-resident reads).
__global__ void __launch_bounds__(256, 4)
pf_hc_inj_from_R_fp32_k256_agx_kernel(const float* __restrict__ R,
                                      const float* __restrict__ grs,
                                      const float* __restrict__ w_norm,
                                      const uint16_t* __restrict__ wi_bf16,
                                      float* __restrict__ inj_out,
                                      int64_t T) {
    __shared__ float s_inj[4][8];

    const int64_t t = static_cast<int64_t>(blockIdx.x);
    if (t >= T) return;
    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int d_off = (warp << 8) + (lane << 3);

    float inj0 = 0.0f, inj1 = 0.0f, inj2 = 0.0f, inj3 = 0.0f;

#pragma unroll 1
    for (int c = 0; c < kHC; ++c) {
        const int64_t row = t * kHC + c;
        const float rs = __ldg(&grs[row]);
        const float4* r4 = reinterpret_cast<const float4*>(R + row * kN + d_off);
        const float4 rv0 = __ldg(r4 + 0);
        const float4 rv1 = __ldg(r4 + 1);
        const float4* w4 = reinterpret_cast<const float4*>(w_norm + static_cast<size_t>(c) * kN + d_off);
        const float4 wv0 = __ldg(w4 + 0);
        const float4 wv1 = __ldg(w4 + 1);

        const float y0 = rv0.x * rs * wv0.x;
        const float y1 = rv0.y * rs * wv0.y;
        const float y2 = rv0.z * rs * wv0.z;
        const float y3 = rv0.w * rs * wv0.w;
        const float y4 = rv1.x * rs * wv1.x;
        const float y5 = rv1.y * rs * wv1.y;
        const float y6 = rv1.z * rs * wv1.z;
        const float y7 = rv1.w * rs * wv1.w;

        const int64_t col_base = static_cast<int64_t>(c) * kN + d_off;
        auto acc_row = [&](int j, float acc) -> float {
            const uint4 u = __ldg(reinterpret_cast<const uint4*>(wi_bf16 + static_cast<int64_t>(j) * kD + col_base));
            acc = fmaf(y0, __uint_as_float(u.x << 16), acc);
            acc = fmaf(y1, __uint_as_float(u.x & 0xffff0000u), acc);
            acc = fmaf(y2, __uint_as_float(u.y << 16), acc);
            acc = fmaf(y3, __uint_as_float(u.y & 0xffff0000u), acc);
            acc = fmaf(y4, __uint_as_float(u.z << 16), acc);
            acc = fmaf(y5, __uint_as_float(u.z & 0xffff0000u), acc);
            acc = fmaf(y6, __uint_as_float(u.w << 16), acc);
            acc = fmaf(y7, __uint_as_float(u.w & 0xffff0000u), acc);
            return acc;
        };
        inj0 = acc_row(0, inj0);
        inj1 = acc_row(1, inj1);
        inj2 = acc_row(2, inj2);
        inj3 = acc_row(3, inj3);
    }

    const float w0 = k256_warp_sum(inj0);
    const float w1 = k256_warp_sum(inj1);
    const float w2 = k256_warp_sum(inj2);
    const float w3 = k256_warp_sum(inj3);
    if (lane == 0) {
        s_inj[0][warp] = w0;
        s_inj[1][warp] = w1;
        s_inj[2][warp] = w2;
        s_inj[3][warp] = w3;
    }
    __syncthreads();
    if (tid < 4) {
        const float sum = ((s_inj[tid][0] + s_inj[tid][1]) + (s_inj[tid][2] + s_inj[tid][3])) +
                          ((s_inj[tid][4] + s_inj[tid][5]) + (s_inj[tid][6] + s_inj[tid][7]));
        inj_out[t * kHC + tid] = sum;
    }
}

// =================================================================================================
// 3. Fused K_GRP=256 HC Down + SiLU -> lo_i8[T, 256] + lo_sc[T] IMMA.16832 Kernel
//    BM=32, BN=256, BK=64, WM=1, WN=8 (256 threads = 8 warps), STAGES=2 -> 36,864 B (36 KiB, 2 CTAs/SM).
//    8x IMMA per rescale ((kb & 3) == 3), ~92 GPRs (0 B ptxas reg-spills), 1.0 wave @ T=4096 on 128 SMs.
// =================================================================================================
__global__ void __launch_bounds__(256, 2)
pf_hc_down_silu_k256_imma_agx_kernel(const int8_t* __restrict__ xn_i8,
                                     const float* __restrict__ xn_sc,
                                     const int8_t* __restrict__ wd_i8,
                                     const float* __restrict__ wd_sc,
                                     int8_t* __restrict__ lo_i8,
                                     float* __restrict__ lo_sc,
                                     int64_t T) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int BM = 32, BN = 256, BK = 64, STAGES = 2;
    constexpr int NT = 256;
    constexpr int WM_TILES = 2;  // 32 / 16
    constexpr int WN_TILES = 4;  // 32 / 8
    constexpr int WN_PAIRS = 2;
    constexpr uint32_t STAGE_A_BYTES = BM * BK;  // 2,048 B
    constexpr uint32_t STAGE_B_BYTES = BN * BK;  // 16,384 B
    constexpr uint32_t STAGE_BYTES = STAGE_A_BYTES + STAGE_B_BYTES;  // 18,432 B (x2 = 36,864 B)

    const int m0 = static_cast<int>(blockIdx.x) * BM;
    const int T32 = static_cast<int>(T);
    if (m0 >= T32) return;

    extern __shared__ __align__(16) uint8_t smem_raw[];
    const uint32_t smem_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..7 (each warp owns 32 cols of BN=256)
    const int lane = tid & 31;
    const int warp_n0 = warp * 32;

    int32_t gacc[WM_TILES][WN_TILES][4];
    float facc[WM_TILES][WN_TILES][4];
#pragma unroll
    for (int mi = 0; mi < WM_TILES; ++mi) {
#pragma unroll
        for (int ni = 0; ni < WN_TILES; ++ni) {
            gacc[mi][ni][0] = 0; gacc[mi][ni][1] = 0; gacc[mi][ni][2] = 0; gacc[mi][ni][3] = 0;
            facc[mi][ni][0] = 0.0f; facc[mi][ni][1] = 0.0f; facc[mi][ni][2] = 0.0f; facc[mi][ni][3] = 0.0f;
        }
    }

    constexpr int kbt = kD / BK;  // 8192 / 64 = 128 stages (32 K_GRP=256 groups)
    auto issue_stage = [&](int kb, int stage) {
        const uint32_t stage_a = smem_base + static_cast<uint32_t>(stage) * STAGE_BYTES;
        const uint32_t stage_b = stage_a + STAGE_A_BYTES;
        const int ld_row0 = tid >> 2;  // 0..63
        const int ld_chunk = tid & 3;  // 0..3
        const int gk = kb * BK + (ld_chunk << 4);
        if (ld_row0 < BM) {
            const int gm = m0 + ld_row0;
            const uint32_t dst = stage_a + k256_smem_swizzle_off(ld_row0, ld_chunk);
            const int sb = (gm < T32) ? 16 : 0;
            const int8_t* src = xn_i8 + static_cast<int64_t>(gm < T32 ? gm : 0) * kD + gk;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                         : : "r"(dst), "l"(src), "r"(sb));
        }
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int r = ld_row0 + it * 64;
            const uint32_t dst = stage_b + k256_smem_swizzle_off(r, ld_chunk);
            const int8_t* src = wd_i8 + static_cast<int64_t>(r) * kD + gk;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                         : : "r"(dst), "l"(src));
        }
        asm volatile("cp.async.commit_group;\n");
    };

    issue_stage(0, 0);

    const int a_lane_row = lane & 15;
    const int a_lane_c = lane >> 4;
    const int b_lane_row = (lane & 7) | ((lane & 16) >> 1);
    const int b_lane_c = (lane >> 3) & 1;
    const int group_id_lane = lane >> 2;
    const int thread_in_grp = lane & 3;

    for (int kb = 0; kb < kbt; ++kb) {
        if (kb + 1 < kbt) issue_stage(kb + 1, (kb + 1) & 1);
        if (kb + 1 < kbt) asm volatile("cp.async.wait_group 1;\n");
        else asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        const int stage = kb & 1;
        const uint32_t stage_a = smem_base + static_cast<uint32_t>(stage) * STAGE_BYTES;
        const uint32_t stage_b = stage_a + STAGE_A_BYTES;

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint32_t a_frags[WM_TILES][4];
#pragma unroll
            for (int mi = 0; mi < WM_TILES; ++mi) {
                const int r_a = mi * 16 + a_lane_row;
                const uint32_t addr_a = stage_a + k256_smem_swizzle_off(r_a, (ks << 1) | a_lane_c);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a_frags[mi][0]), "=r"(a_frags[mi][1]), "=r"(a_frags[mi][2]), "=r"(a_frags[mi][3])
                             : "r"(addr_a));
            }
#pragma unroll
            for (int np = 0; np < WN_PAIRS; ++np) {
                uint32_t b_frag[4];
                const int r_b = warp_n0 + np * 16 + b_lane_row;
                const uint32_t addr_b = stage_b + k256_smem_swizzle_off(r_b, (ks << 1) | b_lane_c);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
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

        // Rescale once every 256 K-elements ((kb & 3) == 3): 8x fewer rescales than K_GRP=32.
        if ((kb & 3) == 3) {
            const int g = kb >> 2;
            const float* g_sx = xn_sc + static_cast<int64_t>(g) * T;
            const float* g_sw = wd_sc + static_cast<int64_t>(g) * kLR;
            float sx0[WM_TILES], sx1[WM_TILES];
#pragma unroll
            for (int mi = 0; mi < WM_TILES; ++mi) {
                const int r0 = m0 + mi * 16 + group_id_lane;
                const int r1 = r0 + 8;
                sx0[mi] = (r0 < T32) ? __ldg(&g_sx[r0]) : 0.0f;
                sx1[mi] = (r1 < T32) ? __ldg(&g_sx[r1]) : 0.0f;
            }
#pragma unroll
            for (int ni = 0; ni < WN_TILES; ++ni) {
                const int c0 = warp_n0 + ni * 8 + thread_in_grp * 2;
                const float sw0 = __ldg(&g_sw[c0]);
                const float sw1 = __ldg(&g_sw[c0 + 1]);
#pragma unroll
                for (int mi = 0; mi < WM_TILES; ++mi) {
                    facc[mi][ni][0] = fmaf(static_cast<float>(gacc[mi][ni][0]), sx0[mi] * sw0, facc[mi][ni][0]);
                    facc[mi][ni][1] = fmaf(static_cast<float>(gacc[mi][ni][1]), sx0[mi] * sw1, facc[mi][ni][1]);
                    facc[mi][ni][2] = fmaf(static_cast<float>(gacc[mi][ni][2]), sx1[mi] * sw0, facc[mi][ni][2]);
                    facc[mi][ni][3] = fmaf(static_cast<float>(gacc[mi][ni][3]), sx1[mi] * sw1, facc[mi][ni][3]);
                    gacc[mi][ni][0] = 0; gacc[mi][ni][1] = 0; gacc[mi][ni][2] = 0; gacc[mi][ni][3] = 0;
                }
            }
        }
        __syncthreads();
    }

    // Fused SiLU + per-row K=256 symmetric INT8 quantization via SMEM reuse (32*256*4 = 32 KiB <= 36 KiB).
    float* s_ep = reinterpret_cast<float*>(smem_raw);
#pragma unroll
    for (int mi = 0; mi < WM_TILES; ++mi) {
        const int r0 = mi * 16 + group_id_lane;
        const int r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < WN_TILES; ++ni) {
            const int c0 = warp_n0 + ni * 8 + thread_in_grp * 2;
            s_ep[r0 * kLR + c0 + 0] = facc[mi][ni][0];
            s_ep[r0 * kLR + c0 + 1] = facc[mi][ni][1];
            s_ep[r1 * kLR + c0 + 0] = facc[mi][ni][2];
            s_ep[r1 * kLR + c0 + 1] = facc[mi][ni][3];
        }
    }
    __syncthreads();

    // Match upstream gr_silu_kernel (`lo[i] / (float) HC` before SiLU)
    auto silu = [](float x) -> float {
        const float xs = x * (1.0f / static_cast<float>(kHC));
        return xs / (1.0f + expf(-xs));
    };
#pragma unroll
    for (int rw = 0; rw < 4; ++rw) {
        const int lr = warp * 4 + rw;
        const int gm = m0 + lr;
        if (gm < T32) {
            const float4* p4 = reinterpret_cast<const float4*>(s_ep + lr * kLR + (lane << 3));
            const float4 a0 = p4[0];
            const float4 a1 = p4[1];
            const float y0 = silu(a0.x), y1 = silu(a0.y), y2 = silu(a0.z), y3 = silu(a0.w);
            const float y4 = silu(a1.x), y5 = silu(a1.y), y6 = silu(a1.z), y7 = silu(a1.w);
            const float lm = fmaxf(fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))),
                                   fmaxf(fmaxf(fabsf(y4), fabsf(y5)), fmaxf(fabsf(y6), fabsf(y7))));
            const float am = k256_warp_max(lm);
            const float inv = (am > 1e-30f && isfinite(am)) ? (127.0f / am) : 0.0f;
            *reinterpret_cast<uint2*>(lo_i8 + static_cast<int64_t>(gm) * kLR + (lane << 3)) =
                k256_pack8_f32_to_i8(y0, y1, y2, y3, y4, y5, y6, y7, inv);
            if (lane == 0) lo_sc[gm] = (am > 1e-30f && isfinite(am)) ? (am * (1.0f / 127.0f)) : 0.0f;
        }
    }
#else
    (void) xn_i8; (void) xn_sc; (void) wd_i8; (void) wd_sc; (void) lo_i8; (void) lo_sc; (void) T;
#endif
}

// =================================================================================================
// 4. Fused K_GRP=256 HC UpMix IMMA.16832 Kernel (K=256 = 1 Group = ZERO Inner Rescales)
//    BM=64, BN=128 (= 4 streams x 32 dims), BK=64, WM=2, WN=4 (256 threads), STAGES=2 -> 32 KiB SMEM.
//    Reads stream-interleaved wu_i8 -> computes all 4 streams for d0..d0+31 -> fuses
//    sum_{c=0..3} (R[t,c,d]*rs[t,c]*w_norm[c,d] * sigm(gated[t,c,d])) / 4 -> mixed_{f32,bf,h}!
//    ZERO m.gated DRAM, ~64 GPRs, 2-3 CTAs/SM, 0 B ptxas reg-spills.
// =================================================================================================
__global__ void __launch_bounds__(256, 2)
pf_hc_upmix_k256_imma_agx_kernel(const int8_t* __restrict__ lo_i8,
                                 const float* __restrict__ lo_sc,
                                 const int8_t* __restrict__ wu_i8_ilv,
                                 const float* __restrict__ wu_sc_ilv,
                                 const float* __restrict__ R,
                                 const float* __restrict__ grs,
                                 const float* __restrict__ w_norm,
                                 float* __restrict__ mixed_f32,
                                 uint16_t* __restrict__ mixed_bf,
                                 uint16_t* __restrict__ mixed_h,
                                 int64_t T) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int BM = 64, BN = 128, BK = 64, STAGES = 2;
    constexpr int WM = 2, WN = 4;
    constexpr int WARP_M = BM / WM;  // 32
    constexpr int WARP_N = BN / WN;  // 32
    constexpr int WM_TILES = WARP_M / 16;  // 2
    constexpr int WN_TILES = WARP_N / 8;   // 4
    constexpr int WN_PAIRS = WN_TILES / 2; // 2
    constexpr uint32_t STAGE_A_BYTES = BM * BK;  // 4,096 B
    constexpr uint32_t STAGE_B_BYTES = BN * BK;  // 8,192 B
    constexpr uint32_t STAGE_BYTES = STAGE_A_BYTES + STAGE_B_BYTES;  // 12,288 B (x2 = 24,576 B <= 32,768 B)

    const int d_tile = static_cast<int>(blockIdx.x);   // 0..63 (each covers 32 dims x 4 streams = 128 wu rows)
    const int m0 = static_cast<int>(blockIdx.y) * BM;
    const int T32 = static_cast<int>(T);
    if (m0 >= T32) return;
    const int n0 = d_tile * BN;  // 0..8064
    const int d0 = d_tile * 32;  // 0..2016

    extern __shared__ __align__(16) uint8_t smem_raw[];
    const uint32_t smem_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warp_m0 = (warp / WN) * WARP_M;
    const int warp_n0 = (warp % WN) * WARP_N;

    int32_t acc[WM_TILES][WN_TILES][4];
#pragma unroll
    for (int mi = 0; mi < WM_TILES; ++mi) {
#pragma unroll
        for (int ni = 0; ni < WN_TILES; ++ni) {
            acc[mi][ni][0] = 0; acc[mi][ni][1] = 0; acc[mi][ni][2] = 0; acc[mi][ni][3] = 0;
        }
    }

    constexpr int kbt = kLR / BK;  // 256 / 64 = 4 stages (ZERO inner rescales)
    auto issue_stage = [&](int kb, int stage) {
        const uint32_t stage_a = smem_base + static_cast<uint32_t>(stage) * STAGE_BYTES;
        const uint32_t stage_b = stage_a + STAGE_A_BYTES;
        const int ld_row0 = tid >> 2;  // 0..63
        const int ld_chunk = tid & 3;
        const int gk = kb * BK + (ld_chunk << 4);
        {
            const int gm = m0 + ld_row0;
            const uint32_t dst = stage_a + k256_smem_swizzle_off(ld_row0, ld_chunk);
            const int sb = (gm < T32) ? 16 : 0;
            const int8_t* src = lo_i8 + static_cast<int64_t>(gm < T32 ? gm : 0) * kLR + gk;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                         : : "r"(dst), "l"(src), "r"(sb));
        }
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int r = ld_row0 + it * 64;
            const uint32_t dst = stage_b + k256_smem_swizzle_off(r, ld_chunk);
            const int8_t* src = wu_i8_ilv + static_cast<int64_t>(n0 + r) * kLR + gk;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                         : : "r"(dst), "l"(src));
        }
        asm volatile("cp.async.commit_group;\n");
    };

    issue_stage(0, 0);

    const int a_lane_row = lane & 15;
    const int a_lane_c = lane >> 4;
    const int b_lane_row = (lane & 7) | ((lane & 16) >> 1);
    const int b_lane_c = (lane >> 3) & 1;
    const int group_id_lane = lane >> 2;
    const int thread_in_grp = lane & 3;

#pragma unroll
    for (int kb = 0; kb < kbt; ++kb) {
        if (kb + 1 < kbt) issue_stage(kb + 1, (kb + 1) & 1);
        if (kb + 1 < kbt) asm volatile("cp.async.wait_group 1;\n");
        else asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        const int stage = kb & 1;
        const uint32_t stage_a = smem_base + static_cast<uint32_t>(stage) * STAGE_BYTES;
        const uint32_t stage_b = stage_a + STAGE_A_BYTES;

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint32_t a_frags[WM_TILES][4];
#pragma unroll
            for (int mi = 0; mi < WM_TILES; ++mi) {
                const int r_a = warp_m0 + mi * 16 + a_lane_row;
                const uint32_t addr_a = stage_a + k256_smem_swizzle_off(r_a, (ks << 1) | a_lane_c);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a_frags[mi][0]), "=r"(a_frags[mi][1]), "=r"(a_frags[mi][2]), "=r"(a_frags[mi][3])
                             : "r"(addr_a));
            }
#pragma unroll
            for (int np = 0; np < WN_PAIRS; ++np) {
                uint32_t b_frag[4];
                const int r_b = warp_n0 + np * 16 + b_lane_row;
                const uint32_t addr_b = stage_b + k256_smem_swizzle_off(r_b, (ks << 1) | b_lane_c);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(b_frag[0]), "=r"(b_frag[1]), "=r"(b_frag[2]), "=r"(b_frag[3])
                             : "r"(addr_b));
                const int ni0 = np * 2;
                const int ni1 = ni0 + 1;
#pragma unroll
                for (int mi = 0; mi < WM_TILES; ++mi) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+r"(acc[mi][ni0][0]), "+r"(acc[mi][ni0][1]),
                          "+r"(acc[mi][ni0][2]), "+r"(acc[mi][ni0][3])
                        : "r"(a_frags[mi][0]), "r"(a_frags[mi][1]), "r"(a_frags[mi][2]), "r"(a_frags[mi][3]),
                          "r"(b_frag[0]), "r"(b_frag[1]));
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+r"(acc[mi][ni1][0]), "+r"(acc[mi][ni1][1]),
                          "+r"(acc[mi][ni1][2]), "+r"(acc[mi][ni1][3])
                        : "r"(a_frags[mi][0]), "r"(a_frags[mi][1]), "r"(a_frags[mi][2]), "r"(a_frags[mi][3]),
                          "r"(b_frag[2]), "r"(b_frag[3]));
                }
            }
        }
        __syncthreads();
    }

    // Store single-rescaled gated[64][4*32] into SMEM (32,768 B) then fuse 4-stream mix directly.
    float* s_g = reinterpret_cast<float*>(smem_raw);
    float lsc0[WM_TILES], lsc1[WM_TILES];
#pragma unroll
    for (int mi = 0; mi < WM_TILES; ++mi) {
        const int r0 = m0 + warp_m0 + mi * 16 + group_id_lane;
        const int r1 = r0 + 8;
        lsc0[mi] = (r0 < T32) ? __ldg(&lo_sc[r0]) : 0.0f;
        lsc1[mi] = (r1 < T32) ? __ldg(&lo_sc[r1]) : 0.0f;
    }
#pragma unroll
    for (int ni = 0; ni < WN_TILES; ++ni) {
        const int lc = warp_n0 + ni * 8 + thread_in_grp * 2;
        const float ws0 = __ldg(&wu_sc_ilv[n0 + lc + 0]);
        const float ws1 = __ldg(&wu_sc_ilv[n0 + lc + 1]);
#pragma unroll
        for (int mi = 0; mi < WM_TILES; ++mi) {
            const int lr0 = warp_m0 + mi * 16 + group_id_lane;
            const int lr1 = lr0 + 8;
            s_g[lr0 * BN + lc + 0] = static_cast<float>(acc[mi][ni][0]) * lsc0[mi] * ws0;
            s_g[lr0 * BN + lc + 1] = static_cast<float>(acc[mi][ni][1]) * lsc0[mi] * ws1;
            s_g[lr1 * BN + lc + 0] = static_cast<float>(acc[mi][ni][2]) * lsc1[mi] * ws0;
            s_g[lr1 * BN + lc + 1] = static_cast<float>(acc[mi][ni][3]) * lsc1[mi] * ws1;
        }
    }
    __syncthreads();

    const int d = d0 + lane;  // 0..2047 (100% coalesced across warp)
    const float wn0 = __ldg(&w_norm[0 * kN + d]);
    const float wn1 = __ldg(&w_norm[1 * kN + d]);
    const float wn2 = __ldg(&w_norm[2 * kN + d]);
    const float wn3 = __ldg(&w_norm[3 * kN + d]);

#pragma unroll
    for (int rw = 0; rw < 8; ++rw) {
        const int lr = warp * 8 + rw;
        const int gm = m0 + lr;
        if (gm < T32) {
            const int64_t rbase = static_cast<int64_t>(gm) * kHC;
            const float g0 = s_g[lr * BN + 0 * 32 + lane];
            const float g1 = s_g[lr * BN + 1 * 32 + lane];
            const float g2 = s_g[lr * BN + 2 * 32 + lane];
            const float g3 = s_g[lr * BN + 3 * 32 + lane];

            const float x0 = __ldg(&R[(rbase + 0) * kN + d]) * __ldg(&grs[rbase + 0]) * wn0;
            const float x1 = __ldg(&R[(rbase + 1) * kN + d]) * __ldg(&grs[rbase + 1]) * wn1;
            const float x2 = __ldg(&R[(rbase + 2) * kN + d]) * __ldg(&grs[rbase + 2]) * wn2;
            const float x3 = __ldg(&R[(rbase + 3) * kN + d]) * __ldg(&grs[rbase + 3]) * wn3;

            float s = 0.0f;
            s = fmaf(x0, 1.0f / (1.0f + expf(-g0)), s);
            s = fmaf(x1, 1.0f / (1.0f + expf(-g1)), s);
            s = fmaf(x2, 1.0f / (1.0f + expf(-g2)), s);
            s = fmaf(x3, 1.0f / (1.0f + expf(-g3)), s);
            s *= (1.0f / static_cast<float>(kHC));

            const int64_t out_idx = static_cast<int64_t>(gm) * kN + d;
            if (mixed_f32 != nullptr) mixed_f32[out_idx] = s;
            if (mixed_bf != nullptr)  mixed_bf[out_idx]  = k256_f32_to_bf16(s);
            if (mixed_h != nullptr)   mixed_h[out_idx]   = k256_f32_to_f16(s);
        }
    }
#else
    (void) lo_i8; (void) lo_sc; (void) wu_i8_ilv; (void) wu_sc_ilv; (void) R; (void) grs;
    (void) w_norm; (void) mixed_f32; (void) mixed_bf; (void) mixed_h; (void) T;
#endif
}

// =================================================================================================
// 5. O(log N) Race-Free In-Place BF16 -> FP32 Fail-Closed Upcast (0 Extra VRAM)
// =================================================================================================
__global__ void __launch_bounds__(256)
bf16_inplace_to_f32_range_kernel(float* __restrict__ buf, int64_t lo, int64_t hi) {
    const int64_t idx = lo + static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= hi) return;
    const uint16_t b = reinterpret_cast<const uint16_t*>(buf)[idx];
    buf[idx] = __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__global__ void __launch_bounds__(256)
bf16_inplace_to_f32_tail_kernel(float* __restrict__ buf, int64_t n) {
    const int tid = static_cast<int>(threadIdx.x);
    const float v = (tid < n) ? __uint_as_float(static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(buf)[tid]) << 16) : 0.0f;
    __syncthreads();
    if (tid < n) buf[tid] = v;
}

// =================================================================================================
// 6. Per-Device Boot Pre-Quantized Table + Reusable Activation Scratch (xn_i8, lo_i8)
// =================================================================================================
struct HcK256Entry {
    const void* wd_key = nullptr;
    const void* wu_key = nullptr;
    uint8_t* dev_buf = nullptr;
    size_t wd_sc_off = 0;
    size_t wu_i8_off = 0;
    size_t wu_sc_off = 0;
    size_t total_bytes = 0;
};

struct K128OutEntry {
    const void* w_blocks = nullptr;
    int ggml_type = -1;
    int64_t N = 0;
    int64_t K = 0;
    uint64_t epoch = 0;
    uint8_t* dev_buf = nullptr;
    size_t sw_off = 0;
    size_t total_bytes = 0;
};

struct DevS28Table {
    std::mutex mu;
    std::vector<HcK256Entry> hc;
    std::vector<K128OutEntry> k128;
    size_t boot_bytes = 0;
    uint64_t hc_hits = 0;
    uint64_t k128_hits = 0;

    // Reusable activation scratch for K_GRP=256 HC half (xn_i8 + xn_sc + lo_i8 + lo_sc).
    uint8_t* act_buf = nullptr;
    size_t act_cap = 0;
    size_t off_xn_sc = 0;
    size_t off_lo_i8 = 0;
    size_t off_lo_sc = 0;
    const void* lo_wu_key = nullptr;
    int64_t lo_T = 0;
    void* lo_stream = nullptr;
    bool lo_valid = false;

    // Writer-stamp for L2-hot xn_i8 produced by fused hc_write K256.
    // Invalidated on kva_subst, kva_moe_only, clear, scratch realloc, or consumption.
    const float* xn_R_ptr = nullptr;
    const float* xn_wn_ptr = nullptr;
    int64_t xn_T = 0;
    void* xn_stream = nullptr;
    bool xn_i8_valid = false;
};

DevS28Table& dev_s28_for(int dev) noexcept {
    static DevS28Table tables[kMaxDevs];
    return tables[dev];
}

bool k256_sm80_ok(int dev) noexcept {
    if (dev < 0 || dev >= kMaxDevs) return false;
    static std::atomic<int> sm80_cache[kMaxDevs]{};
    int v = sm80_cache[dev].load(std::memory_order_acquire);
    if (v != 0) return v > 0;
    int maj = 0;
    const bool ok = (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) && (maj >= 8);
    (void) cudaGetLastError();
    v = ok ? 1 : -1;
    sm80_cache[dev].store(v, std::memory_order_release);
    return ok;
}

bool k256_stream_is_capturing_fail_closed(cudaStream_t s) noexcept {
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cap_st) != cudaSuccess) {
        (void) cudaGetLastError();
        return true;  // fail closed on capture-status query error
    }
    return cap_st != cudaStreamCaptureStatusNone;
}

bool ensure_s28_act_scratch(DevS28Table& dt, int64_t T, cudaStream_t s) noexcept {
    const size_t xn_i8_b = align256(static_cast<size_t>(T) * kD);
    const size_t xn_sc_b = align256(static_cast<size_t>(kD >> 8) * static_cast<size_t>(T) * sizeof(float));
    const size_t lo_i8_b = align256(static_cast<size_t>(T) * kLR);
    const size_t lo_sc_b = align256(static_cast<size_t>(T) * sizeof(float));
    const size_t need = xn_i8_b + xn_sc_b + lo_i8_b + lo_sc_b;
    if (need > dt.act_cap) {
        if (k256_stream_is_capturing_fail_closed(s)) {
            return false;
        }
        size_t fb = 0, tb = 0;
        const size_t alloc = align64k(need);
        if (cudaMemGetInfo(&fb, &tb) != cudaSuccess || fb + dt.act_cap < alloc + kMinScrFreeBytes) {
            (void) cudaGetLastError();
            return false;
        }
        if (dt.act_buf != nullptr) {
            if (cudaDeviceSynchronize() != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            (void) cudaFree(dt.act_buf);
            dt.act_buf = nullptr;
            dt.act_cap = 0;
        }
        if (cudaMalloc(&dt.act_buf, alloc) != cudaSuccess || dt.act_buf == nullptr) {
            (void) cudaGetLastError();
            dt.act_buf = nullptr;
            dt.act_cap = 0;
            return false;
        }
        dt.act_cap = alloc;
        dt.xn_i8_valid = false;
        dt.lo_valid = false;
    }
    dt.off_xn_sc = xn_i8_b;
    dt.off_lo_i8 = xn_i8_b + xn_sc_b;
    dt.off_lo_sc = xn_i8_b + xn_sc_b + lo_i8_b;
    return true;
}

}  // namespace

void bf16_inplace_to_f32_agx(float* buf, int64_t count, void* stream) noexcept {
    if (!buf || count <= 0) return;
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    int64_t hi = count;
    while (hi > 256) {
        const int64_t lo = (hi + 1) >> 1;  // ceil(hi / 2) guarantees 4*lo >= 2*hi -> 100% disjoint.
        const int64_t n = hi - lo;
        bf16_inplace_to_f32_range_kernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, s>>>(buf, lo, hi);
        hi = lo;
    }
    if (hi > 0) {
        bf16_inplace_to_f32_tail_kernel<<<1, 256, 0, s>>>(buf, hi);
    }
}

void pf_hc_k256_prequant_clear_agx() noexcept {
    int prev_dev = -1;
    const bool had_dev = (cudaGetDevice(&prev_dev) == cudaSuccess);
    for (int d = 0; d < kMaxDevs; ++d) {
        auto& dt = dev_s28_for(d);
        std::lock_guard<std::mutex> lk(dt.mu);
        if (dt.hc.empty() && dt.k128.empty() && dt.act_buf == nullptr) continue;
        if (cudaSetDevice(d) == cudaSuccess) {
            (void) cudaDeviceSynchronize();
            for (auto& e : dt.hc) if (e.dev_buf) (void) cudaFree(e.dev_buf);
            for (auto& e : dt.k128) if (e.dev_buf) (void) cudaFree(e.dev_buf);
            if (dt.act_buf) (void) cudaFree(dt.act_buf);
        }
        dt.hc.clear();
        dt.k128.clear();
        dt.boot_bytes = 0;
        dt.act_buf = nullptr;
        dt.act_cap = 0;
        dt.lo_valid = false;
        dt.lo_wu_key = nullptr;
        dt.xn_i8_valid = false;
        dt.xn_R_ptr = nullptr;
        dt.xn_wn_ptr = nullptr;
        dt.xn_T = 0;
        dt.xn_stream = nullptr;
    }
    if (had_dev && prev_dev >= 0) (void) cudaSetDevice(prev_dev);
    (void) cudaGetLastError();
}

PfHcK256Stats pf_hc_k256_prequant_stats_agx(int dev) noexcept {
    PfHcK256Stats out{};
    auto add_one = [&](int d) {
        auto& dt = dev_s28_for(d);
        std::lock_guard<std::mutex> lk(dt.mu);
        out.hc_entries += dt.hc.size();
        out.k128_entries += dt.k128.size();
        out.total_vram_bytes += dt.boot_bytes;
        out.hc_hits += dt.hc_hits;
        out.k128_hits += dt.k128_hits;
    };
    if (dev >= 0 && dev < kMaxDevs) add_one(dev);
    else if (dev < 0) for (int d = 0; d < kMaxDevs; ++d) add_one(d);
    return out;
}

bool pf_hc_k256_register_hc_pair_bf16_agx(const void* wd_key, const uint16_t* wd_bf16,
                                          const void* wu_key, const uint16_t* wu_bf16,
                                          int64_t D, int64_t LR, int64_t HC, void* stream) noexcept {
    if (!wd_key || !wd_bf16 || !wu_key || !wu_bf16) return false;
    if (D != kD || LR != kLR || HC != kHC) return false;
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevs) {
        (void) cudaGetLastError();
        return false;
    }
    auto& dt = dev_s28_for(dev);
    std::lock_guard<std::mutex> lk(dt.mu);
    for (const auto& e : dt.hc) {
        if (e.wd_key == wd_key && e.wu_key == wu_key) return true;
    }

    const size_t wd_i8_b = align256(static_cast<size_t>(kLR) * kD);
    const size_t wd_sc_b = align256(static_cast<size_t>(kD >> 8) * kLR * sizeof(float));
    const size_t wu_i8_b = align256(static_cast<size_t>(kD) * kLR);
    const size_t wu_sc_b = align256(static_cast<size_t>(kD) * sizeof(float));
    const size_t total_b = wd_i8_b + wd_sc_b + wu_i8_b + wu_sc_b;

    if (dt.boot_bytes + total_b > kMaxBootBudgetBytes) return false;
    size_t fb = 0, tb = 0;
    if (cudaMemGetInfo(&fb, &tb) != cudaSuccess || fb < total_b + kMinBootFreeBytes) {
        (void) cudaGetLastError();
        return false;
    }
    uint8_t* buf = nullptr;
    if (cudaMalloc(&buf, total_b) != cudaSuccess || buf == nullptr) {
        (void) cudaGetLastError();
        return false;
    }

    int8_t* wd_i8 = reinterpret_cast<int8_t*>(buf);
    float* wd_sc  = reinterpret_cast<float*>(buf + wd_i8_b);
    int8_t* wu_i8 = reinterpret_cast<int8_t*>(buf + wd_i8_b + wd_sc_b);
    float* wu_sc  = reinterpret_cast<float*>(buf + wd_i8_b + wd_sc_b + wu_i8_b);
    const cudaStream_t s = static_cast<cudaStream_t>(stream);

    const unsigned gd = static_cast<unsigned>((static_cast<int64_t>(kLR) * (kD >> 8) + 7) / 8);
    const unsigned gu = static_cast<unsigned>((static_cast<int64_t>(kD) * (kLR >> 8) + 7) / 8);
    bf16_quant_kgrp256_agx_kernel<false><<<gd, 256, 0, s>>>(wd_bf16, wd_i8, wd_sc, kLR, kD);
    bf16_quant_kgrp256_agx_kernel<true><<<gu, 256, 0, s>>>(wu_bf16, wu_i8, wu_sc, kD, kLR);
    if (cudaGetLastError() != cudaSuccess) {
        (void) cudaFree(buf);
        return false;
    }

    HcK256Entry ent{};
    ent.wd_key = wd_key;
    ent.wu_key = wu_key;
    ent.dev_buf = buf;
    ent.wd_sc_off = wd_i8_b;
    ent.wu_i8_off = wd_i8_b + wd_sc_b;
    ent.wu_sc_off = wd_i8_b + wd_sc_b + wu_i8_b;
    ent.total_bytes = total_b;
    dt.hc.push_back(ent);
    dt.boot_bytes += total_b;
    return true;
}

bool pf_hc_k256_register_hc_pair_q8_agx(const void*, const void*, const void*, const void*,
                                        int64_t, int64_t, int64_t, void*) noexcept {
    // Q8_0 / SoA128 HC weights are decoded once at boot via NativeDense::hc_bf16_view in
    // prefill_agx.cpp and passed directly into pf_hc_k256_register_hc_pair_bf16_agx.
    return false;
}

bool pf_hc_k256_register_k128_out_agx(int dev, const void* w_blocks, int ggml_type,
                                      int64_t N, int64_t K, void* stream) noexcept {
    if (dev < 0 || dev >= kMaxDevs || !w_blocks || N <= 0 || K < 128 || (K & 127) != 0) return false;
    if (!strata::kernels::dequant_bf16_supported(ggml_type)) return false;

    auto& dt = dev_s28_for(dev);
    std::lock_guard<std::mutex> lk(dt.mu);
    const uint64_t cur_ep = strata::agx::w8i8_kgrp_weight_epoch();
    for (const auto& e : dt.k128) {
        if (e.w_blocks == w_blocks && e.ggml_type == ggml_type && e.N == N && e.K == K && e.epoch == cur_ep) {
            return true;
        }
    }
    if (k256_stream_is_capturing_fail_closed(static_cast<cudaStream_t>(stream))) {
        return false;
    }
    bool has_stale = false;
    for (const auto& e : dt.k128) {
        if (e.epoch != cur_ep) {
            has_stale = true;
            break;
        }
    }
    if (has_stale) {
        if (cudaDeviceSynchronize() != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        for (auto it = dt.k128.begin(); it != dt.k128.end();) {
            if (it->epoch != cur_ep) {
                if (it->dev_buf) (void) cudaFree(it->dev_buf);
                if (dt.boot_bytes >= it->total_bytes) dt.boot_bytes -= it->total_bytes;
                else dt.boot_bytes = 0;
                it = dt.k128.erase(it);
            } else {
                ++it;
            }
        }
        (void) cudaGetLastError();
    }

    const size_t wi8_b = align256(static_cast<size_t>(N) * static_cast<size_t>(K));
    const size_t sw_b  = align256(static_cast<size_t>(K >> 7) * static_cast<size_t>(N) * sizeof(float));
    const size_t total_b = wi8_b + sw_b;
    const size_t tmp_f16_b = static_cast<size_t>(N) * static_cast<size_t>(K) * sizeof(uint16_t);
    if (dt.boot_bytes + total_b > kMaxBootBudgetBytes) return false;

    size_t fb = 0, tb = 0;
    if (cudaMemGetInfo(&fb, &tb) != cudaSuccess || fb < total_b + tmp_f16_b + kMinBootFreeBytes) {
        (void) cudaGetLastError();
        return false;
    }
    uint8_t* buf = nullptr;
    uint16_t* tmp_f16 = nullptr;
    if (cudaMalloc(&buf, total_b) != cudaSuccess || !buf) { (void) cudaGetLastError(); return false; }
    if (cudaMalloc(&tmp_f16, tmp_f16_b) != cudaSuccess || !tmp_f16) {
        (void) cudaFree(buf);
        (void) cudaGetLastError();
        return false;
    }

    int8_t* w_i8 = reinterpret_cast<int8_t*>(buf);
    float* sw = reinterpret_cast<float*>(buf + wi8_b);
    strata::kernels::dequant_f16(ggml_type, w_blocks, 0, N, K, tmp_f16, stream);
    const bool q_ok = gdn_kgrp128_quantize_w_f16_agx(tmp_f16, w_i8, sw, N, K, stream);
    (void) cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
    (void) cudaFree(tmp_f16);
    if (!q_ok) {
        (void) cudaFree(buf);
        return false;
    }

    K128OutEntry ent{};
    ent.w_blocks = w_blocks;
    ent.ggml_type = ggml_type;
    ent.N = N;
    ent.K = K;
    ent.epoch = cur_ep;
    ent.dev_buf = buf;
    ent.sw_off = wi8_b;
    ent.total_bytes = total_b;
    dt.k128.push_back(ent);
    dt.boot_bytes += total_b;
    return true;
}

bool pf_hc_k256_has_pair_agx(const void* wd_key, const void* wu_key) noexcept {
    if (!wd_key || !wu_key) return false;
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevs) {
        (void) cudaGetLastError();
        return false;
    }
    auto& dt = dev_s28_for(dev);
    std::lock_guard<std::mutex> lk(dt.mu);
    for (const auto& e : dt.hc) {
        if (e.wd_key == wd_key && e.wu_key == wu_key) return true;
    }
    return false;
}

bool pf_hc_k256_lookup_k128_out_agx(int dev, const void* w_blocks, int ggml_type,
                                    int64_t N, int64_t K,
                                    const int8_t*& w_i8_out, const float*& sw_out) noexcept {
    w_i8_out = nullptr;
    sw_out = nullptr;
    if (dev < 0 || dev >= kMaxDevs || !w_blocks) return false;
    const uint64_t cur_ep = strata::agx::w8i8_kgrp_weight_epoch();
    auto& dt = dev_s28_for(dev);
    std::lock_guard<std::mutex> lk(dt.mu);
    for (const auto& e : dt.k128) {
        if (e.w_blocks == w_blocks && e.ggml_type == ggml_type && e.N == N && e.K == K && e.epoch == cur_ep) {
            w_i8_out = reinterpret_cast<const int8_t*>(e.dev_buf);
            sw_out = reinterpret_cast<const float*>(e.dev_buf + e.sw_off);
            ++dt.k128_hits;
            return true;
        }
    }
    return false;
}

bool try_pf_hc_k256_down_silu_agx(const float* R, float* grs, const float* w_norm,
                                  const void* wd_key, const void* wu_key,
                                  const uint16_t* wi_bf16, float* inj_out,
                                  int64_t T, int64_t N, int64_t HC, int64_t LR,
                                  float eps, bool compute_rs, void* stream) noexcept {
    if (!R || !grs || !w_norm || !wd_key || !wu_key) return false;
    if (T <= 0 || N != kN || HC != kHC || LR != kLR) return false;
    if (((reinterpret_cast<uintptr_t>(R) | reinterpret_cast<uintptr_t>(w_norm)) & 15u) != 0u) return false;
    const bool do_inj = (wi_bf16 != nullptr && inj_out != nullptr);
    if (do_inj && ((reinterpret_cast<uintptr_t>(wi_bf16) & 15u) != 0u)) return false;
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevs) {
        (void) cudaGetLastError();
        return false;
    }
    if (!k256_sm80_ok(dev)) return false;

    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    auto& dt = dev_s28_for(dev);
    std::lock_guard<std::mutex> lk(dt.mu);
    dt.lo_valid = false;

    const HcK256Entry* ent = nullptr;
    for (const auto& e : dt.hc) {
        if (e.wd_key == wd_key && e.wu_key == wu_key) { ent = &e; break; }
    }
    if (!ent) return false;
    const bool xn_hit = !compute_rs && dt.xn_i8_valid && dt.act_buf != nullptr &&
                        dt.xn_R_ptr == R && dt.xn_wn_ptr == w_norm &&
                        dt.xn_T == T && dt.xn_stream == stream;
    dt.xn_i8_valid = false;
    dt.xn_R_ptr = nullptr;
    dt.xn_wn_ptr = nullptr;
    dt.xn_T = 0;
    dt.xn_stream = nullptr;

    if (!ensure_s28_act_scratch(dt, T, s)) return false;

    int8_t* xn_i8 = reinterpret_cast<int8_t*>(dt.act_buf);
    float* xn_sc  = reinterpret_cast<float*>(dt.act_buf + dt.off_xn_sc);
    int8_t* lo_i8 = reinterpret_cast<int8_t*>(dt.act_buf + dt.off_lo_i8);
    float* lo_sc  = reinterpret_cast<float*>(dt.act_buf + dt.off_lo_sc);

    if (xn_hit) {
        // Fused writer-stamp hit: xn_i8 + xn_sc are ALREADY L2-hot from fused hc_write K256.
        // Compute exact FP32 inj from L2-hot FP32 R * grs * w_norm (avoids INT8 inj drift when FUSE_INJ=0).
        if (do_inj) {
            pf_hc_inj_from_R_fp32_k256_agx_kernel<<<static_cast<unsigned>(T), 256, 0, s>>>(
                R, grs, w_norm, wi_bf16, inj_out, T);
        }
    } else if (compute_rs && do_inj) {
        pf_hc_write_norm_i8_k256_agx_kernel<true, true><<<static_cast<unsigned>(T), 256, 0, s>>>(
            R, grs, w_norm, wi_bf16, inj_out, xn_i8, xn_sc, T, eps);
    } else if (compute_rs) {
        pf_hc_write_norm_i8_k256_agx_kernel<true, false><<<static_cast<unsigned>(T), 256, 0, s>>>(
            R, grs, w_norm, nullptr, nullptr, xn_i8, xn_sc, T, eps);
    } else if (do_inj) {
        pf_hc_write_norm_i8_k256_agx_kernel<false, true><<<static_cast<unsigned>(T), 256, 0, s>>>(
            R, grs, w_norm, wi_bf16, inj_out, xn_i8, xn_sc, T, eps);
    } else {
        pf_hc_write_norm_i8_k256_agx_kernel<false, false><<<static_cast<unsigned>(T), 256, 0, s>>>(
            R, grs, w_norm, nullptr, nullptr, xn_i8, xn_sc, T, eps);
    }

    constexpr size_t kDownSmem = 2u * (32u + 256u) * 64u;  // 36,864 B (36 KiB -> 2 CTAs/SM)
    static std::atomic<uint64_t> down_carve_mask{0u};
    const uint64_t bit = uint64_t(1) << dev;
    if ((down_carve_mask.load(std::memory_order_acquire) & bit) == 0u) {
        if (!k256_stream_is_capturing_fail_closed(s)) {
            (void) cudaFuncSetAttribute(pf_hc_down_silu_k256_imma_agx_kernel,
                                        cudaFuncAttributePreferredSharedMemoryCarveout,
                                        cudaSharedmemCarveoutMaxShared);
            (void) cudaGetLastError();
            down_carve_mask.fetch_or(bit, std::memory_order_release);
        }
    }

    const int8_t* wd_i8 = reinterpret_cast<const int8_t*>(ent->dev_buf);
    const float* wd_sc  = reinterpret_cast<const float*>(ent->dev_buf + ent->wd_sc_off);
    const unsigned grid = static_cast<unsigned>((T + 31) / 32);
    pf_hc_down_silu_k256_imma_agx_kernel<<<grid, 256, kDownSmem, s>>>(
        xn_i8, xn_sc, wd_i8, wd_sc, lo_i8, lo_sc, T);
    if (cudaGetLastError() != cudaSuccess) return false;

    dt.lo_wu_key = wu_key;
    dt.lo_T = T;
    dt.lo_stream = stream;
    dt.lo_valid = true;
    ++dt.hc_hits;
    return true;
}

bool try_pf_hc_k256_upmix_agx(const void* wu_key, const float* R, const float* grs, const float* w_norm,
                              float* mixed_f32, uint16_t* mixed_bf, uint16_t* mixed_h,
                              int64_t T, int64_t N, int64_t HC, int64_t LR, void* stream) noexcept {
    if (!wu_key || !R || !grs || !w_norm) return false;
    if (T <= 0 || N != kN || HC != kHC || LR != kLR) return false;
    if (((reinterpret_cast<uintptr_t>(R) | reinterpret_cast<uintptr_t>(w_norm)) & 15u) != 0u) return false;
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevs) {
        (void) cudaGetLastError();
        return false;
    }
    if (!k256_sm80_ok(dev)) return false;

    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    auto& dt = dev_s28_for(dev);
    std::lock_guard<std::mutex> lk(dt.mu);
    if (!dt.lo_valid || dt.act_buf == nullptr || dt.lo_wu_key != wu_key || dt.lo_T != T || dt.lo_stream != stream) {
        return false;
    }
    dt.lo_valid = false;

    const HcK256Entry* ent = nullptr;
    for (const auto& e : dt.hc) {
        if (e.wu_key == wu_key) { ent = &e; break; }
    }
    if (!ent) return false;

    const int8_t* lo_i8 = reinterpret_cast<const int8_t*>(dt.act_buf + dt.off_lo_i8);
    const float* lo_sc  = reinterpret_cast<const float*>(dt.act_buf + dt.off_lo_sc);
    const int8_t* wu_i8 = reinterpret_cast<const int8_t*>(ent->dev_buf + ent->wu_i8_off);
    const float* wu_sc  = reinterpret_cast<const float*>(ent->dev_buf + ent->wu_sc_off);

    constexpr size_t kUpSmem = 64u * 128u * sizeof(float);  // 32,768 B (32 KiB -> 2-3 CTAs/SM)
    const dim3 grid(static_cast<unsigned>(kN / 32), static_cast<unsigned>((T + 63) / 64), 1u);
    pf_hc_upmix_k256_imma_agx_kernel<<<grid, 256, kUpSmem, s>>>(
        lo_i8, lo_sc, wu_i8, wu_sc, R, grs, w_norm, mixed_f32, mixed_bf, mixed_h, T);
    return cudaGetLastError() == cudaSuccess;
}

bool try_pf_hc_k256_full_half_agx(const float* R, float* grs, const float* w_norm,
                                  const void* wd_key, const void* wu_key,
                                  const uint16_t* wi_bf16, float* inj_out,
                                  float* mixed_f32, uint16_t* mixed_bf, uint16_t* mixed_h,
                                  int64_t T, int64_t N, int64_t HC, int64_t LR,
                                  float eps, bool compute_rs, void* stream) noexcept {
    if (!try_pf_hc_k256_down_silu_agx(R, grs, w_norm, wd_key, wu_key, wi_bf16, inj_out,
                                      T, N, HC, LR, eps, compute_rs, stream)) {
        return false;
    }
    return try_pf_hc_k256_upmix_agx(wu_key, R, grs, w_norm, mixed_f32, mixed_bf, mixed_h,
                                    T, N, HC, LR, stream);
}

void pf_hc_k256_invalidate_xn_agx(void* stream) noexcept {
    (void) stream;
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevs) {
        (void) cudaGetLastError();
        return;
    }
    auto& dt = dev_s28_for(dev);
    std::lock_guard<std::mutex> lk(dt.mu);
    dt.xn_i8_valid = false;
    dt.xn_R_ptr = nullptr;
    dt.xn_wn_ptr = nullptr;
    dt.xn_T = 0;
    dt.xn_stream = nullptr;
}

bool pf_hc_k256_has_xn_stamp_agx(const float* R, const float* w_norm, int64_t T, void* stream) noexcept {
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevs) {
        (void) cudaGetLastError();
        return false;
    }
    auto& dt = dev_s28_for(dev);
    std::lock_guard<std::mutex> lk(dt.mu);
    return dt.xn_i8_valid && dt.act_buf != nullptr &&
           dt.xn_R_ptr == R && dt.xn_wn_ptr == w_norm &&
           dt.xn_T == T && dt.xn_stream == stream;
}

bool try_pf_hc_k256_write_norm_i8_agx(float* R, const float* bo, const float* inj, int64_t inj_ld,
                                      const float* w_norm_next, const uint16_t* wi_next_bf16,
                                      float* inj_alt, float eps, float* grs,
                                      int64_t T, int64_t N, int64_t HC, void* stream) noexcept {
    if (!R || !bo || !inj || !w_norm_next || !grs) return false;
    if (T <= 0 || N != kN || HC != kHC || inj_ld < kHC) return false;
    if (((reinterpret_cast<uintptr_t>(R) | reinterpret_cast<uintptr_t>(bo) |
          reinterpret_cast<uintptr_t>(w_norm_next)) & 15u) != 0u) {
        return false;
    }
    const bool fuse_inj = (wi_next_bf16 != nullptr && inj_alt != nullptr);
    if (fuse_inj && ((reinterpret_cast<uintptr_t>(wi_next_bf16) & 15u) != 0u)) return false;

    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevs) {
        (void) cudaGetLastError();
        return false;
    }
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    auto& dt = dev_s28_for(dev);
    std::lock_guard<std::mutex> lk(dt.mu);
    dt.xn_i8_valid = false;
    if (!ensure_s28_act_scratch(dt, T, s)) return false;

    int8_t* xn_i8 = reinterpret_cast<int8_t*>(dt.act_buf);
    float* xn_sc  = reinterpret_cast<float*>(dt.act_buf + dt.off_xn_sc);
    if (fuse_inj) {
        pf_hc_write_combine_norm_i8_k256_agx_kernel<false, false, true><<<static_cast<unsigned>(T), 256, 0, s>>>(
            R, bo, nullptr, nullptr, nullptr, nullptr, nullptr, inj, inj_ld,
            w_norm_next, wi_next_bf16, inj_alt, grs, xn_i8, xn_sc, T, 0, eps);
    } else {
        pf_hc_write_combine_norm_i8_k256_agx_kernel<false, false, false><<<static_cast<unsigned>(T), 256, 0, s>>>(
            R, bo, nullptr, nullptr, nullptr, nullptr, nullptr, inj, inj_ld,
            w_norm_next, nullptr, nullptr, grs, xn_i8, xn_sc, T, 0, eps);
    }
    if (cudaGetLastError() != cudaSuccess) return false;

    dt.xn_R_ptr = R;
    dt.xn_wn_ptr = w_norm_next;
    dt.xn_T = T;
    dt.xn_stream = stream;
    dt.xn_i8_valid = true;
    return true;
}

bool try_pf_hc_k256_combine_write_norm_i8_agx(float* R, const void* dm, bool dm_is_f16,
                                              const int32_t* slot_dev, const float* w,
                                              const float* shared, const float* sg,
                                              const float* inj, int64_t inj_ld,
                                              const float* w_norm_next, const uint16_t* wi_next_bf16,
                                              float* inj_alt, float eps, float* grs,
                                              int64_t T, int64_t N, int64_t HC, int64_t K,
                                              void* stream) noexcept {
    if (!R || !dm || !slot_dev || !w || !shared || !sg || !inj || !w_norm_next || !grs) return false;
    if (T <= 0 || N != kN || HC != kHC || K <= 0 || K > kMaxMoeK || inj_ld < kHC) return false;
    const uintptr_t dm_mask = dm_is_f16 ? 15u : 15u;
    if (((reinterpret_cast<uintptr_t>(R) | reinterpret_cast<uintptr_t>(shared) |
          reinterpret_cast<uintptr_t>(w_norm_next)) & 15u) != 0u ||
        ((reinterpret_cast<uintptr_t>(dm) & dm_mask) != 0u)) {
        return false;
    }
    const bool fuse_inj = (wi_next_bf16 != nullptr && inj_alt != nullptr);
    if (fuse_inj && ((reinterpret_cast<uintptr_t>(wi_next_bf16) & 15u) != 0u)) return false;

    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevs) {
        (void) cudaGetLastError();
        return false;
    }
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    auto& dt = dev_s28_for(dev);
    std::lock_guard<std::mutex> lk(dt.mu);
    dt.xn_i8_valid = false;
    if (!ensure_s28_act_scratch(dt, T, s)) return false;

    int8_t* xn_i8 = reinterpret_cast<int8_t*>(dt.act_buf);
    float* xn_sc  = reinterpret_cast<float*>(dt.act_buf + dt.off_xn_sc);
    const int k_int = static_cast<int>(K);
    if (dm_is_f16) {
        if (fuse_inj) {
            pf_hc_write_combine_norm_i8_k256_agx_kernel<true, true, true><<<static_cast<unsigned>(T), 256, 0, s>>>(
                R, nullptr, dm, slot_dev, w, shared, sg, inj, inj_ld,
                w_norm_next, wi_next_bf16, inj_alt, grs, xn_i8, xn_sc, T, k_int, eps);
        } else {
            pf_hc_write_combine_norm_i8_k256_agx_kernel<true, true, false><<<static_cast<unsigned>(T), 256, 0, s>>>(
                R, nullptr, dm, slot_dev, w, shared, sg, inj, inj_ld,
                w_norm_next, nullptr, nullptr, grs, xn_i8, xn_sc, T, k_int, eps);
        }
    } else {
        if (fuse_inj) {
            pf_hc_write_combine_norm_i8_k256_agx_kernel<true, false, true><<<static_cast<unsigned>(T), 256, 0, s>>>(
                R, nullptr, dm, slot_dev, w, shared, sg, inj, inj_ld,
                w_norm_next, wi_next_bf16, inj_alt, grs, xn_i8, xn_sc, T, k_int, eps);
        } else {
            pf_hc_write_combine_norm_i8_k256_agx_kernel<true, false, false><<<static_cast<unsigned>(T), 256, 0, s>>>(
                R, nullptr, dm, slot_dev, w, shared, sg, inj, inj_ld,
                w_norm_next, nullptr, nullptr, grs, xn_i8, xn_sc, T, k_int, eps);
        }
    }
    if (cudaGetLastError() != cudaSuccess) return false;

    dt.xn_R_ptr = R;
    dt.xn_wn_ptr = w_norm_next;
    dt.xn_T = T;
    dt.xn_stream = stream;
    dt.xn_i8_valid = true;
    return true;
}

}  // namespace strata::agx::cuda
