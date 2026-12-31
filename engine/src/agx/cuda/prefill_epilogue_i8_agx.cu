// src/agx/cuda/prefill_epilogue_i8_agx.cu - Fused GDN Output RMSNorm -> W8A8 (X_i8, X_sc) Epilogue,
// Clamped FP16 y Reader, Thread-Safe Per-Device Pre-Quant Side-Table, and Standalone W8A8 Consumer
// (`STRATA_GDN_Y_F16_NORM_I8=1` & `STRATA_PF_PRODUCER_EPILOGUE_I8=1`, default 0).
//
// Self-contained `-rdc=false` CUDA TU compiled into `strata_prefill`.
// Uses explicit IEEE PTX/CUDA intrinsics (`__fadd_rn`, `__fmul_rn`, `__fdiv_rn`, `fma.rn.f32`,
// `rsqrt.approx.f32`) so `-use_fast_math` on `strata_prefill` AGX TUs preserves strict 0-ULP
// (`memcmp == 0`) parity against upstream `gdn_out_norm_warp4_kernel` + `quant_f16_to_i8_rows_kernel`
// + `w8a8_rescale_i32_to_f32_kernel` across all finite, subnormal, overflow, Inf, and NaN inputs.

#include "strata/agx/cuda_capture_guard.hpp"
#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/env.hpp"
#include "strata/agx/env_prefill.hpp"
#include "strata/kernels/dequant_bf16.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <vector>

namespace strata::agx::cuda {
namespace {

constexpr int kMaxDevs = 32;
constexpr int kMaxPrequantSlots = 4;
constexpr size_t kMinVramFloorBytes = 600ull << 20;
constexpr int64_t kMaxWeightCacheBytes = 1ll << 30;  // 1 GiB cap (all 30 GDN ssm_out layers ~60 MiB/GPU)

inline size_t align256(size_t v) noexcept {
    return (v + 255u) & ~size_t(255u);
}

inline size_t align64k(size_t v) noexcept {
    return (v + 65535u) & ~size_t(65535u);
}

// =================================================================================================
// IEEE-Exact Device Helpers (matching upstream kernels.cu & gemm.cu bit-for-bit under -use_fast_math)
// =================================================================================================

__device__ __forceinline__ float ep_rsqrt_ieee(float x) {
    float r;
    asm("rsqrt.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float ep_fma_ieee(float a, float b, float c) {
    float r;
    asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c));
    return r;
}

__device__ __forceinline__ float ep_sigm_ieee(float x) {
    return __fdiv_rn(1.0f, __fadd_rn(1.0f, __expf(-x)));
}

__device__ __forceinline__ float ep_warp_sum_ieee(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
    }
    return v;
}

__device__ __forceinline__ unsigned ep_f16_nonfinite(uint16_t u) {
    return ((u & 0x7C00u) == 0x7C00u) ? 1u : 0u;
}

__device__ __forceinline__ unsigned ep_f16x2_nonfinite(uint32_t u) {
    return (((u & 0x7C00u) == 0x7C00u) || ((u & 0x7C000000u) == 0x7C000000u)) ? 1u : 0u;
}

// =================================================================================================
// 1. Single-Launch Fused GDN Out-Norm -> (y16_opt, X_i8, X_sc) Kernel (0-ULP memcmp == 0)
//    1 CTA = 1 token, 256 threads = 8 warps.
//    Fast register-resident path for HV=32, S=128 (4 heads/warp, 16 elems/thread, 64 B SMEM, 0 B ptxas reg-spills).
//    Supports BOTH FP32 y_f32 and clamped FP16 y_f16 inputs (`IS_F16_Y`).
// =================================================================================================

template <bool IS_F16_Y, bool WRITE_Y16>
__global__ void __launch_bounds__(256, 2)
pf_gdn_out_norm_i8_hv32_s128_kernel(const float* __restrict__ y_f32,
                                    const uint16_t* __restrict__ y_f16,
                                    const float* __restrict__ z,
                                    const float* __restrict__ gamma,
                                    float eps,
                                    uint16_t* __restrict__ y16_opt,
                                    int64_t ld16,
                                    int8_t* __restrict__ x_i8_out,
                                    float* __restrict__ x_sc_out) {
    constexpr int kHV = 32;
    constexpr int kS  = 128;
    constexpr int kZV = kHV * kS;  // 4096

    __shared__ float sm_amax[8];
    __shared__ unsigned sm_bad[8];

    const int64_t t = static_cast<int64_t>(blockIdx.x);
    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;   // 0..7
    const int lane  = tid & 31;   // 0..31

    const float g0 = __ldg(&gamma[lane + 0]);
    const float g1 = __ldg(&gamma[lane + 32]);
    const float g2 = __ldg(&gamma[lane + 64]);
    const float g3 = __ldg(&gamma[lane + 96]);

    float h_vals[4][4];
    float local_amax = 0.0f;
    unsigned local_bad = 0u;

#pragma unroll
    for (int hi = 0; hi < 4; ++hi) {
        const int head = warp * 4 + hi;
        const size_t base = static_cast<size_t>(t) * kZV + static_cast<size_t>(head) * kS + lane;

        float o0, o1, o2, o3;
        if constexpr (IS_F16_Y) {
            o0 = __half2float(__ushort_as_half(y_f16[base + 0]));
            o1 = __half2float(__ushort_as_half(y_f16[base + 32]));
            o2 = __half2float(__ushort_as_half(y_f16[base + 64]));
            o3 = __half2float(__ushort_as_half(y_f16[base + 96]));
        } else {
            o0 = y_f32[base + 0];
            o1 = y_f32[base + 32];
            o2 = y_f32[base + 64];
            o3 = y_f32[base + 96];
        }

        const float z0 = z[base + 0];
        const float z1 = z[base + 32];
        const float z2 = z[base + 64];
        const float z3 = z[base + 96];

        const float sp0 = ep_warp_sum_ieee(__fmul_rn(o0, o0));
        const float sp1 = ep_warp_sum_ieee(__fmul_rn(o1, o1));
        const float sp2 = ep_warp_sum_ieee(__fmul_rn(o2, o2));
        const float sp3 = ep_warp_sum_ieee(__fmul_rn(o3, o3));
        const float ss  = __fadd_rn(__fadd_rn(__fadd_rn(sp0, sp1), sp2), sp3);
        const float rn  = ep_rsqrt_ieee(ep_fma_ieee(ss, 1.0f / static_cast<float>(kS), eps));

        const float v0 = __fmul_rn(__fmul_rn(__fmul_rn(o0, rn), g0), ep_sigm_ieee(z0));
        const float v1 = __fmul_rn(__fmul_rn(__fmul_rn(o1, rn), g1), ep_sigm_ieee(z1));
        const float v2 = __fmul_rn(__fmul_rn(__fmul_rn(o2, rn), g2), ep_sigm_ieee(z2));
        const float v3 = __fmul_rn(__fmul_rn(__fmul_rn(o3, rn), g3), ep_sigm_ieee(z3));

        const __half h0 = __float2half_rn(v0);
        const __half h1 = __float2half_rn(v1);
        const __half h2 = __float2half_rn(v2);
        const __half h3 = __float2half_rn(v3);

        const uint16_t u0 = __half_as_ushort(h0);
        const uint16_t u1 = __half_as_ushort(h1);
        const uint16_t u2 = __half_as_ushort(h2);
        const uint16_t u3 = __half_as_ushort(h3);

        if constexpr (WRITE_Y16) {
            const size_t o16 = static_cast<size_t>(t) * static_cast<size_t>(ld16) +
                               static_cast<size_t>(head) * kS + lane;
            y16_opt[o16 + 0]  = u0;
            y16_opt[o16 + 32] = u1;
            y16_opt[o16 + 64] = u2;
            y16_opt[o16 + 96] = u3;
        }

        local_bad |= ep_f16_nonfinite(u0) | ep_f16_nonfinite(u1) |
                     ep_f16_nonfinite(u2) | ep_f16_nonfinite(u3);

        const float f0 = __half2float(h0);
        const float f1 = __half2float(h1);
        const float f2 = __half2float(h2);
        const float f3 = __half2float(h3);
        h_vals[hi][0] = f0;
        h_vals[hi][1] = f1;
        h_vals[hi][2] = f2;
        h_vals[hi][3] = f3;
        local_amax = fmaxf(local_amax, fmaxf(fmaxf(fabsf(f0), fabsf(f1)),
                                             fmaxf(fabsf(f2), fabsf(f3))));
    }

    // CTA-wide row amax & non-finite reduction (matches gemm.cu::quant_f16_to_i8_rows_kernel).
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        local_amax = fmaxf(local_amax, __shfl_xor_sync(0xffffffffu, local_amax, o));
    }
    const unsigned warp_bad = __any_sync(0xffffffffu, local_bad != 0u) ? 1u : 0u;
    if (lane == 0) {
        sm_amax[warp] = local_amax;
        sm_bad[warp]  = warp_bad;
    }
    __syncthreads();

    if (warp == 0) {
        float am = (lane < 8) ? sm_amax[lane] : 0.0f;
        const unsigned b = (lane < 8) ? sm_bad[lane] : 0u;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        }
        const unsigned row_bad = __any_sync(0xffffffffu, b != 0u) ? 1u : 0u;
        if (lane == 0) {
            sm_amax[0] = am;
            sm_bad[0]  = row_bad;
        }
    }
    __syncthreads();

    const bool nonfinite = (sm_bad[0] != 0u);
    const float row_amax = sm_amax[0];
    const float scale = nonfinite ? __int_as_float(0x7fc00000) : __fdiv_rn(row_amax, 127.0f);
    const float inv   = (!nonfinite && row_amax > 0.0f) ? __fdiv_rn(127.0f, row_amax) : 0.0f;
    if (tid == 0) x_sc_out[t] = scale;

    int8_t* const x_row = x_i8_out + static_cast<size_t>(t) * kZV;
#pragma unroll
    for (int hi = 0; hi < 4; ++hi) {
        const size_t off = static_cast<size_t>(warp * 4 + hi) * kS + lane;
        if (nonfinite) {
            x_row[off + 0]  = 0;
            x_row[off + 32] = 0;
            x_row[off + 64] = 0;
            x_row[off + 96] = 0;
        } else {
            x_row[off + 0]  = static_cast<int8_t>(max(-127, min(127, __float2int_rn(__fmul_rn(h_vals[hi][0], inv)))));
            x_row[off + 32] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(__fmul_rn(h_vals[hi][1], inv)))));
            x_row[off + 64] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(__fmul_rn(h_vals[hi][2], inv)))));
            x_row[off + 96] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(__fmul_rn(h_vals[hi][3], inv)))));
        }
    }
}

// Generic HV fallback (any hv >= 1, head_dim == 128) preserving exact 0-ULP semantics.
template <bool IS_F16_Y, bool WRITE_Y16>
__global__ void __launch_bounds__(256, 2)
pf_gdn_out_norm_i8_generic_s128_kernel(const float* __restrict__ y_f32,
                                       const uint16_t* __restrict__ y_f16,
                                       const float* __restrict__ z,
                                       const float* __restrict__ gamma,
                                       float eps,
                                       uint16_t* __restrict__ y16_opt,
                                       int64_t ld16,
                                       int8_t* __restrict__ x_i8_out,
                                       float* __restrict__ x_sc_out,
                                       int hv) {
    constexpr int kS = 128;
    __shared__ float sm_amax[8];
    __shared__ unsigned sm_bad[8];

    const int64_t t = static_cast<int64_t>(blockIdx.x);
    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int64_t zv = static_cast<int64_t>(hv) * kS;

    const float g0 = __ldg(&gamma[lane + 0]);
    const float g1 = __ldg(&gamma[lane + 32]);
    const float g2 = __ldg(&gamma[lane + 64]);
    const float g3 = __ldg(&gamma[lane + 96]);

    float local_amax = 0.0f;
    unsigned local_bad = 0u;

    for (int head = warp; head < hv; head += 8) {
        const size_t base = static_cast<size_t>(t) * static_cast<size_t>(zv) + static_cast<size_t>(head) * kS + lane;
        float o0, o1, o2, o3;
        if constexpr (IS_F16_Y) {
            o0 = __half2float(__ushort_as_half(y_f16[base + 0]));
            o1 = __half2float(__ushort_as_half(y_f16[base + 32]));
            o2 = __half2float(__ushort_as_half(y_f16[base + 64]));
            o3 = __half2float(__ushort_as_half(y_f16[base + 96]));
        } else {
            o0 = y_f32[base + 0];
            o1 = y_f32[base + 32];
            o2 = y_f32[base + 64];
            o3 = y_f32[base + 96];
        }
        const float z0 = z[base + 0], z1 = z[base + 32], z2 = z[base + 64], z3 = z[base + 96];
        const float sp0 = ep_warp_sum_ieee(__fmul_rn(o0, o0));
        const float sp1 = ep_warp_sum_ieee(__fmul_rn(o1, o1));
        const float sp2 = ep_warp_sum_ieee(__fmul_rn(o2, o2));
        const float sp3 = ep_warp_sum_ieee(__fmul_rn(o3, o3));
        const float ss  = __fadd_rn(__fadd_rn(__fadd_rn(sp0, sp1), sp2), sp3);
        const float rn  = ep_rsqrt_ieee(ep_fma_ieee(ss, 1.0f / static_cast<float>(kS), eps));

        const __half h0 = __float2half_rn(__fmul_rn(__fmul_rn(__fmul_rn(o0, rn), g0), ep_sigm_ieee(z0)));
        const __half h1 = __float2half_rn(__fmul_rn(__fmul_rn(__fmul_rn(o1, rn), g1), ep_sigm_ieee(z1)));
        const __half h2 = __float2half_rn(__fmul_rn(__fmul_rn(__fmul_rn(o2, rn), g2), ep_sigm_ieee(z2)));
        const __half h3 = __float2half_rn(__fmul_rn(__fmul_rn(__fmul_rn(o3, rn), g3), ep_sigm_ieee(z3)));

        const uint16_t u0 = __half_as_ushort(h0), u1 = __half_as_ushort(h1);
        const uint16_t u2 = __half_as_ushort(h2), u3 = __half_as_ushort(h3);
        if constexpr (WRITE_Y16) {
            const size_t o16 = static_cast<size_t>(t) * static_cast<size_t>(ld16) + static_cast<size_t>(head) * kS + lane;
            y16_opt[o16 + 0] = u0; y16_opt[o16 + 32] = u1; y16_opt[o16 + 64] = u2; y16_opt[o16 + 96] = u3;
        }
        local_bad |= ep_f16_nonfinite(u0) | ep_f16_nonfinite(u1) | ep_f16_nonfinite(u2) | ep_f16_nonfinite(u3);
        local_amax = fmaxf(local_amax, fmaxf(fmaxf(fabsf(__half2float(h0)), fabsf(__half2float(h1))),
                                             fmaxf(fabsf(__half2float(h2)), fabsf(__half2float(h3)))));
    }

#pragma unroll
    for (int o = 16; o > 0; o >>= 1) local_amax = fmaxf(local_amax, __shfl_xor_sync(0xffffffffu, local_amax, o));
    const unsigned warp_bad = __any_sync(0xffffffffu, local_bad != 0u) ? 1u : 0u;
    if (lane == 0) { sm_amax[warp] = local_amax; sm_bad[warp] = warp_bad; }
    __syncthreads();
    if (warp == 0) {
        float am = (lane < 8) ? sm_amax[lane] : 0.0f;
        const unsigned b = (lane < 8) ? sm_bad[lane] : 0u;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        const unsigned row_bad = __any_sync(0xffffffffu, b != 0u) ? 1u : 0u;
        if (lane == 0) { sm_amax[0] = am; sm_bad[0] = row_bad; }
    }
    __syncthreads();

    const bool nonfinite = (sm_bad[0] != 0u);
    const float row_amax = sm_amax[0];
    const float scale = nonfinite ? __int_as_float(0x7fc00000) : __fdiv_rn(row_amax, 127.0f);
    const float inv   = (!nonfinite && row_amax > 0.0f) ? __fdiv_rn(127.0f, row_amax) : 0.0f;
    if (tid == 0) x_sc_out[t] = scale;

    int8_t* const x_row = x_i8_out + static_cast<size_t>(t) * static_cast<size_t>(zv);
    for (int head = warp; head < hv; head += 8) {
        const size_t off = static_cast<size_t>(head) * kS + lane;
        if (nonfinite) {
            x_row[off + 0] = 0; x_row[off + 32] = 0; x_row[off + 64] = 0; x_row[off + 96] = 0;
        } else if constexpr (WRITE_Y16) {
            const size_t o16 = static_cast<size_t>(t) * static_cast<size_t>(ld16) + off;
            x_row[off + 0]  = static_cast<int8_t>(max(-127, min(127, __float2int_rn(__fmul_rn(__half2float(__ushort_as_half(y16_opt[o16 + 0])),  inv)))));
            x_row[off + 32] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(__fmul_rn(__half2float(__ushort_as_half(y16_opt[o16 + 32])), inv)))));
            x_row[off + 64] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(__fmul_rn(__half2float(__ushort_as_half(y16_opt[o16 + 64])), inv)))));
            x_row[off + 96] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(__fmul_rn(__half2float(__ushort_as_half(y16_opt[o16 + 96])), inv)))));
        } else {
            const size_t base = static_cast<size_t>(t) * static_cast<size_t>(zv) + off;
            float o0, o1, o2, o3;
            if constexpr (IS_F16_Y) {
                o0 = __half2float(__ushort_as_half(y_f16[base + 0]));
                o1 = __half2float(__ushort_as_half(y_f16[base + 32]));
                o2 = __half2float(__ushort_as_half(y_f16[base + 64]));
                o3 = __half2float(__ushort_as_half(y_f16[base + 96]));
            } else {
                o0 = y_f32[base + 0]; o1 = y_f32[base + 32]; o2 = y_f32[base + 64]; o3 = y_f32[base + 96];
            }
            const float z0 = z[base + 0], z1 = z[base + 32], z2 = z[base + 64], z3 = z[base + 96];
            const float sp0 = ep_warp_sum_ieee(__fmul_rn(o0, o0));
            const float sp1 = ep_warp_sum_ieee(__fmul_rn(o1, o1));
            const float sp2 = ep_warp_sum_ieee(__fmul_rn(o2, o2));
            const float sp3 = ep_warp_sum_ieee(__fmul_rn(o3, o3));
            const float ss  = __fadd_rn(__fadd_rn(__fadd_rn(sp0, sp1), sp2), sp3);
            const float rn  = ep_rsqrt_ieee(ep_fma_ieee(ss, 1.0f / static_cast<float>(kS), eps));
            const float f0 = __half2float(__float2half_rn(__fmul_rn(__fmul_rn(__fmul_rn(o0, rn), g0), ep_sigm_ieee(z0))));
            const float f1 = __half2float(__float2half_rn(__fmul_rn(__fmul_rn(__fmul_rn(o1, rn), g1), ep_sigm_ieee(z1))));
            const float f2 = __half2float(__float2half_rn(__fmul_rn(__fmul_rn(__fmul_rn(o2, rn), g2), ep_sigm_ieee(z2))));
            const float f3 = __half2float(__float2half_rn(__fmul_rn(__fmul_rn(__fmul_rn(o3, rn), g3), ep_sigm_ieee(z3))));
            x_row[off + 0]  = static_cast<int8_t>(max(-127, min(127, __float2int_rn(__fmul_rn(f0, inv)))));
            x_row[off + 32] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(__fmul_rn(f1, inv)))));
            x_row[off + 64] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(__fmul_rn(f2, inv)))));
            x_row[off + 96] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(__fmul_rn(f3, inv)))));
        }
    }
}

// =================================================================================================
// 2. Exact W8A8 Weight Row Quantizer & INT32 -> FP32 Rescale Kernels (0-ULP to gemm.cu:117 & :241)
// =================================================================================================

__global__ void __launch_bounds__(256, 2)
pf_ep_quant_f16_to_i8_rows_kernel(const __half* __restrict__ src, int8_t* __restrict__ dst,
                                  float* __restrict__ scales, int64_t rows, int64_t cols) {
    const int64_t r = static_cast<int64_t>(blockIdx.x);
    if (r >= rows) return;
    const __half* sr = src + r * cols;
    int8_t* dr = dst + r * cols;
    __shared__ float sm[8];
    __shared__ unsigned sm_bad[8];
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    if (cols == 2048 || cols == 4096) {
        const int n_u4 = (cols == 2048) ? 1 : 2;
        const uint4* sr8 = reinterpret_cast<const uint4*>(sr);
        uint2* dr8 = reinterpret_cast<uint2*>(dr);
        float v[16];
        float amax = 0.0f;
        unsigned bad = 0u;
#pragma unroll
        for (int k = 0; k < n_u4; ++k) {
            const uint4 raw = sr8[k * 256 + tid];
            bad |= ep_f16x2_nonfinite(raw.x) | ep_f16x2_nonfinite(raw.y) |
                   ep_f16x2_nonfinite(raw.z) | ep_f16x2_nonfinite(raw.w);
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
            const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
            const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
            v[k * 8 + 0] = f0.x; v[k * 8 + 1] = f0.y; v[k * 8 + 2] = f1.x; v[k * 8 + 3] = f1.y;
            v[k * 8 + 4] = f2.x; v[k * 8 + 5] = f2.y; v[k * 8 + 6] = f3.x; v[k * 8 + 7] = f3.y;
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const unsigned warp_bad = __any_sync(0xffffffffu, bad != 0u) ? 1u : 0u;
        if (lane == 0) { sm[warp] = amax; sm_bad[warp] = warp_bad; }
        __syncthreads();
        if (warp == 0) {
            amax = (lane < 8) ? sm[lane] : 0.0f;
            const unsigned b = (lane < 8) ? sm_bad[lane] : 0u;
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const unsigned row_bad = __any_sync(0xffffffffu, b != 0u) ? 1u : 0u;
            if (lane == 0) { sm[0] = amax; sm_bad[0] = row_bad; }
        }
        __syncthreads();
        const bool nonfinite = (sm_bad[0] != 0u);
        const float row_amax = sm[0];
        const float scale = nonfinite ? __int_as_float(0x7fc00000) : __fdiv_rn(row_amax, 127.0f);
        const float inv   = (!nonfinite && row_amax > 0.0f) ? __fdiv_rn(127.0f, row_amax) : 0.0f;
        if (tid == 0) scales[r] = scale;
#pragma unroll
        for (int k = 0; k < n_u4; ++k) {
            uint2 out = make_uint2(0u, 0u);
            if (!nonfinite) {
                char4 c0, c1;
                c0.x = static_cast<signed char>(max(-127, min(127, __float2int_rn(__fmul_rn(v[k * 8 + 0], inv)))));
                c0.y = static_cast<signed char>(max(-127, min(127, __float2int_rn(__fmul_rn(v[k * 8 + 1], inv)))));
                c0.z = static_cast<signed char>(max(-127, min(127, __float2int_rn(__fmul_rn(v[k * 8 + 2], inv)))));
                c0.w = static_cast<signed char>(max(-127, min(127, __float2int_rn(__fmul_rn(v[k * 8 + 3], inv)))));
                c1.x = static_cast<signed char>(max(-127, min(127, __float2int_rn(__fmul_rn(v[k * 8 + 4], inv)))));
                c1.y = static_cast<signed char>(max(-127, min(127, __float2int_rn(__fmul_rn(v[k * 8 + 5], inv)))));
                c1.z = static_cast<signed char>(max(-127, min(127, __float2int_rn(__fmul_rn(v[k * 8 + 6], inv)))));
                c1.w = static_cast<signed char>(max(-127, min(127, __float2int_rn(__fmul_rn(v[k * 8 + 7], inv)))));
                out.x = *reinterpret_cast<const uint32_t*>(&c0);
                out.y = *reinterpret_cast<const uint32_t*>(&c1);
            }
            dr8[k * 256 + tid] = out;
        }
        return;
    }

    float amax = 0.0f;
    unsigned bad = 0u;
    const int64_t cols2 = cols >> 1;
    const uint32_t* sr2u = reinterpret_cast<const uint32_t*>(sr);
    for (int64_t i = tid; i < cols2; i += blockDim.x) {
        const uint32_t raw = sr2u[i];
        bad |= ep_f16x2_nonfinite(raw);
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&raw));
        amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const unsigned warp_bad = __any_sync(0xffffffffu, bad != 0u) ? 1u : 0u;
    if (lane == 0) { sm[warp] = amax; sm_bad[warp] = warp_bad; }
    __syncthreads();
    if (warp == 0) {
        amax = (lane < 8) ? sm[lane] : 0.0f;
        const unsigned b = (lane < 8) ? sm_bad[lane] : 0u;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const unsigned row_bad = __any_sync(0xffffffffu, b != 0u) ? 1u : 0u;
        if (lane == 0) { sm[0] = amax; sm_bad[0] = row_bad; }
    }
    __syncthreads();
    const bool nonfinite = (sm_bad[0] != 0u);
    const float row_amax = sm[0];
    const float scale = nonfinite ? __int_as_float(0x7fc00000) : __fdiv_rn(row_amax, 127.0f);
    const float inv   = (!nonfinite && row_amax > 0.0f) ? __fdiv_rn(127.0f, row_amax) : 0.0f;
    if (tid == 0) scales[r] = scale;

    const int64_t cols4 = cols >> 2;
    const uint2* sr4 = reinterpret_cast<const uint2*>(sr);
    char4* dr4 = reinterpret_cast<char4*>(dr);
    for (int64_t i = tid; i < cols4; i += blockDim.x) {
        char4 out = make_char4(0, 0, 0, 0);
        if (!nonfinite) {
            const uint2 raw = sr4[i];
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
            out.x = static_cast<signed char>(max(-127, min(127, __float2int_rn(__fmul_rn(f0.x, inv)))));
            out.y = static_cast<signed char>(max(-127, min(127, __float2int_rn(__fmul_rn(f0.y, inv)))));
            out.z = static_cast<signed char>(max(-127, min(127, __float2int_rn(__fmul_rn(f1.x, inv)))));
            out.w = static_cast<signed char>(max(-127, min(127, __float2int_rn(__fmul_rn(f1.y, inv)))));
        }
        dr4[i] = out;
    }
}

__global__ void __launch_bounds__(256, 4)
pf_ep_w8a8_rescale_i32_to_f32_kernel(float* __restrict__ Y,
                                     const float* __restrict__ w_scale,
                                     const float* __restrict__ x_scale,
                                     int64_t T, int64_t N, int64_t ldy) {
    const int64_t n4 = N >> 2;
    const int64_t c4 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c4 >= n4) return;
    const float4 ws = reinterpret_cast<const float4*>(w_scale)[c4];
    for (int64_t t = static_cast<int64_t>(blockIdx.y); t < T; t += gridDim.y) {
        const float xs = x_scale[t];
        float* row = Y + t * ldy + (c4 << 2);
        const int4 iv = *reinterpret_cast<const int4*>(row);
        float4 fv;
        fv.x = __fmul_rn(__fmul_rn(static_cast<float>(iv.x), ws.x), xs);
        fv.y = __fmul_rn(__fmul_rn(static_cast<float>(iv.y), ws.y), xs);
        fv.z = __fmul_rn(__fmul_rn(static_cast<float>(iv.z), ws.z), xs);
        fv.w = __fmul_rn(__fmul_rn(static_cast<float>(iv.w), ws.w), xs);
        *reinterpret_cast<float4*>(row) = fv;
    }
}

// =================================================================================================
// 3. Per-Device Thread-Safe Pre-Quant Side-Table & Persistent W8A8 Weight Cache (Capture-Safe)
// =================================================================================================

struct PrequantSlot {
    uint8_t*    buf = nullptr;
    size_t      cap_bytes = 0;
    const void* x_key = nullptr;
    int64_t     T = 0;
    int64_t     K = 0;
    void*       stream = nullptr;
    int8_t*     x_i8 = nullptr;
    float*      x_sc = nullptr;
    uint64_t    use_seq = 0;
    bool        valid = false;
};

struct CachedWeightI8 {
    const void* w_blocks = nullptr;
    int         ggml_type = 0;
    int64_t     N = 0;
    int64_t     K = 0;
    uint64_t    weight_epoch = 0;
    uint8_t*    buf = nullptr;
    int8_t*     w_i8 = nullptr;
    float*      w_sc = nullptr;
    size_t      bytes = 0;
};

struct DeviceEpilogueState {
    std::mutex mu;
    PrequantSlot slots[kMaxPrequantSlots];
    uint64_t next_seq = 1;
    cublasHandle_t cublas_handle = nullptr;
    std::vector<CachedWeightI8> w_cache;
    int64_t w_cache_used = 0;
};

DeviceEpilogueState& dev_state(int dev) noexcept {
    static DeviceEpilogueState states[kMaxDevs];
    return states[dev];
}

int current_dev() noexcept {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevs) {
        (void) cudaGetLastError();
        return -1;
    }
    return dev;
}

bool ep_w8a8_arch_ok(int dev) noexcept {
    if (dev < 0 || dev >= kMaxDevs) return false;
    static std::atomic<int> ready[kMaxDevs];
    int v = ready[dev].load(std::memory_order_acquire);
    if (v == 0) {
        ScopedCaptureRelaxed guard;
        int major = 0, minor = 0;
        const bool ok = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                        (major > 7 || (major == 7 && minor >= 5));
        if (!ok) (void) cudaGetLastError();
        v = ok ? 1 : -1;
        ready[dev].store(v, std::memory_order_release);
    }
    return v > 0;
}

bool acquire_prequant_slot_buf(DeviceEpilogueState& st, void* stream, size_t x_i8_bytes, size_t x_sc_bytes,
                               int& slot_idx_out, int8_t*& x_i8_out, float*& x_sc_out) noexcept {
    const size_t need = x_i8_bytes + x_sc_bytes;
    int chosen = -1;
    for (int i = 0; i < kMaxPrequantSlots; ++i) {
        if (st.slots[i].stream == stream && st.slots[i].buf != nullptr) {
            chosen = i;
            break;
        }
    }
    if (chosen < 0) {
        for (int i = 0; i < kMaxPrequantSlots; ++i) {
            if (st.slots[i].buf == nullptr) {
                chosen = i;
                break;
            }
        }
    }
    if (chosen < 0) {
        uint64_t best_seq = UINT64_MAX;
        for (int i = 0; i < kMaxPrequantSlots; ++i) {
            if (!st.slots[i].valid && st.slots[i].use_seq < best_seq) {
                best_seq = st.slots[i].use_seq;
                chosen = i;
            }
        }
    }
    if (chosen < 0) {
        uint64_t best_seq = UINT64_MAX;
        for (int i = 0; i < kMaxPrequantSlots; ++i) {
            if (st.slots[i].use_seq < best_seq) {
                best_seq = st.slots[i].use_seq;
                chosen = i;
            }
        }
    }

    PrequantSlot& sl = st.slots[chosen];
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (sl.buf != nullptr && sl.stream != nullptr && sl.stream != stream) {
        if (strata::agx::cuda_is_capture_error(cudaSuccess, cs)) return false;
        (void) cudaStreamSynchronize(static_cast<cudaStream_t>(sl.stream));
    }
    if (sl.buf == nullptr || sl.cap_bytes < need) {
        if (strata::agx::cuda_is_capture_error(cudaSuccess, cs)) {
            return false;  // Never allocate/free inside CUDA Graph capture.
        }
        // Pre-size >= 16.25 MiB (covers T <= 4096, K = 4096) so later captured graphs never grow.
        const size_t min_prealloc = align64k(align256(4096ull * 4096ull) + align256(4096ull * sizeof(float)));
        const size_t alloc_bytes = align64k(std::max(need, min_prealloc));
        size_t free_vram = 0, total_vram = 0;
        if (cudaMemGetInfo(&free_vram, &total_vram) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        const size_t reserve = std::max<size_t>(kMinVramFloorBytes,
                                                static_cast<size_t>(std::max<int64_t>(0, strata::agx::pf_w8a8_reserve_bytes())));
        const size_t exact_alloc = align64k(need);
        const size_t extra_pre = (alloc_bytes > sl.cap_bytes) ? (alloc_bytes - sl.cap_bytes) : 0u;
        const size_t extra_exact = (exact_alloc > sl.cap_bytes) ? (exact_alloc - sl.cap_bytes) : 0u;
        if (free_vram <= extra_exact + reserve) return false;
        const size_t chosen_alloc = (free_vram > extra_pre + reserve) ? alloc_bytes : exact_alloc;
        if (sl.buf != nullptr) {
            (void) cudaStreamSynchronize(cs);
            (void) cudaFree(sl.buf);
            sl.buf = nullptr;
            sl.cap_bytes = 0;
            sl.valid = false;
        }
        if (cudaMalloc(reinterpret_cast<void**>(&sl.buf), chosen_alloc) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        sl.cap_bytes = chosen_alloc;
    }

    slot_idx_out = chosen;
    x_i8_out = reinterpret_cast<int8_t*>(sl.buf);
    x_sc_out = reinterpret_cast<float*>(sl.buf + x_i8_bytes);
    return true;
}

bool launch_gdn_out_norm_i8_kernel(const float* y_f32, const uint16_t* y_f16, const float* z,
                                   const float* gamma, float eps, uint16_t* y16_opt, int64_t ld16,
                                   int8_t* x_i8_out, float* x_sc_out,
                                   int64_t T, int hv, int head_dim, bool write_y16, cudaStream_t cs) noexcept {
    const bool is_f16_y = (y_f16 != nullptr);
    const int64_t eff_ld16 = (ld16 > 0) ? ld16 : static_cast<int64_t>(hv) * head_dim;
    const unsigned grid = static_cast<unsigned>(T);

    if (hv == 32 && head_dim == 128) {
        if (is_f16_y) {
            if (write_y16) {
                pf_gdn_out_norm_i8_hv32_s128_kernel<true, true><<<grid, 256, 0, cs>>>(
                    nullptr, y_f16, z, gamma, eps, y16_opt, eff_ld16, x_i8_out, x_sc_out);
            } else {
                pf_gdn_out_norm_i8_hv32_s128_kernel<true, false><<<grid, 256, 0, cs>>>(
                    nullptr, y_f16, z, gamma, eps, nullptr, eff_ld16, x_i8_out, x_sc_out);
            }
        } else {
            if (write_y16) {
                pf_gdn_out_norm_i8_hv32_s128_kernel<false, true><<<grid, 256, 0, cs>>>(
                    y_f32, nullptr, z, gamma, eps, y16_opt, eff_ld16, x_i8_out, x_sc_out);
            } else {
                pf_gdn_out_norm_i8_hv32_s128_kernel<false, false><<<grid, 256, 0, cs>>>(
                    y_f32, nullptr, z, gamma, eps, nullptr, eff_ld16, x_i8_out, x_sc_out);
            }
        }
        return cudaGetLastError() == cudaSuccess;
    }

    if (head_dim == 128 && hv > 0) {
        if (is_f16_y) {
            if (write_y16) {
                pf_gdn_out_norm_i8_generic_s128_kernel<true, true><<<grid, 256, 0, cs>>>(
                    nullptr, y_f16, z, gamma, eps, y16_opt, eff_ld16, x_i8_out, x_sc_out, hv);
            } else {
                pf_gdn_out_norm_i8_generic_s128_kernel<true, false><<<grid, 256, 0, cs>>>(
                    nullptr, y_f16, z, gamma, eps, nullptr, eff_ld16, x_i8_out, x_sc_out, hv);
            }
        } else {
            if (write_y16) {
                pf_gdn_out_norm_i8_generic_s128_kernel<false, true><<<grid, 256, 0, cs>>>(
                    y_f32, nullptr, z, gamma, eps, y16_opt, eff_ld16, x_i8_out, x_sc_out, hv);
            } else {
                pf_gdn_out_norm_i8_generic_s128_kernel<false, false><<<grid, 256, 0, cs>>>(
                    y_f32, nullptr, z, gamma, eps, nullptr, eff_ld16, x_i8_out, x_sc_out, hv);
            }
        }
        return cudaGetLastError() == cudaSuccess;
    }
    return false;
}

bool get_or_build_w8_entry(DeviceEpilogueState& st, int ggml_type, const void* w_blocks,
                           int64_t N, int64_t K, cudaStream_t cs,
                           const int8_t*& out_w_i8, const float*& out_w_sc) noexcept {
    const uint64_t cur_epoch = strata::agx::w8i8_kgrp_weight_epoch().load(std::memory_order_acquire);
    for (CachedWeightI8& e : st.w_cache) {
        if (e.w_blocks == w_blocks && e.ggml_type == ggml_type && e.N == N && e.K == K) {
            if (e.weight_epoch == cur_epoch) {
                out_w_i8 = e.w_i8;
                out_w_sc = e.w_sc;
                return true;
            }
            // Weight epoch changed (e.g. LoRA merge): refresh in-place outside CUDA Graph capture.
            if (strata::agx::cuda_is_capture_error(cudaSuccess, cs)) return false;
            uint16_t* tmp_f16 = nullptr;
            const size_t f16_bytes = static_cast<size_t>(N) * static_cast<size_t>(K) * sizeof(uint16_t);
            if (cudaMalloc(reinterpret_cast<void**>(&tmp_f16), f16_bytes) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            bool ok = false;
            try {
                strata::kernels::dequant_f16(ggml_type, w_blocks, 0, N, K, tmp_f16, cs);
                pf_ep_quant_f16_to_i8_rows_kernel<<<static_cast<unsigned>(N), 256, 0, cs>>>(
                    reinterpret_cast<const __half*>(tmp_f16), e.w_i8, e.w_sc, N, K);
                ok = (cudaGetLastError() == cudaSuccess) && (cudaStreamSynchronize(cs) == cudaSuccess);
            } catch (...) {
                (void) cudaGetLastError();
                ok = false;
            }
            (void) cudaFree(tmp_f16);
            if (!ok) return false;
            e.weight_epoch = cur_epoch;
            out_w_i8 = e.w_i8;
            out_w_sc = e.w_sc;
            return true;
        }
    }

    if (strata::agx::cuda_is_capture_error(cudaSuccess, cs)) return false;

    const size_t wi8_bytes = align256(static_cast<size_t>(N) * static_cast<size_t>(K));
    const size_t wsc_bytes = align256(static_cast<size_t>(N) * sizeof(float));
    const size_t entry_bytes = wi8_bytes + wsc_bytes;
    const size_t f16_bytes = static_cast<size_t>(N) * static_cast<size_t>(K) * sizeof(uint16_t);
    if (st.w_cache_used + static_cast<int64_t>(entry_bytes) > kMaxWeightCacheBytes) return false;

    size_t free_vram = 0, total_vram = 0;
    if (cudaMemGetInfo(&free_vram, &total_vram) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    const size_t reserve = std::max<size_t>(kMinVramFloorBytes,
                                            static_cast<size_t>(std::max<int64_t>(0, strata::agx::pf_w8a8_reserve_bytes())));
    if (free_vram <= entry_bytes + f16_bytes + reserve) return false;

    uint8_t* entry_buf = nullptr;
    uint16_t* tmp_f16 = nullptr;
    if (cudaMalloc(reinterpret_cast<void**>(&entry_buf), entry_bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (cudaMalloc(reinterpret_cast<void**>(&tmp_f16), f16_bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        (void) cudaFree(entry_buf);
        return false;
    }

    int8_t* const w_i8 = reinterpret_cast<int8_t*>(entry_buf);
    float* const w_sc = reinterpret_cast<float*>(entry_buf + wi8_bytes);
    bool ok = false;
    try {
        strata::kernels::dequant_f16(ggml_type, w_blocks, 0, N, K, tmp_f16, cs);
        pf_ep_quant_f16_to_i8_rows_kernel<<<static_cast<unsigned>(N), 256, 0, cs>>>(
            reinterpret_cast<const __half*>(tmp_f16), w_i8, w_sc, N, K);
        ok = (cudaGetLastError() == cudaSuccess) && (cudaStreamSynchronize(cs) == cudaSuccess);
    } catch (...) {
        (void) cudaGetLastError();
        ok = false;
    }
    (void) cudaFree(tmp_f16);
    if (!ok) {
        (void) cudaFree(entry_buf);
        return false;
    }

    CachedWeightI8 entry{};
    entry.w_blocks = w_blocks;
    entry.ggml_type = ggml_type;
    entry.N = N;
    entry.K = K;
    entry.weight_epoch = cur_epoch;
    entry.buf = entry_buf;
    entry.w_i8 = w_i8;
    entry.w_sc = w_sc;
    entry.bytes = entry_bytes;
    st.w_cache.push_back(entry);
    st.w_cache_used += static_cast<int64_t>(entry_bytes);
    out_w_i8 = w_i8;
    out_w_sc = w_sc;
    return true;
}

}  // namespace

bool pf_gdn_out_norm_i8_direct_agx(const float* y_f32, const uint16_t* y_f16, const float* z,
                                   const float* gamma, float eps, uint16_t* y16_opt, int64_t ld16,
                                   int8_t* x_i8_out, float* x_sc_out,
                                   int64_t T, int hv, int head_dim, bool write_y16, void* stream) noexcept {
    if ((y_f32 == nullptr) == (y_f16 == nullptr)) return false;
    if (z == nullptr || gamma == nullptr || x_i8_out == nullptr || x_sc_out == nullptr) return false;
    if (write_y16 && y16_opt == nullptr) return false;
    if (T <= 0 || hv <= 0 || head_dim != 128) return false;
    if (ld16 > 0 && ld16 < static_cast<int64_t>(hv) * head_dim) return false;

    return launch_gdn_out_norm_i8_kernel(
        y_f32, y_f16, z, gamma, eps, y16_opt, ld16, x_i8_out, x_sc_out,
        T, hv, head_dim, write_y16, static_cast<cudaStream_t>(stream));
}

inline bool ep_w8a8_env_eligible(int64_t T) noexcept {
    return T >= 16 && prefill_env().pf_gemm_w8a8_on && env().pf_w8i8_kgrp == 0;
}

bool try_pf_gdn_out_norm_i8_agx(const float* y_f32, const uint16_t* y_f16, const float* z,
                                const float* gamma, float eps, uint16_t* y16_opt, int64_t ld16,
                                int64_t T, int hv, int head_dim, bool write_y16, void* stream) noexcept {
    if (!env().gdn_y_f16_norm_i8 && !env().pf_producer_epilogue_i8) return false;
    if (!ep_w8a8_env_eligible(T)) {
        pf_invalidate_prequant_i8_agx(stream);
        return false;
    }
    if ((y_f32 == nullptr) == (y_f16 == nullptr)) return false;
    if (z == nullptr || gamma == nullptr || y16_opt == nullptr) return false;
    if (T <= 0 || hv <= 0 || head_dim != 128) return false;
    const int64_t K = static_cast<int64_t>(hv) * head_dim;
    if (ld16 > 0 && ld16 < K) return false;

    const int dev = current_dev();
    if (dev < 0) return false;

    const size_t x_i8_bytes = align256(static_cast<size_t>(T) * static_cast<size_t>(K));
    const size_t x_sc_bytes = align256(static_cast<size_t>(T) * sizeof(float));

    DeviceEpilogueState& st = dev_state(dev);
    std::lock_guard<std::mutex> lk(st.mu);

    // Invalidate any stale entry on this stream before publishing the new one.
    for (int i = 0; i < kMaxPrequantSlots; ++i) {
        if (st.slots[i].stream == stream) {
            st.slots[i].valid = false;
            st.slots[i].x_key = nullptr;
        }
    }

    int slot_idx = -1;
    int8_t* x_i8 = nullptr;
    float* x_sc = nullptr;
    if (!acquire_prequant_slot_buf(st, stream, x_i8_bytes, x_sc_bytes, slot_idx, x_i8, x_sc)) {
        return false;
    }

    const bool ok = launch_gdn_out_norm_i8_kernel(
        y_f32, y_f16, z, gamma, eps, y16_opt, ld16, x_i8, x_sc,
        T, hv, head_dim, write_y16, static_cast<cudaStream_t>(stream));
    if (!ok) return false;

    PrequantSlot& sl = st.slots[slot_idx];
    sl.x_key   = y16_opt;
    sl.T       = T;
    sl.K       = K;
    sl.stream  = stream;
    sl.x_i8    = x_i8;
    sl.x_sc    = x_sc;
    sl.use_seq = st.next_seq++;
    sl.valid   = true;
    if (env().gdn_y_f16_norm_i8) {
        static std::atomic<bool> s_logged_gdn{false};
        if (!s_logged_gdn.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr, "[strata-agx] gdn_y_f16_norm_i8: active (T=%lld, hv=%d, head_dim=%d, f16_y=%d)\n",
                         static_cast<long long>(T), hv, head_dim, y_f16 != nullptr ? 1 : 0);
        }
    }
    if (env().pf_producer_epilogue_i8) {
        static std::atomic<bool> s_logged_prod{false};
        if (!s_logged_prod.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr, "[strata-agx] pf_producer_epilogue_i8: active (T=%lld, hv=%d, head_dim=%d)\n",
                         static_cast<long long>(T), hv, head_dim);
        }
    }
    return true;
}

bool pf_lookup_prequant_i8_agx(const void* x_key, int64_t T, int64_t K, void* stream,
                               const int8_t** out_x_i8, const float** out_x_sc) noexcept {
    if (out_x_i8 != nullptr) *out_x_i8 = nullptr;
    if (out_x_sc != nullptr) *out_x_sc = nullptr;
    if (x_key == nullptr || out_x_i8 == nullptr || out_x_sc == nullptr || T <= 0 || K <= 0) return false;

    const int dev = current_dev();
    if (dev < 0) return false;

    DeviceEpilogueState& st = dev_state(dev);
    std::lock_guard<std::mutex> lk(st.mu);
    for (int i = 0; i < kMaxPrequantSlots; ++i) {
        PrequantSlot& sl = st.slots[i];
        if (sl.valid && sl.x_key == x_key && sl.T == T && sl.K == K && sl.stream == stream) {
            sl.use_seq = st.next_seq++;
            *out_x_i8 = sl.x_i8;
            *out_x_sc = sl.x_sc;
            return true;
        }
    }
    return false;
}

void pf_invalidate_prequant_i8_agx(void* stream) noexcept {
    const int dev = current_dev();
    if (dev < 0) return;
    DeviceEpilogueState& st = dev_state(dev);
    std::lock_guard<std::mutex> lk(st.mu);
    for (int i = 0; i < kMaxPrequantSlots; ++i) {
        if (stream == nullptr || st.slots[i].stream == stream) {
            st.slots[i].valid = false;
            st.slots[i].x_key = nullptr;
        }
    }
}

bool try_pf_gdn_prequant_ssm_out_agx(const void* x_key, int ggml_type, const void* w_blocks,
                                     float* y_out, int64_t T, int64_t N, int64_t K,
                                     void* stream) noexcept {
    if (!env().gdn_y_f16_norm_i8 && !env().pf_producer_epilogue_i8) return false;
    if (!ep_w8a8_env_eligible(T)) return false;
    if (x_key == nullptr || w_blocks == nullptr || y_out == nullptr) return false;
    if (T <= 0 || N <= 0 || K <= 0 || (N & 3) != 0 || (K & 3) != 0) return false;
    if (T > INT_MAX || N > INT_MAX || K > INT_MAX) return false;
    if ((reinterpret_cast<uintptr_t>(y_out) & 15u) != 0u) return false;
    if (!strata::kernels::dequant_bf16_supported(ggml_type)) return false;

    const int dev = current_dev();
    if (dev < 0 || !ep_w8a8_arch_ok(dev)) return false;

    const int8_t* x_i8 = nullptr;
    const float* x_sc = nullptr;
    if (!pf_lookup_prequant_i8_agx(x_key, T, K, stream, &x_i8, &x_sc)) return false;
    if (x_i8 == nullptr || x_sc == nullptr) return false;
    if (((reinterpret_cast<uintptr_t>(x_i8) | reinterpret_cast<uintptr_t>(x_sc)) & 15u) != 0u) {
        pf_invalidate_prequant_i8_agx(stream);
        return false;
    }

    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    DeviceEpilogueState& st = dev_state(dev);
    struct InvalidateOnExit {
        void* stream;
        bool active;
        ~InvalidateOnExit() noexcept {
            if (active) pf_invalidate_prequant_i8_agx(stream);
        }
    } inv_guard{stream, true};

    cublasHandle_t handle = nullptr;
    const int8_t* w_i8 = nullptr;
    const float* w_sc = nullptr;
    {
        std::lock_guard<std::mutex> lk(st.mu);
        if (st.cublas_handle == nullptr) {
            if (strata::agx::cuda_is_capture_error(cudaSuccess, cs)) {
                return false;
            }
            if (cublasCreate(&st.cublas_handle) != CUBLAS_STATUS_SUCCESS) {
                st.cublas_handle = nullptr;
                (void) cudaGetLastError();
                return false;
            }
        }
        handle = st.cublas_handle;
        if (!get_or_build_w8_entry(st, ggml_type, w_blocks, N, K, cs, w_i8, w_sc)) {
            return false;
        }
        if (cublasSetStream(handle, cs) != CUBLAS_STATUS_SUCCESS) {
            (void) cudaGetLastError();
            return false;
        }
        const int32_t i1 = 1, i0 = 0;
        const cublasStatus_t cst = cublasGemmEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N,
            static_cast<int>(N), static_cast<int>(T), static_cast<int>(K),
            &i1, w_i8, CUDA_R_8I, static_cast<int>(K),
            x_i8, CUDA_R_8I, static_cast<int>(K),
            &i0, y_out, CUDA_R_32I, static_cast<int>(N),
            CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT);
        if (cst != CUBLAS_STATUS_SUCCESS) {
            (void) cudaGetLastError();
            return false;
        }
    }

    const int64_t n4 = N >> 2;
    const dim3 grid(static_cast<unsigned>((n4 + 255) / 256),
                    static_cast<unsigned>(std::min<int64_t>(T, 65535)));
    pf_ep_w8a8_rescale_i32_to_f32_kernel<<<grid, 256, 0, cs>>>(y_out, w_sc, x_sc, T, N, N);
    const bool ok = (cudaGetLastError() == cudaSuccess);

    // Consume side-table entry so subsequent layers cannot read stale pre-quantized activations.
    inv_guard.active = true;
    return ok;
}

}  // namespace strata::agx::cuda
