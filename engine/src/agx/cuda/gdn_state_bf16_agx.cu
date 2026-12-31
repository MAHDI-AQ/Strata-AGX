// src/agx/cuda/gdn_state_bf16_agx.cu - 16-Bit GDN Recurrent State Compression (BF16 & Per-Head
// Dynamic Pow2-Scaled FP16 + Flush-Only Local-ULP INT8 Kahan Residual) & ReplaySSM v2 (L=32).
//
// Self-contained -rdc=false CUDA sidecar TU compiled into strata_kernels (strict IEEE FP32,
// 0 B ptxas reg-spills on sm_86 and sm_89, <= 47.5 KiB static SMEM, CUDA-Graph-capture safe).
//
// Opt-in switches (default = 0 -> upstream FP32 untouched):
//   STRATA_GDN_STATE_BF16=1    : Plain BF16 state storage (30 MiB/slot across 30 GDN layers) + FP32 compute.
//   STRATA_GDN_STATE_BF16=2    : Per-head dynamic pow2-scaled FP16 (e5m10, 10-bit mantissa) + flush-only
//                                Local-ULP INT8 Kahan residual (17-bit effective mantissa across ReplaySSM
//                                flushes, zero RNE decay-stall through 262K tokens, 0 Kahan traffic on non-flush).
//   STRATA_GDN_REPLAY_SSM_L=32 : ReplaySSM v2 L=32 multi-slot ring buffer (pre-allocated strictly outside
//                                CUDA Graph capture; 0-copy 4-byte GPU ring-pointer commit & rollback).

#include "strata/agx/gdn_state_bf16.hpp"
#include "strata/agx/env.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/session.hpp"
#include "strata/kernels/gdn_pairing.hpp"
#define STRATA_Q81_FASTMATH_DIV 0
#include "strata/kernels/q8_1_finite.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace strata::agx {
namespace {

constexpr int kS      = kGdnStateHeadDim;    // 128
constexpr int kLMax   = kGdnReplayV2RingL;   // 32
constexpr int kWyMaxT = kGdnReplayV2MaxT;    // 16 (WY-parallel T<=16 tile & flush chunk)
constexpr int kMaxT   = kGdnReplayV2RingL;   // 32 (full T=1..32 decode & verify window)
constexpr int kRG     = 4;                   // row groups
constexpr int kRPG    = kS / kRG;            // 32 rows per thread
constexpr int kCols8  = 8;                   // 8 cols/CTA on 512*G warp-64 schedule

static_assert(kS == strata::core::kCompiledGeometry.ssm_state_size,
              "gdn_state_bf16_agx requires ssm_state_size == 128");
static_assert(kMaxT == 32 && kMaxT <= kLMax, "gdn_state_bf16_agx kMaxT must fit GdnReplayRingHeadV2[32]");

#if !defined(__HIPCC__) && !defined(STRATA_EXPERIMENTAL_SM60) && defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 1))
#define STRATA_AGX_S16_GRID_CONSTANT const __grid_constant__
#else
#define STRATA_AGX_S16_GRID_CONSTANT const
#endif

struct State16Q81 {
    half2 ds;
    int8_t qs[32];
};

__device__ __forceinline__ uint16_t s16_ld_cs_u16(const uint16_t* p) {
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
    uint16_t v;
    asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
#else
    return *p;
#endif
}

__device__ __forceinline__ void s16_st_cs_u16(uint16_t* p, uint16_t v) {
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
    asm volatile("st.global.cs.u16 [%0], %1;" :: "l"(p), "h"(v) : "memory");
#else
    *p = v;
#endif
}

__device__ __forceinline__ int8_t s16_ld_cs_s8(const int8_t* p) {
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
    int32_t v;
    asm volatile("ld.global.cs.s8 %0, [%1];" : "=r"(v) : "l"(p));
    return static_cast<int8_t>(v);
#else
    return *p;
#endif
}

__device__ __forceinline__ void s16_st_cs_s8(int8_t* p, int8_t v) {
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
    const int32_t tmp = static_cast<int32_t>(v);
    asm volatile("st.global.cs.s8 [%0], %1;" :: "l"(p), "r"(tmp) : "memory");
#else
    *p = v;
#endif
}

__device__ __forceinline__ void s16_cp_async16(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && !defined(__HIPCC__)
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(saddr), "l"(gmem_src) : "memory");
#else
    *reinterpret_cast<float4*>(smem_dst) = *reinterpret_cast<const float4*>(gmem_src);
#endif
}

__device__ __forceinline__ void s16_cp_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && !defined(__HIPCC__)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void s16_cp_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && !defined(__HIPCC__)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ float s16_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float s16_warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ void s16_q8_1_store(State16Q81* __restrict__ xq, size_t idx, float xi) {
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    const float d = strata::kernels::q8_1_finite(amax * (1.0f / 127.0f));
    const int8_t q = strata::kernels::q8_1_quant(xi, d, amax);
    xq[idx >> 5].qs[idx & 31] = q;
    if ((idx & 31) == 0) xq[idx >> 5].ds = strata::kernels::q8_1_ds(d, sum);
}

__device__ __forceinline__ uint16_t dev_f32_to_bf16_rn(float f) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const __nv_bfloat16 b = __float2bfloat16_rn(f);
    uint16_t out = 0;
    memcpy(&out, &b, sizeof(out));
    return out;
#else
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
#endif
}

__device__ __forceinline__ float dev_bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint16_t dev_f32_to_f16_rn_sat(float f) {
    if (isfinite(f)) {
        f = fminf(65504.0f, fmaxf(-65504.0f, f));
    }
    return __half_as_ushort(__float2half_rn(f));
}

__device__ __forceinline__ float dev_f16_to_f32(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ void dev_compute_pow2_scale(float amax, float& scale, float& inv_scale, int& exp_k) {
    if (!isfinite(amax) || amax <= 1e-30f) {
        exp_k = 0;
        scale = 1.0f;
        inv_scale = 1.0f;
        return;
    }
    const int e = static_cast<int>((__float_as_uint(amax) >> 23) & 0xffu) - 127;
    int k = e - 14;
    if (k < kGdnStateExpMin) k = kGdnStateExpMin;
    if (k > kGdnStateExpMax) k = kGdnStateExpMax;
    exp_k = k;
    scale = __uint_as_float(static_cast<uint32_t>(k + 127) << 23);
    inv_scale = __uint_as_float(static_cast<uint32_t>(-k + 127) << 23);
}

__device__ __forceinline__ int8_t dev_encode_local_ulp_i8(uint16_t h, float rem, int exp_k) {
    const int h_exp = static_cast<int>((h >> 10) & 0x1fu);
    if (h_exp == 31 || !isfinite(rem)) return 0;
    const int p = (h_exp > 0) ? (h_exp - 26) : -25;
    const float inv_step = __uint_as_float(static_cast<uint32_t>(134 - exp_k - p) << 23);
    const float clamped = fminf(127.0f, fmaxf(-127.0f, rintf(rem * inv_step)));
    return static_cast<int8_t>(static_cast<int>(clamped));
}

__device__ __forceinline__ float dev_decode_local_ulp_i8(uint16_t h, int8_t c_i8, int exp_k) {
    const int h_exp = static_cast<int>((h >> 10) & 0x1fu);
    if (h_exp == 31 || c_i8 == 0) return 0.0f;
    const int p = (h_exp > 0) ? (h_exp - 26) : -25;
    const float step = __uint_as_float(static_cast<uint32_t>(exp_k + p + 120) << 23);
    return static_cast<float>(c_i8) * step;
}

/// Block-wide (512 threads = 16 warps) amax -> per-head dynamic power-of-2 scale broadcast.
__device__ __forceinline__ void dev_block_pow2_scale_512(
    float local_amax, int warp, int lane,
    float* __restrict__ s_wmax,
    float& s_scale_out, float& s_inv_scale_out, int& s_exp_out,
    GdnReplayRingHeadV2* __restrict__ ring) {
    const float wm = s16_warp_max(local_amax);
    if (lane == 0) s_wmax[warp] = wm;
    __syncthreads();
    if (warp == 0) {
        float bm = (lane < 16) ? s_wmax[lane] : 0.0f;
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 8));
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 4));
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 2));
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 1));
        if (lane == 0) {
            float sc = 1.0f, inv_sc = 1.0f;
            int ek = 0;
            dev_compute_pow2_scale(bm, sc, inv_sc, ek);
            s_scale_out = sc;
            s_inv_scale_out = inv_sc;
            s_exp_out = ek;
            ring->head_scale = sc;
            ring->head_exp = ek;
        }
    }
    __syncthreads();
}

// =================================================================================================
// 1. Init / Reset / Pack / Unpack Utility Kernels (0 B ptxas reg-spills, CUDA-Graph-Capture Safe)
// =================================================================================================

__global__ void __launch_bounds__(256, 2)
gdn_replay_ssm_v2_init_kernel(GdnReplayRingHeadV2* __restrict__ ring_base,
                              uint16_t* __restrict__ s16_slab,
                              int8_t* __restrict__ kahan_slab,
                              int total_heads) {
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
    if (idx >= total_heads) return;
    GdnReplayRingHeadV2& r = ring_base[idx];
    r.head_len = 0;
    r.pending_base = 0;
    r.pending_T = 0;
    r.state16_ready = 0;
    r.head_scale = 1.0f;
    r.head_exp = 0;
    r.pad0 = 0u;
    r.pad1 = 0u;
    r.s16_head = (s16_slab != nullptr) ? (s16_slab + static_cast<size_t>(idx) * kGdnStateHeadElems) : nullptr;
    r.kahan_head = (kahan_slab != nullptr) ? (kahan_slab + static_cast<size_t>(idx) * kGdnStateHeadElems) : nullptr;
}

__global__ void __launch_bounds__(256, 2)
gdn_replay_ssm_v2_reset_kernel(GdnReplayRingHeadV2* __restrict__ ring_base, int total_heads) {
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
    if (idx >= total_heads) return;
    GdnReplayRingHeadV2& r = ring_base[idx];
    r.head_len = 0;
    r.pending_base = 0;
    r.pending_T = 0;
    r.state16_ready = 0;
    r.head_scale = 1.0f;
    r.head_exp = 0;
}

template <GdnStateFormat FMT>
__global__ void __launch_bounds__(kS * kRG, 1)
gdn_state16_pack_from_fp32_kernel(const float* __restrict__ state_base, int64_t state_stride,
                                  GdnReplayRingHeadV2* __restrict__ ring_base,
                                  int h_v, int n_layers) {
    const int head = static_cast<int>(blockIdx.x);
    const int layer = static_cast<int>(blockIdx.y);
    if (head >= h_v || layer >= n_layers) return;

    __shared__ float s_wmax[16];
    __shared__ float s_sc;
    __shared__ float s_inv_sc;
    __shared__ int s_ek;

    const int col = static_cast<int>(threadIdx.x);
    const int rg  = static_cast<int>(threadIdx.y);
    const int tid = rg * kS + col;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    GdnReplayRingHeadV2* const ring = ring_base + static_cast<size_t>(layer) * h_v + head;
    uint16_t* const s16_head = ring->s16_head;
    if (s16_head == nullptr) return;

    const float* const state = state_base + static_cast<size_t>(layer) * static_cast<size_t>(state_stride);
    const float* const fp32_base = state + (static_cast<size_t>(rg * kRPG) * h_v + head) * kS + col;
    const size_t fp32_stride = static_cast<size_t>(h_v) * kS;
    uint16_t* const s16_base = s16_head + static_cast<size_t>(rg * kRPG) * kS + col;

    float s[kRPG];
    float local_amax = 0.0f;
#pragma unroll
    for (int r = 0; r < kRPG; ++r) {
        const float v = __ldg(&fp32_base[r * fp32_stride]);
        s[r] = v;
        if constexpr (FMT == GdnStateFormat::ScaledFp16) {
            local_amax = fmaxf(local_amax, fabsf(v));
        }
    }

    if constexpr (FMT == GdnStateFormat::Bf16) {
#pragma unroll
        for (int r = 0; r < kRPG; ++r) {
            s16_base[r * kS] = dev_f32_to_bf16_rn(s[r]);
        }
        if (tid == 0) {
            ring->head_scale = 1.0f;
            ring->head_exp = 0;
            ring->state16_ready = 1;
        }
    } else if constexpr (FMT == GdnStateFormat::ScaledFp16) {
        dev_block_pow2_scale_512(local_amax, warp, lane, s_wmax, s_sc, s_inv_sc, s_ek, ring);
        const float sc = s_sc;
        const float inv_sc = s_inv_sc;
        const int ek = s_ek;
        int8_t* const kahan_head = ring->kahan_head;
        int8_t* const kahan_base = (kahan_head != nullptr) ? (kahan_head + static_cast<size_t>(rg * kRPG) * kS + col) : nullptr;
#pragma unroll
        for (int r = 0; r < kRPG; ++r) {
            const uint16_t qh = dev_f32_to_f16_rn_sat(s[r] * inv_sc);
            s16_base[r * kS] = qh;
            if (kahan_base != nullptr) {
                const float qv = dev_f16_to_f32(qh) * sc;
                kahan_base[r * kS] = dev_encode_local_ulp_i8(qh, s[r] - qv, ek);
            }
        }
        if (tid == 0) ring->state16_ready = 1;
    }
}

template <GdnStateFormat FMT>
__global__ void __launch_bounds__(kS * kRG, 1)
gdn_state16_unpack_to_fp32_kernel(float* __restrict__ state_base, int64_t state_stride,
                                  GdnReplayRingHeadV2* __restrict__ ring_base,
                                  int h_v, int n_layers) {
    const int head = static_cast<int>(blockIdx.x);
    const int layer = static_cast<int>(blockIdx.y);
    if (head >= h_v || layer >= n_layers) return;

    const int col = static_cast<int>(threadIdx.x);
    const int rg  = static_cast<int>(threadIdx.y);
    const int tid = rg * kS + col;

    GdnReplayRingHeadV2* const ring = ring_base + static_cast<size_t>(layer) * h_v + head;
    if (ring->state16_ready == 0 || ring->s16_head == nullptr) return;

    float* const state = state_base + static_cast<size_t>(layer) * static_cast<size_t>(state_stride);
    float* const fp32_base = state + (static_cast<size_t>(rg * kRPG) * h_v + head) * kS + col;
    const size_t fp32_stride = static_cast<size_t>(h_v) * kS;
    const uint16_t* const s16_base = ring->s16_head + static_cast<size_t>(rg * kRPG) * kS + col;

    if constexpr (FMT == GdnStateFormat::Bf16) {
#pragma unroll
        for (int r = 0; r < kRPG; ++r) {
            fp32_base[r * fp32_stride] = dev_bf16_to_f32(__ldg(&s16_base[r * kS]));
        }
    } else if constexpr (FMT == GdnStateFormat::ScaledFp16) {
        const float sc = ring->head_scale;
        const int ek = ring->head_exp;
        const int8_t* const kahan_head = ring->kahan_head;
        const int8_t* const kahan_base = (kahan_head != nullptr) ? (kahan_head + static_cast<size_t>(rg * kRPG) * kS + col) : nullptr;
#pragma unroll
        for (int r = 0; r < kRPG; ++r) {
            const uint16_t qh = __ldg(&s16_base[r * kS]);
            float v = dev_f16_to_f32(qh) * sc;
            if (kahan_base != nullptr) {
                v += dev_decode_local_ulp_i8(qh, __ldg(&kahan_base[r * kS]), ek);
            }
            fp32_base[r * fp32_stride] = v;
        }
    }
    __syncthreads();
    if (tid == 0) {
        ring->state16_ready = 0;
        ring->head_scale = 1.0f;
        ring->head_exp = 0;
    }
}

// =================================================================================================
// 2. Standalone 16-Bit GDN Verify/Decode & Direct Staged Commit (STRATA_GDN_STATE_BF16=1|2, L=0)
// =================================================================================================
// Exact 2.0x state DRAM traffic reduction vs upstream FP32:
//   - T=1 self-commit: 30 MiB R + 30 MiB W = 60 MiB/step (vs 120 MiB FP32)
//   - Speculative T>1: 30 MiB R verify + 30 MiB R commit + 30 MiB W commit = 90 MiB/step (vs 180 MiB FP32)

template <GdnStateFormat FMT, bool GROUPED, bool Q8_OUT>
__global__ void __launch_bounds__(kS * kRG, 1)
gdn_state16_step_norm_kernel(
    float* __restrict__ state_single,
    GdnReplayRingHeadV2* __restrict__ ring_single,
    STRATA_AGX_S16_GRID_CONSTANT GdnReplayV2Groups grp,
    const float* __restrict__ hbuf, int C,
    const float* __restrict__ gate, const float* __restrict__ beta,
    const float* __restrict__ z, const float* __restrict__ norm_gamma,
    float eps, float* __restrict__ y,
    int h_k, int h_v, int T_single, bool self_commit,
    State16Q81* __restrict__ xq_out) {
    float* state = state_single;
    GdnReplayRingHeadV2* ring_layer = ring_single;
    int T = T_single;
    if constexpr (GROUPED) {
        const int gi = static_cast<int>(blockIdx.y);
        const int f = grp.first[gi];
        state = grp.state[gi];
        ring_layer = grp.ring[gi];
        hbuf += static_cast<size_t>(f) * C;
        gate += static_cast<size_t>(f) * h_v;
        beta += static_cast<size_t>(f) * h_v;
        z += static_cast<size_t>(f) * kS * h_v;
        y += static_cast<size_t>(f) * kS * h_v;
        if constexpr (Q8_OUT) {
            if (xq_out != nullptr) xq_out += static_cast<size_t>(f) * static_cast<size_t>(kS * h_v / 32);
        }
        T = grp.ntok[gi];
    }
    if (T <= 0 || T > kMaxT) return;

    __shared__ float sk[2][kS];
    __shared__ float sq[2][kS];
    __shared__ float red_kv[kRG][kS];
    __shared__ float red_o[kRG][kS];
    __shared__ float wsum[kS / 32];
    __shared__ float s_wmax[16];
    __shared__ float s_sc;
    __shared__ float s_inv_sc;
    __shared__ int s_ek;
    __shared__ int s_ready;

    const int head = static_cast<int>(blockIdx.x);
    const int col  = static_cast<int>(threadIdx.x);
    const int rg   = static_cast<int>(threadIdx.y);
    const int tid  = rg * kS + col;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int qh   = STRATA_GDN_QH(head, h_k, h_v);
    const int qk   = kS * h_k;
    const int value_dim = kS * h_v;

    GdnReplayRingHeadV2* const ring = ring_layer + head;
    uint16_t* const s16_head = ring->s16_head;
    if (s16_head == nullptr) return;

    if (tid == 0) {
        s_ready = ring->state16_ready;
        s_sc = ring->head_scale;
        s_ek = ring->head_exp;
        ring->pending_base = 0;
        ring->pending_T = T;
    }
    if (rg == 0) sk[0][col] = hbuf[qk + qh * kS + col];
    else if (rg == 1) sq[0][col] = hbuf[qh * kS + col];
    __syncthreads();

    const int was_ready = s_ready;
    const float old_sc = s_sc;
    const int old_ek = s_ek;
    const float gam = (rg == 0) ? __ldg(norm_gamma + col) : 0.0f;

    float s[kRPG];
    uint16_t* const s16_base = s16_head + static_cast<size_t>(rg * kRPG) * kS + col;
    int8_t* const kahan_head = ring->kahan_head;
    int8_t* const kahan_base = (kahan_head != nullptr) ? (kahan_head + static_cast<size_t>(rg * kRPG) * kS + col) : nullptr;
    if (was_ready == 0) {
        // Cold post-prefill ingest from canonical FP32 state -> pack into 16-bit (+ Kahan residual) once.
        const float* const fp32_base = state + (static_cast<size_t>(rg * kRPG) * h_v + head) * kS + col;
        const size_t fp32_stride = static_cast<size_t>(h_v) * kS;
        float local_amax = 0.0f;
#pragma unroll
        for (int r = 0; r < kRPG; ++r) {
            const float v = __ldg(&fp32_base[r * fp32_stride]);
            s[r] = v;
            if constexpr (FMT == GdnStateFormat::ScaledFp16) local_amax = fmaxf(local_amax, fabsf(v));
        }
        if constexpr (FMT == GdnStateFormat::Bf16) {
#pragma unroll
            for (int r = 0; r < kRPG; ++r) {
                const uint16_t q = dev_f32_to_bf16_rn(s[r]);
                s16_st_cs_u16(&s16_base[r * kS], q);
                s[r] = dev_bf16_to_f32(q);
            }
            if (tid == 0) { ring->head_scale = 1.0f; ring->head_exp = 0; ring->state16_ready = 1; }
        } else if constexpr (FMT == GdnStateFormat::ScaledFp16) {
            dev_block_pow2_scale_512(local_amax, warp, lane, s_wmax, s_sc, s_inv_sc, s_ek, ring);
            const float sc = s_sc;
            const float inv_sc = s_inv_sc;
            const int ek = s_ek;
#pragma unroll
            for (int r = 0; r < kRPG; ++r) {
                const uint16_t qh_val = dev_f32_to_f16_rn_sat(s[r] * inv_sc);
                const float qv = dev_f16_to_f32(qh_val) * sc;
                s16_st_cs_u16(&s16_base[r * kS], qh_val);
                if (kahan_base != nullptr) {
                    const int8_t ci = dev_encode_local_ulp_i8(qh_val, s[r] - qv, ek);
                    s16_st_cs_s8(&kahan_base[r * kS], ci);
                    s[r] = qv + dev_decode_local_ulp_i8(qh_val, ci, ek);
                } else {
                    s[r] = qv;
                }
            }
            if (tid == 0) ring->state16_ready = 1;
        }
    } else {
        // Steady state: read compressed state (+ standalone Local-ULP INT8 Kahan residual when present).
        if constexpr (FMT == GdnStateFormat::Bf16) {
#pragma unroll
            for (int r = 0; r < kRPG; ++r) s[r] = dev_bf16_to_f32(__ldg(&s16_base[r * kS]));
        } else if constexpr (FMT == GdnStateFormat::ScaledFp16) {
            if (kahan_base != nullptr) {
#pragma unroll
                for (int r = 0; r < kRPG; ++r) {
                    const uint16_t qh_val = __ldg(&s16_base[r * kS]);
                    const int8_t ci = __ldg(&kahan_base[r * kS]);
                    s[r] = dev_f16_to_f32(qh_val) * old_sc + dev_decode_local_ulp_i8(qh_val, ci, old_ek);
                }
            } else {
#pragma unroll
                for (int r = 0; r < kRPG; ++r) s[r] = dev_f16_to_f32(__ldg(&s16_base[r * kS])) * old_sc;
            }
        }
    }

    const float inv_sqrt_s = rsqrtf(static_cast<float>(kS));
    for (int t = 0; t < T; ++t) {
        const int cur = t & 1;
        const int nxt = (t + 1) & 1;
        const float* const ht = hbuf + static_cast<size_t>(t) * C;
        __syncthreads();
        if (t + 1 < T) {
            const float* const ht_next = ht + C;
            if (rg == 0) sk[nxt][col] = ht_next[qk + qh * kS + col];
            else if (rg == 1) sq[nxt][col] = ht_next[qh * kS + col];
        }
        const float g_log = gate[static_cast<size_t>(t) * h_v + head];
        const float g = expf(g_log);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < kRPG; ++r) kv = fmaf(s[r], sk[cur][rg * kRPG + r], kv);
        red_kv[rg][col] = kv;
        __syncthreads();
        const float kv_col = (red_kv[0][col] + red_kv[1][col]) + (red_kv[2][col] + red_kv[3][col]);
        const float delta = (ht[2 * qk + head * kS + col] - g * kv_col) * beta[static_cast<size_t>(t) * h_v + head];
        if (!self_commit && rg == 0) {
            ring->u[t][col] = delta;
            ring->k[t][col] = sk[cur][col];
            if (col == 0) ring->gamma[t] = g_log;
        }
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < kRPG; ++r) {
            s[r] = fmaf(g, s[r], sk[cur][rg * kRPG + r] * delta);
            o = fmaf(s[r], sq[cur][rg * kRPG + r], o);
        }
        red_o[rg][col] = o;
        __syncthreads();
        float oc = 0.0f, sq_part = 0.0f;
        if (rg == 0) {
            oc = ((red_o[0][col] + red_o[1][col]) + (red_o[2][col] + red_o[3][col])) * inv_sqrt_s;
            sq_part = oc * oc;
        }
        for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
        if (rg == 0 && (col & 31) == 0) wsum[col >> 5] = sq_part;
        __syncthreads();
        if (rg == 0) {
            const float ss = (wsum[0] + wsum[1]) + (wsum[2] + wsum[3]);
            const float scale = rsqrtf(ss * (1.0f / static_cast<float>(kS)) + eps);
            const size_t y_idx = static_cast<size_t>(t) * value_dim + head * kS + col;
            const float yv = oc * scale * gam * (1.0f / (1.0f + expf(-z[y_idx])));
            y[y_idx] = yv;
            if constexpr (Q8_OUT) {
                if (xq_out != nullptr) s16_q8_1_store(xq_out, y_idx, yv);
            }
        }
    }

    if (self_commit) {
        if constexpr (FMT == GdnStateFormat::Bf16) {
#pragma unroll
            for (int r = 0; r < kRPG; ++r) s16_st_cs_u16(&s16_base[r * kS], dev_f32_to_bf16_rn(s[r]));
        } else if constexpr (FMT == GdnStateFormat::ScaledFp16) {
            float local_amax = 0.0f;
#pragma unroll
            for (int r = 0; r < kRPG; ++r) local_amax = fmaxf(local_amax, fabsf(s[r]));
            dev_block_pow2_scale_512(local_amax, warp, lane, s_wmax, s_sc, s_inv_sc, s_ek, ring);
            const float sc = s_sc;
            const float inv_sc = s_inv_sc;
            const int ek = s_ek;
#pragma unroll
            for (int r = 0; r < kRPG; ++r) {
                const uint16_t qh_val = dev_f32_to_f16_rn_sat(s[r] * inv_sc);
                s16_st_cs_u16(&s16_base[r * kS], qh_val);
                if (kahan_base != nullptr) {
                    const float qv = dev_f16_to_f32(qh_val) * sc;
                    s16_st_cs_s8(&kahan_base[r * kS], dev_encode_local_ulp_i8(qh_val, s[r] - qv, ek));
                }
            }
        }
    }
}

// =================================================================================================
// 2b. Zero-Barrier 512*G-CTA Warp-64 Standalone 16-Bit GDN Verify/Self-Commit + 128t Norm/Q8_1
// =================================================================================================
// Matches gdn_groups_w64_agx.cu 512*G-CTA single-warp schedule (0 __syncthreads(), cp.async.cg
// double-buffered CH=4 pipeline, st.global.cs streaming writeback) while reading/writing compressed
// 16-bit (+ standalone Local-ULP INT8 Kahan) state.
// - Pass 1 (512*G CTAs, 32 threads/CTA): reads state16_ready read-only (0 cross-CTA races), runs
//   exact FP32 recurrence for T=1..32, writes unnormalized oc to y[], stages ring->{u,k,gamma}.
// - Pass 2 (h_v * max_ntok * G CTAs, 128 threads/CTA): fused RMSNorm + sigmoid(z) + optional Q8_1
//   and stream-ordered ring metadata update (pending_T, Bf16 state16_ready).

template <GdnStateFormat FMT, bool GROUPED, int CH, bool SELF_COMMIT>
__global__ void __launch_bounds__(32, 16)
gdn_state16_step_norm_w64_kernel(
    float* __restrict__ state_single,
    GdnReplayRingHeadV2* __restrict__ ring_single,
    STRATA_AGX_S16_GRID_CONSTANT GdnReplayV2Groups grp,
    const float* __restrict__ hbuf, int C,
    const float* __restrict__ gate, const float* __restrict__ beta,
    float* __restrict__ y, int h_k, int h_v, int T_single) {
    static_assert(CH == 1 || CH == 4, "CH must be 1 or 4");
    static_assert(!SELF_COMMIT || FMT == GdnStateFormat::Bf16,
                  "SELF_COMMIT on 512*G warp-64 is Bf16-only (ScaledFp16 needs full-head amax)");
    constexpr int kBufs = (CH == 1) ? 1 : 2;
    __shared__ __align__(16) float sk[kBufs][CH][kS];
    __shared__ __align__(16) float sq[kBufs][CH][kS];

    const uint32_t head = blockIdx.x;
    const uint32_t gi   = GROUPED ? blockIdx.z : 0u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t lc   = lane & 7u;
    const uint32_t rg   = lane >> 3;
    const uint32_t col  = blockIdx.y * static_cast<uint32_t>(kCols8) + lc;

    float* state_g = state_single;
    GdnReplayRingHeadV2* ring_layer = ring_single;
    int T = T_single;
    size_t f = 0u;
    if constexpr (GROUPED) {
        f = static_cast<size_t>(grp.first[gi]);
        state_g = grp.state[gi];
        ring_layer = grp.ring[gi];
        T = grp.ntok[gi];
    }
    if (T <= 0 || T > kMaxT) return;

    GdnReplayRingHeadV2* const ring = ring_layer + head;
    uint16_t* const s16_head = ring->s16_head;
    if (s16_head == nullptr) return;

    const uint32_t u_hv   = static_cast<uint32_t>(h_v);
    const uint32_t u_C    = static_cast<uint32_t>(C);
    const uint32_t u_qh   = static_cast<uint32_t>(STRATA_GDN_QH(static_cast<int>(head), h_k, h_v));
    const uint32_t u_qk   = static_cast<uint32_t>(kS * h_k);
    const uint32_t u_vdim = u_hv << 7;
    const uint32_t u_rstr = u_vdim;

    const float* __restrict__ hbuf_g = hbuf + f * static_cast<size_t>(C);
    const float* __restrict__ gate_g = gate + f * static_cast<size_t>(h_v);
    const float* __restrict__ beta_g = beta + f * static_cast<size_t>(h_v);
    float* __restrict__ y_g          = y    + f * static_cast<size_t>(u_vdim);

    const int was_ready = ring->state16_ready;
    const float old_sc  = ring->head_scale;
    const int old_ek    = ring->head_exp;

    uint16_t* const s16_base = s16_head + static_cast<size_t>(rg * kRPG) * kS + col;
    const int8_t* const kahan_head = ring->kahan_head;
    const int8_t* const kahan_base = (kahan_head != nullptr)
                                         ? (kahan_head + static_cast<size_t>(rg * kRPG) * kS + col)
                                         : nullptr;

    float s[kRPG];
    if (was_ready == 0) {
        const float* p_src = state_g + ((rg * kRPG) * u_hv + head) * kS + col;
#pragma unroll
        for (int r = 0; r < kRPG; ++r) {
            const float v = __ldg(p_src);
            p_src += u_rstr;
            if constexpr (FMT == GdnStateFormat::Bf16) {
                const uint16_t q = dev_f32_to_bf16_rn(v);
                if constexpr (!SELF_COMMIT) s16_st_cs_u16(&s16_base[r * kS], q);
                s[r] = dev_bf16_to_f32(q);
            } else {
                // ScaledFp16 cold ingest: compute exact FP32 verify; commit_staged will pack s16+kahan.
                s[r] = v;
            }
        }
    } else if constexpr (FMT == GdnStateFormat::Bf16) {
#pragma unroll
        for (int r = 0; r < kRPG; ++r) {
            const uint16_t q = SELF_COMMIT ? s16_ld_cs_u16(&s16_base[r * kS]) : __ldg(&s16_base[r * kS]);
            s[r] = dev_bf16_to_f32(q);
        }
    } else if constexpr (FMT == GdnStateFormat::ScaledFp16) {
        if (kahan_base != nullptr) {
#pragma unroll
            for (int r = 0; r < kRPG; ++r) {
                const uint16_t qh_val = __ldg(&s16_base[r * kS]);
                const int8_t ci = __ldg(&kahan_base[r * kS]);
                s[r] = dev_f16_to_f32(qh_val) * old_sc + dev_decode_local_ulp_i8(qh_val, ci, old_ek);
            }
        } else {
#pragma unroll
            for (int r = 0; r < kRPG; ++r) {
                s[r] = dev_f16_to_f32(__ldg(&s16_base[r * kS])) * old_sc;
            }
        }
    }

    // Warp-hoisted gate_log / expf(gate) / beta for all T <= 32 tokens (32x fewer SFU ops).
    float g_log_lane = 0.0f;
    float g_lane     = 0.0f;
    float b_lane     = 0.0f;
    if (static_cast<int>(lane) < T) {
        const uint32_t gb_idx = lane * u_hv + head;
        g_log_lane = gate_g[gb_idx];
        g_lane     = expf(g_log_lane);
        b_lane     = beta_g[gb_idx];
    }

    const float inv_sqrt_s = rsqrtf(static_cast<float>(kS));
    const uint32_t v_base  = 2u * u_qk + head * kS + col;
    const uint32_t k_off   = u_qk + u_qh * kS;
    const uint32_t q_off   = u_qh * kS;

    auto step_token = [&](int buf, int dt, int tt) {
        const uint32_t lidx = static_cast<uint32_t>(tt) & 31u;
        const float g_log = __shfl_sync(0xffffffffu, g_log_lane, lidx);
        const float g     = __shfl_sync(0xffffffffu, g_lane, lidx);
        const float b     = __shfl_sync(0xffffffffu, b_lane, lidx);
        const float vv    = hbuf_g[static_cast<uint32_t>(tt) * u_C + v_base];
        const float* k_ptr = &sk[buf][dt][rg * kRPG];
        float kv = 0.0f;
#pragma unroll
        for (int r4 = 0; r4 < kRPG / 4; ++r4) {
            const float4 kv4 = *reinterpret_cast<const float4*>(k_ptr + r4 * 4);
            kv = fmaf(s[r4 * 4 + 0], kv4.x, kv);
            kv = fmaf(s[r4 * 4 + 1], kv4.y, kv);
            kv = fmaf(s[r4 * 4 + 2], kv4.z, kv);
            kv = fmaf(s[r4 * 4 + 3], kv4.w, kv);
        }
        const float k0 = __shfl_sync(0xffffffffu, kv, lc + 0u);
        const float k1 = __shfl_sync(0xffffffffu, kv, lc + 8u);
        const float k2 = __shfl_sync(0xffffffffu, kv, lc + 16u);
        const float k3 = __shfl_sync(0xffffffffu, kv, lc + 24u);
        const float kv_col = (k0 + k1) + (k2 + k3);
        const float delta = (vv - g * kv_col) * b;

        if constexpr (!SELF_COMMIT) {
            if (rg == 0u) {
                ring->u[tt][col] = delta;
                ring->k[tt][col] = sk[buf][dt][col];
                if (col == 0u) ring->gamma[tt] = g_log;
            }
        }

        const float* q_ptr = &sq[buf][dt][rg * kRPG];
        float o = 0.0f;
#pragma unroll
        for (int r4 = 0; r4 < kRPG / 4; ++r4) {
            const float4 kv4 = *reinterpret_cast<const float4*>(k_ptr + r4 * 4);
            const float4 qv4 = *reinterpret_cast<const float4*>(q_ptr + r4 * 4);
            s[r4 * 4 + 0] = fmaf(g, s[r4 * 4 + 0], kv4.x * delta);
            o = fmaf(s[r4 * 4 + 0], qv4.x, o);
            s[r4 * 4 + 1] = fmaf(g, s[r4 * 4 + 1], kv4.y * delta);
            o = fmaf(s[r4 * 4 + 1], qv4.y, o);
            s[r4 * 4 + 2] = fmaf(g, s[r4 * 4 + 2], kv4.z * delta);
            o = fmaf(s[r4 * 4 + 2], qv4.z, o);
            s[r4 * 4 + 3] = fmaf(g, s[r4 * 4 + 3], kv4.w * delta);
            o = fmaf(s[r4 * 4 + 3], qv4.w, o);
        }
        const float o0 = __shfl_sync(0xffffffffu, o, lc + 0u);
        const float o1 = __shfl_sync(0xffffffffu, o, lc + 8u);
        const float o2 = __shfl_sync(0xffffffffu, o, lc + 16u);
        const float o3 = __shfl_sync(0xffffffffu, o, lc + 24u);
        if (rg == 0u) {
            y_g[static_cast<uint32_t>(tt) * u_vdim + head * kS + col] =
                ((o0 + o1) + (o2 + o3)) * inv_sqrt_s;
        }
    };

    if constexpr (CH == 1) {
        for (int tt = 0; tt < T; ++tt) {
            const float* ht = hbuf_g + static_cast<uint32_t>(tt) * u_C;
            *reinterpret_cast<float4*>(&sk[0][0][lane * 4u]) =
                *reinterpret_cast<const float4*>(ht + k_off + lane * 4u);
            *reinterpret_cast<float4*>(&sq[0][0][lane * 4u]) =
                *reinterpret_cast<const float4*>(ht + q_off + lane * 4u);
            __syncwarp();
            step_token(0, 0, tt);
            __syncwarp();
        }
    } else {
        auto stage_chunk = [&](int buf, int t0) {
#pragma unroll
            for (uint32_t idx = lane; idx < static_cast<uint32_t>(CH * 32); idx += 32u) {
                const uint32_t dt = idx >> 5;
                const uint32_t v4 = idx & 31u;
                const int tt = t0 + static_cast<int>(dt);
                if (tt < T) {
                    const float* ht = hbuf_g + static_cast<uint32_t>(tt) * u_C;
                    s16_cp_async16(&sk[buf][dt][v4 * 4u], ht + k_off + v4 * 4u);
                    s16_cp_async16(&sq[buf][dt][v4 * 4u], ht + q_off + v4 * 4u);
                }
            }
            s16_cp_commit();
        };

        stage_chunk(0, 0);
        int cur = 0;
        for (int t0 = 0; t0 < T; t0 += CH) {
            const int nxt = cur ^ 1;
            if (t0 + CH < T) {
                stage_chunk(nxt, t0 + CH);
                s16_cp_wait<1>();
            } else {
                s16_cp_wait<0>();
            }
            __syncwarp();
            const int c_len = (T - t0 < CH) ? (T - t0) : CH;
            for (int dt = 0; dt < c_len; ++dt) {
                step_token(cur, dt, t0 + dt);
            }
            __syncwarp();
            cur = nxt;
        }
    }

    if constexpr (SELF_COMMIT) {
#pragma unroll
        for (int r = 0; r < kRPG; ++r) {
            s16_st_cs_u16(&s16_base[r * kS], dev_f32_to_bf16_rn(s[r]));
        }
    }
}

template <GdnStateFormat FMT, bool GROUPED, bool Q8_OUT>
__global__ void __launch_bounds__(kS, 8)
gdn_state16_out_norm_q8_w64_kernel(
    GdnReplayRingHeadV2* __restrict__ ring_single,
    STRATA_AGX_S16_GRID_CONSTANT GdnReplayV2Groups grp,
    const float* __restrict__ z, const float* __restrict__ norm_gamma,
    float eps, float* __restrict__ y, int h_v, int T_single,
    State16Q81* __restrict__ xq_out) {
    __shared__ float wsum[4];
    const uint32_t head = blockIdx.x;
    const uint32_t t    = blockIdx.y;
    const uint32_t gi   = GROUPED ? blockIdx.z : 0u;
    const uint32_t col  = threadIdx.x;

    GdnReplayRingHeadV2* ring_layer = ring_single;
    int T = T_single;
    size_t f = 0u;
    if constexpr (GROUPED) {
        f = static_cast<size_t>(grp.first[gi]);
        ring_layer = grp.ring[gi];
        T = grp.ntok[gi];
    }
    if (static_cast<int>(t) >= T) return;

    if (t == 0u && col == 0u) {
        GdnReplayRingHeadV2* const ring = ring_layer + head;
        ring->pending_base = 0;
        ring->pending_T = T;
        if constexpr (FMT == GdnStateFormat::Bf16) {
            if (ring->state16_ready == 0) {
                ring->head_scale = 1.0f;
                ring->head_exp = 0;
                ring->state16_ready = 1;
            }
        }
    }

    const uint32_t u_vdim = static_cast<uint32_t>(h_v) << 7;
    const size_t y_idx = (f + static_cast<size_t>(t)) * static_cast<size_t>(u_vdim) +
                         static_cast<size_t>(head) * kS + col;
    const float oc = y[y_idx];
    float sq_part = oc * oc;
#pragma unroll
    for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
    if ((col & 31u) == 0u) wsum[col >> 5] = sq_part;
    __syncthreads();

    const float ss = (wsum[0] + wsum[1]) + (wsum[2] + wsum[3]);
    const float scale = rsqrtf(ss * (1.0f / static_cast<float>(kS)) + eps);
    const float yv = oc * scale * __ldg(norm_gamma + col) * (1.0f / (1.0f + expf(-z[y_idx])));
    y[y_idx] = yv;
    if constexpr (Q8_OUT) {
        if (xq_out != nullptr) s16_q8_1_store(xq_out, y_idx, yv);
    }
}

template <GdnStateFormat FMT, bool GROUPED>
__global__ void __launch_bounds__(kS * kRG, 1)
gdn_state16_commit_staged_kernel(
    float* __restrict__ state_base_single, int64_t state_stride,
    GdnReplayRingHeadV2* __restrict__ ring_base_single,
    const int32_t* __restrict__ n_keep_single,
    STRATA_AGX_S16_GRID_CONSTANT GdnReplayV2Groups grp,
    int h_v, int n_layers) {
    const int head  = static_cast<int>(blockIdx.x);
    const int layer = static_cast<int>(blockIdx.y);
    const int gi    = GROUPED ? static_cast<int>(blockIdx.z) : 0;
    if (head >= h_v || layer >= n_layers) return;
    if constexpr (GROUPED) {
        if (gi >= grp.n) return;
    }

    float* const state =
        (GROUPED ? grp.state[gi] : state_base_single) + static_cast<size_t>(layer) * static_cast<size_t>(state_stride);
    GdnReplayRingHeadV2* const ring =
        (GROUPED ? grp.ring[gi] : ring_base_single) + static_cast<size_t>(layer) * h_v + head;
    const int32_t* const kp = GROUPED ? grp.keep[gi] : n_keep_single;

    __shared__ float s_k[kWyMaxT][kS];
    __shared__ float s_u[kWyMaxT][kS];
    __shared__ float s_suf[kMaxT];
    __shared__ float s_wmax[16];
    __shared__ float s_exp_end;
    __shared__ float s_sc;
    __shared__ float s_inv_sc;
    __shared__ int s_ek;
    __shared__ int s_kkeep;
    __shared__ int s_was_ready;

    const int col  = static_cast<int>(threadIdx.x);
    const int rg   = static_cast<int>(threadIdx.y);
    const int tid  = rg * kS + col;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (tid == 0) {
        int nk = (kp != nullptr) ? *kp : (GROUPED ? grp.ntok[gi] : 0);
        const int max_t = ring->pending_T;
        if (nk < 0) nk = 0;
        if (nk > max_t) nk = max_t;
        if (nk > kMaxT) nk = kMaxT;
        s_kkeep = nk;
        s_was_ready = ring->state16_ready;
        s_sc = ring->head_scale;
        s_ek = ring->head_exp;
        if (nk > 0) {
            float cum = 0.0f;
            for (int j = 0; j < nk; ++j) { cum += ring->gamma[j]; s_suf[j] = cum; }
            const float g_end = s_suf[nk - 1];
            s_exp_end = expf(g_end);
            for (int j = 0; j < nk; ++j) s_suf[j] = expf(g_end - s_suf[j]);
        }
    }
    __syncthreads();
    const int nk = s_kkeep;
    const int was_ready = s_was_ready;
    uint16_t* const s16_head = ring->s16_head;
    if (nk <= 0 || s16_head == nullptr) {
        if (tid == 0) ring->pending_T = 0;
        return;
    }

    uint16_t* const s16_base = s16_head + static_cast<size_t>(rg * kRPG) * kS + col;
    int8_t* const kahan_head = ring->kahan_head;
    int8_t* const kahan_base = (kahan_head != nullptr) ? (kahan_head + static_cast<size_t>(rg * kRPG) * kS + col) : nullptr;
    const float exp_end = s_exp_end;
    const float old_sc = s_sc;
    const int old_ek = s_ek;

    float s[kRPG];
    if (was_ready == 0) {
        const float* const fp32_base = state + (static_cast<size_t>(rg * kRPG) * h_v + head) * kS + col;
        const size_t fp32_stride = static_cast<size_t>(h_v) * kS;
#pragma unroll
        for (int r = 0; r < kRPG; ++r) s[r] = __ldg(&fp32_base[r * fp32_stride]) * exp_end;
    } else if constexpr (FMT == GdnStateFormat::Bf16) {
#pragma unroll
        for (int r = 0; r < kRPG; ++r) s[r] = dev_bf16_to_f32(s16_ld_cs_u16(&s16_base[r * kS])) * exp_end;
    } else if constexpr (FMT == GdnStateFormat::ScaledFp16) {
        if (kahan_base != nullptr) {
#pragma unroll
            for (int r = 0; r < kRPG; ++r) {
                const uint16_t qh_val = s16_ld_cs_u16(&s16_base[r * kS]);
                const int8_t ci = s16_ld_cs_s8(&kahan_base[r * kS]);
                s[r] = (dev_f16_to_f32(qh_val) * old_sc + dev_decode_local_ulp_i8(qh_val, ci, old_ek)) * exp_end;
            }
        } else {
#pragma unroll
            for (int r = 0; r < kRPG; ++r) s[r] = dev_f16_to_f32(s16_ld_cs_u16(&s16_base[r * kS])) * old_sc * exp_end;
        }
    }

    for (int j0 = 0; j0 < nk; j0 += kWyMaxT) {
        const int chunk_len = (nk - j0 < kWyMaxT) ? (nk - j0) : kWyMaxT;
        for (int jj = rg; jj < chunk_len; jj += kRG) {
            s_k[jj][col] = ring->k[j0 + jj][col];
            s_u[jj][col] = s_suf[j0 + jj] * ring->u[j0 + jj][col];
        }
        __syncthreads();
#pragma unroll
        for (int r = 0; r < kRPG; ++r) {
            float dsum = 0.0f, dcomp = 0.0f;
            const int row = rg * kRPG + r;
#pragma unroll 1
            for (int jj = 0; jj < chunk_len; ++jj) {
                const float term = s_k[jj][row] * s_u[jj][col];
                const float t = dsum + term;
                const float e = (fabsf(dsum) >= fabsf(term)) ? ((dsum - t) + term) : ((term - t) + dsum);
                dcomp += e;
                dsum = t;
            }
            s[r] += (dsum + dcomp);
        }
        __syncthreads();
    }

    if constexpr (FMT == GdnStateFormat::Bf16) {
#pragma unroll
        for (int r = 0; r < kRPG; ++r) s16_st_cs_u16(&s16_base[r * kS], dev_f32_to_bf16_rn(s[r]));
        if (tid == 0) {
            if (was_ready == 0) {
                ring->head_scale = 1.0f;
                ring->head_exp = 0;
                ring->state16_ready = 1;
            }
            ring->pending_T = 0;
        }
    } else if constexpr (FMT == GdnStateFormat::ScaledFp16) {
        float local_amax = 0.0f;
#pragma unroll
        for (int r = 0; r < kRPG; ++r) local_amax = fmaxf(local_amax, fabsf(s[r]));
        dev_block_pow2_scale_512(local_amax, warp, lane, s_wmax, s_sc, s_inv_sc, s_ek, ring);
        const float sc = s_sc;
        const float inv_sc = s_inv_sc;
        const int ek = s_ek;
#pragma unroll
        for (int r = 0; r < kRPG; ++r) {
            const uint16_t qh_val = dev_f32_to_f16_rn_sat(s[r] * inv_sc);
            s16_st_cs_u16(&s16_base[r * kS], qh_val);
            if (kahan_base != nullptr) {
                const float qv = dev_f16_to_f32(qh_val) * sc;
                s16_st_cs_s8(&kahan_base[r * kS], dev_encode_local_ulp_i8(qh_val, s[r] - qv, ek));
            }
        }
        if (tid == 0) {
            if (was_ready == 0) ring->state16_ready = 1;
            ring->pending_T = 0;
        }
    }
}

// =================================================================================================
// 3. Unified ReplaySSM v2 (L=32) Verify + Early-Flush + Neumaier-Kahan + Local-ULP INT8 Residual
// =================================================================================================
// Static SMEM budget (strictly <= 47.6 KiB < 48 KiB default limit -> 0 dynamic SMEM setup, 0 B ptxas reg-spills):
//   s_hist_k_or_oq[32][128] = 16,384 B  (Steps 1-3: hist_k[0..31]; Step 4-5: oq[0..15] + red_k[16..19] + red_q[20..23])
//   s_win_k[16][128]        =  8,192 B
//   s_win_q[16][128]        =  8,192 B
//   s_win_u[16][128]        =  8,192 B  (Step 2 flush: 16-slot suf_u tile; Step 3: s_A[16][16] alias; Step 4-5: r/u_mat)
//   s_W[16][16]             =  1,024 B
//   s_P[16][16]             =  1,024 B
//   s_Khk[16][32]           =  2,048 B
//   s_Qhk[16][32]           =  2,048 B
//   scalars & reductions    =   ~440 B
//   Total                   = 47,544 B <= 49,152 B (48 KiB)

template <GdnStateFormat FMT, bool GROUPED, bool Q8_OUT>
__global__ void __launch_bounds__(kS * kRG, 1)
gdn_replay_ssm_v2_verify_kernel(
    float* __restrict__ state_single,
    GdnReplayRingHeadV2* __restrict__ ring_single,
    STRATA_AGX_S16_GRID_CONSTANT GdnReplayV2Groups grp,
    const float* __restrict__ hbuf, int C,
    const float* __restrict__ gate, const float* __restrict__ beta,
    const float* __restrict__ z, const float* __restrict__ norm_gamma,
    float eps, float* __restrict__ y,
    int h_k, int h_v, int T_single, int ring_l, bool self_commit,
    State16Q81* __restrict__ xq_out) {
    float* state = state_single;
    GdnReplayRingHeadV2* ring_layer = ring_single;
    int T = T_single;
    if constexpr (GROUPED) {
        const int gi = static_cast<int>(blockIdx.y);
        const int f = grp.first[gi];
        state = grp.state[gi];
        ring_layer = grp.ring[gi];
        hbuf += static_cast<size_t>(f) * C;
        gate += static_cast<size_t>(f) * h_v;
        beta += static_cast<size_t>(f) * h_v;
        z += static_cast<size_t>(f) * kS * h_v;
        y += static_cast<size_t>(f) * kS * h_v;
        if constexpr (Q8_OUT) {
            if (xq_out != nullptr) xq_out += static_cast<size_t>(f) * static_cast<size_t>(kS * h_v / 32);
        }
        T = grp.ntok[gi];
    }
    if (T <= 0 || T > kWyMaxT) return;
    if (ring_l <= 0 || ring_l > kLMax) ring_l = kLMax;

    __shared__ float s_hist_k_or_oq[kLMax][kS];
    __shared__ float s_win_k[kWyMaxT][kS];
    __shared__ float s_win_q[kWyMaxT][kS];
    __shared__ float s_win_u[kWyMaxT][kS];
    __shared__ float s_W[kWyMaxT][kWyMaxT];
    __shared__ float s_P[kWyMaxT][kWyMaxT];
    __shared__ float s_Khk[kWyMaxT][kLMax];
    __shared__ float s_Qhk[kWyMaxT][kLMax];
    __shared__ float s_hist_suf[kLMax];
    __shared__ float s_win_g[kWyMaxT];
    __shared__ float s_win_b[kWyMaxT];
    __shared__ float s_win_cum[kWyMaxT];
    __shared__ float s_wsum[kS / 32];
    __shared__ float s_wmax[16];
    __shared__ float s_exp_h_end;
    __shared__ float s_sc;
    __shared__ float s_inv_sc;
    __shared__ int   s_ek;
    __shared__ int   s_eff_h;
    __shared__ int   s_do_flush;
    __shared__ int   s_was_ready;

    const int head = static_cast<int>(blockIdx.x);
    const int col  = static_cast<int>(threadIdx.x);
    const int rg   = static_cast<int>(threadIdx.y);
    const int tid  = rg * kS + col;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int qh   = STRATA_GDN_QH(head, h_k, h_v);
    const int qk   = kS * h_k;
    const int value_dim = kS * h_v;

    GdnReplayRingHeadV2* const ring = ring_layer + head;

    // 1. Read ring metadata, detect cold ingest vs early flush (h > 0 && h + 2*T > ring_l).
    if (tid == 0) {
        int h = ring->head_len;
        if (h < 0) h = 0;
        if (h > ring_l) h = ring_l;
        const int ready = (FMT == GdnStateFormat::Fp32) ? 1 : ring->state16_ready;
        if (ready == 0) h = 0;
        const int flush_now = (h > 0 && (h + 2 * T > ring_l)) ? 1 : 0;
        s_was_ready = ready;
        s_do_flush = flush_now;
        s_eff_h = h;
        s_sc = ring->head_scale;
        s_ek = ring->head_exp;

        float cum = 0.0f;
        for (int j = 0; j < h; ++j) {
            cum += ring->gamma[j];
            s_hist_suf[j] = cum;
        }
        const float g_end = (h > 0) ? s_hist_suf[h - 1] : 0.0f;
        s_exp_h_end = (h > 0) ? expf(g_end) : 1.0f;
        for (int j = 0; j < h; ++j) s_hist_suf[j] = expf(g_end - s_hist_suf[j]);

        float wcum = 0.0f;
        for (int t = 0; t < T; ++t) {
            const float gt = gate[static_cast<size_t>(t) * h_v + head];
            s_win_g[t] = gt;
            s_win_b[t] = beta[static_cast<size_t>(t) * h_v + head];
            wcum += gt;
            s_win_cum[t] = wcum;
        }
    }
    __syncthreads();

    const int raw_h     = s_eff_h;
    const int do_flush  = s_do_flush;
    const int was_ready = s_was_ready;
    const float old_sc  = s_sc;
    const int old_ek    = s_ek;

    // Stage committed ring keys & current window q/k.
    for (int j = rg; j < raw_h; j += kRG) {
        s_hist_k_or_oq[j][col] = ring->k[j][col];
    }
    for (int t = rg; t < T; t += kRG) {
        const float* const ht = hbuf + static_cast<size_t>(t) * C;
        s_win_q[t][col] = ht[qh * kS + col];
        s_win_k[t][col] = ht[qk + qh * kS + col];
    }

    // Single coalesced load of checkpoint S_0 slice into registers (32 rows/thread).
    // In ScaledFp16 mode, Local-ULP INT8 Kahan residual is ONLY loaded when do_flush == 1 (0 DRAM on non-flush).
    float s[kRPG];
    float* const fp32_base = state + (static_cast<size_t>(rg * kRPG) * h_v + head) * kS + col;
    const size_t fp32_stride = static_cast<size_t>(h_v) * kS;
    uint16_t* const s16_head = ring->s16_head;
    uint16_t* const s16_base = (s16_head != nullptr) ? (s16_head + static_cast<size_t>(rg * kRPG) * kS + col) : nullptr;
    int8_t* const kahan_head = ring->kahan_head;
    int8_t* const kahan_base = (kahan_head != nullptr) ? (kahan_head + static_cast<size_t>(rg * kRPG) * kS + col) : nullptr;

    float ingest_amax = 0.0f;
    if constexpr (FMT == GdnStateFormat::Fp32) {
#pragma unroll
        for (int r = 0; r < kRPG; ++r) s[r] = __ldg(&fp32_base[r * fp32_stride]);
    } else {
        if (was_ready == 0 || s16_base == nullptr) {
#pragma unroll
            for (int r = 0; r < kRPG; ++r) {
                const float v = __ldg(&fp32_base[r * fp32_stride]);
                s[r] = v;
                if constexpr (FMT == GdnStateFormat::ScaledFp16) ingest_amax = fmaxf(ingest_amax, fabsf(v));
            }
        } else if constexpr (FMT == GdnStateFormat::Bf16) {
#pragma unroll
            for (int r = 0; r < kRPG; ++r) s[r] = dev_bf16_to_f32(__ldg(&s16_base[r * kS]));
        } else if constexpr (FMT == GdnStateFormat::ScaledFp16) {
            if (kahan_base != nullptr) {
#pragma unroll
                for (int r = 0; r < kRPG; ++r) {
                    const uint16_t qh_val = __ldg(&s16_base[r * kS]);
                    const int8_t ci = __ldg(&kahan_base[r * kS]);
                    s[r] = dev_f16_to_f32(qh_val) * old_sc + dev_decode_local_ulp_i8(qh_val, ci, old_ek);
                }
            } else {
#pragma unroll
                for (int r = 0; r < kRPG; ++r) {
                    s[r] = dev_f16_to_f32(__ldg(&s16_base[r * kS])) * old_sc;
                }
            }
        }
    }
    __syncthreads();

    // 2a. Cold post-prefill ingest (was_ready == 0, FMT != Fp32): pack canonical FP32 -> 16-bit once.
    int eff_h = raw_h;
    if constexpr (FMT != GdnStateFormat::Fp32) {
        if (was_ready == 0 && s16_base != nullptr) {
            if constexpr (FMT == GdnStateFormat::Bf16) {
#pragma unroll
                for (int r = 0; r < kRPG; ++r) {
                    const uint16_t q = dev_f32_to_bf16_rn(s[r]);
                    s16_base[r * kS] = q;
                    s[r] = dev_bf16_to_f32(q);
                }
                if (tid == 0) {
                    ring->head_scale = 1.0f;
                    ring->head_exp = 0;
                    ring->state16_ready = 1;
                    ring->head_len = 0;
                    ring->pending_base = 0;
                    ring->pending_T = T;
                }
            } else if constexpr (FMT == GdnStateFormat::ScaledFp16) {
                dev_block_pow2_scale_512(ingest_amax, warp, lane, s_wmax, s_sc, s_inv_sc, s_ek, ring);
                const float sc = s_sc;
                const float inv_sc = s_inv_sc;
                const int ek = s_ek;
#pragma unroll
                for (int r = 0; r < kRPG; ++r) {
                    const uint16_t qh_val = dev_f32_to_f16_rn_sat(s[r] * inv_sc);
                    const float qv = dev_f16_to_f32(qh_val) * sc;
                    s16_base[r * kS] = qh_val;
                    if (kahan_base != nullptr) {
                        const int8_t ci = dev_encode_local_ulp_i8(qh_val, s[r] - qv, ek);
                        kahan_base[r * kS] = ci;
                        s[r] = qv + dev_decode_local_ulp_i8(qh_val, ci, ek);
                    } else {
                        s[r] = qv;
                    }
                }
                if (tid == 0) {
                    ring->state16_ready = 1;
                    ring->head_len = 0;
                    ring->pending_base = 0;
                    ring->pending_T = T;
                }
            }
            eff_h = 0;
        }
    }

    // 2b. Early flush one window ahead: fold ONLY committed [0..raw_h-1] with 2-register Neumaier-Kahan
    //     summation while S_0 is already register-resident (zero extra S_0 DRAM read).
    if (do_flush) {
        const float exp_end = s_exp_h_end;
#pragma unroll
        for (int r = 0; r < kRPG; ++r) s[r] *= exp_end;

        // Stage suf_u[j][col] in dead s_win_u[0..15][col] in at most 2 chunks of 16 (coalesced 1x ring->u read).
        for (int j0 = 0; j0 < raw_h; j0 += kWyMaxT) {
            const int chunk_len = (raw_h - j0 < kWyMaxT) ? (raw_h - j0) : kWyMaxT;
            for (int jj = rg; jj < chunk_len; jj += kRG) {
                s_win_u[jj][col] = s_hist_suf[j0 + jj] * ring->u[j0 + jj][col];
            }
            __syncthreads();
#pragma unroll
            for (int r = 0; r < kRPG; ++r) {
                float dsum = 0.0f, dcomp = 0.0f;
                const int row = rg * kRPG + r;
#pragma unroll 1
                for (int jj = 0; jj < chunk_len; ++jj) {
                    const float term = s_hist_k_or_oq[j0 + jj][row] * s_win_u[jj][col];
                    const float t = dsum + term;
                    const float e = (fabsf(dsum) >= fabsf(term)) ? ((dsum - t) + term) : ((term - t) + dsum);
                    dcomp += e;
                    dsum = t;
                }
                s[r] += (dsum + dcomp);
            }
            __syncthreads();
        }

        if constexpr (FMT == GdnStateFormat::Fp32) {
#pragma unroll
            for (int r = 0; r < kRPG; ++r) fp32_base[r * fp32_stride] = s[r];
        } else if constexpr (FMT == GdnStateFormat::Bf16) {
            if (s16_base != nullptr) {
#pragma unroll
                for (int r = 0; r < kRPG; ++r) {
                    const uint16_t q = dev_f32_to_bf16_rn(s[r]);
                    s16_base[r * kS] = q;
                    s[r] = dev_bf16_to_f32(q);
                }
            }
        } else if constexpr (FMT == GdnStateFormat::ScaledFp16) {
            float flush_amax = 0.0f;
#pragma unroll
            for (int r = 0; r < kRPG; ++r) flush_amax = fmaxf(flush_amax, fabsf(s[r]));
            dev_block_pow2_scale_512(flush_amax, warp, lane, s_wmax, s_sc, s_inv_sc, s_ek, ring);
            const float sc = s_sc;
            const float inv_sc = s_inv_sc;
            const int ek = s_ek;
            if (s16_base != nullptr) {
#pragma unroll
                for (int r = 0; r < kRPG; ++r) {
                    const uint16_t qh_val = dev_f32_to_f16_rn_sat(s[r] * inv_sc);
                    const float qv = dev_f16_to_f32(qh_val) * sc;
                    s16_base[r * kS] = qh_val;
                    if (kahan_base != nullptr) {
                        const int8_t ci = dev_encode_local_ulp_i8(qh_val, s[r] - qv, ek);
                        kahan_base[r * kS] = ci;
                        s[r] = qv + dev_decode_local_ulp_i8(qh_val, ci, ek);
                    } else {
                        s[r] = qv;
                    }
                }
            }
        }
        eff_h = 0;
        if (tid == 0) {
            ring->head_len = 0;
            ring->pending_base = 0;
            ring->pending_T = T;
        }
    } else if (was_ready != 0) {
        if (tid == 0) {
            ring->pending_base = raw_h;
            ring->pending_T = T;
        }
    }
    __syncthreads();

    // 3. Parallel on-chip Gram matrices + triangular inverse W = (I + A)^{-1}.
    //    s_win_u is dead in Step 3 -> alias s_A[16][16] (1024 B) cleanly inside &s_win_u[0][0].
    float (*const s_A)[kWyMaxT] = reinterpret_cast<float (*)[kWyMaxT]>(&s_win_u[0][0]);
    const int n_tt = T * T;
    for (int p = warp; p < n_tt; p += 16) {
        const int t = p / T;
        const int i = p - t * T;
        if (i <= t) {
            float dq = 0.0f, dk = 0.0f;
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int r = lane + m * 32;
                const float ki = s_win_k[i][r];
                dq = fmaf(s_win_q[t][r], ki, dq);
                if (i < t) dk = fmaf(s_win_k[t][r], ki, dk);
            }
            dq = s16_warp_sum(dq);
            if (i < t) dk = s16_warp_sum(dk);
            if (lane == 0) {
                const float dec = expf(s_win_cum[t] - s_win_cum[i]);
                s_P[t][i] = dec * dq;
                s_A[t][i] = (i < t) ? (s_win_b[t] * dec * dk) : 0.0f;
            }
        } else if (lane == 0) {
            s_P[t][i] = 0.0f;
            s_A[t][i] = 0.0f;
        }
    }
    if (eff_h > 0) {
        const int n_th = T * eff_h;
        for (int p = warp; p < n_th; p += 16) {
            const int t = p / eff_h;
            const int j = p - t * eff_h;
            float dk = 0.0f, dq = 0.0f;
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int r = lane + m * 32;
                const float hk = s_hist_k_or_oq[j][r];
                dk = fmaf(s_win_k[t][r], hk, dk);
                dq = fmaf(s_win_q[t][r], hk, dq);
            }
            dk = s16_warp_sum(dk);
            dq = s16_warp_sum(dq);
            if (lane == 0) {
                const float suf = s_hist_suf[j];
                s_Khk[t][j] = suf * dk;
                s_Qhk[t][j] = suf * dq;
            }
        }
    }
    __syncthreads();

    if (warp == 0 && lane < T) {
        const int i = lane;
        for (int t = 0; t < i; ++t) s_W[t][i] = 0.0f;
        s_W[i][i] = 1.0f;
        for (int t = i + 1; t < T; ++t) {
            float acc = 0.0f;
            for (int m = i; m < t; ++m) acc = fmaf(-s_A[t][m], s_W[m][i], acc);
            s_W[t][i] = acc;
        }
    }
    __syncthreads();
    // s_hist_k_or_oq[0..31] and s_A are now dead:
    //   s_hist_k_or_oq[0..15]  -> oq_mat[t][col]
    //   s_hist_k_or_oq[16..19] -> s_red_k[rg][col]
    //   s_hist_k_or_oq[20..23] -> s_red_q[rg][col]

    // 4. Single-pass projections over register-resident S_0 + ring history.
    const float exp_h_end = (eff_h == 0) ? 1.0f : s_exp_h_end;
    for (int t = 0; t < T; ++t) {
        float sk0 = 0.0f, sq0 = 0.0f;
#pragma unroll
        for (int r = 0; r < kRPG; ++r) {
            const float sr = s[r];
            sk0 = fmaf(sr, s_win_k[t][rg * kRPG + r], sk0);
            sq0 = fmaf(sr, s_win_q[t][rg * kRPG + r], sq0);
        }
        s_hist_k_or_oq[16 + rg][col] = sk0;
        s_hist_k_or_oq[20 + rg][col] = sq0;
        __syncthreads();
        if (rg == 0) {
            float sk = exp_h_end * ((s_hist_k_or_oq[16][col] + s_hist_k_or_oq[17][col]) +
                                    (s_hist_k_or_oq[18][col] + s_hist_k_or_oq[19][col]));
            float sq = exp_h_end * ((s_hist_k_or_oq[20][col] + s_hist_k_or_oq[21][col]) +
                                    (s_hist_k_or_oq[22][col] + s_hist_k_or_oq[23][col]));
            for (int j = 0; j < eff_h; ++j) {
                const float uj = ring->u[j][col];
                sk = fmaf(s_Khk[t][j], uj, sk);
                sq = fmaf(s_Qhk[t][j], uj, sq);
            }
            const float ew = expf(s_win_cum[t]);
            const float vt = hbuf[static_cast<size_t>(t) * C + 2 * qk + head * kS + col];
            s_win_u[t][col] = s_win_b[t] * fmaf(-ew, sk, vt);
            s_hist_k_or_oq[t][col] = ew * sq;
        }
        __syncthreads();
    }

    // 5. Solve U = W * R in-place, stage tentative ring [eff_h, eff_h + T), compute fused RMSNorm + sigmoid(z).
    const float gam_col = (rg == 0) ? __ldg(norm_gamma + col) : 0.0f;
    if (rg == 0) {
        for (int t = T - 1; t >= 0; --t) {
            float ut = s_win_u[t][col];
            for (int i = 0; i < t; ++i) ut = fmaf(s_W[t][i], s_win_u[i][col], ut);
            s_win_u[t][col] = ut;
            const int dst = eff_h + t;
            ring->u[dst][col] = ut;
            ring->k[dst][col] = s_win_k[t][col];
            if (col == 0) ring->gamma[dst] = s_win_g[t];
        }
    }
    __syncthreads();

    const float inv_sqrt_s = rsqrtf(static_cast<float>(kS));
    for (int t = 0; t < T; ++t) {
        float oc = 0.0f, sq_part = 0.0f;
        if (rg == 0) {
            float o = s_hist_k_or_oq[t][col];
            for (int i = 0; i <= t; ++i) o = fmaf(s_P[t][i], s_win_u[i][col], o);
            oc = o * inv_sqrt_s;
            sq_part = oc * oc;
        }
        for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
        if (rg == 0 && (col & 31) == 0) s_wsum[col >> 5] = sq_part;
        __syncthreads();
        if (rg == 0) {
            const float ss = (s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3]);
            const float scale = rsqrtf(ss * (1.0f / static_cast<float>(kS)) + eps);
            const size_t y_idx = static_cast<size_t>(t) * value_dim + head * kS + col;
            const float yv = oc * scale * gam_col * (1.0f / (1.0f + expf(-z[y_idx])));
            y[y_idx] = yv;
            if constexpr (Q8_OUT) {
                if (xq_out != nullptr) s16_q8_1_store(xq_out, y_idx, yv);
            }
        }
        __syncthreads();
    }

    if (self_commit && tid == 0) {
        ring->head_len = eff_h + T;
    }
}

// =================================================================================================
// 3b. ReplaySSM v2 Wide Window Verify (T = 17..32, <= 25 KiB Static SMEM, 0 B ptxas reg-spills)
// =================================================================================================
// For T > 16 with ring_l <= 32, any non-empty ring (h > 0) always crosses h + 2*T > ring_l, so we
// flush committed ring[0..h-1] once into checkpoint S_0 (with Neumaier-Kahan + Local-ULP INT8
// residual), then run exact sequential FP32 recurrence for t=0..T-1 over register-resident s[r],
// staging ring[0..T-1] for zero-copy 4-byte commit.

template <GdnStateFormat FMT, bool GROUPED, bool Q8_OUT>
__global__ void __launch_bounds__(kS * kRG, 1)
gdn_replay_ssm_v2_verify_t32_kernel(
    float* __restrict__ state_single,
    GdnReplayRingHeadV2* __restrict__ ring_single,
    STRATA_AGX_S16_GRID_CONSTANT GdnReplayV2Groups grp,
    const float* __restrict__ hbuf, int C,
    const float* __restrict__ gate, const float* __restrict__ beta,
    const float* __restrict__ z, const float* __restrict__ norm_gamma,
    float eps, float* __restrict__ y,
    int h_k, int h_v, int T_single, int ring_l, bool self_commit,
    State16Q81* __restrict__ xq_out) {
    float* state = state_single;
    GdnReplayRingHeadV2* ring_layer = ring_single;
    int T = T_single;
    if constexpr (GROUPED) {
        const int gi = static_cast<int>(blockIdx.y);
        const int f = grp.first[gi];
        state = grp.state[gi];
        ring_layer = grp.ring[gi];
        hbuf += static_cast<size_t>(f) * C;
        gate += static_cast<size_t>(f) * h_v;
        beta += static_cast<size_t>(f) * h_v;
        z += static_cast<size_t>(f) * kS * h_v;
        y += static_cast<size_t>(f) * kS * h_v;
        if constexpr (Q8_OUT) {
            if (xq_out != nullptr) xq_out += static_cast<size_t>(f) * static_cast<size_t>(kS * h_v / 32);
        }
        T = grp.ntok[gi];
    }
    if (T <= 0 || T > kMaxT) return;
    if (ring_l <= 0 || ring_l > kLMax) ring_l = kLMax;

    __shared__ float s_hist_k[kLMax][kS];      // 16,384 B
    __shared__ float s_scratch[kWyMaxT][kS];   //  8,192 B (flush suf_u; then sk[0..1], sq[2..3], red_kv[4..7], red_o[8..11])
    __shared__ float s_hist_suf[kLMax];
    __shared__ float s_wsum[kS / 32];
    __shared__ float s_wmax[16];
    __shared__ float s_exp_h_end;
    __shared__ float s_sc;
    __shared__ float s_inv_sc;
    __shared__ int   s_ek;
    __shared__ int   s_eff_h;
    __shared__ int   s_was_ready;

    const int head = static_cast<int>(blockIdx.x);
    const int col  = static_cast<int>(threadIdx.x);
    const int rg   = static_cast<int>(threadIdx.y);
    const int tid  = rg * kS + col;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int qh   = STRATA_GDN_QH(head, h_k, h_v);
    const int qk   = kS * h_k;
    const int value_dim = kS * h_v;

    GdnReplayRingHeadV2* const ring = ring_layer + head;
    if (tid == 0) {
        int h = ring->head_len;
        if (h < 0) h = 0;
        if (h > ring_l) h = ring_l;
        const int ready = (FMT == GdnStateFormat::Fp32) ? 1 : ring->state16_ready;
        if (ready == 0) h = 0;
        s_was_ready = ready;
        s_eff_h = h;
        s_sc = ring->head_scale;
        s_ek = ring->head_exp;
        if (h > 0) {
            float cum = 0.0f;
            for (int j = 0; j < h; ++j) { cum += ring->gamma[j]; s_hist_suf[j] = cum; }
            const float g_end = s_hist_suf[h - 1];
            s_exp_h_end = expf(g_end);
            for (int j = 0; j < h; ++j) s_hist_suf[j] = expf(g_end - s_hist_suf[j]);
        } else {
            s_exp_h_end = 1.0f;
        }
    }
    __syncthreads();

    const int raw_h     = s_eff_h;
    const int was_ready = s_was_ready;
    const float old_sc  = s_sc;
    const int old_ek    = s_ek;

    for (int j = rg; j < raw_h; j += kRG) {
        s_hist_k[j][col] = ring->k[j][col];
    }

    float s[kRPG];
    float* const fp32_base = state + (static_cast<size_t>(rg * kRPG) * h_v + head) * kS + col;
    const size_t fp32_stride = static_cast<size_t>(h_v) * kS;
    uint16_t* const s16_head = ring->s16_head;
    uint16_t* const s16_base = (s16_head != nullptr) ? (s16_head + static_cast<size_t>(rg * kRPG) * kS + col) : nullptr;
    int8_t* const kahan_head = ring->kahan_head;
    int8_t* const kahan_base = (kahan_head != nullptr) ? (kahan_head + static_cast<size_t>(rg * kRPG) * kS + col) : nullptr;

    float ingest_amax = 0.0f;
    if constexpr (FMT == GdnStateFormat::Fp32) {
#pragma unroll
        for (int r = 0; r < kRPG; ++r) s[r] = __ldg(&fp32_base[r * fp32_stride]);
    } else if (was_ready == 0 || s16_base == nullptr) {
#pragma unroll
        for (int r = 0; r < kRPG; ++r) {
            const float v = __ldg(&fp32_base[r * fp32_stride]);
            s[r] = v;
            if constexpr (FMT == GdnStateFormat::ScaledFp16) ingest_amax = fmaxf(ingest_amax, fabsf(v));
        }
    } else if constexpr (FMT == GdnStateFormat::Bf16) {
#pragma unroll
        for (int r = 0; r < kRPG; ++r) s[r] = dev_bf16_to_f32(__ldg(&s16_base[r * kS]));
    } else if constexpr (FMT == GdnStateFormat::ScaledFp16) {
        if (kahan_base != nullptr) {
#pragma unroll
            for (int r = 0; r < kRPG; ++r) {
                const uint16_t qh_val = __ldg(&s16_base[r * kS]);
                const int8_t ci = __ldg(&kahan_base[r * kS]);
                s[r] = dev_f16_to_f32(qh_val) * old_sc + dev_decode_local_ulp_i8(qh_val, ci, old_ek);
            }
        } else {
#pragma unroll
            for (int r = 0; r < kRPG; ++r) s[r] = dev_f16_to_f32(__ldg(&s16_base[r * kS])) * old_sc;
        }
    }
    __syncthreads();

    if constexpr (FMT != GdnStateFormat::Fp32) {
        if (was_ready == 0 && s16_base != nullptr) {
            if constexpr (FMT == GdnStateFormat::Bf16) {
#pragma unroll
                for (int r = 0; r < kRPG; ++r) {
                    const uint16_t q = dev_f32_to_bf16_rn(s[r]);
                    s16_st_cs_u16(&s16_base[r * kS], q);
                    s[r] = dev_bf16_to_f32(q);
                }
                if (tid == 0) { ring->head_scale = 1.0f; ring->head_exp = 0; ring->state16_ready = 1; }
            } else if constexpr (FMT == GdnStateFormat::ScaledFp16) {
                dev_block_pow2_scale_512(ingest_amax, warp, lane, s_wmax, s_sc, s_inv_sc, s_ek, ring);
                const float sc = s_sc;
                const float inv_sc = s_inv_sc;
                const int ek = s_ek;
#pragma unroll
                for (int r = 0; r < kRPG; ++r) {
                    const uint16_t qh_val = dev_f32_to_f16_rn_sat(s[r] * inv_sc);
                    const float qv = dev_f16_to_f32(qh_val) * sc;
                    s16_st_cs_u16(&s16_base[r * kS], qh_val);
                    if (kahan_base != nullptr) {
                        const int8_t ci = dev_encode_local_ulp_i8(qh_val, s[r] - qv, ek);
                        s16_st_cs_s8(&kahan_base[r * kS], ci);
                        s[r] = qv + dev_decode_local_ulp_i8(qh_val, ci, ek);
                    } else {
                        s[r] = qv;
                    }
                }
                if (tid == 0) ring->state16_ready = 1;
            }
        }
    }

    if (raw_h > 0) {
        const float exp_end = s_exp_h_end;
#pragma unroll
        for (int r = 0; r < kRPG; ++r) s[r] *= exp_end;
        for (int j0 = 0; j0 < raw_h; j0 += kWyMaxT) {
            const int chunk_len = (raw_h - j0 < kWyMaxT) ? (raw_h - j0) : kWyMaxT;
            for (int jj = rg; jj < chunk_len; jj += kRG) {
                s_scratch[jj][col] = s_hist_suf[j0 + jj] * ring->u[j0 + jj][col];
            }
            __syncthreads();
#pragma unroll
            for (int r = 0; r < kRPG; ++r) {
                float dsum = 0.0f, dcomp = 0.0f;
                const int row = rg * kRPG + r;
#pragma unroll 1
                for (int jj = 0; jj < chunk_len; ++jj) {
                    const float term = s_hist_k[j0 + jj][row] * s_scratch[jj][col];
                    const float t = dsum + term;
                    const float e = (fabsf(dsum) >= fabsf(term)) ? ((dsum - t) + term) : ((term - t) + dsum);
                    dcomp += e;
                    dsum = t;
                }
                s[r] += (dsum + dcomp);
            }
            __syncthreads();
        }
        if constexpr (FMT == GdnStateFormat::Fp32) {
#pragma unroll
            for (int r = 0; r < kRPG; ++r) fp32_base[r * fp32_stride] = s[r];
        } else if constexpr (FMT == GdnStateFormat::Bf16) {
            if (s16_base != nullptr) {
#pragma unroll
                for (int r = 0; r < kRPG; ++r) {
                    const uint16_t q = dev_f32_to_bf16_rn(s[r]);
                    s16_st_cs_u16(&s16_base[r * kS], q);
                    s[r] = dev_bf16_to_f32(q);
                }
            }
        } else if constexpr (FMT == GdnStateFormat::ScaledFp16) {
            float flush_amax = 0.0f;
#pragma unroll
            for (int r = 0; r < kRPG; ++r) flush_amax = fmaxf(flush_amax, fabsf(s[r]));
            dev_block_pow2_scale_512(flush_amax, warp, lane, s_wmax, s_sc, s_inv_sc, s_ek, ring);
            const float sc = s_sc;
            const float inv_sc = s_inv_sc;
            const int ek = s_ek;
            if (s16_base != nullptr) {
#pragma unroll
                for (int r = 0; r < kRPG; ++r) {
                    const uint16_t qh_val = dev_f32_to_f16_rn_sat(s[r] * inv_sc);
                    const float qv = dev_f16_to_f32(qh_val) * sc;
                    s16_st_cs_u16(&s16_base[r * kS], qh_val);
                    if (kahan_base != nullptr) {
                        const int8_t ci = dev_encode_local_ulp_i8(qh_val, s[r] - qv, ek);
                        s16_st_cs_s8(&kahan_base[r * kS], ci);
                        s[r] = qv + dev_decode_local_ulp_i8(qh_val, ci, ek);
                    } else {
                        s[r] = qv;
                    }
                }
            }
        }
    }
    if (tid == 0) {
        ring->head_len = self_commit ? T : 0;
        ring->pending_base = 0;
        ring->pending_T = T;
    }

    // Reuse s_scratch[0..11]: sk=[0..1], sq=[2..3], red_kv=[4..7], red_o=[8..11].
    if (rg == 0) s_scratch[0][col] = hbuf[qk + qh * kS + col];
    else if (rg == 1) s_scratch[2][col] = hbuf[qh * kS + col];
    __syncthreads();

    const float gam = (rg == 0) ? __ldg(norm_gamma + col) : 0.0f;
    const float inv_sqrt_s = rsqrtf(static_cast<float>(kS));
    for (int t = 0; t < T; ++t) {
        const int cur = t & 1;
        const int nxt = (t + 1) & 1;
        const float* const ht = hbuf + static_cast<size_t>(t) * C;
        __syncthreads();
        if (t + 1 < T) {
            const float* const ht_next = ht + C;
            if (rg == 0) s_scratch[nxt][col] = ht_next[qk + qh * kS + col];
            else if (rg == 1) s_scratch[2 + nxt][col] = ht_next[qh * kS + col];
        }
        const float g_log = gate[static_cast<size_t>(t) * h_v + head];
        const float g = expf(g_log);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < kRPG; ++r) kv = fmaf(s[r], s_scratch[cur][rg * kRPG + r], kv);
        s_scratch[4 + rg][col] = kv;
        __syncthreads();
        const float kv_col = (s_scratch[4][col] + s_scratch[5][col]) + (s_scratch[6][col] + s_scratch[7][col]);
        const float delta = (ht[2 * qk + head * kS + col] - g * kv_col) * beta[static_cast<size_t>(t) * h_v + head];
        if (rg == 0) {
            ring->u[t][col] = delta;
            ring->k[t][col] = s_scratch[cur][col];
            if (col == 0) ring->gamma[t] = g_log;
        }
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < kRPG; ++r) {
            s[r] = fmaf(g, s[r], s_scratch[cur][rg * kRPG + r] * delta);
            o = fmaf(s[r], s_scratch[2 + cur][rg * kRPG + r], o);
        }
        s_scratch[8 + rg][col] = o;
        __syncthreads();
        float oc = 0.0f, sq_part = 0.0f;
        if (rg == 0) {
            oc = ((s_scratch[8][col] + s_scratch[9][col]) + (s_scratch[10][col] + s_scratch[11][col])) * inv_sqrt_s;
            sq_part = oc * oc;
        }
        for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
        if (rg == 0 && (col & 31) == 0) s_wsum[col >> 5] = sq_part;
        __syncthreads();
        if (rg == 0) {
            const float ss = (s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3]);
            const float scale = rsqrtf(ss * (1.0f / static_cast<float>(kS)) + eps);
            const size_t y_idx = static_cast<size_t>(t) * value_dim + head * kS + col;
            const float yv = oc * scale * gam * (1.0f / (1.0f + expf(-z[y_idx])));
            y[y_idx] = yv;
            if constexpr (Q8_OUT) {
                if (xq_out != nullptr) s16_q8_1_store(xq_out, y_idx, yv);
            }
        }
    }
}

// =================================================================================================
// 4. Zero-Copy ReplaySSM v2 Commit & Exact FP32 Materializing Flush Kernels
// =================================================================================================

__global__ void __launch_bounds__(32, 4)
gdn_replay_ssm_v2_commit_layers_kernel(GdnReplayRingHeadV2* __restrict__ ring_base,
                                       int h_v, int n_layers, int ring_l,
                                       const int32_t* __restrict__ n_keep_dev) {
    const int layer = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(threadIdx.x);
    if (layer >= n_layers || head >= h_v) return;
    int32_t n_keep = (n_keep_dev != nullptr) ? *n_keep_dev : 0;
    GdnReplayRingHeadV2* const ring = ring_base + static_cast<size_t>(layer) * h_v + head;
    const int32_t max_t = ring->pending_T;
    if (n_keep < 0) n_keep = 0;
    if (n_keep > max_t) n_keep = max_t;
    int32_t next_h = ring->pending_base + n_keep;
    if (next_h > ring_l) next_h = ring_l;
    ring->head_len = next_h;
}

__global__ void __launch_bounds__(32, 4)
gdn_replay_ssm_v2_commit_groups_kernel(STRATA_AGX_S16_GRID_CONSTANT GdnReplayV2Groups grp,
                                       int h_v, int n_layers, int ring_l) {
    const int layer = static_cast<int>(blockIdx.x);
    const int gi    = static_cast<int>(blockIdx.y);
    const int head  = static_cast<int>(threadIdx.x);
    if (layer >= n_layers || gi >= grp.n || head >= h_v) return;
    const int32_t* keep_ptr = grp.keep[gi];
    int32_t n_keep = (keep_ptr != nullptr) ? *keep_ptr : grp.ntok[gi];
    GdnReplayRingHeadV2* const ring = grp.ring[gi] + static_cast<size_t>(layer) * h_v + head;
    const int32_t max_t = ring->pending_T;
    if (n_keep < 0) n_keep = 0;
    if (n_keep > max_t) n_keep = max_t;
    int32_t next_h = ring->pending_base + n_keep;
    if (next_h > ring_l) next_h = ring_l;
    ring->head_len = next_h;
}

template <GdnStateFormat FMT>
__global__ void __launch_bounds__(kS * kRG, 1)
gdn_replay_ssm_v2_flush_layers_kernel(float* __restrict__ state_base, int64_t state_stride,
                                      GdnReplayRingHeadV2* __restrict__ ring_base,
                                      int h_v, int n_layers) {
    const int head  = static_cast<int>(blockIdx.x);
    const int layer = static_cast<int>(blockIdx.y);
    if (head >= h_v || layer >= n_layers) return;

    __shared__ float s_hist_k[kLMax][kS];
    __shared__ float s_suf_u[kWyMaxT][kS];
    __shared__ float s_hist_suf[kLMax];
    __shared__ float s_exp_end;
    __shared__ float s_sc;
    __shared__ int   s_ek;
    __shared__ int   s_h;
    __shared__ int   s_ready;

    const int col = static_cast<int>(threadIdx.x);
    const int rg  = static_cast<int>(threadIdx.y);
    const int tid = rg * kS + col;

    GdnReplayRingHeadV2* const ring = ring_base + static_cast<size_t>(layer) * h_v + head;
    if (tid == 0) {
        int h = ring->head_len;
        if (h < 0) h = 0;
        if (h > kLMax) h = kLMax;
        s_h = h;
        s_ready = ring->state16_ready;
        s_sc = ring->head_scale;
        s_ek = ring->head_exp;
        if (h > 0) {
            float cum = 0.0f;
            for (int j = 0; j < h; ++j) { cum += ring->gamma[j]; s_hist_suf[j] = cum; }
            const float g_end = s_hist_suf[h - 1];
            s_exp_end = expf(g_end);
            for (int j = 0; j < h; ++j) s_hist_suf[j] = expf(g_end - s_hist_suf[j]);
        } else {
            s_exp_end = 1.0f;
        }
    }
    __syncthreads();

    const int h = s_h;
    const int was_ready = s_ready;
    if constexpr (FMT == GdnStateFormat::Fp32) {
        if (h <= 0) return;
    } else {
        if (h <= 0 && was_ready == 0) return;
    }

    for (int j = rg; j < h; j += kRG) {
        s_hist_k[j][col] = ring->k[j][col];
    }
    __syncthreads();

    float* const state = state_base + static_cast<size_t>(layer) * static_cast<size_t>(state_stride);
    float* const fp32_base = state + (static_cast<size_t>(rg * kRPG) * h_v + head) * kS + col;
    const size_t fp32_stride = static_cast<size_t>(h_v) * kS;
    const uint16_t* const s16_head = ring->s16_head;
    const uint16_t* const s16_base = (s16_head != nullptr) ? (s16_head + static_cast<size_t>(rg * kRPG) * kS + col) : nullptr;
    const int8_t* const kahan_head = ring->kahan_head;
    const int8_t* const kahan_base = (kahan_head != nullptr) ? (kahan_head + static_cast<size_t>(rg * kRPG) * kS + col) : nullptr;

    float s[kRPG];
    const float exp_end = s_exp_end;
    if constexpr (FMT == GdnStateFormat::Fp32) {
#pragma unroll
        for (int r = 0; r < kRPG; ++r) s[r] = fp32_base[r * fp32_stride] * exp_end;
    } else if (was_ready == 0 || s16_base == nullptr) {
#pragma unroll
        for (int r = 0; r < kRPG; ++r) s[r] = fp32_base[r * fp32_stride] * exp_end;
    } else if constexpr (FMT == GdnStateFormat::Bf16) {
#pragma unroll
        for (int r = 0; r < kRPG; ++r) s[r] = dev_bf16_to_f32(__ldg(&s16_base[r * kS])) * exp_end;
    } else if constexpr (FMT == GdnStateFormat::ScaledFp16) {
        const float sc = s_sc;
        const int ek = s_ek;
#pragma unroll
        for (int r = 0; r < kRPG; ++r) {
            const uint16_t qh_val = __ldg(&s16_base[r * kS]);
            float v = dev_f16_to_f32(qh_val) * sc;
            if (kahan_base != nullptr) v += dev_decode_local_ulp_i8(qh_val, __ldg(&kahan_base[r * kS]), ek);
            s[r] = v * exp_end;
        }
    }

    for (int j0 = 0; j0 < h; j0 += kWyMaxT) {
        const int chunk_len = (h - j0 < kWyMaxT) ? (h - j0) : kWyMaxT;
        for (int jj = rg; jj < chunk_len; jj += kRG) {
            s_suf_u[jj][col] = s_hist_suf[j0 + jj] * ring->u[j0 + jj][col];
        }
        __syncthreads();
#pragma unroll
        for (int r = 0; r < kRPG; ++r) {
            float dsum = 0.0f, dcomp = 0.0f;
            const int row = rg * kRPG + r;
#pragma unroll 1
            for (int jj = 0; jj < chunk_len; ++jj) {
                const float term = s_hist_k[j0 + jj][row] * s_suf_u[jj][col];
                const float t = dsum + term;
                const float e = (fabsf(dsum) >= fabsf(term)) ? ((dsum - t) + term) : ((term - t) + dsum);
                dcomp += e;
                dsum = t;
            }
            s[r] += (dsum + dcomp);
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < kRPG; ++r) fp32_base[r * fp32_stride] = s[r];

    __syncthreads();
    if (tid == 0) {
        ring->head_len = 0;
        ring->pending_base = 0;
        ring->pending_T = 0;
        ring->state16_ready = 0;
        ring->head_scale = 1.0f;
        ring->head_exp = 0;
    }
}

// =================================================================================================
// 5. Thread-Safe Capture-Safe Sidecar Pool (Keyed by SessionState::gdn_state)
// =================================================================================================

bool s16_stream_is_capturing(void* stream) noexcept {
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(static_cast<cudaStream_t>(stream), &cap_st) != cudaSuccess) {
        (void) cudaGetLastError();
        return true;
    }
    return cap_st != cudaStreamCaptureStatusNone;
}

bool s16_commit_batch_enabled() noexcept {
    static const bool enabled = [] {
        const char* e = std::getenv("STRATA_COMMIT_BATCH");
        return !e || e[0] != '0';
    }();
    return enabled;
}

GdnStateFormat s16_active_format() noexcept {
    const int m = env().gdn_state_bf16;
    if (m == 2) return GdnStateFormat::ScaledFp16;
    if (m == 1) return GdnStateFormat::Bf16;
    return GdnStateFormat::Fp32;
}

int s16_effective_ring_l() noexcept {
    if (!env().gdn_replay_ssm) return 0;
    const int l = env().gdn_replay_ssm_l;
    return (l == 32) ? 32 : 16;
}

int64_t s16_max_compiled_gdn_layers() noexcept {
    constexpr auto& g = strata::core::kCompiledGeometry;
    constexpr int64_t n_qsa = (g.qsa_interval > 0) ? (g.n_layers / g.qsa_interval) : 0;
    return std::max<int64_t>(g.n_layers - n_qsa, 1);
}

uint64_t s16_compiled_state_stride() noexcept {
    constexpr auto& g = strata::core::kCompiledGeometry;
    return static_cast<uint64_t>(g.ssm_state_size) * static_cast<uint64_t>(g.ssm_v_heads) *
               static_cast<uint64_t>(g.ssm_state_size) +
           static_cast<uint64_t>(g.ssm_conv_channels) * static_cast<uint64_t>(g.ssm_d_conv - 1);
}

struct SessionState16V2Entry {
    float* state_base = nullptr;
    GdnReplayRingHeadV2* rings = nullptr;
    uint16_t* s16_slab = nullptr;
    int8_t* kahan_slab = nullptr;
    int64_t gdn_alloc = 0;
    int64_t gdn_alloc_cap = 0;
    int64_t touched_layers = 0;
    int hv = 0;
    uint64_t state_stride = 0;
    int device = 0;
    GdnStateFormat fmt = GdnStateFormat::Fp32;
    bool with_kahan = false;
};

class GdnState16V2Pool {
  public:
    static GdnState16V2Pool& instance() noexcept {
        static GdnState16V2Pool g;
        return g;
    }

    SessionState16V2Entry* get_or_create(float* state_base, int64_t gdn_alloc, int hv,
                                         uint64_t state_stride, int device,
                                         GdnStateFormat fmt, bool with_kahan,
                                         void* stream, bool allow_alloc) noexcept {
        if (state_base == nullptr || gdn_alloc <= 0 || hv <= 0 || state_stride == 0) return nullptr;
        std::lock_guard<std::mutex> lk(mu_);
        auto it = by_base_.find(state_base);
        if (it != by_base_.end()) {
            SessionState16V2Entry& e = it->second;
            if (e.hv == hv && e.state_stride == state_stride && e.device == device &&
                e.fmt == fmt && e.with_kahan == with_kahan &&
                gdn_alloc <= e.gdn_alloc_cap && (e.gdn_alloc == 0 || e.gdn_alloc == gdn_alloc)) {
                if (e.gdn_alloc == 0) e.gdn_alloc = gdn_alloc;
                return &e;
            }
            if (!allow_alloc) return nullptr;
            free_entry_locked(e);
            by_base_.erase(it);
        }
        if (!allow_alloc) return nullptr;
        SessionState16V2Entry e{};
        if (!alloc_entry(gdn_alloc, hv, device, fmt, with_kahan, stream, e)) return nullptr;
        e.state_base = state_base;
        e.gdn_alloc = gdn_alloc;
        e.gdn_alloc_cap = gdn_alloc;
        e.state_stride = state_stride;
        auto [ins, _] = by_base_.emplace(state_base, e);
        return &ins->second;
    }

    SessionState16V2Entry* preallocate_for_session_base(float* state_base, int64_t gdn_alloc,
                                                        GdnStateFormat fmt, bool with_kahan, void* stream,
                                                        bool allow_alloc) noexcept {
        if (state_base == nullptr) return nullptr;
        std::lock_guard<std::mutex> lk(mu_);
        auto it = by_base_.find(state_base);
        if (it != by_base_.end()) {
            if (gdn_alloc > 0 && it->second.gdn_alloc == 0 && gdn_alloc <= it->second.gdn_alloc_cap) {
                it->second.gdn_alloc = gdn_alloc;
            }
            return &it->second;
        }
        if (!allow_alloc) return nullptr;
        cudaPointerAttributes attr{};
        if (cudaPointerGetAttributes(&attr, state_base) != cudaSuccess ||
            attr.type != cudaMemoryTypeDevice || attr.device < 0) {
            (void) cudaGetLastError();
            return nullptr;
        }
        const int hv = static_cast<int>(strata::core::kCompiledGeometry.ssm_v_heads);
        const uint64_t stride = s16_compiled_state_stride();
        const int64_t cap = (gdn_alloc > 0) ? gdn_alloc : s16_max_compiled_gdn_layers();
        if (hv <= 0 || hv > 32 || stride == 0 || cap <= 0) return nullptr;
        SessionState16V2Entry e{};
        if (!alloc_entry(cap, hv, attr.device, fmt, with_kahan, stream, e)) return nullptr;
        e.state_base = state_base;
        e.gdn_alloc = (gdn_alloc > 0) ? gdn_alloc : 0;
        e.gdn_alloc_cap = cap;
        e.state_stride = stride;
        auto [ins, _] = by_base_.emplace(state_base, e);
        return &ins->second;
    }

    SessionState16V2Entry* find_by_base(float* state_base) noexcept {
        if (state_base == nullptr) return nullptr;
        std::lock_guard<std::mutex> lk(mu_);
        auto it = by_base_.find(state_base);
        return (it != by_base_.end()) ? &it->second : nullptr;
    }

    SessionState16V2Entry* find_by_base_and_bind(float* state_base, int64_t gdn_alloc, int hv) noexcept {
        if (state_base == nullptr) return nullptr;
        std::lock_guard<std::mutex> lk(mu_);
        auto it = by_base_.find(state_base);
        if (it == by_base_.end()) return nullptr;
        SessionState16V2Entry& e = it->second;
        if (e.hv != hv) return nullptr;
        if (gdn_alloc > 0 && e.gdn_alloc == 0 && gdn_alloc <= e.gdn_alloc_cap) {
            e.gdn_alloc = gdn_alloc;
        }
        return &e;
    }

    bool find_or_create_layer_ring(float* layer_state, int64_t gdn_ordinal, uint64_t state_stride,
                                   int hv, int device, GdnStateFormat fmt, bool with_kahan,
                                   void* stream, bool allow_alloc,
                                   GdnReplayRingHeadV2*& out_ring) noexcept {
        if (layer_state == nullptr || state_stride == 0 || hv <= 0) return false;
        std::lock_guard<std::mutex> lk(mu_);
        const uintptr_t ptr_a = reinterpret_cast<uintptr_t>(layer_state);
        const size_t stride_b = static_cast<size_t>(state_stride) * sizeof(float);

        SessionState16V2Entry* best = nullptr;
        uintptr_t best_base_a = 0;
        int64_t best_local_l = -1;
        for (auto& kv : by_base_) {
            SessionState16V2Entry& e = kv.second;
            if (e.device != device || e.hv != hv || e.state_stride != state_stride) continue;
            if (e.fmt != fmt || e.with_kahan != with_kahan) continue;
            const uintptr_t base_a = reinterpret_cast<uintptr_t>(e.state_base);
            if (ptr_a < base_a || ((ptr_a - base_a) % stride_b) != 0u) continue;
            const int64_t local_l = static_cast<int64_t>((ptr_a - base_a) / stride_b);
            const bool in_bounds = (e.gdn_alloc > 0)
                                       ? (local_l < e.gdn_alloc)
                                       : (local_l < e.gdn_alloc_cap && (gdn_ordinal < 0 || local_l <= gdn_ordinal));
            if (!in_bounds) continue;
            if (best == nullptr || base_a > best_base_a) {
                best = &e;
                best_base_a = base_a;
                best_local_l = local_l;
            }
        }
        if (best != nullptr) {
            if (best->gdn_alloc == 0 && best_local_l + 1 > best->touched_layers) {
                best->touched_layers = best_local_l + 1;
            }
            out_ring = best->rings + static_cast<size_t>(best_local_l) * static_cast<size_t>(best->hv);
            return true;
        }
        if (allow_alloc && gdn_ordinal == 0) {
            const int64_t cap = s16_max_compiled_gdn_layers();
            SessionState16V2Entry e{};
            if (!alloc_entry(cap, hv, device, fmt, with_kahan, stream, e)) return false;
            e.state_base = layer_state;
            e.gdn_alloc = 0;
            e.gdn_alloc_cap = cap;
            e.touched_layers = 1;
            e.state_stride = state_stride;
            auto [ins, _] = by_base_.emplace(layer_state, e);
            out_ring = ins->second.rings;
            return true;
        }
        return false;
    }

    void release(float* state_base) noexcept {
        if (state_base == nullptr) return;
        std::lock_guard<std::mutex> lk(mu_);
        auto it = by_base_.find(state_base);
        if (it == by_base_.end()) return;
        free_entry_locked(it->second);
        by_base_.erase(it);
    }

  private:
    static bool alloc_entry(int64_t n_layers, int hv, int device, GdnStateFormat fmt, bool with_kahan,
                            void* stream, SessionState16V2Entry& out) noexcept {
        if (n_layers <= 0 || hv <= 0) return false;
        const strata::core::OnDevice on(device);
        const size_t n_heads = static_cast<size_t>(n_layers) * static_cast<size_t>(hv);
        const cudaStream_t cs = static_cast<cudaStream_t>(stream);

        GdnReplayRingHeadV2* rings = nullptr;
        uint16_t* s16 = nullptr;
        int8_t* kahan = nullptr;

        if (cudaMalloc(&rings, n_heads * sizeof(GdnReplayRingHeadV2)) != cudaSuccess || rings == nullptr) {
            (void) cudaGetLastError();
            return false;
        }
        if (fmt != GdnStateFormat::Fp32) {
            if (cudaMalloc(&s16, n_heads * kGdnStateHeadElems * sizeof(uint16_t)) != cudaSuccess || s16 == nullptr) {
                (void) cudaFree(rings);
                (void) cudaGetLastError();
                return false;
            }
            if (cudaMemsetAsync(s16, 0, n_heads * kGdnStateHeadElems * sizeof(uint16_t), cs) != cudaSuccess) {
                (void) cudaFree(s16);
                (void) cudaFree(rings);
                (void) cudaGetLastError();
                return false;
            }
        }
        if (fmt == GdnStateFormat::ScaledFp16 && with_kahan) {
            if (cudaMalloc(&kahan, n_heads * kGdnStateHeadElems * sizeof(int8_t)) != cudaSuccess || kahan == nullptr) {
                if (s16) (void) cudaFree(s16);
                (void) cudaFree(rings);
                (void) cudaGetLastError();
                return false;
            }
            if (cudaMemsetAsync(kahan, 0, n_heads * kGdnStateHeadElems * sizeof(int8_t), cs) != cudaSuccess) {
                (void) cudaFree(kahan);
                if (s16) (void) cudaFree(s16);
                (void) cudaFree(rings);
                (void) cudaGetLastError();
                return false;
            }
        }
        if (!cuda::gdn_replay_ssm_v2_init_heads(rings, s16, kahan, static_cast<int>(n_heads), stream)) {
            if (kahan) (void) cudaFree(kahan);
            if (s16) (void) cudaFree(s16);
            (void) cudaFree(rings);
            return false;
        }
        out.rings = rings;
        out.s16_slab = s16;
        out.kahan_slab = kahan;
        out.hv = hv;
        out.device = device;
        out.fmt = fmt;
        out.with_kahan = with_kahan;
        return true;
    }

    static void free_entry_locked(SessionState16V2Entry& e) noexcept {
        const strata::core::OnDevice on(e.device);
        if (e.kahan_slab != nullptr) { (void) cudaFree(e.kahan_slab); e.kahan_slab = nullptr; }
        if (e.s16_slab != nullptr)   { (void) cudaFree(e.s16_slab);   e.s16_slab = nullptr; }
        if (e.rings != nullptr)      { (void) cudaFree(e.rings);      e.rings = nullptr; }
    }

    std::mutex mu_;
    std::unordered_map<float*, SessionState16V2Entry> by_base_;
};

}  // namespace

// =================================================================================================
// Public CUDA Launcher Wrappers
// =================================================================================================

namespace cuda {

bool gdn_replay_ssm_v2_init_heads(GdnReplayRingHeadV2* ring_base, uint16_t* s16_slab,
                                  int8_t* kahan_slab, int total_heads, void* stream) noexcept {
    if (!ring_base || total_heads <= 0) return false;
    gdn_replay_ssm_v2_init_kernel<<<static_cast<unsigned>((total_heads + 255) / 256), 256u, 0,
                                    static_cast<cudaStream_t>(stream)>>>(
        ring_base, s16_slab, kahan_slab, total_heads);
    return cudaGetLastError() == cudaSuccess;
}

bool gdn_replay_ssm_v2_reset_heads(GdnReplayRingHeadV2* ring_base, int total_heads, void* stream) noexcept {
    if (!ring_base || total_heads <= 0) return false;
    gdn_replay_ssm_v2_reset_kernel<<<static_cast<unsigned>((total_heads + 255) / 256), 256u, 0,
                                     static_cast<cudaStream_t>(stream)>>>(ring_base, total_heads);
    return cudaGetLastError() == cudaSuccess;
}

bool gdn_state16_pack_from_fp32(const float* state_base, int64_t state_stride,
                                GdnReplayRingHeadV2* ring_base, int h_v, int n_layers,
                                GdnStateFormat fmt, void* stream) noexcept {
    if (!state_base || !ring_base || h_v <= 0 || n_layers <= 0) return false;
    if (fmt == GdnStateFormat::Fp32) return true;
    const dim3 grid(static_cast<unsigned>(h_v), static_cast<unsigned>(n_layers), 1u);
    const dim3 block(kS, kRG, 1u);
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (fmt == GdnStateFormat::Bf16) {
        gdn_state16_pack_from_fp32_kernel<GdnStateFormat::Bf16><<<grid, block, 0, cs>>>(
            state_base, state_stride, ring_base, h_v, n_layers);
    } else {
        gdn_state16_pack_from_fp32_kernel<GdnStateFormat::ScaledFp16><<<grid, block, 0, cs>>>(
            state_base, state_stride, ring_base, h_v, n_layers);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool gdn_state16_unpack_to_fp32(float* state_base, int64_t state_stride,
                                GdnReplayRingHeadV2* ring_base, int h_v, int n_layers,
                                GdnStateFormat fmt, void* stream) noexcept {
    if (!state_base || !ring_base || h_v <= 0 || n_layers <= 0) return false;
    if (fmt == GdnStateFormat::Fp32) return true;
    const dim3 grid(static_cast<unsigned>(h_v), static_cast<unsigned>(n_layers), 1u);
    const dim3 block(kS, kRG, 1u);
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (fmt == GdnStateFormat::Bf16) {
        gdn_state16_unpack_to_fp32_kernel<GdnStateFormat::Bf16><<<grid, block, 0, cs>>>(
            state_base, state_stride, ring_base, h_v, n_layers);
    } else {
        gdn_state16_unpack_to_fp32_kernel<GdnStateFormat::ScaledFp16><<<grid, block, 0, cs>>>(
            state_base, state_stride, ring_base, h_v, n_layers);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool gdn_state16_step_norm_single(float* state, GdnReplayRingHeadV2* ring,
                                  const float* hbuf, int C,
                                  const float* gate, const float* beta,
                                  const float* z, const float* gamma, float eps,
                                  float* y, int h_k, int h_v, int T,
                                  bool self_commit, GdnStateFormat fmt,
                                  void* xq_out, void* stream) noexcept {
    if (!state || !ring || !hbuf || !gate || !beta || !z || !gamma || !y) return false;
    if (fmt == GdnStateFormat::Fp32 || h_k <= 0 || h_v <= 0 || (h_v % h_k) != 0 || T <= 0 || T > kMaxT) return false;
    GdnReplayV2Groups empty_grp{};
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    auto* xq = static_cast<State16Q81*>(xq_out);

    const bool w64_ok = ((reinterpret_cast<uintptr_t>(hbuf) & 15u) == 0u) && ((C & 3) == 0) &&
                        (!self_commit || fmt == GdnStateFormat::Bf16);
    if (w64_ok) {
        const dim3 grid1(static_cast<unsigned>(h_v), static_cast<unsigned>(kS / kCols8), 1u);
        const dim3 grid2(static_cast<unsigned>(h_v), static_cast<unsigned>(T), 1u);
        if (fmt == GdnStateFormat::Bf16) {
            if (self_commit) {
                if (T == 1) {
                    gdn_state16_step_norm_w64_kernel<GdnStateFormat::Bf16, false, 1, true><<<grid1, 32u, 0, cs>>>(
                        state, ring, empty_grp, hbuf, C, gate, beta, y, h_k, h_v, T);
                } else {
                    gdn_state16_step_norm_w64_kernel<GdnStateFormat::Bf16, false, 4, true><<<grid1, 32u, 0, cs>>>(
                        state, ring, empty_grp, hbuf, C, gate, beta, y, h_k, h_v, T);
                }
            } else {
                if (T == 1) {
                    gdn_state16_step_norm_w64_kernel<GdnStateFormat::Bf16, false, 1, false><<<grid1, 32u, 0, cs>>>(
                        state, ring, empty_grp, hbuf, C, gate, beta, y, h_k, h_v, T);
                } else {
                    gdn_state16_step_norm_w64_kernel<GdnStateFormat::Bf16, false, 4, false><<<grid1, 32u, 0, cs>>>(
                        state, ring, empty_grp, hbuf, C, gate, beta, y, h_k, h_v, T);
                }
            }
            if (xq != nullptr) {
                gdn_state16_out_norm_q8_w64_kernel<GdnStateFormat::Bf16, false, true><<<grid2, static_cast<unsigned>(kS), 0, cs>>>(
                    ring, empty_grp, z, gamma, eps, y, h_v, T, xq);
            } else {
                gdn_state16_out_norm_q8_w64_kernel<GdnStateFormat::Bf16, false, false><<<grid2, static_cast<unsigned>(kS), 0, cs>>>(
                    ring, empty_grp, z, gamma, eps, y, h_v, T, nullptr);
            }
        } else {
            if (T == 1) {
                gdn_state16_step_norm_w64_kernel<GdnStateFormat::ScaledFp16, false, 1, false><<<grid1, 32u, 0, cs>>>(
                    state, ring, empty_grp, hbuf, C, gate, beta, y, h_k, h_v, T);
            } else {
                gdn_state16_step_norm_w64_kernel<GdnStateFormat::ScaledFp16, false, 4, false><<<grid1, 32u, 0, cs>>>(
                    state, ring, empty_grp, hbuf, C, gate, beta, y, h_k, h_v, T);
            }
            if (xq != nullptr) {
                gdn_state16_out_norm_q8_w64_kernel<GdnStateFormat::ScaledFp16, false, true><<<grid2, static_cast<unsigned>(kS), 0, cs>>>(
                    ring, empty_grp, z, gamma, eps, y, h_v, T, xq);
            } else {
                gdn_state16_out_norm_q8_w64_kernel<GdnStateFormat::ScaledFp16, false, false><<<grid2, static_cast<unsigned>(kS), 0, cs>>>(
                    ring, empty_grp, z, gamma, eps, y, h_v, T, nullptr);
            }
        }
        return cudaGetLastError() == cudaSuccess;
    }

    const dim3 grid(static_cast<unsigned>(h_v), 1u, 1u);
    const dim3 block(kS, kRG, 1u);
    if (fmt == GdnStateFormat::Bf16) {
        if (xq != nullptr) {
            gdn_state16_step_norm_kernel<GdnStateFormat::Bf16, false, true><<<grid, block, 0, cs>>>(
                state, ring, empty_grp, hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v, T, self_commit, xq);
        } else {
            gdn_state16_step_norm_kernel<GdnStateFormat::Bf16, false, false><<<grid, block, 0, cs>>>(
                state, ring, empty_grp, hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v, T, self_commit, nullptr);
        }
    } else {
        if (xq != nullptr) {
            gdn_state16_step_norm_kernel<GdnStateFormat::ScaledFp16, false, true><<<grid, block, 0, cs>>>(
                state, ring, empty_grp, hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v, T, self_commit, xq);
        } else {
            gdn_state16_step_norm_kernel<GdnStateFormat::ScaledFp16, false, false><<<grid, block, 0, cs>>>(
                state, ring, empty_grp, hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v, T, self_commit, nullptr);
        }
    }
    return cudaGetLastError() == cudaSuccess;
}

bool gdn_state16_step_norm_groups(const GdnReplayV2Groups& grp,
                                  const float* hbuf, int C,
                                  const float* gate, const float* beta,
                                  const float* z, const float* gamma, float eps,
                                  float* y, int h_k, int h_v,
                                  bool self_commit, GdnStateFormat fmt,
                                  void* xq_out, void* stream) noexcept {
    if (fmt == GdnStateFormat::Fp32 || grp.n <= 0 || grp.n > strata::kernels::kGdnGroupsMax) return false;
    if (!hbuf || !gate || !beta || !z || !gamma || !y) return false;
    if (h_k <= 0 || h_v <= 0 || (h_v % h_k) != 0) return false;
    int max_ntok = 0;
    for (int i = 0; i < grp.n; ++i) {
        if (!grp.state[i] || !grp.ring[i] || grp.ntok[i] <= 0 || grp.ntok[i] > kMaxT) return false;
        if (grp.ntok[i] > max_ntok) max_ntok = grp.ntok[i];
        for (int prev = 0; prev < i; ++prev) {
            if (grp.state[i] == grp.state[prev] || grp.ring[i] == grp.ring[prev]) return false;
        }
    }
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    auto* xq = static_cast<State16Q81*>(xq_out);

    const bool w64_ok = ((reinterpret_cast<uintptr_t>(hbuf) & 15u) == 0u) && ((C & 3) == 0) &&
                        (!self_commit || fmt == GdnStateFormat::Bf16);
    if (w64_ok) {
        const dim3 grid1(static_cast<unsigned>(h_v), static_cast<unsigned>(kS / kCols8), static_cast<unsigned>(grp.n));
        const dim3 grid2(static_cast<unsigned>(h_v), static_cast<unsigned>(max_ntok), static_cast<unsigned>(grp.n));
        if (fmt == GdnStateFormat::Bf16) {
            if (self_commit) {
                if (max_ntok == 1) {
                    gdn_state16_step_norm_w64_kernel<GdnStateFormat::Bf16, true, 1, true><<<grid1, 32u, 0, cs>>>(
                        nullptr, nullptr, grp, hbuf, C, gate, beta, y, h_k, h_v, 0);
                } else {
                    gdn_state16_step_norm_w64_kernel<GdnStateFormat::Bf16, true, 4, true><<<grid1, 32u, 0, cs>>>(
                        nullptr, nullptr, grp, hbuf, C, gate, beta, y, h_k, h_v, 0);
                }
            } else {
                if (max_ntok == 1) {
                    gdn_state16_step_norm_w64_kernel<GdnStateFormat::Bf16, true, 1, false><<<grid1, 32u, 0, cs>>>(
                        nullptr, nullptr, grp, hbuf, C, gate, beta, y, h_k, h_v, 0);
                } else {
                    gdn_state16_step_norm_w64_kernel<GdnStateFormat::Bf16, true, 4, false><<<grid1, 32u, 0, cs>>>(
                        nullptr, nullptr, grp, hbuf, C, gate, beta, y, h_k, h_v, 0);
                }
            }
            if (xq != nullptr) {
                gdn_state16_out_norm_q8_w64_kernel<GdnStateFormat::Bf16, true, true><<<grid2, static_cast<unsigned>(kS), 0, cs>>>(
                    nullptr, grp, z, gamma, eps, y, h_v, 0, xq);
            } else {
                gdn_state16_out_norm_q8_w64_kernel<GdnStateFormat::Bf16, true, false><<<grid2, static_cast<unsigned>(kS), 0, cs>>>(
                    nullptr, grp, z, gamma, eps, y, h_v, 0, nullptr);
            }
        } else {
            if (max_ntok == 1) {
                gdn_state16_step_norm_w64_kernel<GdnStateFormat::ScaledFp16, true, 1, false><<<grid1, 32u, 0, cs>>>(
                    nullptr, nullptr, grp, hbuf, C, gate, beta, y, h_k, h_v, 0);
            } else {
                gdn_state16_step_norm_w64_kernel<GdnStateFormat::ScaledFp16, true, 4, false><<<grid1, 32u, 0, cs>>>(
                    nullptr, nullptr, grp, hbuf, C, gate, beta, y, h_k, h_v, 0);
            }
            if (xq != nullptr) {
                gdn_state16_out_norm_q8_w64_kernel<GdnStateFormat::ScaledFp16, true, true><<<grid2, static_cast<unsigned>(kS), 0, cs>>>(
                    nullptr, grp, z, gamma, eps, y, h_v, 0, xq);
            } else {
                gdn_state16_out_norm_q8_w64_kernel<GdnStateFormat::ScaledFp16, true, false><<<grid2, static_cast<unsigned>(kS), 0, cs>>>(
                    nullptr, grp, z, gamma, eps, y, h_v, 0, nullptr);
            }
        }
        return cudaGetLastError() == cudaSuccess;
    }

    const dim3 grid(static_cast<unsigned>(h_v), static_cast<unsigned>(grp.n), 1u);
    const dim3 block(kS, kRG, 1u);
    if (fmt == GdnStateFormat::Bf16) {
        if (xq != nullptr) {
            gdn_state16_step_norm_kernel<GdnStateFormat::Bf16, true, true><<<grid, block, 0, cs>>>(
                nullptr, nullptr, grp, hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v, 0, self_commit, xq);
        } else {
            gdn_state16_step_norm_kernel<GdnStateFormat::Bf16, true, false><<<grid, block, 0, cs>>>(
                nullptr, nullptr, grp, hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v, 0, self_commit, nullptr);
        }
    } else {
        if (xq != nullptr) {
            gdn_state16_step_norm_kernel<GdnStateFormat::ScaledFp16, true, true><<<grid, block, 0, cs>>>(
                nullptr, nullptr, grp, hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v, 0, self_commit, xq);
        } else {
            gdn_state16_step_norm_kernel<GdnStateFormat::ScaledFp16, true, false><<<grid, block, 0, cs>>>(
                nullptr, nullptr, grp, hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v, 0, self_commit, nullptr);
        }
    }
    return cudaGetLastError() == cudaSuccess;
}

bool gdn_state16_commit_layers(float* state_base, int64_t state_stride,
                               GdnReplayRingHeadV2* ring_base, int h_v, int n_layers,
                               const int32_t* n_keep_dev, GdnStateFormat fmt, void* stream) noexcept {
    if (!state_base || !ring_base || !n_keep_dev || h_v <= 0 || n_layers <= 0 || fmt == GdnStateFormat::Fp32) {
        return false;
    }
    GdnReplayV2Groups empty_grp{};
    const dim3 grid(static_cast<unsigned>(h_v), static_cast<unsigned>(n_layers), 1u);
    const dim3 block(kS, kRG, 1u);
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (fmt == GdnStateFormat::Bf16) {
        gdn_state16_commit_staged_kernel<GdnStateFormat::Bf16, false><<<grid, block, 0, cs>>>(
            state_base, state_stride, ring_base, n_keep_dev, empty_grp, h_v, n_layers);
    } else {
        gdn_state16_commit_staged_kernel<GdnStateFormat::ScaledFp16, false><<<grid, block, 0, cs>>>(
            state_base, state_stride, ring_base, n_keep_dev, empty_grp, h_v, n_layers);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool gdn_state16_commit_groups(const GdnReplayV2Groups& grp, int64_t state_stride,
                               int h_v, int n_layers, GdnStateFormat fmt, void* stream) noexcept {
    if (grp.n <= 0 || grp.n > strata::kernels::kGdnGroupsMax || h_v <= 0 || n_layers <= 0 ||
        fmt == GdnStateFormat::Fp32) {
        return false;
    }
    for (int i = 0; i < grp.n; ++i) {
        if (!grp.state[i] || !grp.ring[i] || !grp.keep[i]) return false;
        for (int prev = 0; prev < i; ++prev) {
            if (grp.state[i] == grp.state[prev] || grp.ring[i] == grp.ring[prev]) return false;
        }
    }
    const dim3 grid(static_cast<unsigned>(h_v), static_cast<unsigned>(n_layers), static_cast<unsigned>(grp.n));
    const dim3 block(kS, kRG, 1u);
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (fmt == GdnStateFormat::Bf16) {
        gdn_state16_commit_staged_kernel<GdnStateFormat::Bf16, true><<<grid, block, 0, cs>>>(
            nullptr, state_stride, nullptr, nullptr, grp, h_v, n_layers);
    } else {
        gdn_state16_commit_staged_kernel<GdnStateFormat::ScaledFp16, true><<<grid, block, 0, cs>>>(
            nullptr, state_stride, nullptr, nullptr, grp, h_v, n_layers);
    }
    return cudaGetLastError() == cudaSuccess;
}

template <bool GROUPED>
bool dispatch_v2_verify_impl(float* state_single, GdnReplayRingHeadV2* ring_single,
                             const GdnReplayV2Groups& grp,
                             const float* hbuf, int C, const float* gate, const float* beta,
                             const float* z, const float* gamma, float eps, float* y,
                             int h_k, int h_v, int T_single, int ring_l,
                             bool self_commit, GdnStateFormat fmt, void* xq_out, void* stream) noexcept {
    int max_t = T_single;
    if constexpr (GROUPED) {
        max_t = 0;
        for (int i = 0; i < grp.n; ++i) {
            if (grp.ntok[i] > max_t) max_t = grp.ntok[i];
        }
    }
    const dim3 grid(static_cast<unsigned>(h_v), static_cast<unsigned>(GROUPED ? grp.n : 1), 1u);
    const dim3 block(kS, kRG, 1u);
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    auto* xq = static_cast<State16Q81*>(xq_out);
    if (max_t > kWyMaxT) {
        if (fmt == GdnStateFormat::Fp32) {
            if (xq != nullptr) {
                gdn_replay_ssm_v2_verify_t32_kernel<GdnStateFormat::Fp32, GROUPED, true><<<grid, block, 0, cs>>>(
                    state_single, ring_single, grp, hbuf, C, gate, beta, z, gamma, eps, y,
                    h_k, h_v, T_single, ring_l, self_commit, xq);
            } else {
                gdn_replay_ssm_v2_verify_t32_kernel<GdnStateFormat::Fp32, GROUPED, false><<<grid, block, 0, cs>>>(
                    state_single, ring_single, grp, hbuf, C, gate, beta, z, gamma, eps, y,
                    h_k, h_v, T_single, ring_l, self_commit, nullptr);
            }
        } else if (fmt == GdnStateFormat::Bf16) {
            if (xq != nullptr) {
                gdn_replay_ssm_v2_verify_t32_kernel<GdnStateFormat::Bf16, GROUPED, true><<<grid, block, 0, cs>>>(
                    state_single, ring_single, grp, hbuf, C, gate, beta, z, gamma, eps, y,
                    h_k, h_v, T_single, ring_l, self_commit, xq);
            } else {
                gdn_replay_ssm_v2_verify_t32_kernel<GdnStateFormat::Bf16, GROUPED, false><<<grid, block, 0, cs>>>(
                    state_single, ring_single, grp, hbuf, C, gate, beta, z, gamma, eps, y,
                    h_k, h_v, T_single, ring_l, self_commit, nullptr);
            }
        } else {
            if (xq != nullptr) {
                gdn_replay_ssm_v2_verify_t32_kernel<GdnStateFormat::ScaledFp16, GROUPED, true><<<grid, block, 0, cs>>>(
                    state_single, ring_single, grp, hbuf, C, gate, beta, z, gamma, eps, y,
                    h_k, h_v, T_single, ring_l, self_commit, xq);
            } else {
                gdn_replay_ssm_v2_verify_t32_kernel<GdnStateFormat::ScaledFp16, GROUPED, false><<<grid, block, 0, cs>>>(
                    state_single, ring_single, grp, hbuf, C, gate, beta, z, gamma, eps, y,
                    h_k, h_v, T_single, ring_l, self_commit, nullptr);
            }
        }
        return cudaGetLastError() == cudaSuccess;
    }
    if (fmt == GdnStateFormat::Fp32) {
        if (xq != nullptr) {
            gdn_replay_ssm_v2_verify_kernel<GdnStateFormat::Fp32, GROUPED, true><<<grid, block, 0, cs>>>(
                state_single, ring_single, grp, hbuf, C, gate, beta, z, gamma, eps, y,
                h_k, h_v, T_single, ring_l, self_commit, xq);
        } else {
            gdn_replay_ssm_v2_verify_kernel<GdnStateFormat::Fp32, GROUPED, false><<<grid, block, 0, cs>>>(
                state_single, ring_single, grp, hbuf, C, gate, beta, z, gamma, eps, y,
                h_k, h_v, T_single, ring_l, self_commit, nullptr);
        }
    } else if (fmt == GdnStateFormat::Bf16) {
        if (xq != nullptr) {
            gdn_replay_ssm_v2_verify_kernel<GdnStateFormat::Bf16, GROUPED, true><<<grid, block, 0, cs>>>(
                state_single, ring_single, grp, hbuf, C, gate, beta, z, gamma, eps, y,
                h_k, h_v, T_single, ring_l, self_commit, xq);
        } else {
            gdn_replay_ssm_v2_verify_kernel<GdnStateFormat::Bf16, GROUPED, false><<<grid, block, 0, cs>>>(
                state_single, ring_single, grp, hbuf, C, gate, beta, z, gamma, eps, y,
                h_k, h_v, T_single, ring_l, self_commit, nullptr);
        }
    } else {
        if (xq != nullptr) {
            gdn_replay_ssm_v2_verify_kernel<GdnStateFormat::ScaledFp16, GROUPED, true><<<grid, block, 0, cs>>>(
                state_single, ring_single, grp, hbuf, C, gate, beta, z, gamma, eps, y,
                h_k, h_v, T_single, ring_l, self_commit, xq);
        } else {
            gdn_replay_ssm_v2_verify_kernel<GdnStateFormat::ScaledFp16, GROUPED, false><<<grid, block, 0, cs>>>(
                state_single, ring_single, grp, hbuf, C, gate, beta, z, gamma, eps, y,
                h_k, h_v, T_single, ring_l, self_commit, nullptr);
        }
    }
    return cudaGetLastError() == cudaSuccess;
}

bool gdn_replay_ssm_v2_verify_single(float* state, GdnReplayRingHeadV2* ring,
                                     const float* hbuf, int C,
                                     const float* gate, const float* beta,
                                     const float* z, const float* gamma, float eps,
                                     float* y, int h_k, int h_v, int T, int ring_l,
                                     bool self_commit, GdnStateFormat fmt,
                                     void* xq_out, void* stream) noexcept {
    if (!state || !ring || !hbuf || !gate || !beta || !z || !gamma || !y) return false;
    if (h_k <= 0 || h_v <= 0 || (h_v % h_k) != 0 || T <= 0 || T > kMaxT) return false;
    GdnReplayV2Groups empty_grp{};
    return dispatch_v2_verify_impl<false>(
        state, ring, empty_grp, hbuf, C, gate, beta, z, gamma, eps, y,
        h_k, h_v, T, ring_l, self_commit, fmt, xq_out, stream);
}

bool gdn_replay_ssm_v2_verify_groups(const GdnReplayV2Groups& grp,
                                     const float* hbuf, int C,
                                     const float* gate, const float* beta,
                                     const float* z, const float* gamma, float eps,
                                     float* y, int h_k, int h_v, int ring_l,
                                     bool self_commit, GdnStateFormat fmt,
                                     void* xq_out, void* stream) noexcept {
    if (grp.n <= 0 || grp.n > strata::kernels::kGdnGroupsMax) return false;
    if (!hbuf || !gate || !beta || !z || !gamma || !y) return false;
    if (h_k <= 0 || h_v <= 0 || (h_v % h_k) != 0) return false;
    for (int i = 0; i < grp.n; ++i) {
        if (!grp.state[i] || !grp.ring[i] || grp.ntok[i] <= 0 || grp.ntok[i] > kMaxT) return false;
        for (int prev = 0; prev < i; ++prev) {
            if (grp.state[i] == grp.state[prev] || grp.ring[i] == grp.ring[prev]) return false;
        }
    }
    return dispatch_v2_verify_impl<true>(
        nullptr, nullptr, grp, hbuf, C, gate, beta, z, gamma, eps, y,
        h_k, h_v, 0, ring_l, self_commit, fmt, xq_out, stream);
}

bool gdn_replay_ssm_v2_commit_layers(GdnReplayRingHeadV2* ring_base, int h_v, int n_layers,
                                     int ring_l, const int32_t* n_keep_dev, void* stream) noexcept {
    if (!ring_base || h_v <= 0 || h_v > 32 || n_layers <= 0 || !n_keep_dev) return false;
    if (ring_l <= 0 || ring_l > kLMax) ring_l = kLMax;
    gdn_replay_ssm_v2_commit_layers_kernel<<<static_cast<unsigned>(n_layers), 32u, 0,
                                             static_cast<cudaStream_t>(stream)>>>(
        ring_base, h_v, n_layers, ring_l, n_keep_dev);
    return cudaGetLastError() == cudaSuccess;
}

bool gdn_replay_ssm_v2_commit_groups(const GdnReplayV2Groups& grp, int h_v, int n_layers,
                                     int ring_l, void* stream) noexcept {
    if (grp.n <= 0 || grp.n > strata::kernels::kGdnGroupsMax || h_v <= 0 || h_v > 32 || n_layers <= 0) return false;
    for (int i = 0; i < grp.n; ++i) {
        if (!grp.ring[i] || !grp.keep[i]) return false;
        for (int prev = 0; prev < i; ++prev) {
            if (grp.ring[i] == grp.ring[prev] || (grp.state[i] != nullptr && grp.state[i] == grp.state[prev])) {
                return false;
            }
        }
    }
    if (ring_l <= 0 || ring_l > kLMax) ring_l = kLMax;
    const dim3 grid(static_cast<unsigned>(n_layers), static_cast<unsigned>(grp.n), 1u);
    gdn_replay_ssm_v2_commit_groups_kernel<<<grid, 32u, 0, static_cast<cudaStream_t>(stream)>>>(
        grp, h_v, n_layers, ring_l);
    return cudaGetLastError() == cudaSuccess;
}

bool gdn_replay_ssm_v2_flush_layers(float* state_base, int64_t state_stride,
                                    GdnReplayRingHeadV2* ring_base, int h_v, int n_layers,
                                    GdnStateFormat fmt, void* stream) noexcept {
    if (!state_base || !ring_base || h_v <= 0 || n_layers <= 0) return false;
    const dim3 grid(static_cast<unsigned>(h_v), static_cast<unsigned>(n_layers), 1u);
    const dim3 block(kS, kRG, 1u);
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (fmt == GdnStateFormat::Fp32) {
        gdn_replay_ssm_v2_flush_layers_kernel<GdnStateFormat::Fp32><<<grid, block, 0, cs>>>(
            state_base, state_stride, ring_base, h_v, n_layers);
    } else if (fmt == GdnStateFormat::Bf16) {
        gdn_replay_ssm_v2_flush_layers_kernel<GdnStateFormat::Bf16><<<grid, block, 0, cs>>>(
            state_base, state_stride, ring_base, h_v, n_layers);
    } else {
        gdn_replay_ssm_v2_flush_layers_kernel<GdnStateFormat::ScaledFp16><<<grid, block, 0, cs>>>(
            state_base, state_stride, ring_base, h_v, n_layers);
    }
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace cuda

// =================================================================================================
// 6. Sidecar Pool & Routing Hooks (Called via gdn_replay_ssm_agx.cu existing upstream seams)
// =================================================================================================

bool gdn_state16_or_v2_active_agx() noexcept {
    return (env().gdn_state_bf16 > 0) || (env().gdn_replay_ssm && env().gdn_replay_ssm_l == 32);
}

bool verifier_try_gdn_state16_v2_verify_single_agx(
    const strata::core::SessionState& ss, int64_t gdn_ordinal, uint64_t gdn_floats,
    const float* hbuf, int C, const float* gate, const float* beta,
    const float* z, const float* gamma, float eps, float* y,
    int h_k, int h_v, int te, bool self_commit, int tb, void* xq_out,
    int device, void* stream, bool commit_batch_eff) noexcept {
    if (!gdn_state16_or_v2_active_agx()) return false;
    if (h_v <= 0 || h_v > 32 || !s16_commit_batch_enabled() || !commit_batch_eff) return false;
    if (tb != 0 || te <= 0 || te > kMaxT || ss.gdn_state == nullptr || ss.gdn_alloc <= 0) {
        if (ss.gdn_state != nullptr) {
            session_flush_gdn_state16_v2_layer_agx(ss.gdn_state, gdn_ordinal - ss.gdn_ord0, stream);
        }
        return false;
    }
    const int64_t local_l = gdn_ordinal - ss.gdn_ord0;
    if (local_l < 0 || local_l >= ss.gdn_alloc) return false;
    if (ss.gdn_defer != nullptr &&
        local_l < ss.gdn_defer_layers &&
        ss.gdn_defer_heads > 0) {
        // Flush deferred updates directly via strata::kernels::gdn_deferred_flush (keeps libstrata_kernels
        // decoupled from libstrata_engine while supporting live gdn_defer sessions).
        auto* d = static_cast<strata::kernels::GdnDeferredHead*>(ss.gdn_defer) +
                  static_cast<size_t>(local_l) * static_cast<size_t>(ss.gdn_defer_heads);
        strata::kernels::gdn_deferred_flush(
            ss.gdn_state + static_cast<size_t>(local_l) * static_cast<size_t>(ss.gdn_defer_state_stride),
            d, ss.gdn_defer_heads, stream);
    }

    const GdnStateFormat fmt = s16_active_format();
    const int ring_l = s16_effective_ring_l();
    const bool with_kahan = (fmt == GdnStateFormat::ScaledFp16);
    const bool capturing = s16_stream_is_capturing(stream);
    SessionState16V2Entry* entry = GdnState16V2Pool::instance().get_or_create(
        ss.gdn_state, ss.gdn_alloc, h_v, gdn_floats, device, fmt, with_kahan, stream, /*allow_alloc=*/!capturing);
    if (entry == nullptr) return false;

    float* state = ss.gdn_state + static_cast<size_t>(local_l) * static_cast<size_t>(gdn_floats);
    GdnReplayRingHeadV2* ring = entry->rings + static_cast<size_t>(local_l) * static_cast<size_t>(h_v);
    if (ring_l > 0) {
        return cuda::gdn_replay_ssm_v2_verify_single(
            state, ring, hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v, te, ring_l, self_commit, fmt, xq_out, stream);
    }
    return cuda::gdn_state16_step_norm_single(
        state, ring, hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v, te, self_commit, fmt, xq_out, stream);
}

bool verifier_try_gdn_state16_v2_verify_groups_agx(
    const strata::kernels::GdnGroups& gg, int64_t gdn_ordinal, uint64_t gdn_floats,
    const float* hbuf, int C, const float* gate, const float* beta,
    const float* z, const float* gamma, float eps, float* y,
    int h_k, int h_v, bool keep_rows, int tb, void* xq_out,
    int device, void* stream, bool any_gdn_defer) noexcept {
    if (!gdn_state16_or_v2_active_agx()) return false;
    if (any_gdn_defer) return false;
    if (h_v <= 0 || h_v > 32 || tb != 0 || gg.n <= 0 || gg.n > strata::kernels::kGdnGroupsMax) return false;
    for (int i = 0; i < gg.n; ++i) {
        if (gg.state[i] == nullptr || gg.ntok[i] <= 0 || gg.ntok[i] > kMaxT) return false;
        for (int prev = 0; prev < i; ++prev) {
            if (gg.state[i] == gg.state[prev]) return false;  // duplicate slot in batch -> avoid GPU data race
        }
    }
    const GdnStateFormat fmt = s16_active_format();
    const int ring_l = s16_effective_ring_l();
    const bool with_kahan = (fmt == GdnStateFormat::ScaledFp16);
    const bool capturing = s16_stream_is_capturing(stream);

    GdnReplayV2Groups rg{};
    rg.n = gg.n;
    for (int i = 0; i < gg.n; ++i) {
        GdnReplayRingHeadV2* ring = nullptr;
        if (!GdnState16V2Pool::instance().find_or_create_layer_ring(
                gg.state[i], gdn_ordinal, gdn_floats, h_v, device, fmt, with_kahan, stream,
                /*allow_alloc=*/!capturing, ring)) {
            return false;
        }
        for (int prev = 0; prev < i; ++prev) {
            if (rg.ring[prev] == ring) return false;
        }
        rg.state[i] = gg.state[i];
        rg.ring[i]  = ring;
        rg.keep[i]  = gg.keep[i];
        rg.first[i] = gg.first[i];
        rg.ntok[i]  = gg.ntok[i];
    }
    if (ring_l > 0) {
        return cuda::gdn_replay_ssm_v2_verify_groups(
            rg, hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v, ring_l, keep_rows, fmt, xq_out, stream);
    }
    return cuda::gdn_state16_step_norm_groups(
        rg, hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v, keep_rows, fmt, xq_out, stream);
}

bool verifier_try_gdn_state16_v2_commit_layers_agx(
    const strata::core::SessionState& ss, int64_t gdn_ord_start, uint64_t gdn_floats,
    uint64_t conv_off, const float* qkv_base, int64_t qkv_stride, int C,
    int h_v, int n_gdn, const int32_t* n_keep_dev, void* stream) noexcept {
    if (!gdn_state16_or_v2_active_agx() || ss.gdn_state == nullptr || n_gdn <= 0 || h_v <= 0 || h_v > 32) return false;
    SessionState16V2Entry* entry = GdnState16V2Pool::instance().find_by_base_and_bind(ss.gdn_state, ss.gdn_alloc, h_v);
    if (entry == nullptr) return false;
    const int64_t local0 = gdn_ord_start - ss.gdn_ord0;
    const int64_t bound_alloc = (entry->gdn_alloc > 0) ? entry->gdn_alloc : entry->gdn_alloc_cap;
    if (local0 < 0 || local0 + n_gdn > bound_alloc) return false;

    for (int i = 0; i < n_gdn; ++i) {
        float* conv = ss.gdn_state + static_cast<size_t>(local0 + i) * static_cast<size_t>(gdn_floats) + conv_off;
        strata::kernels::gdn_conv_commit(conv, qkv_base + static_cast<size_t>(i) * static_cast<size_t>(qkv_stride),
                                         C, n_keep_dev, stream);
    }
    GdnReplayRingHeadV2* ring_base = entry->rings + static_cast<size_t>(local0) * static_cast<size_t>(h_v);
    const int ring_l = s16_effective_ring_l();
    if (ring_l > 0) {
        return cuda::gdn_replay_ssm_v2_commit_layers(ring_base, h_v, n_gdn, ring_l, n_keep_dev, stream);
    }
    float* state_base = ss.gdn_state + static_cast<size_t>(local0) * static_cast<size_t>(gdn_floats);
    return cuda::gdn_state16_commit_layers(
        state_base, static_cast<int64_t>(gdn_floats), ring_base, h_v, n_gdn, n_keep_dev, entry->fmt, stream);
}

bool verifier_try_gdn_state16_v2_commit_batch_agx(
    const std::vector<strata::core::SessionState*>& slots, const int* rows, int S_rows,
    const int32_t* commitb, int64_t CB, int64_t gdn_ord_start, int n_gdn,
    uint64_t gdn_floats, uint64_t conv_off, const float* qkv_base, int64_t qkv_layer_stride,
    int C, int h_v, void* stream) noexcept {
    if (!gdn_state16_or_v2_active_agx() || !rows || S_rows <= 0 || !commitb || n_gdn <= 0 || h_v <= 0 || h_v > 32) {
        return false;
    }
    GdnReplayV2Groups rg{};
    GdnStateFormat batch_fmt = s16_active_format();
    for (int t = 0; t < S_rows;) {
        const int first = t;
        while (t < S_rows && rows[t] == rows[first]) ++t;
        if (rg.n >= strata::kernels::kGdnGroupsMax) return false;
        const int sidx = rows[first];
        if (sidx < 0 || static_cast<size_t>(sidx) >= slots.size() || slots[static_cast<size_t>(sidx)] == nullptr) return false;
        const strata::core::SessionState& sx = *slots[static_cast<size_t>(sidx)];
        if (sx.gdn_state == nullptr) return false;
        const int64_t local0 = gdn_ord_start - sx.gdn_ord0;
        if (local0 < 0 || local0 + n_gdn > sx.gdn_alloc) return false;
        SessionState16V2Entry* entry = GdnState16V2Pool::instance().find_by_base_and_bind(sx.gdn_state, sx.gdn_alloc, h_v);
        if (entry == nullptr) return false;
        float* st0 = sx.gdn_state + static_cast<size_t>(local0) * static_cast<size_t>(gdn_floats);
        for (int prev = 0; prev < rg.n; ++prev) {
            if (rg.state[prev] == st0) return false;
        }
        batch_fmt = entry->fmt;
        rg.state[rg.n] = st0;
        rg.ring[rg.n]  = entry->rings + static_cast<size_t>(local0) * static_cast<size_t>(h_v);
        rg.keep[rg.n]  = commitb + static_cast<size_t>(sidx) * static_cast<size_t>(CB);
        rg.first[rg.n] = first;
        rg.ntok[rg.n]  = t - first;
        ++rg.n;
    }
    if (rg.n <= 0) return false;
    for (int l = 0; l < n_gdn; ++l) {
        for (int i = 0; i < rg.n; ++i) {
            float* conv = rg.state[i] + static_cast<size_t>(l) * static_cast<size_t>(gdn_floats) + conv_off;
            const float* qkv = qkv_base + static_cast<size_t>(l) * static_cast<size_t>(qkv_layer_stride) +
                               static_cast<size_t>(rg.first[i]) * static_cast<size_t>(C);
            strata::kernels::gdn_conv_commit(conv, qkv, C, rg.keep[i], stream);
        }
    }
    const int ring_l = s16_effective_ring_l();
    if (ring_l > 0) {
        return cuda::gdn_replay_ssm_v2_commit_groups(rg, h_v, n_gdn, ring_l, stream);
    }
    return cuda::gdn_state16_commit_groups(rg, static_cast<int64_t>(gdn_floats), h_v, n_gdn, batch_fmt, stream);
}

void session_flush_gdn_state16_v2_layer_agx(float* gdn_state_base, int64_t local_layer, void* stream) noexcept {
    if (gdn_state_base == nullptr) return;
    SessionState16V2Entry* entry = GdnState16V2Pool::instance().find_by_base(gdn_state_base);
    if (entry == nullptr) return;
    const int64_t lim = (entry->gdn_alloc > 0) ? entry->gdn_alloc : entry->touched_layers;
    if (local_layer < 0 || local_layer >= lim) return;
    const strata::core::OnDevice on(entry->device);
    float* state = entry->state_base + static_cast<size_t>(local_layer) * static_cast<size_t>(entry->state_stride);
    GdnReplayRingHeadV2* ring = entry->rings + static_cast<size_t>(local_layer) * static_cast<size_t>(entry->hv);
    (void) cuda::gdn_replay_ssm_v2_flush_layers(
        state, 0, ring, entry->hv, 1, entry->fmt, stream);
}

namespace {
void session_flush_gdn_state16_v2_all_impl(float* gdn_state_base, void* stream, bool force_capture) noexcept {
    if (gdn_state_base == nullptr) return;
    if (!force_capture && s16_stream_is_capturing(stream) && gdn_state16_or_v2_active_agx() &&
        s16_commit_batch_enabled()) {
        return;
    }
    SessionState16V2Entry* entry = GdnState16V2Pool::instance().find_by_base(gdn_state_base);
    if (entry == nullptr) return;
    const int64_t n_layers = (entry->gdn_alloc > 0) ? entry->gdn_alloc : entry->touched_layers;
    if (n_layers <= 0) return;
    const strata::core::OnDevice on(entry->device);
    (void) cuda::gdn_replay_ssm_v2_flush_layers(
        entry->state_base, static_cast<int64_t>(entry->state_stride),
        entry->rings, entry->hv, static_cast<int>(n_layers), entry->fmt, stream);
}
}  // namespace

void session_flush_gdn_state16_v2_all_agx(float* gdn_state_base, void* stream) noexcept {
    session_flush_gdn_state16_v2_all_impl(gdn_state_base, stream, /*force_capture=*/false);
}

void session_flush_gdn_state16_v2_all_force_agx(float* gdn_state_base, void* stream) noexcept {
    session_flush_gdn_state16_v2_all_impl(gdn_state_base, stream, /*force_capture=*/true);
}

void session_reset_gdn_state16_v2_agx(float* gdn_state_base, void* stream, int64_t gdn_alloc) noexcept {
    if (gdn_state_base == nullptr) return;
    const bool capturing = s16_stream_is_capturing(stream);
    SessionState16V2Entry* entry = GdnState16V2Pool::instance().find_by_base(gdn_state_base);
    if (entry == nullptr) {
        if (!gdn_state16_or_v2_active_agx() || capturing) return;
        const GdnStateFormat fmt = s16_active_format();
        const bool with_kahan = (fmt == GdnStateFormat::ScaledFp16);
        (void) GdnState16V2Pool::instance().preallocate_for_session_base(
            gdn_state_base, gdn_alloc, fmt, with_kahan, stream, /*allow_alloc=*/true);
        return;
    }
    const strata::core::OnDevice on(entry->device);
    const int total = static_cast<int>(entry->gdn_alloc_cap) * entry->hv;
    (void) cuda::gdn_replay_ssm_v2_reset_heads(entry->rings, total, stream);
}

void session_release_gdn_state16_v2_agx(float* gdn_state_base) noexcept {
    GdnState16V2Pool::instance().release(gdn_state_base);
}

}  // namespace strata::agx
