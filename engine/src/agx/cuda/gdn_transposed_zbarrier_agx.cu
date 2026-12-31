// src/agx/cuda/gdn_transposed_zbarrier_agx.cu - FP32 transposed zero-barrier GDN decode
// (`STRATA_GDN_STATE_TRANSPOSED=1`, default 0 -> upstream path).
// Compiled into `strata_kernels` without `-use_fast_math` (matches verify_kernels.cu IEEE-754 FMA/FADD).
// Preserves FP32 recurrent state in transposed `S[hv][dv][dk]` layout (128 B float4 coalesced along dk):
//   - Pass 1 (Recurrence): 128 thr/CTA (`__launch_bounds__(128, 8)`), `dim3(h_v, 16, G)` (`512*G` CTAs),
//     0 B SMEM, 0 `__syncthreads()`, 0 B ptxas reg-spills, warp-hoisted `__expf(gate)` + `beta`.
//   - Pass 2 (RMSNorm(128) + sigmoid/SiLU + optional Q8_1): 128 thr/CTA, 16 B SMEM, skipped on state_only.
//   - 1-shot 32x33 bank-conflict-free GPU transpose for boundary transitions.

#define STRATA_Q81_FASTMATH_DIV 1
#include "strata/kernels/q8_1_finite.hpp"
#include "strata/kernels/gdn_pairing.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include "strata/agx/gdn_transposed_zbarrier.hpp"
#include "strata/core/geometry.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>

namespace strata::agx::cuda {
namespace {

constexpr int kS = 128;
static_assert(kS == strata::core::kCompiledGeometry.ssm_state_size,
              "gdn_transposed_zbarrier_agx is compiled for core/geometry.hpp");

#if !defined(__HIPCC__) && defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 1)) && \
    (!defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 700))
#define STRATA_AGX_GDN_TR_GRID_CONST const __grid_constant__
#else
#define STRATA_AGX_GDN_TR_GRID_CONST const
#endif

struct GdnTransposedQ81 {
    half2  ds;
    int8_t qs[32];
};
static_assert(sizeof(GdnTransposedQ81) == 36, "GdnTransposedQ81 must match 36-byte block_q8_1");

__device__ __forceinline__ float4 gdn_tr_ld_cs_v4(const float4* p) {
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
    float4 v;
    asm volatile("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
#else
    return *p;
#endif
}

__device__ __forceinline__ void gdn_tr_st_cs_v4(float4* p, float4 v) {
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
                 :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
#else
    *p = v;
#endif
}

__device__ __forceinline__ float gdn_tr_dot4_fma(float4 s, float4 x) {
    float acc = fmaf(s.x, x.x, 0.0f);
    acc = fmaf(s.y, x.y, acc);
    acc = fmaf(s.z, x.z, acc);
    acc = fmaf(s.w, x.w, acc);
    return acc;
}

__device__ __forceinline__ void gdn_tr_warp_sum2_rn(float& a, float& b) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        a = __fadd_rn(a, __shfl_xor_sync(0xffffffffu, a, off));
        b = __fadd_rn(b, __shfl_xor_sync(0xffffffffu, b, off));
    }
}

// Core zero-barrier transposed recurrence step for 1 warp owning 2 adjacent `dv` rows (`dv0, dv1`)
// and 32 lanes owning 4 contiguous `dk` FP32 floats each (`dk = lane * 4 .. lane * 4 + 3`).
// Zero SMEM, zero BAR.SYNC, strictly FP32 state.
template <bool OUT, bool RO_STATE>
__device__ __forceinline__ void gdn_tr_run_warp_rows(
    float* __restrict__ state_base,
    const float* __restrict__ hbuf,
    int C,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    float* __restrict__ y,
    int h_k, int h_v,
    int n, int t_out_begin,
    uint32_t head, uint32_t dv0, uint32_t lane,
    float inv_sqrt_s) {
    const uint32_t u_hv   = static_cast<uint32_t>(h_v);
    const uint32_t u_C    = static_cast<uint32_t>(C);
    const uint32_t u_qh   = static_cast<uint32_t>(STRATA_GDN_QH(static_cast<int>(head), h_k, h_v));
    const uint32_t u_qk   = static_cast<uint32_t>(kS * h_k);
    const uint32_t u_vdim = u_hv << 7;

    float4* const row0 = reinterpret_cast<float4*>(
        state_base + (static_cast<size_t>(head) * static_cast<size_t>(kS) + static_cast<size_t>(dv0)) * static_cast<size_t>(kS));
    float4* const row1 = row0 + (kS / 4);

    float4 s0 = RO_STATE ? __ldg(row0 + lane) : gdn_tr_ld_cs_v4(row0 + lane);
    float4 s1 = RO_STATE ? __ldg(row1 + lane) : gdn_tr_ld_cs_v4(row1 + lane);

    // Warp-hoisted __expf(gate) & beta in 32-token windows (32x fewer SFU MUFU.EX2 ops).
    float g_lane = 0.0f;
    float b_lane = 0.0f;
    if (static_cast<int>(lane) < n) {
        const size_t gb_idx = static_cast<size_t>(lane) * u_hv + head;
        g_lane = __expf(__ldg(gate + gb_idx));
        b_lane = __ldg(beta + gb_idx);
    }

    const uint32_t q_off = u_qh * kS;
    const uint32_t k_off = u_qk + u_qh * kS;
    const uint32_t v_off = 2u * u_qk + head * kS + dv0;

    for (int t = 0; t < n; ++t) {
        const uint32_t lidx = static_cast<uint32_t>(t) & 31u;
        if (t > 0 && lidx == 0u) {
            const int lt = t + static_cast<int>(lane);
            if (lt < n) {
                const size_t gb_idx = static_cast<size_t>(lt) * u_hv + head;
                g_lane = __expf(__ldg(gate + gb_idx));
                b_lane = __ldg(beta + gb_idx);
            }
        }
        const float g = __shfl_sync(0xffffffffu, g_lane, lidx);
        const float b = __shfl_sync(0xffffffffu, b_lane, lidx);

        const float* const ht = hbuf + static_cast<size_t>(t) * u_C;
        const float4 k4 = __ldg(reinterpret_cast<const float4*>(ht + k_off) + lane);

        float kv0 = gdn_tr_dot4_fma(s0, k4);
        float kv1 = gdn_tr_dot4_fma(s1, k4);
        gdn_tr_warp_sum2_rn(kv0, kv1);

        const float v0 = __ldg(ht + v_off);
        const float v1 = __ldg(ht + v_off + 1u);
        const float d0 = (v0 - g * kv0) * b;
        const float d1 = (v1 - g * kv1) * b;

        s0.x = fmaf(g, s0.x, k4.x * d0);
        s0.y = fmaf(g, s0.y, k4.y * d0);
        s0.z = fmaf(g, s0.z, k4.z * d0);
        s0.w = fmaf(g, s0.w, k4.w * d0);
        s1.x = fmaf(g, s1.x, k4.x * d1);
        s1.y = fmaf(g, s1.y, k4.y * d1);
        s1.z = fmaf(g, s1.z, k4.z * d1);
        s1.w = fmaf(g, s1.w, k4.w * d1);

        if constexpr (OUT) {
            if (t >= t_out_begin) {
                const float4 q4 = __ldg(reinterpret_cast<const float4*>(ht + q_off) + lane);
                float o0 = gdn_tr_dot4_fma(s0, q4);
                float o1 = gdn_tr_dot4_fma(s1, q4);
                gdn_tr_warp_sum2_rn(o0, o1);
                if (lane == 0u) {
                    const size_t y_idx = static_cast<size_t>(t) * u_vdim + static_cast<size_t>(head) * kS + dv0;
                    y[y_idx]      = o0 * inv_sqrt_s;
                    y[y_idx + 1u] = o1 * inv_sqrt_s;
                }
            }
        }
    }

    if constexpr (!RO_STATE) {
        gdn_tr_st_cs_v4(row0 + lane, s0);
        gdn_tr_st_cs_v4(row1 + lane, s1);
    }
}

// =================================================================================================
// Kernel 1: Single-Slot Zero-Barrier Transposed Recurrence (`C1` / single-slot verify / self-commit)
// Grid: (h_v, 16, 1) = 512 CTAs, Block: 128 (4 warps x 2 dv rows = 8 dv rows/CTA), 0 B SMEM, 0 BAR.SYNC.
// =================================================================================================
template <bool OUT, bool RO_STATE>
__global__ void __launch_bounds__(128, 8)
gdn_transposed_zbarrier_multi_kernel(float* __restrict__ state,
                                     const float* __restrict__ hbuf, int C,
                                     const float* __restrict__ gate,
                                     const float* __restrict__ beta,
                                     float* __restrict__ y,
                                     int h_k, int h_v, int n_tok,
                                     const int32_t* __restrict__ n_keep,
                                     int t_out_begin) {
    const int n = RO_STATE ? n_tok : (n_keep != nullptr ? *n_keep : n_tok);
    if (n <= 0) return;
    const uint32_t head = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t dv0  = blockIdx.y * 8u + warp * 2u;
    const float inv_sqrt_s = rsqrtf(static_cast<float>(kS));
    gdn_tr_run_warp_rows<OUT, RO_STATE>(
        state, hbuf, C, gate, beta, y, h_k, h_v, n, t_out_begin, head, dv0, lane, inv_sqrt_s);
}

// =================================================================================================
// Kernel 2: Grouped Multi-Slot Zero-Barrier Transposed Recurrence (multi-slot decode batches)
// Grid: (h_v, 16, G) = 512*G CTAs, Block: 128, 0 B SMEM, 0 BAR.SYNC, 0 B ptxas reg-spills.
// =================================================================================================
template <bool OUT, bool RO_STATE>
__global__ void __launch_bounds__(128, 8)
gdn_transposed_zbarrier_groups_kernel(STRATA_AGX_GDN_TR_GRID_CONST strata::kernels::GdnGroups grp,
                                      const float* __restrict__ hbuf, int C,
                                      const float* __restrict__ gate,
                                      const float* __restrict__ beta,
                                      float* __restrict__ y,
                                      int h_k, int h_v) {
    const uint32_t gi = blockIdx.z;
    const int T = grp.ntok[gi];
    const int32_t* keep_ptr = grp.keep[gi];
    const int n = RO_STATE ? T : (keep_ptr != nullptr ? *keep_ptr : T);
    if (n <= 0) return;

    const size_t f = static_cast<size_t>(grp.first[gi]);
    const size_t vdim = static_cast<size_t>(h_v) * kS;
    const uint32_t head = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t dv0  = blockIdx.y * 8u + warp * 2u;
    const float inv_sqrt_s = rsqrtf(static_cast<float>(kS));

    gdn_tr_run_warp_rows<OUT, RO_STATE>(
        grp.state[gi],
        hbuf + f * static_cast<size_t>(C), C,
        gate + f * static_cast<size_t>(h_v),
        beta + f * static_cast<size_t>(h_v),
        OUT ? (y + f * vdim) : nullptr,
        h_k, h_v, n, 0, head, dv0, lane, inv_sqrt_s);
}

// =================================================================================================
// Kernel 3A & 3B: Pass-2 RMSNorm(128) + sigmoid(z)/SiLU(z) + optional Q8_1
// 128 threads/CTA (4 warps, 0 idle warps, 16 B SMEM, 0 B ptxas reg-spills).
// =================================================================================================
template <bool Q, bool SILU>
__device__ __forceinline__ void gdn_tr_out_norm_body(
    float* __restrict__ y_row,
    const float* __restrict__ z_row,
    const float* __restrict__ gamma,
    float eps,
    GdnTransposedQ81* __restrict__ xq_row,
    uint32_t head, uint32_t col) {
    __shared__ float wsum[4];
    const uint32_t off = head * kS + col;
    const float oc = y_row[off];
    float sq_part = __fmul_rn(oc, oc);
#pragma unroll
    for (int o2 = 16; o2 > 0; o2 >>= 1) {
        sq_part = __fadd_rn(sq_part, __shfl_xor_sync(0xffffffffu, sq_part, o2));
    }
    if ((col & 31u) == 0u) wsum[col >> 5] = sq_part;
    __syncthreads();

    const float ss = ((wsum[0] + wsum[1]) + wsum[2]) + wsum[3];
    const float scale = rsqrtf(ss / static_cast<float>(kS) + eps);
    const float zz = z_row[off];
    const float gate_z = SILU ? (zz / (1.0f + __expf(-zz))) : (1.0f / (1.0f + __expf(-zz)));
    float yv = oc * scale * gamma[col] * gate_z;
    y_row[off] = yv;

    if constexpr (Q) {
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
        asm volatile("" : "+f"(yv));
#endif
        float amax = fabsf(yv);
        float sum  = yv;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, o));
        }
        const float d   = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
        const int8_t qv = strata::kernels::q8_1_quant(yv, d, amax);
        xq_row[off >> 5].qs[col & 31u] = qv;
        if ((col & 31u) == 0u) {
            xq_row[off >> 5].ds = strata::kernels::q8_1_ds(d, sum);
        }
    }
}

template <bool Q, bool SILU>
__global__ void __launch_bounds__(kS, 8)
gdn_transposed_out_norm_q8_multi_kernel(const float* __restrict__ z,
                                        const float* __restrict__ gamma,
                                        float eps, float* __restrict__ y,
                                        int h_v, int n_tok,
                                        const int32_t* __restrict__ n_keep,
                                        int t_out_begin,
                                        GdnTransposedQ81* __restrict__ xq) {
    const int n = (n_keep != nullptr) ? *n_keep : n_tok;
    const int t = static_cast<int>(blockIdx.y) + t_out_begin;
    if (t >= n) return;
    const size_t vdim = static_cast<size_t>(h_v) * kS;
    float* const y_row = y + static_cast<size_t>(t) * vdim;
    const float* const z_row = z + static_cast<size_t>(t) * vdim;
    GdnTransposedQ81* const xq_row = Q ? (xq + static_cast<size_t>(t - t_out_begin) * (vdim >> 5)) : nullptr;
    gdn_tr_out_norm_body<Q, SILU>(y_row, z_row, gamma, eps, xq_row, blockIdx.x, threadIdx.x);
}

template <bool ALL_OUT, bool Q>
__global__ void __launch_bounds__(kS, 8)
gdn_transposed_out_norm_q8_groups_kernel(STRATA_AGX_GDN_TR_GRID_CONST strata::kernels::GdnGroups grp,
                                         const float* __restrict__ z,
                                         const float* __restrict__ gamma,
                                         float eps, float* __restrict__ y,
                                         int h_v,
                                         GdnTransposedQ81* __restrict__ xq) {
    const uint32_t gi = blockIdx.z;
    const int T = grp.ntok[gi];
    const int n = ALL_OUT ? T : (grp.keep[gi] != nullptr ? *grp.keep[gi] : T);
    const int t = static_cast<int>(blockIdx.y);
    if (t >= n) return;
    const size_t f = static_cast<size_t>(grp.first[gi]);
    const size_t vdim = static_cast<size_t>(h_v) * kS;
    const size_t row_off = (f + static_cast<size_t>(t)) * vdim;
    GdnTransposedQ81* const xq_row = Q ? (xq + (row_off >> 5)) : nullptr;
    gdn_tr_out_norm_body<Q, false>(y + row_off, z + row_off, gamma, eps, xq_row, blockIdx.x, threadIdx.x);
}

// =================================================================================================
// Kernel 4: Batched Multi-Layer Commit (`gdn_commit_layers` -> 0 B SMEM, 0 BAR.SYNC, float4)
// =================================================================================================
__global__ void __launch_bounds__(256)
gdn_transposed_conv_commit_layers_kernel(float* __restrict__ hist0, long long hist_stride,
                                         const float* __restrict__ qkv0, long long qkv_stride,
                                         int C, const int32_t* __restrict__ n_keep) {
    const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (c >= C) return;
    const int n = *n_keep;
    if (n <= 0) return;
    float* hist = hist0 + static_cast<long long>(blockIdx.y) * hist_stride;
    const float* qkv = qkv0 + static_cast<long long>(blockIdx.y) * qkv_stride;
    float seq[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int src = n + j;
        seq[j] = src < 3 ? hist[c * 3 + src] : qkv[static_cast<size_t>(src - 3) * static_cast<size_t>(C) + c];
    }
    hist[c * 3]     = seq[0];
    hist[c * 3 + 1] = seq[1];
    hist[c * 3 + 2] = seq[2];
}

__global__ void __launch_bounds__(128, 8)
gdn_transposed_commit_layers_kernel(float* __restrict__ state0, long long state_stride,
                                    const float* __restrict__ hbuf0, long long h_stride, int C,
                                    const float* __restrict__ gate0, const float* __restrict__ beta0,
                                    long long gb_stride, int h_k, int h_v,
                                    const int32_t* __restrict__ n_keep) {
    const int n = *n_keep;
    if (n <= 0) return;
    const long long z = static_cast<long long>(blockIdx.z);
    const uint32_t head = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t dv0  = blockIdx.y * 8u + warp * 2u;
    gdn_tr_run_warp_rows<false, false>(
        state0 + z * state_stride,
        hbuf0 + z * h_stride, C,
        gate0 + z * gb_stride,
        beta0 + z * gb_stride,
        nullptr, h_k, h_v, n, 0, head, dv0, lane, 0.0f);
}

// =================================================================================================
// Kernel 5: Batched Multi-Slot Commit (`gdn_commit_slots` -> 0 B SMEM, 0 BAR.SYNC, float4)
// =================================================================================================
__global__ void __launch_bounds__(256)
gdn_transposed_commit_slots_conv_kernel(STRATA_AGX_GDN_TR_GRID_CONST strata::kernels::GdnGroups groups,
                                        int64_t stride, int64_t offset,
                                        const float* __restrict__ qkv,
                                        int channels, int rows, int layers) {
    const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (c >= channels) return;
    const int slot  = static_cast<int>(blockIdx.z) / layers;
    const int layer = static_cast<int>(blockIdx.z) % layers;
    const int count = *groups.keep[slot];
    if (count <= 0 || count > groups.ntok[slot]) return;
    float* history = groups.state[slot] + static_cast<size_t>(layer) * static_cast<size_t>(stride) +
                     static_cast<size_t>(offset) + static_cast<size_t>(c) * 3u;
    const int row = layer * rows + groups.first[slot];
    float vals[3];
#pragma unroll
    for (int step = 0; step < 3; ++step) {
        const int src = count + step;
        vals[step] = src < 3 ? history[src]
                             : qkv[static_cast<size_t>(row + src - 3) * static_cast<size_t>(channels) + c];
    }
#pragma unroll
    for (int step = 0; step < 3; ++step) history[step] = vals[step];
}

__global__ void __launch_bounds__(128, 8)
gdn_transposed_commit_slots_state_kernel(STRATA_AGX_GDN_TR_GRID_CONST strata::kernels::GdnGroups groups,
                                         int64_t stride, const float* __restrict__ hidden,
                                         const float* __restrict__ gate, const float* __restrict__ beta,
                                         int channels, int keys, int heads, int rows, int layers) {
    const int slot  = static_cast<int>(blockIdx.z) / layers;
    const int layer = static_cast<int>(blockIdx.z) % layers;
    const int count = *groups.keep[slot];
    if (count <= 0 || count > groups.ntok[slot]) return;
    float* state = groups.state[slot] + static_cast<size_t>(layer) * static_cast<size_t>(stride);
    const int row = layer * rows + groups.first[slot];
    const uint32_t head = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t dv0  = blockIdx.y * 8u + warp * 2u;
    gdn_tr_run_warp_rows<false, false>(
        state,
        hidden + static_cast<size_t>(row) * static_cast<size_t>(channels), channels,
        gate + static_cast<size_t>(row) * static_cast<size_t>(heads),
        beta + static_cast<size_t>(row) * static_cast<size_t>(heads),
        nullptr, keys, heads, count, 0, head, dv0, lane, 0.0f);
}

// =================================================================================================
// Kernel 6: Single-Token Separate-QKV Recurrence (`fused_gdn_step_norm`, `native_gdn_step`)
// Grid: (h_v, 16), Block: 128, 0 B SMEM, 0 BAR.SYNC, 0 B ptxas reg-spills.
// =================================================================================================
__global__ void __launch_bounds__(128, 8)
gdn_transposed_single_step_kernel(float* __restrict__ state,
                                  const float* __restrict__ q,
                                  const float* __restrict__ k,
                                  const float* __restrict__ v,
                                  const float* __restrict__ gate,
                                  const float* __restrict__ beta,
                                  float* __restrict__ out,
                                  int h_k, int h_v, float scale) {
    const uint32_t head = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t dv0  = blockIdx.y * 8u + warp * 2u;
    const uint32_t u_qh = static_cast<uint32_t>(STRATA_GDN_QH(static_cast<int>(head), h_k, h_v));

    float4* const row0 = reinterpret_cast<float4*>(
        state + (static_cast<size_t>(head) * static_cast<size_t>(kS) + static_cast<size_t>(dv0)) * static_cast<size_t>(kS));
    float4* const row1 = row0 + (kS / 4);

    float4 s0 = gdn_tr_ld_cs_v4(row0 + lane);
    float4 s1 = gdn_tr_ld_cs_v4(row1 + lane);

    const float g = __expf(__ldg(gate + head));
    const float b = __ldg(beta + head);

    const float4 k4 = __ldg(reinterpret_cast<const float4*>(k + static_cast<size_t>(u_qh) * kS) + lane);
    const float4 q4 = __ldg(reinterpret_cast<const float4*>(q + static_cast<size_t>(u_qh) * kS) + lane);

    float kv0 = gdn_tr_dot4_fma(s0, k4);
    float kv1 = gdn_tr_dot4_fma(s1, k4);
    gdn_tr_warp_sum2_rn(kv0, kv1);

    const float v0 = __ldg(v + static_cast<size_t>(head) * kS + dv0);
    const float v1 = __ldg(v + static_cast<size_t>(head) * kS + dv0 + 1u);
    const float d0 = (v0 - g * kv0) * b;
    const float d1 = (v1 - g * kv1) * b;

    s0.x = fmaf(g, s0.x, k4.x * d0);
    s0.y = fmaf(g, s0.y, k4.y * d0);
    s0.z = fmaf(g, s0.z, k4.z * d0);
    s0.w = fmaf(g, s0.w, k4.w * d0);
    s1.x = fmaf(g, s1.x, k4.x * d1);
    s1.y = fmaf(g, s1.y, k4.y * d1);
    s1.z = fmaf(g, s1.z, k4.z * d1);
    s1.w = fmaf(g, s1.w, k4.w * d1);

    float o0 = gdn_tr_dot4_fma(s0, q4);
    float o1 = gdn_tr_dot4_fma(s1, q4);
    gdn_tr_warp_sum2_rn(o0, o1);

    if (lane == 0u) {
        const size_t o_idx = static_cast<size_t>(head) * kS + dv0;
        out[o_idx]      = o0 * scale;
        out[o_idx + 1u] = o1 * scale;
    }

    gdn_tr_st_cs_v4(row0 + lane, s0);
    gdn_tr_st_cs_v4(row1 + lane, s1);
}

// =================================================================================================
// Kernel 7: Bank-Conflict-Free 32x33 SMEM Tiled 1-Shot GPU Transpose (`[dk][hv][dv] <-> [hv][dv][dk]`)
// Grid: (4, 4, h_v * n_layers), Block: (32, 8) = 256 threads, 0 B ptxas reg-spills, 100% coalesced R+W.
//   - TO_TRANSPOSED == true:  src[(dk * h_v + hv) * 128 + dv] -> dst[(hv * 128 + dv) * 128 + dk]
//   - TO_TRANSPOSED == false: src[(hv * 128 + dv) * 128 + dk] -> dst[(dk * h_v + hv) * 128 + dv]
// =================================================================================================
template <bool TO_TRANSPOSED>
__global__ void __launch_bounds__(256, 4)
gdn_state_transpose_kernel(float* __restrict__ dst, const float* __restrict__ src,
                           int h_v, int64_t layer_stride_floats) {
    __shared__ float tile[32][33];

    const int z = static_cast<int>(blockIdx.z);
    const int layer = z / h_v;
    const int hv    = z - layer * h_v;

    const float* const sl_src = src + static_cast<size_t>(layer) * static_cast<size_t>(layer_stride_floats);
    float* const sl_dst       = dst + static_cast<size_t>(layer) * static_cast<size_t>(layer_stride_floats);

    const int tx = static_cast<int>(threadIdx.x);  // 0..31
    const int ty = static_cast<int>(threadIdx.y);  // 0..7
    const int bx = static_cast<int>(blockIdx.x) * 32;
    const int by = static_cast<int>(blockIdx.y) * 32;

    const size_t leg_dk_stride = static_cast<size_t>(h_v) * static_cast<size_t>(kS);

    if constexpr (TO_TRANSPOSED) {
        // Coalesced read along dv = bx + tx; dk = by + ty + 8*i
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int dk = by + ty + i * 8;
            const int dv = bx + tx;
            tile[ty + i * 8][tx] = sl_src[static_cast<size_t>(dk) * leg_dk_stride +
                                          static_cast<size_t>(hv) * kS + static_cast<size_t>(dv)];
        }
        __syncthreads();
        // Coalesced write along dk = by + tx; dv = bx + ty + 8*i
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int dv = bx + ty + i * 8;
            const int dk = by + tx;
            sl_dst[(static_cast<size_t>(hv) * kS + static_cast<size_t>(dv)) * kS + static_cast<size_t>(dk)] =
                tile[tx][ty + i * 8];
        }
    } else {
        // Coalesced read along dk = bx + tx; dv = by + ty + 8*i
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int dv = by + ty + i * 8;
            const int dk = bx + tx;
            tile[ty + i * 8][tx] =
                sl_src[(static_cast<size_t>(hv) * kS + static_cast<size_t>(dv)) * kS + static_cast<size_t>(dk)];
        }
        __syncthreads();
        // Coalesced write along dv = by + tx; dk = bx + ty + 8*i
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int dk = bx + ty + i * 8;
            const int dv = by + tx;
            sl_dst[static_cast<size_t>(dk) * leg_dk_stride +
                   static_cast<size_t>(hv) * kS + static_cast<size_t>(dv)] = tile[tx][ty + i * 8];
        }
    }
}

bool gdn_tr_stream_is_capturing(cudaStream_t stream) noexcept {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &st) != cudaSuccess) {
        (void) cudaGetLastError();
        return true;  // fail-closed: never cudaMalloc/cudaFree on capture query error
    }
    return st != cudaStreamCaptureStatusNone;
}

struct GdnTransposeScratch {
    float* ptr = nullptr;
    size_t cap_floats = 0;
    int dev = -1;
    // Opaque stream identity for equality comparison only (never dereferenced in CUDA APIs).
    uintptr_t last_stream_key = 0u;
    bool has_last_stream = false;

    float* ensure(size_t need_floats, int cur_dev, cudaStream_t stream) noexcept {
        const uintptr_t skey = reinterpret_cast<uintptr_t>(stream);
        if (ptr != nullptr && cap_floats >= need_floats && dev == cur_dev) {
            if (has_last_stream && last_stream_key != skey) {
                if (gdn_tr_stream_is_capturing(stream)) return nullptr;
                if (cudaDeviceSynchronize() != cudaSuccess) {
                    (void) cudaGetLastError();
                    return nullptr;
                }
            }
            last_stream_key = skey;
            has_last_stream = true;
            return ptr;
        }
        // Fail-closed during CUDA Graph capture (never cudaMalloc / cudaFree inside capture).
        if (gdn_tr_stream_is_capturing(stream)) return nullptr;
        if (ptr != nullptr) {
            int saved = cur_dev;
            if (dev >= 0 && dev != cur_dev) {
                if (cudaSetDevice(dev) != cudaSuccess) {
                    (void) cudaGetLastError();
                    return nullptr;
                }
            }
            const cudaError_t se = cudaDeviceSynchronize();
            if (se != cudaSuccess) {
                if (dev >= 0 && dev != cur_dev) (void) cudaSetDevice(saved);
                (void) cudaGetLastError();
                return nullptr;
            }
            (void) cudaFree(ptr);
            if (dev >= 0 && dev != cur_dev) (void) cudaSetDevice(saved);
            (void) cudaGetLastError();
            ptr = nullptr;
            cap_floats = 0;
            dev = -1;
            last_stream_key = 0u;
            has_last_stream = false;
        }
        float* p = nullptr;
        const cudaError_t e = cudaMalloc(&p, need_floats * sizeof(float));
        if (e != cudaSuccess || p == nullptr) {
            (void) cudaGetLastError();
            return nullptr;
        }
        ptr = p;
        cap_floats = need_floats;
        dev = cur_dev;
        last_stream_key = skey;
        has_last_stream = true;
        return ptr;
    }

    ~GdnTransposeScratch() {
        if (ptr != nullptr) {
            int prev_dev = -1;
            const cudaError_t gd = cudaGetDevice(&prev_dev);
            if (gd == cudaErrorCudartUnloading || gd == cudaErrorContextIsDestroyed) {
                ptr = nullptr;
                cap_floats = 0;
                dev = -1;
                return;
            }
            const bool have_dev = (gd == cudaSuccess);
            if (dev >= 0 && (!have_dev || dev != prev_dev)) {
                if (cudaSetDevice(dev) != cudaSuccess) {
                    (void) cudaGetLastError();
                    return;
                }
            }
            (void) cudaDeviceSynchronize();
            (void) cudaFree(ptr);
            if (have_dev && dev >= 0 && dev != prev_dev) (void) cudaSetDevice(prev_dev);
            (void) cudaGetLastError();
        }
    }
};

float* transpose_scratch_for_device(size_t need_floats, cudaStream_t stream) noexcept {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return nullptr;
    }
    static thread_local GdnTransposeScratch s_buf[64];
    return s_buf[dev].ensure(need_floats, dev, stream);
}

void log_transposed_active_once(const char* tag, int h_v, int n_groups) noexcept {
    static std::atomic<bool> s_logged{false};
    if (!s_logged.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr,
                     "[strata-agx] gdn_state_transposed: active (%s, FP32 S[hv][dv][dk], hv=%d, G=%d, 0-SMEM/0-BAR)\n",
                     tag, h_v, n_groups);
    }
}

[[noreturn]] void fail_closed_transposed(const char* fn, const char* reason) noexcept {
    std::fprintf(stderr, "[strata-agx] FATAL: STRATA_GDN_STATE_TRANSPOSED=1 fail-closed in %s (%s)\n", fn, reason);
    std::abort();
}

}  // namespace

bool try_gdn_transposed_multi_agx(float* state, const float* h, int conv_channels,
                                  const float* gate, const float* beta,
                                  const float* z, const float* gamma, float eps, float* y,
                                  int h_k, int h_v, int n_tok, const int32_t* n_keep,
                                  void* stream, int t_out_begin, void* xq_out) noexcept {
    if (!gdn_state_transposed_enabled_agx()) return false;
    if (state == nullptr || h == nullptr || gate == nullptr || beta == nullptr ||
        h_k <= 0 || h_v <= 0 || (h_v % h_k) != 0 || n_tok < 1 || t_out_begin < 0 ||
        conv_channels < 2 * kS * h_k + kS * h_v) {
        fail_closed_transposed("try_gdn_transposed_multi_agx", "invalid arguments");
    }
    if ((reinterpret_cast<uintptr_t>(state) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(h) & 15u) != 0u ||
        (conv_channels & 3) != 0) {
        fail_closed_transposed("try_gdn_transposed_multi_agx", "16B alignment required");
    }

    const bool want_out = (t_out_begin < n_tok);
    if (want_out && (n_tok - t_out_begin) > 65535) {
        fail_closed_transposed("try_gdn_transposed_multi_agx", "n_out exceeds grid.y limit");
    }
    const bool ro_state = (n_keep == nullptr);
    if (want_out && (y == nullptr || z == nullptr || gamma == nullptr)) {
        fail_closed_transposed("try_gdn_transposed_multi_agx", "missing output buffers");
    }
    if (!want_out && ro_state) return true;

    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const dim3 grid1(static_cast<unsigned>(h_v), 16u, 1u);
    if (want_out && ro_state) {
        gdn_transposed_zbarrier_multi_kernel<true, true><<<grid1, 128u, 0, st>>>(
            state, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, nullptr, t_out_begin);
    } else if (want_out && !ro_state) {
        gdn_transposed_zbarrier_multi_kernel<true, false><<<grid1, 128u, 0, st>>>(
            state, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, n_keep, t_out_begin);
    } else {
        gdn_transposed_zbarrier_multi_kernel<false, false><<<grid1, 128u, 0, st>>>(
            state, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, n_keep, t_out_begin);
    }

    if (want_out) {
        const int n_out = n_tok - t_out_begin;
        const dim3 grid2(static_cast<unsigned>(h_v), static_cast<unsigned>(n_out), 1u);
        auto* xq = static_cast<GdnTransposedQ81*>(xq_out);
        if (xq != nullptr) {
            gdn_transposed_out_norm_q8_multi_kernel<true, false><<<grid2, static_cast<unsigned>(kS), 0, st>>>(
                z, gamma, eps, y, h_v, n_tok, n_keep, t_out_begin, xq);
        } else {
            gdn_transposed_out_norm_q8_multi_kernel<false, false><<<grid2, static_cast<unsigned>(kS), 0, st>>>(
                z, gamma, eps, y, h_v, n_tok, n_keep, t_out_begin, nullptr);
        }
    }

    if (cudaGetLastError() != cudaSuccess) {
        fail_closed_transposed("try_gdn_transposed_multi_agx", "CUDA launch error");
    }
    log_transposed_active_once("multi", h_v, 1);
    return true;
}

bool try_gdn_transposed_groups_agx(const strata::kernels::GdnGroups& groups, const float* h,
                                   int conv_channels, const float* gate, const float* beta,
                                   const float* z, const float* gamma, float eps, float* y,
                                   int h_k, int h_v, bool commit, void* stream,
                                   bool state_only, void* xq_out) noexcept {
    if (!gdn_state_transposed_enabled_agx()) return false;
    if (groups.n < 1 || groups.n > strata::kernels::kGdnGroupsMax ||
        h == nullptr || gate == nullptr || beta == nullptr ||
        h_k <= 0 || h_v <= 0 || (h_v % h_k) != 0 ||
        conv_channels < 2 * kS * h_k + kS * h_v) {
        fail_closed_transposed("try_gdn_transposed_groups_agx", "invalid arguments");
    }
    if ((reinterpret_cast<uintptr_t>(h) & 15u) != 0u || (conv_channels & 3) != 0) {
        fail_closed_transposed("try_gdn_transposed_groups_agx", "16B alignment required");
    }

    const bool want_out = !(commit && state_only);
    const bool want_q8  = want_out && !state_only && (xq_out != nullptr);
    if (want_out && (y == nullptr || z == nullptr || gamma == nullptr)) {
        fail_closed_transposed("try_gdn_transposed_groups_agx", "missing output buffers");
    }

    int max_ntok = 0;
    for (int i = 0; i < groups.n; ++i) {
        if (groups.state[i] == nullptr || (reinterpret_cast<uintptr_t>(groups.state[i]) & 15u) != 0u ||
            groups.ntok[i] < 1 || groups.first[i] < 0 || (commit && groups.keep[i] == nullptr)) {
            fail_closed_transposed("try_gdn_transposed_groups_agx", "invalid/unaligned group state");
        }
        if (groups.ntok[i] > max_ntok) max_ntok = groups.ntok[i];
    }
    if (max_ntok <= 0) fail_closed_transposed("try_gdn_transposed_groups_agx", "empty groups");

    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const dim3 grid1(static_cast<unsigned>(h_v), 16u, static_cast<unsigned>(groups.n));
    if (!commit) {
        gdn_transposed_zbarrier_groups_kernel<true, true><<<grid1, 128u, 0, st>>>(
            groups, h, conv_channels, gate, beta, y, h_k, h_v);
    } else if (want_out) {
        gdn_transposed_zbarrier_groups_kernel<true, false><<<grid1, 128u, 0, st>>>(
            groups, h, conv_channels, gate, beta, y, h_k, h_v);
    } else {
        gdn_transposed_zbarrier_groups_kernel<false, false><<<grid1, 128u, 0, st>>>(
            groups, h, conv_channels, gate, beta, y, h_k, h_v);
    }

    if (want_out) {
        const dim3 grid2(static_cast<unsigned>(h_v),
                         static_cast<unsigned>(max_ntok),
                         static_cast<unsigned>(groups.n));
        auto* xq = static_cast<GdnTransposedQ81*>(xq_out);
        if (!commit) {
            if (want_q8) {
                gdn_transposed_out_norm_q8_groups_kernel<true, true><<<grid2, static_cast<unsigned>(kS), 0, st>>>(
                    groups, z, gamma, eps, y, h_v, xq);
            } else {
                gdn_transposed_out_norm_q8_groups_kernel<true, false><<<grid2, static_cast<unsigned>(kS), 0, st>>>(
                    groups, z, gamma, eps, y, h_v, nullptr);
            }
        } else {
            if (want_q8) {
                gdn_transposed_out_norm_q8_groups_kernel<false, true><<<grid2, static_cast<unsigned>(kS), 0, st>>>(
                    groups, z, gamma, eps, y, h_v, xq);
            } else {
                gdn_transposed_out_norm_q8_groups_kernel<false, false><<<grid2, static_cast<unsigned>(kS), 0, st>>>(
                    groups, z, gamma, eps, y, h_v, nullptr);
            }
        }
    }

    if (cudaGetLastError() != cudaSuccess) {
        fail_closed_transposed("try_gdn_transposed_groups_agx", "CUDA launch error");
    }
    log_transposed_active_once("groups", h_v, groups.n);
    return true;
}

bool try_gdn_transposed_commit_layers_agx(float* state, int64_t state_stride, int64_t conv_off,
                                          const float* qkv, int64_t qkv_stride,
                                          const float* h, int64_t h_stride,
                                          const float* gate, const float* beta, int64_t gb_stride,
                                          int conv_channels, int h_k, int h_v, int n_max, int n_layers,
                                          const int32_t* n_keep, void* stream) noexcept {
    if (!gdn_state_transposed_enabled_agx()) return false;
    if (state == nullptr || qkv == nullptr || h == nullptr || gate == nullptr || beta == nullptr || n_keep == nullptr) {
        return false;
    }
    if (n_layers <= 0 || n_layers > 65535 || n_max < 1 || h_v <= 0 || h_k <= 0 || (h_v % h_k) != 0) return false;
    if (conv_channels < 2 * kS * h_k + kS * h_v) return false;
    if ((reinterpret_cast<uintptr_t>(state) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(h) & 15u) != 0u ||
        (state_stride & 3) != 0 || (h_stride & 3) != 0 || (conv_channels & 3) != 0) {
        return false;
    }

    cudaStream_t st = static_cast<cudaStream_t>(stream);
    gdn_transposed_conv_commit_layers_kernel<<<dim3(static_cast<unsigned>((conv_channels + 255) / 256),
                                                    static_cast<unsigned>(n_layers)),
                                               256u, 0, st>>>(
        state + conv_off, static_cast<long long>(state_stride),
        qkv, static_cast<long long>(qkv_stride), conv_channels, n_keep);
    gdn_transposed_commit_layers_kernel<<<dim3(static_cast<unsigned>(h_v), 16u, static_cast<unsigned>(n_layers)),
                                          128u, 0, st>>>(
        state, static_cast<long long>(state_stride),
        h, static_cast<long long>(h_stride), conv_channels,
        gate, beta, static_cast<long long>(gb_stride), h_k, h_v, n_keep);

    const bool ok = (cudaGetLastError() == cudaSuccess);
    if (ok) log_transposed_active_once("commit_layers", h_v, n_layers);
    return ok;
}

bool try_gdn_transposed_commit_slots_agx(const strata::kernels::GdnGroups& groups, int64_t stride,
                                         int64_t offset, const float* qkv, const float* hidden,
                                         const float* gate, const float* beta, int channels,
                                         int keys, int heads, int rows, int layers,
                                         void* stream) noexcept {
    if (!gdn_state_transposed_enabled_agx()) return false;
    if (groups.n < 1 || groups.n > strata::kernels::kGdnGroupsMax || layers <= 0 ||
        static_cast<int64_t>(layers) * static_cast<int64_t>(groups.n) > 65535 ||
        qkv == nullptr || hidden == nullptr || gate == nullptr || beta == nullptr ||
        keys <= 0 || heads <= 0 || (heads % keys) != 0 || channels < 2 * kS * keys + kS * heads) {
        fail_closed_transposed("try_gdn_transposed_commit_slots_agx", "invalid arguments");
    }
    if ((reinterpret_cast<uintptr_t>(hidden) & 15u) != 0u || (stride & 3) != 0 || (channels & 3) != 0) {
        fail_closed_transposed("try_gdn_transposed_commit_slots_agx", "16B alignment required");
    }
    for (int i = 0; i < groups.n; ++i) {
        if (groups.state[i] == nullptr || (reinterpret_cast<uintptr_t>(groups.state[i]) & 15u) != 0u ||
            groups.first[i] < 0 || groups.keep[i] == nullptr) {
            fail_closed_transposed("try_gdn_transposed_commit_slots_agx", "invalid/unaligned slot state");
        }
    }

    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const unsigned nz = static_cast<unsigned>(layers * groups.n);
    gdn_transposed_commit_slots_conv_kernel<<<dim3(static_cast<unsigned>((channels + 255) / 256), 1u, nz),
                                              256u, 0, st>>>(
        groups, stride, offset, qkv, channels, rows, layers);
    gdn_transposed_commit_slots_state_kernel<<<dim3(static_cast<unsigned>(heads), 16u, nz),
                                               128u, 0, st>>>(
        groups, stride, hidden, gate, beta, channels, keys, heads, rows, layers);

    if (cudaGetLastError() != cudaSuccess) {
        fail_closed_transposed("try_gdn_transposed_commit_slots_agx", "CUDA launch error");
    }
    log_transposed_active_once("commit_slots", heads, groups.n);
    return true;
}

bool try_gdn_transposed_single_step_agx(float* state, const float* q, const float* k, const float* v,
                                        const float* gate, const float* beta, const float* z,
                                        const float* gamma, float eps, float* y,
                                        int h_k, int h_v, bool silu_gate, void* stream) noexcept {
    if (!gdn_state_transposed_enabled_agx()) return false;
    if (!state || !q || !k || !v || !gate || !beta || !z || !gamma || !y ||
        h_k <= 0 || h_v <= 0 || (h_v % h_k) != 0) {
        fail_closed_transposed("try_gdn_transposed_single_step_agx", "invalid arguments");
    }
    if ((reinterpret_cast<uintptr_t>(state) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(q) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(k) & 15u) != 0u) {
        fail_closed_transposed("try_gdn_transposed_single_step_agx", "16B alignment required");
    }

    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const float inv_sqrt_s = 1.0f / std::sqrt(static_cast<float>(kS));
    gdn_transposed_single_step_kernel<<<dim3(static_cast<unsigned>(h_v), 16u), 128u, 0, st>>>(
        state, q, k, v, gate, beta, y, h_k, h_v, inv_sqrt_s);
    if (silu_gate) {
        gdn_transposed_out_norm_q8_multi_kernel<false, true><<<dim3(static_cast<unsigned>(h_v), 1u, 1u),
                                                               static_cast<unsigned>(kS), 0, st>>>(
            z, gamma, eps, y, h_v, 1, nullptr, 0, nullptr);
    } else {
        gdn_transposed_out_norm_q8_multi_kernel<false, false><<<dim3(static_cast<unsigned>(h_v), 1u, 1u),
                                                                static_cast<unsigned>(kS), 0, st>>>(
            z, gamma, eps, y, h_v, 1, nullptr, 0, nullptr);
    }
    if (cudaGetLastError() != cudaSuccess) {
        fail_closed_transposed("try_gdn_transposed_single_step_agx", "CUDA launch error");
    }
    log_transposed_active_once("single_step", h_v, 1);
    return true;
}

bool try_gdn_transposed_native_step_agx(float* state, const float* q, const float* k, const float* v,
                                        const float* gate, const float* beta, float* output,
                                        int h_k, int h_v, float scale, void* stream) noexcept {
    if (!gdn_state_transposed_enabled_agx()) return false;
    if (!state || !q || !k || !v || !gate || !beta || !output ||
        h_k <= 0 || h_v <= 0 || (h_v % h_k) != 0) {
        fail_closed_transposed("try_gdn_transposed_native_step_agx", "invalid arguments");
    }
    if ((reinterpret_cast<uintptr_t>(state) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(q) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(k) & 15u) != 0u) {
        fail_closed_transposed("try_gdn_transposed_native_step_agx", "16B alignment required");
    }

    cudaStream_t st = static_cast<cudaStream_t>(stream);
    gdn_transposed_single_step_kernel<<<dim3(static_cast<unsigned>(h_v), 16u), 128u, 0, st>>>(
        state, q, k, v, gate, beta, output, h_k, h_v, scale);
    if (cudaGetLastError() != cudaSuccess) {
        fail_closed_transposed("try_gdn_transposed_native_step_agx", "CUDA launch error");
    }
    log_transposed_active_once("native_step", h_v, 1);
    return true;
}

bool gdn_state_legacy_to_transposed_agx(float* dst, const float* src, int h_v,
                                        int n_layers, int64_t layer_stride_floats,
                                        void* stream) noexcept {
    if (dst == nullptr || src == nullptr || dst == src || h_v <= 0 || n_layers <= 0) return false;
    if (static_cast<int64_t>(h_v) * static_cast<int64_t>(n_layers) > 65535) return false;
    const int64_t state_floats = static_cast<int64_t>(h_v) * kS * kS;
    if (n_layers > 1 && layer_stride_floats < state_floats) return false;
    const int64_t eff_stride = (n_layers == 1) ? 0 : layer_stride_floats;
    const dim3 grid(4u, 4u, static_cast<unsigned>(h_v * n_layers));
    const dim3 block(32u, 8u);
    gdn_state_transpose_kernel<true><<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>(
        dst, src, h_v, eff_stride);
    return cudaGetLastError() == cudaSuccess;
}

bool gdn_state_transposed_to_legacy_agx(float* dst, const float* src, int h_v,
                                        int n_layers, int64_t layer_stride_floats,
                                        void* stream) noexcept {
    if (dst == nullptr || src == nullptr || dst == src || h_v <= 0 || n_layers <= 0) return false;
    if (static_cast<int64_t>(h_v) * static_cast<int64_t>(n_layers) > 65535) return false;
    const int64_t state_floats = static_cast<int64_t>(h_v) * kS * kS;
    if (n_layers > 1 && layer_stride_floats < state_floats) return false;
    const int64_t eff_stride = (n_layers == 1) ? 0 : layer_stride_floats;
    const dim3 grid(4u, 4u, static_cast<unsigned>(h_v * n_layers));
    const dim3 block(32u, 8u);
    gdn_state_transpose_kernel<false><<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>(
        dst, src, h_v, eff_stride);
    return cudaGetLastError() == cudaSuccess;
}

bool gdn_state_transpose_inplace_agx(float* state, int h_v, int n_layers,
                                     int64_t layer_stride_floats, bool to_transposed,
                                     void* stream) noexcept {
    if (state == nullptr || h_v <= 0 || n_layers <= 0) return false;
    const size_t state_floats = static_cast<size_t>(h_v) * kS * kS;
    if (n_layers > 1 && layer_stride_floats < static_cast<int64_t>(state_floats)) return false;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    float* tmp = transpose_scratch_for_device(state_floats, st);
    if (tmp == nullptr) return false;

    const size_t bytes = state_floats * sizeof(float);
    for (int l = 0; l < n_layers; ++l) {
        float* sl = state + static_cast<size_t>(l) * static_cast<size_t>(n_layers == 1 ? 0 : layer_stride_floats);
        const bool ok = to_transposed
            ? gdn_state_legacy_to_transposed_agx(tmp, sl, h_v, 1, 0, stream)
            : gdn_state_transposed_to_legacy_agx(tmp, sl, h_v, 1, 0, stream);
        if (!ok) return false;
        if (cudaMemcpyAsync(sl, tmp, bytes, cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    return true;
}

const float* gdn_state_temp_legacy_view_agx(const float* state, int h_v, void* stream) noexcept {
    if (state == nullptr || h_v <= 0) return nullptr;
    const size_t state_floats = static_cast<size_t>(h_v) * kS * kS;
    float* tmp = transpose_scratch_for_device(state_floats, static_cast<cudaStream_t>(stream));
    if (tmp == nullptr) return nullptr;
    if (!gdn_state_transposed_to_legacy_agx(tmp, state, h_v, 1, 0, stream)) return nullptr;
    return tmp;
}

}  // namespace strata::agx::cuda
