// src/agx/cuda/ple_postops_fast_agx.cu - 0-ULP 24-CTA Coalesced Stage-0 PLE Postops (sm_89+ gated).
//
// Dedicated sidecar TU registered in `_strata_agx_cuda_kernels_fastmath` (`--extended-lambda;-use_fast_math`),
// matching upstream `src/kernels/cuda/native_ple_postops.cu`'s exact nvcc fast-math compilation flags
// (--ftz=true --prec-div=false --prec-sqrt=false --fmad=true) so `memcmp == 0` holds across all normal,
// subnormal, negative-zero, and extreme-magnitude inputs on `hidden`, `histories[*]`, and `snap`.
// Preserves runtime `n_cols` division (matching `rms_rep_rt_kernel`) and guards 8-byte `uint2` loads
// of `w_conv1d_f16` with an automatic 2-byte scalar fallback. Zero ptxas reg-spills on sm_86 & sm_89.

#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/env.hpp"
#include "strata/agx/indirect_slot_map.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/window_limits.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>

namespace strata::agx::cuda {
namespace {

constexpr int kPleN = strata::core::kCompiledGeometry.n_embd;
constexpr int kPleH = strata::core::kCompiledGeometry.hc;
constexpr int kPleD = kPleN * kPleH;
constexpr int kPleHistory = 9;

#if !defined(__HIPCC__) && !defined(STRATA_EXPERIMENTAL_SM60) && defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 1))
#define STRATA_AGX_PLE_FAST_GRID_CONSTANT const __grid_constant__
#else
#define STRATA_AGX_PLE_FAST_GRID_CONSTANT const
#endif

struct PleSlotGroupsAgx {
    float* hist[strata::kernels::kWindowMaxT];
    float* prev_hist[strata::kernels::kWindowMaxT];
    int8_t group[strata::kernels::kWindowMaxT];
};

__device__ __forceinline__ float ple_warp_sum(float x) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(0xffffffffu, x, offset, 32);
    }
    return x;
}

__device__ __forceinline__ void load_conv1d_4f16(const uint16_t* __restrict__ w_conv1d_f16,
                                                 int col_idx, bool aligned8,
                                                 uint16_t& w0, uint16_t& w1,
                                                 uint16_t& w2, uint16_t& w3) {
    const uint16_t* p = w_conv1d_f16 + static_cast<size_t>(col_idx) * 4u;
    if (aligned8) {
        const uint2 cw = *reinterpret_cast<const uint2*>(p);
        w0 = static_cast<uint16_t>(cw.x & 0xFFFFu);
        w1 = static_cast<uint16_t>(cw.x >> 16);
        w2 = static_cast<uint16_t>(cw.y & 0xFFFFu);
        w3 = static_cast<uint16_t>(cw.y >> 16);
    } else {
        w0 = p[0];
        w1 = p[1];
        w2 = p[2];
        w3 = p[3];
    }
}

// Fuses all 6 native_ple_postops_slot_batch / native_ple_postops_batch_snap kernels into 1 launch
// of dim3(H=4, groups) CTAs (4 CTAs at C=1 solo, 24 CTAs at GS=6) x 1024 threads with bank-conflict-free
// SMEM history staging (gcd(9, 32) == 1) and register-resident history across each slot's rows.
// `fast_2048` is passed as an independent runtime flag so nvcc never constant-folds `n_cols`, keeping
// `partial / n_cols` bitwise identical to upstream `rms_rep_rt_kernel`.
template <bool REWIND>
__global__ void __launch_bounds__(1024, 1) ple_postops_slot_batch_24cta_sm89_kernel(
    const float* projected_key,
    float* hidden,
    const float* value,
    STRATA_AGX_PLE_FAST_GRID_CONSTANT PleSlotGroupsAgx hs,
    const float* __restrict__ w_norm_key,
    const float* __restrict__ w_norm_query,
    const float* __restrict__ w_norm_conv,
    const uint16_t* __restrict__ w_conv1d_f16,
    float* hist_snap,
    int T,
    int n_cols,
    float epsilon,
    float gate_scale,
    bool fast_2048,
    bool conv_aligned8) {
    static_assert(kPleN >= 1024 && kPleN <= 4096, "ple_postops_slot_batch_24cta_sm89 requires 1024 <= N <= 4096");
    const int h = static_cast<int>(blockIdx.x);
    const int grp = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    // Locate the final row owned by this slot group (no-op exit if empty).
    int last_t = -1;
    for (int t = 0; t < T; ++t) {
        if (static_cast<int>(hs.group[t]) == grp) last_t = t;
    }
    if (last_t < 0) return;

    __shared__ float s_sums[32];
    __shared__ float s_prod[kPleN];
    __shared__ float s_gate;
    constexpr int kHistTileElems = (kPleN == 2048) ? (1024 * kPleHistory) : 1;
    __shared__ float s_hist_tile[kHistTileElems];

    const float* const gn_k = w_norm_key + static_cast<size_t>(h) * kPleN;
    const float* const gn_q = w_norm_query + static_cast<size_t>(h) * kPleN;
    const float* const gn_c = w_norm_conv + static_cast<size_t>(h) * kPleN;
    float* const slot_hist = hs.hist[grp];
    constexpr size_t kHistStride = static_cast<size_t>(kPleHistory) * static_cast<size_t>(kPleD);

    if constexpr (kPleN == 2048) {
        if (fast_2048) {
            float* const hist_h0 = slot_hist + static_cast<size_t>(h) * static_cast<size_t>(kPleN) * kPleHistory;
            float* const hist_h1 = hist_h0 + static_cast<size_t>(1024) * kPleHistory;

            // 100% coalesced load of [0..1023] x 9 and [1024..2047] x 9 into register-resident scalars.
            // Bank = (tid * 9 + r) % 32 -> gcd(9, 32) == 1 -> zero SMEM bank conflicts.
#pragma unroll
            for (int p = 0; p < kPleHistory; ++p) {
                const int idx = p * 1024 + tid;
                s_hist_tile[idx] = hist_h0[idx];
            }
            if constexpr (REWIND) {
                if (hs.prev_hist[grp] != nullptr) {
                    float* const prev_h0 = hs.prev_hist[grp] + static_cast<size_t>(h) * static_cast<size_t>(kPleN) * kPleHistory;
#pragma unroll
                    for (int p = 0; p < kPleHistory; ++p) {
                        const int idx = p * 1024 + tid;
                        prev_h0[idx] = s_hist_tile[idx];
                    }
                }
            }
            __syncthreads();
            float h0_0 = s_hist_tile[tid * kPleHistory + 0];
            float h0_1 = s_hist_tile[tid * kPleHistory + 1];
            float h0_2 = s_hist_tile[tid * kPleHistory + 2];
            float h0_3 = s_hist_tile[tid * kPleHistory + 3];
            float h0_4 = s_hist_tile[tid * kPleHistory + 4];
            float h0_5 = s_hist_tile[tid * kPleHistory + 5];
            float h0_6 = s_hist_tile[tid * kPleHistory + 6];
            float h0_7 = s_hist_tile[tid * kPleHistory + 7];
            float h0_8 = s_hist_tile[tid * kPleHistory + 8];
            __syncthreads();

#pragma unroll
            for (int p = 0; p < kPleHistory; ++p) {
                const int idx = p * 1024 + tid;
                s_hist_tile[idx] = hist_h1[idx];
            }
            if constexpr (REWIND) {
                if (hs.prev_hist[grp] != nullptr) {
                    float* const prev_h1 = hs.prev_hist[grp] + static_cast<size_t>(h) * static_cast<size_t>(kPleN) * kPleHistory +
                                           static_cast<size_t>(1024) * kPleHistory;
#pragma unroll
                    for (int p = 0; p < kPleHistory; ++p) {
                        const int idx = p * 1024 + tid;
                        prev_h1[idx] = s_hist_tile[idx];
                    }
                }
            }
            __syncthreads();
            float h1_0 = s_hist_tile[tid * kPleHistory + 0];
            float h1_1 = s_hist_tile[tid * kPleHistory + 1];
            float h1_2 = s_hist_tile[tid * kPleHistory + 2];
            float h1_3 = s_hist_tile[tid * kPleHistory + 3];
            float h1_4 = s_hist_tile[tid * kPleHistory + 4];
            float h1_5 = s_hist_tile[tid * kPleHistory + 5];
            float h1_6 = s_hist_tile[tid * kPleHistory + 6];
            float h1_7 = s_hist_tile[tid * kPleHistory + 7];
            float h1_8 = s_hist_tile[tid * kPleHistory + 8];
            __syncthreads();

            for (int t = 0; t < T; ++t) {
                if (static_cast<int>(hs.group[t]) != grp) continue;
                const float* const pk = projected_key + static_cast<size_t>(t) * kPleD + static_cast<size_t>(h) * kPleN;
                float* const hd = hidden + static_cast<size_t>(t) * kPleD + static_cast<size_t>(h) * kPleN;
                const float* const val = value + static_cast<size_t>(t) * kPleN;

                // 1. Key weighted RMS norm (exact rms_rep_rt_kernel reduction order & runtime divisor)
                const float pk0 = pk[tid];
                const float pk1 = pk[tid + 1024];
                float partial = 0.0f;
                partial += pk0 * pk0;
                partial += pk1 * pk1;
                partial = ple_warp_sum(partial);
                if (lane == 0) s_sums[warp] = partial;
                __syncthreads();
                partial = 0.0f;
                if (lane < 32) partial = s_sums[lane];
                partial = ple_warp_sum(partial);
                const float mean_k = partial / n_cols;
                const float scale_k = rsqrtf(mean_k + epsilon);
                s_prod[tid] = scale_k * pk0 * gn_k[tid];
                s_prod[tid + 1024] = scale_k * pk1 * gn_k[tid + 1024];
                __syncthreads();

                // 2. Query (hidden) weighted RMS norm -> materialized __fmul_rn(key, query)
                const float hd0 = hd[tid];
                const float hd1 = hd[tid + 1024];
                partial = 0.0f;
                partial += hd0 * hd0;
                partial += hd1 * hd1;
                partial = ple_warp_sum(partial);
                if (lane == 0) s_sums[warp] = partial;
                __syncthreads();
                partial = 0.0f;
                if (lane < 32) partial = s_sums[lane];
                partial = ple_warp_sum(partial);
                const float mean_q = partial / n_cols;
                const float scale_q = rsqrtf(mean_q + epsilon);
                s_prod[tid] = __fmul_rn(s_prod[tid], scale_q * hd0 * gn_q[tid]);
                s_prod[tid + 1024] = __fmul_rn(s_prod[tid + 1024], scale_q * hd1 * gn_q[tid + 1024]);
                __syncthreads();

                // 3. Gate reduction (exact 512-thread gate_kernel sums[8] reduction order)
                if (tid < 512) {
                    float sums[8] = {};
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int d = tid + j * 512;
                        const float p = (d < kPleN) ? s_prod[d] : 0.0f;
                        sums[j] += p;
                    }
                    float sum = 0.0f;
#pragma unroll
                    for (int j = 0; j < 8; ++j) sum += sums[j];
                    sum = ple_warp_sum(sum);
                    if (lane == 0) s_sums[warp] = sum;
                }
                __syncthreads();
                if (tid < 32) {
                    float sum = (lane < 16) ? s_sums[lane] : 0.0f;
                    sum = ple_warp_sum(sum);
                    if (tid == 0) {
                        const float s = __fmaf_rn(gate_scale, sum, 0.0f);
                        const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
                        const float sign = static_cast<float>((s > 0.0f) - (s < 0.0f));
                        s_gate = 1.0f / (1.0f + expf(-__fmul_rn(sign, mag)));
                    }
                }
                __syncthreads();
                const float gate_v = s_gate;

                // 4. Broadcast value * gate + conv-input weighted RMS norm
                const float gv0 = __fmul_rn(val[tid], gate_v);
                const float gv1 = __fmul_rn(val[tid + 1024], gate_v);
                partial = 0.0f;
                partial += gv0 * gv0;
                partial += gv1 * gv1;
                partial = ple_warp_sum(partial);
                if (lane == 0) s_sums[warp] = partial;
                __syncthreads();
                partial = 0.0f;
                if (lane < 32) partial = s_sums[lane];
                partial = ple_warp_sum(partial);
                const float mean_c = partial / n_cols;
                const float scale_c = rsqrtf(mean_c + epsilon);

                // 5a. Col 0 = tid: dilated causal conv + SiLU + residual + register history shift
                {
                    const int c0 = h * kPleN + tid;
                    const float norm_v0 = scale_c * gv0 * gn_c[tid];
                    if constexpr (REWIND) {
                        if (hist_snap != nullptr) {
                            hist_snap[static_cast<size_t>(t) * kPleD + static_cast<size_t>(c0)] = norm_v0;
                        }
                    }
                    uint16_t w0, w1, w2, w3;
                    load_conv1d_4f16(w_conv1d_f16, c0, conv_aligned8, w0, w1, w2, w3);
                    float sum0 = __fmul_rn(h0_0, __half2float(__ushort_as_half(w0)));
                    sum0 = __fadd_rn(sum0, __fmul_rn(h0_3, __half2float(__ushort_as_half(w1))));
                    sum0 = __fadd_rn(sum0, __fmul_rn(h0_6, __half2float(__ushort_as_half(w2))));
                    sum0 = __fadd_rn(sum0, __fmul_rn(norm_v0, __half2float(__ushort_as_half(w3))));
                    const float act0 = sum0 / (1.0f + expf(-sum0));
                    hd[tid] = __fadd_rn(hd0, __fadd_rn(gv0, act0));
                    h0_0 = h0_1; h0_1 = h0_2; h0_2 = h0_3; h0_3 = h0_4;
                    h0_4 = h0_5; h0_5 = h0_6; h0_6 = h0_7; h0_7 = h0_8;
                    h0_8 = norm_v0;
                }
                // 5b. Col 1 = tid + 1024: dilated causal conv + SiLU + residual + register history shift
                {
                    const int c1 = h * kPleN + tid + 1024;
                    const float norm_v1 = scale_c * gv1 * gn_c[tid + 1024];
                    if constexpr (REWIND) {
                        if (hist_snap != nullptr) {
                            hist_snap[static_cast<size_t>(t) * kPleD + static_cast<size_t>(c1)] = norm_v1;
                        }
                    }
                    uint16_t w0, w1, w2, w3;
                    load_conv1d_4f16(w_conv1d_f16, c1, conv_aligned8, w0, w1, w2, w3);
                    float sum1 = __fmul_rn(h1_0, __half2float(__ushort_as_half(w0)));
                    sum1 = __fadd_rn(sum1, __fmul_rn(h1_3, __half2float(__ushort_as_half(w1))));
                    sum1 = __fadd_rn(sum1, __fmul_rn(h1_6, __half2float(__ushort_as_half(w2))));
                    sum1 = __fadd_rn(sum1, __fmul_rn(norm_v1, __half2float(__ushort_as_half(w3))));
                    const float act1 = sum1 / (1.0f + expf(-sum1));
                    hd[tid + 1024] = __fadd_rn(hd1, __fadd_rn(gv1, act1));
                    h1_0 = h1_1; h1_1 = h1_2; h1_2 = h1_3; h1_3 = h1_4;
                    h1_4 = h1_5; h1_5 = h1_6; h1_6 = h1_7; h1_7 = h1_8;
                    h1_8 = norm_v1;
                }

                const bool is_last = (t == last_t);
                const bool do_full_snap = (!REWIND && hist_snap != nullptr);
                if (do_full_snap || is_last) {
                    float* const dst0 = do_full_snap
                        ? (hist_snap + static_cast<size_t>(t) * kHistStride + static_cast<size_t>(h) * static_cast<size_t>(kPleN) * kPleHistory)
                        : nullptr;
                    float* const dst1 = dst0 != nullptr ? (dst0 + static_cast<size_t>(1024) * kPleHistory) : nullptr;

                    s_hist_tile[tid * kPleHistory + 0] = h0_0;
                    s_hist_tile[tid * kPleHistory + 1] = h0_1;
                    s_hist_tile[tid * kPleHistory + 2] = h0_2;
                    s_hist_tile[tid * kPleHistory + 3] = h0_3;
                    s_hist_tile[tid * kPleHistory + 4] = h0_4;
                    s_hist_tile[tid * kPleHistory + 5] = h0_5;
                    s_hist_tile[tid * kPleHistory + 6] = h0_6;
                    s_hist_tile[tid * kPleHistory + 7] = h0_7;
                    s_hist_tile[tid * kPleHistory + 8] = h0_8;
                    __syncthreads();
#pragma unroll
                    for (int p = 0; p < kPleHistory; ++p) {
                        const int idx = p * 1024 + tid;
                        const float hv = s_hist_tile[idx];
                        if (is_last) hist_h0[idx] = hv;
                        if (dst0 != nullptr) dst0[idx] = hv;
                    }
                    __syncthreads();

                    s_hist_tile[tid * kPleHistory + 0] = h1_0;
                    s_hist_tile[tid * kPleHistory + 1] = h1_1;
                    s_hist_tile[tid * kPleHistory + 2] = h1_2;
                    s_hist_tile[tid * kPleHistory + 3] = h1_3;
                    s_hist_tile[tid * kPleHistory + 4] = h1_4;
                    s_hist_tile[tid * kPleHistory + 5] = h1_5;
                    s_hist_tile[tid * kPleHistory + 6] = h1_6;
                    s_hist_tile[tid * kPleHistory + 7] = h1_7;
                    s_hist_tile[tid * kPleHistory + 8] = h1_8;
                    __syncthreads();
#pragma unroll
                    for (int p = 0; p < kPleHistory; ++p) {
                        const int idx = p * 1024 + tid;
                        const float hv = s_hist_tile[idx];
                        if (is_last) hist_h1[idx] = hv;
                        if (dst1 != nullptr) dst1[idx] = hv;
                    }
                    if (!is_last) __syncthreads();
                } else {
                    __syncthreads();
                }
            }
            return;
        }
    }

    // General geometry fallback (0-ULP exact for non-2048 geometries).
    if constexpr (REWIND) {
        if (hs.prev_hist[grp] != nullptr) {
            const size_t h_off = static_cast<size_t>(h) * static_cast<size_t>(kPleN) * kPleHistory;
            const size_t h_cnt = static_cast<size_t>(kPleN) * kPleHistory;
            for (size_t idx = static_cast<size_t>(tid); idx < h_cnt; idx += 1024u) {
                hs.prev_hist[grp][h_off + idx] = slot_hist[h_off + idx];
            }
            __syncthreads();
        }
    }
    for (int t = 0; t < T; ++t) {
        if (static_cast<int>(hs.group[t]) != grp) continue;
        const float* const pk = projected_key + static_cast<size_t>(t) * kPleD + static_cast<size_t>(h) * kPleN;
        float* const hd = hidden + static_cast<size_t>(t) * kPleD + static_cast<size_t>(h) * kPleN;
        const float* const val = value + static_cast<size_t>(t) * kPleN;

        float partial = 0.0f;
        for (int col = tid; col < n_cols; col += 1024) {
            const float v = pk[col];
            partial += v * v;
        }
        partial = ple_warp_sum(partial);
        if (lane == 0) s_sums[warp] = partial;
        __syncthreads();
        partial = 0.0f;
        if (lane < 32) partial = s_sums[lane];
        partial = ple_warp_sum(partial);
        const float scale_k = rsqrtf((partial / n_cols) + epsilon);
        for (int col = tid; col < n_cols; col += 1024) s_prod[col] = scale_k * pk[col] * gn_k[col];
        __syncthreads();

        partial = 0.0f;
        for (int col = tid; col < n_cols; col += 1024) {
            const float v = hd[col];
            partial += v * v;
        }
        partial = ple_warp_sum(partial);
        if (lane == 0) s_sums[warp] = partial;
        __syncthreads();
        partial = 0.0f;
        if (lane < 32) partial = s_sums[lane];
        partial = ple_warp_sum(partial);
        const float scale_q = rsqrtf((partial / n_cols) + epsilon);
        for (int col = tid; col < n_cols; col += 1024) {
            s_prod[col] = __fmul_rn(s_prod[col], scale_q * hd[col] * gn_q[col]);
        }
        __syncthreads();

        if (tid < 512) {
            float sums[8] = {};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int d = tid + j * 512;
                sums[j] += (d < kPleN) ? s_prod[d] : 0.0f;
            }
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) sum += sums[j];
            sum = ple_warp_sum(sum);
            if (lane == 0) s_sums[warp] = sum;
        }
        __syncthreads();
        if (tid < 32) {
            float sum = (lane < 16) ? s_sums[lane] : 0.0f;
            sum = ple_warp_sum(sum);
            if (tid == 0) {
                const float s = __fmaf_rn(gate_scale, sum, 0.0f);
                const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
                const float sign = static_cast<float>((s > 0.0f) - (s < 0.0f));
                s_gate = 1.0f / (1.0f + expf(-__fmul_rn(sign, mag)));
            }
        }
        __syncthreads();
        const float gate_v = s_gate;

        partial = 0.0f;
        for (int col = tid; col < n_cols; col += 1024) {
            const float gv = __fmul_rn(val[col], gate_v);
            partial += gv * gv;
        }
        partial = ple_warp_sum(partial);
        if (lane == 0) s_sums[warp] = partial;
        __syncthreads();
        partial = 0.0f;
        if (lane < 32) partial = s_sums[lane];
        partial = ple_warp_sum(partial);
        const float scale_c = rsqrtf((partial / n_cols) + epsilon);

        for (int col = tid; col < n_cols; col += 1024) {
            const int c = h * kPleN + col;
            const float gv = __fmul_rn(val[col], gate_v);
            const float norm_v = scale_c * gv * gn_c[col];
            float* const hcol = slot_hist + static_cast<size_t>(c) * kPleHistory;
            const uint16_t* const cw = w_conv1d_f16 + static_cast<size_t>(c) * 4;
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float x = (k == 3) ? norm_v : hcol[3 * k];
                const float wk = __half2float(__ushort_as_half(cw[k]));
                const float term = __fmul_rn(x, wk);
                sum = (k == 0) ? term : __fadd_rn(sum, term);
            }
            const float activation = sum / (1.0f + expf(-sum));
            hd[col] = __fadd_rn(hd[col], __fadd_rn(gv, activation));
            if constexpr (REWIND) {
                if (hist_snap != nullptr) {
                    hist_snap[static_cast<size_t>(t) * kPleD + static_cast<size_t>(c)] = norm_v;
                }
#pragma unroll
                for (int r = 0; r < kPleHistory - 1; ++r) hcol[r] = hcol[r + 1];
                hcol[kPleHistory - 1] = norm_v;
            } else if (hist_snap != nullptr) {
                float* const dst = hist_snap + static_cast<size_t>(t) * kHistStride + static_cast<size_t>(c) * kPleHistory;
#pragma unroll
                for (int r = 0; r < kPleHistory - 1; ++r) {
                    const float hv = hcol[r + 1];
                    hcol[r] = hv;
                    dst[r] = hv;
                }
                hcol[kPleHistory - 1] = norm_v;
                dst[kPleHistory - 1] = norm_v;
            } else {
#pragma unroll
                for (int r = 0; r < kPleHistory - 1; ++r) hcol[r] = hcol[r + 1];
                hcol[kPleHistory - 1] = norm_v;
            }
        }
        if (t != last_t) __syncthreads();
    }
}

// Stage 1 of 2-stage 100%-SM-saturated 0-ULP PLE postops (`kPleN == 2048`):
// Grid: dim3(H=4, T) = 72 CTAs @ T=18 (96 @ T=24), Block: 512 threads (3 CTAs/SM, 448 B SMEM, 0 B ptxas reg-spills).
// Each thread `tid` computes BOTH original 1024-thread lanes (`tid` and `tid + 512`) for exact 0-ULP
// `rms_rep_rt_kernel` reduction order, then runs the native 512-thread `gate_kernel` reduction in registers
// (ZERO `s_prod[2048]` SMEM, ZERO barrier for gate broadcast), and writes `[gate_v, scale_c]` per `(t, h)`.
__global__ void __launch_bounds__(512, 2) ple_postops_gate_scale_512_kernel(
    const float* __restrict__ projected_key,
    const float* __restrict__ hidden,
    const float* __restrict__ value,
    const float* __restrict__ w_norm_key,
    const float* __restrict__ w_norm_query,
    float* __restrict__ out_gs,
    int n_cols,
    float epsilon,
    float gate_scale) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 800)
    if constexpr (kPleN % 512 == 0 && kPleN <= 4096) {
        constexpr int kChunks = kPleN / 512;  // 4 for 2048, 5 for 2560
        const int h = static_cast<int>(blockIdx.x);
        const int t = static_cast<int>(blockIdx.y);
        const int tid = static_cast<int>(threadIdx.x);
        const int lane = tid & 31;
        const int warp = tid >> 5;  // 0..15

        // Four disjoint SMEM scratch arrays (448 B total) -> zero aliasing, zero WAR/WAW racecheck hazards.
        __shared__ float s_sums_k[32];
        __shared__ float s_sums_q[32];
        __shared__ float s_sums_g[16];
        __shared__ float s_sums_c[32];

        const float* const pk = projected_key + static_cast<size_t>(t) * kPleD + static_cast<size_t>(h) * kPleN;
        const float* const hd = hidden + static_cast<size_t>(t) * kPleD + static_cast<size_t>(h) * kPleN;
        const float* const val = value + static_cast<size_t>(t) * kPleN;
        const float* const gn_k = w_norm_key + static_cast<size_t>(h) * kPleN;
        const float* const gn_q = w_norm_query + static_cast<size_t>(h) * kPleN;

        // 1 + 2. Overlapped Key & Query weighted RMSNorm partials (exact 1024-thread reduction tree).
        float pk_v[kChunks];
        float hd_v[kChunks];
        float pk_lo = 0.0f, pk_hi = 0.0f;
        float hd_lo = 0.0f, hd_hi = 0.0f;
#pragma unroll
        for (int k = 0; k < kChunks; ++k) {
            const int col = tid + k * 512;
            const float p = pk[col];
            const float q = hd[col];
            pk_v[k] = p;
            hd_v[k] = q;
            if ((k & 1) == 0) {
                pk_lo += p * p;
                hd_lo += q * q;
            } else {
                pk_hi += p * p;
                hd_hi += q * q;
            }
        }
        pk_lo = ple_warp_sum(pk_lo);
        pk_hi = ple_warp_sum(pk_hi);
        if (lane == 0) {
            s_sums_k[warp] = pk_lo;
            s_sums_k[warp + 16] = pk_hi;
        }

        hd_lo = ple_warp_sum(hd_lo);
        hd_hi = ple_warp_sum(hd_hi);
        if (lane == 0) {
            s_sums_q[warp] = hd_lo;
            s_sums_q[warp + 16] = hd_hi;
        }
        __syncthreads();

        const float tot_k = ple_warp_sum(s_sums_k[lane]);
        const float scale_k = rsqrtf((tot_k / n_cols) + epsilon);
        const float tot_q = ple_warp_sum(s_sums_q[lane]);
        const float scale_q = rsqrtf((tot_q / n_cols) + epsilon);

        // 3. Exact 512-thread gate_kernel reduction in registers (zero s_prod SMEM).
        float sums[8] = {};
#pragma unroll
        for (int k = 0; k < kChunks; ++k) {
            const int col = tid + k * 512;
            sums[k] += __fmul_rn(scale_k * pk_v[k] * gn_k[col], scale_q * hd_v[k] * gn_q[col]);
        }
        float gsum = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) gsum += sums[j];
        gsum = ple_warp_sum(gsum);
        if (lane == 0) s_sums_g[warp] = gsum;
        __syncthreads();

        // Every warp computes identical gate_v directly (eliminates broadcast barrier).
        float gtot = (lane < 16) ? s_sums_g[lane] : 0.0f;
        gtot = ple_warp_sum(gtot);
        const float s = __fmaf_rn(gate_scale, gtot, 0.0f);
        const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
        const float sign = static_cast<float>((s > 0.0f) - (s < 0.0f));
        const float gate_v = 1.0f / (1.0f + expf(-__fmul_rn(sign, mag)));

        // 4. Broadcast value * gate + exact 1024-thread conv-input RMSNorm scale.
        float c_lo = 0.0f, c_hi = 0.0f;
#pragma unroll
        for (int k = 0; k < kChunks; ++k) {
            const int col = tid + k * 512;
            const float gv = __fmul_rn(val[col], gate_v);
            if ((k & 1) == 0) c_lo += gv * gv;
            else              c_hi += gv * gv;
        }
        c_lo = ple_warp_sum(c_lo);
        c_hi = ple_warp_sum(c_hi);
        if (lane == 0) {
            s_sums_c[warp] = c_lo;
            s_sums_c[warp + 16] = c_hi;
        }
        __syncthreads();

        if (tid < 32) {
            const float tot_c = ple_warp_sum(s_sums_c[lane]);
            if (tid == 0) {
                const int out_idx = (t * kPleH + h) * 2;
                out_gs[out_idx + 0] = gate_v;
                out_gs[out_idx + 1] = rsqrtf((tot_c / n_cols) + epsilon);
            }
        }
    }
#else
    (void) projected_key; (void) hidden; (void) value;
    (void) w_norm_key; (void) w_norm_query; (void) out_gs;
    (void) n_cols; (void) epsilon; (void) gate_scale;
#endif
}

// Stage 2 of 2-stage 100%-SM-saturated 0-ULP PLE postops (`kPleN == 2048`):
// Grid: dim3(H * 8, groups) = 192 CTAs @ G=6 (32 CTAs @ C1 G=1), Block: 256 threads (6 CTAs/SM, 9 KiB SMEM, 0 B ptxas reg-spills).
// Hoists `w_norm_conv` & `w_conv1d_f16` once into registers and runs ZERO `__syncthreads()` inside the token loop
// for `REWIND || hist_snap == nullptr` (3 total barriers vs 18+ 1024-thread barriers in the 24-CTA kernel).
template <bool REWIND>
__global__ void __launch_bounds__(256, 4) ple_postops_conv_hist_256_kernel(
    float* __restrict__ hidden,
    const float* __restrict__ value,
    const float* __restrict__ gate_scale,
    STRATA_AGX_PLE_FAST_GRID_CONSTANT PleSlotGroupsAgx hs,
    const float* __restrict__ w_norm_conv,
    const uint16_t* __restrict__ w_conv1d_f16,
    float* __restrict__ hist_snap,
    int T,
    bool conv_aligned8) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 800)
    if constexpr (kPleN == 2048) {
        constexpr int kColTile = 256;
        constexpr int kColTiles = kPleN / kColTile;  // 8 tiles/head -> 32 * groups CTAs
        const int bx = static_cast<int>(blockIdx.x);
        const int h = bx / kColTiles;
        const int tile = bx % kColTiles;
        const int grp = static_cast<int>(blockIdx.y);
        const int tid = static_cast<int>(threadIdx.x);
        const int col_base = tile * kColTile;
        const int col = col_base + tid;
        const int c = h * kPleN + col;

        int last_t = -1;
        for (int t = 0; t < T; ++t) {
            if (static_cast<int>(hs.group[t]) == grp) last_t = t;
        }
        if (last_t < 0) return;

        __shared__ float s_hist[kColTile * kPleHistory];  // 9,216 B; gcd(9, 32) == 1 -> 0 bank conflicts.

        constexpr size_t kHistStride = static_cast<size_t>(kPleHistory) * static_cast<size_t>(kPleD);
        const size_t tile_hist_off = (static_cast<size_t>(h) * static_cast<size_t>(kPleN) + static_cast<size_t>(col_base)) * kPleHistory;
        float* const hist_base = hs.hist[grp] + tile_hist_off;
        float* const prev_base = (REWIND && hs.prev_hist[grp] != nullptr) ? (hs.prev_hist[grp] + tile_hist_off) : nullptr;

        // 100% coalesced load of [256 x 9] history tile (+ optional prev_hist copy on REWIND).
#pragma unroll
        for (int p = 0; p < kPleHistory; ++p) {
            const int idx = p * kColTile + tid;
            const float hv = hist_base[idx];
            s_hist[idx] = hv;
            if constexpr (REWIND) {
                if (prev_base != nullptr) prev_base[idx] = hv;
            }
        }
        __syncthreads();

        float h0 = s_hist[tid * kPleHistory + 0];
        float h1 = s_hist[tid * kPleHistory + 1];
        float h2 = s_hist[tid * kPleHistory + 2];
        float h3 = s_hist[tid * kPleHistory + 3];
        float h4 = s_hist[tid * kPleHistory + 4];
        float h5 = s_hist[tid * kPleHistory + 5];
        float h6 = s_hist[tid * kPleHistory + 6];
        float h7 = s_hist[tid * kPleHistory + 7];
        float h8 = s_hist[tid * kPleHistory + 8];
        __syncthreads();  // Ensure all warps finish reading initial s_hist before any later write (0 WAR hazards).

        // Hoist constant per-column norm weight & 4 FP16 conv weights once into registers.
        const float gnc = w_norm_conv[c];
        uint16_t cw0, cw1, cw2, cw3;
        load_conv1d_4f16(w_conv1d_f16, c, conv_aligned8, cw0, cw1, cw2, cw3);
        const float fw0 = __half2float(__ushort_as_half(cw0));
        const float fw1 = __half2float(__ushort_as_half(cw1));
        const float fw2 = __half2float(__ushort_as_half(cw2));
        const float fw3 = __half2float(__ushort_as_half(cw3));

        const bool do_full_snap = (!REWIND && hist_snap != nullptr);
        for (int t = 0; t < T; ++t) {
            if (static_cast<int>(hs.group[t]) != grp) continue;
            const int gs_idx = (t * kPleH + h) * 2;
            const float gate_v = gate_scale[gs_idx + 0];
            const float scale_c = gate_scale[gs_idx + 1];
            const float gv = __fmul_rn(value[static_cast<size_t>(t) * kPleN + col], gate_v);
            const float norm_v = scale_c * gv * gnc;
            if constexpr (REWIND) {
                if (hist_snap != nullptr) {
                    hist_snap[static_cast<size_t>(t) * kPleD + static_cast<size_t>(c)] = norm_v;
                }
            }
            float sum = __fmul_rn(h0, fw0);
            sum = __fadd_rn(sum, __fmul_rn(h3, fw1));
            sum = __fadd_rn(sum, __fmul_rn(h6, fw2));
            sum = __fadd_rn(sum, __fmul_rn(norm_v, fw3));
            const float act = sum / (1.0f + expf(-sum));
            float* const hd_p = hidden + static_cast<size_t>(t) * kPleD + static_cast<size_t>(c);
            *hd_p = __fadd_rn(*hd_p, __fadd_rn(gv, act));

            h0 = h1; h1 = h2; h2 = h3; h3 = h4;
            h4 = h5; h5 = h6; h6 = h7; h7 = h8;
            h8 = norm_v;

            if (do_full_snap) {
                const bool is_last = (t == last_t);
                float* const dst_tile = hist_snap + static_cast<size_t>(t) * kHistStride + tile_hist_off;
                s_hist[tid * kPleHistory + 0] = h0;
                s_hist[tid * kPleHistory + 1] = h1;
                s_hist[tid * kPleHistory + 2] = h2;
                s_hist[tid * kPleHistory + 3] = h3;
                s_hist[tid * kPleHistory + 4] = h4;
                s_hist[tid * kPleHistory + 5] = h5;
                s_hist[tid * kPleHistory + 6] = h6;
                s_hist[tid * kPleHistory + 7] = h7;
                s_hist[tid * kPleHistory + 8] = h8;
                __syncthreads();
#pragma unroll
                for (int p = 0; p < kPleHistory; ++p) {
                    const int idx = p * kColTile + tid;
                    const float hv = s_hist[idx];
                    dst_tile[idx] = hv;
                    if (is_last) hist_base[idx] = hv;
                }
                if (!is_last) __syncthreads();
            }
        }

        if (!do_full_snap) {
            s_hist[tid * kPleHistory + 0] = h0;
            s_hist[tid * kPleHistory + 1] = h1;
            s_hist[tid * kPleHistory + 2] = h2;
            s_hist[tid * kPleHistory + 3] = h3;
            s_hist[tid * kPleHistory + 4] = h4;
            s_hist[tid * kPleHistory + 5] = h5;
            s_hist[tid * kPleHistory + 6] = h6;
            s_hist[tid * kPleHistory + 7] = h7;
            s_hist[tid * kPleHistory + 8] = h8;
            __syncthreads();
#pragma unroll
            for (int p = 0; p < kPleHistory; ++p) {
                const int idx = p * kColTile + tid;
                hist_base[idx] = s_hist[idx];
            }
        }
    }
#else
    (void) hidden; (void) value; (void) gate_scale; (void) hs;
    (void) w_norm_conv; (void) w_conv1d_f16; (void) hist_snap; (void) T; (void) conv_aligned8;
#endif
}

__device__ __forceinline__ int32_t ple_ind_ld_i32(const int32_t* p) {
#if defined(__CUDA_ARCH__)
    return static_cast<int32_t>(__ldg(reinterpret_cast<const int*>(p)));
#else
    return *p;
#endif
}

__device__ __forceinline__ int32_t ple_ind_ld_i8(const int8_t* base, int idx) {
#if defined(__CUDA_ARCH__)
    return static_cast<int32_t>(__ldg(reinterpret_cast<const signed char*>(base + idx)));
#else
    return static_cast<int32_t>(base[idx]);
#endif
}

// Indirect Sites #1 & #2: reads IndirectSlotMapDesc[g][buf] from device VRAM via cached __ldg and
// resolves ple_hist[b] + d_ple_prev_b[b] from IndirectSlotTableDev (0-ULP twin of ple_postops_conv_hist_256_kernel).
template <bool REWIND>
__global__ void __launch_bounds__(256, 4) ple_postops_conv_hist_256_indirect_kernel(
    float* __restrict__ hidden,
    const float* __restrict__ value,
    const float* __restrict__ gate_scale,
    const IndirectSlotMapDesc* __restrict__ d_desc,
    const IndirectSlotTableDev* __restrict__ d_tbl,
    const float* __restrict__ w_norm_conv,
    const uint16_t* __restrict__ w_conv1d_f16,
    float* __restrict__ hist_snap,
    bool keep_rows,
    bool conv_aligned8) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 800)
    if constexpr (kPleN % 256 == 0) {
        constexpr int kColTile = 256;
        constexpr int kColTiles = kPleN / kColTile;
        const int grp = static_cast<int>(blockIdx.y);
        if (grp >= ple_ind_ld_i32(&d_desc->n_runs)) return;
        const int b     = ple_ind_ld_i8(d_desc->run_slot, grp);
        const int first = ple_ind_ld_i8(d_desc->run_first, grp);
        const int ntok  = ple_ind_ld_i8(d_desc->run_ntok, grp);
        if (b < 0 || b >= d_tbl->n_slots || ntok <= 0) return;

        const int bx = static_cast<int>(blockIdx.x);
        const int h = bx / kColTiles;
        const int tile = bx % kColTiles;
        const int tid = static_cast<int>(threadIdx.x);
        const int col_base = tile * kColTile;
        const int col = col_base + tid;
        const int c = h * kPleN + col;

        __shared__ float s_hist[kColTile * kPleHistory];

        constexpr size_t kHistStride = static_cast<size_t>(kPleHistory) * static_cast<size_t>(kPleD);
        const size_t tile_hist_off = (static_cast<size_t>(h) * static_cast<size_t>(kPleN) + static_cast<size_t>(col_base)) * kPleHistory;
        float* const hist_base = d_tbl->ple_hist[b] + tile_hist_off;
        float* const prev_ptr  = (REWIND && !keep_rows) ? d_tbl->ple_prev[b] : nullptr;
        float* const prev_base = (prev_ptr != nullptr) ? (prev_ptr + tile_hist_off) : nullptr;

#pragma unroll
        for (int p = 0; p < kPleHistory; ++p) {
            const int idx = p * kColTile + tid;
            const float hv = hist_base[idx];
            s_hist[idx] = hv;
            if constexpr (REWIND) {
                if (prev_base != nullptr) prev_base[idx] = hv;
            }
        }
        __syncthreads();

        float h0 = s_hist[tid * kPleHistory + 0];
        float h1 = s_hist[tid * kPleHistory + 1];
        float h2 = s_hist[tid * kPleHistory + 2];
        float h3 = s_hist[tid * kPleHistory + 3];
        float h4 = s_hist[tid * kPleHistory + 4];
        float h5 = s_hist[tid * kPleHistory + 5];
        float h6 = s_hist[tid * kPleHistory + 6];
        float h7 = s_hist[tid * kPleHistory + 7];
        float h8 = s_hist[tid * kPleHistory + 8];
        __syncthreads();

        const float gnc = w_norm_conv[c];
        uint16_t cw0, cw1, cw2, cw3;
        load_conv1d_4f16(w_conv1d_f16, c, conv_aligned8, cw0, cw1, cw2, cw3);
        const float fw0 = __half2float(__ushort_as_half(cw0));
        const float fw1 = __half2float(__ushort_as_half(cw1));
        const float fw2 = __half2float(__ushort_as_half(cw2));
        const float fw3 = __half2float(__ushort_as_half(cw3));

        const int last_t = first + ntok - 1;
        const bool do_full_snap = (!REWIND && !keep_rows && hist_snap != nullptr);
        for (int t = first; t <= last_t; ++t) {
            const int gs_idx = (t * kPleH + h) * 2;
            const float gate_v = gate_scale[gs_idx + 0];
            const float scale_c = gate_scale[gs_idx + 1];
            const float gv = __fmul_rn(value[static_cast<size_t>(t) * kPleN + col], gate_v);
            const float norm_v = scale_c * gv * gnc;
            if constexpr (REWIND) {
                if (!keep_rows && hist_snap != nullptr) {
                    hist_snap[static_cast<size_t>(t) * kPleD + static_cast<size_t>(c)] = norm_v;
                }
            }
            float sum = __fmul_rn(h0, fw0);
            sum = __fadd_rn(sum, __fmul_rn(h3, fw1));
            sum = __fadd_rn(sum, __fmul_rn(h6, fw2));
            sum = __fadd_rn(sum, __fmul_rn(norm_v, fw3));
            const float act = sum / (1.0f + expf(-sum));
            float* const hd_p = hidden + static_cast<size_t>(t) * kPleD + static_cast<size_t>(c);
            *hd_p = __fadd_rn(*hd_p, __fadd_rn(gv, act));

            h0 = h1; h1 = h2; h2 = h3; h3 = h4;
            h4 = h5; h5 = h6; h6 = h7; h7 = h8;
            h8 = norm_v;

            if (do_full_snap) {
                const bool is_last = (t == last_t);
                float* const dst_tile = hist_snap + static_cast<size_t>(t) * kHistStride + tile_hist_off;
                s_hist[tid * kPleHistory + 0] = h0;
                s_hist[tid * kPleHistory + 1] = h1;
                s_hist[tid * kPleHistory + 2] = h2;
                s_hist[tid * kPleHistory + 3] = h3;
                s_hist[tid * kPleHistory + 4] = h4;
                s_hist[tid * kPleHistory + 5] = h5;
                s_hist[tid * kPleHistory + 6] = h6;
                s_hist[tid * kPleHistory + 7] = h7;
                s_hist[tid * kPleHistory + 8] = h8;
                __syncthreads();
#pragma unroll
                for (int p = 0; p < kPleHistory; ++p) {
                    const int idx = p * kColTile + tid;
                    const float hv = s_hist[idx];
                    dst_tile[idx] = hv;
                    if (is_last) hist_base[idx] = hv;
                }
                if (!is_last) __syncthreads();
            }
        }

        if (!do_full_snap) {
            s_hist[tid * kPleHistory + 0] = h0;
            s_hist[tid * kPleHistory + 1] = h1;
            s_hist[tid * kPleHistory + 2] = h2;
            s_hist[tid * kPleHistory + 3] = h3;
            s_hist[tid * kPleHistory + 4] = h4;
            s_hist[tid * kPleHistory + 5] = h5;
            s_hist[tid * kPleHistory + 6] = h6;
            s_hist[tid * kPleHistory + 7] = h7;
            s_hist[tid * kPleHistory + 8] = h8;
            __syncthreads();
#pragma unroll
            for (int p = 0; p < kPleHistory; ++p) {
                const int idx = p * kColTile + tid;
                hist_base[idx] = s_hist[idx];
            }
        }
    }
#else
    (void) hidden; (void) value; (void) gate_scale; (void) d_desc; (void) d_tbl;
    (void) w_norm_conv; (void) w_conv1d_f16; (void) hist_snap; (void) keep_rows; (void) conv_aligned8;
#endif
}

}  // namespace

bool try_ple_postops_indirect_agx(
    const IndirectSlotMapDesc* d_desc, const IndirectSlotTableDev* d_tbl,
    const float* projected_key, float* hidden, const float* value,
    const float* norm_key, const float* norm_query, const float* norm_conv,
    const uint16_t* conv1d_f16, int T, float* snap_or_norm_out,
    bool keep_rows, bool rewind_mode, int cc, void* stream,
    float* gate_scale_scratch) noexcept {
    if (cc < 80 || (kPleN % 512) != 0 || kPleN > 4096 || gate_scale_scratch == nullptr) return false;
    if (!d_desc || !d_tbl || !stream || T <= 0 || T > strata::kernels::kWindowMaxT) return false;
    if (!projected_key || !hidden || !value || !norm_key || !norm_query || !norm_conv || !conv1d_f16) return false;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const float gate_scale = 1.0f / std::sqrt(static_cast<float>(kPleN));
    const bool conv_aligned8 = (reinterpret_cast<uintptr_t>(conv1d_f16) & 7u) == 0u;
    const dim3 grid_a(static_cast<unsigned>(kPleH), static_cast<unsigned>(T), 1u);
    ple_postops_gate_scale_512_kernel<<<grid_a, 512u, 0, st>>>(
        projected_key, hidden, value, norm_key, norm_query,
        gate_scale_scratch, kPleN, strata::kernels::NG_RMS_EPS, gate_scale);
    const dim3 grid_b(static_cast<unsigned>(kPleH * (kPleN / 256)), static_cast<unsigned>(T), 1u);
    if (rewind_mode) {
        ple_postops_conv_hist_256_indirect_kernel<true><<<grid_b, 256u, 0, st>>>(
            hidden, value, gate_scale_scratch, d_desc, d_tbl,
            norm_conv, conv1d_f16, snap_or_norm_out, keep_rows, conv_aligned8);
    } else {
        ple_postops_conv_hist_256_indirect_kernel<false><<<grid_b, 256u, 0, st>>>(
            hidden, value, gate_scale_scratch, d_desc, d_tbl,
            norm_conv, conv1d_f16, snap_or_norm_out, keep_rows, conv_aligned8);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool try_ple_postops_slot_batch_24cta_sm89(
    const float* projected_key,
    float* hidden,
    const float* value,
    float* const* histories,
    const float* norm_key,
    const float* norm_query,
    const float* norm_conv,
    const uint16_t* conv1d_f16,
    int T,
    float* snap,
    int cc,
    void* stream,
    float* gate_scale_scratch) noexcept {
    if (!strata::agx::env().ple_postops_fast) return false;
    if (cc < 89) return false;
    if (stream == nullptr || T <= 0 || T > strata::kernels::kWindowMaxT) return false;
    if (!projected_key || !hidden || !value || !histories ||
        !norm_key || !norm_query || !norm_conv || !conv1d_f16) {
        return false;
    }
    PleSlotGroupsAgx hs{};
    int groups = 0;
    for (int t = 0; t < T; ++t) {
        if (histories[t] == nullptr) return false;
        int g = 0;
        while (g < groups && hs.hist[g] != histories[t]) ++g;
        if (g == groups) hs.hist[groups++] = histories[t];
        hs.group[t] = static_cast<int8_t>(g);
    }
    if (groups <= 0) return false;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const float gate_scale = 1.0f / std::sqrt(static_cast<float>(kPleN));
    const bool fast_2048 = (kPleN == 2048);
    const bool conv_aligned8 = (reinterpret_cast<uintptr_t>(conv1d_f16) & 7u) == 0u;
    if (fast_2048 && gate_scale_scratch != nullptr) {
        const dim3 grid_a(static_cast<unsigned>(kPleH), static_cast<unsigned>(T), 1u);
        ple_postops_gate_scale_512_kernel<<<grid_a, 512u, 0, st>>>(
            projected_key, hidden, value, norm_key, norm_query,
            gate_scale_scratch, kPleN, strata::kernels::NG_RMS_EPS, gate_scale);
        const dim3 grid_b(static_cast<unsigned>(kPleH * (kPleN / 256)), static_cast<unsigned>(groups), 1u);
        ple_postops_conv_hist_256_kernel<false><<<grid_b, 256u, 0, st>>>(
            hidden, value, gate_scale_scratch, hs, norm_conv, conv1d_f16, snap, T, conv_aligned8);
        const bool ok = (cudaGetLastError() == cudaSuccess);
        if (ok) {
            static std::atomic<bool> s_logged_ple_2s{false};
            if (!s_logged_ple_2s.exchange(true, std::memory_order_relaxed)) {
                std::fprintf(stderr, "[strata-agx] ple_postops_fast: active (mode=direct, path=2stage-192cta, T=%d, groups=%d)\n",
                             T, groups);
            }
        }
        return ok;
    }
    const dim3 grid(static_cast<unsigned>(kPleH), static_cast<unsigned>(groups), 1u);
    ple_postops_slot_batch_24cta_sm89_kernel<false><<<grid, 1024u, 0, st>>>(
        projected_key, hidden, value, hs,
        norm_key, norm_query, norm_conv, conv1d_f16,
        snap, T, kPleN, strata::kernels::NG_RMS_EPS, gate_scale, fast_2048, conv_aligned8);
    return cudaGetLastError() == cudaSuccess;
}

bool try_ple_postops_slot_batch_rewind_agx(
    const float* projected_key,
    float* hidden,
    const float* value,
    float* const* histories,
    float* const* prev_histories,
    const float* norm_key,
    const float* norm_query,
    const float* norm_conv,
    const uint16_t* conv1d_f16,
    int T,
    float* norm_rows_out,
    int cc,
    void* stream,
    float* gate_scale_scratch) noexcept {
    if (!strata::agx::env().ple_history_rewind) return false;
    if (cc < 80) return false;
    if (stream == nullptr || T <= 0 || T > strata::kernels::kWindowMaxT) return false;
    if (!projected_key || !hidden || !value || !histories ||
        !norm_key || !norm_query || !norm_conv || !conv1d_f16) {
        return false;
    }
    PleSlotGroupsAgx hs{};
    int groups = 0;
    for (int t = 0; t < T; ++t) {
        if (histories[t] == nullptr) return false;
        int g = 0;
        while (g < groups && hs.hist[g] != histories[t]) ++g;
        if (g == groups) {
            hs.hist[groups] = histories[t];
            hs.prev_hist[groups] = (prev_histories != nullptr) ? prev_histories[t] : nullptr;
            ++groups;
        }
        hs.group[t] = static_cast<int8_t>(g);
    }
    if (groups <= 0) return false;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const float gate_scale = 1.0f / std::sqrt(static_cast<float>(kPleN));
    const bool fast_2048 = (kPleN == 2048);
    const bool conv_aligned8 = (reinterpret_cast<uintptr_t>(conv1d_f16) & 7u) == 0u;
    if (fast_2048 && gate_scale_scratch != nullptr) {
        const dim3 grid_a(static_cast<unsigned>(kPleH), static_cast<unsigned>(T), 1u);
        ple_postops_gate_scale_512_kernel<<<grid_a, 512u, 0, st>>>(
            projected_key, hidden, value, norm_key, norm_query,
            gate_scale_scratch, kPleN, strata::kernels::NG_RMS_EPS, gate_scale);
        const dim3 grid_b(static_cast<unsigned>(kPleH * (kPleN / 256)), static_cast<unsigned>(groups), 1u);
        ple_postops_conv_hist_256_kernel<true><<<grid_b, 256u, 0, st>>>(
            hidden, value, gate_scale_scratch, hs, norm_conv, conv1d_f16, norm_rows_out, T, conv_aligned8);
        const bool ok = (cudaGetLastError() == cudaSuccess);
        if (ok) {
            static std::atomic<bool> s_logged_ple_rw_2s{false};
            if (!s_logged_ple_rw_2s.exchange(true, std::memory_order_relaxed)) {
                std::fprintf(stderr, "[strata-agx] ple_postops_fast: active (mode=rewind, path=2stage-192cta, T=%d, groups=%d)\n",
                             T, groups);
            }
        }
        return ok;
    }
    const dim3 grid(static_cast<unsigned>(kPleH), static_cast<unsigned>(groups), 1u);
    ple_postops_slot_batch_24cta_sm89_kernel<true><<<grid, 1024u, 0, st>>>(
        projected_key, hidden, value, hs,
        norm_key, norm_query, norm_conv, conv1d_f16,
        norm_rows_out, T, kPleN, strata::kernels::NG_RMS_EPS, gate_scale, fast_2048, conv_aligned8);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace strata::agx::cuda
