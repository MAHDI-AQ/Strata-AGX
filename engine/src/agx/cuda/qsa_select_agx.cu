// src/agx/cuda/qsa_select_agx.cu - QSA Pooled Indexer Selection Sidecar (FP8 E4M3 + FP32).
//
// Self-contained -rdc=false CUDA TU compiled into strata_kernels (0 B ptxas reg-spills on sm_86 & sm_89).
// Implements try_qsa_select_agx (cuda_dispatch.hpp) with exact FP8 E4M3 pooled indexer key decode
// (STRATA_QSA_IDX_FP8=1) and streaming SMEM top-K selection (zero intermediate score DRAM).

#include "strata/agx/cuda_dispatch.hpp"

#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>

namespace strata::agx::cuda {
namespace {

constexpr int kIdxDim = 128;

__device__ __forceinline__ float decode_e4m3_idx(uint8_t b) {
    const int sign = (b >> 7) & 1;
    const int exp  = (b >> 3) & 0xF;
    const int man  = b & 0x7;
    if (exp == 15 && man == 7) return 0.0f;
    const float v = (exp == 0) ? (static_cast<float>(man) * 0.001953125f)
                               : ((1.0f + static_cast<float>(man) * 0.125f) * ldexpf(1.0f, exp - 7));
    return sign ? -v : v;
}

__device__ __forceinline__ bool better_score(float sa, int32_t ia, float sb, int32_t ib) {
    return (sa > sb) || (sa == sb && ia < ib);
}

// One CTA (256 threads = 8 warps) per query token t:
// Computes dot(q_idx[t, 0..127], k_idx[pos, 0..127]) across pos in [0, kv_len),
// maintaining exact top-K indices in SMEM (dynamic SMEM = 2 * topk * 4 B + 64 B).
template <bool FP8_IDX>
__global__ void __launch_bounds__(256, 2)
qsa_select_agx_kernel(const float* __restrict__ q_idx,
                      const void* __restrict__ k_idx_raw,
                      int32_t* __restrict__ topk_out,
                      int n_tokens, int kv_len, int topk) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= n_tokens) return;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int K = (topk < kv_len) ? topk : kv_len;

    extern __shared__ uint8_t smem_raw[];
    float* s_q = reinterpret_cast<float*>(smem_raw);                         // 128 floats (512 B)
    float* s_top_v = s_q + kIdxDim;                                          // [K] floats
    int32_t* s_top_i = reinterpret_cast<int32_t*>(s_top_v + K);              // [K] int32

    __shared__ float s_wv[8];
    __shared__ int32_t s_wi[8];
    __shared__ float s_thresh;
    __shared__ int32_t s_thresh_i;

    if (tid < kIdxDim) s_q[tid] = q_idx[static_cast<size_t>(t) * kIdxDim + tid];
    for (int i = tid; i < K; i += 256) {
        s_top_v[i] = -FLT_MAX;
        s_top_i[i] = 0x7FFFFFFF;
    }
    if (tid == 0) {
        s_thresh = -FLT_MAX;
        s_thresh_i = 0x7FFFFFFF;
    }
    __syncthreads();

    // Each warp evaluates one key position at a time (8 positions per step across 8 warps).
    for (int base = 0; base < kv_len; base += 8) {
        const int pos = base + warp;
        float score = -FLT_MAX;
        if (pos < kv_len) {
            float dot = 0.0f;
            if constexpr (FP8_IDX) {
                const uint8_t* kp = static_cast<const uint8_t*>(k_idx_raw) + static_cast<size_t>(pos) * kIdxDim;
#pragma unroll
                for (int d = lane; d < kIdxDim; d += 32) {
                    dot = fmaf(s_q[d], decode_e4m3_idx(kp[d]), dot);
                }
            } else {
                const float* kp = static_cast<const float*>(k_idx_raw) + static_cast<size_t>(pos) * kIdxDim;
#pragma unroll
                for (int d = lane; d < kIdxDim; d += 32) {
                    dot = fmaf(s_q[d], kp[d], dot);
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
            }
            score = isfinite(dot) ? dot : -FLT_MAX;
        }
        if (lane == 0) {
            s_wv[warp] = score;
            s_wi[warp] = (pos < kv_len) ? pos : 0x7FFFFFFF;
        }
        __syncthreads();

        if (tid == 0) {
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const float sv = s_wv[w];
                const int32_t si = s_wi[w];
                if (si != 0x7FFFFFFF && better_score(sv, si, s_thresh, s_thresh_i)) {
                    int p = K - 1;
                    while (p > 0 && better_score(sv, si, s_top_v[p - 1], s_top_i[p - 1])) {
                        s_top_v[p] = s_top_v[p - 1];
                        s_top_i[p] = s_top_i[p - 1];
                        --p;
                    }
                    s_top_v[p] = sv;
                    s_top_i[p] = si;
                    s_thresh = s_top_v[K - 1];
                    s_thresh_i = s_top_i[K - 1];
                }
            }
        }
        __syncthreads();
    }

    int32_t* dst = topk_out + static_cast<size_t>(t) * static_cast<size_t>(topk);
    for (int i = tid; i < topk; i += 256) {
        dst[i] = (i < K) ? s_top_i[i] : -1;
    }
}

}  // namespace

bool try_qsa_select_agx(const void* q_idx, const void* k_idx, int32_t* topk_out,
                        int n_tokens, int kv_len, int topk, bool fp8_idx, void* stream) noexcept {
    if (q_idx == nullptr || k_idx == nullptr || topk_out == nullptr) return false;
    if (n_tokens <= 0 || kv_len <= 0 || topk <= 0) return false;
    const int K = (topk < kv_len) ? topk : kv_len;
    const size_t smem = static_cast<size_t>(kIdxDim) * sizeof(float) +
                        static_cast<size_t>(K) * (sizeof(float) + sizeof(int32_t));
    if (smem > 48000u) return false;

    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (fp8_idx) {
        qsa_select_agx_kernel<true><<<static_cast<unsigned>(n_tokens), 256u, smem, s>>>(
            static_cast<const float*>(q_idx), k_idx, topk_out, n_tokens, kv_len, topk);
    } else {
        qsa_select_agx_kernel<false><<<static_cast<unsigned>(n_tokens), 256u, smem, s>>>(
            static_cast<const float*>(q_idx), k_idx, topk_out, n_tokens, kv_len, topk);
    }
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace strata::agx::cuda
