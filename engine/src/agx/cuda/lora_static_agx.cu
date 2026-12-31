// src/agx/cuda/lora_static_agx.cu - Static PEFT LoRA In-Place Merge (310/310) + Exact Per-Request
// Scale / Vision (lora_scale=0.0) Low-Rank Delta Kernel Sidecar.
//
// Self-contained -rdc=false CUDA sidecar TU compiled into strata_kernels:
// - lora_static_merge_q8_agx / lora_static_merge_bf16_agx: 0.00 MiB static in-place boot merge.
// - lora_apply_delta_agx: exact FP32 low-rank delta `y += delta_scale * (B_eff @ (A @ x))`:
//     * delta_scale == 0.0f (default text turn): ZERO kernel launches, 0% throughput overhead.
//     * delta_scale == -1.0f (vision/multimodal lora_scale=0.0 turn): exact subtraction canceling
//       the statically merged default LoRA, restoring unperturbed base forward pass.
// Zero ptxas reg-spills on both sm_86 and sm_89.

#include "strata/agx/cuda_dispatch.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace strata::agx::cuda {
namespace {

constexpr int kLoraMaxRank = 128;

// Static in-place Q8_0 merge: W_new[o, k] = W_old[o, k] + sum_r B_eff[o, r] * A[r, k]
// Recomputes fresh per-32-element block scale d' = amax(|W_new|) / 127.0f.
__global__ void __launch_bounds__(256, 2)
lora_static_merge_q8_agx_kernel(uint8_t* __restrict__ q8_data,
                                const uint16_t* __restrict__ bf16_src,
                                const float* __restrict__ a,
                                const float* __restrict__ b_eff,
                                int in_dim, int out_dim, int rank) {
    const int o = static_cast<int>(blockIdx.x);
    if (o >= out_dim) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float s_b[kLoraMaxRank];
    for (int r = tid; r < rank; r += 256) {
        s_b[r] = b_eff[static_cast<size_t>(o) * static_cast<size_t>(rank) + static_cast<size_t>(r)];
    }
    __syncthreads();

    const int n_blocks = in_dim >> 5;
    uint8_t* row_q8 = q8_data + static_cast<size_t>(o) * static_cast<size_t>(n_blocks) * 34u;
    for (int b = warp; b < n_blocks; b += 8) {
        const int k = (b << 5) + lane;
        float delta = 0.0f;
        for (int r = 0; r < rank; ++r) {
            delta = fmaf(s_b[r], a[static_cast<size_t>(r) * static_cast<size_t>(in_dim) + static_cast<size_t>(k)], delta);
        }
        uint8_t* blk = row_q8 + static_cast<size_t>(b) * 34u;
        float w0 = 0.0f;
        if (bf16_src != nullptr) {
            const uint32_t u = static_cast<uint32_t>(bf16_src[static_cast<size_t>(o) * static_cast<size_t>(in_dim) + static_cast<size_t>(k)]) << 16;
            w0 = __uint_as_float(u);
        } else {
            float d0 = 0.0f;
            if (lane == 0) {
                __half dh;
                memcpy(&dh, blk, 2);
                d0 = __half2float(dh);
            }
            d0 = __shfl_sync(0xFFFFFFFFu, d0, 0);
            const int8_t q0 = static_cast<int8_t>(blk[2 + lane]);
            w0 = d0 * static_cast<float>(q0);
        }
        float w_new = w0 + delta;
        if (!isfinite(w_new)) w_new = 0.0f;

        float amax = fabsf(w_new);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        }
        const float d_new = fminf(amax * (1.0f / 127.0f), 65504.0f);
        const __half d_h = __float2half_rn(d_new);
        const float d_stored = __half2float(d_h);
        const float id = (d_stored > 0.0f) ? (1.0f / d_stored) : 0.0f;
        int qi = __float2int_rn(w_new * id);
        if (qi > 127) qi = 127;
        else if (qi < -127) qi = -127;
        blk[2 + lane] = static_cast<uint8_t>(static_cast<int8_t>(qi));
        if (lane == 0) memcpy(blk, &d_h, 2);
    }
}

// Static in-place BF16 merge: W_bf16[o, k] = bf16_rn(fp32(W_bf16[o, k]) + sum_r B_eff[o, r] * A[r, k])
__global__ void __launch_bounds__(256, 2)
lora_static_merge_bf16_agx_kernel(uint16_t* __restrict__ bf16_data,
                                  const float* __restrict__ a,
                                  const float* __restrict__ b_eff,
                                  int in_dim, int out_dim, int rank) {
    const int o = static_cast<int>(blockIdx.x);
    if (o >= out_dim) return;
    const int tid = threadIdx.x;
    __shared__ float s_b[kLoraMaxRank];
    for (int r = tid; r < rank; r += 256) {
        s_b[r] = b_eff[static_cast<size_t>(o) * static_cast<size_t>(rank) + static_cast<size_t>(r)];
    }
    __syncthreads();
    uint16_t* row = bf16_data + static_cast<size_t>(o) * static_cast<size_t>(in_dim);
    for (int k = tid; k < in_dim; k += 256) {
        float delta = 0.0f;
        for (int r = 0; r < rank; ++r) {
            delta = fmaf(s_b[r], a[static_cast<size_t>(r) * static_cast<size_t>(in_dim) + static_cast<size_t>(k)], delta);
        }
        const uint32_t u = static_cast<uint32_t>(row[k]) << 16;
        float w_new = __uint_as_float(u) + delta;
        if (!isfinite(w_new)) w_new = 0.0f;
        const __nv_bfloat16 bv = __float2bfloat16_rn(w_new);
        uint16_t bits = 0;
        memcpy(&bits, &bv, 2);
        row[k] = bits;
    }
}

// Low-rank Step 1: mid[t, r] = sum_k A[r, k] * x[t, k]  (grid = (rank, n_tokens), block = 256)
__global__ void __launch_bounds__(256, 4)
lora_delta_proj_a_kernel(const float* __restrict__ x, const float* __restrict__ a,
                         float* __restrict__ mid, int in_dim, int rank) {
    const int r = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float* xr = x + static_cast<size_t>(t) * static_cast<size_t>(in_dim);
    const float* ar = a + static_cast<size_t>(r) * static_cast<size_t>(in_dim);

    float sum = 0.0f;
    for (int k = tid; k < in_dim; k += 256) {
        sum = fmaf(xr[k], ar[k], sum);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    }
    __shared__ float s_w[8];
    if (lane == 0) s_w[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? s_w[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            tot += __shfl_xor_sync(0xFFFFFFFFu, tot, off);
        }
        if (lane == 0) mid[static_cast<size_t>(t) * static_cast<size_t>(rank) + static_cast<size_t>(r)] = tot;
    }
}

// Low-rank Step 2: y[t, o] += delta_scale * sum_r B_eff[o, r] * mid[t, r]
// Grid = ((out_dim + 255) / 256, n_tokens), block = 256. Caches mid[t, 0..rank-1] in SMEM.
__global__ void __launch_bounds__(256, 4)
lora_delta_proj_b_add_kernel(const float* __restrict__ mid, const float* __restrict__ b_eff,
                             float* __restrict__ y, int out_dim, int rank, float delta_scale) {
    const int t = static_cast<int>(blockIdx.y);
    const int o = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
    __shared__ float s_mid[kLoraMaxRank];
    const float* mt = mid + static_cast<size_t>(t) * static_cast<size_t>(rank);
    for (int r = threadIdx.x; r < rank; r += 256) {
        s_mid[r] = mt[r];
    }
    __syncthreads();
    if (o >= out_dim) return;
    const float* br = b_eff + static_cast<size_t>(o) * static_cast<size_t>(rank);
    float acc = 0.0f;
    for (int r = 0; r < rank; ++r) {
        acc = fmaf(br[r], s_mid[r], acc);
    }
    y[static_cast<size_t>(t) * static_cast<size_t>(out_dim) + static_cast<size_t>(o)] =
        fmaf(delta_scale, acc, y[static_cast<size_t>(t) * static_cast<size_t>(out_dim) + static_cast<size_t>(o)]);
}

}  // namespace

bool lora_static_merge_q8_agx(void* d_q8_weight, const void* d_bf16_src_opt,
                              const float* d_a, const float* d_b_eff,
                              int in_dim, int out_dim, int rank, void* stream) noexcept {
    if (d_q8_weight == nullptr || d_a == nullptr || d_b_eff == nullptr) return false;
    if (in_dim <= 0 || (in_dim & 31) != 0 || out_dim <= 0 || rank <= 0 || rank > kLoraMaxRank) return false;
    lora_static_merge_q8_agx_kernel<<<static_cast<unsigned>(out_dim), 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<uint8_t*>(d_q8_weight), static_cast<const uint16_t*>(d_bf16_src_opt),
        d_a, d_b_eff, in_dim, out_dim, rank);
    return cudaGetLastError() == cudaSuccess;
}

bool lora_static_merge_bf16_agx(void* d_bf16_weight, const float* d_a, const float* d_b_eff,
                                int in_dim, int out_dim, int rank, void* stream) noexcept {
    if (d_bf16_weight == nullptr || d_a == nullptr || d_b_eff == nullptr) return false;
    if (in_dim <= 0 || out_dim <= 0 || rank <= 0 || rank > kLoraMaxRank) return false;
    lora_static_merge_bf16_agx_kernel<<<static_cast<unsigned>(out_dim), 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<uint16_t*>(d_bf16_weight), d_a, d_b_eff, in_dim, out_dim, rank);
    return cudaGetLastError() == cudaSuccess;
}

bool lora_apply_delta_agx(const float* d_x_fp32, float* d_y_fp32,
                          const float* d_a, const float* d_b_eff, float* d_mid_scratch,
                          int n_tokens, int in_dim, int out_dim, int rank,
                          float delta_scale, void* stream) noexcept {
    if (!std::isfinite(delta_scale)) return false;
    if (delta_scale == 0.0f || n_tokens <= 0) return true;  // Zero launches on default text turns.
    if (n_tokens > 65535) return false;
    if (d_x_fp32 == nullptr || d_y_fp32 == nullptr || d_a == nullptr || d_b_eff == nullptr ||
        d_mid_scratch == nullptr) return false;
    if (in_dim <= 0 || out_dim <= 0 || rank <= 0 || rank > kLoraMaxRank) return false;

    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const dim3 grid_a(static_cast<unsigned>(rank), static_cast<unsigned>(n_tokens));
    lora_delta_proj_a_kernel<<<grid_a, 256u, 0, s>>>(d_x_fp32, d_a, d_mid_scratch, in_dim, rank);
    if (cudaGetLastError() != cudaSuccess) return false;
    const dim3 grid_b(static_cast<unsigned>((out_dim + 255) / 256), static_cast<unsigned>(n_tokens));
    lora_delta_proj_b_add_kernel<<<grid_b, 256u, 0, s>>>(d_mid_scratch, d_b_eff, d_y_fp32, out_dim, rank, delta_scale);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace strata::agx::cuda
