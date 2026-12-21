// Arithmetic adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d:
// src/models/qwen4exp.cpp and ggml-cuda/{reduce_rows.cuh,sumrows.cu,unary.cu}.
// MIT License
// Copyright (c) 2023-2026 The ggml authors
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "strata/kernels/native_ple_postops.hpp"
#include "strata/kernels/batch_meta.hpp"
#include "strata/kernels/tree_verify_kernels.hpp"
#include "strata/core/geometry.hpp"
#ifdef STRATA_Q4_OPT
#include "strata/core/q4_opt.hpp"
#endif
#include "strata/kernels/native_gr_norm.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/window_limits.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace strata::kernels {
namespace {
constexpr int N = strata::core::kCompiledGeometry.n_embd, H = strata::core::kCompiledGeometry.hc, D = N * H, HISTORY = 9;
static_assert(N == strata::core::kCompiledGeometry.n_embd && H == strata::core::kCompiledGeometry.hc, "native_ple_postops is compiled for core/geometry.hpp");
__device__ float warp_sum(float x) {
    for (int offset = 16; offset; offset >>= 1) x += __shfl_xor_sync(0xffffffffu, x, offset);
    return x;
}
__global__ void gate_kernel(const float* key, const float* query, float* gate, float scale) {
    // SUM_ROWS selects 512 threads for four rows on the target GPU. Preserve
    // its eight partial lanes and materialized MUL rounding (never a dot FMA).
    float sums[8] = {};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = threadIdx.x + j * 512;
        const float p = d < N ? __fmul_rn(key[blockIdx.x * N + d], query[blockIdx.x * N + d]) : 0.0f;
        sums[j] += p;
    }
    float sum = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) sum += sums[j];
    __shared__ float partials[32];
    sum = warp_sum(sum);
    const int lane = threadIdx.x % 32;
    if (!lane) partials[threadIdx.x / 32] = sum;
    __syncthreads();
    sum = lane < 16 ? partials[lane] : 0.0f;
    sum = warp_sum(sum);
    if (threadIdx.x == 0) {
        const float s = __fmaf_rn(scale, sum, 0.0f); // ggml SCALE's zero bias
        const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
        const float sign = float((s > 0.0f) - (s < 0.0f));
        gate[blockIdx.x] = 1.0f / (1.0f + expf(-__fmul_rn(sign, mag)));
    }
}
__global__ void broadcast_kernel(const float* value, const float* gate, float* gated) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < D) gated[i] = __fmul_rn(value[i % N], gate[i / N]);
}
__global__ void conv_residual_kernel(const float* history, const float* normalized,
                                    const uint16_t* weights, const float* hidden,
                                    const float* gated, float* conv, float* result) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D) return;
    float sum = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float x = k == 3 ? normalized[c] : history[c * HISTORY + 3 * k];
        const float w = __half2float(__ushort_as_half(weights[c * 4 + k]));
        const float term = __fmul_rn(x, w);
        sum = k == 0 ? term : __fadd_rn(sum, term);
    }
    const float activation = sum / (1.0f + expf(-sum));
    conv[c] = activation;
    // Exact hidden/result alias is safe: each thread owns one element.
    result[c] = __fadd_rn(hidden[c], __fadd_rn(gated[c], activation));
}

__global__ void conv_residual_meta_kernel(const BatchStepMeta* __restrict__ meta, float* const* __restrict__ slot_hists,
                                          int row_t, const float* __restrict__ normalized,
                                          const uint16_t* __restrict__ weights, const float* __restrict__ hidden,
                                          const float* __restrict__ gated, float* __restrict__ conv,
                                          float* __restrict__ result) {
    if (row_t >= meta->active_S) return;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D) return;
    const float* history = slot_hists[meta->row_slot[row_t]];
    float sum = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float x = k == 3 ? normalized[c] : history[c * HISTORY + 3 * k];
        const float w = __half2float(__ushort_as_half(weights[c * 4 + k]));
        const float term = __fmul_rn(x, w);
        sum = k == 0 ? term : __fadd_rn(sum, term);
    }
    const float activation = sum / (1.0f + expf(-sum));
    conv[c] = activation;
    result[c] = __fadd_rn(hidden[c], __fadd_rn(gated[c], activation));
}
// ---- the batch: T tokens, the same arithmetic per element as the kernels above
// weighted_rms_norm (native_gr_norm.cu) with the gamma row repeating every H rows (one token's H groups)
__device__ float norm_warp_sum(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) value += __shfl_xor_sync(0xffffffffu, value, offset, 32);
    return value;
}
__global__ void rms_rep_kernel(const float* __restrict__ input, const float* __restrict__ gamma,
                               float* __restrict__ output) {
    constexpr int BlockSize = 1024;             // native_gr_rms_norm_weighted's choice for 2560 columns
    const int tid = threadIdx.x;
    const size_t row_offset = size_t(blockIdx.x) * N;
    input += row_offset;
    output += row_offset;
    gamma += size_t(blockIdx.x % H) * N;
    float partial = 0.0f;
    for (int col = tid; col < N; col += BlockSize) {
        const float value = input[col];
        partial += value * value;
    }
    __shared__ float sums[32];
    partial = norm_warp_sum(partial);
    const int lane = tid % 32;
    if (lane == 0) sums[tid / 32] = partial;
    __syncthreads();
    partial = 0.0f;
    if (lane < BlockSize / 32) partial = sums[lane];
    partial = norm_warp_sum(partial);
    const float mean = partial / N;
    const float scale = rsqrtf(mean + NG_RMS_EPS);
    for (int col = tid; col < N; col += BlockSize) output[col] = scale * input[col] * gamma[col];
}
// rms_rep_kernel with the column count as a RUN-TIME divisor, as weighted_rms_norm<1024> (native_gr_rms_norm_weighted,
// the per-token path) divides: under --use_fast_math a division by the constant N may become a multiplication by its
// rounded reciprocal, which is not bitwise the run-time division.
__global__ void rms_rep_rt_kernel(const float* __restrict__ input, const float* __restrict__ gamma,
                                  float* __restrict__ output, int n_cols, float epsilon) {
    constexpr int BlockSize = 1024;
    const int tid = threadIdx.x;
    const size_t row_offset = size_t(blockIdx.x) * n_cols;
    input += row_offset;
    output += row_offset;
    gamma += size_t(blockIdx.x % H) * n_cols;
    float partial = 0.0f;
    for (int col = tid; col < n_cols; col += BlockSize) {
        const float value = input[col];
        partial += value * value;
    }
    __shared__ float sums[32];
    partial = norm_warp_sum(partial);
    const int lane = tid % 32;
    if (lane == 0) sums[tid / 32] = partial;
    __syncthreads();
    partial = 0.0f;
    if (lane < BlockSize / 32) partial = sums[lane];
    partial = norm_warp_sum(partial);
    const float mean = partial / n_cols;
    const float scale = rsqrtf(mean + epsilon);
    for (int col = tid; col < n_cols; col += BlockSize) output[col] = scale * input[col] * gamma[col];
}
__global__ void broadcast_batch_kernel(const float* value, const float* gate, float* gated, int T) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(T) * D) return;
    const size_t t = i / D, d = i % D;
    gated[i] = __fmul_rn(value[t * N + d % N], gate[t * H + d / N]);
}
// the dilated conv (taps 9, 6, 3 tokens back and this one) and the residual; a tap before the chunk reads the history
__global__ void conv_residual_batch_kernel(const float* history, const float* normalized, const uint16_t* weights,
                                           float* hidden, const float* gated, int T) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(T) * D) return;
    const int t = int(i / D), c = int(i % D);
    float sum = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int p = t - 9 + 3 * k;             // the token this tap reads (k == 3: this one)
        const float x = p >= 0 ? normalized[size_t(p) * D + c] : history[size_t(c) * HISTORY + (9 + p)];
        const float wk = __half2float(__ushort_as_half(weights[c * 4 + k]));
        const float term = __fmul_rn(x, wk);
        sum = k == 0 ? term : __fadd_rn(sum, term);
    }
    const float activation = sum / (1.0f + expf(-sum));
    hidden[i] = __fadd_rn(hidden[i], __fadd_rn(gated[i], activation));
}
// the history after the chunk: the last nine normalized rows (older ones from the history when T < 9)
__global__ void history_batch_kernel(float* history, const float* normalized, int T) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D) return;
    float h[HISTORY];
#pragma unroll
    for (int r = 0; r < HISTORY; ++r) {
        const int p = T - HISTORY + r;
        h[r] = p >= 0 ? normalized[size_t(p) * D + c] : history[size_t(c) * HISTORY + (T + r)];
    }
#pragma unroll
    for (int r = 0; r < HISTORY; ++r) history[size_t(c) * HISTORY + r] = h[r];
}

// history_batch_kernel that also writes the history after each of the T tokens (`snap`, T x 9 x 10240): pure copies,
// the values T history advances (ple_history_advance) leave
__global__ void history_batch_snap_kernel(float* history, const float* normalized, int T, float* snap) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D) return;
    float h0[HISTORY];
#pragma unroll
    for (int r = 0; r < HISTORY; ++r) h0[r] = history[size_t(c) * HISTORY + r];
    for (int t = 0; t < T; ++t) {
        float* out = snap + size_t(t) * HISTORY * D + size_t(c) * HISTORY;
#pragma unroll
        for (int r = 0; r < HISTORY; ++r) {
            const int p = r + t + 1 - HISTORY;      // after t + 1 advances row r holds token p, or an older row
            out[r] = p >= 0 ? normalized[size_t(p) * D + c] : h0[r + t + 1];
        }
    }
#pragma unroll
    for (int r = 0; r < HISTORY; ++r) {
        const int p = r + T - HISTORY;
        history[size_t(c) * HISTORY + r] = p >= 0 ? normalized[size_t(p) * D + c] : h0[r + T];
    }
}

constexpr int kPleTreeMaxT = 32;

__device__ __forceinline__ void ple_tree_anc_table(const int32_t* __restrict__ d_parent, int T,
                                                   int s_anc[kPleTreeMaxT][kPleTreeMaxT],
                                                   int s_depth[kPleTreeMaxT]) {
    __shared__ int s_par[kPleTreeMaxT];
    __shared__ int s_rev[kPleTreeMaxT];
    if (threadIdx.x == 0) {
        for (int u = 0; u < T; ++u) s_par[u] = d_parent[u];
        for (int u = 0; u < T; ++u) {
            int len = 0;
            int cur = u;
            while (cur >= 0 && len < kPleTreeMaxT) {
                s_rev[len++] = cur;
                cur = s_par[cur];
            }
            s_depth[u] = len - 1;
            for (int k = 0; k < len; ++k) s_anc[u][k] = s_rev[len - 1 - k];
        }
    }
    __syncthreads();
}

__global__ void conv_residual_tree_kernel(const float* __restrict__ history,
                                          const float* __restrict__ normalized,
                                          const uint16_t* __restrict__ weights,
                                          float* __restrict__ hidden,
                                          const float* __restrict__ gated, int T,
                                          const int32_t* __restrict__ d_parent) {
    __shared__ int s_anc[kPleTreeMaxT][kPleTreeMaxT];
    __shared__ int s_depth[kPleTreeMaxT];
    ple_tree_anc_table(d_parent, T, s_anc, s_depth);

    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(T) * D) return;
    const int u = int(i / D), c = int(i % D);
    const int depth = s_depth[u];
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int p = depth - HISTORY + 3 * k;
        const float x = (p >= 0) ? normalized[size_t(s_anc[u][p]) * D + c]
                                 : history[size_t(c) * HISTORY + (HISTORY + p)];
        const float wk = __half2float(__ushort_as_half(weights[c * 4 + k]));
        const float term = __fmul_rn(x, wk);
        sum = (k == 0) ? term : __fadd_rn(sum, term);
    }
    const float activation = sum / (1.0f + expf(-sum));
    hidden[i] = __fadd_rn(hidden[i], __fadd_rn(gated[i], activation));
}

__global__ void history_tree_snap_kernel(const float* __restrict__ history,
                                         const float* __restrict__ normalized, int T,
                                         const int32_t* __restrict__ d_parent,
                                         float* __restrict__ snap) {
    __shared__ int s_anc[kPleTreeMaxT][kPleTreeMaxT];
    __shared__ int s_depth[kPleTreeMaxT];
    ple_tree_anc_table(d_parent, T, s_anc, s_depth);

    const int c = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (c >= D) return;
    const float* h_c = history + size_t(c) * HISTORY;
    for (int u = 0; u < T; ++u) {
        const int depth = s_depth[u];
        float* out = snap + size_t(u) * HISTORY * D + size_t(c) * HISTORY;
#pragma unroll
        for (int r = 0; r < HISTORY; ++r) {
            const int p = r + depth + 1 - HISTORY;
            out[r] = (p >= 0) ? normalized[size_t(s_anc[u][p]) * D + c] : h_c[r + depth + 1];
        }
    }
}

struct PleSlotHistories { float* p[kWindowMaxT]; int group[kWindowMaxT]; };

#if !defined(__HIPCC__) && !defined(STRATA_EXPERIMENTAL_SM60) && defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 1))
#define STRATA_PLE_GRID_CONSTANT const __grid_constant__
#else
#define STRATA_PLE_GRID_CONSTANT const
#endif

// One thread owns one channel of a slot. Proposals of the same slot advance its history in row order;
// different slots and channels are independent. This also avoids a device-side pointer-array upload.
__global__ void postops_slots_kernel(STRATA_PLE_GRID_CONSTANT PleSlotHistories histories, const float* normalized, const uint16_t* weights,
                                     float* hidden, const float* gated, int T, int groups, float* snap) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(groups) * D) return;
    const int group = int(i / D), c = int(i % D);
    float* h = histories.p[group] + size_t(c) * HISTORY;
    const int first = groups == T ? group : 0;
    const int end = groups == T ? group + 1 : T;
    for (int t = first; t < end; ++t) {
        if (histories.group[t] != group) continue;
        const size_t row = size_t(t) * D + c;
        float sum = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float x = k == 3 ? normalized[row] : h[3 * k];
            const float w = __half2float(__ushort_as_half(weights[c * 4 + k]));
            const float term = __fmul_rn(x, w);
            sum = k == 0 ? term : __fadd_rn(sum, term);
        }
        const float activation = sum / (1.0f + expf(-sum));
        hidden[row] = __fadd_rn(hidden[row], __fadd_rn(gated[row], activation));
#pragma unroll
        for (int r = 0; r < HISTORY - 1; ++r) h[r] = h[r + 1];
        h[HISTORY - 1] = normalized[row];
        if (snap) {
            float* out = snap + size_t(t) * HISTORY * D + size_t(c) * HISTORY;
#pragma unroll
            for (int r = 0; r < HISTORY; ++r) out[r] = h[r];
        }
    }
}

struct Span { const void* p; size_t bytes; size_t alignment; };
bool overlaps(Span a, Span b) {
    const auto x = reinterpret_cast<uintptr_t>(a.p), y = reinterpret_cast<uintptr_t>(b.p);
    return x < y + b.bytes && y < x + a.bytes;
}
void validate(Span span) {
    const auto p = reinterpret_cast<uintptr_t>(span.p);
    if (!p || p % span.alignment || p > std::numeric_limits<uintptr_t>::max() - span.bytes)
        throw std::invalid_argument("native PLE postops require nonnull aligned bounded spans");
}
void launch_check() {
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(std::string("native PLE postops launch: ") + cudaGetErrorString(error));
}
} // namespace

void native_ple_postops(const float* projected_key, const float* hidden,
                        const float* value, const float* history,
                        const PleWeights& w, const NativePlePostopsBuffers& b, void* stream) {
    if (!stream) throw std::invalid_argument("native PLE postops require an explicit stream");
    const Span inputs[] = {{projected_key,D*4,4}, {hidden,D*4,4}, {value,N*4,4},
        {history,HISTORY*D*4,4}, {w.norm_key,D*4,4}, {w.norm_query,D*4,4},
        {w.norm_conv,D*4,4}, {w.conv1d_f16,4*D*2,2}};
    const Span outputs[] = {{b.key,D*4,4}, {b.query,D*4,4}, {b.gate,H*4,4},
        {b.gated,D*4,4}, {b.normalized,D*4,4}, {b.conv,D*4,4}, {b.result,D*4,4}};
    for (const auto& span : inputs) validate(span);
    for (const auto& span : outputs) validate(span);
    for (size_t i = 0; i < 7; ++i) {
        for (size_t j = 0; j < 8; ++j)
            if (!(i == 6 && j == 1 && b.result == hidden) && overlaps(outputs[i], inputs[j]))
                throw std::invalid_argument("native PLE postops output overlaps an input or weight");
        for (size_t j = i + 1; j < 7; ++j)
            if (!(i == 1 && j == 4 && b.query == b.normalized) && overlaps(outputs[i], outputs[j]))
                throw std::invalid_argument("native PLE postops writable spans overlap");
    }
    native_gr_rms_norm_weighted(projected_key,w.norm_key,b.key,N,H,NG_RMS_EPS,stream);
    native_gr_rms_norm_weighted(hidden,w.norm_query,b.query,N,H,NG_RMS_EPS,stream);
    auto st = static_cast<cudaStream_t>(stream);
    gate_kernel<<<H,512,0,st>>>(b.key,b.query,b.gate,1.0f / std::sqrt(float(N)));
    broadcast_kernel<<<D/256,256,0,st>>>(value,b.gate,b.gated);
    launch_check();
    native_gr_rms_norm_weighted(b.gated,w.norm_conv,b.normalized,N,H,NG_RMS_EPS,stream);
    conv_residual_kernel<<<D/256,256,0,st>>>(history,b.normalized,w.conv1d_f16,hidden,b.gated,b.conv,b.result);
    launch_check();
}

void native_ple_postops_meta(const float* projected_key, const float* hidden, const float* value,
                             int row_t, const BatchStepMeta* meta, float* const* slot_hists,
                             const PleWeights& w, const NativePlePostopsBuffers& b, void* stream) {
    if (!stream || !meta || !slot_hists) throw std::invalid_argument("native PLE postops meta: null stream or meta");
    native_gr_rms_norm_weighted(projected_key, w.norm_key, b.key, N, H, NG_RMS_EPS, stream);
    native_gr_rms_norm_weighted(hidden, w.norm_query, b.query, N, H, NG_RMS_EPS, stream);
    auto st = static_cast<cudaStream_t>(stream);
    gate_kernel<<<H, 512, 0, st>>>(b.key, b.query, b.gate, 1.0f / std::sqrt(float(N)));
    broadcast_kernel<<<D / 256, 256, 0, st>>>(value, b.gate, b.gated);
    launch_check();
    native_gr_rms_norm_weighted(b.gated, w.norm_conv, b.normalized, N, H, NG_RMS_EPS, stream);
    conv_residual_meta_kernel<<<D / 256, 256, 0, st>>>(meta, slot_hists, row_t, b.normalized, w.conv1d_f16,
                                                       hidden, b.gated, b.conv, b.result);
    launch_check();
}

void native_ple_postops_batch(float* key, float* hidden, const float* value, float* history, const PleWeights& w,
                              float* query_norm, float* gated, float* gate, int T, void* stream) {
    if (!stream || T <= 0 || !key || !hidden || !value || !history || !query_norm || !gated || !gate)
        throw std::invalid_argument("native PLE postops batch: null input or empty batch");
    auto st = static_cast<cudaStream_t>(stream);
    const unsigned rows = unsigned(T) * H;
    const unsigned blocks = unsigned((size_t(T) * D + 255) / 256);
    rms_rep_kernel<<<rows, 1024, 0, st>>>(key, w.norm_key, key);
    rms_rep_kernel<<<rows, 1024, 0, st>>>(hidden, w.norm_query, query_norm);
    gate_kernel<<<rows, 512, 0, st>>>(key, query_norm, gate, 1.0f / std::sqrt(float(N)));
    broadcast_batch_kernel<<<blocks, 256, 0, st>>>(value, gate, gated, T);
    rms_rep_kernel<<<rows, 1024, 0, st>>>(gated, w.norm_conv, query_norm);
    conv_residual_batch_kernel<<<blocks, 256, 0, st>>>(history, query_norm, w.conv1d_f16, hidden, gated, T);
    history_batch_kernel<<<D / 256, 256, 0, st>>>(history, query_norm, T);
    launch_check();
}

void native_ple_postops_batch_snap(float* key, float* hidden, const float* value, float* history, const PleWeights& w,
                                   float* query_norm, float* gated, float* gate, int T, float* snap, void* stream) {
    if (!stream || T <= 0 || !key || !hidden || !value || !history || !query_norm || !gated || !gate || !snap)
        throw std::invalid_argument("native PLE postops batch (snapshots): null input or empty batch");
    auto st = static_cast<cudaStream_t>(stream);
    const unsigned rows = unsigned(T) * H;
    const unsigned blocks = unsigned((size_t(T) * D + 255) / 256);
    rms_rep_rt_kernel<<<rows, 1024, 0, st>>>(key, w.norm_key, key, N, NG_RMS_EPS);
    rms_rep_rt_kernel<<<rows, 1024, 0, st>>>(hidden, w.norm_query, query_norm, N, NG_RMS_EPS);
    gate_kernel<<<rows, 512, 0, st>>>(key, query_norm, gate, 1.0f / std::sqrt(float(N)));
    broadcast_batch_kernel<<<blocks, 256, 0, st>>>(value, gate, gated, T);
    rms_rep_rt_kernel<<<rows, 1024, 0, st>>>(gated, w.norm_conv, query_norm, N, NG_RMS_EPS);
    conv_residual_batch_kernel<<<blocks, 256, 0, st>>>(history, query_norm, w.conv1d_f16, hidden, gated, T);
    history_batch_snap_kernel<<<D / 256, 256, 0, st>>>(history, query_norm, T, snap);
    launch_check();
}

void native_ple_postops_tree_snap(float* key, float* hidden, const float* value,
                                  const float* history, const PleWeights& w,
                                  float* query_norm, float* gated, float* gate,
                                  int T, const int32_t* d_parent, float* snap, void* stream) {
    if (!stream || T <= 0 || T > kPleTreeMaxT || !key || !hidden || !value || !history ||
        !query_norm || !gated || !gate || !d_parent || !snap) {
        throw std::invalid_argument("native PLE postops tree (snapshots): invalid arguments");
    }
    auto st = static_cast<cudaStream_t>(stream);
    const unsigned rows = unsigned(T) * H;
    const unsigned blocks = unsigned((size_t(T) * D + 255) / 256);
    rms_rep_rt_kernel<<<rows, 1024, 0, st>>>(key, w.norm_key, key, N, NG_RMS_EPS);
    rms_rep_rt_kernel<<<rows, 1024, 0, st>>>(hidden, w.norm_query, query_norm, N, NG_RMS_EPS);
    gate_kernel<<<rows, 512, 0, st>>>(key, query_norm, gate, 1.0f / std::sqrt(float(N)));
    broadcast_batch_kernel<<<blocks, 256, 0, st>>>(value, gate, gated, T);
    rms_rep_rt_kernel<<<rows, 1024, 0, st>>>(gated, w.norm_conv, query_norm, N, NG_RMS_EPS);
    conv_residual_tree_kernel<<<blocks, 256, 0, st>>>(history, query_norm, w.conv1d_f16, hidden, gated, T, d_parent);
    history_tree_snap_kernel<<<unsigned((D + 255) / 256), 256, 0, st>>>(history, query_norm, T, d_parent, snap);
    launch_check();
}

void native_ple_postops_slot_batch(float* key, float* hidden, const float* value, float* const* histories,
                                   const PleWeights& w, float* query_norm, float* gated, float* gate, int T,
                                   float* snap, void* stream) {
    if (!stream || T <= 0 || T > kWindowMaxT || !key || !hidden || !value || !histories || !query_norm || !gated || !gate)
        throw std::invalid_argument("native PLE slot batch: null input or invalid batch");
    PleSlotHistories hs{};
    int groups = 0;
    for (int t = 0; t < T; ++t) {
        if (!histories[t]) throw std::invalid_argument("native PLE slot batch: null history");
        int group = 0;
        while (group < groups && hs.p[group] != histories[t]) ++group;
        if (group == groups) hs.p[groups++] = histories[t];
        hs.group[t] = group;
    }
    auto st = static_cast<cudaStream_t>(stream);
    const unsigned rows = unsigned(T) * H;
    const unsigned blocks = unsigned((size_t(T) * D + 255) / 256);
    rms_rep_rt_kernel<<<rows, 1024, 0, st>>>(key, w.norm_key, key, N, NG_RMS_EPS);
    rms_rep_rt_kernel<<<rows, 1024, 0, st>>>(hidden, w.norm_query, query_norm, N, NG_RMS_EPS);
    gate_kernel<<<rows, 512, 0, st>>>(key, query_norm, gate, 1.0f / std::sqrt(float(N)));
    broadcast_batch_kernel<<<blocks, 256, 0, st>>>(value, gate, gated, T);
    rms_rep_rt_kernel<<<rows, 1024, 0, st>>>(gated, w.norm_conv, query_norm, N, NG_RMS_EPS);
    const unsigned slot_blocks = unsigned((size_t(groups) * D + 255) / 256);
    postops_slots_kernel<<<slot_blocks, 256, 0, st>>>(hs, query_norm, w.conv1d_f16, hidden, gated, T, groups, snap);
    launch_check();
}

#ifdef STRATA_Q4_OPT
namespace {
// Single-node batched Stage-0 PLE postops + history advance + optional snapshot for collapsed-meta
// verify windows (T = 1..16 -> 1 CUDA graph node instead of 8*T sequential nodes).
// Launches H (=4) CTAs x 1024 threads; each CTA owns one HC stream across all n_rows in strict row
// order, preserving 0-ULP bitwise identity with native_gr_rms_norm_weighted + gate_kernel +
// broadcast_kernel + conv_residual_meta_kernel + history_advance_meta_kernel + hist_snap_meta_kernel
// even when multiple rows in a step map to the same slot.
__global__ void __launch_bounds__(1024, 1) ple_postops_meta_batch_kernel(
    const float* __restrict__ projected_key,
    float* __restrict__ hidden,
    const float* __restrict__ value,
    int row_t0,
    int n_rows,
    const BatchStepMeta* __restrict__ meta,
    float* const* __restrict__ slot_hists,
    const float* __restrict__ w_norm_key,
    const float* __restrict__ w_norm_query,
    const float* __restrict__ w_norm_conv,
    const uint16_t* __restrict__ w_conv1d_f16,
    float* __restrict__ hist_snap,
    long long hs,
    int n_cols,
    float epsilon,
    float gate_scale) {
    static_assert(N >= 1024 && N <= 4096, "ple_postops_meta_batch_kernel requires 1024 <= N <= 4096");
    const int h = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ float s_sums[32];
    __shared__ float s_prod[N];
    __shared__ float s_gate;

    const float* gn_k = w_norm_key + (size_t) h * N;
    const float* gn_q = w_norm_query + (size_t) h * N;
    const float* gn_c = w_norm_conv + (size_t) h * N;
    const int active_s = meta->active_S;

    for (int ti = 0; ti < n_rows; ++ti) {
        const int row_t = row_t0 + ti;
        if (row_t >= active_s) break;

        const int slot = meta->row_slot[row_t];
        float* slot_hist = slot_hists[slot];
        const float* pk = projected_key + (size_t) ti * D + (size_t) h * N;
        float* hd = hidden + (size_t) ti * D + (size_t) h * N;
        const float* val = value + (size_t) ti * N;

        // 1. Key weighted RMS norm (exact weighted_rms_norm<1024> order) -> s_prod[col]
        float partial = 0.0f;
        for (int col = tid; col < n_cols; col += 1024) {
            const float v = pk[col];
            partial += v * v;
        }
        partial = norm_warp_sum(partial);
        if (lane == 0) s_sums[warp] = partial;
        __syncthreads();
        partial = (lane < 32) ? s_sums[lane] : 0.0f;
        partial = norm_warp_sum(partial);
        const float scale_k = rsqrtf(partial / n_cols + epsilon);
        for (int col = tid; col < n_cols; col += 1024) {
            s_prod[col] = scale_k * pk[col] * gn_k[col];
        }
        __syncthreads();

        // 2. Query (hidden) weighted RMS norm -> materialized __fmul_rn(key, query) in s_prod[col]
        partial = 0.0f;
        for (int col = tid; col < n_cols; col += 1024) {
            const float v = hd[col];
            partial += v * v;
        }
        partial = norm_warp_sum(partial);
        if (lane == 0) s_sums[warp] = partial;
        __syncthreads();
        partial = (lane < 32) ? s_sums[lane] : 0.0f;
        partial = norm_warp_sum(partial);
        const float scale_q = rsqrtf(partial / n_cols + epsilon);
        for (int col = tid; col < n_cols; col += 1024) {
            const float qn = scale_q * hd[col] * gn_q[col];
            s_prod[col] = __fmul_rn(s_prod[col], qn);
        }
        __syncthreads();

        // 3. Gate reduction (exact 512-thread gate_kernel sums[8] reduction order)
        if (tid < 512) {
            float sums[8] = {};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int d = tid + j * 512;
                const float p = (d < N) ? s_prod[d] : 0.0f;
                sums[j] += p;
            }
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) sum += sums[j];
            sum = warp_sum(sum);
            if (lane == 0) s_sums[warp] = sum;
        }
        __syncthreads();
        if (tid < 32) {
            float sum = (lane < 16) ? s_sums[lane] : 0.0f;
            sum = warp_sum(sum);
            if (tid == 0) {
                const float s = __fmaf_rn(gate_scale, sum, 0.0f);
                const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
                const float sign = float((s > 0.0f) - (s < 0.0f));
                s_gate = 1.0f / (1.0f + expf(-__fmul_rn(sign, mag)));
            }
        }
        __syncthreads();
        const float gate_v = s_gate;

        // 4. Broadcast value * gate + conv-input weighted RMS norm
        partial = 0.0f;
        for (int col = tid; col < n_cols; col += 1024) {
            const float gv = __fmul_rn(val[col], gate_v);
            partial += gv * gv;
        }
        partial = norm_warp_sum(partial);
        if (lane == 0) s_sums[warp] = partial;
        __syncthreads();
        partial = (lane < 32) ? s_sums[lane] : 0.0f;
        partial = norm_warp_sum(partial);
        const float scale_c = rsqrtf(partial / n_cols + epsilon);

        // 5. Dilated causal conv + SiLU + residual + in-place history shift + optional snapshot
        for (int col = tid; col < n_cols; col += 1024) {
            const int c = h * N + col;
            const float gv = __fmul_rn(val[col], gate_v);
            const float norm_v = scale_c * gv * gn_c[col];
            float* hcol = slot_hist + (size_t) c * HISTORY;
            const uint16_t* cw = w_conv1d_f16 + (size_t) c * 4;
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
            if (hist_snap != nullptr) {
                float* dst = hist_snap + (size_t) row_t * (size_t) hs + (size_t) c * HISTORY;
#pragma unroll
                for (int r = 0; r < HISTORY - 1; ++r) {
                    const float hv = hcol[r + 1];
                    hcol[r] = hv;
                    dst[r] = hv;
                }
                hcol[HISTORY - 1] = norm_v;
                dst[HISTORY - 1] = norm_v;
            } else {
#pragma unroll
                for (int r = 0; r < HISTORY - 1; ++r) hcol[r] = hcol[r + 1];
                hcol[HISTORY - 1] = norm_v;
            }
        }
        if (ti + 1 < n_rows) __syncthreads();
    }
}

#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL)
// STRATA_QWEN4_PLE_POSTOPS_FAST=1: H x max_runs parallel CTAs (24 active CTAs at BG=4 / 6 runs,
// up to 48 at 12 runs) with bank-conflict-free coalesced SMEM staging for HISTORY=9 shifts and
// register-resident history across each slot's contiguous run, preserving 0-ULP bitwise identity
// with ple_postops_meta_batch_kernel (including exact fallback when meta->n_runs <= 0).
__global__ void __launch_bounds__(1024, 1) ple_postops_meta_batch_fast_kernel(
    const float* __restrict__ projected_key,
    float* __restrict__ hidden,
    const float* __restrict__ value,
    int row_t0,
    int n_rows,
    const BatchStepMeta* __restrict__ meta,
    float* const* __restrict__ slot_hists,
    const float* __restrict__ w_norm_key,
    const float* __restrict__ w_norm_query,
    const float* __restrict__ w_norm_conv,
    const uint16_t* __restrict__ w_conv1d_f16,
    float* __restrict__ hist_snap,
    long long hs,
    int n_cols,
    float epsilon,
    float gate_scale) {
    static_assert(N >= 1024 && N <= 4096, "ple_postops_meta_batch_fast_kernel requires 1024 <= N <= 4096");
    const int h = (int) blockIdx.x;
    const int ri = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int active_s = meta->active_S;
    const int n_runs = meta->n_runs;

    int lo = 0;
    int hi = 0;
    bool seq_fallback = false;
    if (n_runs > 0) {
        if (ri >= n_runs) return;
        const int r_first = meta->run_first[ri];
        const int r_end_raw = r_first + meta->run_ntok[ri];
        const int r_end = r_end_raw < active_s ? r_end_raw : active_s;
        lo = r_first > row_t0 ? r_first : row_t0;
        hi = r_end < (row_t0 + n_rows) ? r_end : (row_t0 + n_rows);
        if (lo >= hi) return;
    } else {
        if (ri > 0) return;
        lo = row_t0;
        hi = (row_t0 + n_rows) < active_s ? (row_t0 + n_rows) : active_s;
        if (lo >= hi) return;
        seq_fallback = true;
    }

    __shared__ float s_sums[32];
    __shared__ float s_prod[N];
    __shared__ float s_gate;
    constexpr int kHistTileElems = (N == 2048) ? (1024 * HISTORY) : 1;
    __shared__ float s_hist_tile[kHistTileElems];

    const float* gn_k = w_norm_key + (size_t) h * N;
    const float* gn_q = w_norm_query + (size_t) h * N;
    const float* gn_c = w_norm_conv + (size_t) h * N;

    if constexpr (N == 2048) {
    if (!seq_fallback && n_cols == 2048) {
        const int slot = meta->run_slot[ri];
        float* const slot_hist = slot_hists[slot];
        float* const hist_h0 = slot_hist + (size_t) h * (size_t) N * (size_t) HISTORY;
        float* const hist_h1 = hist_h0 + (size_t) 1024 * (size_t) HISTORY;

        // 100% coalesced load of [0..1023] x 9 and [1024..2047] x 9 into register-resident scalars.
        // Bank = (tid * 9 + r) % 32 -> gcd(9, 32) == 1 -> zero SMEM bank conflicts.
#pragma unroll
        for (int p = 0; p < HISTORY; ++p) {
            const int idx = p * 1024 + tid;
            s_hist_tile[idx] = hist_h0[idx];
        }
        __syncthreads();
        float h0_0 = s_hist_tile[tid * HISTORY + 0];
        float h0_1 = s_hist_tile[tid * HISTORY + 1];
        float h0_2 = s_hist_tile[tid * HISTORY + 2];
        float h0_3 = s_hist_tile[tid * HISTORY + 3];
        float h0_4 = s_hist_tile[tid * HISTORY + 4];
        float h0_5 = s_hist_tile[tid * HISTORY + 5];
        float h0_6 = s_hist_tile[tid * HISTORY + 6];
        float h0_7 = s_hist_tile[tid * HISTORY + 7];
        float h0_8 = s_hist_tile[tid * HISTORY + 8];
        __syncthreads();

#pragma unroll
        for (int p = 0; p < HISTORY; ++p) {
            const int idx = p * 1024 + tid;
            s_hist_tile[idx] = hist_h1[idx];
        }
        __syncthreads();
        float h1_0 = s_hist_tile[tid * HISTORY + 0];
        float h1_1 = s_hist_tile[tid * HISTORY + 1];
        float h1_2 = s_hist_tile[tid * HISTORY + 2];
        float h1_3 = s_hist_tile[tid * HISTORY + 3];
        float h1_4 = s_hist_tile[tid * HISTORY + 4];
        float h1_5 = s_hist_tile[tid * HISTORY + 5];
        float h1_6 = s_hist_tile[tid * HISTORY + 6];
        float h1_7 = s_hist_tile[tid * HISTORY + 7];
        float h1_8 = s_hist_tile[tid * HISTORY + 8];
        __syncthreads();

        for (int row_t = lo; row_t < hi; ++row_t) {
            const int ti = row_t - row_t0;
            const float* pk = projected_key + (size_t) ti * D + (size_t) h * N;
            float* hd = hidden + (size_t) ti * D + (size_t) h * N;
            const float* val = value + (size_t) ti * N;

            // 1. Key weighted RMS norm (exact weighted_rms_norm<1024> order)
            const float pk0 = pk[tid];
            const float pk1 = pk[tid + 1024];
            float partial = 0.0f;
            partial += pk0 * pk0;
            partial += pk1 * pk1;
            partial = norm_warp_sum(partial);
            if (lane == 0) s_sums[warp] = partial;
            __syncthreads();
            partial = (lane < 32) ? s_sums[lane] : 0.0f;
            partial = norm_warp_sum(partial);
            const float scale_k = rsqrtf(partial / 2048 + epsilon);
            s_prod[tid] = scale_k * pk0 * gn_k[tid];
            s_prod[tid + 1024] = scale_k * pk1 * gn_k[tid + 1024];
            __syncthreads();

            // 2. Query (hidden) weighted RMS norm -> materialized __fmul_rn(key, query)
            const float hd0 = hd[tid];
            const float hd1 = hd[tid + 1024];
            partial = 0.0f;
            partial += hd0 * hd0;
            partial += hd1 * hd1;
            partial = norm_warp_sum(partial);
            if (lane == 0) s_sums[warp] = partial;
            __syncthreads();
            partial = (lane < 32) ? s_sums[lane] : 0.0f;
            partial = norm_warp_sum(partial);
            const float scale_q = rsqrtf(partial / 2048 + epsilon);
            s_prod[tid] = __fmul_rn(s_prod[tid], scale_q * hd0 * gn_q[tid]);
            s_prod[tid + 1024] = __fmul_rn(s_prod[tid + 1024], scale_q * hd1 * gn_q[tid + 1024]);
            __syncthreads();

            // 3. Gate reduction (exact 512-thread gate_kernel sums[8] reduction order)
            if (tid < 512) {
                float sums[8] = {};
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int d = tid + j * 512;
                    const float p = (d < N) ? s_prod[d] : 0.0f;
                    sums[j] += p;
                }
                float sum = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) sum += sums[j];
                sum = warp_sum(sum);
                if (lane == 0) s_sums[warp] = sum;
            }
            __syncthreads();
            if (tid < 32) {
                float sum = (lane < 16) ? s_sums[lane] : 0.0f;
                sum = warp_sum(sum);
                if (tid == 0) {
                    const float s = __fmaf_rn(gate_scale, sum, 0.0f);
                    const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
                    const float sign = float((s > 0.0f) - (s < 0.0f));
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
            partial = norm_warp_sum(partial);
            if (lane == 0) s_sums[warp] = partial;
            __syncthreads();
            partial = (lane < 32) ? s_sums[lane] : 0.0f;
            partial = norm_warp_sum(partial);
            const float scale_c = rsqrtf(partial / 2048 + epsilon);

            // 5a. Col 0 = tid: dilated causal conv + SiLU + residual + register history shift
            {
                const int c0 = h * N + tid;
                const float norm_v0 = scale_c * gv0 * gn_c[tid];
                const uint2 cw0 = *reinterpret_cast<const uint2*>(w_conv1d_f16 + (size_t) c0 * 4);
                float sum0 = __fmul_rn(h0_0, __half2float(__ushort_as_half((uint16_t) (cw0.x & 0xFFFFu))));
                sum0 = __fadd_rn(sum0, __fmul_rn(h0_3, __half2float(__ushort_as_half((uint16_t) (cw0.x >> 16)))));
                sum0 = __fadd_rn(sum0, __fmul_rn(h0_6, __half2float(__ushort_as_half((uint16_t) (cw0.y & 0xFFFFu)))));
                sum0 = __fadd_rn(sum0, __fmul_rn(norm_v0, __half2float(__ushort_as_half((uint16_t) (cw0.y >> 16)))));
                const float act0 = sum0 / (1.0f + expf(-sum0));
                hd[tid] = __fadd_rn(hd0, __fadd_rn(gv0, act0));
                h0_0 = h0_1; h0_1 = h0_2; h0_2 = h0_3; h0_3 = h0_4;
                h0_4 = h0_5; h0_5 = h0_6; h0_6 = h0_7; h0_7 = h0_8;
                h0_8 = norm_v0;
            }
            // 5b. Col 1 = tid + 1024: dilated causal conv + SiLU + residual + register history shift
            {
                const int c1 = h * N + tid + 1024;
                const float norm_v1 = scale_c * gv1 * gn_c[tid + 1024];
                const uint2 cw1 = *reinterpret_cast<const uint2*>(w_conv1d_f16 + (size_t) c1 * 4);
                float sum1 = __fmul_rn(h1_0, __half2float(__ushort_as_half((uint16_t) (cw1.x & 0xFFFFu))));
                sum1 = __fadd_rn(sum1, __fmul_rn(h1_3, __half2float(__ushort_as_half((uint16_t) (cw1.x >> 16)))));
                sum1 = __fadd_rn(sum1, __fmul_rn(h1_6, __half2float(__ushort_as_half((uint16_t) (cw1.y & 0xFFFFu)))));
                sum1 = __fadd_rn(sum1, __fmul_rn(norm_v1, __half2float(__ushort_as_half((uint16_t) (cw1.y >> 16)))));
                const float act1 = sum1 / (1.0f + expf(-sum1));
                hd[tid + 1024] = __fadd_rn(hd1, __fadd_rn(gv1, act1));
                h1_0 = h1_1; h1_1 = h1_2; h1_2 = h1_3; h1_3 = h1_4;
                h1_4 = h1_5; h1_5 = h1_6; h1_6 = h1_7; h1_7 = h1_8;
                h1_8 = norm_v1;
            }

            const bool is_last = (row_t + 1 == hi);
            if (hist_snap != nullptr || is_last) {
                float* dst0 = hist_snap != nullptr
                    ? (hist_snap + (size_t) row_t * (size_t) hs + (size_t) h * (size_t) N * (size_t) HISTORY)
                    : nullptr;
                float* dst1 = dst0 != nullptr ? (dst0 + (size_t) 1024 * (size_t) HISTORY) : nullptr;

                s_hist_tile[tid * HISTORY + 0] = h0_0;
                s_hist_tile[tid * HISTORY + 1] = h0_1;
                s_hist_tile[tid * HISTORY + 2] = h0_2;
                s_hist_tile[tid * HISTORY + 3] = h0_3;
                s_hist_tile[tid * HISTORY + 4] = h0_4;
                s_hist_tile[tid * HISTORY + 5] = h0_5;
                s_hist_tile[tid * HISTORY + 6] = h0_6;
                s_hist_tile[tid * HISTORY + 7] = h0_7;
                s_hist_tile[tid * HISTORY + 8] = h0_8;
                __syncthreads();
#pragma unroll
                for (int p = 0; p < HISTORY; ++p) {
                    const int idx = p * 1024 + tid;
                    const float hv = s_hist_tile[idx];
                    if (is_last) hist_h0[idx] = hv;
                    if (dst0 != nullptr) dst0[idx] = hv;
                }
                __syncthreads();

                s_hist_tile[tid * HISTORY + 0] = h1_0;
                s_hist_tile[tid * HISTORY + 1] = h1_1;
                s_hist_tile[tid * HISTORY + 2] = h1_2;
                s_hist_tile[tid * HISTORY + 3] = h1_3;
                s_hist_tile[tid * HISTORY + 4] = h1_4;
                s_hist_tile[tid * HISTORY + 5] = h1_5;
                s_hist_tile[tid * HISTORY + 6] = h1_6;
                s_hist_tile[tid * HISTORY + 7] = h1_7;
                s_hist_tile[tid * HISTORY + 8] = h1_8;
                __syncthreads();
#pragma unroll
                for (int p = 0; p < HISTORY; ++p) {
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

    // General geometry or meta->n_runs == 0 fallback (exact 0-ULP semantics).
    for (int row_t = lo; row_t < hi; ++row_t) {
        const int ti = row_t - row_t0;
        const int slot = seq_fallback ? meta->row_slot[row_t] : meta->run_slot[ri];
        float* slot_hist = slot_hists[slot];
        const float* pk = projected_key + (size_t) ti * D + (size_t) h * N;
        float* hd = hidden + (size_t) ti * D + (size_t) h * N;
        const float* val = value + (size_t) ti * N;

        float partial = 0.0f;
        for (int col = tid; col < n_cols; col += 1024) {
            const float v = pk[col];
            partial += v * v;
        }
        partial = norm_warp_sum(partial);
        if (lane == 0) s_sums[warp] = partial;
        __syncthreads();
        partial = (lane < 32) ? s_sums[lane] : 0.0f;
        partial = norm_warp_sum(partial);
        const float scale_k = rsqrtf(partial / n_cols + epsilon);
        for (int col = tid; col < n_cols; col += 1024) {
            s_prod[col] = scale_k * pk[col] * gn_k[col];
        }
        __syncthreads();

        partial = 0.0f;
        for (int col = tid; col < n_cols; col += 1024) {
            const float v = hd[col];
            partial += v * v;
        }
        partial = norm_warp_sum(partial);
        if (lane == 0) s_sums[warp] = partial;
        __syncthreads();
        partial = (lane < 32) ? s_sums[lane] : 0.0f;
        partial = norm_warp_sum(partial);
        const float scale_q = rsqrtf(partial / n_cols + epsilon);
        for (int col = tid; col < n_cols; col += 1024) {
            const float qn = scale_q * hd[col] * gn_q[col];
            s_prod[col] = __fmul_rn(s_prod[col], qn);
        }
        __syncthreads();

        if (tid < 512) {
            float sums[8] = {};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int d = tid + j * 512;
                const float p = (d < N) ? s_prod[d] : 0.0f;
                sums[j] += p;
            }
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) sum += sums[j];
            sum = warp_sum(sum);
            if (lane == 0) s_sums[warp] = sum;
        }
        __syncthreads();
        if (tid < 32) {
            float sum = (lane < 16) ? s_sums[lane] : 0.0f;
            sum = warp_sum(sum);
            if (tid == 0) {
                const float s = __fmaf_rn(gate_scale, sum, 0.0f);
                const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
                const float sign = float((s > 0.0f) - (s < 0.0f));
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
        partial = norm_warp_sum(partial);
        if (lane == 0) s_sums[warp] = partial;
        __syncthreads();
        partial = (lane < 32) ? s_sums[lane] : 0.0f;
        partial = norm_warp_sum(partial);
        const float scale_c = rsqrtf(partial / n_cols + epsilon);

        for (int col = tid; col < n_cols; col += 1024) {
            const int c = h * N + col;
            const float gv = __fmul_rn(val[col], gate_v);
            const float norm_v = scale_c * gv * gn_c[col];
            float* hcol = slot_hist + (size_t) c * HISTORY;
            const uint16_t* cw = w_conv1d_f16 + (size_t) c * 4;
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
            if (hist_snap != nullptr) {
                float* dst = hist_snap + (size_t) row_t * (size_t) hs + (size_t) c * HISTORY;
#pragma unroll
                for (int r = 0; r < HISTORY - 1; ++r) {
                    const float hv = hcol[r + 1];
                    hcol[r] = hv;
                    dst[r] = hv;
                }
                hcol[HISTORY - 1] = norm_v;
                dst[HISTORY - 1] = norm_v;
            } else {
#pragma unroll
                for (int r = 0; r < HISTORY - 1; ++r) hcol[r] = hcol[r + 1];
                hcol[HISTORY - 1] = norm_v;
            }
        }
        if (row_t + 1 < hi) __syncthreads();
    }
}
#endif
} // namespace

void native_ple_postops_meta_batch(const float* projected_key, float* hidden, const float* value,
                                   int row_t0, int n_rows, const BatchStepMeta* meta,
                                   float* const* slot_hists, const PleWeights& w,
                                   float* hist_snap, int64_t hs, void* stream) {
    if (!stream || n_rows <= 0 || row_t0 < 0 || !projected_key || !hidden || !value || !meta || !slot_hists ||
        !w.norm_key || !w.norm_query || !w.norm_conv || !w.conv1d_f16)
        throw std::invalid_argument("native PLE postops meta batch: null input or invalid range");
    if (hist_snap != nullptr && hs != (int64_t) HISTORY * D)
        throw std::invalid_argument("native PLE postops meta batch: hist_snap stride mismatch");
    auto st = static_cast<cudaStream_t>(stream);
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL)
    if (strata::core::qwen4_ple_postops_fast_enabled()) {
        const int max_runs = (row_t0 == 0 && n_rows < kBatchMaxRuns) ? n_rows : kBatchMaxRuns;
        const dim3 grid(unsigned(H), unsigned(max_runs), 1u);
        ple_postops_meta_batch_fast_kernel<<<grid, 1024, 0, st>>>(
            projected_key, hidden, value, row_t0, n_rows, meta, slot_hists,
            w.norm_key, w.norm_query, w.norm_conv, w.conv1d_f16,
            hist_snap, (long long) hs, N, NG_RMS_EPS, 1.0f / std::sqrt(float(N)));
        launch_check();
        return;
    }
#endif
    ple_postops_meta_batch_kernel<<<unsigned(H), 1024, 0, st>>>(
        projected_key, hidden, value, row_t0, n_rows, meta, slot_hists,
        w.norm_key, w.norm_query, w.norm_conv, w.conv1d_f16,
        hist_snap, (long long) hs, N, NG_RMS_EPS, 1.0f / std::sqrt(float(N)));
    launch_check();
}
#endif
} // namespace strata::kernels
