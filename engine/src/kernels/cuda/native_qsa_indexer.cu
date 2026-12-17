// Adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d:
// src/models/qwen4exp.cpp; ggml/src/ggml-cuda/{set-rows.cu,norm.cu,rope.cu}.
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

#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/batch_meta.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/qsa_batch_check.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp16.h>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace strata::kernels {
namespace {
std::atomic<bool> enabled{false};
constexpr int D = 128, R = 4, ROT = 64, THREADS = 256;
static_assert(D == strata::core::kCompiledGeometry.idx_key_dim && R == strata::core::kCompiledGeometry.idx_block && ROT == strata::core::kCompiledGeometry.n_rot,
              "native_qsa_indexer is compiled for core/geometry.hpp");
__device__ float warp_sum(float x) {
#pragma unroll
    for (int offset = 16; offset; offset >>= 1)
        x += __shfl_xor_sync(0xffffffffu, x, offset);
    return x;
}
// TAB (#280, STRATA_ROPE_TABLE=1): the angles from the session's float64 table.  The host launches <false> whenever
// no table applies - the default - so the default kernel is 0.1.31's code exactly (the table read is not in it;
// with it merely skipped at run time, the compiled default path changed its results).
#ifdef STRATA_Q4_OPT
__device__ __forceinline__ uint8_t f32_to_e4m3_satfinite(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t h;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(h) : "f"(v), "f"(0.0f));
    return static_cast<uint8_t>(h & 0xffu);
#else
    const uint32_t bits = __float_as_uint(v);
    const uint32_t sign = (bits >> 24) & 0x80u;
    const uint32_t abs_bits = bits & 0x7fffffffu;
    if (abs_bits > 0x7f800000u) return static_cast<uint8_t>(sign | 0x7fu);
    if (abs_bits >= 0x43e00000u) return static_cast<uint8_t>(sign | 0x7eu);
    if (abs_bits < 0x3c800000u) {
        const uint32_t q = static_cast<uint32_t>(rintf(fabsf(v) * 512.0f));
        return static_cast<uint8_t>(sign | (q > 8u ? 8u : q));
    }
    const uint32_t rounded = abs_bits + 0x7ffffu + ((abs_bits >> 20) & 1u);
    const uint32_t e4 = (rounded >> 23) - 120u;
    const uint32_t m3 = (rounded >> 20) & 0x7u;
    uint32_t code = (e4 << 3) | m3;
    if (code > 0x7eu) code = 0x7eu;
    return static_cast<uint8_t>(sign | code);
#endif
}

template <bool FP16, bool FP8 = false>
__device__ __forceinline__ void store_pooled(float* p, std::size_t idx, float v) {
    if constexpr (FP8) reinterpret_cast<uint8_t*>(p)[idx] = f32_to_e4m3_satfinite(v);
    else if constexpr (FP16) reinterpret_cast<__half*>(p)[idx] = __float2half_rn(v);
    else p[idx] = v;
}

__global__ void copy_f32_to_f8_kernel(const float* __restrict__ src, uint8_t* __restrict__ dst, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = f32_to_e4m3_satfinite(src[i]);
}
#else
template <bool FP16>
__device__ __forceinline__ void store_pooled(float* p, std::size_t idx, float v) {
    if constexpr (!FP16) p[idx] = v;
    else reinterpret_cast<__half*>(p)[idx] = __float2half_rn(v);
}
#endif

__global__ void copy_f32_to_f16_kernel(const float* __restrict__ src, __half* __restrict__ dst, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

#ifdef STRATA_Q4_OPT
template <bool TAB, bool FP16 = false, bool FP8 = false, bool DEFER_POOLED = false>
#else
template <bool TAB, bool FP16 = false>
#endif
__device__ __forceinline__ void append_body(const float* __restrict__ raw, const int32_t* __restrict__ pos_dev,
                        int pos_stride, int n_steps,
                        int pos_base, const float* __restrict__ gamma, float epsilon,
                        float* __restrict__ tail, float* __restrict__ dead,
                        float* __restrict__ pooled, int32_t* __restrict__ block_pos,
                        int max_cells, float theta_scale, float freq_scale, float corr_low,
                        float corr_high, float ext_factor, float mscale,
#ifdef STRATA_Q4_OPT
                        const int32_t* __restrict__ mtab, const RopeTab& rt, const int32_t* __restrict__ page_table = nullptr) {
#else
                        const int32_t* __restrict__ mtab, const RopeTab& rt) {
#endif
    __shared__ float values[D];
    __shared__ float partials[32];
    const int d = threadIdx.x;
    for (int step_idx = 0; step_idx < n_steps; ++step_idx) {
        const int pos = pos_dev[(std::size_t) step_idx * pos_stride];
        if (pos >= 0 && pos < max_cells) {
            const float* raw_step = raw + (std::size_t) step_idx * D;
            const int slot = pos % R;
            float incoming = 0.0f;
            if (d < D) {
                // SET_ROWS stores F16; GET_ROWS expands those exact values to F32.
                incoming = __half2float(__float2half_rn(raw_step[d]));
                if (slot < R - 1) tail[slot * D + d] = incoming;
            }
#ifdef STRATA_Q4_OPT
            if (pos == 0 || (!DEFER_POOLED && slot == R - 1)) {
#else
            if (pos == 0 || slot == R - 1) {
#endif
                float mean = 0.0f;
                if (d < D) {
                    // The spare's four gather indices all name cell zero. Completed blocks
                    // use chronological slices; each graph ADD materializes an F32 sum.
                    float sum = pos == 0 ? incoming : tail[d];
#pragma unroll
                    for (int j = 1; j < R; ++j)
                        sum = __fadd_rn(sum, pos == 0 || j == R - 1 ? incoming : tail[j * D + d]);
                    mean = __fmaf_rn(0.25f, sum, 0.0f); // SCALE includes a zero bias.
                }
                float square_sum = 0.0f;
                if (d < D) square_sum += mean * mean;
                square_sum = warp_sum(square_sum);
                const int lane = d % 32;
                if (lane == 0) partials[d / 32] = square_sum;
                __syncthreads();
                square_sum = lane < THREADS / 32 ? partials[lane] : 0.0f;
                square_sum = warp_sum(square_sum);
                const float scale = rsqrtf(square_sum / D + epsilon);
                if (d < D) values[d] = scale * mean * gamma[d];
                __syncthreads();
                if (d < D) {
                    const int b = pos / R;
                    const int rope_pos = pos == 0 ? 0 : pos_base + R * b;
                    float y = values[d];
                    if (d < ROT) {
                        const int pair = d % (ROT / 2);
                        // The spare (pos == 0) keeps its zero angle; under YaRN the mscale magnitude still rides in
                        // through cos(0) - which is exactly what the queries are scaled by, so the top-k is unmoved.
                        float c, s;
                        if (!(TAB && rope_tab_cs(rt, pos == 0 ? 0 : mrope_pos(mtab, rope_pos, pair), pair, c, s))) {
                            const float theta_extrap = (pos == 0 ? 0 : mrope_pos(mtab, rope_pos, pair)) * powf(theta_scale, float(pair));
                            rope_scaled_angle(theta_extrap, freq_scale, corr_low, corr_high, ext_factor, mscale, pair, c, s);
                        }
                        const float a = values[pair], z = values[pair + ROT / 2];
                        y = d < ROT / 2 ? a * c - z * s : a * s + z * c;
                    }
#ifdef STRATA_Q4_OPT
                    if constexpr (DEFER_POOLED) {
                        // Speculative verify causality: never mutate FP8 idx_pooled for uncommitted draft tokens;
                        // only initialize dead[d] at pos == 0; commit writes FP8 idx_pooled post-accept.
                        if (pos == 0) dead[d] = y;
                    } else {
                        const int32_t pb = (page_table != nullptr) ? page_table[b] : b;
                        if (pb >= 0) store_pooled<FP16, FP8>(pooled, std::size_t(pb) * D + d, y);
                        if (pos == 0) dead[d] = y;
                        else if (page_table == nullptr) store_pooled<FP16, FP8>(pooled, std::size_t(b + 1) * D + d, dead[d]);
                    }
#else
                    store_pooled<FP16>(pooled, std::size_t(b) * D + d, y);
                    if (pos == 0) dead[d] = y;
                    else store_pooled<FP16>(pooled, std::size_t(b + 1) * D + d, dead[d]);
#endif
#ifdef STRATA_Q4_OPT
                    if constexpr (!DEFER_POOLED) {
                        if (d == 0 && pos != 0) *block_pos = rope_pos;
                    }
#else
                    if (d == 0 && pos != 0) *block_pos = rope_pos;
#endif
                }
            }
        }
        if (n_steps > 1) __syncthreads();
    }
}
#ifdef STRATA_Q4_OPT
template <bool TAB, bool FP16 = false, bool FP8 = false, bool DEFER_POOLED = false>
#else
template <bool TAB, bool FP16 = false>
#endif
__global__ void append(const float* __restrict__ raw, const int32_t* __restrict__ pos_dev,
                        int pos_stride, int n_steps,
                        int pos_base, const float* __restrict__ gamma, float epsilon,
                        float* __restrict__ tail, float* __restrict__ dead,
                        float* __restrict__ pooled, int32_t* __restrict__ block_pos,
                        int max_cells, float theta_scale, float freq_scale, float corr_low,
                        float corr_high, float ext_factor, float mscale,
#ifdef STRATA_Q4_OPT
                        const int32_t* __restrict__ mtab, RopeTab rt, const int32_t* __restrict__ page_table = nullptr) {
    append_body<TAB, FP16, FP8, DEFER_POOLED>(raw, pos_dev, pos_stride, n_steps, pos_base, gamma, epsilon, tail, dead, pooled, block_pos, max_cells,
                     theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale, mtab, rt, page_table);
#else
                        const int32_t* __restrict__ mtab, RopeTab rt) {
    append_body<TAB, FP16>(raw, pos_dev, pos_stride, n_steps, pos_base, gamma, epsilon, tail, dead, pooled, block_pos, max_cells,
                     theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale, mtab, rt);
#endif
}
template <bool TAB>
__global__ void append_groups(const float* raw, const int32_t* pos, int pos_stride, const float* gamma, float epsilon,
                              QsaIndexerAppendGroups groups, float theta_scale, float freq_scale, float corr_low,
                              float corr_high, float ext_factor, float mscale, const int32_t* mtab, RopeTab rt) {
    const auto& g = groups.group[blockIdx.x];
    append_body<TAB>(raw + (size_t) g.first * D, pos + (size_t) g.first * pos_stride, pos_stride, g.ntok,
                     0, gamma, epsilon, g.buffers.tail, g.buffers.dead, g.buffers.pooled, g.buffers.block_pos,
                     (int) g.max_cells, theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale, mtab, rt);
}

// engine-latency: the commit's appends of several QSA layers in one launch, one block per layer (blockIdx.x); each block
// first restores its layer's tail from the window's snapshot (the commit's copy_from_mapped), then runs append's body
#ifdef STRATA_Q4_OPT
template <bool TAB, bool FP16 = false, bool FP8 = false>
#else
template <bool TAB, bool FP16 = false>
#endif
__global__ void append_layers(const float* __restrict__ raw0, long long raw_stride, const int32_t* __restrict__ pos_dev,
                              int pos_stride, int n_steps, int pos_base, float epsilon, QsaIndexerLayers L, int max_cells,
                              float theta_scale, float freq_scale, float corr_low, float corr_high, float ext_factor,
                              float mscale, const int32_t* __restrict__ mtab, RopeTab rt) {
    const int i = blockIdx.x;
    float* tail = L.tail[i];
    if (L.tail_src[i] != nullptr) {
        for (int j = threadIdx.x; j < (R - 1) * D; j += blockDim.x) tail[j] = L.tail_src[i][j];
        __syncthreads();
    }
#ifdef STRATA_Q4_OPT
    append_body<TAB, FP16, FP8>(raw0 + (long long) i * raw_stride, pos_dev, pos_stride, n_steps, pos_base, L.gamma[i], epsilon, tail,
                     L.dead[i], L.pooled[i], L.block_pos[i], max_cells, theta_scale, freq_scale, corr_low, corr_high,
                     ext_factor, mscale, mtab, rt, L.page_table);
#else
    append_body<TAB, FP16>(raw0 + (long long) i * raw_stride, pos_dev, pos_stride, n_steps, pos_base, L.gamma[i], epsilon, tail,
                     L.dead[i], L.pooled[i], L.block_pos[i], max_cells, theta_scale, freq_scale, corr_low, corr_high,
                     ext_factor, mscale, mtab, rt);
#endif
}
#ifdef STRATA_Q4_OPT
template <bool TAB, bool FP16 = false, bool FP8 = false, bool DEFER_POOLED = false>
#else
template <bool TAB, bool FP16 = false>
#endif
__global__ void append_meta_kernel(const BatchStepMeta* __restrict__ meta,
                                     const SlotQsaPtrs* __restrict__ slot_qsa,
                                     const float* __restrict__ raw, const int32_t* __restrict__ step_base,
                                     int step_stride, const float* __restrict__ gamma, float epsilon,
                                     float theta_scale, float freq_scale, float corr_low, float corr_high,
                                     float ext_factor, float mscale, const int32_t* __restrict__ mtab, RopeTab rt) {
    const int r = blockIdx.x;
    if (r >= meta->n_runs) return;
    const int slot = meta->run_slot[r];
    const int first = meta->run_first[r];
    const int n_steps = meta->run_ntok[r];
    const SlotQsaPtrs& sq = slot_qsa[slot];
#ifdef STRATA_Q4_OPT
    append_body<TAB, FP16, FP8, DEFER_POOLED>(raw + (std::size_t) first * D,
                           step_base + (std::size_t) first * step_stride + kStepPos,
                           step_stride, n_steps, 0, gamma, epsilon,
                           sq.idx_tail, const_cast<float*>(sq.idx_dead), const_cast<float*>(sq.idx_pooled),
                           sq.idx_block_pos, (int) sq.max_cells, theta_scale, freq_scale, corr_low, corr_high,
                           ext_factor, mscale, mtab, rt, sq.idx_pooled_paged ? sq.attn_pools.page_table : nullptr);
#else
    append_body<TAB, FP16>(raw + (std::size_t) first * D,
                           step_base + (std::size_t) first * step_stride + kStepPos,
                           step_stride, n_steps, 0, gamma, epsilon,
                           sq.idx_tail, const_cast<float*>(sq.idx_dead), const_cast<float*>(sq.idx_pooled),
                           sq.idx_block_pos, (int) sq.max_cells, theta_scale, freq_scale, corr_low, corr_high,
                           ext_factor, mscale, mtab, rt);
#endif
}

#ifdef STRATA_Q4_OPT
template <bool TAB, bool FP16 = false, bool FP8 = false>
#else
template <bool TAB, bool FP16 = false>
#endif
__global__ void append_layers_meta_kernel(const BatchCommitMeta* __restrict__ cmeta,
                                            const SlotQsaPtrs* __restrict__ slot_qsa_table, int n_slots,
                                            const float* __restrict__ dc_idx, long long qsa0, long long dc_rows,
                                            const int32_t* __restrict__ commitd_base, long long CB,
                                            const float* const* __restrict__ gammas_dev, float epsilon,
                                            float theta_scale, float freq_scale, float corr_low, float corr_high,
                                            float ext_factor, float mscale, const int32_t* __restrict__ mtab,
                                            RopeTab rt) {
    const int r = blockIdx.y;
    if (r >= cmeta->n_runs) return;
    const int local_qi = blockIdx.x;
    const int slot = cmeta->run_slot[r];
    const int first = cmeta->run_first[r];
    const int n_steps = cmeta->run_ntok[r];
    const SlotQsaPtrs& sq = slot_qsa_table[(size_t) local_qi * n_slots + slot];
    if (sq.tail_snap != nullptr) {
        for (int j = threadIdx.x; j < (R - 1) * D; j += blockDim.x) sq.idx_tail[j] = sq.tail_snap[j];
        __syncthreads();
    }
    const long long raw_row = (qsa0 + local_qi) * dc_rows + cmeta->hbase + first;
    const int32_t* pos_dev = commitd_base + (size_t) slot * CB + 2;
#ifdef STRATA_Q4_OPT
    append_body<TAB, FP16, FP8>(dc_idx + (size_t) raw_row * D, pos_dev, 1, n_steps, 0, gammas_dev[local_qi], epsilon,
                           sq.idx_tail, const_cast<float*>(sq.idx_dead), const_cast<float*>(sq.idx_pooled),
                           sq.idx_block_pos, (int) sq.max_cells, theta_scale, freq_scale, corr_low, corr_high,
                           ext_factor, mscale, mtab, rt, sq.idx_pooled_paged ? sq.attn_pools.page_table : nullptr);
#else
    append_body<TAB, FP16>(dc_idx + (size_t) raw_row * D, pos_dev, 1, n_steps, 0, gammas_dev[local_qi], epsilon,
                           sq.idx_tail, const_cast<float*>(sq.idx_dead), const_cast<float*>(sq.idx_pooled),
                           sq.idx_block_pos, (int) sq.max_cells, theta_scale, freq_scale, corr_low, corr_high,
                           ext_factor, mscale, mtab, rt);
#endif
}

#ifdef STRATA_Q4_OPT
template <bool TAB, bool FP16 = false, bool FP8 = false>
#else
template <bool TAB, bool FP16 = false>
#endif
__global__ void append_pair_ctrl_kernel(const PairChainCtrl* __restrict__ ctrl, int slot_mode,
                                          const float* __restrict__ raw, const int32_t* __restrict__ step_base,
                                          int step_stride, const float* __restrict__ gamma, float epsilon,
                                          float theta_scale, float freq_scale, float corr_low, float corr_high,
                                          float ext_factor, float mscale, const int32_t* __restrict__ mtab, RopeTab rt) {
    // slot_mode 0: combined run (blockIdx.x == 0 -> slot 0 [0, lT0), blockIdx.x == 1 -> slot 1 [lT0, lT0+lT1))
    // slot_mode 1: slot 0 only [0, lT0); slot_mode 2: slot 1 only [0, lT1)
    const bool use_s1 = (slot_mode == 2) || (slot_mode == 0 && blockIdx.x == 1);
    const int first = (slot_mode == 0 && blockIdx.x == 1) ? ctrl->lT0 : 0;
    const int n_steps = use_s1 ? ctrl->lT1 : ctrl->lT0;
    if (n_steps <= 0) return;
    float* tail = use_s1 ? ctrl->idx1_tail : ctrl->idx0_tail;
    float* dead = const_cast<float*>(use_s1 ? ctrl->idx1_dead : ctrl->idx0_dead);
    float* pooled = const_cast<float*>(use_s1 ? ctrl->idx1_pooled : ctrl->idx0_pooled);
    int32_t* bpos = use_s1 ? ctrl->idx1_block_pos : ctrl->idx0_block_pos;
    const int max_cells = (int) (use_s1 ? ctrl->max_cells1 : ctrl->max_cells0);
#ifdef STRATA_Q4_OPT
    append_body<TAB, FP16, FP8>(raw + (std::size_t) first * D,
                           step_base + (std::size_t) first * step_stride + kStepPos,
                           step_stride, n_steps, 0, gamma, epsilon, tail, dead, pooled, bpos, max_cells,
                           theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale, mtab, rt,
                           (use_s1 ? ctrl->idx1_paged : ctrl->idx0_paged)
                               ? (use_s1 ? ctrl->st1_pools.page_table : ctrl->st0_pools.page_table)
                               : nullptr);
#else
    append_body<TAB, FP16>(raw + (std::size_t) first * D,
                           step_base + (std::size_t) first * step_stride + kStepPos,
                           step_stride, n_steps, 0, gamma, epsilon, tail, dead, pooled, bpos, max_cells,
                           theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale, mtab, rt);
#endif
}

// ---- C-2: the batched append.  The pooled key of a completed block b (its last cell pos = 4b+3), computed with
// the single append's arithmetic: keys rounded through F16, summed tail[0]+tail[1]+tail[2]+incoming in that order,
// the RMS norm, gamma, the rotation at pos_base + 4b.  `k(j)` is the key of the block's cell j: a row of this batch
// (cell >= p0) or the tail the previous batch left (cell < p0).  Only the batch's last completed block writes the
// spare after it (every earlier one's is overwritten by the next block in order).
template <bool TAB>
__device__ __forceinline__ float pooled_value(const float* values, int d, int rope_pos, float theta_scale,
                                              float freq_scale, float corr_low, float corr_high,
                                              float ext_factor, float mscale, const int32_t* mtab, bool zero_pos,
                                              const RopeTab& rt) {
    float y = values[d];
    if (d < ROT) {
        const int pair = d % (ROT / 2);
        // The same rotation the single append applies, rope_scaling.hpp's helper shared: under none this is
        // today's cosf/sinf; under linear/YaRN the pooled keys move with the cache's K, and the spare's zero
        // angle carries the mscale magnitude through cos(0) exactly as the single append's does.
        float c, s;
        if (!(TAB && rope_tab_cs(rt, zero_pos ? 0 : mrope_pos(mtab, rope_pos, pair), pair, c, s))) {
            const float theta_extrap = (zero_pos ? 0 : mrope_pos(mtab, rope_pos, pair)) * powf(theta_scale, float(pair));
            rope_scaled_angle(theta_extrap, freq_scale, corr_low, corr_high, ext_factor, mscale, pair, c, s);
        }
        const float a = values[pair], z = values[pair + ROT / 2];
        y = d < ROT / 2 ? a * c - z * s : a * s + z * c;
    }
    return y;
}
__device__ __forceinline__ float norm_scale(float mean, float* partials, int d) {
    float square_sum = d < D ? mean * mean : 0.0f;
    square_sum = warp_sum(square_sum);
    const int lane = d % 32;
    if (lane == 0) partials[d / 32] = square_sum;
    __syncthreads();
    square_sum = lane < THREADS / 32 ? partials[lane] : 0.0f;
    square_sum = warp_sum(square_sum);
    return square_sum;
}
// cell 0 of a sequence: the spare (every gather index names cell 0), written to pooled[0] and dead
#ifdef STRATA_Q4_OPT
template <bool TAB, bool FP16 = false, bool FP8 = false>
#else
template <bool TAB, bool FP16 = false>
#endif
__global__ void append_first(const float* __restrict__ raw, const float* __restrict__ gamma, float epsilon,
                             float* __restrict__ dead, float* __restrict__ pooled, float theta_scale,
                             float freq_scale, float corr_low, float corr_high, float ext_factor, float mscale,
#ifdef STRATA_Q4_OPT
                             const int32_t* __restrict__ mtab, RopeTab rt, const int32_t* __restrict__ page_table = nullptr) {
#else
                             const int32_t* __restrict__ mtab, RopeTab rt) {
#endif
    const int d = threadIdx.x;
    __shared__ float values[D];
    __shared__ float partials[32];
    float mean = 0.0f;
    if (d < D) {
        const float incoming = __half2float(__float2half_rn(raw[d]));
        float sum = incoming;
#pragma unroll
        for (int j = 1; j < R; ++j) sum = __fadd_rn(sum, incoming);
        mean = __fmaf_rn(0.25f, sum, 0.0f);
    }
    const float square_sum = norm_scale(mean, partials, d);
    const float scale = rsqrtf(square_sum / D + epsilon);
    if (d < D) values[d] = scale * mean * gamma[d];
    __syncthreads();
    if (d >= D) return;
    const float y = pooled_value<TAB>(values, d, 0, theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale,
                                 mtab, true, rt);
#ifdef STRATA_Q4_OPT
    const int32_t pb = (page_table != nullptr) ? page_table[0] : 0;
    if (pb >= 0) store_pooled<FP16, FP8>(pooled, std::size_t(pb) * D + d, y);
#else
    store_pooled<FP16>(pooled, d, y);
#endif
    dead[d] = y;
}
#ifdef STRATA_Q4_OPT
template <bool TAB, bool FP16 = false, bool FP8 = false>
#else
template <bool TAB, bool FP16 = false>
#endif
__global__ void append_blocks(const float* __restrict__ raw, int64_t n, int64_t p0, int pos_base,
                              const float* __restrict__ gamma, float epsilon, const float* __restrict__ tail,
                              const float* __restrict__ dead, float* __restrict__ pooled, int32_t* __restrict__ block_pos,
                              int64_t first_block, int64_t last_block, float theta_scale, float freq_scale,
                              float corr_low, float corr_high, float ext_factor, float mscale,
#ifdef STRATA_Q4_OPT
                              const int32_t* __restrict__ mtab, RopeTab rt, const int32_t* __restrict__ page_table = nullptr) {
#else
                              const int32_t* __restrict__ mtab, RopeTab rt) {
#endif
    const int64_t b = first_block + blockIdx.x;
    const int d = threadIdx.x;
    __shared__ float values[D];
    __shared__ float partials[32];
    float mean = 0.0f;
    if (d < D) {
        auto key = [&](int j) -> float {
            const int64_t cell = b * R + j;
            return cell >= p0 ? __half2float(__float2half_rn(raw[(cell - p0) * D + d])) : tail[j * D + d];
        };
        float sum = key(0);
#pragma unroll
        for (int j = 1; j < R; ++j) sum = __fadd_rn(sum, key(j));
        mean = __fmaf_rn(0.25f, sum, 0.0f);
    }
    const float square_sum = norm_scale(mean, partials, d);
    const float scale = rsqrtf(square_sum / D + epsilon);
    if (d < D) values[d] = scale * mean * gamma[d];
    __syncthreads();
    if (d >= D) return;
    const int rope_pos = pos_base + R * (int) b;
#ifdef STRATA_Q4_OPT
    const int32_t pb = (page_table != nullptr) ? page_table[b] : (int32_t) b;
    if (pb >= 0)
        store_pooled<FP16, FP8>(pooled, std::size_t(pb) * D + d,
                           pooled_value<TAB>(values, d, rope_pos, theta_scale, freq_scale, corr_low, corr_high,
                                             ext_factor, mscale, mtab, false, rt));
    if (b == last_block) {
        if (page_table == nullptr) store_pooled<FP16, FP8>(pooled, std::size_t(b + 1) * D + d, dead[d]);
        if (d == 0) *block_pos = rope_pos;
    }
#else
    store_pooled<FP16>(pooled, std::size_t(b) * D + d,
                       pooled_value<TAB>(values, d, rope_pos, theta_scale, freq_scale, corr_low, corr_high,
                                         ext_factor, mscale, mtab, false, rt));
    if (b == last_block) {
        store_pooled<FP16>(pooled, std::size_t(b + 1) * D + d, dead[d]);
        if (d == 0) *block_pos = rope_pos;
    }
#endif
}
// the tail after the batch: slot s holds the key of the batch's last cell with cell % 4 == s (s < 3), if any
__global__ void append_tail(const float* __restrict__ raw, int64_t n, int64_t p0, float* __restrict__ tail) {
    const int s = blockIdx.x, d = threadIdx.x;
    if (d >= D) return;
    const int64_t last = p0 + n - 1;
    int64_t cell = last - ((last % R) - s + R) % R;       // the last cell <= last with cell % 4 == s
    if (cell < p0) return;
    tail[s * D + d] = __half2float(__float2half_rn(raw[(cell - p0) * D + d]));
}
struct Span { const void* p; std::size_t n; };
void validate(Span s) {
    const auto p = reinterpret_cast<std::uintptr_t>(s.p);
    if (!p || p % 4 || s.n > UINTPTR_MAX - p)
        throw std::invalid_argument("native QSA indexer requires aligned bounded spans");
}
bool overlaps(Span a, Span b) {
    const auto x = reinterpret_cast<std::uintptr_t>(a.p), y = reinterpret_cast<std::uintptr_t>(b.p);
    return x < y + b.n && y < x + a.n;
}
__device__ __forceinline__ float tree_qsa_warp_sum_nc(float v) {
#if defined(__HIPCC__)
#pragma clang fp contract(off)
#endif
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

template <bool TAB>
__global__ void __launch_bounds__(128) tree_intra_block_scores_kernel(
    const float* __restrict__ idx_tail, const float* __restrict__ idx_raw,
    const float* __restrict__ gamma, float epsilon, const float* __restrict__ q_idx,
    const int32_t* __restrict__ step_in, const int32_t* __restrict__ step_sel,
    const uint32_t* __restrict__ d_anc_mask, int64_t max_blocks,
    float theta_scale, float freq_scale, float corr_low, float corr_high, float ext_factor, float mscale,
    const int32_t* __restrict__ mtab, RopeTab rt, float* __restrict__ scores) {
    const int t = (int) blockIdx.x;
    const int b_off = (int) blockIdx.y;
    const int d = (int) threadIdx.x;  // 0..127
    const int pos0 = step_in[kStepPos];
    const int b0 = pos0 / R;
    const int n_bid = step_sel[(size_t) t * kStepCount + kStepNBid];
    const int b = b0 + b_off;
    if (b >= n_bid || b >= max_blocks) return;

    __shared__ __align__(16) float values[D];
    __shared__ float partials[32];
    __shared__ int32_t s_anc[32];

    const uint32_t inc = d_anc_mask[t] | (1u << t);
    if (d < 32) {
        if ((inc >> d) & 1u) {
            const int ord = __popc(inc & ((1u << d) - 1u));
            s_anc[ord] = d;
        }
    }
    __syncthreads();

    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < R; ++j) {
        const int p = b * R + j;
        float v;
        if (p < pos0) {
            v = idx_tail[(p & (R - 1)) * D + d];
        } else {
            const int anc_node = s_anc[p - pos0];
            v = __half2float(__float2half_rn(idx_raw[(size_t) anc_node * D + d]));
        }
        sum = (j == 0) ? v : __fadd_rn(sum, v);
    }
    const float mean = __fmaf_rn(0.25f, sum, 0.0f);
    // 4-wave (128-thread) RMS reduction, 0-ULP bit-identical to norm_scale (warps 4..7 are 0.0f)
    const float mean_sq = mean * mean;
    float square_sum = tree_qsa_warp_sum_nc(mean_sq);
    const int wlane = d & 31;
    if (wlane == 0) partials[d >> 5] = square_sum;
    __syncthreads();
    square_sum = warp_sum(wlane < 4 ? partials[wlane] : 0.0f);
    const float scale = rsqrtf(square_sum / D + epsilon);
    values[d] = scale * mean * gamma[d];
    __syncthreads();

    const int rope_pos = R * b;
    const float ky = pooled_value<TAB>(values, d, rope_pos, theta_scale, freq_scale, corr_low, corr_high,
                                       ext_factor, mscale, mtab, false, rt);
    __syncthreads();
    values[d] = ky;
    __syncthreads();

    // 4 waves (1 per indexer head), bit-identical float4 dot + warp XOR reduce + ReLU + head sum to qsa_block_scores.
    const int h = d >> 5;
    const int lane = d & 31;
    const float4 k4 = reinterpret_cast<const float4*>(values)[lane];
    const float4 q4 = reinterpret_cast<const float4*>(q_idx + ((size_t) t * 4 + h) * D)[lane];
    float dot = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
    dot = tree_qsa_warp_sum_nc(dot);
    if (lane == 0) partials[h] = dot > 0.0f ? dot : 0.0f;
    __syncthreads();

    if (d == 0) {
        scores[(size_t) t * max_blocks + b] = ((partials[0] + partials[1]) + partials[2]) + partials[3];
    }
}

} // namespace

void native_qsa_indexer_set_enabled(bool value) { enabled.store(value, std::memory_order_relaxed); }
bool native_qsa_indexer_enabled() { return enabled.load(std::memory_order_relaxed); }
void native_qsa_indexer_append_steps(const float* raw, const int32_t* relative_pos_device,
                                     int pos_stride, int n_steps, int32_t pos_base,
                                     const float* gamma, float epsilon, const QsaIndexerBuffers& b,
                                     const QsaShapes& s, int64_t max_cells, const RopeScaling& scaling, void* stream) {
    if (n_steps <= 0) return;
    if (!stream || s.idx_dim != D || s.idx_block != R || s.n_rot != ROT ||
        max_cells < 1 || max_cells > INT32_MAX || pos_base < 0 || pos_base % R ||
        int64_t(pos_base) + max_cells > INT32_MAX || !std::isfinite(epsilon) || epsilon <= 0.0f ||
        rope_scaling_invalid(scaling) != nullptr)
        throw std::invalid_argument("native QSA indexer requires fixed geometry, aligned position base, positive capacity/epsilon, valid frequency/scaling and explicit stream");
    const std::size_t pos_span = (n_steps == 1 || pos_stride <= 0) ? 4 : (std::size_t(n_steps - 1) * pos_stride + 1) * 4;
#ifdef STRATA_Q4_OPT
    const std::size_t p_eb = b.pooled_fp8 ? 1 : (b.pooled_fp16 ? 2 : 4);
    const std::size_t pooled_span = b.pooled_page_table != nullptr ? std::size_t(D) * p_eb : std::size_t(max_cells/R+1)*D*p_eb;
    const Span spans[] = {{raw,std::size_t(n_steps)*D*4},{relative_pos_device,pos_span},{gamma,D*4},{b.tail,(R-1)*D*4},
        {b.dead,D*4},{b.pooled,pooled_span},{b.block_pos,4}};
#else
    const std::size_t p_eb = b.pooled_fp16 ? 2 : 4;
    const Span spans[] = {{raw,std::size_t(n_steps)*D*4},{relative_pos_device,pos_span},{gamma,D*4},{b.tail,(R-1)*D*4},
        {b.dead,D*4},{b.pooled,std::size_t(max_cells/R+1)*D*p_eb},{b.block_pos,4}};
#endif
    for (const auto& span : spans) validate(span);
    for (int i = 0; i < 7; ++i) for (int j = i + 1; j < 7; ++j)
        if (overlaps(spans[i], spans[j])) throw std::invalid_argument("native QSA indexer buffers overlap");
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / ROT);
    const RopeKernelArgs k = scaling.kernel_args(ROT);   // none: the identity constants
    const RopeTab rt = rope_table_for(scaling);
#ifdef STRATA_Q4_OPT
    auto launch_app = [&](auto tag_tab, auto tag_fp16, auto tag_fp8, auto tag_defer) {
        append<decltype(tag_tab)::value, decltype(tag_fp16)::value, decltype(tag_fp8)::value, decltype(tag_defer)::value><<<1,THREADS,0,static_cast<cudaStream_t>(stream)>>>(
            raw,relative_pos_device,pos_stride,n_steps,pos_base,gamma,epsilon,
            b.tail,b.dead,b.pooled,b.block_pos,int(max_cells),theta_scale,k.freq_scale,
            k.corr_low,k.corr_high,k.ext_factor,k.attn_factor,mrope_table(),rt,b.pooled_page_table);
    };
    if (rt.cos != nullptr) {
        if (b.pooled_fp8 && b.defer_pooled) launch_app(std::true_type{}, std::false_type{}, std::true_type{}, std::true_type{});
        else if (b.pooled_fp8) launch_app(std::true_type{}, std::false_type{}, std::true_type{}, std::false_type{});
        else if (b.pooled_fp16) launch_app(std::true_type{}, std::true_type{}, std::false_type{}, std::false_type{});
        else launch_app(std::true_type{}, std::false_type{}, std::false_type{}, std::false_type{});
    } else {
        if (b.pooled_fp8 && b.defer_pooled) launch_app(std::false_type{}, std::false_type{}, std::true_type{}, std::true_type{});
        else if (b.pooled_fp8) launch_app(std::false_type{}, std::false_type{}, std::true_type{}, std::false_type{});
        else if (b.pooled_fp16) launch_app(std::false_type{}, std::true_type{}, std::false_type{}, std::false_type{});
        else launch_app(std::false_type{}, std::false_type{}, std::false_type{}, std::false_type{});
    }
#else
    auto launch_app = [&](auto tag_tab, auto tag_fp16) {
        append<decltype(tag_tab)::value, decltype(tag_fp16)::value><<<1,THREADS,0,static_cast<cudaStream_t>(stream)>>>(
            raw,relative_pos_device,pos_stride,n_steps,pos_base,gamma,epsilon,
            b.tail,b.dead,b.pooled,b.block_pos,int(max_cells),theta_scale,k.freq_scale,
            k.corr_low,k.corr_high,k.ext_factor,k.attn_factor,mrope_table(),rt);
    };
    if (rt.cos != nullptr) {
        if (b.pooled_fp16) launch_app(std::true_type{}, std::true_type{});
        else launch_app(std::true_type{}, std::false_type{});
    } else {
        if (b.pooled_fp16) launch_app(std::false_type{}, std::true_type{});
        else launch_app(std::false_type{}, std::false_type{});
    }
#endif
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

#ifdef STRATA_Q4_OPT
void native_qsa_indexer_append_meta(const BatchStepMeta* meta, const SlotQsaPtrs* slot_qsa, const float* raw,
                                    const int32_t* step_base, int step_stride, const float* gamma, float epsilon,
                                    const QsaShapes& s, bool pooled_fp16, int64_t max_cells_ref,
                                    const RopeScaling& scaling, int cap_runs, void* stream, bool pooled_fp8,
                                    bool defer_pooled) {
#else
void native_qsa_indexer_append_meta(const BatchStepMeta* meta, const SlotQsaPtrs* slot_qsa, const float* raw,
                                    const int32_t* step_base, int step_stride, const float* gamma, float epsilon,
                                    const QsaShapes& s, bool pooled_fp16, int64_t max_cells_ref,
                                    const RopeScaling& scaling, int cap_runs, void* stream) {
#endif
    if (cap_runs <= 0 || !meta || !slot_qsa || !raw || !step_base || !gamma) return;
    if (!stream || s.idx_dim != D || s.idx_block != R || s.n_rot != ROT || max_cells_ref < 1 ||
        rope_scaling_invalid(scaling) != nullptr)
        throw std::invalid_argument("native_qsa_indexer_append_meta: bad geometry or parameters");
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / ROT);
    const RopeKernelArgs k = scaling.kernel_args(ROT);
    const RopeTab rt = rope_table_for(scaling);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
#ifdef STRATA_Q4_OPT
    auto launch = [&](auto tag_tab, auto tag_fp16, auto tag_fp8, auto tag_defer) {
        append_meta_kernel<decltype(tag_tab)::value, decltype(tag_fp16)::value, decltype(tag_fp8)::value, decltype(tag_defer)::value><<<cap_runs, THREADS, 0, st>>>(
            meta, slot_qsa, raw, step_base, step_stride, gamma, epsilon, theta_scale, k.freq_scale,
            k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mrope_table(), rt);
    };
    if (rt.cos != nullptr) {
        if (pooled_fp8 && defer_pooled) launch(std::true_type{}, std::false_type{}, std::true_type{}, std::true_type{});
        else if (pooled_fp8) launch(std::true_type{}, std::false_type{}, std::true_type{}, std::false_type{});
        else if (pooled_fp16) launch(std::true_type{}, std::true_type{}, std::false_type{}, std::false_type{});
        else launch(std::true_type{}, std::false_type{}, std::false_type{}, std::false_type{});
    } else {
        if (pooled_fp8 && defer_pooled) launch(std::false_type{}, std::false_type{}, std::true_type{}, std::true_type{});
        else if (pooled_fp8) launch(std::false_type{}, std::false_type{}, std::true_type{}, std::false_type{});
        else if (pooled_fp16) launch(std::false_type{}, std::true_type{}, std::false_type{}, std::false_type{});
        else launch(std::false_type{}, std::false_type{}, std::false_type{}, std::false_type{});
    }
#else
    auto launch = [&](auto tag_tab, auto tag_fp16) {
        append_meta_kernel<decltype(tag_tab)::value, decltype(tag_fp16)::value><<<cap_runs, THREADS, 0, st>>>(
            meta, slot_qsa, raw, step_base, step_stride, gamma, epsilon, theta_scale, k.freq_scale,
            k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mrope_table(), rt);
    };
    if (rt.cos != nullptr) {
        if (pooled_fp16) launch(std::true_type{}, std::true_type{});
        else launch(std::true_type{}, std::false_type{});
    } else {
        if (pooled_fp16) launch(std::false_type{}, std::true_type{});
        else launch(std::false_type{}, std::false_type{});
    }
#endif
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

#ifdef STRATA_Q4_OPT
void native_qsa_indexer_append_steps_layers_meta(const BatchCommitMeta* cmeta, const SlotQsaPtrs* slot_qsa_table,
                                                 int n_slots, const float* dc_idx, int64_t qsa0, int64_t dc_rows,
                                                 const int32_t* commitd_base, int64_t CB,
                                                 const float* const* gammas_dev, int n_layers, float epsilon,
                                                 const QsaShapes& s, bool pooled_fp16, int64_t max_cells_ref,
                                                 const RopeScaling& scaling, int cap_runs, void* stream,
                                                 bool pooled_fp8) {
#else
void native_qsa_indexer_append_steps_layers_meta(const BatchCommitMeta* cmeta, const SlotQsaPtrs* slot_qsa_table,
                                                 int n_slots, const float* dc_idx, int64_t qsa0, int64_t dc_rows,
                                                 const int32_t* commitd_base, int64_t CB,
                                                 const float* const* gammas_dev, int n_layers, float epsilon,
                                                 const QsaShapes& s, bool pooled_fp16, int64_t max_cells_ref,
                                                 const RopeScaling& scaling, int cap_runs, void* stream) {
#endif
    if (n_layers <= 0 || cap_runs <= 0 || !cmeta || !slot_qsa_table || !gammas_dev) return;
    if (!stream || n_layers > QsaIndexerLayers::kMax || s.idx_dim != D || s.idx_block != R || s.n_rot != ROT ||
        max_cells_ref < 1 || rope_scaling_invalid(scaling) != nullptr)
        throw std::invalid_argument("native_qsa_indexer_append_steps_layers_meta: bad geometry or parameters");
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / ROT);
    const RopeKernelArgs k = scaling.kernel_args(ROT);
    const RopeTab rt = rope_table_for(scaling);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
#ifdef STRATA_Q4_OPT
    auto launch = [&](auto tag_tab, auto tag_fp16, auto tag_fp8) {
        append_layers_meta_kernel<decltype(tag_tab)::value, decltype(tag_fp16)::value, decltype(tag_fp8)::value><<<dim3((unsigned) n_layers, (unsigned) cap_runs), THREADS, 0, st>>>(
            cmeta, slot_qsa_table, n_slots, dc_idx, (long long) qsa0, (long long) dc_rows, commitd_base, (long long) CB,
            gammas_dev, epsilon, theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor,
            mrope_table(), rt);
    };
    if (rt.cos != nullptr) {
        if (pooled_fp8) launch(std::true_type{}, std::false_type{}, std::true_type{});
        else if (pooled_fp16) launch(std::true_type{}, std::true_type{}, std::false_type{});
        else launch(std::true_type{}, std::false_type{}, std::false_type{});
    } else {
        if (pooled_fp8) launch(std::false_type{}, std::false_type{}, std::true_type{});
        else if (pooled_fp16) launch(std::false_type{}, std::true_type{}, std::false_type{});
        else launch(std::false_type{}, std::false_type{}, std::false_type{});
    }
#else
    auto launch = [&](auto tag_tab, auto tag_fp16) {
        append_layers_meta_kernel<decltype(tag_tab)::value, decltype(tag_fp16)::value><<<dim3((unsigned) n_layers, (unsigned) cap_runs), THREADS, 0, st>>>(
            cmeta, slot_qsa_table, n_slots, dc_idx, (long long) qsa0, (long long) dc_rows, commitd_base, (long long) CB,
            gammas_dev, epsilon, theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor,
            mrope_table(), rt);
    };
    if (rt.cos != nullptr) {
        if (pooled_fp16) launch(std::true_type{}, std::true_type{});
        else launch(std::true_type{}, std::false_type{});
    } else {
        if (pooled_fp16) launch(std::false_type{}, std::true_type{});
        else launch(std::false_type{}, std::false_type{});
    }
#endif
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

#ifdef STRATA_Q4_OPT
void native_qsa_indexer_append_pair_ctrl(const PairChainCtrl* ctrl, int slot_mode, const float* raw,
                                         const int32_t* step_base, int step_stride, const float* gamma, float epsilon,
                                         const QsaShapes& s, bool pooled_fp16, int64_t max_cells_ref,
                                         const RopeScaling& scaling, void* stream, bool pooled_fp8) {
#else
void native_qsa_indexer_append_pair_ctrl(const PairChainCtrl* ctrl, int slot_mode, const float* raw,
                                         const int32_t* step_base, int step_stride, const float* gamma, float epsilon,
                                         const QsaShapes& s, bool pooled_fp16, int64_t max_cells_ref,
                                         const RopeScaling& scaling, void* stream) {
#endif
    if (!ctrl || !raw || !step_base || !gamma) return;
    if (!stream || s.idx_dim != D || s.idx_block != R || s.n_rot != ROT || max_cells_ref < 1 ||
        rope_scaling_invalid(scaling) != nullptr)
        throw std::invalid_argument("native_qsa_indexer_append_pair_ctrl: bad geometry or parameters");
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / ROT);
    const RopeKernelArgs k = scaling.kernel_args(ROT);
    const RopeTab rt = rope_table_for(scaling);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const unsigned blocks = slot_mode == 0 ? 2u : 1u;
#ifdef STRATA_Q4_OPT
    auto launch = [&](auto tag_tab, auto tag_fp16, auto tag_fp8) {
        append_pair_ctrl_kernel<decltype(tag_tab)::value, decltype(tag_fp16)::value, decltype(tag_fp8)::value><<<blocks, THREADS, 0, st>>>(
            ctrl, slot_mode, raw, step_base, step_stride, gamma, epsilon, theta_scale, k.freq_scale,
            k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mrope_table(), rt);
    };
    if (rt.cos != nullptr) {
        if (pooled_fp8) launch(std::true_type{}, std::false_type{}, std::true_type{});
        else if (pooled_fp16) launch(std::true_type{}, std::true_type{}, std::false_type{});
        else launch(std::true_type{}, std::false_type{}, std::false_type{});
    } else {
        if (pooled_fp8) launch(std::false_type{}, std::false_type{}, std::true_type{});
        else if (pooled_fp16) launch(std::false_type{}, std::true_type{}, std::false_type{});
        else launch(std::false_type{}, std::false_type{}, std::false_type{});
    }
#else
    auto launch = [&](auto tag_tab, auto tag_fp16) {
        append_pair_ctrl_kernel<decltype(tag_tab)::value, decltype(tag_fp16)::value><<<blocks, THREADS, 0, st>>>(
            ctrl, slot_mode, raw, step_base, step_stride, gamma, epsilon, theta_scale, k.freq_scale,
            k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mrope_table(), rt);
    };
    if (rt.cos != nullptr) {
        if (pooled_fp16) launch(std::true_type{}, std::true_type{});
        else launch(std::true_type{}, std::false_type{});
    } else {
        if (pooled_fp16) launch(std::false_type{}, std::true_type{});
        else launch(std::false_type{}, std::false_type{});
    }
#endif
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

void native_qsa_indexer_append_groups(const float* raw, const int32_t* pos, int pos_stride,
                                      const float* gamma, float epsilon, const QsaIndexerAppendGroups& groups,
                                      const QsaShapes& s, const RopeScaling& scaling, void* stream) {
    if (groups.ng < 1) return;
    if (!stream || groups.ng > QsaIndexerAppendGroups::kMax || s.idx_dim != D || s.idx_block != R || s.n_rot != ROT ||
        !std::isfinite(epsilon) || epsilon <= 0.0f || rope_scaling_invalid(scaling) != nullptr)
        throw std::invalid_argument("native QSA indexer (groups): bad geometry, group count or parameters");
    for (int i = 0; i < groups.ng; ++i) {
        const auto& g = groups.group[i];
        if (g.first < 0 || g.ntok < 1 || g.max_cells < 1 || g.max_cells > INT32_MAX)
            throw std::invalid_argument("native QSA indexer (groups): bad row range or capacity");
        const Span spans[] = {{raw + (size_t) g.first * D, (size_t) g.ntok * D * 4},
            {pos + (size_t) g.first * pos_stride, (size_t(g.ntok - 1) * pos_stride + 1) * 4},
            {gamma, D * 4}, {g.buffers.tail, (R - 1) * D * 4}, {g.buffers.dead, D * 4},
            {g.buffers.pooled, size_t(g.max_cells / R + 1) * D * 4}, {g.buffers.block_pos, 4}};
        for (const auto& span : spans) validate(span);
        for (int a = 0; a < 7; ++a) for (int b = a + 1; b < 7; ++b)
            if (overlaps(spans[a], spans[b])) throw std::invalid_argument("native QSA indexer buffers overlap");
    }
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / ROT);
    const RopeKernelArgs k = scaling.kernel_args(ROT);
    const RopeTab rt = rope_table_for(scaling);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (rt.cos != nullptr)
        append_groups<true><<<(unsigned) groups.ng, (unsigned) THREADS, 0, st>>>(raw, pos, pos_stride, gamma, epsilon, groups, theta_scale,
            k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mrope_table(), rt);
    else
        append_groups<false><<<(unsigned) groups.ng, (unsigned) THREADS, 0, st>>>(raw, pos, pos_stride, gamma, epsilon, groups, theta_scale,
            k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mrope_table(), rt);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

void native_qsa_indexer_append_steps_layers(const float* raw0, int64_t raw_stride, const int32_t* relative_pos_device,
                                            int pos_stride, int n_steps, int32_t pos_base, float epsilon,
                                            const QsaIndexerLayers& layers, int n_layers, const QsaShapes& s,
                                            int64_t max_cells, const RopeScaling& scaling, void* stream) {
    if (n_steps <= 0 || n_layers <= 0) return;
    if (!stream || n_layers > QsaIndexerLayers::kMax || s.idx_dim != D || s.idx_block != R || s.n_rot != ROT ||
        max_cells < 1 || max_cells > INT32_MAX || pos_base < 0 || pos_base % R ||
        int64_t(pos_base) + max_cells > INT32_MAX || !std::isfinite(epsilon) || epsilon <= 0.0f ||
        rope_scaling_invalid(scaling) != nullptr)
        throw std::invalid_argument("native QSA indexer (layers): bad geometry, layer count or parameters");
    for (int i = 0; i < n_layers; ++i) {   // the per-layer append's span checks, layer by layer
        const std::size_t pos_span = (n_steps == 1 || pos_stride <= 0) ? 4 : (std::size_t(n_steps - 1) * pos_stride + 1) * 4;
#ifdef STRATA_Q4_OPT
        const std::size_t p_eb = layers.pooled_fp8 ? 1 : (layers.pooled_fp16 ? 2 : 4);
        const Span spans[] = {{raw0 + (std::size_t) i * (std::size_t) raw_stride, std::size_t(n_steps)*D*4},
            {relative_pos_device,pos_span},{layers.gamma[i],D*4},{layers.tail[i],(R-1)*D*4},{layers.dead[i],D*4},
            {layers.pooled[i], layers.page_table != nullptr ? std::size_t(D)*p_eb : std::size_t(max_cells/R+1)*D*p_eb},{layers.block_pos[i],4}};
#else
        const std::size_t p_eb = layers.pooled_fp16 ? 2 : 4;
        const Span spans[] = {{raw0 + (std::size_t) i * (std::size_t) raw_stride, std::size_t(n_steps)*D*4},
            {relative_pos_device,pos_span},{layers.gamma[i],D*4},{layers.tail[i],(R-1)*D*4},{layers.dead[i],D*4},
            {layers.pooled[i],std::size_t(max_cells/R+1)*D*p_eb},{layers.block_pos[i],4}};
#endif
        for (const auto& span : spans) validate(span);
        for (int a = 0; a < 7; ++a) for (int b = a + 1; b < 7; ++b)
            if (overlaps(spans[a], spans[b])) throw std::invalid_argument("native QSA indexer buffers overlap");
    }
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / ROT);
    const RopeKernelArgs k = scaling.kernel_args(ROT);
    const RopeTab rt = rope_table_for(scaling);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
#ifdef STRATA_Q4_OPT
    auto launch_layers = [&](auto tag_tab, auto tag_fp16, auto tag_fp8) {
        append_layers<decltype(tag_tab)::value, decltype(tag_fp16)::value, decltype(tag_fp8)::value><<<n_layers, THREADS, 0, st>>>(
            raw0, (long long) raw_stride, relative_pos_device, pos_stride, n_steps,
            pos_base, epsilon, layers, int(max_cells), theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor,
            k.attn_factor, mrope_table(), rt);
    };
    if (rt.cos != nullptr) {
        if (layers.pooled_fp8) launch_layers(std::true_type{}, std::false_type{}, std::true_type{});
        else if (layers.pooled_fp16) launch_layers(std::true_type{}, std::true_type{}, std::false_type{});
        else launch_layers(std::true_type{}, std::false_type{}, std::false_type{});
    } else {
        if (layers.pooled_fp8) launch_layers(std::false_type{}, std::false_type{}, std::true_type{});
        else if (layers.pooled_fp16) launch_layers(std::false_type{}, std::true_type{}, std::false_type{});
        else launch_layers(std::false_type{}, std::false_type{}, std::false_type{});
    }
#else
    auto launch_layers = [&](auto tag_tab, auto tag_fp16) {
        append_layers<decltype(tag_tab)::value, decltype(tag_fp16)::value><<<n_layers, THREADS, 0, st>>>(
            raw0, (long long) raw_stride, relative_pos_device, pos_stride, n_steps,
            pos_base, epsilon, layers, int(max_cells), theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor,
            k.attn_factor, mrope_table(), rt);
    };
    if (rt.cos != nullptr) {
        if (layers.pooled_fp16) launch_layers(std::true_type{}, std::true_type{});
        else launch_layers(std::true_type{}, std::false_type{});
    } else {
        if (layers.pooled_fp16) launch_layers(std::false_type{}, std::true_type{});
        else launch_layers(std::false_type{}, std::false_type{});
    }
#endif
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

void native_qsa_indexer_append(const float* raw, const int32_t* relative_pos_device, int32_t pos_base,
                               const float* gamma, float epsilon, const QsaIndexerBuffers& b,
                               const QsaShapes& s, int64_t max_cells, const RopeScaling& scaling, void* stream) {
    native_qsa_indexer_append_steps(raw, relative_pos_device, 0, 1, pos_base, gamma, epsilon, b, s, max_cells, scaling, stream);
}
void native_qsa_indexer_append_batch(const float* raw, int64_t n, int64_t p0, int32_t pos_base, const float* gamma,
                                     float epsilon, const QsaIndexerBuffers& b, const QsaShapes& s, int64_t max_cells,
                                     const RopeScaling& scaling, void* stream) {
    if (n <= 0) return;
    {   // #5822: the failed predicate and its values, not one text for seven causes (qsa_batch_check.hpp)
        QsaBatchArgs ca;
        ca.has_stream = stream != nullptr;
        ca.idx_dim = s.idx_dim; ca.idx_block = s.idx_block; ca.n_rot = s.n_rot;
        ca.want_dim = D; ca.want_block = R; ca.want_rot = ROT;
        ca.n = n; ca.p0 = p0; ca.max_cells = max_cells; ca.pos_base = pos_base; ca.epsilon = epsilon;
        ca.rope_problem = rope_scaling_invalid(scaling);
        const std::string why = qsa_batch_problem(ca);
        if (!why.empty()) throw std::invalid_argument(why);
    }
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / ROT);
    const RopeKernelArgs k = scaling.kernel_args(ROT);   // none: the identity constants
    const float fsf = k.freq_scale, cl = k.corr_low, ch = k.corr_high, ef = k.ext_factor, ms = k.attn_factor;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const int32_t* mtab = mrope_table();
    const RopeTab rt = rope_table_for(scaling);
#ifdef STRATA_Q4_OPT
    const int32_t* pt = b.pooled_page_table;
    if (p0 == 0) {
        if (rt.cos != nullptr) {
            if (b.pooled_fp8)
                append_first<true, false, true><<<1, THREADS, 0, st>>>(raw, gamma, epsilon, b.dead, b.pooled, theta_scale,
                                                                fsf, cl, ch, ef, ms, mtab, rt, pt);
            else if (b.pooled_fp16)
                append_first<true, true, false><<<1, THREADS, 0, st>>>(raw, gamma, epsilon, b.dead, b.pooled, theta_scale,
                                                                fsf, cl, ch, ef, ms, mtab, rt, pt);
            else
                append_first<true, false, false><<<1, THREADS, 0, st>>>(raw, gamma, epsilon, b.dead, b.pooled, theta_scale,
                                                                 fsf, cl, ch, ef, ms, mtab, rt, pt);
        } else {
            if (b.pooled_fp8)
                append_first<false, false, true><<<1, THREADS, 0, st>>>(raw, gamma, epsilon, b.dead, b.pooled, theta_scale,
                                                                 fsf, cl, ch, ef, ms, mtab, rt, pt);
            else if (b.pooled_fp16)
                append_first<false, true, false><<<1, THREADS, 0, st>>>(raw, gamma, epsilon, b.dead, b.pooled, theta_scale,
                                                                 fsf, cl, ch, ef, ms, mtab, rt, pt);
            else
                append_first<false, false, false><<<1, THREADS, 0, st>>>(raw, gamma, epsilon, b.dead, b.pooled, theta_scale,
                                                                  fsf, cl, ch, ef, ms, mtab, rt, pt);
        }
    }
    const int64_t first = p0 <= R - 1 ? 0 : (p0 - (R - 1) + R - 1) / R;
    const int64_t hi = p0 + n - 1 >= R - 1 ? (p0 + n - 1 - (R - 1)) / R : -1;
    if (hi >= first) {
        if (rt.cos != nullptr) {
            if (b.pooled_fp8)
                append_blocks<true, false, true><<<(unsigned) (hi - first + 1), THREADS, 0, st>>>(raw, n, p0, pos_base, gamma, epsilon,
                    b.tail, b.dead, b.pooled, b.block_pos, first, hi, theta_scale, fsf, cl, ch, ef, ms, mtab, rt, pt);
            else if (b.pooled_fp16)
                append_blocks<true, true, false><<<(unsigned) (hi - first + 1), THREADS, 0, st>>>(raw, n, p0, pos_base, gamma, epsilon,
                    b.tail, b.dead, b.pooled, b.block_pos, first, hi, theta_scale, fsf, cl, ch, ef, ms, mtab, rt, pt);
            else
                append_blocks<true, false, false><<<(unsigned) (hi - first + 1), THREADS, 0, st>>>(raw, n, p0, pos_base, gamma, epsilon,
                    b.tail, b.dead, b.pooled, b.block_pos, first, hi, theta_scale, fsf, cl, ch, ef, ms, mtab, rt, pt);
        } else {
            if (b.pooled_fp8)
                append_blocks<false, false, true><<<(unsigned) (hi - first + 1), THREADS, 0, st>>>(raw, n, p0, pos_base, gamma, epsilon,
                    b.tail, b.dead, b.pooled, b.block_pos, first, hi, theta_scale, fsf, cl, ch, ef, ms, mtab, rt, pt);
            else if (b.pooled_fp16)
                append_blocks<false, true, false><<<(unsigned) (hi - first + 1), THREADS, 0, st>>>(raw, n, p0, pos_base, gamma, epsilon,
                    b.tail, b.dead, b.pooled, b.block_pos, first, hi, theta_scale, fsf, cl, ch, ef, ms, mtab, rt, pt);
            else
                append_blocks<false, false, false><<<(unsigned) (hi - first + 1), THREADS, 0, st>>>(raw, n, p0, pos_base, gamma, epsilon,
                    b.tail, b.dead, b.pooled, b.block_pos, first, hi, theta_scale, fsf, cl, ch, ef, ms, mtab, rt, pt);
        }
    }
#else
    if (p0 == 0) {
        if (rt.cos != nullptr) {
            if (b.pooled_fp16)
                append_first<true, true><<<1, THREADS, 0, st>>>(raw, gamma, epsilon, b.dead, b.pooled, theta_scale,
                                                                fsf, cl, ch, ef, ms, mtab, rt);
            else
                append_first<true, false><<<1, THREADS, 0, st>>>(raw, gamma, epsilon, b.dead, b.pooled, theta_scale,
                                                                 fsf, cl, ch, ef, ms, mtab, rt);
        } else {
            if (b.pooled_fp16)
                append_first<false, true><<<1, THREADS, 0, st>>>(raw, gamma, epsilon, b.dead, b.pooled, theta_scale,
                                                                 fsf, cl, ch, ef, ms, mtab, rt);
            else
                append_first<false, false><<<1, THREADS, 0, st>>>(raw, gamma, epsilon, b.dead, b.pooled, theta_scale,
                                                                  fsf, cl, ch, ef, ms, mtab, rt);
        }
    }
    // completed blocks: those whose last cell (4b+3) lies in [p0, p0 + n)
    const int64_t first = p0 <= R - 1 ? 0 : (p0 - (R - 1) + R - 1) / R;       // the smallest b with 4b+3 >= p0
    const int64_t hi = p0 + n - 1 >= R - 1 ? (p0 + n - 1 - (R - 1)) / R : -1;   // the largest b with 4b+3 <= p0+n-1
    if (hi >= first) {
        if (rt.cos != nullptr) {
            if (b.pooled_fp16)
                append_blocks<true, true><<<(unsigned) (hi - first + 1), THREADS, 0, st>>>(raw, n, p0, pos_base, gamma, epsilon,
                    b.tail, b.dead, b.pooled, b.block_pos, first, hi, theta_scale, fsf, cl, ch, ef, ms, mtab, rt);
            else
                append_blocks<true, false><<<(unsigned) (hi - first + 1), THREADS, 0, st>>>(raw, n, p0, pos_base, gamma, epsilon,
                    b.tail, b.dead, b.pooled, b.block_pos, first, hi, theta_scale, fsf, cl, ch, ef, ms, mtab, rt);
        } else {
            if (b.pooled_fp16)
                append_blocks<false, true><<<(unsigned) (hi - first + 1), THREADS, 0, st>>>(raw, n, p0, pos_base, gamma, epsilon,
                    b.tail, b.dead, b.pooled, b.block_pos, first, hi, theta_scale, fsf, cl, ch, ef, ms, mtab, rt);
            else
                append_blocks<false, false><<<(unsigned) (hi - first + 1), THREADS, 0, st>>>(raw, n, p0, pos_base, gamma, epsilon,
                    b.tail, b.dead, b.pooled, b.block_pos, first, hi, theta_scale, fsf, cl, ch, ef, ms, mtab, rt);
        }
    }
#endif
    append_tail<<<R - 1, D, 0, st>>>(raw, n, p0, b.tail);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

void copy_f32_to_f16(const float* src, void* dst, int64_t n, void* stream) {
    if (n <= 0) return;
    const int blocks = (int) ((n + 127) / 128);
    copy_f32_to_f16_kernel<<<blocks, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        src, static_cast<__half*>(dst), n);
}
#ifdef STRATA_Q4_OPT
void copy_f32_to_f8(const float* src, void* dst, int64_t n, void* stream) {
    if (n <= 0) return;
    const int blocks = (int) ((n + 127) / 128);
    copy_f32_to_f8_kernel<<<blocks, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        src, static_cast<uint8_t*>(dst), n);
}
#endif

void native_qsa_tree_intra_block_scores(const float* idx_tail, const float* idx_raw, const float* gamma,
                                        float epsilon, const float* q_idx, const int32_t* step_in,
                                        const int32_t* step_sel, const uint32_t* d_anc_mask, int T,
                                        int64_t max_blocks, const QsaShapes& s, const RopeScaling& scaling,
                                        float* scores, void* stream) {
    if (T <= 0 || T > 32 || max_blocks <= 0) return;
    if (s.idx_dim != D || s.idx_block != R || s.idx_n_head != 4 || s.n_rot != ROT)
        throw std::invalid_argument("native_qsa_tree_intra_block_scores: unsupported QSA shape");
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / ROT);
    const RopeKernelArgs k = scaling.kernel_args(ROT);
    const RopeTab rt = rope_table_for(scaling);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    // Max completed intra-window blocks across depth < T is ceil((3 + T) / 4).
    const unsigned max_intra_b = (unsigned) ((3 + T + 3) / 4);
    const dim3 grid((unsigned) T, max_intra_b, 1u);
    if (rt.cos != nullptr) {
        tree_intra_block_scores_kernel<true><<<grid, 128, 0, st>>>(
            idx_tail, idx_raw, gamma, epsilon, q_idx, step_in, step_sel, d_anc_mask, max_blocks,
            theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor,
            mrope_table(), rt, scores);
    } else {
        tree_intra_block_scores_kernel<false><<<grid, 128, 0, st>>>(
            idx_tail, idx_raw, gamma, epsilon, q_idx, step_in, step_sel, d_anc_mask, max_blocks,
            theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor,
            mrope_table(), rt, scores);
    }
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
} // namespace strata::kernels
