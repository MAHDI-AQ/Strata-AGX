// src/agx/cuda/mtp_merged_pass_agx.cu - Zero-spill CUDA sidecar kernels for Merged
// Single-Pass blk.40 MTP Verify Catch-Up + First Draft Step & Ephemeral Draft-KV LSE Merge.
//
// Compiled as standalone `-rdc=false` TU inside `strata_kernels` (WITHOUT `-use_fast_math`,
// matching `qsa_decode_attn.cu`'s `__expf` merge precision while keeping strict IEEE division).
// Zero STACK/LOCAL spills across sm_86 and sm_89; 100% CUDA-Graph capturable.

#include "strata/agx/mtp_merged_pass.hpp"

#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>

namespace strata::agx::cuda {
namespace {

__device__ __forceinline__ float mtp_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float mtp_warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

// Compact `n_slots` accepted rows (`acc_idx[s]`) from flat merged front outputs into contiguous
// `[0..n_slots-1]` rest inputs. Disjoint src/dst buffers -> zero race, zero host sync, 0 spills.
__global__ void __launch_bounds__(256, 4)
mtp_compact_accepted_rows_agx_kernel(const int32_t* __restrict__ acc_idx,
                                     const float* __restrict__ R_src,
                                     const float* __restrict__ inj_src,
                                     const float* __restrict__ mixed_src,
                                     const uint8_t* __restrict__ xq_src,
                                     float* __restrict__ R_dst,
                                     float* __restrict__ inj_dst,
                                     float* __restrict__ mixed_dst,
                                     uint8_t* __restrict__ xq_dst,
                                     int hcn, int hc, int n_embd, int q8_row_bytes) {
    const int slot = static_cast<int>(blockIdx.y);
    const int src_row = acc_idx[slot];
    const int tid = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);

    if (R_src != nullptr && R_dst != nullptr) {
        const float* rs = R_src + static_cast<size_t>(src_row) * static_cast<size_t>(hcn);
        float* rd = R_dst + static_cast<size_t>(slot) * static_cast<size_t>(hcn);
        const bool aligned16 = (((reinterpret_cast<uintptr_t>(rs) | reinterpret_cast<uintptr_t>(rd)) & 15u) == 0u);
        if ((hcn & 3) == 0 && aligned16) {
            const int n4 = hcn >> 2;
            const float4* rs4 = reinterpret_cast<const float4*>(rs);
            float4* rd4 = reinterpret_cast<float4*>(rd);
            for (int i = tid; i < n4; i += stride) rd4[i] = rs4[i];
        } else {
            for (int i = tid; i < hcn; i += stride) rd[i] = rs[i];
        }
    }

    if (mixed_src != nullptr && mixed_dst != nullptr) {
        const float* ms = mixed_src + static_cast<size_t>(src_row) * static_cast<size_t>(n_embd);
        float* md = mixed_dst + static_cast<size_t>(slot) * static_cast<size_t>(n_embd);
        const bool aligned16 = (((reinterpret_cast<uintptr_t>(ms) | reinterpret_cast<uintptr_t>(md)) & 15u) == 0u);
        if ((n_embd & 3) == 0 && aligned16) {
            const int n4 = n_embd >> 2;
            const float4* ms4 = reinterpret_cast<const float4*>(ms);
            float4* md4 = reinterpret_cast<float4*>(md);
            for (int i = tid; i < n4; i += stride) md4[i] = ms4[i];
        } else {
            for (int i = tid; i < n_embd; i += stride) md[i] = ms[i];
        }
    }

    if (inj_src != nullptr && inj_dst != nullptr) {
        if (tid < hc) {
            inj_dst[static_cast<size_t>(slot) * static_cast<size_t>(hc) + tid] =
                inj_src[static_cast<size_t>(src_row) * static_cast<size_t>(hc) + tid];
        }
    }

    if (xq_src != nullptr && xq_dst != nullptr && q8_row_bytes > 0) {
        const uint8_t* xs = xq_src + static_cast<size_t>(src_row) * static_cast<size_t>(q8_row_bytes);
        uint8_t* xd = xq_dst + static_cast<size_t>(slot) * static_cast<size_t>(q8_row_bytes);
        const bool aligned4 = (((reinterpret_cast<uintptr_t>(xs) | reinterpret_cast<uintptr_t>(xd)) & 3u) == 0u);
        if ((q8_row_bytes & 3) == 0 && aligned4) {
            const int nw = q8_row_bytes >> 2;
            const uint32_t* xsw = reinterpret_cast<const uint32_t*>(xs);
            uint32_t* xdw = reinterpret_cast<uint32_t*>(xd);
            for (int i = tid; i < nw; i += stride) xdw[i] = xsw[i];
        } else {
            for (int i = tid; i < q8_row_bytes; i += stride) xd[i] = xs[i];
        }
    }
}

// Store ephemeral `(kcur, vcur)` of chained draft step `draft_step` (`0..max_draft_kv-1`)
// into private per-slot FP32 scratch — ZERO writes to committed `QsaState st_`.
__global__ void __launch_bounds__(256, 4)
mtp_draft_kv_store_agx_kernel(const float* __restrict__ kcur,
                              const float* __restrict__ vcur,
                              float* __restrict__ draft_k,
                              float* __restrict__ draft_v,
                              int draft_step, int max_draft_kv, int kv_row_floats) {
    const int slot = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);

    const float* ks = kcur + static_cast<size_t>(slot) * static_cast<size_t>(kv_row_floats);
    const float* vs = vcur + static_cast<size_t>(slot) * static_cast<size_t>(kv_row_floats);
    const size_t dst_row = static_cast<size_t>(slot) * static_cast<size_t>(max_draft_kv) +
                           static_cast<size_t>(draft_step);
    float* kd = draft_k + dst_row * static_cast<size_t>(kv_row_floats);
    float* vd = draft_v + dst_row * static_cast<size_t>(kv_row_floats);

    const bool aligned16 =
        (((reinterpret_cast<uintptr_t>(ks) | reinterpret_cast<uintptr_t>(vs) |
           reinterpret_cast<uintptr_t>(kd) | reinterpret_cast<uintptr_t>(vd)) & 15u) == 0u);
    if ((kv_row_floats & 3) == 0 && aligned16) {
        const int n4 = kv_row_floats >> 2;
        const float4* ks4 = reinterpret_cast<const float4*>(ks);
        const float4* vs4 = reinterpret_cast<const float4*>(vs);
        float4* kd4 = reinterpret_cast<float4*>(kd);
        float4* vd4 = reinterpret_cast<float4*>(vd);
        for (int i = tid; i < n4; i += stride) {
            kd4[i] = ks4[i];
            vd4[i] = vs4[i];
        }
    } else {
        for (int i = tid; i < kv_row_floats; i += stride) {
            kd[i] = ks[i];
            vd[i] = vs[i];
        }
    }
}

// Exact FlashDecoding online log-sum-exp merge of `n_draft_kv` (`1..7`) ephemeral draft KV cells
// into committed attention output `attn[n_q, n_head, head_dim]` using `(part_m, part_l)` left in
// `scratch` by `qsa_decode_attn_{batch,slots,slots_indirect}`. Zero local arrays -> 0 spills.
__global__ void __launch_bounds__(256, 2)
mtp_draft_kv_lse_merge_agx_kernel(const float* __restrict__ q,
                                  const float* __restrict__ draft_k,
                                  const float* __restrict__ draft_v,
                                  const float* __restrict__ part_m,
                                  const float* __restrict__ part_l,
                                  const int32_t* __restrict__ steps_c,
                                  float* __restrict__ attn,
                                  int n_head, int n_kv_heads, int head_dim,
                                  int n_chunks, long long scratch_stride,
                                  int n_draft_kv, int max_draft_kv, int slot_offset,
                                  float scale) {
    const int h = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    const int lane = d & 31;
    const int warp = d >> 5;

    const int G = n_head / n_kv_heads;
    const int kvh = h / G;
    const int hl = h % G;

    __shared__ float s_warp[8];
    __shared__ float s_scores[8];
    __shared__ float s_mc;
    __shared__ float s_lc;

    // 1. Cooperative 256-thread reduction of committed (M_c, L_c) across active chunks [0..n_act-1].
    const int width = __ldg(steps_c + static_cast<size_t>(m) * 4u + 3u);
    const int n_act = (width > 0) ? min(n_chunks, (width - 1) / 64 + 1) : 0;
    const size_t base = static_cast<size_t>(m) * static_cast<size_t>(scratch_stride) +
                        static_cast<size_t>(kvh) * static_cast<size_t>(n_chunks) * static_cast<size_t>(G) +
                        static_cast<size_t>(hl);
    const float* pm = part_m + base;
    const float* pl = part_l + base;

    float loc_m = -FLT_MAX;
    for (int c = d; c < n_act; c += 256) {
        loc_m = fmaxf(loc_m, __ldg(pm + static_cast<size_t>(c) * static_cast<size_t>(G)));
    }
    loc_m = mtp_warp_max(loc_m);
    if (lane == 0) s_warp[warp] = loc_m;
    __syncthreads();
    if (warp == 0) {
        float wmax = (lane < 8) ? s_warp[lane] : -FLT_MAX;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffffu, wmax, off));
        }
        if (lane == 0) s_mc = wmax;
    }
    __syncthreads();
    const float M_c = s_mc;

    float loc_l = 0.0f;
    if (M_c > -FLT_MAX) {
        for (int c = d; c < n_act; c += 256) {
            const float mv = __ldg(pm + static_cast<size_t>(c) * static_cast<size_t>(G));
            if (mv > -FLT_MAX) {
                loc_l = fmaf(__ldg(pl + static_cast<size_t>(c) * static_cast<size_t>(G)),
                             __expf(mv - M_c), loc_l);
            }
        }
    }
    loc_l = mtp_warp_sum(loc_l);
    if (lane == 0) s_warp[warp] = loc_l;
    __syncthreads();
    if (warp == 0) {
        float wsum = (lane < 8) ? s_warp[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            wsum += __shfl_xor_sync(0xffffffffu, wsum, off);
        }
        if (lane == 0) s_lc = wsum;
    }
    __syncthreads();
    const float L_c = s_lc;

    // 2. Compute exact Q . K_draft scores for ephemeral draft cells k = 0 .. n_draft_kv - 1.
    const size_t q_off = (static_cast<size_t>(m) * static_cast<size_t>(n_head) + static_cast<size_t>(h)) *
                         static_cast<size_t>(head_dim);
    const float q_val = (d < head_dim) ? q[q_off + d] : 0.0f;
    const int slot = slot_offset + m;
    const size_t kv_stride = static_cast<size_t>(n_kv_heads) * static_cast<size_t>(head_dim);

    for (int k = 0; k < n_draft_kv; ++k) {
        const size_t kv_off = (static_cast<size_t>(slot) * static_cast<size_t>(max_draft_kv) + static_cast<size_t>(k)) *
                                  kv_stride +
                              static_cast<size_t>(kvh) * static_cast<size_t>(head_dim);
        const float kv = (d < head_dim) ? draft_k[kv_off + d] : 0.0f;
        float dot = mtp_warp_sum(q_val * kv);
        if (lane == 0) s_warp[warp] = dot;
        __syncthreads();
        if (warp == 0) {
            float dsum = (lane < 8) ? s_warp[lane] : 0.0f;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                dsum += __shfl_xor_sync(0xffffffffu, dsum, off);
            }
            if (lane == 0) s_scores[k] = dsum * scale;
        }
        __syncthreads();
    }

    // 3. Exact FlashDecoding online LSE rescaling across committed + ephemeral draft KV.
    float M_all = M_c;
    for (int k = 0; k < n_draft_kv; ++k) {
        M_all = fmaxf(M_all, s_scores[k]);
    }
    const float w_c = (L_c > 0.0f && M_c > -FLT_MAX) ? (L_c * __expf(M_c - M_all)) : 0.0f;
    float L_all = w_c;
    float out_d = (w_c > 0.0f && d < head_dim) ? (w_c * attn[q_off + d]) : 0.0f;

    for (int k = 0; k < n_draft_kv; ++k) {
        const float p_k = __expf(s_scores[k] - M_all);
        L_all += p_k;
        if (d < head_dim) {
            const size_t kv_off = (static_cast<size_t>(slot) * static_cast<size_t>(max_draft_kv) + static_cast<size_t>(k)) *
                                      kv_stride +
                                  static_cast<size_t>(kvh) * static_cast<size_t>(head_dim);
            out_d = fmaf(p_k, draft_v[kv_off + d], out_d);
        }
    }

    if (d < head_dim) {
        attn[q_off + d] = (L_all > 0.0f) ? (out_d / L_all) : 0.0f;
    }
}

}  // namespace

void mtp_compact_accepted_rows_agx(const int32_t* acc_idx_d, int n_slots,
                                   const float* R_src, const float* inj_src,
                                   const float* mixed_src, const uint8_t* xq_src,
                                   float* R_dst, float* inj_dst,
                                   float* mixed_dst, uint8_t* xq_dst,
                                   int hcn, int hc, int n_embd, int q8_row_bytes,
                                   void* stream) noexcept {
    if (acc_idx_d == nullptr || n_slots <= 0) return;
    const dim3 grid(4u, static_cast<unsigned>(n_slots), 1u);
    mtp_compact_accepted_rows_agx_kernel<<<grid, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        acc_idx_d, R_src, inj_src, mixed_src, xq_src,
        R_dst, inj_dst, mixed_dst, xq_dst,
        hcn, hc, n_embd, q8_row_bytes);
}

void mtp_draft_kv_store_agx(const float* kcur, const float* vcur,
                            float* draft_k, float* draft_v,
                            int n_slots, int draft_step, int max_draft_kv,
                            int kv_row_floats, void* stream) noexcept {
    if (kcur == nullptr || vcur == nullptr || draft_k == nullptr || draft_v == nullptr ||
        n_slots <= 0 || draft_step < 0 || draft_step >= max_draft_kv || kv_row_floats <= 0) {
        return;
    }
    const dim3 grid(2u, static_cast<unsigned>(n_slots), 1u);
    mtp_draft_kv_store_agx_kernel<<<grid, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        kcur, vcur, draft_k, draft_v, draft_step, max_draft_kv, kv_row_floats);
}

void mtp_draft_kv_lse_merge_agx(const float* q, const float* draft_k, const float* draft_v,
                                const float* scratch, const int32_t* steps_c, float* attn,
                                int n_q, int n_head, int n_kv_heads, int head_dim,
                                int n_chunks, long long scratch_stride,
                                int n_draft_kv, int max_draft_kv, int slot_offset,
                                void* stream) noexcept {
    if (q == nullptr || draft_k == nullptr || draft_v == nullptr || scratch == nullptr ||
        steps_c == nullptr || attn == nullptr || n_q <= 0 || n_head <= 0 || n_kv_heads <= 0 ||
        n_head < n_kv_heads || (n_head % n_kv_heads) != 0 ||
        head_dim <= 0 || head_dim > 256 || n_chunks <= 0 || n_draft_kv <= 0 ||
        n_draft_kv > kMtpMergedMaxDraftKv || n_draft_kv > max_draft_kv) {
        return;
    }
    const float* part_m = scratch + static_cast<size_t>(n_chunks) * static_cast<size_t>(n_head) *
                                        static_cast<size_t>(head_dim);
    const float* part_l = part_m + static_cast<size_t>(n_chunks) * static_cast<size_t>(n_head);
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const dim3 grid(static_cast<unsigned>(n_head), static_cast<unsigned>(n_q), 1u);
    mtp_draft_kv_lse_merge_agx_kernel<<<grid, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        q, draft_k, draft_v, part_m, part_l, steps_c, attn,
        n_head, n_kv_heads, head_dim, n_chunks, scratch_stride,
        n_draft_kv, max_draft_kv, slot_offset, scale);
}

}  // namespace strata::agx::cuda
