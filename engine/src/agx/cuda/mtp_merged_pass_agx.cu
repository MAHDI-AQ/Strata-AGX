// src/agx/cuda/mtp_merged_pass_agx.cu - Zero-reg-spill CUDA sidecar kernels for Merged
// Single-Pass blk.40 MTP Verify Catch-Up + First Draft Step & Ephemeral Draft-KV LSE Merge.
//
// Compiled as standalone `-rdc=false` TU inside `strata_kernels` (WITHOUT `-use_fast_math`,
// matching `qsa_decode_attn.cu`'s `__expf` merge precision while keeping strict IEEE division).
// Zero ptxas reg-spills across sm_86 and sm_89; 100% CUDA-Graph capturable.

#include "strata/agx/mtp_merged_pass.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"

#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>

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
// `[0..n_slots-1]` rest inputs. Disjoint src/dst buffers -> zero race, zero host sync, 0 B ptxas reg-spills.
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
// `scratch` by `qsa_decode_attn_{batch,slots,slots_indirect}`. Zero local arrays -> 0 B ptxas reg-spills.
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

// Exact mirror of `kv_q4.cu`'s `q4_group` & `q4_store` (WITHOUT `-use_fast_math`, 0.0-ULP / memcmp==0
// parity against `kv_append_q4_steps` and `kv_append_q4_indirect`, 0 B ptxas reg-spills on sm_86 & sm_89).
__device__ __forceinline__ uint16_t mtp_q4_group(float x, uint8_t& byte) {
    float amax = fabsf(x), mval = x;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float a = __shfl_xor_sync(0xffffffffu, amax, o);
        const float v = __shfl_xor_sync(0xffffffffu, mval, o);
        if (a > amax || (a == amax && v > mval)) { amax = a; mval = v; }
    }
    const float d = mval / -8.0f;
    const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
    const int q = __float2int_rz(x * id + 8.5f);
    const uint8_t qc = static_cast<uint8_t>(q < 0 ? 0 : (q > 15 ? 15 : q));
    const uint8_t qhi = __shfl_down_sync(0xffffffffu, qc, 16);
    byte = static_cast<uint8_t>(qc | (qhi << 4));
    return strata::kernels::f16_from_f32(d);
}

__device__ __forceinline__ void mtp_q4_store(uint8_t* pool, long long row, int b, int lane,
                                             uint16_t d, uint8_t byte) {
    strata::kernels::block_q4_0* blk =
        reinterpret_cast<strata::kernels::block_q4_0*>(
            pool + row * static_cast<long long>(sizeof(strata::kernels::block_q4_0)) * 8ll) + b;
    if (lane == 0) blk->d = d;
    if (lane < 16) blk->qs[lane] = byte;
}

// Single-launch indirect Q4_0 KV append across `n_tokens` front rows with optional device-mapped
// host-mirror writes in identity logical layout `((pos / page_size) * kv_heads + h) * page_size + (pos % page_size)`.
__global__ void kv_append_q4_indirect_host_agx_kernel(
    const strata::kernels::QsaAttnPools* __restrict__ pools_d,
    const MtpIndirectHostQ4* __restrict__ host_d,
    const int32_t* __restrict__ steps, int step_stride,
    const float* __restrict__ kcur, const float* __restrict__ vcur,
    int cur_stride, int kv_heads, int head_dim, int page_size, int n_tokens) {
    const int step_idx = static_cast<int>(blockIdx.z >> 1);
    if (step_idx >= n_tokens) return;
    const bool is_v = (blockIdx.z & 1u) != 0u;
    const long long pos = static_cast<long long>(
        __ldg(steps + static_cast<long long>(step_idx) * step_stride + strata::kernels::kStepPos));
    if (pos < 0) return;

    const strata::kernels::QsaAttnPools p = pools_d[step_idx];
    const int h = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    const int t = static_cast<int>(threadIdx.x);
    const long long step_off = static_cast<long long>(step_idx) * cur_stride;
    const float x = (is_v ? vcur : kcur)[step_off + static_cast<long long>(h) * head_dim +
                                         b * strata::kernels::QK4_0 + t];
    uint8_t byte = 0;
    const uint16_t d = mtp_q4_group(x, byte);

    const long long page_idx = pos / page_size;
    const long long page_off = pos % page_size;
    const long long page = static_cast<long long>(p.page_table[page_idx]);
    if (page >= 0) {
        uint8_t* dst = const_cast<uint8_t*>(is_v ? p.v_q4 : p.k_q4);
        if (dst != nullptr) {
            mtp_q4_store(dst, (page * kv_heads + h) * page_size + page_off, b, t, d, byte);
        }
    }
    if (host_d != nullptr) {
        const MtpIndirectHostQ4 hp = host_d[step_idx];
        if (hp.k_q4 != nullptr) {
            uint8_t* hdst = is_v ? hp.v_q4 : hp.k_q4;
            if (hdst != nullptr) {
                mtp_q4_store(hdst, (page_idx * kv_heads + h) * page_size + page_off, b, t, d, byte);
            }
        }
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
    if (acc_idx_d == nullptr || n_slots <= 0 || n_slots > 65535 ||
        hcn < 0 || hc < 0 || n_embd < 0 || q8_row_bytes < 0) {
        return;
    }
    if ((reinterpret_cast<uintptr_t>(acc_idx_d) & 3u) != 0u) return;
    const dim3 grid(4u, static_cast<unsigned>(n_slots), 1u);
    mtp_compact_accepted_rows_agx_kernel<<<grid, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        acc_idx_d, R_src, inj_src, mixed_src, xq_src,
        R_dst, inj_dst, mixed_dst, xq_dst,
        hcn, hc, n_embd, q8_row_bytes);
    if (const cudaError_t err = cudaGetLastError(); err != cudaSuccess) {
        std::fprintf(stderr, "[strata-agx] mtp_compact_accepted_rows_agx launch failed: %s\n",
                     cudaGetErrorString(err));
    }
}

void mtp_draft_kv_store_agx(const float* kcur, const float* vcur,
                            float* draft_k, float* draft_v,
                            int n_slots, int draft_step, int max_draft_kv,
                            int kv_row_floats, void* stream) noexcept {
    if (kcur == nullptr || vcur == nullptr || draft_k == nullptr || draft_v == nullptr ||
        n_slots <= 0 || n_slots > 65535 || draft_step < 0 || draft_step >= max_draft_kv ||
        kv_row_floats <= 0) {
        return;
    }
    const dim3 grid(2u, static_cast<unsigned>(n_slots), 1u);
    mtp_draft_kv_store_agx_kernel<<<grid, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        kcur, vcur, draft_k, draft_v, draft_step, max_draft_kv, kv_row_floats);
    if (const cudaError_t err = cudaGetLastError(); err != cudaSuccess) {
        std::fprintf(stderr, "[strata-agx] mtp_draft_kv_store_agx launch failed: %s\n",
                     cudaGetErrorString(err));
    }
}

void mtp_draft_kv_lse_merge_agx(const float* q, const float* draft_k, const float* draft_v,
                                const float* scratch, const int32_t* steps_c, float* attn,
                                int n_q, int n_head, int n_kv_heads, int head_dim,
                                int n_chunks, long long scratch_stride,
                                int n_draft_kv, int max_draft_kv, int slot_offset,
                                void* stream) noexcept {
    if (q == nullptr || draft_k == nullptr || draft_v == nullptr || scratch == nullptr ||
        steps_c == nullptr || attn == nullptr || n_q <= 0 || n_q > 65535 ||
        n_head <= 0 || n_kv_heads <= 0 || n_head < n_kv_heads || (n_head % n_kv_heads) != 0 ||
        head_dim <= 0 || head_dim > 256 || n_chunks <= 0 || scratch_stride <= 0 ||
        slot_offset < 0 || n_draft_kv <= 0 ||
        n_draft_kv > kMtpMergedMaxDraftKv || n_draft_kv > max_draft_kv) {
        return;
    }
    if ((reinterpret_cast<uintptr_t>(steps_c) & 3u) != 0u) return;
    const float* part_m = scratch + static_cast<size_t>(n_chunks) * static_cast<size_t>(n_head) *
                                        static_cast<size_t>(head_dim);
    const float* part_l = part_m + static_cast<size_t>(n_chunks) * static_cast<size_t>(n_head);
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const dim3 grid(static_cast<unsigned>(n_head), static_cast<unsigned>(n_q), 1u);
    mtp_draft_kv_lse_merge_agx_kernel<<<grid, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        q, draft_k, draft_v, part_m, part_l, steps_c, attn,
        n_head, n_kv_heads, head_dim, n_chunks, scratch_stride,
        n_draft_kv, max_draft_kv, slot_offset, scale);
    if (const cudaError_t err = cudaGetLastError(); err != cudaSuccess) {
        std::fprintf(stderr, "[strata-agx] mtp_draft_kv_lse_merge_agx launch failed: %s\n",
                     cudaGetErrorString(err));
    }
}

void kv_append_q4_indirect_host_agx(const strata::kernels::QsaAttnPools* pools_d,
                                    const MtpIndirectHostQ4* host_d,
                                    const int32_t* steps, int step_stride,
                                    const float* kcur, const float* vcur,
                                    int cur_stride, int n_tokens,
                                    const strata::kernels::QsaShapes& s,
                                    void* stream) noexcept {
    if (n_tokens <= 0 || n_tokens > 32767 || pools_d == nullptr || steps == nullptr ||
        kcur == nullptr || vcur == nullptr || step_stride <= 0 ||
        s.head_dim != 256 || s.n_head_kv <= 0 || s.page_size <= 0 ||
        cur_stride < static_cast<int>(s.n_head_kv * s.head_dim)) {
        return;
    }
    if ((reinterpret_cast<uintptr_t>(steps) & 3u) != 0u) return;
    const dim3 grid(static_cast<unsigned>(s.n_head_kv),
                    static_cast<unsigned>(s.head_dim / strata::kernels::QK4_0),
                    static_cast<unsigned>(n_tokens * 2));
    kv_append_q4_indirect_host_agx_kernel<<<grid, 32u, 0, static_cast<cudaStream_t>(stream)>>>(
        pools_d, host_d, steps, step_stride, kcur, vcur, cur_stride,
        static_cast<int>(s.n_head_kv), static_cast<int>(s.head_dim),
        static_cast<int>(s.page_size), n_tokens);
    if (const cudaError_t err = cudaGetLastError(); err != cudaSuccess) {
        std::fprintf(stderr, "[strata-agx] kv_append_q4_indirect_host_agx launch failed: %s\n",
                     cudaGetErrorString(err));
    }
}

}  // namespace strata::agx::cuda
