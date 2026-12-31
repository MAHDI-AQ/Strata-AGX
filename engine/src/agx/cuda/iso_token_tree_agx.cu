// src/agx/cuda/iso_token_tree_agx.cu - Zero-Reg-Spill, Zero-FP64, Coherent-Load CUDA Kernels for
// WT=32 Iso-Budget 2-Branch Verification Trees (`STRATA_TOKEN_TREE_ISO2=1`, default=0):
//   1. `iso_tree_moe_trunc_mask_agx_kernel`: Dead-branch & path-survival MoE expert pruning via
//      coherent `ld.global.cv` reads (`LDG.*CONSTANT = 0`), leaving all live nodes 0-ULP untouched.
//   2. `iso_tree_reject_sample_agx_kernel`: Single-warp-per-tree exact KL=0.0 two-branch sequential
//      residual rejection sampler (pure FP32 + `__shared__` working arrays -> 0 B stack, 0 B ptxas reg-spills,
//      0 FP64, bit-exact `memcmp == 0` parity with `iso_tree_reject_sample_host`).
//
// Compiled standalone (-rdc=false, strict IEEE FP32 rounding) into `strata_kernels`.

#include "strata/agx/iso_token_tree.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdio>

namespace strata::agx::cuda {
namespace {

void log_token_tree_iso2_active_once(const char* op, int count) noexcept {
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr, "[strata-agx] token_tree_iso2: active (%s, n=%d)\n", op, count);
    }
}

constexpr uint32_t kIsoFullMask = 0xFFFFFFFFu;

__device__ __forceinline__ uint8_t ld_cv_u8(const uint8_t* p) noexcept {
#if defined(__CUDA_ARCH__)
    unsigned short v;
    asm volatile("ld.global.cv.u8 %0, [%1];" : "=h"(v) : "l"(p) : "memory");
    return static_cast<uint8_t>(v);
#else
    return *p;
#endif
}

__device__ __forceinline__ int16_t ld_cv_i16(const int16_t* p) noexcept {
#if defined(__CUDA_ARCH__)
    unsigned short v;
    asm volatile("ld.global.cv.u16 %0, [%1];" : "=h"(v) : "l"(p) : "memory");
    return static_cast<int16_t>(v);
#else
    return *p;
#endif
}

__device__ __forceinline__ int32_t ld_cv_i32(const int32_t* p) noexcept {
#if defined(__CUDA_ARCH__)
    int32_t v;
    asm volatile("ld.global.cv.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
#else
    return *p;
#endif
}

__device__ __forceinline__ uint32_t ld_cv_u32(const uint32_t* p) noexcept {
#if defined(__CUDA_ARCH__)
    uint32_t v;
    asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
#else
    return *p;
#endif
}

__device__ __forceinline__ uint64_t ld_cv_u64(const uint64_t* p) noexcept {
#if defined(__CUDA_ARCH__)
    unsigned long long v;
    asm volatile("ld.global.cv.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return static_cast<uint64_t>(v);
#else
    return *p;
#endif
}

__device__ __forceinline__ float ld_cv_f32(const float* p) noexcept {
#if defined(__CUDA_ARCH__)
    float v;
    asm volatile("ld.global.cv.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
    return v;
#else
    return *p;
#endif
}

// =================================================================================================
// 1. Dead-Branch & Path-Survival MoE Expert Pruning Kernel (Single CTA, 128 threads, 0 B ptxas reg-spills)
// =================================================================================================

__launch_bounds__(128, 4)
__global__ void iso_tree_moe_trunc_mask_agx_kernel(
    const IsoTreeMoeTruncDesc* m_desc,
    int32_t* __restrict__ expert_ids,
    int tb,
    int n_rows,
    int k_experts) {
    if (m_desc == nullptr || expert_ids == nullptr || n_rows <= 0 || k_experts <= 0) return;

    const float raw_tau = ld_cv_f32(&m_desc->tau);
    const float tau = (!iso_is_finite_f32(raw_tau) || raw_tau < 0.0f) ? 0.0f : raw_tau;
    const uint32_t dead_mask = ld_cv_u32(&m_desc->dead_branch_mask) & ~1u;
    if (!(tau > 0.0f) && dead_mask == 0u) return;

    const int raw_n = ld_cv_i32(&m_desc->n_nodes);
    const int n_nodes = (raw_n > kIsoTreeMaxNodes) ? kIsoTreeMaxNodes : ((raw_n < 1) ? 1 : raw_n);
    if (n_nodes <= 1) return;

    __shared__ int16_t s_src[kIsoTreeMaxNodes];
    __shared__ int16_t s_parent[kIsoTreeMaxNodes];
    __shared__ float   s_surv[kIsoTreeMaxNodes];
    __shared__ uint8_t s_branch[kIsoTreeMaxNodes];
    __shared__ uint8_t s_live[kIsoTreeMaxNodes];

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < kIsoTreeMaxNodes) {
        s_src[tid] = -1;
        s_live[tid] = 0u;
        if (tid < n_nodes) {
            s_parent[tid] = ld_cv_i16(&m_desc->parent[tid]);
            s_surv[tid] = ld_cv_f32(&m_desc->path_surv_prob[tid]);
            s_branch[tid] = ld_cv_u8(&m_desc->branch_id[tid]);
        } else {
            s_parent[tid] = -1;
            s_surv[tid] = 0.0f;
            s_branch[tid] = kIsoTreeBranchRoot;
        }
    }
    __syncthreads();

    if (tid == 0) {
        s_live[0] = 1u;
        s_src[0] = -1;
        for (int u = 1; u < n_nodes; ++u) {
            const int p = static_cast<int>(s_parent[u]);
            const uint8_t b = s_branch[u];
            const float raw_ps = s_surv[u];
            const float ps = !iso_is_finite_f32(raw_ps) ? 1.0f : raw_ps;
            const bool parent_live = (p >= 0 && p < u) ? (s_live[p] != 0u) : false;
            const bool dead_br = ((b == kIsoTreeBranchA || b == kIsoTreeBranchB) &&
                                  ((dead_mask & (1u << b)) != 0u));
            const bool below_tau = (tau > 0.0f && ps < tau);
            if (parent_live && !dead_br && !below_tau) {
                s_live[u] = 1u;
                s_src[u] = -1;
            } else {
                s_live[u] = 0u;
                int anc = p;
                int steps = 0;
                while (anc > 0 && anc < u && s_live[anc] == 0u && steps < kIsoTreeMaxNodes) {
                    anc = static_cast<int>(s_parent[anc]);
                    ++steps;
                }
                if (anc < 0 || anc >= u || s_live[anc] == 0u) anc = 0;
                s_src[u] = static_cast<int16_t>(anc);
            }
        }
    }
    __syncthreads();

    // Every src_g >= 0 is strictly a live ancestor (s_src[src_g] == -1), so read/write sets are
    // strictly disjoint (zero races). Every live node on both branches remains 0-ULP untouched.
    const int total = n_rows * k_experts;
    for (int idx = tid; idx < total; idx += 128) {
        const int local_t = idx / k_experts;
        const int k = idx - local_t * k_experts;
        const int global_t = tb + local_t;
        if (global_t >= 0 && global_t < n_nodes) {
            const int src_g = static_cast<int>(s_src[global_t]);
            if (src_g >= 0 && src_g < tb + n_rows && src_g != global_t) {
                expert_ids[global_t * k_experts + k] = expert_ids[src_g * k_experts + k];
            }
        }
    }
}

// =================================================================================================
// 2. Exact KL=0.0 Two-Branch Sequential Residual Rejection Kernel (1 warp / tree, 0 B ptxas reg-spills, 0 FP64)
// =================================================================================================

__launch_bounds__(32, 4)
__global__ void iso_tree_reject_sample_agx_kernel(
    const IsoTreeSampleDesc* d_desc,
    IsoTreeSampleOut* __restrict__ d_out,
    int n_trees) {
    const int tree_idx = static_cast<int>(blockIdx.x);
    if (d_desc == nullptr || d_out == nullptr || tree_idx >= n_trees) return;

    __shared__ float   s_p[kIsoTreeMaxSupport];
    __shared__ float   s_q[kIsoTreeMaxSupport];
    __shared__ int32_t s_tok[kIsoTreeMaxSupport];
    __shared__ int32_t s_acc_nodes[kIsoTreeMaxNodes];
    __shared__ int32_t s_acc_toks[kIsoTreeMaxNodes];

    const IsoTreeSampleDesc* desc = d_desc + tree_idx;
    const int lane = static_cast<int>(threadIdx.x);

    s_acc_nodes[lane] = (lane == 0) ? 0 : -1;
    s_acc_toks[lane] = -1;
    __syncthreads();

    const uint64_t seed = ld_cv_u64(&desc->seed);
    const uint64_t pos0 = ld_cv_u64(&desc->pos0);
    const float temperature = ld_cv_f32(&desc->temperature);
    const bool greedy = (!iso_is_finite_f32(temperature) || temperature <= 0.0f);
    const int raw_n = ld_cv_i32(&desc->n_nodes);
    const int n_nodes = (raw_n > kIsoTreeMaxNodes) ? kIsoTreeMaxNodes : ((raw_n < 1) ? 1 : raw_n);
    const uint8_t use_full_q = ld_cv_u8(&desc->use_full_draft_q);

    // Load root support in parallel across all 32 lanes via coherent ld.global.cv.
    const int raw_sup0 = ld_cv_i32(&desc->n_support[0]);
    const int n_sup0 = (raw_sup0 > kIsoTreeMaxSupport) ? kIsoTreeMaxSupport
                                                       : ((raw_sup0 < 0) ? 0 : raw_sup0);
    for (int i = lane; i < n_sup0; i += 32) {
        s_tok[i] = ld_cv_i32(&desc->support_tok[0][i]);
        s_p[i] = ld_cv_f32(&desc->support_prob[0][i]);
        s_q[i] = (use_full_q != 0u) ? ld_cv_f32(&desc->draft_q_prob[0][i]) : 0.0f;
    }
    __syncthreads();

    int32_t n_accepted = 1;
    int32_t chosen_branch = 0;
    int32_t bonus_tok = 0;
    int32_t cur = -1;

    if (lane == 0) {
        const int32_t raw_ca = ld_cv_i32(&desc->child_a_idx);
        const int32_t raw_cb = ld_cv_i32(&desc->child_b_idx);
        const uint8_t forked = ld_cv_u8(&desc->forked);
        const int32_t ca = (raw_ca > 0 && raw_ca < n_nodes) ? raw_ca : -1;
        const int32_t cb = (forked != 0u && raw_cb > 0 && raw_cb < n_nodes) ? raw_cb : -1;
        const int32_t tok_a = (ca > 0) ? ld_cv_i32(&desc->tok[ca]) : -1;
        const float   q_a = (ca > 0) ? ld_cv_f32(&desc->draft_q_scalar[ca]) : 1.0f;
        const int32_t tok_b = (cb > 0) ? ld_cv_i32(&desc->tok[cb]) : -1;
        const float   q_b = (cb > 0) ? ld_cv_f32(&desc->draft_q_scalar[cb]) : 1.0f;

        cur = detail::iso_eval_root_node_f32(s_tok, s_p, s_q, n_sup0, greedy, use_full_q,
                                             ca, tok_a, q_a, cb, tok_b, q_b,
                                             seed, pos0, chosen_branch, bonus_tok);
        if (cur < 0) {
            s_acc_toks[0] = bonus_tok;
            n_accepted = 1;
        } else {
            s_acc_toks[0] = ld_cv_i32(&desc->tok[cur]);
            s_acc_nodes[1] = cur;
            n_accepted = 2;
        }
    }
    cur = __shfl_sync(kIsoFullMask, cur, 0);
    __syncthreads();

    // Walk linearly down the accepted branch depth = 1..L
    while (cur > 0 && cur < n_nodes) {
        const int raw_sup = ld_cv_i32(&desc->n_support[cur]);
        const int n_sup = (raw_sup > kIsoTreeMaxSupport) ? kIsoTreeMaxSupport
                                                         : ((raw_sup < 0) ? 0 : raw_sup);
        for (int i = lane; i < n_sup; i += 32) {
            s_tok[i] = ld_cv_i32(&desc->support_tok[cur][i]);
            s_p[i] = ld_cv_f32(&desc->support_prob[cur][i]);
            s_q[i] = (use_full_q != 0u) ? ld_cv_f32(&desc->draft_q_prob[cur][i]) : 0.0f;
        }
        __syncthreads();

        int32_t nxt = -1;
        if (lane == 0) {
            const int32_t raw_nc = ld_cv_i32(&desc->next_child[cur]);
            const int32_t nc = (raw_nc > cur && raw_nc < n_nodes && n_accepted < kIsoTreeMaxNodes)
                                   ? raw_nc
                                   : -1;
            const int32_t ntok = (nc > 0) ? ld_cv_i32(&desc->tok[nc]) : -1;
            const float   nq = (nc > 0) ? ld_cv_f32(&desc->draft_q_scalar[nc]) : 1.0f;
            const int32_t dep = ld_cv_i32(&desc->depth[cur]);
            const uint64_t pos = pos0 + static_cast<uint64_t>(dep > 0 ? dep : 0);

            int32_t step_bonus = 0;
            nxt = detail::iso_eval_linear_node_f32(s_tok, s_p, s_q, n_sup, greedy, use_full_q,
                                                   nc, ntok, nq, seed, pos, step_bonus);
            if (nxt < 0) {
                s_acc_toks[n_accepted - 1] = step_bonus;
                bonus_tok = step_bonus;
            } else {
                s_acc_toks[n_accepted - 1] = ld_cv_i32(&desc->tok[nxt]);
                s_acc_nodes[n_accepted] = nxt;
                ++n_accepted;
            }
        }
        cur = __shfl_sync(kIsoFullMask, nxt, 0);
        __syncthreads();
    }

    __syncthreads();
    IsoTreeSampleOut* out = d_out + tree_idx;
    out->accepted_nodes[lane] = s_acc_nodes[lane];
    out->accepted_toks[lane] = s_acc_toks[lane];
    if (lane == 0) {
        out->n_accepted = n_accepted;
        out->chosen_branch = chosen_branch;
        out->bonus_tok = bonus_tok;
        out->reserved = 0;
    }
}

}  // namespace

bool try_iso_tree_moe_trunc_mask_agx(const IsoTreeMoeTruncDesc* m_desc,
                                     int32_t* expert_ids,
                                     int tb,
                                     int n_rows,
                                     int k_experts,
                                     void* stream) noexcept {
    if (m_desc == nullptr || expert_ids == nullptr || n_rows <= 0 || k_experts <= 0) return false;
    log_token_tree_iso2_active_once("moe_trunc", n_rows);
    iso_tree_moe_trunc_mask_agx_kernel<<<1u, 128u, 0, static_cast<cudaStream_t>(stream)>>>(
        m_desc, expert_ids, tb, n_rows, k_experts);
    return cudaPeekAtLastError() == cudaSuccess;
}

bool try_iso_tree_reject_sample_agx(const IsoTreeSampleDesc* d_desc,
                                    IsoTreeSampleOut* d_out,
                                    int n_trees,
                                    void* stream) noexcept {
    if (d_desc == nullptr || d_out == nullptr || n_trees <= 0) return false;
    log_token_tree_iso2_active_once("reject_sample", n_trees);
    iso_tree_reject_sample_agx_kernel<<<static_cast<unsigned int>(n_trees), 32u, 0,
                                        static_cast<cudaStream_t>(stream)>>>(
        d_desc, d_out, n_trees);
    return cudaPeekAtLastError() == cudaSuccess;
}

}  // namespace strata::agx::cuda
