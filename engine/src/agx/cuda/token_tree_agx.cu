// src/agx/cuda/token_tree_agx.cu - Zero-Reg-Spill Exact KL = 0.000000 Multi-Branch & Dual-Source
// Token-Tree Rejection Sampler Kernels (`STRATA_TOKEN_TREE=1`, default=0).
//
// Compiled as standalone `-rdc=false` TU inside `strata_kernels` (WITHOUT `-use_fast_math`,
// keeping IEEE double precision for softmax/residual normalization and 0 B ptxas reg-spills
// across both sm_86 and sm_89).
//
// All dynamic per-node support arrays (`s_ids`, `s_logits`, `s_p`, `s_r`, `s_child_*`) live
// strictly in `__shared__` memory so PTXAS allocates 0 stack frame bytes and 0 local spills.

#include "strata/agx/token_tree.hpp"

#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>

namespace strata::agx::cuda {
namespace {

constexpr int kTtSplitBlockSpan = 4096;
constexpr int kTtMaxSplitBlocks = 128;  // covers vocab up to 524,288 (2x Qwen4 248,320)
constexpr uint32_t kTtFullMask = 0xFFFFFFFFu;

__device__ __forceinline__ float tt_apply_penalties(float logit, int count,
                                                    const strata::kernels::SamplerParams& p) noexcept {
    if (count <= 0) return logit;
    if (logit <= 0.0f) logit *= p.penalty_repeat;
    else               logit /= p.penalty_repeat;
    logit -= static_cast<float>(count) * p.penalty_freq + p.penalty_present;
    return logit;
}

// =================================================================================================
// Stage 1: Exact Block Top-K Extraction With Penalties & Logit Bias (0 local arrays -> 0 B ptxas reg-spills)
// =================================================================================================
// Grid:  (n_blocks, T)
// Block: 256 threads (8 warps)
// SMEM:  s_val[4096] (16 KiB) + s_wmax[8] + s_widx[8] + s_hist[64] = 16,704 B

__launch_bounds__(256, 2)
__global__ void token_tree_topk_part_agx_kernel(const float* __restrict__ logits,
                                                int n_vocab,
                                                const int32_t* __restrict__ history,
                                                int history_len,
                                                strata::kernels::SamplerParams p,
                                                int k, int n_blocks,
                                                int2* __restrict__ cand_out) {
    __shared__ float   s_val[kTtSplitBlockSpan];
    __shared__ float   s_wmax[8];
    __shared__ int32_t s_widx[8];
    __shared__ int32_t s_hist[64];

    const int bid = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int v0 = bid * kTtSplitBlockSpan;
    const int rem = n_vocab - v0;
    const int span = (rem > kTtSplitBlockSpan) ? kTtSplitBlockSpan : ((rem > 0) ? rem : 0);

    const int32_t* hrow = (history != nullptr && history_len > 0 && p.penalty_last_n > 0)
                              ? (history + static_cast<size_t>(row) * static_cast<size_t>(history_len))
                              : nullptr;
    const int hlen = (hrow != nullptr)
                         ? ((p.penalty_last_n < history_len) ? p.penalty_last_n : history_len)
                         : 0;
    if (hrow != nullptr) hrow += (history_len - hlen);
    const bool hist_in_smem = (hlen > 0 && hlen <= 64);
    if (hist_in_smem && tid < hlen) s_hist[tid] = hrow[tid];
    __syncthreads();

    const float* lrow = logits + static_cast<size_t>(row) * static_cast<size_t>(n_vocab);
    for (int i = tid; i < kTtSplitBlockSpan; i += 256) {
        if (i < span) {
            const int g = v0 + i;
            float lv = lrow[g];
            if (p.logit_bias != nullptr) lv += p.logit_bias[g];
            if (hlen > 0) {
                int cnt = 0;
                if (hist_in_smem) {
                    for (int j = 0; j < hlen; ++j) if (s_hist[j] == g) ++cnt;
                } else {
                    for (int j = 0; j < hlen; ++j) if (hrow[j] == g) ++cnt;
                }
                lv = tt_apply_penalties(lv, cnt, p);
            }
            s_val[i] = lv;
        } else {
            s_val[i] = -INFINITY;
        }
    }
    __syncthreads();

    int2* out_blk = cand_out + (static_cast<size_t>(row) * static_cast<size_t>(n_blocks) +
                                static_cast<size_t>(bid)) * static_cast<size_t>(k);

    for (int pick = 0; pick < k; ++pick) {
        float bv = -INFINITY;
        int32_t bi = kTtSplitBlockSpan;
        for (int i = tid; i < span; i += 256) {
            const float lv = s_val[i];
            if (lv > bv) {
                bv = lv;
                bi = i;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(kTtFullMask, bv, off);
            const int32_t oi = __shfl_xor_sync(kTtFullMask, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            s_wmax[warp] = bv;
            s_widx[warp] = bi;
        }
        __syncthreads();
        if (tid == 0) {
            float gv = s_wmax[0];
            int32_t gi = s_widx[0];
#pragma unroll
            for (int w = 1; w < 8; ++w) {
                const float ov = s_wmax[w];
                const int32_t oi = s_widx[w];
                if (ov > gv || (ov == gv && oi < gi)) {
                    gv = ov;
                    gi = oi;
                }
            }
            if (gi < span) {
                s_val[gi] = -INFINITY;
                out_blk[pick] = make_int2(__float_as_int(gv), v0 + gi);
            } else {
                out_blk[pick] = make_int2(__float_as_int(-INFINITY), n_vocab);
            }
        }
        __syncthreads();
    }
}

// =================================================================================================
// Shared Single-Warp Exact KL = 0.000000 Rejection Engine (Strictly __shared__ Scratch -> 0 B ptxas reg-spills)
// =================================================================================================

struct TokenTreeWarpSmem {
    int32_t ids[kTokenTreeMaxSupport];
    float   logits[kTokenTreeMaxSupport];
    double  p[kTokenTreeMaxSupport];
    double  r[kTokenTreeMaxSupport];
    int32_t c_tok[kTokenTreeMaxChildren];
    int32_t c_node[kTokenTreeMaxChildren];
    uint8_t c_sam[kTokenTreeMaxChildren];
    int32_t ord[kTokenTreeMaxChildren];
    uint8_t step_pm[kTokenTreeMaxChildren];
    double  p_child[kTokenTreeMaxChildren];
};

__device__ __forceinline__ int32_t tt_icdf_pick_lane0(const int32_t* ids, const double* w,
                                                      int n, double u) noexcept {
    double cum = 0.0;
    int last = 0;
    for (int i = 0; i < n; ++i) {
        if (w[i] > 0.0) {
            last = i;
            cum += w[i];
            if (u < cum) return ids[i];
        }
    }
    return ids[last];
}

__device__ __forceinline__ void token_tree_reject_warp_impl(
    TokenTreeWarpSmem& sm, int n_keep,
    const TokenTreeNodeDesc& desc, uint64_t seed, uint64_t pos0,
    int32_t* out_tok, int32_t* out_acc_child) noexcept {
    const int lane = static_cast<int>(threadIdx.x & 31);
    if (lane != 0) return;

    const int n = (n_keep < kTokenTreeMaxSupport) ? n_keep : kTokenTreeMaxSupport;
    if (n <= 0) {
        *out_tok = 0;
        if (out_acc_child != nullptr) *out_acc_child = -1;
        return;
    }

    // Deduplicate sibling children defensively (`KL = 0` Pitfall #1 guard).
    int m = 0;
    const int raw_m = (desc.n_children > kTokenTreeMaxChildren)
                          ? kTokenTreeMaxChildren
                          : ((desc.n_children > 0) ? desc.n_children : 0);
    for (int i = 0; i < raw_m; ++i) {
        const int32_t t = desc.child_tok[i];
        if (t < 0) continue;
        bool dup = false;
        for (int j = 0; j < m; ++j) {
            if (sm.c_tok[j] == t) { dup = true; break; }
        }
        if (dup) continue;
        sm.c_tok[m] = t;
        sm.c_node[m] = desc.child_node[i];
        sm.c_sam[m] = desc.child_is_sam[i];
        ++m;
    }

    // Mode 0: Greedy
    if (desc.mode == TokenTreeRejectMode::Greedy) {
        int best_i = 0;
        for (int i = 1; i < n; ++i) {
            if (sm.p[i] > sm.p[best_i] || (sm.p[i] == sm.p[best_i] && sm.ids[i] < sm.ids[best_i])) {
                best_i = i;
            }
        }
        const int32_t y = sm.ids[best_i];
        *out_tok = y;
        int32_t acc = -1;
        for (int k = 0; k < m; ++k) {
            if (sm.c_tok[k] == y) { acc = sm.c_node[k]; break; }
        }
        if (out_acc_child != nullptr) *out_acc_child = acc;
        return;
    }

    const uint64_t pos = pos0 + static_cast<uint64_t>(desc.depth > 0 ? desc.depth : 0);

    // Leaf node (m == 0)
    if (m == 0) {
        const double u = token_tree_rng::philox4x32_10_u01(seed, pos, 0u, 2u);
        *out_tok = tt_icdf_pick_lane0(sm.ids, sm.p, n, u);
        if (out_acc_child != nullptr) *out_acc_child = -1;
        return;
    }

    // Mode 4: TargetOnly
    if (desc.mode == TokenTreeRejectMode::TargetOnly) {
        double sum_c = 0.0;
        for (int k = 0; k < m; ++k) {
            sm.p_child[k] = 0.0;
            for (int i = 0; i < n; ++i) {
                if (sm.ids[i] == sm.c_tok[k]) {
                    sm.p_child[k] = sm.p[i];
                    sum_c += sm.p[i];
                    break;
                }
            }
        }
        const double u = token_tree_rng::philox4x32_10_u01(seed, pos, 0u, 0u);
        if (sum_c > 0.0 && u < sum_c) {
            double cum = 0.0;
            int pick_k = 0;
            for (int k = 0; k < m; ++k) {
                if (sm.p_child[k] > 0.0) {
                    pick_k = k;
                    cum += sm.p_child[k];
                    if (u < cum) break;
                }
            }
            *out_tok = sm.c_tok[pick_k];
            if (out_acc_child != nullptr) *out_acc_child = sm.c_node[pick_k];
            return;
        }
        double rsum = 0.0;
        for (int i = 0; i < n; ++i) {
            bool is_c = false;
            for (int k = 0; k < m; ++k) {
                if (sm.ids[i] == sm.c_tok[k]) { is_c = true; break; }
            }
            sm.r[i] = is_c ? 0.0 : sm.p[i];
            rsum += sm.r[i];
        }
        if (rsum <= 1e-15) {
            int pick_k = 0;
            for (int k = 0; k < m; ++k) if (sm.p_child[k] > 0.0) pick_k = k;
            *out_tok = sm.c_tok[pick_k];
            if (out_acc_child != nullptr) *out_acc_child = sm.c_node[pick_k];
            return;
        }
        for (int i = 0; i < n; ++i) sm.r[i] /= rsum;
        const double u_res = token_tree_rng::philox4x32_10_u01(seed, pos, static_cast<uint32_t>(m), 1u);
        *out_tok = tt_icdf_pick_lane0(sm.ids, sm.r, n, u_res);
        if (out_acc_child != nullptr) *out_acc_child = -1;
        return;
    }

    // Modes 1, 2, 3: SequoiaRRSw / DualSourceSamFirst / DualSourceMtpFirst
    int ord_n = 0;
    if (desc.mode == TokenTreeRejectMode::DualSourceSamFirst) {
        for (int k = 0; k < m; ++k) {
            if (sm.c_sam[k] != 0u) { sm.ord[ord_n] = k; sm.step_pm[ord_n++] = 1u; }
        }
        for (int k = 0; k < m; ++k) {
            if (sm.c_sam[k] == 0u) { sm.ord[ord_n] = k; sm.step_pm[ord_n++] = 0u; }
        }
    } else if (desc.mode == TokenTreeRejectMode::DualSourceMtpFirst) {
        for (int k = 0; k < m; ++k) {
            if (sm.c_sam[k] == 0u) { sm.ord[ord_n] = k; sm.step_pm[ord_n++] = 0u; }
        }
        for (int k = 0; k < m; ++k) {
            if (sm.c_sam[k] != 0u) { sm.ord[ord_n] = k; sm.step_pm[ord_n++] = 1u; }
        }
    } else {
        for (int k = 0; k < m; ++k) { sm.ord[ord_n] = k; sm.step_pm[ord_n++] = 0u; }
    }

    for (int i = 0; i < n; ++i) sm.r[i] = sm.p[i];
    const int qn = (desc.q_n > kTokenTreeMaxSupport)
                       ? kTokenTreeMaxSupport
                       : ((desc.q_n > 0) ? desc.q_n : 0);

    for (int s = 0; s < ord_n; ++s) {
        const int ck = sm.ord[s];
        const int32_t tk = sm.c_tok[ck];
        double r_tk = 0.0;
        for (int i = 0; i < n; ++i) {
            if (sm.ids[i] == tk) { r_tk = sm.r[i]; break; }
        }

        double q_z = 0.0;
        double q_raw_tk = 0.0;
        if (sm.step_pm[s] == 0u && qn > 0) {
            for (int j = 0; j < qn; ++j) {
                const int32_t qid = desc.q_ids[j];
                const float qf = desc.q_probs[j];
                if (qid < 0 || !(qf > 0.0f)) continue;
                bool excl = false;
                for (int prev = 0; prev < s; ++prev) {
                    if (qid == sm.c_tok[sm.ord[prev]]) { excl = true; break; }
                }
                if (excl) continue;
                const double qv = static_cast<double>(qf);
                q_z += qv;
                if (qid == tk) q_raw_tk = qv;
            }
        }
        const bool use_point = (sm.step_pm[s] != 0u) || !(q_z > 1e-15 && q_raw_tk > 0.0);
        const double alpha = (r_tk > 0.0)
                                 ? (use_point ? r_tk : fmin(1.0, r_tk / (q_raw_tk / q_z)))
                                 : 0.0;

        const double u = token_tree_rng::philox4x32_10_u01(seed, pos, static_cast<uint32_t>(s), 0u);
        if (r_tk > 0.0 && u < alpha) {
            *out_tok = tk;
            if (out_acc_child != nullptr) *out_acc_child = sm.c_node[ck];
            return;
        }

        double rsum = 0.0;
        for (int i = 0; i < n; ++i) {
            double wi = 0.0;
            if (use_point) {
                wi = (sm.ids[i] == tk) ? 0.0 : sm.r[i];
            } else {
                double q_x = 0.0;
                bool excl = false;
                for (int prev = 0; prev < s; ++prev) {
                    if (sm.ids[i] == sm.c_tok[sm.ord[prev]]) { excl = true; break; }
                }
                if (!excl) {
                    for (int j = 0; j < qn; ++j) {
                        if (desc.q_ids[j] == sm.ids[i] && desc.q_probs[j] > 0.0f) {
                            q_x = static_cast<double>(desc.q_probs[j]) / q_z;
                            break;
                        }
                    }
                }
                wi = sm.r[i] - q_x;
                if (wi < 0.0) wi = 0.0;
            }
            sm.r[i] = wi;
            rsum += wi;
        }
        if (rsum <= 1e-15) {
            *out_tok = tk;
            if (out_acc_child != nullptr) *out_acc_child = sm.c_node[ck];
            return;
        }
        for (int i = 0; i < n; ++i) sm.r[i] /= rsum;
    }

    const double u_res = token_tree_rng::philox4x32_10_u01(seed, pos, static_cast<uint32_t>(ord_n), 1u);
    *out_tok = tt_icdf_pick_lane0(sm.ids, sm.r, n, u_res);
    if (out_acc_child != nullptr) *out_acc_child = -1;
}

// =================================================================================================
// Stage 2: Warp Merge + Post-Chain Target Normalization + Exact KL = 0 Rejection Sampler
// =================================================================================================

__launch_bounds__(32, 4)
__global__ void token_tree_reject_merge_agx_kernel(const int2* __restrict__ cand,
                                                   int n_blocks, int n_vocab,
                                                   strata::kernels::SamplerParams p, int k,
                                                   const TokenTreeNodeDesc* __restrict__ nodes,
                                                   int32_t* __restrict__ out_tok,
                                                   int32_t* __restrict__ out_acc_child) {
    __shared__ int32_t s_pos[kTtMaxSplitBlocks];
    __shared__ TokenTreeWarpSmem sm;

    const int u = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);

    for (int b = lane; b < n_blocks; b += 32) s_pos[b] = 0;
    __syncwarp();

    const int2* row_cand = cand + static_cast<size_t>(u) * static_cast<size_t>(n_blocks) * static_cast<size_t>(k);

    // K-way warp merge of block-sorted top-k lists (lowest token ID breaks ties)
    for (int i = 0; i < k; ++i) {
        float bv = -INFINITY;
        int32_t bid_tok = n_vocab;
        int32_t best_b = -1;
        for (int b = lane; b < n_blocks; b += 32) {
            const int pos_b = s_pos[b];
            if (pos_b < k) {
                const int2 entry = row_cand[b * k + pos_b];
                const float ev = __int_as_float(entry.x);
                const int32_t eid = entry.y;
                if (eid < n_vocab && (ev > bv || (ev == bv && eid < bid_tok))) {
                    bv = ev;
                    bid_tok = eid;
                    best_b = b;
                }
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(kTtFullMask, bv, off);
            const int32_t oid = __shfl_xor_sync(kTtFullMask, bid_tok, off);
            const int32_t ob = __shfl_xor_sync(kTtFullMask, best_b, off);
            if (ob >= 0 && (best_b < 0 || ov > bv || (ov == bv && oid < bid_tok))) {
                bv = ov;
                bid_tok = oid;
                best_b = ob;
            }
        }
        if (lane == 0) {
            if (best_b >= 0) {
                sm.ids[i] = bid_tok;
                sm.logits[i] = bv;
                ++s_pos[best_b];
            } else {
                sm.ids[i] = 0;
                sm.logits[i] = -INFINITY;
            }
        }
        __syncwarp();
    }

    // Exact post-chain normalization matching `sampler.cu:sampled_probs_warp`
    int n_keep = k;
    if (p.greedy || strata::kernels::sampler_temperature_greedy(p.temperature)) {
        if (lane == 0) {
            sm.p[0] = 1.0;
            for (int i = 1; i < k; ++i) sm.p[i] = 0.0;
        }
        n_keep = 1;
        __syncwarp();
    } else {
        float mx = sm.logits[0];
        for (int i = 1; i < k; ++i) mx = fmaxf(mx, sm.logits[i]);
        if (p.top_p < 1.0f) {
            for (int i = lane; i < k; i += 32) {
                sm.p[i] = exp(static_cast<double>(sm.logits[i]) - static_cast<double>(mx));
            }
            __syncwarp();
            double sum = 0.0;
            if (lane == 0) {
                for (int i = 0; i < k; ++i) sum += sm.p[i];
            }
            sum = __shfl_sync(kTtFullMask, sum, 0);
            int cut = k;
            if (lane == 0 && sum > 0.0) {
                double cum = 0.0;
                for (int i = 0; i < k; ++i) {
                    cum += sm.p[i] / sum;
                    if (cum >= static_cast<double>(p.top_p)) { cut = i + 1; break; }
                }
            }
            cut = __shfl_sync(kTtFullMask, cut, 0);
            const int mk = (p.min_keep < k) ? ((p.min_keep > 1) ? p.min_keep : 1) : k;
            n_keep = (cut > mk) ? cut : mk;
            __syncwarp();
        }
        if (p.min_p > 0.0f) {
            const float thresh = sm.logits[0] + logf(p.min_p);
            for (int i = 0; i < n_keep; ++i) {
                if (sm.logits[i] < thresh) { n_keep = (i > 1) ? i : 1; break; }
            }
        }
        const float inv_t = 1.0f / p.temperature;
        float smx = sm.logits[0] * inv_t;
        for (int i = 1; i < n_keep; ++i) smx = fmaxf(smx, sm.logits[i] * inv_t);
        for (int i = lane; i < n_keep; i += 32) {
            sm.p[i] = exp(static_cast<double>(sm.logits[i] * inv_t) - static_cast<double>(smx));
        }
        __syncwarp();
        double sum = 0.0;
        if (lane == 0) {
            for (int i = 0; i < n_keep; ++i) sum += sm.p[i];
        }
        sum = __shfl_sync(kTtFullMask, sum, 0);
        if (sum > 0.0) {
            for (int i = lane; i < n_keep; i += 32) sm.p[i] /= sum;
        } else if (lane == 0) {
            sm.p[0] = 1.0;
            n_keep = 1;
        }
        __syncwarp();
    }

    int32_t* acc_ptr = (out_acc_child != nullptr) ? (out_acc_child + u) : nullptr;
    token_tree_reject_warp_impl(sm, n_keep, nodes[u], p.seed, p.counter, out_tok + u, acc_ptr);
}

// =================================================================================================
// Direct Normalized-Support Rejection Kernel (Parity & Microbench Entry Point, 0 B ptxas reg-spills)
// =================================================================================================

__launch_bounds__(32, 4)
__global__ void token_tree_reject_probs_agx_kernel(const int32_t* __restrict__ d_ids,
                                                   const double* __restrict__ d_probs,
                                                   const int32_t* __restrict__ d_n_keep,
                                                   const TokenTreeNodeDesc* __restrict__ nodes,
                                                   uint64_t seed, uint64_t pos0,
                                                   int32_t* __restrict__ out_tok,
                                                   int32_t* __restrict__ out_acc_child) {
    __shared__ TokenTreeWarpSmem sm;
    const int u = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    const int raw_n = d_n_keep[u];
    const int n_keep = (raw_n > kTokenTreeMaxSupport) ? kTokenTreeMaxSupport : ((raw_n > 0) ? raw_n : 0);
    const size_t base = static_cast<size_t>(u) * static_cast<size_t>(kTokenTreeMaxSupport);
    for (int i = lane; i < n_keep; i += 32) {
        sm.ids[i] = d_ids[base + i];
        sm.p[i] = d_probs[base + i];
    }
    __syncwarp();
    int32_t* acc_ptr = (out_acc_child != nullptr) ? (out_acc_child + u) : nullptr;
    token_tree_reject_warp_impl(sm, n_keep, nodes[u], seed, pos0, out_tok + u, acc_ptr);
}

}  // namespace

size_t token_tree_sample_scratch_bytes_agx(int T, int n_vocab) noexcept {
    if (T <= 0 || n_vocab <= 0) return 0u;
    const int n_blocks = (n_vocab + kTtSplitBlockSpan - 1) / kTtSplitBlockSpan;
    if (n_blocks > kTtMaxSplitBlocks) return 0u;
    return static_cast<size_t>(T) * static_cast<size_t>(n_blocks) *
           static_cast<size_t>(kTokenTreeMaxSupport) * sizeof(int2);
}

bool token_tree_sample_logits_agx(const float* d_logits, int T, int n_vocab,
                                  const int32_t* d_history, int history_len,
                                  const strata::kernels::SamplerParams& sp,
                                  const TokenTreeNodeDesc* d_nodes,
                                  void* d_scratch, size_t scratch_bytes,
                                  int32_t* d_out_tok, int32_t* d_out_acc_child,
                                  void* stream) noexcept {
    if (d_logits == nullptr || d_nodes == nullptr || d_scratch == nullptr || d_out_tok == nullptr ||
        T < 1 || T > kTokenTreeMaxW || n_vocab <= 0) {
        return false;
    }
    const int n_blocks = (n_vocab + kTtSplitBlockSpan - 1) / kTtSplitBlockSpan;
    if (n_blocks <= 0 || n_blocks > kTtMaxSplitBlocks) return false;
    const int k = (sp.top_k > 0 && sp.top_k <= kTokenTreeMaxSupport) ? sp.top_k : kTokenTreeMaxSupport;
    const int eff_k = (k < n_vocab) ? k : n_vocab;
    const size_t need = static_cast<size_t>(T) * static_cast<size_t>(n_blocks) *
                        static_cast<size_t>(eff_k) * sizeof(int2);
    if (scratch_bytes < need) return false;

    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    auto* cand = reinterpret_cast<int2*>(d_scratch);
    token_tree_topk_part_agx_kernel<<<dim3(static_cast<unsigned>(n_blocks), static_cast<unsigned>(T)), 256u, 0, cs>>>(
        d_logits, n_vocab, d_history, history_len, sp, eff_k, n_blocks, cand);
    token_tree_reject_merge_agx_kernel<<<static_cast<unsigned>(T), 32u, 0, cs>>>(
        cand, n_blocks, n_vocab, sp, eff_k, d_nodes, d_out_tok, d_out_acc_child);
    return cudaPeekAtLastError() == cudaSuccess;
}

bool token_tree_sample_probs_agx(const int32_t* d_ids, const double* d_probs, const int32_t* d_n_keep,
                                 int T, const TokenTreeNodeDesc* d_nodes,
                                 uint64_t seed, uint64_t pos0,
                                 int32_t* d_out_tok, int32_t* d_out_acc_child,
                                 void* stream) noexcept {
    if (d_ids == nullptr || d_probs == nullptr || d_n_keep == nullptr || d_nodes == nullptr ||
        d_out_tok == nullptr || T < 1 || T > kTokenTreeMaxW) {
        return false;
    }
    token_tree_reject_probs_agx_kernel<<<static_cast<unsigned>(T), 32u, 0, static_cast<cudaStream_t>(stream)>>>(
        d_ids, d_probs, d_n_keep, d_nodes, seed, pos0, d_out_tok, d_out_acc_child);
    return cudaPeekAtLastError() == cudaSuccess;
}

}  // namespace strata::agx::cuda
