#pragma once
// include/strata/agx/token_tree.hpp - GDN-Safe Iso-Budget Confidence-Gated Dual-Source Token-Tree
// Planner & Exact KL = 0.000000 Multi-Branch Tree Rejection Sampler (`STRATA_TOKEN_TREE=1`, default=0).
//
// Design invariants:
//   1. Opt-in `STRATA_TOKEN_TREE=1` (default=0): zero runtime cost or behavior change when unset.
//   2. High-batch MoE safety: for `batch_size > 4`, forces single-path linear (`SAM` priority if
//      confident hit, else linear `MTP`) to avoid 256-expert MoE Coupon-Collector saturation.
//   3. Iso-budget dominance (`batch_size <= 4`): constructs deduplicated 2-branch root-forked
//      `TreePlan16` trees of the EXACT same node budget `W` (`0` extra MoE experts read,
//      `kMaxStack == 1` in `gdn_tree_dfs_split8_kernel`, `0.00 MiB` extra persistent GDN VRAM)
//      strictly when `p1 < fork_thresh && p2 > p1^(W-1)` or a distinct moderate SAM hit qualifies.
//   4. Exact `KL(P || p_u) = 0.000000`: deterministic Philox-4x32-10 keyed by
//      `(seed, pos0 + depth[u], sibling_rank, stream_tag)`, identical post-(penalties -> top_k ->
//      top_p -> min_p -> temperature) target normalization, strict sibling deduplication, and
//      exact host + CUDA implementations for Greedy, SequoiaRRSw, DualSourceSamFirst,
//      DualSourceMtpFirst, and TargetOnly modes.

#include "strata/agx/env.hpp"
#include "strata/agx/ext_state.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/spec/ubtree.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__CUDACC__)
#define STRATA_AGX_TT_HD __host__ __device__ __forceinline__
#else
#define STRATA_AGX_TT_HD inline
#endif

namespace strata::agx {

inline constexpr int kTokenTreeMaxW = 16;
inline constexpr int kTokenTreeMaxChildren = 16;
inline constexpr int kTokenTreeMaxSupport = 64;
inline constexpr int kTokenTreeHighBatchGate = 4;
inline constexpr int kTokenTreeSamConfLcs = 6;
inline constexpr int kTokenTreeSamConfMinDrafts = 3;
inline constexpr int kTokenTreeSamModLcs = 3;

/// Opt-in flag accessors (`default=0`).
inline bool token_tree_enabled_agx() noexcept { return env().token_tree; }
inline float token_tree_fork_thresh_agx() noexcept { return env().token_tree_fork_thresh; }

// =================================================================================================
// 1. Shared __host__ __device__ Philox-4x32-10 PRNG (Zero Cross-Node / Cross-Sibling Correlation)
// =================================================================================================

namespace token_tree_rng {

STRATA_AGX_TT_HD uint32_t mulhi_u32(uint32_t a, uint32_t b) noexcept {
#if defined(__CUDA_ARCH__)
    return __umulhi(a, b);
#else
    return static_cast<uint32_t>((static_cast<uint64_t>(a) * static_cast<uint64_t>(b)) >> 32);
#endif
}

STRATA_AGX_TT_HD void philox4x32_round(uint32_t& c0, uint32_t& c1, uint32_t& c2, uint32_t& c3,
                                       uint32_t k0, uint32_t k1) noexcept {
    constexpr uint32_t kM0 = 0xD2511F53u;
    constexpr uint32_t kM1 = 0xCD9E8D57u;
    const uint32_t hi0 = mulhi_u32(kM0, c0);
    const uint32_t lo0 = kM0 * c0;
    const uint32_t hi1 = mulhi_u32(kM1, c2);
    const uint32_t lo1 = kM1 * c2;
    const uint32_t n0 = hi1 ^ c1 ^ k0;
    const uint32_t n1 = lo1;
    const uint32_t n2 = hi0 ^ c3 ^ k1;
    const uint32_t n3 = lo0;
    c0 = n0;
    c1 = n1;
    c2 = n2;
    c3 = n3;
}

/// Deterministic Philox-4x32-10 uniform draw in `[0.0, 1.0)` with 53-bit double precision,
/// keyed strictly by `(seed, pos = pos0 + depth[u], sibling_rank, stream_tag)`.
STRATA_AGX_TT_HD double philox4x32_10_u01(uint64_t seed, uint64_t pos,
                                          uint32_t sibling_rank, uint32_t stream_tag = 0u) noexcept {
    uint32_t c0 = static_cast<uint32_t>(pos & 0xFFFFFFFFull);
    uint32_t c1 = static_cast<uint32_t>(pos >> 32);
    uint32_t c2 = sibling_rank;
    uint32_t c3 = stream_tag ^ 0x5A827999u;
    uint32_t k0 = static_cast<uint32_t>(seed & 0xFFFFFFFFull);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32);
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
    for (int r = 0; r < 10; ++r) {
        philox4x32_round(c0, c1, c2, c3, k0, k1);
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    const uint64_t bits53 = (static_cast<uint64_t>(c0) << 21) | (static_cast<uint64_t>(c1) >> 11);
    return static_cast<double>(bits53) * (1.0 / 9007199254740992.0);
}

}  // namespace token_tree_rng

// =================================================================================================
// 2. Iso-Budget Confidence-Gated Dual-Source Token-Tree Planner
// =================================================================================================

enum class TokenTreePlanSource : uint8_t {
    LinearSam = 0,
    LinearMtp = 1,
    ForkMtpTop2 = 2,
    ForkDualSourceMtpSam = 3,
    ForkDualSourceSamMtp = 4,
};

struct TokenTreePlannerInput {
    int budget_W = 4;                     ///< Total tree node budget W in [2..16] (root + W-1 drafts)
    int batch_size = 1;                   ///< Active batch concurrency (> 4 forces single-path linear)
    float fork_thresh = 0.60f;            ///< Confidence threshold below which root forking is allowed
    int32_t root_tok = 0;                 ///< Anchor token tok[0]

    // Top-2 root MTP candidates + linear continuations
    int32_t mtp_t1 = -1;                  ///< Top-1 root draft token
    float   mtp_p1 = 0.0f;                ///< Top-1 root draft probability p_1 in [0, 1]
    const int32_t* mtp_chain1 = nullptr;  ///< Continuations following mtp_t1 [0..mtp_chain1_n-1]
    const float*   mtp_chain1_p = nullptr;///< Optional conditional probs for mtp_chain1
    int     mtp_chain1_n = 0;

    int32_t mtp_t2 = -1;                  ///< Top-2 root draft token
    float   mtp_p2 = 0.0f;                ///< Top-2 root draft probability p_2 in [0, 1]
    const int32_t* mtp_chain2 = nullptr;  ///< Continuations following mtp_t2 [0..mtp_chain2_n-1]
    const float*   mtp_chain2_p = nullptr;///< Optional conditional probs for mtp_chain2
    int     mtp_chain2_n = 0;

    // Optional GPU SAM Trie continuation
    const int32_t* sam_toks = nullptr;    ///< SAM lookahead draft tokens [0..sam_n-1]
    int     sam_n = 0;
    int     sam_lcs = 0;
};

struct TokenTreeBuildResult {
    strata::spec::TreePlan16 plan{};
    TokenTreePlanSource source = TokenTreePlanSource::LinearMtp;
    bool forked = false;
    int  dfs_peak_stack = 0;
    int32_t dfs_ops[strata::spec::TreePlan16::kMaxT]{};
    uint8_t node_is_sam[strata::spec::TreePlan16::kMaxT]{};
};

/// Build a deduplicated GDN-safe iso-budget `TreePlan16` (strictly `T <= W <= 16`, `kMaxStack <= 1`).
/// Guarantees:
///   - `batch_size > 4`: strictly linear (`dfs_peak_stack == 0`, SAM priority on confident hit).
///   - `batch_size <= 4` + confident SAM (`sam_lcs >= 6 && sam_n >= 3`): pure linear SAM (`0` forks).
///   - `batch_size <= 4` + high-confidence MTP (`p1 >= fork_thresh`) without distinct moderate SAM:
///     pure linear MTP (`0.0%` loss vs linear).
///   - Fork condition (`p1 < fork_thresh && p2 > p1^(W-1)` OR distinct moderate SAM `sam_lcs >= 3 &&
///     sam_toks[0] != mtp_t1`): 2-branch root-forked tree with identical budget `<= W`, strictly
///     deduplicated sibling token IDs (`KL=0` Pitfall #1 guard), and `dfs_peak_stack == 1`!
inline TokenTreeBuildResult build_iso_budget_token_tree(const TokenTreePlannerInput& in) noexcept {
    TokenTreeBuildResult res{};
    const int W = std::clamp(in.budget_W, 2, kTokenTreeMaxW);
    const float thresh = std::clamp(in.fork_thresh, 0.05f, 0.95f);
    const double p1 = std::clamp(static_cast<double>(in.mtp_p1), 0.0, 1.0);
    const double p2 = std::clamp(static_cast<double>(in.mtp_p2), 0.0, 1.0);

    auto& plan = res.plan;
    plan.T = 1;
    plan.tok[0] = in.root_tok;
    plan.parent[0] = -1;
    plan.depth[0] = 0;
    plan.anc_mask[0] = 0u;
    plan.reach[0] = 1.0f;
    plan.draft_p[0] = 1.0f;
    res.node_is_sam[0] = 0u;

    auto append_node = [&](int par, int32_t tok, float cond_p, bool is_sam) noexcept -> int {
        if (plan.T >= W || par < 0 || par >= plan.T || tok < 0) return -1;
        // Strict sibling deduplication guard: never admit duplicate token IDs under the same parent.
        for (int v = par + 1; v < plan.T; ++v) {
            if (plan.parent[v] == par && plan.tok[v] == tok) return -1;
        }
        const int u = plan.T++;
        const float cp = std::clamp(cond_p, 0.0f, 1.0f);
        plan.tok[u] = tok;
        plan.parent[u] = par;
        plan.depth[u] = plan.depth[par] + 1;
        plan.anc_mask[u] = plan.anc_mask[par] | (1u << par);
        plan.draft_p[u] = cp;
        plan.reach[u] = plan.reach[par] * cp;
        res.node_is_sam[u] = is_sam ? 1u : 0u;
        return u;
    };

    auto append_linear_sam = [&]() noexcept {
        res.source = TokenTreePlanSource::LinearSam;
        res.forked = false;
        int cur = 0;
        const int lim = (in.sam_toks != nullptr) ? (std::min)(W - 1, (std::max)(0, in.sam_n)) : 0;
        for (int i = 0; i < lim; ++i) {
            const int nxt = append_node(cur, in.sam_toks[i], 1.0f, true);
            if (nxt < 0) break;
            cur = nxt;
        }
    };

    auto append_linear_mtp = [&]() noexcept {
        res.source = TokenTreePlanSource::LinearMtp;
        res.forked = false;
        if (in.mtp_t1 < 0) return;
        int cur = append_node(0, in.mtp_t1, static_cast<float>(p1), false);
        if (cur < 0) return;
        const int lim = (in.mtp_chain1 != nullptr) ? (std::min)(W - 2, (std::max)(0, in.mtp_chain1_n)) : 0;
        for (int i = 0; i < lim; ++i) {
            const float cp = (in.mtp_chain1_p != nullptr) ? in.mtp_chain1_p[i] : static_cast<float>(p1);
            const int nxt = append_node(cur, in.mtp_chain1[i], cp, false);
            if (nxt < 0) break;
            cur = nxt;
        }
    };

    const bool confident_sam =
        (in.sam_toks != nullptr && in.sam_n >= kTokenTreeSamConfMinDrafts &&
         in.sam_lcs >= kTokenTreeSamConfLcs && in.sam_toks[0] >= 0);

    // 1) High-batch MoE safety gate: batch_size > 4 strictly forces single-path linear.
    if (in.batch_size > kTokenTreeHighBatchGate) {
        if (confident_sam) append_linear_sam();
        else append_linear_mtp();
        res.dfs_peak_stack = strata::spec::pack_tree16_dfs_ops(plan.parent, plan.T, res.dfs_ops);
        return res;
    }

    // 2) Low-batch (<= 4): confident SAM wins with zero MTP forks.
    if (confident_sam) {
        append_linear_sam();
        res.dfs_peak_stack = strata::spec::pack_tree16_dfs_ops(plan.parent, plan.T, res.dfs_ops);
        return res;
    }

    // 3) Low-batch Iso-W fork checks:
    //    (a) Distinct moderate SAM hit (`sam_lcs >= 3 && sam_toks[0] != mtp_t1`), OR
    //    (b) Confidence-gated MTP top-2 fork (`p1 < fork_thresh && p2 > p1^(W-1)`).
    const bool has_distinct_mod_sam =
        (W >= 3 && in.mtp_t1 >= 0 && in.sam_toks != nullptr && in.sam_n >= 1 &&
         in.sam_lcs >= kTokenTreeSamModLcs && in.sam_toks[0] >= 0 && in.sam_toks[0] != in.mtp_t1);
    const double p1_pow = std::pow(p1, static_cast<double>(W - 1));
    const bool has_mtp_top2_fork =
        (W >= 3 && in.mtp_t1 >= 0 && in.mtp_t2 >= 0 && in.mtp_t2 != in.mtp_t1 &&
         p1 < static_cast<double>(thresh) && p2 > p1_pow);

    if (has_distinct_mod_sam) {
        const bool sam_first = (p1 < static_cast<double>(thresh) && in.sam_lcs >= 4);
        res.source = sam_first ? TokenTreePlanSource::ForkDualSourceSamMtp
                               : TokenTreePlanSource::ForkDualSourceMtpSam;
        const int u_mtp = append_node(0, in.mtp_t1, static_cast<float>(p1), false);
        const int u_sam = append_node(0, in.sam_toks[0], 0.85f, true);
        res.forked = (u_mtp >= 0 && u_sam >= 0);

        // Allocate remaining W - 3 draft nodes across the two root chains (iso-W, kMaxStack == 1).
        int cur_m = u_mtp, idx_m = 0;
        int cur_s = u_sam, idx_s = 1;
        const int avail_m = (in.mtp_chain1 != nullptr) ? (std::max)(0, in.mtp_chain1_n) : 0;
        const int avail_s = (std::max)(0, in.sam_n);
        const double sam_step_p = std::clamp(0.55 + 0.08 * static_cast<double>(in.sam_lcs - 3), 0.55, 0.88);
        double reach_m = (u_mtp >= 0) ? static_cast<double>(plan.reach[u_mtp]) : 0.0;
        double reach_s = (u_sam >= 0) ? (sam_first ? 0.80 : (0.55 + 0.05 * static_cast<double>(in.sam_lcs - 3))) : 0.0;

        while (plan.T < W) {
            const bool can_m = (cur_m >= 0 && idx_m < avail_m && in.mtp_chain1[idx_m] >= 0);
            const bool can_s = (cur_s >= 0 && idx_s < avail_s && in.sam_toks[idx_s] >= 0);
            if (!can_m && !can_s) break;
            const double pm_next = can_m
                                       ? static_cast<double>(in.mtp_chain1_p ? in.mtp_chain1_p[idx_m] : static_cast<float>(p1))
                                       : -1.0;
            const double score_m = can_m ? (reach_m * std::clamp(pm_next, 0.0, 1.0)) : -1.0;
            const double score_s = can_s ? (reach_s * sam_step_p) : -1.0;
            if (can_m && (!can_s || score_m >= score_s)) {
                const int nxt = append_node(cur_m, in.mtp_chain1[idx_m], static_cast<float>(pm_next), false);
                if (nxt < 0) { cur_m = -1; continue; }
                cur_m = nxt;
                reach_m = static_cast<double>(plan.reach[nxt]);
                ++idx_m;
            } else {
                const int nxt = append_node(cur_s, in.sam_toks[idx_s], static_cast<float>(sam_step_p), true);
                if (nxt < 0) { cur_s = -1; continue; }
                cur_s = nxt;
                reach_s = reach_s * sam_step_p;
                ++idx_s;
            }
        }
    } else if (has_mtp_top2_fork) {
        res.source = TokenTreePlanSource::ForkMtpTop2;
        const int u1 = append_node(0, in.mtp_t1, static_cast<float>(p1), false);
        const int u2 = append_node(0, in.mtp_t2, static_cast<float>(p2), false);
        res.forked = (u1 >= 0 && u2 >= 0);

        // Best-first reach allocation along the two root branches (guarantees exact iso-W dominance
        // when p2 > p1^(W-1) and keeps dfs_peak_stack == 1).
        int cur1 = u1, idx1 = 0;
        int cur2 = u2, idx2 = 0;
        const int avail1 = (in.mtp_chain1 != nullptr) ? (std::max)(0, in.mtp_chain1_n) : 0;
        const int avail2 = (in.mtp_chain2 != nullptr) ? (std::max)(0, in.mtp_chain2_n) : 0;
        double reach1 = (u1 >= 0) ? static_cast<double>(plan.reach[u1]) : 0.0;
        double reach2 = (u2 >= 0) ? static_cast<double>(plan.reach[u2]) : 0.0;

        while (plan.T < W) {
            const bool can1 = (cur1 >= 0 && idx1 < avail1 && in.mtp_chain1[idx1] >= 0);
            const bool can2 = (cur2 >= 0 && idx2 < avail2 && in.mtp_chain2[idx2] >= 0);
            if (!can1 && !can2) break;
            const double p1_next = can1
                                       ? static_cast<double>(in.mtp_chain1_p ? in.mtp_chain1_p[idx1] : static_cast<float>(p1))
                                       : -1.0;
            const double p2_next = can2
                                       ? static_cast<double>(in.mtp_chain2_p ? in.mtp_chain2_p[idx2] : static_cast<float>(p2))
                                       : -1.0;
            const double s1 = can1 ? (reach1 * std::clamp(p1_next, 0.0, 1.0)) : -1.0;
            const double s2 = can2 ? (reach2 * std::clamp(p2_next, 0.0, 1.0)) : -1.0;
            if (can1 && (!can2 || s1 >= s2)) {
                const int nxt = append_node(cur1, in.mtp_chain1[idx1], static_cast<float>(p1_next), false);
                if (nxt < 0) { cur1 = -1; continue; }
                cur1 = nxt;
                reach1 = static_cast<double>(plan.reach[nxt]);
                ++idx1;
            } else {
                const int nxt = append_node(cur2, in.mtp_chain2[idx2], static_cast<float>(p2_next), false);
                if (nxt < 0) { cur2 = -1; continue; }
                cur2 = nxt;
                reach2 = static_cast<double>(plan.reach[nxt]);
                ++idx2;
            }
        }
    } else {
        append_linear_mtp();
    }

    res.dfs_peak_stack = strata::spec::pack_tree16_dfs_ops(plan.parent, plan.T, res.dfs_ops);
    return res;
}

// =================================================================================================
// 3. Exact KL = 0.000000 Multi-Branch & Dual-Source Tree Rejection Sampler Contract
// =================================================================================================

enum class TokenTreeRejectMode : uint8_t {
    Greedy = 0,              ///< T = 0 deterministic argmax (lowest token ID tie-break)
    SequoiaRRSw = 1,         ///< Stochastic without-replacement sibling chain (q^{(k)} renorm)
    DualSourceSamFirst = 2,  ///< Step 1 q^{(1)}=delta_{t_SAM}, Step 2 renorm q_MTP excluding t_SAM
    DualSourceMtpFirst = 3,  ///< Step 1 stochastic q_MTP, Step 2 q^{(2)}=delta_{t_SAM} on residual
    TargetOnly = 4,          ///< q^{(k)}=delta_{t_k}, single U < sum p(t_j), else excl-{t_1..t_m}
};

/// Per-tree-node rejection descriptor shared verbatim between CPU reference and CUDA kernels.
struct TokenTreeNodeDesc {
    int32_t depth = 0;
    int32_t n_children = 0;
    TokenTreeRejectMode mode = TokenTreeRejectMode::TargetOnly;
    uint8_t pad0[3]{};
    int32_t child_tok[kTokenTreeMaxChildren]{};
    int32_t child_node[kTokenTreeMaxChildren]{};
    uint8_t child_is_sam[kTokenTreeMaxChildren]{};
    int32_t q_n = 0;
    int32_t q_ids[kTokenTreeMaxSupport]{};
    float   q_probs[kTokenTreeMaxSupport]{};
};

struct TokenTreeNodeSampleResult {
    int32_t token = 0;           ///< Accepted child token OR sampled residual/bonus token
    int32_t accepted_child = -1; ///< Tree node index of accepted child (`-1` if rejected or leaf)
    uint8_t accepted = 0u;
    uint8_t pad[3]{};
};

/// Populate `TokenTreeNodeDesc[0..T-1]` from a `TreePlan16`, strictly deduplicating sibling tokens
/// under every parent node (`KL = 0` Pitfall #1 guard).
inline void build_token_tree_node_descs(const strata::spec::TreePlan16& plan, int active_T,
                                        TokenTreeRejectMode default_mode,
                                        const uint8_t* node_is_sam,
                                        TokenTreeNodeDesc* out_descs) noexcept {
    const int T = std::clamp(active_T, 1, (std::min)(plan.T, kTokenTreeMaxW));
    for (int u = 0; u < T; ++u) {
        TokenTreeNodeDesc& d = out_descs[u];
        d = TokenTreeNodeDesc{};
        d.depth = plan.depth[u];
        d.mode = default_mode;
        d.n_children = 0;
        d.q_n = 0;
        for (int i = 0; i < kTokenTreeMaxChildren; ++i) {
            d.child_tok[i] = -1;
            d.child_node[i] = -1;
            d.child_is_sam[i] = 0u;
        }
        for (int i = 0; i < kTokenTreeMaxSupport; ++i) {
            d.q_ids[i] = -1;
            d.q_probs[i] = 0.0f;
        }
    }
    for (int v = 1; v < T; ++v) {
        const int p = plan.parent[v];
        if (p < 0 || p >= T) continue;
        TokenTreeNodeDesc& d = out_descs[p];
        if (d.n_children >= kTokenTreeMaxChildren) continue;
        const int32_t tok = plan.tok[v];
        bool dup = false;
        for (int k = 0; k < d.n_children; ++k) {
            if (d.child_tok[k] == tok) {
                dup = true;
                break;
            }
        }
        if (dup) continue;
        const int k = d.n_children++;
        d.child_tok[k] = tok;
        d.child_node[k] = v;
        d.child_is_sam[k] = (node_is_sam != nullptr) ? node_is_sam[v] : 0u;
    }
}

/// Exact host target probability normalization matching `sampler.cu` (`penalties -> top_k -> top_p
/// -> min_p -> temperature -> double softmax`). Returns support size `n_keep in [1..kTokenTreeMaxSupport]`.
inline int normalize_target_probs_host(const float* logits, int n_vocab,
                                       const int32_t* history, int history_len,
                                       const float* logit_bias,
                                       const strata::kernels::SamplerParams& p,
                                       int32_t out_ids[kTokenTreeMaxSupport],
                                       double out_probs[kTokenTreeMaxSupport]) noexcept {
    if (logits == nullptr || n_vocab <= 0) return 0;
    const int k_req = (p.top_k > 0 && p.top_k <= kTokenTreeMaxSupport) ? p.top_k : kTokenTreeMaxSupport;
    const int k = (std::min)(k_req, n_vocab);
    const int hlen = (history != nullptr && history_len > 0 && p.penalty_last_n > 0)
                         ? (std::min)(p.penalty_last_n, history_len)
                         : 0;
    const int32_t* hrow = (hlen > 0) ? (history + (history_len - hlen)) : nullptr;

    std::vector<float> adj(static_cast<size_t>(n_vocab));
    for (int v = 0; v < n_vocab; ++v) {
        float lv = logits[v];
        if (logit_bias != nullptr) lv += logit_bias[v];
        if (hlen > 0) {
            int cnt = 0;
            for (int j = 0; j < hlen; ++j) {
                if (hrow[j] == v) ++cnt;
            }
            if (cnt > 0) {
                if (lv <= 0.0f) lv *= p.penalty_repeat;
                else            lv /= p.penalty_repeat;
                lv -= static_cast<float>(cnt) * p.penalty_freq + p.penalty_present;
            }
        }
        adj[static_cast<size_t>(v)] = lv;
    }

    // Select exact top-k (strictly greater value; lowest token ID breaks ties, matching sampler.cu).
    std::vector<uint8_t> used(static_cast<size_t>(n_vocab), 0u);
    float sel_logit[kTokenTreeMaxSupport]{};
    for (int i = 0; i < k; ++i) {
        int best_v = -1;
        float best_val = -std::numeric_limits<float>::infinity();
        for (int v = 0; v < n_vocab; ++v) {
            if (used[static_cast<size_t>(v)]) continue;
            const float lv = adj[static_cast<size_t>(v)];
            if (best_v < 0 || lv > best_val || (lv == best_val && v < best_v)) {
                best_v = v;
                best_val = lv;
            }
        }
        if (best_v < 0) break;
        used[static_cast<size_t>(best_v)] = 1u;
        out_ids[i] = best_v;
        sel_logit[i] = best_val;
    }

    if (p.greedy || strata::kernels::sampler_temperature_greedy(p.temperature)) {
        out_probs[0] = 1.0;
        for (int i = 1; i < k; ++i) out_probs[i] = 0.0;
        return 1;
    }

    int n_keep = k;
    float mx = sel_logit[0];
    for (int i = 1; i < k; ++i) mx = (std::max)(mx, sel_logit[i]);

    // 1. top_p filter (before temperature, matching llama.cpp / sampler.cu)
    if (p.top_p < 1.0f) {
        double ex_pre[kTokenTreeMaxSupport]{};
        double sum = 0.0;
        for (int i = 0; i < k; ++i) {
            ex_pre[i] = std::exp(static_cast<double>(sel_logit[i]) - static_cast<double>(mx));
            sum += ex_pre[i];
        }
        int cut = k;
        double cum = 0.0;
        for (int i = 0; i < k; ++i) {
            cum += (sum > 0.0) ? (ex_pre[i] / sum) : 0.0;
            if (cum >= static_cast<double>(p.top_p)) {
                cut = i + 1;
                break;
            }
        }
        const int mk = (std::min)(k, (std::max)(1, p.min_keep));
        n_keep = (std::max)(cut, mk);
    }

    // 2. min_p filter (in logit space, matching sampler.cu)
    if (p.min_p > 0.0f) {
        const float thresh = sel_logit[0] + std::log(p.min_p);
        for (int i = 0; i < n_keep; ++i) {
            if (sel_logit[i] < thresh) {
                n_keep = (std::max)(1, i);
                break;
            }
        }
    }

    // 3. Temperature scaling + exact double softmax
    const float inv_t = 1.0f / p.temperature;
    float smx = sel_logit[0] * inv_t;
    for (int i = 1; i < n_keep; ++i) smx = (std::max)(smx, sel_logit[i] * inv_t);
    double sum = 0.0;
    for (int i = 0; i < n_keep; ++i) {
        out_probs[i] = std::exp(static_cast<double>(sel_logit[i] * inv_t) - static_cast<double>(smx));
        sum += out_probs[i];
    }
    if (sum > 0.0) {
        for (int i = 0; i < n_keep; ++i) out_probs[i] /= sum;
    } else {
        out_probs[0] = 1.0;
        n_keep = 1;
    }
    return n_keep;
}

/// Shared host exact inverse-CDF draw from normalized weights `w[0..n-1]`.
inline int32_t token_tree_icdf_pick_host(const int32_t* ids, const double* w, int n, double u) noexcept {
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

/// Exact `KL = 0.000000` host reference rejection sampler for a single tree node `u` given its
/// post-chain normalized target support `(ids[0..n_keep-1], p[0..n_keep-1])`.
inline TokenTreeNodeSampleResult sample_token_tree_node_host(
    const int32_t* ids, const double* p, int n_keep,
    const TokenTreeNodeDesc& desc, uint64_t seed, uint64_t pos0) noexcept {
    TokenTreeNodeSampleResult res{};
    if (ids == nullptr || p == nullptr || n_keep <= 0) return res;
    const int n = (std::min)(n_keep, kTokenTreeMaxSupport);

    // Deduplicate children defensively (KL=0 Pitfall #1 guard).
    int32_t c_tok[kTokenTreeMaxChildren]{};
    int32_t c_node[kTokenTreeMaxChildren]{};
    uint8_t c_sam[kTokenTreeMaxChildren]{};
    int m = 0;
    const int raw_m = (std::min)((std::max)(0, desc.n_children), kTokenTreeMaxChildren);
    for (int i = 0; i < raw_m; ++i) {
        const int32_t t = desc.child_tok[i];
        if (t < 0) continue;
        bool dup = false;
        for (int j = 0; j < m; ++j) {
            if (c_tok[j] == t) { dup = true; break; }
        }
        if (dup) continue;
        c_tok[m] = t;
        c_node[m] = desc.child_node[i];
        c_sam[m] = desc.child_is_sam[i];
        ++m;
    }

    // Mode 0: Greedy (argmax with lowest token ID tie-break)
    if (desc.mode == TokenTreeRejectMode::Greedy) {
        int best_i = 0;
        for (int i = 1; i < n; ++i) {
            if (p[i] > p[best_i] || (p[i] == p[best_i] && ids[i] < ids[best_i])) best_i = i;
        }
        const int32_t y = ids[best_i];
        res.token = y;
        for (int k = 0; k < m; ++k) {
            if (c_tok[k] == y) {
                res.accepted = 1u;
                res.accepted_child = c_node[k];
                return res;
            }
        }
        res.accepted = 0u;
        res.accepted_child = -1;
        return res;
    }

    const uint64_t pos = pos0 + static_cast<uint64_t>((std::max)(0, desc.depth));

    // Leaf node (m == 0): exact plain draw from p_u
    if (m == 0) {
        const double u = token_tree_rng::philox4x32_10_u01(seed, pos, 0u, 2u);
        res.token = token_tree_icdf_pick_host(ids, p, n, u);
        res.accepted = 0u;
        res.accepted_child = -1;
        return res;
    }

    // Mode 4: TargetOnly (q^{(k)} = delta_{t_k}, single U < sum_{j=1}^m p_u(t_j), else p_u \ {t_1..t_m})
    if (desc.mode == TokenTreeRejectMode::TargetOnly) {
        double p_child[kTokenTreeMaxChildren]{};
        double sum_c = 0.0;
        for (int k = 0; k < m; ++k) {
            for (int i = 0; i < n; ++i) {
                if (ids[i] == c_tok[k]) {
                    p_child[k] = p[i];
                    sum_c += p[i];
                    break;
                }
            }
        }
        const double u = token_tree_rng::philox4x32_10_u01(seed, pos, 0u, 0u);
        if (sum_c > 0.0 && u < sum_c) {
            double cum = 0.0;
            int pick_k = 0;
            for (int k = 0; k < m; ++k) {
                if (p_child[k] > 0.0) {
                    pick_k = k;
                    cum += p_child[k];
                    if (u < cum) break;
                }
            }
            res.token = c_tok[pick_k];
            res.accepted = 1u;
            res.accepted_child = c_node[pick_k];
            return res;
        }
        double rw[kTokenTreeMaxSupport]{};
        double rsum = 0.0;
        for (int i = 0; i < n; ++i) {
            bool is_c = false;
            for (int k = 0; k < m; ++k) {
                if (ids[i] == c_tok[k]) { is_c = true; break; }
            }
            rw[i] = is_c ? 0.0 : p[i];
            rsum += rw[i];
        }
        if (rsum <= 1e-15) {
            // All support mass lay in children (numerical boundary u == sum_c == 1.0)
            int pick_k = 0;
            for (int k = 0; k < m; ++k) if (p_child[k] > 0.0) pick_k = k;
            res.token = c_tok[pick_k];
            res.accepted = 1u;
            res.accepted_child = c_node[pick_k];
            return res;
        }
        for (int i = 0; i < n; ++i) rw[i] /= rsum;
        const double u_res = token_tree_rng::philox4x32_10_u01(seed, pos, static_cast<uint32_t>(m), 1u);
        res.token = token_tree_icdf_pick_host(ids, rw, n, u_res);
        res.accepted = 0u;
        res.accepted_child = -1;
        return res;
    }

    // Build ordered sibling evaluation schedule & per-step point-mass flag for Modes 1, 2, 3:
    int ord[kTokenTreeMaxChildren]{};
    uint8_t step_point_mass[kTokenTreeMaxChildren]{};
    int ord_n = 0;
    if (desc.mode == TokenTreeRejectMode::DualSourceSamFirst) {
        // SAM child(ren) (`child_is_sam != 0`) first as deterministic delta_{t_SAM},
        // then stochastic MTP child(ren) (`child_is_sam == 0`) under renorm q_MTP.
        for (int k = 0; k < m; ++k) {
            if (c_sam[k] != 0u) { ord[ord_n] = k; step_point_mass[ord_n++] = 1u; }
        }
        for (int k = 0; k < m; ++k) {
            if (c_sam[k] == 0u) { ord[ord_n] = k; step_point_mass[ord_n++] = 0u; }
        }
    } else if (desc.mode == TokenTreeRejectMode::DualSourceMtpFirst) {
        // Stochastic MTP child(ren) (`child_is_sam == 0`) first under renorm q_MTP,
        // then SAM child(ren) (`child_is_sam != 0`) as deterministic delta_{t_SAM} on residual.
        for (int k = 0; k < m; ++k) {
            if (c_sam[k] == 0u) { ord[ord_n] = k; step_point_mass[ord_n++] = 0u; }
        }
        for (int k = 0; k < m; ++k) {
            if (c_sam[k] != 0u) { ord[ord_n] = k; step_point_mass[ord_n++] = 1u; }
        }
    } else {
        // SequoiaRRSw: sequential without-replacement over c_tok[0..m-1]
        for (int k = 0; k < m; ++k) { ord[ord_n] = k; step_point_mass[ord_n++] = 0u; }
    }

    double r[kTokenTreeMaxSupport]{};
    for (int i = 0; i < n; ++i) r[i] = p[i];
    const int qn = (std::min)((std::max)(0, desc.q_n), kTokenTreeMaxSupport);

    for (int s = 0; s < ord_n; ++s) {
        const int ck = ord[s];
        const int32_t tk = c_tok[ck];
        double r_tk = 0.0;
        for (int i = 0; i < n; ++i) {
            if (ids[i] == tk) { r_tk = r[i]; break; }
        }

        // Compute renormalized q^{(s)} excluding all previously evaluated siblings `{c_tok[ord[0..s-1]]}`
        double q_z = 0.0;
        double q_raw_tk = 0.0;
        if (step_point_mass[s] == 0u && qn > 0) {
            for (int j = 0; j < qn; ++j) {
                const int32_t qid = desc.q_ids[j];
                if (qid < 0 || !(desc.q_probs[j] > 0.0f)) continue;
                bool excl = false;
                for (int prev = 0; prev < s; ++prev) {
                    if (qid == c_tok[ord[prev]]) { excl = true; break; }
                }
                if (excl) continue;
                const double qv = static_cast<double>(desc.q_probs[j]);
                q_z += qv;
                if (qid == tk) q_raw_tk = qv;
            }
        }
        const bool use_point = (step_point_mass[s] != 0u) || !(q_z > 1e-15 && q_raw_tk > 0.0);
        const double alpha = (r_tk > 0.0)
                                 ? (use_point ? r_tk : (std::min)(1.0, r_tk / (q_raw_tk / q_z)))
                                 : 0.0;

        const double u = token_tree_rng::philox4x32_10_u01(seed, pos, static_cast<uint32_t>(s), 0u);
        if (r_tk > 0.0 && u < alpha) {
            res.token = tk;
            res.accepted = 1u;
            res.accepted_child = c_node[ck];
            return res;
        }

        // Compute residual r^{(s)}(x) = norm(max(0, r^{(s-1)}(x) - q^{(s)}(x)))
        double rsum = 0.0;
        for (int i = 0; i < n; ++i) {
            double wi = 0.0;
            if (use_point) {
                wi = (ids[i] == tk) ? 0.0 : r[i];
            } else {
                double q_x = 0.0;
                bool excl = false;
                for (int prev = 0; prev < s; ++prev) {
                    if (ids[i] == c_tok[ord[prev]]) { excl = true; break; }
                }
                if (!excl) {
                    for (int j = 0; j < qn; ++j) {
                        if (desc.q_ids[j] == ids[i] && desc.q_probs[j] > 0.0f) {
                            q_x = static_cast<double>(desc.q_probs[j]) / q_z;
                            break;
                        }
                    }
                }
                wi = r[i] - q_x;
                if (wi < 0.0) wi = 0.0;
            }
            r[i] = wi;
            rsum += wi;
        }
        if (rsum <= 1e-15) {
            // Exact distribution match (r == q^{(s)}) at boundary
            res.token = tk;
            res.accepted = 1u;
            res.accepted_child = c_node[ck];
            return res;
        }
        for (int i = 0; i < n; ++i) r[i] /= rsum;
    }

    const double u_res = token_tree_rng::philox4x32_10_u01(seed, pos, static_cast<uint32_t>(ord_n), 1u);
    res.token = token_tree_icdf_pick_host(ids, r, n, u_res);
    res.accepted = 0u;
    res.accepted_child = -1;
    return res;
}

/// Walk verified tree outputs `ver_out[0..T-1]` along the unique deduplicated accepted path.
/// Because every rejected node's residual has `0` mass on all rejected siblings, `ver_out[u]`
/// equals a child token `tok[v]` IFF child `v` was accepted. Returns accepted draft count `a`
/// (`a + 1` total emitted tokens).
inline int walk_token_tree_exact(const strata::spec::TreePlan16& plan, int active_T,
                                 const int32_t* ver_out,
                                 int32_t* path_out, int32_t* emitted_out) noexcept {
    return strata::spec::walk_tree16_greedy(plan, active_T, ver_out, path_out, emitted_out);
}

// =================================================================================================
// 4. Closed-Form Analytical Marginal & KL Divergence Verifier (Offline Mathematical Proof)
// =================================================================================================

/// Exact KL(P || Q) = sum_i P_i * log(P_i / Q_i) in double precision.
inline double compute_exact_distribution_kl(const double* P, const double* Q, int n) noexcept {
    double kl = 0.0;
    for (int i = 0; i < n; ++i) {
        if (P[i] > 1e-15) {
            if (!(Q[i] > 0.0)) return std::numeric_limits<double>::infinity();
            kl += P[i] * std::log(P[i] / Q[i]);
        }
    }
    return (kl < 0.0 && kl > -1e-15) ? 0.0 : kl;
}

/// Compute the EXACT analytical marginal distribution `out_marg[0..n-1]` of the rejection sampler
/// over support `ids[0..n-1]` with target `p[0..n-1]` (averaging analytically over random without-
/// replacement draft draws from `q` for stochastic steps and deterministic tokens for point-mass steps).
inline void compute_exact_marginal_host(const int32_t* ids, const double* p, int n,
                                        TokenTreeRejectMode mode,
                                        const double* q_over_ids,
                                        const int32_t* fixed_tokens, int n_fixed,
                                        double* out_marg) noexcept {
    for (int i = 0; i < n; ++i) out_marg[i] = 0.0;
    if (n <= 0) return;

    auto find_idx = [&](int32_t tok) noexcept -> int {
        for (int i = 0; i < n; ++i) if (ids[i] == tok) return i;
        return -1;
    };

    if (mode == TokenTreeRejectMode::TargetOnly) {
        // Deduplicate fixed_tokens
        int seen[kTokenTreeMaxChildren]{};
        int m = 0;
        for (int k = 0; k < n_fixed && m < kTokenTreeMaxChildren; ++k) {
            const int idx = find_idx(fixed_tokens[k]);
            if (idx < 0) continue;
            bool dup = false;
            for (int j = 0; j < m; ++j) if (seen[j] == idx) { dup = true; break; }
            if (!dup) seen[m++] = idx;
        }
        double sum_c = 0.0;
        for (int k = 0; k < m; ++k) {
            out_marg[seen[k]] += p[seen[k]];
            sum_c += p[seen[k]];
        }
        const double rem = 1.0 - sum_c;
        if (rem > 1e-15) {
            double rsum = 0.0;
            for (int i = 0; i < n; ++i) {
                bool is_c = false;
                for (int k = 0; k < m; ++k) if (seen[k] == i) { is_c = true; break; }
                if (!is_c) rsum += p[i];
            }
            for (int i = 0; i < n; ++i) {
                bool is_c = false;
                for (int k = 0; k < m; ++k) if (seen[k] == i) { is_c = true; break; }
                if (!is_c && rsum > 0.0) out_marg[i] += rem * (p[i] / rsum);
            }
        }
        return;
    }

    if (mode == TokenTreeRejectMode::DualSourceSamFirst) {
        // Step 1: deterministic t_SAM (fixed_tokens[0]), Step 2: stochastic t_MTP ~ q^{(2)} excl t_SAM
        const int sam_i = (n_fixed > 0) ? find_idx(fixed_tokens[0]) : -1;
        const double p_sam = (sam_i >= 0) ? p[sam_i] : 0.0;
        if (sam_i >= 0) out_marg[sam_i] += p_sam;
        const double rem1 = 1.0 - p_sam;
        if (rem1 <= 1e-15) return;

        double p1[kTokenTreeMaxSupport]{};
        double q2[kTokenTreeMaxSupport]{};
        double q2_z = 0.0;
        for (int i = 0; i < n; ++i) {
            p1[i] = (i == sam_i) ? 0.0 : (p[i] / rem1);
            if (i != sam_i && q_over_ids != nullptr && q_over_ids[i] > 0.0) q2_z += q_over_ids[i];
        }
        if (q2_z > 1e-15) {
            double beta2 = 0.0;
            double w2[kTokenTreeMaxSupport]{};
            double w2_sum = 0.0;
            for (int i = 0; i < n; ++i) {
                q2[i] = (i != sam_i && q_over_ids[i] > 0.0) ? (q_over_ids[i] / q2_z) : 0.0;
                const double acc_i = (std::min)(p1[i], q2[i]);
                out_marg[i] += rem1 * acc_i;
                beta2 += acc_i;
                w2[i] = (p1[i] > q2[i]) ? (p1[i] - q2[i]) : 0.0;
                w2_sum += w2[i];
            }
            const double rem2 = 1.0 - beta2;
            if (rem2 > 1e-15 && w2_sum > 1e-15) {
                for (int i = 0; i < n; ++i) out_marg[i] += rem1 * rem2 * (w2[i] / w2_sum);
            }
        } else {
            for (int i = 0; i < n; ++i) out_marg[i] += rem1 * p1[i];
        }
        return;
    }

    if (mode == TokenTreeRejectMode::DualSourceMtpFirst) {
        // Step 1: stochastic t_MTP ~ q, Step 2: deterministic t_SAM (fixed_tokens[0]) on residual p^{(1)}
        double beta1 = 0.0;
        double w1[kTokenTreeMaxSupport]{};
        double w1_sum = 0.0;
        for (int i = 0; i < n; ++i) {
            const double qi = (q_over_ids != nullptr && q_over_ids[i] > 0.0) ? q_over_ids[i] : 0.0;
            const double acc_i = (std::min)(p[i], qi);
            out_marg[i] += acc_i;
            beta1 += acc_i;
            w1[i] = (p[i] > qi) ? (p[i] - qi) : 0.0;
            w1_sum += w1[i];
        }
        const double rem1 = 1.0 - beta1;
        if (rem1 <= 1e-15 || w1_sum <= 1e-15) return;
        double p1[kTokenTreeMaxSupport]{};
        for (int i = 0; i < n; ++i) p1[i] = w1[i] / w1_sum;

        const int sam_i = (n_fixed > 0) ? find_idx(fixed_tokens[0]) : -1;
        const double p1_sam = (sam_i >= 0) ? p1[sam_i] : 0.0;
        if (sam_i >= 0) out_marg[sam_i] += rem1 * p1_sam;
        const double rem2 = 1.0 - p1_sam;
        if (rem2 > 1e-15) {
            double rsum = 0.0;
            for (int i = 0; i < n; ++i) if (i != sam_i) rsum += p1[i];
            for (int i = 0; i < n; ++i) {
                if (i != sam_i && rsum > 0.0) out_marg[i] += rem1 * rem2 * (p1[i] / rsum);
            }
        }
        return;
    }

    // SequoiaRRSw: exact enumeration over all 2-sibling without-replacement pairs (t1 ~ q, t2 ~ q | t2 != t1)
    // (For general m=2 siblings; extends inductively to any m.)
    if (q_over_ids == nullptr) {
        for (int i = 0; i < n; ++i) out_marg[i] = p[i];
        return;
    }
    for (int t1 = 0; t1 < n; ++t1) {
        const double qt1 = q_over_ids[t1];
        if (!(qt1 > 0.0)) continue;
        // Step 1 given t1:
        const double alpha1 = (p[t1] > 0.0) ? (std::min)(1.0, p[t1] / qt1) : 0.0;
        out_marg[t1] += qt1 * alpha1;
        const double rej1_prob = qt1 * (1.0 - alpha1);
        if (rej1_prob <= 1e-18) continue;

        double r1[kTokenTreeMaxSupport]{};
        double r1_sum = 0.0;
        for (int i = 0; i < n; ++i) {
            r1[i] = (p[i] > q_over_ids[i]) ? (p[i] - q_over_ids[i]) : 0.0;
            r1_sum += r1[i];
        }
        if (r1_sum <= 1e-15) {
            out_marg[t1] += rej1_prob;
            continue;
        }
        for (int i = 0; i < n; ++i) r1[i] /= r1_sum;

        // Step 2: t2 ~ q^{(2)}(. | t1) without replacement
        double q2_z = 0.0;
        for (int i = 0; i < n; ++i) if (i != t1 && q_over_ids[i] > 0.0) q2_z += q_over_ids[i];
        if (q2_z <= 1e-15) {
            for (int i = 0; i < n; ++i) out_marg[i] += rej1_prob * r1[i];
            continue;
        }
        for (int t2 = 0; t2 < n; ++t2) {
            if (t2 == t1 || !(q_over_ids[t2] > 0.0)) continue;
            const double q2_t2 = q_over_ids[t2] / q2_z;
            const double w_pair = rej1_prob * q2_t2;
            const double alpha2 = (r1[t2] > 0.0) ? (std::min)(1.0, r1[t2] / q2_t2) : 0.0;
            out_marg[t2] += w_pair * alpha2;
            const double rej2_prob = w_pair * (1.0 - alpha2);
            if (rej2_prob <= 1e-18) continue;

            double r2[kTokenTreeMaxSupport]{};
            double r2_sum = 0.0;
            for (int i = 0; i < n; ++i) {
                const double q2_i = (i != t1 && q_over_ids[i] > 0.0) ? (q_over_ids[i] / q2_z) : 0.0;
                r2[i] = (r1[i] > q2_i) ? (r1[i] - q2_i) : 0.0;
                r2_sum += r2[i];
            }
            if (r2_sum <= 1e-15) {
                out_marg[t2] += rej2_prob;
            } else {
                for (int i = 0; i < n; ++i) out_marg[i] += rej2_prob * (r2[i] / r2_sum);
            }
        }
    }
}

// =================================================================================================
// 5. CUDA Sidecar Kernel Dispatch & Verifier Runtime Hook
// =================================================================================================

namespace cuda {

/// Compute scratch bytes needed by `token_tree_sample_logits_agx` for `(T, n_vocab)`.
size_t token_tree_sample_scratch_bytes_agx(int T, int n_vocab) noexcept;

/// Full-vocab exact `KL = 0.000000` tree rejection sampler on GPU (2-stage zero-reg-spill kernels):
///   Stage 1: penalties + logit_bias + exact top-k per 4096-vocab chunk.
///   Stage 2: warp merge + top_p/min_p/temperature/double softmax + exact rejection chain.
bool token_tree_sample_logits_agx(const float* d_logits, int T, int n_vocab,
                                  const int32_t* d_history, int history_len,
                                  const strata::kernels::SamplerParams& sp,
                                  const TokenTreeNodeDesc* d_nodes,
                                  void* d_scratch, size_t scratch_bytes,
                                  int32_t* d_out_tok, int32_t* d_out_acc_child,
                                  void* stream) noexcept;

/// Direct normalized-support exact `KL = 0.000000` tree rejection sampler on GPU (for fast parity
/// & microbenchmarks against `sample_token_tree_node_host`).
bool token_tree_sample_probs_agx(const int32_t* d_ids, const double* d_probs, const int32_t* d_n_keep,
                                 int T, const TokenTreeNodeDesc* d_nodes,
                                 uint64_t seed, uint64_t pos0,
                                 int32_t* d_out_tok, int32_t* d_out_acc_child,
                                 void* stream) noexcept;

}  // namespace cuda

/// Optional per-window tree draft specification supplied before `Verifier::run_tree16` when using
/// stochastic `SequoiaRRSw` / `DualSourceSamFirst` / `DualSourceMtpFirst` modes (defaults to
/// exact `TargetOnly` when unset).
void verifier_set_token_tree_spec_agx(const TokenTreeNodeDesc* nodes, int T) noexcept;
void verifier_clear_token_tree_spec_agx() noexcept;

/// Verifier runtime hook called via 1-line `STRATA_AGX_IF(...)` inside `verify.cpp` sampled block.
/// Executes exact `KL = 0.000000` multi-branch tree rejection sampling on GPU and writes per-node
/// tokens to `m_out` (`T` int32s, device/mapped). Returns true iff handled.
bool verifier_try_sample_token_tree_agx(const ExtPtr<VerifierExt>& ext,
                                        const float* d_head_logits, int T, int n_vocab,
                                        const int32_t* d_hist, int hist_len,
                                        const strata::kernels::SamplerParams& sp,
                                        const strata::spec::TreePlan16& tree,
                                        int32_t* m_out, void* stream) noexcept;

}  // namespace strata::agx
