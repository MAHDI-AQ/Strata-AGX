#pragma once
// include/strata/agx/iso_token_tree.hpp - WT=32 Iso-Budget 2-Branch Exact KL=0.0 Verification Tree
// Planner, Dead-Branch MoE Expert Pruning Descriptor, Pure-FP32 Philox-4x32-10 PRNG, and
// Bit-Exact Sequential Residual Rejection Sampler (`STRATA_TOKEN_TREE_ISO2=1`, default=0).
//
// Self-contained header with zero FP64 arithmetic (`DMUL/DADD/DFMA/DSETP = 0`) so host C++20 and
// CUDA `sm_86`/`sm_89` kernels produce bit-identical (`memcmp == 0`) results with 0 B ptxas local reg-spills.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#if defined(__CUDACC__)
#define STRATA_AGX_ISO_TT_HD __host__ __device__ __forceinline__
#else
#define STRATA_AGX_ISO_TT_HD inline
#endif

namespace strata::agx {

inline constexpr int kIsoTreeMaxNodes = 32;
inline constexpr int kIsoTreeHighBatchGate = 4;
inline constexpr int kIsoTreeMaxSupport = 64;
inline constexpr int kIsoTreeSamConfLcs = 6;
inline constexpr int kIsoTreeSamConfMinDrafts = 3;
inline constexpr int kIsoTreeSamModLcs = 3;

inline constexpr uint8_t kIsoTreeBranchRoot = 0u;
inline constexpr uint8_t kIsoTreeBranchA = 1u;
inline constexpr uint8_t kIsoTreeBranchB = 2u;

// =================================================================================================
// 1. Pure-FP32 IEEE-754 Round-to-Nearest Helpers & Deterministic Philox-4x32-10 PRNG (0 FP64)
// =================================================================================================

STRATA_AGX_ISO_TT_HD bool iso_is_finite_f32(float x) noexcept {
#if defined(__CUDA_ARCH__)
    return ((__float_as_uint(x) & 0x7F800000u) != 0x7F800000u);
#else
    uint32_t bits = 0u;
    std::memcpy(&bits, &x, sizeof(bits));
    return (bits & 0x7F800000u) != 0x7F800000u;
#endif
}

STRATA_AGX_ISO_TT_HD float iso_clamp01_f32(float x, float nonfinite_fallback = 0.0f) noexcept {
    if (!iso_is_finite_f32(x)) return nonfinite_fallback;
    if (x < 0.0f) return 0.0f;
    if (x > 1.0f) return 1.0f;
    return x;
}

STRATA_AGX_ISO_TT_HD float iso_fadd_rn(float a, float b) noexcept {
#if defined(__CUDA_ARCH__)
    return __fadd_rn(a, b);
#else
    return a + b;
#endif
}

STRATA_AGX_ISO_TT_HD float iso_fsub_rn(float a, float b) noexcept {
#if defined(__CUDA_ARCH__)
    return __fsub_rn(a, b);
#else
    return a - b;
#endif
}

STRATA_AGX_ISO_TT_HD float iso_fquot_rn(float a, float b) noexcept {
#if defined(__CUDA_ARCH__)
    return __fdiv_rn(a, b);
#else
    return a / b;
#endif
}

STRATA_AGX_ISO_TT_HD float iso_kahan_sum_f32(const float* arr, int n) noexcept {
    float sum = 0.0f;
    float comp = 0.0f;
    for (int i = 0; i < n; ++i) {
        const float y = iso_fsub_rn(arr[i], comp);
        const float t = iso_fadd_rn(sum, y);
        comp = iso_fsub_rn(iso_fsub_rn(t, sum), y);
        sum = t;
    }
    return sum;
}

STRATA_AGX_ISO_TT_HD uint32_t iso_tree_mulhi_u32(uint32_t a, uint32_t b) noexcept {
#if defined(__CUDA_ARCH__)
    return __umulhi(a, b);
#else
    return static_cast<uint32_t>((static_cast<uint64_t>(a) * static_cast<uint64_t>(b)) >> 32);
#endif
}

STRATA_AGX_ISO_TT_HD void iso_tree_philox_round(uint32_t& c0, uint32_t& c1, uint32_t& c2,
                                                uint32_t& c3, uint32_t k0, uint32_t k1) noexcept {
    constexpr uint32_t kM0 = 0xD2511F53u;
    constexpr uint32_t kM1 = 0xCD9E8D57u;
    const uint32_t hi0 = iso_tree_mulhi_u32(kM0, c0);
    const uint32_t lo0 = kM0 * c0;
    const uint32_t hi1 = iso_tree_mulhi_u32(kM1, c2);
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

/// Pure-FP32 deterministic Philox-4x32-10 uniform draw in `[0.0f, 1.0f)` with exact host/device
/// bitwise match: `(c0 >> 8) * (1.0f / 16777216.0f)`. Zero FP64 instructions.
STRATA_AGX_ISO_TT_HD float iso_tree_philox_u01_f32(uint64_t seed, uint64_t pos,
                                                   uint32_t sibling_rank,
                                                   uint32_t stream_tag = 0u) noexcept {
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
        iso_tree_philox_round(c0, c1, c2, c3, k0, k1);
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return static_cast<float>(c0 >> 8) * (1.0f / 16777216.0f);
}

// =================================================================================================
// 2. WT=32 Iso-Budget 2-Branch Token-Tree Planner (`IsoTokenTreeInput` -> `IsoTokenTreePlan`)
// =================================================================================================

enum class IsoTreeSourceKind : uint8_t {
    LinearSam = 0,
    LinearMtp = 1,
    ForkMtpTop2 = 2,
    ForkDualSourceMtpSam = 3,
    ForkDualSourceSamMtp = 4,
};

struct IsoTokenTreeInput {
    int32_t budget_W = 4;                  ///< Total node budget W, clamped to [2, 32]
    int32_t batch_size = 1;                ///< Active concurrency (> 4 forces single-path linear)
    float   fork_thresh = 0.60f;           ///< Confidence gate below which MTP top-2 fork activates
    int32_t root_tok = 0;                  ///< Anchor root token tok[0]

    // Top-1 MTP candidate & linear continuation
    int32_t mtp_t1 = -1;
    float   mtp_p1 = 0.0f;
    const int32_t* mtp_chain1 = nullptr;
    const float*   mtp_chain1_p = nullptr;
    int32_t mtp_chain1_n = 0;

    // Top-2 MTP candidate & linear continuation
    int32_t mtp_t2 = -1;
    float   mtp_p2 = 0.0f;
    const int32_t* mtp_chain2 = nullptr;
    const float*   mtp_chain2_p = nullptr;
    int32_t mtp_chain2_n = 0;

    // Optional SAM continuation
    const int32_t* sam_tok = nullptr;
    const float*   sam_prob = nullptr;     ///< Optional per-token SAM probs (derived from sam_lcs if null)
    int32_t sam_n = 0;
    int32_t sam_lcs = 0;
};

struct IsoTokenTreePlan {
    int32_t parent[kIsoTreeMaxNodes]{};          ///< parent[0] = -1, parent[u] in [0..u-1]
    int32_t depth[kIsoTreeMaxNodes]{};           ///< depth[0] = 0, depth[u] = depth[parent[u]] + 1
    uint8_t branch_id[kIsoTreeMaxNodes]{};       ///< 0 = root, 1 = branch A, 2 = branch B
    uint8_t node_is_sam[kIsoTreeMaxNodes]{};     ///< 1 if node originates from SAM, else 0
    int32_t tok[kIsoTreeMaxNodes]{};             ///< Anchor/draft token ID
    float   draft_prob[kIsoTreeMaxNodes]{};      ///< Per-node conditional draft probability in [0, 1]
    float   path_surv_prob[kIsoTreeMaxNodes]{};  ///< prod_{v on path(root->u)} draft_prob[v]
    int32_t n_nodes = 1;                         ///< Active node count in [1..32]
    int32_t len_a = 0;                           ///< Node count on Branch A
    int32_t len_b = 0;                           ///< Node count on Branch B (0 when linear)
    int32_t child_a_idx = -1;                    ///< Root child index for Branch A (-1 if none)
    int32_t child_b_idx = -1;                    ///< Root child index for Branch B (-1 if not forked)
    int32_t max_gdn_stack = 0;                   ///< 0 linear, 1 root-forked (strictly <= 1)
    IsoTreeSourceKind source = IsoTreeSourceKind::LinearMtp;
    bool    forked = false;
    uint8_t pad0[2]{};
};

static_assert(std::is_trivially_copyable_v<IsoTokenTreeInput>,
              "IsoTokenTreeInput must be trivially copyable");
static_assert(std::is_trivially_copyable_v<IsoTokenTreePlan>,
              "IsoTokenTreePlan must be trivially copyable");

namespace detail {

inline int iso_count_valid_tokens(const int32_t* toks, int n, int cap) noexcept {
    if (toks == nullptr || n <= 0 || cap <= 0) return 0;
    const int lim = (n < cap) ? n : cap;
    int valid = 0;
    while (valid < lim && toks[valid] >= 0) ++valid;
    return valid;
}

inline void iso_fill_plan_arrays(IsoTokenTreePlan& plan, int32_t root_tok,
                                 const int32_t* tok_a, const float* prob_a, int len_a, bool a_is_sam,
                                 const int32_t* tok_b, const float* prob_b, int len_b, bool b_is_sam,
                                 IsoTreeSourceKind src) noexcept {
    plan = IsoTokenTreePlan{};
    for (int i = 0; i < kIsoTreeMaxNodes; ++i) {
        plan.parent[i] = -1;
        plan.tok[i] = -1;
    }
    plan.parent[0] = -1;
    plan.depth[0] = 0;
    plan.branch_id[0] = kIsoTreeBranchRoot;
    plan.node_is_sam[0] = 0u;
    plan.tok[0] = root_tok;
    plan.draft_prob[0] = 1.0f;
    plan.path_surv_prob[0] = 1.0f;
    plan.source = src;

    int cur = 1;
    if (len_a > 0 && tok_a != nullptr) {
        plan.child_a_idx = cur;
        int prev = 0;
        float surv = 1.0f;
        for (int i = 0; i < len_a && cur < kIsoTreeMaxNodes; ++i) {
            const float dp = iso_clamp01_f32(prob_a[i], 0.0f);
            surv *= dp;
            plan.parent[cur] = prev;
            plan.depth[cur] = i + 1;
            plan.branch_id[cur] = kIsoTreeBranchA;
            plan.node_is_sam[cur] = a_is_sam ? 1u : 0u;
            plan.tok[cur] = tok_a[i];
            plan.draft_prob[cur] = dp;
            plan.path_surv_prob[cur] = surv;
            prev = cur;
            ++cur;
        }
        plan.len_a = cur - plan.child_a_idx;
    }

    // Strict sibling deduplication guard at root: never admit Branch B if its root token matches Branch A.
    const bool b_distinct =
        (len_b > 0 && tok_b != nullptr &&
         (plan.child_a_idx < 0 || tok_b[0] != plan.tok[plan.child_a_idx]));
    if (b_distinct && cur < kIsoTreeMaxNodes) {
        plan.child_b_idx = cur;
        int prev = 0;
        float surv = 1.0f;  // Independent path survival starting fresh at root (NEVER multiplied by Branch A)
        for (int i = 0; i < len_b && cur < kIsoTreeMaxNodes; ++i) {
            const float dp = iso_clamp01_f32(prob_b[i], 0.0f);
            surv *= dp;
            plan.parent[cur] = prev;
            plan.depth[cur] = i + 1;
            plan.branch_id[cur] = kIsoTreeBranchB;
            plan.node_is_sam[cur] = b_is_sam ? 1u : 0u;
            plan.tok[cur] = tok_b[i];
            plan.draft_prob[cur] = dp;
            plan.path_surv_prob[cur] = surv;
            prev = cur;
            ++cur;
        }
        plan.len_b = cur - plan.child_b_idx;
    }

    plan.n_nodes = cur;
    plan.forked = (plan.child_a_idx >= 0 && plan.child_b_idx >= 0 && plan.len_a >= 1 && plan.len_b >= 1);
    plan.max_gdn_stack = plan.forked ? 1 : 0;
}

}  // namespace detail

/// Plan a WT=32 iso-budget 2-branch token tree with strict high-batch MoE safety (`batch_size > 4`
/// forces linear), sibling deduplication, independent per-branch `path_surv_prob`, and `max_gdn_stack <= 1`.
inline IsoTokenTreePlan plan_iso2_token_tree(const IsoTokenTreeInput& in) noexcept {
    const int W = std::clamp(static_cast<int>(in.budget_W), 2, kIsoTreeMaxNodes);
    const int max_drafts = W - 1;
    const float thresh = !iso_is_finite_f32(in.fork_thresh)
                             ? 0.60f
                             : std::clamp(in.fork_thresh, 0.05f, 0.95f);
    const float p1 = iso_clamp01_f32(in.mtp_p1, 0.0f);
    const float p2 = iso_clamp01_f32(in.mtp_p2, 0.0f);

    // Prepare candidate linear arrays (bounded by kIsoTreeMaxNodes - 1 = 31).
    int32_t m1_tok[kIsoTreeMaxNodes]{};
    float   m1_prob[kIsoTreeMaxNodes]{};
    int     m1_len = 0;
    if (in.mtp_t1 >= 0) {
        m1_tok[0] = in.mtp_t1;
        m1_prob[0] = p1;
        m1_len = 1;
        const int c1_n = detail::iso_count_valid_tokens(in.mtp_chain1, in.mtp_chain1_n, max_drafts - 1);
        for (int i = 0; i < c1_n; ++i) {
            m1_tok[m1_len] = in.mtp_chain1[i];
            m1_prob[m1_len] = (in.mtp_chain1_p != nullptr)
                                  ? iso_clamp01_f32(in.mtp_chain1_p[i], p1)
                                  : p1;
            ++m1_len;
        }
    }

    int32_t m2_tok[kIsoTreeMaxNodes]{};
    float   m2_prob[kIsoTreeMaxNodes]{};
    int     m2_len = 0;
    if (in.mtp_t2 >= 0) {
        m2_tok[0] = in.mtp_t2;
        m2_prob[0] = p2;
        m2_len = 1;
        const int c2_n = detail::iso_count_valid_tokens(in.mtp_chain2, in.mtp_chain2_n, max_drafts - 1);
        for (int i = 0; i < c2_n; ++i) {
            m2_tok[m2_len] = in.mtp_chain2[i];
            m2_prob[m2_len] = (in.mtp_chain2_p != nullptr)
                                  ? iso_clamp01_f32(in.mtp_chain2_p[i], p2)
                                  : p2;
            ++m2_len;
        }
    }

    const float raw_sam_step =
        std::clamp(0.55f + 0.08f * static_cast<float>(in.sam_lcs - kIsoTreeSamModLcs), 0.55f, 0.88f);
    int32_t sam_tok_arr[kIsoTreeMaxNodes]{};
    float   sam_prob_arr[kIsoTreeMaxNodes]{};
    const int sam_len = detail::iso_count_valid_tokens(in.sam_tok, in.sam_n, max_drafts);
    for (int i = 0; i < sam_len; ++i) {
        sam_tok_arr[i] = in.sam_tok[i];
        sam_prob_arr[i] = (in.sam_prob != nullptr)
                              ? iso_clamp01_f32(in.sam_prob[i], raw_sam_step)
                              : raw_sam_step;
    }

    const bool confident_sam =
        (sam_len >= kIsoTreeSamConfMinDrafts && in.sam_lcs >= kIsoTreeSamConfLcs);

    IsoTokenTreePlan plan{};

    // 1. High-batch MoE guard: batch_size > 4 ALWAYS forces single-path linear.
    if (in.batch_size > kIsoTreeHighBatchGate) {
        if (confident_sam) {
            detail::iso_fill_plan_arrays(plan, in.root_tok,
                                         sam_tok_arr, sam_prob_arr, sam_len, true,
                                         nullptr, nullptr, 0, false,
                                         IsoTreeSourceKind::LinearSam);
        } else if (m1_len > 0) {
            detail::iso_fill_plan_arrays(plan, in.root_tok,
                                         m1_tok, m1_prob, m1_len, false,
                                         nullptr, nullptr, 0, false,
                                         IsoTreeSourceKind::LinearMtp);
        } else if (sam_len > 0) {
            detail::iso_fill_plan_arrays(plan, in.root_tok,
                                         sam_tok_arr, sam_prob_arr, sam_len, true,
                                         nullptr, nullptr, 0, false,
                                         IsoTreeSourceKind::LinearSam);
        } else {
            detail::iso_fill_plan_arrays(plan, in.root_tok,
                                         nullptr, nullptr, 0, false,
                                         nullptr, nullptr, 0, false,
                                         IsoTreeSourceKind::LinearMtp);
        }
        return plan;
    }

    // Helper: compute exact expected accepted draft count of a linear chain.
    auto expected_chain = [](const float* probs, int len) noexcept -> float {
        float surv = 1.0f;
        float e = 0.0f;
        for (int i = 0; i < len; ++i) {
            surv *= probs[i];
            e += surv;
        }
        return e;
    };

    const float e_lin_mtp = expected_chain(m1_prob, m1_len);
    const float e_lin_sam = confident_sam ? expected_chain(sam_prob_arr, sam_len) : -1.0f;
    const float e_lin_best = (confident_sam && e_lin_sam >= e_lin_mtp) ? e_lin_sam : e_lin_mtp;

    // 2. Low-batch (batch_size <= 4) Candidate A: Dual-Source SAM + MTP fork.
    bool dual_ok = false;
    float dual_exp = -1.0f;
    int dual_m_len = 0;
    int dual_s_len = 0;
    float dual_sam_prob[kIsoTreeMaxNodes]{};
    float dual_mtp_prob[kIsoTreeMaxNodes]{};
    if (W >= 3 && m1_len >= 1 && sam_len >= 1 && in.sam_lcs >= kIsoTreeSamModLcs &&
        sam_tok_arr[0] != m1_tok[0]) {
        for (int i = 0; i < m1_len; ++i) dual_mtp_prob[i] = m1_prob[i];
        for (int i = 0; i < sam_len; ++i) dual_sam_prob[i] = sam_prob_arr[i];

        // Keep root probabilities coherent (p_A + p_B <= 1) when caller did not provide explicit sam_prob.
        if (in.sam_prob == nullptr) {
            if (confident_sam) {
                const float rem_m = (1.0f - dual_sam_prob[0] > 0.0f) ? (1.0f - dual_sam_prob[0]) : 0.0f;
                if (dual_mtp_prob[0] > rem_m) dual_mtp_prob[0] = rem_m;
            } else {
                const float rem_s = (1.0f - p1 > 0.0f) ? (1.0f - p1) : 0.0f;
                if (dual_sam_prob[0] > rem_s) dual_sam_prob[0] = rem_s;
            }
        }

        // Best-first iso-budget split across MTP and SAM chains (1 + dual_m_len + dual_s_len <= W).
        dual_m_len = 1;
        dual_s_len = 1;
        float surv_m = dual_mtp_prob[0];
        float surv_s = dual_sam_prob[0];
        dual_exp = surv_m + surv_s;
        while (1 + dual_m_len + dual_s_len < W) {
            const bool can_m = (dual_m_len < m1_len);
            const bool can_s = (dual_s_len < sam_len);
            if (!can_m && !can_s) break;
            const float next_m = can_m ? (surv_m * dual_mtp_prob[dual_m_len]) : -1.0f;
            const float next_s = can_s ? (surv_s * dual_sam_prob[dual_s_len]) : -1.0f;
            if (can_m && (!can_s || next_m >= next_s)) {
                surv_m = next_m;
                dual_exp += surv_m;
                ++dual_m_len;
            } else {
                surv_s = next_s;
                dual_exp += surv_s;
                ++dual_s_len;
            }
        }
        if (dual_exp > e_lin_best + 1e-6f) {
            dual_ok = true;
        }
    }

    // 3. Low-batch (batch_size <= 4) Candidate B: Top-2 MTP root fork.
    bool mtp2_ok = false;
    float mtp2_exp = -1.0f;
    int mtp2_a_len = 0;
    int mtp2_b_len = 0;
    const float p1_tail = std::pow(p1, static_cast<float>(W - 1));
    if (W >= 3 && m1_len >= 1 && m2_len >= 1 && m2_tok[0] != m1_tok[0] &&
        p1 < thresh && p2 > p1_tail) {
        mtp2_a_len = 1;
        mtp2_b_len = 1;
        float surv_a = m1_prob[0];
        float surv_b = m2_prob[0];
        mtp2_exp = surv_a + surv_b;
        while (1 + mtp2_a_len + mtp2_b_len < W) {
            const bool can_a = (mtp2_a_len < m1_len);
            const bool can_b = (mtp2_b_len < m2_len);
            if (!can_a && !can_b) break;
            const float next_a = can_a ? (surv_a * m1_prob[mtp2_a_len]) : -1.0f;
            const float next_b = can_b ? (surv_b * m2_prob[mtp2_b_len]) : -1.0f;
            // Preserve len_a >= len_b >= 1 whenever Branch A still has continuation tokens.
            if (can_a && (!can_b || mtp2_b_len >= mtp2_a_len || next_a >= next_b)) {
                surv_a = next_a;
                mtp2_exp += surv_a;
                ++mtp2_a_len;
            } else {
                surv_b = next_b;
                mtp2_exp += surv_b;
                ++mtp2_b_len;
            }
        }
        mtp2_ok = true;
    }

    // 4. Select winning plan.
    if (dual_ok && (!mtp2_ok || dual_exp >= mtp2_exp)) {
        const bool sam_primary =
            (dual_s_len > dual_m_len) ||
            (dual_s_len == dual_m_len && dual_sam_prob[0] > dual_mtp_prob[0]);
        if (sam_primary) {
            detail::iso_fill_plan_arrays(plan, in.root_tok,
                                         sam_tok_arr, dual_sam_prob, dual_s_len, true,
                                         m1_tok, dual_mtp_prob, dual_m_len, false,
                                         IsoTreeSourceKind::ForkDualSourceSamMtp);
        } else {
            detail::iso_fill_plan_arrays(plan, in.root_tok,
                                         m1_tok, dual_mtp_prob, dual_m_len, false,
                                         sam_tok_arr, dual_sam_prob, dual_s_len, true,
                                         IsoTreeSourceKind::ForkDualSourceMtpSam);
        }
        return plan;
    }

    if (mtp2_ok) {
        detail::iso_fill_plan_arrays(plan, in.root_tok,
                                     m1_tok, m1_prob, mtp2_a_len, false,
                                     m2_tok, m2_prob, mtp2_b_len, false,
                                     IsoTreeSourceKind::ForkMtpTop2);
        return plan;
    }

    if (confident_sam) {
        detail::iso_fill_plan_arrays(plan, in.root_tok,
                                     sam_tok_arr, sam_prob_arr, sam_len, true,
                                     nullptr, nullptr, 0, false,
                                     IsoTreeSourceKind::LinearSam);
    } else if (m1_len > 0) {
        detail::iso_fill_plan_arrays(plan, in.root_tok,
                                     m1_tok, m1_prob, m1_len, false,
                                     nullptr, nullptr, 0, false,
                                     IsoTreeSourceKind::LinearMtp);
    } else if (sam_len > 0) {
        detail::iso_fill_plan_arrays(plan, in.root_tok,
                                     sam_tok_arr, sam_prob_arr, sam_len, true,
                                     nullptr, nullptr, 0, false,
                                     IsoTreeSourceKind::LinearSam);
    } else {
        detail::iso_fill_plan_arrays(plan, in.root_tok,
                                     nullptr, nullptr, 0, false,
                                     nullptr, nullptr, 0, false,
                                     IsoTreeSourceKind::LinearMtp);
    }
    return plan;
}

// =================================================================================================
// 3. Dead-Branch & Survival-Cutoff MoE Expert Pruning Descriptor (`alignas(64)`, 256 bytes)
// =================================================================================================

struct alignas(64) IsoTreeMoeTruncDesc {
    float    path_surv_prob[kIsoTreeMaxNodes]{};  // 128 B
    int16_t  parent[kIsoTreeMaxNodes]{};          //  64 B
    uint8_t  branch_id[kIsoTreeMaxNodes]{};       //  32 B
    float    tau = 0.0f;                          //   4 B
    int32_t  n_nodes = 1;                         //   4 B
    uint32_t dead_branch_mask = 0u;               //   4 B (bit 1 = Branch A, bit 2 = Branch B; bit 0 ignored)
    uint32_t flags = 0u;                          //   4 B
    uint32_t pad[4]{};                            //  16 B -> exact 256 B
};

static_assert(sizeof(IsoTreeMoeTruncDesc) == 256, "IsoTreeMoeTruncDesc must be exactly 256 bytes");
static_assert(alignof(IsoTreeMoeTruncDesc) == 64, "IsoTreeMoeTruncDesc must be 64-byte aligned");
static_assert(std::is_trivially_copyable_v<IsoTreeMoeTruncDesc>,
              "IsoTreeMoeTruncDesc must be trivially copyable");

/// Build an `IsoTreeMoeTruncDesc` from a planned tree, survival cutoff `tau`, and `dead_branch_mask`.
/// Bit 0 of `dead_branch_mask` is masked off so root (`u == 0`) can NEVER be pruned.
inline IsoTreeMoeTruncDesc iso_tree_build_moe_desc(const IsoTokenTreePlan& plan, float tau,
                                                   uint32_t dead_branch_mask) noexcept {
    IsoTreeMoeTruncDesc d{};
    const int n = std::clamp(static_cast<int>(plan.n_nodes), 1, kIsoTreeMaxNodes);
    d.n_nodes = n;
    d.tau = (!iso_is_finite_f32(tau) || tau < 0.0f) ? 0.0f : tau;
    d.dead_branch_mask = dead_branch_mask & ~1u;
    d.flags = 0u;
    for (int u = 0; u < kIsoTreeMaxNodes; ++u) {
        if (u < n) {
            d.path_surv_prob[u] = (u == 0) ? 1.0f : iso_clamp01_f32(plan.path_surv_prob[u], 1.0f);
            d.parent[u] = static_cast<int16_t>((u == 0) ? -1 : plan.parent[u]);
            d.branch_id[u] = (u == 0) ? kIsoTreeBranchRoot : plan.branch_id[u];
        } else {
            d.path_surv_prob[u] = 0.0f;
            d.parent[u] = -1;
            d.branch_id[u] = kIsoTreeBranchRoot;
        }
    }
    return d;
}

/// Host mirror of the GPU liveness & nearest-live-ancestor computation.
/// Returns `-1` if node `u` is live (must remain 0-ULP untouched), or the nearest live ancestor
/// index in `[0..u-1]` (`0` = root, NEVER a sibling branch) if node `u` is pruned.
inline int iso_tree_compute_live_src_row(const IsoTreeMoeTruncDesc& d, int u) noexcept {
    const int n = std::clamp(static_cast<int>(d.n_nodes), 1, kIsoTreeMaxNodes);
    if (u <= 0 || u >= n) return -1;

    const float tau = (!iso_is_finite_f32(d.tau) || d.tau < 0.0f) ? 0.0f : d.tau;
    const uint32_t dead_mask = d.dead_branch_mask & ~1u;
    if (!(tau > 0.0f) && dead_mask == 0u) return -1;

    uint8_t live[kIsoTreeMaxNodes]{};
    live[0] = 1u;
    for (int v = 1; v <= u; ++v) {
        const int p = static_cast<int>(d.parent[v]);
        const uint8_t b = d.branch_id[v];
        const float raw_ps = d.path_surv_prob[v];
        const float ps = !iso_is_finite_f32(raw_ps) ? 1.0f : raw_ps;
        const bool parent_live = (p >= 0 && p < v) ? (live[p] != 0u) : false;
        const bool dead_br = ((b == kIsoTreeBranchA || b == kIsoTreeBranchB) &&
                              ((dead_mask & (1u << b)) != 0u));
        const bool below_tau = (tau > 0.0f && ps < tau);
        live[v] = (parent_live && !dead_br && !below_tau) ? 1u : 0u;
    }

    if (live[u] != 0u) return -1;

    int anc = static_cast<int>(d.parent[u]);
    int steps = 0;
    while (anc > 0 && anc < u && live[anc] == 0u && steps < kIsoTreeMaxNodes) {
        anc = static_cast<int>(d.parent[anc]);
        ++steps;
    }
    if (anc < 0 || anc >= u || live[anc] == 0u) anc = 0;
    return anc;
}

// =================================================================================================
// 4. Exact KL=0.0 Two-Branch Sequential Residual Rejection Sampler (`IsoTreeSampleDesc` / `Out`)
// =================================================================================================

struct IsoTreeSampleDesc {
    uint64_t seed = 0ull;
    uint64_t pos0 = 0ull;
    float    temperature = 0.0f;           ///< <= 0.0f: Greedy; > 0.0f: exact FP32 residual stochastic
    int32_t  n_nodes = 1;                  ///< Active nodes in [1..32]
    int32_t  child_a_idx = -1;             ///< Root Branch A child index (-1 if none)
    int32_t  child_b_idx = -1;             ///< Root Branch B child index (-1 if not forked)
    uint8_t  forked = 0u;                  ///< 1 if root has 2 distinct branches A and B
    uint8_t  use_full_draft_q = 0u;        ///< 0: scalar draft_q_scalar (1.0f point-mass); 1: full draft_q_prob[]
    uint8_t  pad0[2]{};

    int32_t  parent[kIsoTreeMaxNodes]{};
    int32_t  depth[kIsoTreeMaxNodes]{};
    int32_t  next_child[kIsoTreeMaxNodes]{};     ///< Single linear child for depth >= 1 nodes (-1 if leaf)
    uint8_t  branch_id[kIsoTreeMaxNodes]{};
    int32_t  tok[kIsoTreeMaxNodes]{};
    float    draft_q_scalar[kIsoTreeMaxNodes]{}; ///< Scalar q_u in (0, 1] (default 1.0f for point-mass KL=0)
    int32_t  n_support[kIsoTreeMaxNodes]{};      ///< Post-filter support size in [1..64] per node

    int32_t  support_tok[kIsoTreeMaxNodes][kIsoTreeMaxSupport]{};
    float    support_prob[kIsoTreeMaxNodes][kIsoTreeMaxSupport]{};
    float    draft_q_prob[kIsoTreeMaxNodes][kIsoTreeMaxSupport]{};
};

struct IsoTreeSampleOut {
    int32_t accepted_nodes[kIsoTreeMaxNodes]{};  ///< [0..n_accepted-1] valid, rest -1
    int32_t accepted_toks[kIsoTreeMaxNodes]{};   ///< [0..n_accepted-1] emitted tokens (last == bonus_tok), rest -1
    int32_t n_accepted = 1;                      ///< >= 1 (always includes root + accepted drafts)
    int32_t chosen_branch = 0;                   ///< 0 = none/bonus-at-root, 1 = Branch A, 2 = Branch B
    int32_t bonus_tok = -1;                      ///< Bonus/residual token emitted at end of accepted path
    int32_t reserved = 0;                        ///< Explicit zero pad for memcmp == 0 parity
};

static_assert(sizeof(IsoTreeSampleOut) == 272, "IsoTreeSampleOut must be 272 bytes with zero implicit padding");
static_assert(std::is_trivially_copyable_v<IsoTreeSampleDesc>,
              "IsoTreeSampleDesc must be trivially copyable");
static_assert(std::is_trivially_copyable_v<IsoTreeSampleOut>,
              "IsoTreeSampleOut must be trivially copyable");

/// Initialize an `IsoTreeSampleDesc` topology from an `IsoTokenTreePlan`.
/// Defaults `draft_q_scalar[u] = 1.0f` and `use_full_draft_q = 0` (exact KL=0 point-mass drafts).
inline void iso_tree_init_sample_desc(IsoTreeSampleDesc& desc, const IsoTokenTreePlan& plan,
                                      uint64_t seed, uint64_t pos0, float temperature) noexcept {
    desc = IsoTreeSampleDesc{};
    desc.seed = seed;
    desc.pos0 = pos0;
    desc.temperature = temperature;
    const int n = std::clamp(static_cast<int>(plan.n_nodes), 1, kIsoTreeMaxNodes);
    desc.n_nodes = n;
    desc.child_a_idx = plan.child_a_idx;
    desc.child_b_idx = plan.child_b_idx;
    desc.forked = plan.forked ? 1u : 0u;
    desc.use_full_draft_q = 0u;

    for (int u = 0; u < kIsoTreeMaxNodes; ++u) {
        desc.parent[u] = -1;
        desc.depth[u] = 0;
        desc.next_child[u] = -1;
        desc.branch_id[u] = kIsoTreeBranchRoot;
        desc.tok[u] = -1;
        desc.draft_q_scalar[u] = 1.0f;
        desc.n_support[u] = 0;
    }
    for (int u = 0; u < n; ++u) {
        desc.parent[u] = plan.parent[u];
        desc.depth[u] = plan.depth[u];
        desc.branch_id[u] = plan.branch_id[u];
        desc.tok[u] = plan.tok[u];
        desc.draft_q_scalar[u] = 1.0f;
    }
    for (int v = 1; v < n; ++v) {
        const int p = plan.parent[v];
        if (p > 0 && p < v && desc.next_child[p] < 0) {
            desc.next_child[p] = v;
        }
    }
}

namespace detail {

/// Normalize non-negative finite FP32 support weights in-place via strict Kahan sum + IEEE RN quotient.
/// Sanitizes NaN / +/-Inf / negative weights to 0.0f and recovers cleanly if finite weights overflow sum.
STRATA_AGX_ISO_TT_HD void iso_normalize_support_f32(float* p, int n) noexcept {
    float mx = 0.0f;
    for (int i = 0; i < n; ++i) {
        const float v = p[i];
        const float clean = (!iso_is_finite_f32(v) || v < 0.0f) ? 0.0f : v;
        p[i] = clean;
        if (clean > mx) mx = clean;
    }
    if (!(mx > 0.0f)) {
        if (n > 0) {
            p[0] = 1.0f;
            for (int i = 1; i < n; ++i) p[i] = 0.0f;
        }
        return;
    }
    const float z = iso_kahan_sum_f32(p, n);
    if (iso_is_finite_f32(z) && z > 0.0f) {
        for (int i = 0; i < n; ++i) {
            p[i] = iso_fquot_rn(p[i], z);
        }
    } else {
        for (int i = 0; i < n; ++i) {
            p[i] = iso_fquot_rn(p[i], mx);
        }
        const float z2 = iso_kahan_sum_f32(p, n);
        if (iso_is_finite_f32(z2) && z2 > 0.0f) {
            for (int i = 0; i < n; ++i) {
                p[i] = iso_fquot_rn(p[i], z2);
            }
        }
    }
}

/// Exact greedy argmax over support (finite values strictly beat NaN/+Inf/-Inf; lowest token ID breaks ties).
STRATA_AGX_ISO_TT_HD int32_t iso_argmax_support_f32(const int32_t* tok, const float* p,
                                                    int n) noexcept {
    if (n <= 0) return 0;
    int best = 0;
    bool best_fin = iso_is_finite_f32(p[0]);
    float best_p = best_fin ? p[0] : -1.0f;
    int32_t best_t = tok[0];
    for (int i = 1; i < n; ++i) {
        const bool fin = iso_is_finite_f32(p[i]);
        const float v = fin ? p[i] : -1.0f;
        const int32_t t = tok[i];
        const bool better =
            (fin && !best_fin) ||
            (fin == best_fin && (v > best_p || (v == best_p && t < best_t)));
        if (better) {
            best = i;
            best_fin = fin;
            best_p = v;
            best_t = t;
        }
    }
    return tok[best];
}

/// Exact inverse-CDF draw over normalized FP32 support using strict Kahan prefix sum.
STRATA_AGX_ISO_TT_HD int32_t iso_icdf_sample_f32(const int32_t* tok, const float* p,
                                                 int n, float u) noexcept {
    if (n <= 0) return 0;
    float cum = 0.0f;
    float comp = 0.0f;
    int last_pos = 0;
    for (int i = 0; i < n; ++i) {
        const float w = p[i];
        if (w > 0.0f) {
            last_pos = i;
            const float y = iso_fsub_rn(w, comp);
            const float t = iso_fadd_rn(cum, y);
            comp = iso_fsub_rn(iso_fsub_rn(t, cum), y);
            cum = t;
            if (u < cum) return tok[i];
        }
    }
    return tok[last_pos];
}

/// Single sequential residual rejection step (`arXiv:2305.09781`) operating in-place on FP32 `p[0..n-1]`.
/// Returns true iff `cand_tok` is accepted; otherwise updates `p[0..n-1]` to the exact normalized
/// residual distribution `r(x) / Z` (if `Z <= 0`, falls back to accepting `cand_tok`).
/// When `use_full_q != 0`, subtracts full normalized draft vector `q[0..n-1]` and renormalizes `q`
/// excluding `cand_tok` for without-replacement sibling step 2.
STRATA_AGX_ISO_TT_HD bool iso_try_residual_step_f32(const int32_t* tok, float* p, float* q,
                                                    int n, int32_t cand_tok, float q_scalar_raw,
                                                    uint8_t use_full_q, uint64_t seed, uint64_t pos,
                                                    uint32_t sibling_rank) noexcept {
    float p_c = 0.0f;
    float q_vec_c = 0.0f;
    for (int i = 0; i < n; ++i) {
        if (tok[i] == cand_tok) {
            p_c = p[i];
            if (use_full_q != 0u) q_vec_c = q[i];
            break;
        }
    }

    const bool full_q_active = (use_full_q != 0u && q_vec_c > 0.0f);
    float q_c = 1.0f;
    if (full_q_active) {
        q_c = q_vec_c;
    } else {
        q_c = iso_clamp01_f32(q_scalar_raw, 1.0f);
        if (!(q_c > 0.0f)) q_c = 1.0f;
    }

    const float alpha =
        (p_c > 0.0f) ? ((p_c >= q_c) ? 1.0f : iso_fquot_rn(p_c, q_c)) : 0.0f;
    const float u_draw = iso_tree_philox_u01_f32(seed, pos, sibling_rank, 1u);
    if (p_c > 0.0f && u_draw < alpha) {
        return true;
    }

    // Form exact residual r(x) = max(0, p(x) - q_step(x))
    for (int i = 0; i < n; ++i) {
        const float sub = full_q_active ? q[i] : ((tok[i] == cand_tok) ? q_c : 0.0f);
        const float ri = iso_fsub_rn(p[i], sub);
        p[i] = (ri > 0.0f) ? ri : 0.0f;
    }
    const float z = iso_kahan_sum_f32(p, n);
    if (!iso_is_finite_f32(z) || !(z > 0.0f)) {
        // Fallback when zero residual mass remains (impossible for valid q <= 1 unless p(c)==1).
        return true;
    }
    for (int i = 0; i < n; ++i) {
        p[i] = iso_fquot_rn(p[i], z);
    }

    // For without-replacement full-Q sibling step 2, exclude `cand_tok` from `q` and renormalize.
    if (full_q_active) {
        for (int i = 0; i < n; ++i) {
            if (tok[i] == cand_tok) q[i] = 0.0f;
        }
        const float qz = iso_kahan_sum_f32(q, n);
        if (iso_is_finite_f32(qz) && qz > 0.0f) {
            for (int i = 0; i < n; ++i) {
                q[i] = iso_fquot_rn(q[i], qz);
            }
        }
    }
    return false;
}

/// Evaluate root (`u == 0`): selects accepted child node (`child_a_idx` or `child_b_idx`) or sets
/// `out_bonus_tok` and returns `-1` if rejected at root. Bit-identical on host and device.
STRATA_AGX_ISO_TT_HD int32_t iso_eval_root_node_f32(const int32_t* tok, float* p, float* q, int n,
                                                    bool greedy, uint8_t use_full_q,
                                                    int32_t child_a_idx, int32_t tok_a, float q_a,
                                                    int32_t child_b_idx, int32_t tok_b, float q_b,
                                                    uint64_t seed, uint64_t pos0,
                                                    int32_t& out_chosen_branch,
                                                    int32_t& out_bonus_tok) noexcept {
    if (n <= 0) {
        out_chosen_branch = 0;
        out_bonus_tok = 0;
        return -1;
    }

    const bool has_a = (child_a_idx > 0 && tok_a >= 0);
    const bool has_b = (child_b_idx > 0 && tok_b >= 0 && (!has_a || tok_b != tok_a));

    if (greedy) {
        const int32_t y = iso_argmax_support_f32(tok, p, n);
        if (has_a && y == tok_a) {
            out_chosen_branch = 1;
            return child_a_idx;
        }
        if (has_b && y == tok_b) {
            out_chosen_branch = 2;
            return child_b_idx;
        }
        out_chosen_branch = 0;
        out_bonus_tok = y;
        return -1;
    }

    iso_normalize_support_f32(p, n);
    if (use_full_q != 0u) {
        iso_normalize_support_f32(q, n);
    }

    if (has_a) {
        if (iso_try_residual_step_f32(tok, p, q, n, tok_a, q_a, use_full_q, seed, pos0, 0u)) {
            out_chosen_branch = 1;
            return child_a_idx;
        }
    }
    if (has_b) {
        if (iso_try_residual_step_f32(tok, p, q, n, tok_b, q_b, use_full_q, seed, pos0, 1u)) {
            out_chosen_branch = 2;
            return child_b_idx;
        }
    }

    const uint32_t bonus_rank = has_b ? 2u : (has_a ? 1u : 0u);
    const float u_bonus = iso_tree_philox_u01_f32(seed, pos0, bonus_rank, 2u);
    out_chosen_branch = 0;
    out_bonus_tok = iso_icdf_sample_f32(tok, p, n, u_bonus);
    return -1;
}

/// Evaluate linear continuation node `u >= 1` along the chosen branch (single child or leaf).
/// Returns accepted `next_child_idx`, or `-1` and sets `out_bonus_tok`.
STRATA_AGX_ISO_TT_HD int32_t iso_eval_linear_node_f32(const int32_t* tok, float* p, float* q, int n,
                                                      bool greedy, uint8_t use_full_q,
                                                      int32_t next_child_idx, int32_t next_tok,
                                                      float next_q, uint64_t seed, uint64_t pos,
                                                      int32_t& out_bonus_tok) noexcept {
    if (n <= 0) {
        out_bonus_tok = 0;
        return -1;
    }
    const bool has_c = (next_child_idx > 0 && next_tok >= 0);

    if (greedy) {
        const int32_t y = iso_argmax_support_f32(tok, p, n);
        if (has_c && y == next_tok) return next_child_idx;
        out_bonus_tok = y;
        return -1;
    }

    iso_normalize_support_f32(p, n);
    if (use_full_q != 0u) {
        iso_normalize_support_f32(q, n);
    }

    if (has_c) {
        if (iso_try_residual_step_f32(tok, p, q, n, next_tok, next_q, use_full_q, seed, pos, 0u)) {
            return next_child_idx;
        }
        const float u_bonus = iso_tree_philox_u01_f32(seed, pos, 1u, 2u);
        out_bonus_tok = iso_icdf_sample_f32(tok, p, n, u_bonus);
        return -1;
    }

    // Leaf node: draw bonus token directly from normalized p_u.
    const float u_bonus = iso_tree_philox_u01_f32(seed, pos, 0u, 2u);
    out_bonus_tok = iso_icdf_sample_f32(tok, p, n, u_bonus);
    return -1;
}

}  // namespace detail

/// Host exact KL=0.0 two-branch sequential residual rejection sampler (bit-exact match with CUDA kernel).
inline IsoTreeSampleOut iso_tree_reject_sample_host(const IsoTreeSampleDesc& desc) noexcept {
    IsoTreeSampleOut out{};
    for (int i = 0; i < kIsoTreeMaxNodes; ++i) {
        out.accepted_nodes[i] = -1;
        out.accepted_toks[i] = -1;
    }
    out.accepted_nodes[0] = 0;
    out.n_accepted = 1;
    out.chosen_branch = 0;
    out.bonus_tok = 0;
    out.reserved = 0;

    const int n_nodes = std::clamp(static_cast<int>(desc.n_nodes), 1, kIsoTreeMaxNodes);
    const bool greedy = (!iso_is_finite_f32(desc.temperature) || desc.temperature <= 0.0f);

    int32_t w_tok[kIsoTreeMaxSupport]{};
    float   w_p[kIsoTreeMaxSupport]{};
    float   w_q[kIsoTreeMaxSupport]{};

    auto load_node = [&](int u) noexcept -> int {
        const int n_sup = std::clamp(static_cast<int>(desc.n_support[u]), 0, kIsoTreeMaxSupport);
        for (int i = 0; i < n_sup; ++i) {
            w_tok[i] = desc.support_tok[u][i];
            w_p[i] = desc.support_prob[u][i];
            w_q[i] = (desc.use_full_draft_q != 0u) ? desc.draft_q_prob[u][i] : 0.0f;
        }
        return n_sup;
    };

    // 1. Evaluate root node u = 0
    const int n_sup0 = load_node(0);
    const int32_t ca = (desc.child_a_idx > 0 && desc.child_a_idx < n_nodes) ? desc.child_a_idx : -1;
    const int32_t cb = (desc.forked != 0u && desc.child_b_idx > 0 && desc.child_b_idx < n_nodes)
                           ? desc.child_b_idx
                           : -1;
    const int32_t tok_a = (ca > 0) ? desc.tok[ca] : -1;
    const float   q_a = (ca > 0) ? desc.draft_q_scalar[ca] : 1.0f;
    const int32_t tok_b = (cb > 0) ? desc.tok[cb] : -1;
    const float   q_b = (cb > 0) ? desc.draft_q_scalar[cb] : 1.0f;

    int32_t bonus = 0;
    int32_t branch = 0;
    int32_t cur = detail::iso_eval_root_node_f32(w_tok, w_p, w_q, n_sup0, greedy,
                                                 desc.use_full_draft_q,
                                                 ca, tok_a, q_a, cb, tok_b, q_b,
                                                 desc.seed, desc.pos0, branch, bonus);
    out.chosen_branch = branch;
    if (cur < 0) {
        out.accepted_toks[0] = bonus;
        out.bonus_tok = bonus;
        out.n_accepted = 1;
        return out;
    }

    out.accepted_toks[0] = desc.tok[cur];
    out.accepted_nodes[1] = cur;
    out.n_accepted = 2;

    // 2. Walk linearly down the accepted branch depth = 1..L
    while (cur > 0 && cur < n_nodes && out.n_accepted <= kIsoTreeMaxNodes) {
        const int n_sup = load_node(cur);
        const int32_t raw_nc = desc.next_child[cur];
        const int32_t nc = (raw_nc > cur && raw_nc < n_nodes && out.n_accepted < kIsoTreeMaxNodes)
                               ? raw_nc
                               : -1;
        const int32_t ntok = (nc > 0) ? desc.tok[nc] : -1;
        const float   nq = (nc > 0) ? desc.draft_q_scalar[nc] : 1.0f;
        const uint64_t pos = desc.pos0 + static_cast<uint64_t>(desc.depth[cur] > 0 ? desc.depth[cur] : 0);

        int32_t step_bonus = 0;
        const int32_t nxt = detail::iso_eval_linear_node_f32(w_tok, w_p, w_q, n_sup, greedy,
                                                             desc.use_full_draft_q,
                                                             nc, ntok, nq, desc.seed, pos,
                                                             step_bonus);
        if (nxt < 0) {
            out.accepted_toks[out.n_accepted - 1] = step_bonus;
            out.bonus_tok = step_bonus;
            break;
        }
        out.accepted_toks[out.n_accepted - 1] = desc.tok[nxt];
        out.accepted_nodes[out.n_accepted] = nxt;
        ++out.n_accepted;
        cur = nxt;
    }
    return out;
}

// =================================================================================================
// 5. CUDA Launcher Declarations (`engine/src/agx/cuda/iso_token_tree_agx.cu`)
// =================================================================================================

namespace cuda {

bool try_iso_tree_moe_trunc_mask_agx(const IsoTreeMoeTruncDesc* m_desc,
                                     int32_t* expert_ids,
                                     int tb,
                                     int n_rows,
                                     int k_experts,
                                     void* stream) noexcept;

bool try_iso_tree_reject_sample_agx(const IsoTreeSampleDesc* d_desc,
                                    IsoTreeSampleOut* d_out,
                                    int n_trees,
                                    void* stream) noexcept;

}  // namespace cuda

}  // namespace strata::agx
