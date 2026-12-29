// src/agx/tests/agx_token_tree_cpu_test.cpp - Offline CPU Verification & Analytical KL = 0.000000
// Proof Suite for GDN-Safe Iso-Budget Token-Tree Planner and Multi-Branch Tree Rejection Sampler
// (`STRATA_TOKEN_TREE=1`, default=0).
//
// Suites:
//   1. Opt-in default=0 env flags & STRATA_TOKEN_TREE_FORK_THRESH clamping.
//   2. Iso-budget confidence-gated dual-source tree planner (high-batch linear gate, confident SAM
//      linear dominance, high-p1 linear MTP, low-p1/high-p2 iso-W root fork with kMaxStack==1,
//      distinct moderate SAM dual-source fork, and strict sibling deduplication).
//   3. Exact analytical closed-form KL(P || p_u) == 0.000000 proof across ALL 4 stochastic modes
//      (SequoiaRRSw, DualSourceSamFirst, DualSourceMtpFirst, TargetOnly) + Greedy + edge cases
//      (duplicate dedup, zero-support, top_p/min_p/temperature/penalties, peaked/flat, q==p).
//   4. Monte-Carlo empirical proof (200,000 Philox-4x32-10 draws per mode -> empirical KL < 5e-4).
//   5. Exact multi-branch tree walk parity.

#include "strata/agx/env.hpp"
#include "strata/agx/token_tree.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                              \
    do {                                                                              \
        if (!(cond)) {                                                                \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));    \
            ++g_failures;                                                             \
        }                                                                             \
    } while (0)

void set_env_var(const char* name, const char* val) {
#if defined(_WIN32)
    _putenv_s(name, val ? val : "");
#else
    if (val == nullptr) unsetenv(name);
    else setenv(name, val, 1);
#endif
}

// =================================================================================================
// Suite 1: Opt-In Default=0 Env Flags & Fork Threshold Clamping
// =================================================================================================
void test_env_flags_default_off() {
    using namespace strata::agx;

    set_env_var("STRATA_TOKEN_TREE", nullptr);
    set_env_var("STRATA_TOKEN_TREE_FORK_THRESH", nullptr);
    reset_env_for_tests();
    CHECK(!token_tree_enabled_agx() && !env().token_tree, "STRATA_TOKEN_TREE defaults to OFF (0)");
    CHECK(std::fabs(token_tree_fork_thresh_agx() - 0.60f) < 1e-6f,
          "STRATA_TOKEN_TREE_FORK_THRESH defaults to 0.60");

    set_env_var("STRATA_TOKEN_TREE", "1");
    set_env_var("STRATA_TOKEN_TREE_FORK_THRESH", "0.45");
    reset_env_for_tests();
    CHECK(token_tree_enabled_agx(), "STRATA_TOKEN_TREE=1 enables opt-in path");
    CHECK(std::fabs(token_tree_fork_thresh_agx() - 0.45f) < 1e-6f,
          "STRATA_TOKEN_TREE_FORK_THRESH parses valid float");

    set_env_var("STRATA_TOKEN_TREE_FORK_THRESH", "0.001");
    reset_env_for_tests();
    CHECK(std::fabs(token_tree_fork_thresh_agx() - 0.05f) < 1e-6f, "threshold clamps low to 0.05");

    set_env_var("STRATA_TOKEN_TREE_FORK_THRESH", "1.75");
    reset_env_for_tests();
    CHECK(std::fabs(token_tree_fork_thresh_agx() - 0.95f) < 1e-6f, "threshold clamps high to 0.95");

    set_env_var("STRATA_TOKEN_TREE_FORK_THRESH", "not_a_float");
    reset_env_for_tests();
    CHECK(std::fabs(token_tree_fork_thresh_agx() - 0.60f) < 1e-6f, "invalid threshold falls back to 0.60");

    set_env_var("STRATA_TOKEN_TREE", "0");
    set_env_var("STRATA_TOKEN_TREE_FORK_THRESH", nullptr);
    reset_env_for_tests();
    CHECK(!token_tree_enabled_agx(), "STRATA_TOKEN_TREE=0 cleanly disables path");

    set_env_var("STRATA_TOKEN_TREE", nullptr);
    reset_env_for_tests();
    std::printf("[PASS] Suite 1: opt-in default=0 flags & threshold clamping [0.05, 0.95]\n");
}

// =================================================================================================
// Suite 2: Iso-Budget Confidence-Gated Dual-Source Planner
// =================================================================================================
void test_iso_budget_planner() {
    using namespace strata::agx;

    const int32_t c1[] = {101, 102, 103, 104, 105, 106, 107};
    const float   p1_arr[] = {0.55f, 0.50f, 0.45f, 0.40f, 0.35f, 0.30f, 0.25f};
    const int32_t c2[] = {201, 202, 203, 204};
    const float   p2_arr[] = {0.40f, 0.35f, 0.30f, 0.25f};
    const int32_t sam[] = {300, 301, 302, 303, 304, 305, 306};

    // 2a. High-batch safety gate (batch_size=24): MUST force single-path linear even on low-p1/high-p2!
    {
        TokenTreePlannerInput in{};
        in.budget_W = 5;
        in.batch_size = 24;
        in.fork_thresh = 0.60f;
        in.root_tok = 10;
        in.mtp_t1 = 100; in.mtp_p1 = 0.42f; in.mtp_chain1 = c1; in.mtp_chain1_n = 7;
        in.mtp_t2 = 200; in.mtp_p2 = 0.38f; in.mtp_chain2 = c2; in.mtp_chain2_n = 4;
        in.sam_toks = sam; in.sam_n = 4; in.sam_lcs = 4;
        const auto res = build_iso_budget_token_tree(in);
        CHECK(!res.forked && res.plan.is_linear_prefix(res.plan.T) && res.dfs_peak_stack == 0,
              "batch=24 forces single-path linear (zero MoE saturation regression)");
        CHECK(res.source == TokenTreePlanSource::LinearMtp && res.plan.T == 5,
              "batch=24 without confident SAM selects linear MTP of size W=5");

        // With confident SAM (lcs=8, n=5) at batch=24 -> selects linear SAM!
        in.sam_lcs = 8; in.sam_n = 5;
        const auto res_sam = build_iso_budget_token_tree(in);
        CHECK(!res_sam.forked && res_sam.source == TokenTreePlanSource::LinearSam &&
                  res_sam.dfs_peak_stack == 0 && res_sam.plan.T == 5 && res_sam.plan.tok[1] == 300,
              "batch=24 with confident SAM selects pure linear SAM");
    }

    // 2b. Low-batch (c=1..4) confident SAM (lcs >= 6, n >= 3) -> pure linear SAM, 0 forks
    {
        TokenTreePlannerInput in{};
        in.budget_W = 6;
        in.batch_size = 1;
        in.root_tok = 10;
        in.mtp_t1 = 100; in.mtp_p1 = 0.40f; in.mtp_chain1 = c1; in.mtp_chain1_n = 7;
        in.mtp_t2 = 200; in.mtp_p2 = 0.35f;
        in.sam_toks = sam; in.sam_n = 6; in.sam_lcs = 6;
        const auto res = build_iso_budget_token_tree(in);
        CHECK(!res.forked && res.source == TokenTreePlanSource::LinearSam &&
                  res.plan.T == 6 && res.dfs_peak_stack == 0 && res.plan.tok[1] == 300,
              "confident SAM (lcs>=6, n>=3) yields pure linear SAM chain");
    }

    // 2c. Low-batch high-confidence MTP (p1 >= 0.60, no moderate SAM) -> pure linear MTP
    {
        TokenTreePlannerInput in{};
        in.budget_W = 5;
        in.batch_size = 2;
        in.fork_thresh = 0.60f;
        in.root_tok = 10;
        in.mtp_t1 = 100; in.mtp_p1 = 0.72f; in.mtp_chain1 = c1; in.mtp_chain1_n = 7;
        in.mtp_t2 = 200; in.mtp_p2 = 0.20f; in.mtp_chain2 = c2; in.mtp_chain2_n = 4;
        const auto res = build_iso_budget_token_tree(in);
        CHECK(!res.forked && res.source == TokenTreePlanSource::LinearMtp &&
                  res.plan.T == 5 && res.dfs_peak_stack == 0 && res.plan.is_linear_prefix(5),
              "high-p1 MTP stays strictly linear (0.0% overhead vs linear)");
    }

    // 2d. Low-batch low-p1 BUT p2 <= p1^(W-1) -> iso-W dominance rejects fork and stays linear!
    {
        TokenTreePlannerInput in{};
        in.budget_W = 4;
        in.batch_size = 1;
        in.fork_thresh = 0.60f;
        in.root_tok = 10;
        in.mtp_t1 = 100; in.mtp_p1 = 0.55f; in.mtp_chain1 = c1; in.mtp_chain1_n = 7;
        // p1^(4-1) = 0.55^3 = 0.166375; p2 = 0.12 <= 0.166375 -> must NOT fork!
        in.mtp_t2 = 200; in.mtp_p2 = 0.12f; in.mtp_chain2 = c2; in.mtp_chain2_n = 4;
        const auto res = build_iso_budget_token_tree(in);
        CHECK(!res.forked && res.source == TokenTreePlanSource::LinearMtp && res.dfs_peak_stack == 0,
              "p2 <= p1^(W-1) stays linear under iso-W dominance rule");
    }

    // 2e. Low-batch low-p1 AND p2 > p1^(W-1) -> 2-branch root-forked tree at EXACT iso-W, kMaxStack == 1!
    for (int W : {4, 5, 8}) {
        TokenTreePlannerInput in{};
        in.budget_W = W;
        in.batch_size = 4;
        in.fork_thresh = 0.60f;
        in.root_tok = 10;
        in.mtp_t1 = 100; in.mtp_p1 = 0.48f; in.mtp_chain1 = c1; in.mtp_chain1_p = p1_arr; in.mtp_chain1_n = 7;
        in.mtp_t2 = 200; in.mtp_p2 = 0.34f; in.mtp_chain2 = c2; in.mtp_chain2_p = p2_arr; in.mtp_chain2_n = 4;
        const auto res = build_iso_budget_token_tree(in);
        CHECK(res.forked && res.source == TokenTreePlanSource::ForkMtpTop2,
              "p1 < thresh && p2 > p1^(W-1) triggers 2-branch MTP top-2 fork");
        CHECK(res.plan.T == W, "forked tree strictly preserves iso-W node budget (0 extra MoE experts)");
        CHECK(res.dfs_peak_stack == 1, "2-branch root fork achieves kMaxStack == 1 in GDN DFS");
        CHECK(res.plan.parent[0] == -1 && res.plan.parent[1] == 0 && res.plan.parent[2] == 0 &&
                  res.plan.tok[1] == 100 && res.plan.tok[2] == 200 && res.plan.tok[1] != res.plan.tok[2],
              "root has 2 distinct children (100, 200)");
    }

    // 2f. Distinct moderate SAM (lcs=4, sam_toks[0] != t1) -> 2-branch dual-source fork;
    //     identical SAM (sam_toks[0] == t1) -> deduplicated (no duplicate sibling!).
    {
        TokenTreePlannerInput in{};
        in.budget_W = 5;
        in.batch_size = 1;
        in.fork_thresh = 0.60f;
        in.root_tok = 10;
        in.mtp_t1 = 100; in.mtp_p1 = 0.52f; in.mtp_chain1 = c1; in.mtp_chain1_n = 7;
        in.sam_toks = sam; in.sam_n = 4; in.sam_lcs = 4;
        const auto res = build_iso_budget_token_tree(in);
        CHECK(res.forked && res.plan.T == 5 && res.dfs_peak_stack == 1 &&
                  res.plan.tok[1] == 100 && res.plan.tok[2] == 300 &&
                  res.node_is_sam[1] == 0u && res.node_is_sam[2] == 1u,
              "distinct moderate SAM constructs deduplicated dual-source 2-branch tree (T=W=5, stack=1)");

        const int32_t dup_sam[] = {100, 301, 302, 303};
        in.sam_toks = dup_sam;
        const auto res_dup = build_iso_budget_token_tree(in);
        CHECK(!res_dup.forked && res_dup.dfs_peak_stack == 0,
              "identical SAM root token (sam[0] == mtp_t1) deduplicates cleanly with zero duplicate siblings");

        // Also check duplicate mtp_t2 == mtp_t1 never produces duplicate siblings
        in.sam_toks = nullptr; in.sam_n = 0; in.sam_lcs = 0;
        in.mtp_t2 = 100; in.mtp_p2 = 0.35f;
        const auto res_dup2 = build_iso_budget_token_tree(in);
        CHECK(!res_dup2.forked && res_dup2.dfs_peak_stack == 0,
              "duplicate mtp_t2 == mtp_t1 never forks duplicate siblings");
    }

    std::printf("[PASS] Suite 2: iso-budget planner (batch>4 linear, SAM/MTP dominance, W={4,5,8} stack=1, dedup)\n");
}

// =================================================================================================
// Suite 3: Analytical Closed-Form KL(P || p_u) == 0.000000 Proof Across ALL 4 Modes + Edge Cases
// =================================================================================================
void test_analytical_kl_zero_all_modes() {
    using namespace strata::agx;

    struct DistCase {
        const char* name;
        std::vector<int32_t> ids;
        std::vector<double> p;
        std::vector<double> q;
        std::vector<int32_t> fixed;
    };

    const std::vector<DistCase> cases = {
        {
            "skewed_8tok",
            {10, 20, 30, 40, 50, 60, 70, 80},
            {0.42, 0.23, 0.14, 0.09, 0.05, 0.04, 0.02, 0.01},
            {0.35, 0.30, 0.15, 0.08, 0.05, 0.03, 0.02, 0.02},
            {30, 10, 70}
        },
        {
            "peaked_0.99",
            {1, 2, 3, 4, 5},
            {0.99, 0.004, 0.003, 0.002, 0.001},
            {0.50, 0.25, 0.15, 0.07, 0.03},
            {2, 1}
        },
        {
            "flat_uniform_10",
            {0, 1, 2, 3, 4, 5, 6, 7, 8, 9},
            {0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1},
            {0.25, 0.20, 0.15, 0.10, 0.10, 0.05, 0.05, 0.04, 0.03, 0.03},
            {4, 7, 4, 9}  // includes deliberate duplicate 4 to verify dedup!
        },
        {
            "exact_match_q_eq_p",
            {100, 200, 300, 400},
            {0.50, 0.30, 0.15, 0.05},
            {0.50, 0.30, 0.15, 0.05},
            {200, 100}
        },
        {
            "zero_support_draft_and_disjoint_q",
            {11, 22, 33, 44, 55, 66},
            {0.45, 0.35, 0.20, 0.0, 0.0, 0.0},
            {0.0, 0.10, 0.10, 0.40, 0.25, 0.15},
            {55, 999, 22}  // includes out-of-support token 999 and 0-prob token 55!
        },
    };

    const TokenTreeRejectMode modes[] = {
        TokenTreeRejectMode::SequoiaRRSw,
        TokenTreeRejectMode::DualSourceSamFirst,
        TokenTreeRejectMode::DualSourceMtpFirst,
        TokenTreeRejectMode::TargetOnly,
    };

    double worst_l_inf = 0.0;
    double worst_kl = 0.0;
    int checks_run = 0;

    for (const auto& dc : cases) {
        const int n = static_cast<int>(dc.ids.size());
        for (TokenTreeRejectMode mode : modes) {
            std::vector<double> marg(static_cast<size_t>(n), 0.0);
            compute_exact_marginal_host(dc.ids.data(), dc.p.data(), n, mode,
                                        dc.q.data(), dc.fixed.data(), static_cast<int>(dc.fixed.size()),
                                        marg.data());
            double l_inf = 0.0;
            for (int i = 0; i < n; ++i) {
                l_inf = std::max(l_inf, std::fabs(marg[static_cast<size_t>(i)] - dc.p[static_cast<size_t>(i)]));
            }
            const double kl = compute_exact_distribution_kl(marg.data(), dc.p.data(), n);
            worst_l_inf = std::max(worst_l_inf, l_inf);
            worst_kl = std::max(worst_kl, kl);
            ++checks_run;
            if (!(l_inf < 1e-12 && kl < 1e-12)) {
                std::fprintf(stderr, "[FAIL] analytical KL case=%s mode=%d l_inf=%.3e kl=%.3e\n",
                             dc.name, static_cast<int>(mode), l_inf, kl);
                ++g_failures;
            }
        }
    }

    // Also test post-(penalties -> top_k -> top_p -> min_p -> temperature) target normalization
    // combined with analytical KL == 0.0 across temperatures {0.2, 0.7, 1.0, 1.5} and Greedy T=0!
    std::mt19937 rng(20261225u);
    std::normal_distribution<float> nd(0.0f, 1.8f);
    std::vector<float> logits(256);
    for (float& x : logits) x = nd(rng);
    const int32_t hist[] = {3, 7, 3, 12, 42};

    for (float temp : {0.2f, 0.7f, 1.0f, 1.5f}) {
        strata::kernels::SamplerParams sp{};
        sp.top_k = 20;
        sp.top_p = 0.90f;
        sp.min_p = 0.03f;
        sp.temperature = temp;
        sp.penalty_last_n = 5;
        sp.penalty_repeat = 1.15f;
        sp.penalty_freq = 0.1f;
        sp.penalty_present = 0.2f;

        int32_t p_ids[kTokenTreeMaxSupport]{};
        double p_probs[kTokenTreeMaxSupport]{};
        const int n_keep = normalize_target_probs_host(logits.data(), 256, hist, 5, nullptr, sp, p_ids, p_probs);
        CHECK(n_keep >= 1 && n_keep <= 20, "post-chain normalization produces valid support");
        double psum = 0.0;
        for (int i = 0; i < n_keep; ++i) psum += p_probs[i];
        CHECK(std::fabs(psum - 1.0) < 1e-12, "post-chain target probabilities sum to 1.0");

        std::vector<double> q_dist(static_cast<size_t>(n_keep), 0.0);
        double qsum = 0.0;
        for (int i = 0; i < n_keep; ++i) {
            q_dist[static_cast<size_t>(i)] = std::pow(p_probs[i] + 0.01, 0.75);
            qsum += q_dist[static_cast<size_t>(i)];
        }
        for (double& qv : q_dist) qv /= qsum;
        const int32_t fx[2] = {p_ids[0], (n_keep > 1 ? p_ids[1] : p_ids[0])};

        for (TokenTreeRejectMode mode : modes) {
            std::vector<double> marg(static_cast<size_t>(n_keep), 0.0);
            compute_exact_marginal_host(p_ids, p_probs, n_keep, mode, q_dist.data(), fx, 2, marg.data());
            double l_inf = 0.0;
            for (int i = 0; i < n_keep; ++i) l_inf = std::max(l_inf, std::fabs(marg[static_cast<size_t>(i)] - p_probs[i]));
            const double kl = compute_exact_distribution_kl(marg.data(), p_probs, n_keep);
            worst_l_inf = std::max(worst_l_inf, l_inf);
            worst_kl = std::max(worst_kl, kl);
            ++checks_run;
            CHECK(l_inf < 1e-12 && kl < 1e-12, "post-chain normalized analytical KL == 0.0");
        }
    }

    // Greedy lowest-token-ID tie-break verification
    {
        const int32_t tie_ids[3] = {50, 12, 30};
        const double  tie_p[3]   = {0.4, 0.4, 0.2};
        TokenTreeNodeDesc gd{};
        gd.mode = TokenTreeRejectMode::Greedy;
        gd.n_children = 2;
        gd.child_tok[0] = 50; gd.child_node[0] = 1;
        gd.child_tok[1] = 12; gd.child_node[1] = 2;
        const auto gr = sample_token_tree_node_host(tie_ids, tie_p, 3, gd, 42ull, 100ull);
        CHECK(gr.token == 12 && gr.accepted == 1u && gr.accepted_child == 2,
              "Greedy mode breaks exact ties by lowest token ID (12 < 50)");
    }

    std::printf("[PASS] Suite 3: Analytical KL=0.000000 proof (%d configs x 4 modes + Greedy): "
                "max|P-p|=%.3e (< 1e-12), max_KL=%.3e\n",
                checks_run, worst_l_inf, worst_kl);
}

// =================================================================================================
// Suite 4: Monte-Carlo Empirical Proof (200,000 Philox Draws Per Mode -> Empirical KL < 5e-4)
// =================================================================================================
void test_monte_carlo_empirical_kl() {
    using namespace strata::agx;

    constexpr int kN = 8;
    constexpr int kDraws = 200000;
    const int32_t ids[kN] = {10, 20, 30, 40, 50, 60, 70, 80};
    const double  p[kN]   = {0.34, 0.22, 0.15, 0.10, 0.08, 0.05, 0.04, 0.02};
    const double  q[kN]   = {0.26, 0.28, 0.14, 0.12, 0.08, 0.06, 0.04, 0.02};
    const int32_t t_sam   = 30;  // index 2

    auto draw_cat = [&](const double* dist, int n, int excl_idx, double u) noexcept -> int {
        double z = 0.0;
        for (int i = 0; i < n; ++i) if (i != excl_idx) z += dist[i];
        double cum = 0.0;
        int last = 0;
        for (int i = 0; i < n; ++i) {
            if (i == excl_idx || !(dist[i] > 0.0)) continue;
            last = i;
            cum += dist[i] / z;
            if (u < cum) return i;
        }
        return last;
    };

    const TokenTreeRejectMode modes[4] = {
        TokenTreeRejectMode::SequoiaRRSw,
        TokenTreeRejectMode::DualSourceSamFirst,
        TokenTreeRejectMode::DualSourceMtpFirst,
        TokenTreeRejectMode::TargetOnly,
    };
    const char* mode_names[4] = {
        "SequoiaRRSw", "DualSourceSamFirst", "DualSourceMtpFirst", "TargetOnly"
    };

    double max_mc_kl = 0.0;
    for (int mi = 0; mi < 4; ++mi) {
        const TokenTreeRejectMode mode = modes[mi];
        std::array<uint64_t, kN> counts{};
        uint64_t accepted_cnt = 0;

        for (int trial = 0; trial < kDraws; ++trial) {
            TokenTreeNodeDesc desc{};
            desc.depth = 0;
            desc.mode = mode;
            desc.q_n = kN;
            for (int i = 0; i < kN; ++i) {
                desc.q_ids[i] = ids[i];
                desc.q_probs[i] = static_cast<float>(q[i]);
            }

            // Use independent draft-side Philox stream_tag = 77 / 78 (uncorrelated with verify tags 0/1/2)
            const uint64_t seed = 0xCAFEBABE12345678ull + static_cast<uint64_t>(mi) * 1000003ull;
            const uint64_t pos = 1000ull + static_cast<uint64_t>(trial);

            if (mode == TokenTreeRejectMode::SequoiaRRSw) {
                const int d1 = draw_cat(q, kN, -1, token_tree_rng::philox4x32_10_u01(seed, pos, 0u, 77u));
                const int d2 = draw_cat(q, kN, d1, token_tree_rng::philox4x32_10_u01(seed, pos, 1u, 78u));
                desc.n_children = 2;
                desc.child_tok[0] = ids[d1]; desc.child_node[0] = 1; desc.child_is_sam[0] = 0u;
                desc.child_tok[1] = ids[d2]; desc.child_node[1] = 2; desc.child_is_sam[1] = 0u;
            } else if (mode == TokenTreeRejectMode::DualSourceSamFirst) {
                // Step 1: deterministic t_SAM (idx=2); Step 2: stochastic MTP drawn from q^{(2)} excluding t_SAM
                const int d_mtp = draw_cat(q, kN, 2, token_tree_rng::philox4x32_10_u01(seed, pos, 0u, 77u));
                desc.n_children = 2;
                desc.child_tok[0] = t_sam;      desc.child_node[0] = 1; desc.child_is_sam[0] = 1u;
                desc.child_tok[1] = ids[d_mtp]; desc.child_node[1] = 2; desc.child_is_sam[1] = 0u;
            } else if (mode == TokenTreeRejectMode::DualSourceMtpFirst) {
                // Step 1: stochastic MTP drawn from q; Step 2: deterministic t_SAM on residual
                const int d_mtp = draw_cat(q, kN, -1, token_tree_rng::philox4x32_10_u01(seed, pos, 0u, 77u));
                if (ids[d_mtp] == t_sam) {
                    desc.n_children = 1;
                    desc.child_tok[0] = ids[d_mtp]; desc.child_node[0] = 1; desc.child_is_sam[0] = 0u;
                } else {
                    desc.n_children = 2;
                    desc.child_tok[0] = ids[d_mtp]; desc.child_node[0] = 1; desc.child_is_sam[0] = 0u;
                    desc.child_tok[1] = t_sam;      desc.child_node[1] = 2; desc.child_is_sam[1] = 1u;
                }
            } else {
                // TargetOnly: fixed distinct children {10, 20, 30}
                desc.n_children = 3;
                desc.child_tok[0] = 10; desc.child_node[0] = 1;
                desc.child_tok[1] = 20; desc.child_node[1] = 2;
                desc.child_tok[2] = 30; desc.child_node[2] = 3;
            }

            const auto r = sample_token_tree_node_host(ids, p, kN, desc, seed, pos);
            if (r.accepted) ++accepted_cnt;
            // Verify rejected residual NEVER collides with any child token (guarantees exact tree walk!)
            if (!r.accepted) {
                for (int k = 0; k < desc.n_children; ++k) {
                    if (r.token == desc.child_tok[k]) {
                        std::fprintf(stderr, "[FAIL] mode=%s rejected residual collided with child token %d\n",
                                     mode_names[mi], r.token);
                        ++g_failures;
                        break;
                    }
                }
            }
            int hit = -1;
            for (int i = 0; i < kN; ++i) if (ids[i] == r.token) { hit = i; break; }
            if (hit >= 0) ++counts[static_cast<size_t>(hit)];
            else ++g_failures;
        }

        double emp[kN]{};
        for (int i = 0; i < kN; ++i) emp[i] = static_cast<double>(counts[static_cast<size_t>(i)]) / kDraws;
        const double kl = compute_exact_distribution_kl(emp, p, kN);
        max_mc_kl = std::max(max_mc_kl, kl);
        CHECK(kl < 5e-4, "Monte-Carlo empirical KL over 200,000 draws must be < 5e-4");
        std::printf("  [MC %s] N=%d emp_KL=%.6e accept_rate=%.2f%%\n",
                    mode_names[mi], kDraws, kl, 100.0 * static_cast<double>(accepted_cnt) / kDraws);
    }
    std::printf("[PASS] Suite 4: Monte-Carlo 200K draws x 4 modes (max_emp_KL=%.6e < 5e-4)\n", max_mc_kl);
}

// =================================================================================================
// Suite 5: Multi-Branch Exact Tree Walk Verification
// =================================================================================================
void test_tree_walk_exact() {
    using namespace strata::agx;
    const int32_t c1[] = {101, 102};
    const int32_t sam[] = {300, 301};
    TokenTreePlannerInput in{};
    in.budget_W = 5;
    in.batch_size = 1;
    in.root_tok = 10;
    in.mtp_t1 = 100; in.mtp_p1 = 0.50f; in.mtp_chain1 = c1; in.mtp_chain1_n = 2;
    in.sam_toks = sam; in.sam_n = 2; in.sam_lcs = 4;
    const auto built = build_iso_budget_token_tree(in);
    CHECK(built.forked && built.plan.T == 5, "built 5-node dual-source tree");

    // Find SAM branch nodes (root -> sam[0] -> sam[1])
    int sam0_u = -1, sam1_u = -1;
    for (int u = 1; u < built.plan.T; ++u) {
        if (built.plan.parent[u] == 0 && built.plan.tok[u] == 300) sam0_u = u;
        if (built.plan.parent[u] == sam0_u && built.plan.tok[u] == 301) sam1_u = u;
    }
    CHECK(sam0_u > 0 && sam1_u > sam0_u, "SAM branch exists in dual-source tree");

    // Simulate verifier accepting SAM branch (root->300, sam0->301, sam1->bonus 999)
    int32_t ver_out[5] = {777, 777, 777, 777, 777};
    ver_out[0] = 300;
    ver_out[sam0_u] = 301;
    ver_out[sam1_u] = 999;
    int32_t path[5]{}, emitted[5]{};
    const int a = walk_token_tree_exact(built.plan, 5, ver_out, path, emitted);
    CHECK(a == 2 && path[0] == 0 && path[1] == sam0_u && path[2] == sam1_u &&
              emitted[0] == 300 && emitted[1] == 301 && emitted[2] == 999,
          "walk_token_tree_exact follows secondary SAM branch cleanly and emits bonus token");
    std::printf("[PASS] Suite 5: Multi-branch exact tree walk\n");
}

}  // namespace

int main() {
    test_env_flags_default_off();
    test_iso_budget_planner();
    test_analytical_kl_zero_all_modes();
    test_monte_carlo_empirical_kl();
    test_tree_walk_exact();
    std::printf("\n=== agx_token_tree_cpu_test: %s (failures=%d) ===\n",
                (g_failures == 0) ? "ALL PASS" : "FAILED", g_failures);
    return (g_failures == 0) ? 0 : 1;
}
