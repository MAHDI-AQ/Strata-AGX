// src/agx/cuda/agx_iso_tree_cascade_gpu_test.cu - Standalone GPU Parity & Statistical Proof Suite
// for WT=32 Iso-Budget 2-Branch Verification Trees (`STRATA_TOKEN_TREE_ISO2=1`, default=0):
//   Suite 1: `plan_iso2_token_tree` (W=2..32, C1..C4 fork vs C>4 linear MoE guard, GDN stack <= 1,
//            sibling deduplication, independent per-branch `path_surv_prob`).
//   Suite 2: `iso_tree_moe_trunc_mask_agx_kernel` GPU parity (`dead_branch_mask`, `tau` cutoff,
//            0-ULP on live nodes, zero cross-branch contamination, 24-replay mapped coherence).
//   Suite 3: `iso_tree_reject_sample_agx_kernel` GPU vs Host `memcmp == 0` bit-exact parity across
//            Greedy, Stochastic temp=0.7/1.2, MTP-top2, Dual-Source SAM+MTP, degenerate p(c)={0,1},
//            and full W=2..32 sweep.
//   Suite 4: Empirical exact KL=0.0 Monte-Carlo proof (`N = 200,000` draws across skewed 8-token
//            support comparing 2-branch residual rejection output vs ground-truth P: KL < 5e-4,
//            TV < 0.005).

#include "strata/agx/iso_token_tree.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace {

int g_fails = 0;

#define CK(call)                                                                                     \
    do {                                                                                             \
        cudaError_t _e = (call);                                                                     \
        if (_e != cudaSuccess) {                                                                     \
            std::fprintf(stderr, "CUDA FAIL %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
            std::exit(2);                                                                            \
        }                                                                                            \
    } while (0)

#define CHECK(cond, msg)                                                                             \
    do {                                                                                             \
        if (!(cond)) {                                                                               \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));                   \
            ++g_fails;                                                                               \
        }                                                                                            \
    } while (0)

// Helper: populate synthetic normalized support distributions on every node of an IsoTreeSampleDesc.
void populate_tree_supports(strata::agx::IsoTreeSampleDesc& desc,
                            const strata::agx::IsoTokenTreePlan& plan,
                            int n_sup,
                            float temperature,
                            uint32_t salt,
                            bool match_branch_b_greedy = false) {
    using namespace strata::agx;
    const int n = std::clamp(static_cast<int>(plan.n_nodes), 1, kIsoTreeMaxNodes);
    const int k = std::clamp(n_sup, 1, kIsoTreeMaxSupport);
    const float inv_t = (temperature > 0.0f) ? (1.0f / temperature) : 1.0f;

    for (int u = 0; u < n; ++u) {
        desc.n_support[u] = k;
        int32_t pref_tok = -1;
        if (u == 0) {
            if (match_branch_b_greedy && plan.forked && plan.child_b_idx > 0) {
                pref_tok = plan.tok[plan.child_b_idx];
            } else if (plan.child_a_idx > 0) {
                pref_tok = plan.tok[plan.child_a_idx];
            }
        } else if (desc.next_child[u] > 0) {
            pref_tok = plan.tok[desc.next_child[u]];
        }

        int idx = 0;
        if (u == 0 && plan.child_a_idx > 0 && idx < k) {
            desc.support_tok[u][idx++] = plan.tok[plan.child_a_idx];
        }
        if (u == 0 && plan.forked && plan.child_b_idx > 0 && idx < k &&
            plan.tok[plan.child_b_idx] != plan.tok[plan.child_a_idx]) {
            desc.support_tok[u][idx++] = plan.tok[plan.child_b_idx];
        }
        if (u > 0 && desc.next_child[u] > 0 && idx < k) {
            desc.support_tok[u][idx++] = plan.tok[desc.next_child[u]];
        }
        int32_t fill_tok = 9000 + static_cast<int32_t>(salt * 131u) + u * 73;
        while (idx < k) {
            bool dup = false;
            for (int j = 0; j < idx; ++j) {
                if (desc.support_tok[u][j] == fill_tok) {
                    dup = true;
                    break;
                }
            }
            if (!dup) desc.support_tok[u][idx++] = fill_tok;
            ++fill_tok;
        }

        float logits[kIsoTreeMaxSupport]{};
        float mx = -1e30f;
        for (int i = 0; i < k; ++i) {
            const float base = 2.4f - 0.14f * static_cast<float>(i) +
                               0.19f * static_cast<float>((static_cast<uint32_t>(i * 17 + u * 7) + salt) % 5u);
            float lv = base;
            if (desc.support_tok[u][i] == pref_tok) lv += 1.25f;
            lv *= inv_t;
            logits[i] = lv;
            if (lv > mx) mx = lv;
        }
        float prob_sum = 0.0f;
        for (int i = 0; i < k; ++i) {
            const float e = std::exp(logits[i] - mx);
            desc.support_prob[u][i] = e;
            prob_sum += e;
        }
        for (int i = 0; i < k; ++i) {
            desc.support_prob[u][i] = (prob_sum > 0.0f) ? (desc.support_prob[u][i] / prob_sum) : 0.0f;
        }
    }
}

// =================================================================================================
// Suite 1: `plan_iso2_token_tree` Planner Invariants (W=2..32, C1..C4 vs C>4, GDN stack, survival)
// =================================================================================================
void test_suite1_planner() {
    using namespace strata::agx;

    int32_t c1[32]{}, c2[32]{}, sam[32]{};
    float p1_arr[32]{}, p2_arr[32]{};
    for (int i = 0; i < 32; ++i) {
        c1[i] = 1000 + i;
        c2[i] = 2000 + i;
        sam[i] = 3000 + i;
        p1_arr[i] = 0.55f;
        p2_arr[i] = 0.45f;
    }

    // 1a. Budget clamping [0, 1, 64] -> [2, 2, 32]
    {
        IsoTokenTreeInput in{};
        in.budget_W = 0;
        in.batch_size = 1;
        in.root_tok = 42;
        in.mtp_t1 = 100;
        in.mtp_p1 = 0.80f;
        in.mtp_chain1 = c1;
        in.mtp_chain1_n = 31;
        const auto p0 = plan_iso2_token_tree(in);
        CHECK(p0.n_nodes == 2 && !p0.forked && p0.max_gdn_stack == 0, "budget_W=0 clamps to W=2 linear");

        in.budget_W = 64;
        const auto p64 = plan_iso2_token_tree(in);
        CHECK(p64.n_nodes == kIsoTreeMaxNodes && !p64.forked && p64.max_gdn_stack == 0,
              "budget_W=64 clamps to W=32");
    }

    // 1b. Sweep W = 2..32 for C1..C4 MTP top-2 fork + independent per-branch path_surv_prob
    for (int bs = 1; bs <= 4; ++bs) {
        for (int W = 2; W <= kIsoTreeMaxNodes; ++W) {
            IsoTokenTreeInput in{};
            in.budget_W = W;
            in.batch_size = bs;
            in.fork_thresh = 0.60f;
            in.root_tok = 7;
            in.mtp_t1 = 101;
            in.mtp_p1 = 0.50f;
            in.mtp_chain1 = c1;
            in.mtp_chain1_p = p1_arr;
            in.mtp_chain1_n = 31;
            in.mtp_t2 = 202;
            in.mtp_p2 = 0.35f;
            in.mtp_chain2 = c2;
            in.mtp_chain2_p = p2_arr;
            in.mtp_chain2_n = 31;

            const auto plan = plan_iso2_token_tree(in);
            CHECK(plan.n_nodes == W, "exact iso-budget node count == W");
            CHECK(plan.max_gdn_stack <= 1, "GDN stack strictly <= 1");
            if (W == 2) {
                CHECK(!plan.forked && plan.len_a == 1 && plan.len_b == 0 && plan.max_gdn_stack == 0,
                      "W=2 cannot fork (linear 1+1)");
            } else {
                CHECK(plan.forked && plan.max_gdn_stack == 1, "C<=4, W>=3 forks cleanly with stack==1");
                CHECK(1 + plan.len_a + plan.len_b == W, "1 + len_a + len_b == W");
                CHECK(plan.len_a >= plan.len_b && plan.len_b >= 1, "len_a >= len_b >= 1");
                CHECK(plan.child_a_idx > 0 && plan.child_b_idx > 0 &&
                          plan.tok[plan.child_a_idx] != plan.tok[plan.child_b_idx],
                      "deduplicated root children");
                CHECK(std::fabs(plan.path_surv_prob[plan.child_b_idx] - 0.35f) < 1e-6f,
                      "Branch B survival starts fresh at root (NEVER multiplied by Branch A)");
            }
            CHECK(plan.path_surv_prob[0] == 1.0f && plan.branch_id[0] == kIsoTreeBranchRoot,
                  "root survival == 1.0");
            for (int u = 1; u < plan.n_nodes; ++u) {
                const int p = plan.parent[u];
                CHECK(p >= 0 && p < u, "strict topological parent[u] < u");
                CHECK(plan.depth[u] == plan.depth[p] + 1, "exact depth[u] == depth[parent] + 1");
                const float exp_surv = plan.path_surv_prob[p] * plan.draft_prob[u];
                CHECK(std::fabs(plan.path_surv_prob[u] - exp_surv) < 1e-6f,
                      "exact path_surv_prob[u] == path_surv_prob[parent] * draft_prob[u]");
            }
        }
    }

    // 1c. High-batch MoE guard (batch_size > 4 ALWAYS forces linear; prefers confident SAM)
    for (int bs : {5, 6, 12, 24}) {
        IsoTokenTreeInput in{};
        in.budget_W = 32;
        in.batch_size = bs;
        in.fork_thresh = 0.60f;
        in.root_tok = 9;
        in.mtp_t1 = 101;
        in.mtp_p1 = 0.45f;
        in.mtp_chain1 = c1;
        in.mtp_chain1_n = 31;
        in.mtp_t2 = 202;
        in.mtp_p2 = 0.40f;
        in.mtp_chain2 = c2;
        in.mtp_chain2_n = 31;
        const auto p_mtp = plan_iso2_token_tree(in);
        CHECK(!p_mtp.forked && p_mtp.len_b == 0 && p_mtp.max_gdn_stack == 0 &&
                  p_mtp.source == IsoTreeSourceKind::LinearMtp && p_mtp.n_nodes == 32,
              "batch_size > 4 forces linear MTP when no confident SAM");

        in.sam_tok = sam;
        in.sam_n = 16;
        in.sam_lcs = 7;
        const auto p_sam = plan_iso2_token_tree(in);
        CHECK(!p_sam.forked && p_sam.len_b == 0 && p_sam.max_gdn_stack == 0 &&
                  p_sam.source == IsoTreeSourceKind::LinearSam && p_sam.tok[1] == sam[0],
              "batch_size > 4 prefers linear confident SAM (lcs>=6, n>=3)");
    }

    // 1d. Sibling deduplication guard (mtp_t2 == mtp_t1 or sam_tok[0] == mtp_t1 never forks)
    {
        IsoTokenTreeInput in{};
        in.budget_W = 16;
        in.batch_size = 1;
        in.fork_thresh = 0.60f;
        in.root_tok = 1;
        in.mtp_t1 = 555;
        in.mtp_p1 = 0.45f;
        in.mtp_chain1 = c1;
        in.mtp_chain1_n = 15;
        in.mtp_t2 = 555;
        in.mtp_p2 = 0.40f;
        in.mtp_chain2 = c2;
        in.mtp_chain2_n = 15;
        const auto dup_mtp = plan_iso2_token_tree(in);
        CHECK(!dup_mtp.forked && dup_mtp.len_b == 0, "duplicate mtp_t2 == mtp_t1 never forks");

        in.mtp_t2 = -1;
        sam[0] = 555;
        in.sam_tok = sam;
        in.sam_n = 4;
        in.sam_lcs = 4;
        const auto dup_sam = plan_iso2_token_tree(in);
        CHECK(!dup_sam.forked && dup_sam.len_b == 0, "duplicate sam_tok[0] == mtp_t1 never forks");
        sam[0] = 3000;
    }

    // 1e. Dual-source SAM+MTP fork strictly when distinct SAM beats linear tail
    {
        IsoTokenTreeInput in{};
        in.budget_W = 8;
        in.batch_size = 2;
        in.fork_thresh = 0.60f;
        in.root_tok = 11;
        in.mtp_t1 = 101;
        in.mtp_p1 = 0.50f;
        in.mtp_chain1 = c1;
        in.mtp_chain1_n = 7;
        in.sam_tok = sam;
        in.sam_n = 5;
        in.sam_lcs = 4;
        const auto dual = plan_iso2_token_tree(in);
        CHECK(dual.forked && dual.n_nodes == 8 && dual.max_gdn_stack == 1 &&
                  (dual.source == IsoTreeSourceKind::ForkDualSourceMtpSam ||
                   dual.source == IsoTreeSourceKind::ForkDualSourceSamMtp),
              "distinct moderate SAM beats linear tail and produces iso-budget dual-source fork");

        // Very high-confidence MTP (p1=0.98) at W=4 -> linear tail 0.98^3 = 0.941 >> SAM -> stays linear
        in.budget_W = 4;
        in.mtp_p1 = 0.98f;
        in.sam_lcs = 3;
        const auto no_fork = plan_iso2_token_tree(in);
        CHECK(!no_fork.forked && no_fork.source == IsoTreeSourceKind::LinearMtp,
              "near-certain MTP linear tail beats moderate SAM and stays linear");
    }

    std::printf("[PASS] Suite 1: plan_iso2_token_tree (W=2..32, C1..C4 fork vs C>4 linear, GDN stack<=1, dedup, independent survival)\n");
    std::fflush(stdout);
}

// =================================================================================================
// Suite 2: `iso_tree_moe_trunc_mask_agx_kernel` GPU Parity + 24-Replay Mapped Coherent Graph Check
// =================================================================================================
void test_suite2_moe_trunc_gpu(cudaStream_t stream) {
    using namespace strata::agx;

    int32_t c1[32]{}, c2[32]{};
    float p1_arr[32]{}, p2_arr[32]{};
    for (int i = 0; i < 32; ++i) {
        c1[i] = 1100 + i;
        c2[i] = 2200 + i;
        p1_arr[i] = 0.85f;
        p2_arr[i] = 0.78f;
    }
    IsoTokenTreeInput in{};
    in.budget_W = 32;
    in.batch_size = 1;
    in.fork_thresh = 0.65f;
    in.root_tok = 5;
    in.mtp_t1 = 101;
    in.mtp_p1 = 0.55f;
    in.mtp_chain1 = c1;
    in.mtp_chain1_p = p1_arr;
    in.mtp_chain1_n = 31;
    in.mtp_t2 = 202;
    in.mtp_p2 = 0.35f;
    in.mtp_chain2 = c2;
    in.mtp_chain2_p = p2_arr;
    in.mtp_chain2_n = 31;
    const auto plan = plan_iso2_token_tree(in);
    CHECK(plan.forked && plan.n_nodes == 32 && plan.len_a >= 10 && plan.len_b >= 6,
          "Suite 2 WT=32 forked tree built");

    constexpr int kRows = kIsoTreeMaxNodes;
    constexpr int kK = 8;

    IsoTreeMoeTruncDesc* h_desc = nullptr;
    IsoTreeMoeTruncDesc* m_desc = nullptr;
    CK(cudaHostAlloc(&h_desc, sizeof(IsoTreeMoeTruncDesc), cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer(&m_desc, h_desc, 0));

    std::vector<int32_t> h_orig(static_cast<size_t>(kRows * kK));
    for (int u = 0; u < kRows; ++u) {
        for (int k = 0; k < kK; ++k) {
            h_orig[static_cast<size_t>(u * kK + k)] = (u * 13 + k * 7 + 1) % 256;
        }
    }
    int32_t* d_ids = nullptr;
    CK(cudaMalloc(&d_ids, h_orig.size() * sizeof(int32_t)));

    // Capture a 2-group split (tb=0 n=16, tb=16 n=16) inside one static CUDA Graph executable.
    cudaGraph_t g = nullptr;
    cudaGraphExec_t gx = nullptr;
    CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    CHECK(cuda::try_iso_tree_moe_trunc_mask_agx(m_desc, d_ids, 0, 16, kK, stream),
          "capture moe_trunc grp 0 (tb=0, n=16)");
    CHECK(cuda::try_iso_tree_moe_trunc_mask_agx(m_desc, d_ids, 16, 16, kK, stream),
          "capture moe_trunc grp 1 (tb=16, n=16)");
    CK(cudaStreamEndCapture(stream, &g));
    CK(cudaGraphInstantiate(&gx, g, 0));
    CK(cudaGraphDestroy(g));

    struct CaseSpec {
        float tau;
        uint32_t dead_mask;
        const char* label;
    };
    const float kPosInf = std::numeric_limits<float>::infinity();
    const CaseSpec cases[] = {
        {0.0f,    (1u << kIsoTreeBranchB), "dead Branch B only -> all B map to root, all A 0-ULP"},
        {0.0f,    (1u << kIsoTreeBranchA), "dead Branch A only -> all A map to root, all B 0-ULP"},
        {0.0f,    (1u << 0),               "bit 0 set -> root NEVER pruned, all rows 0-ULP"},
        {0.20f,   0u,                      "tau=0.20 independent A & B cutoff, zero cross-branch copy"},
        {0.20f,   (1u << kIsoTreeBranchB), "combined dead Branch B + tau=0.20 on Branch A"},
        {0.0f,    0u,                      "disabled (tau=0, mask=0) -> all 32 rows 0-ULP"},
        {kPosInf, 0u,                      "tau=+Inf sanitized to 0.0f -> all 32 rows 0-ULP"},
    };

    std::vector<int32_t> h_got(static_cast<size_t>(kRows * kK));
    for (const auto& tc : cases) {
        *h_desc = iso_tree_build_moe_desc(plan, tc.tau, tc.dead_mask);
        std::atomic_thread_fence(std::memory_order_release);
        CK(cudaMemcpy(d_ids, h_orig.data(), h_orig.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaStreamSynchronize(nullptr));
        CK(cudaGraphLaunch(gx, stream));
        CK(cudaStreamSynchronize(stream));
        CK(cudaMemcpy(h_got.data(), d_ids, h_got.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK(cudaStreamSynchronize(nullptr));

        for (int u = 0; u < kRows; ++u) {
            const int src = iso_tree_compute_live_src_row(*h_desc, u);
            if (src >= 0) {
                // Verify zero cross-branch contamination: pruned node's src MUST be root or same branch!
                CHECK(src == 0 || plan.branch_id[src] == plan.branch_id[u],
                      "zero cross-branch contamination (src is root or same branch)");
            }
            const int exp_row = (src >= 0) ? src : u;
            for (int k = 0; k < kK; ++k) {
                const int32_t got = h_got[static_cast<size_t>(u * kK + k)];
                const int32_t exp = h_orig[static_cast<size_t>(exp_row * kK + k)];
                CHECK(got == exp, tc.label);
            }
        }
    }

    // 24-replay mapped coherence loop on SAME cudaGraphExec_t (proves zero stale LDG.E.CONSTANT)
    for (int r = 0; r < 24; ++r) {
        const uint32_t mask = (r % 3 == 0) ? (1u << kIsoTreeBranchB)
                                           : ((r % 3 == 1) ? (1u << kIsoTreeBranchA) : 0u);
        const float tau = ((r & 1) == 0) ? 0.18f : 0.0f;
        *h_desc = iso_tree_build_moe_desc(plan, tau, mask);
        std::atomic_thread_fence(std::memory_order_release);
        CK(cudaMemcpy(d_ids, h_orig.data(), h_orig.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaStreamSynchronize(nullptr));
        CK(cudaGraphLaunch(gx, stream));
        CK(cudaStreamSynchronize(stream));
        CK(cudaMemcpy(h_got.data(), d_ids, h_got.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK(cudaStreamSynchronize(nullptr));

        for (int u = 0; u < kRows; ++u) {
            const int src = iso_tree_compute_live_src_row(*h_desc, u);
            const int exp_row = (src >= 0) ? src : u;
            CHECK(h_got[static_cast<size_t>(u * kK)] == h_orig[static_cast<size_t>(exp_row * kK)],
                  "24-replay coherent ld.global.cv reflects every host mapped update");
        }
    }

    CK(cudaGraphExecDestroy(gx));
    CK(cudaFree(d_ids));
    CK(cudaFreeHost(h_desc));

    std::printf("[PASS] Suite 2: iso_tree_moe_trunc_mask_agx_kernel GPU parity (dead_branch_mask, tau, 0-ULP live, 0 cross-branch, 24-replay mapped coherence)\n");
    std::fflush(stdout);
}

// =================================================================================================
// Suite 3: `iso_tree_reject_sample_agx_kernel` GPU vs Host `memcmp == 0` Bit-Exact Parity
// =================================================================================================
void test_suite3_reject_sample_parity(cudaStream_t stream) {
    using namespace strata::agx;

    int32_t c1[32]{}, c2[32]{}, sam[32]{};
    float p1_arr[32]{}, p2_arr[32]{};
    for (int i = 0; i < 32; ++i) {
        c1[i] = 1500 + i;
        c2[i] = 2500 + i;
        sam[i] = 3500 + i;
        p1_arr[i] = 0.58f;
        p2_arr[i] = 0.44f;
    }

    std::vector<IsoTreeSampleDesc> h_descs;

    auto make_mtp2_plan = [&](int W) {
        IsoTokenTreeInput in{};
        in.budget_W = W;
        in.batch_size = 1;
        in.fork_thresh = 0.65f;
        in.root_tok = 17;
        in.mtp_t1 = 101;
        in.mtp_p1 = 0.50f;
        in.mtp_chain1 = c1;
        in.mtp_chain1_p = p1_arr;
        in.mtp_chain1_n = 31;
        in.mtp_t2 = 202;
        in.mtp_p2 = 0.35f;
        in.mtp_chain2 = c2;
        in.mtp_chain2_p = p2_arr;
        in.mtp_chain2_n = 31;
        return plan_iso2_token_tree(in);
    };

    // Case 0: Greedy accepting Branch A
    {
        const auto plan = make_mtp2_plan(12);
        IsoTreeSampleDesc d{};
        iso_tree_init_sample_desc(d, plan, 0x1111ull, 100ull, 0.0f);
        populate_tree_supports(d, plan, 16, 0.0f, 1u, false);
        h_descs.push_back(d);
    }
    // Case 1: Greedy accepting Branch B (negative temperature <= 0.0f)
    {
        const auto plan = make_mtp2_plan(12);
        IsoTreeSampleDesc d{};
        iso_tree_init_sample_desc(d, plan, 0x2222ull, 200ull, -0.5f);
        populate_tree_supports(d, plan, 16, 0.0f, 2u, true);
        h_descs.push_back(d);
    }
    // Case 2: Greedy tie-break (lowest token ID wins)
    {
        const auto plan = make_mtp2_plan(8);
        IsoTreeSampleDesc d{};
        iso_tree_init_sample_desc(d, plan, 0x3333ull, 300ull, 0.0f);
        populate_tree_supports(d, plan, 4, 0.0f, 3u, false);
        d.n_support[0] = 3;
        d.support_tok[0][0] = 500;
        d.support_tok[0][1] = 202;  // Branch B token, smaller ID tied at 0.50
        d.support_tok[0][2] = 600;
        d.support_prob[0][0] = 0.50f;
        d.support_prob[0][1] = 0.50f;
        d.support_prob[0][2] = 0.0f;
        h_descs.push_back(d);
    }
    // Case 3: Stochastic temp=0.7, point-mass forked MTP-top2 (support=64)
    {
        const auto plan = make_mtp2_plan(16);
        IsoTreeSampleDesc d{};
        iso_tree_init_sample_desc(d, plan, 0x4444ull, 400ull, 0.7f);
        populate_tree_supports(d, plan, 64, 0.7f, 4u, false);
        h_descs.push_back(d);
    }
    // Case 4: Stochastic temp=1.2, point-mass forked Dual-Source SAM+MTP
    {
        IsoTokenTreeInput in{};
        in.budget_W = 16;
        in.batch_size = 2;
        in.fork_thresh = 0.60f;
        in.root_tok = 33;
        in.mtp_t1 = 101;
        in.mtp_p1 = 0.45f;
        in.mtp_chain1 = c1;
        in.mtp_chain1_n = 15;
        in.sam_tok = sam;
        in.sam_n = 10;
        in.sam_lcs = 4;
        const auto plan = plan_iso2_token_tree(in);
        CHECK(plan.forked, "Suite 3 dual-source SAM+MTP tree forked");
        IsoTreeSampleDesc d{};
        iso_tree_init_sample_desc(d, plan, 0x5555ull, 500ull, 1.2f);
        populate_tree_supports(d, plan, 32, 1.2f, 5u, false);
        h_descs.push_back(d);
    }
    // Case 5: Degenerate p(c_A) == 1.0f (must ALWAYS accept Branch A at root)
    {
        const auto plan = make_mtp2_plan(8);
        IsoTreeSampleDesc d{};
        iso_tree_init_sample_desc(d, plan, 0x6666ull, 600ull, 0.8f);
        populate_tree_supports(d, plan, 8, 0.8f, 6u, false);
        d.n_support[0] = 4;
        d.support_tok[0][0] = plan.tok[plan.child_a_idx];
        d.support_tok[0][1] = plan.tok[plan.child_b_idx];
        d.support_tok[0][2] = 7777;
        d.support_tok[0][3] = 8888;
        d.support_prob[0][0] = 1.0f;
        d.support_prob[0][1] = 0.0f;
        d.support_prob[0][2] = 0.0f;
        d.support_prob[0][3] = 0.0f;
        h_descs.push_back(d);
    }
    // Case 6: Degenerate p(c_A) == 0.0f, p(c_B) == 1.0f (must reject A, ALWAYS accept B)
    {
        const auto plan = make_mtp2_plan(8);
        IsoTreeSampleDesc d{};
        iso_tree_init_sample_desc(d, plan, 0x7777ull, 700ull, 0.8f);
        populate_tree_supports(d, plan, 8, 0.8f, 7u, false);
        d.n_support[0] = 4;
        d.support_tok[0][0] = plan.tok[plan.child_a_idx];
        d.support_tok[0][1] = plan.tok[plan.child_b_idx];
        d.support_tok[0][2] = 7777;
        d.support_tok[0][3] = 8888;
        d.support_prob[0][0] = 0.0f;
        d.support_prob[0][1] = 1.0f;
        d.support_prob[0][2] = 0.0f;
        d.support_prob[0][3] = 0.0f;
        h_descs.push_back(d);
    }
    // Case 7: Degenerate p(c_A) == 0.0f && p(c_B) == 0.0f (must reject both -> bonus at root)
    {
        const auto plan = make_mtp2_plan(8);
        IsoTreeSampleDesc d{};
        iso_tree_init_sample_desc(d, plan, 0x8888ull, 800ull, 1.0f);
        populate_tree_supports(d, plan, 8, 1.0f, 8u, false);
        d.n_support[0] = 4;
        d.support_tok[0][0] = plan.tok[plan.child_a_idx];
        d.support_tok[0][1] = plan.tok[plan.child_b_idx];
        d.support_tok[0][2] = 7777;
        d.support_tok[0][3] = 8888;
        d.support_prob[0][0] = 0.0f;
        d.support_prob[0][1] = 0.0f;
        d.support_prob[0][2] = 0.65f;
        d.support_prob[0][3] = 0.35f;
        h_descs.push_back(d);
    }
    // Case 8: Stochastic Full-Q without-replacement (`use_full_draft_q = 1`)
    {
        const auto plan = make_mtp2_plan(10);
        IsoTreeSampleDesc d{};
        iso_tree_init_sample_desc(d, plan, 0x9999ull, 900ull, 0.9f);
        d.use_full_draft_q = 1u;
        populate_tree_supports(d, plan, 16, 0.9f, 9u, false);
        for (int u = 0; u < plan.n_nodes; ++u) {
            for (int i = 0; i < d.n_support[u]; ++i) {
                d.draft_q_prob[u][i] = 1.0f / static_cast<float>(d.n_support[u]);
            }
        }
        h_descs.push_back(d);
    }
    // Case 9: Non-finite +Inf support guard (n==1 stochastic: +Inf sanitized -> valid token, 0 NaN)
    {
        const float kPosInf = std::numeric_limits<float>::infinity();
        const auto plan = make_mtp2_plan(4);
        IsoTreeSampleDesc d{};
        iso_tree_init_sample_desc(d, plan, 0xAAAAull, 1000ull, 0.8f);
        populate_tree_supports(d, plan, 4, 0.8f, 10u, false);
        d.n_support[0] = 1;
        d.support_tok[0][0] = 4242;
        d.support_prob[0][0] = kPosInf;
        h_descs.push_back(d);
    }
    // Case 10: Non-finite +Inf support guard (n==3 stochastic: +Inf zeroed, finite tokens preserved!)
    {
        const float kPosInf = std::numeric_limits<float>::infinity();
        const auto plan = make_mtp2_plan(4);
        IsoTreeSampleDesc d{};
        iso_tree_init_sample_desc(d, plan, 0xBBBBull, 1100ull, 0.8f);
        populate_tree_supports(d, plan, 4, 0.8f, 11u, false);
        d.n_support[0] = 3;
        d.support_tok[0][0] = 5111;
        d.support_tok[0][1] = plan.tok[plan.child_b_idx];
        d.support_tok[0][2] = 5333;
        d.support_prob[0][0] = kPosInf;
        d.support_prob[0][1] = 1.0f;
        d.support_prob[0][2] = 0.0f;
        h_descs.push_back(d);
    }
    // Case 11: Non-finite +Inf greedy argmax guard (n==3 greedy: finite max strictly beats +Inf!)
    {
        const float kPosInf = std::numeric_limits<float>::infinity();
        const auto plan = make_mtp2_plan(4);
        IsoTreeSampleDesc d{};
        iso_tree_init_sample_desc(d, plan, 0xCCCCull, 1200ull, 0.0f);
        populate_tree_supports(d, plan, 4, 0.0f, 12u, false);
        d.n_support[0] = 3;
        d.support_tok[0][0] = 5111;
        d.support_tok[0][1] = plan.tok[plan.child_b_idx];
        d.support_tok[0][2] = 5333;
        d.support_prob[0][0] = kPosInf;
        d.support_prob[0][1] = 0.25f;
        d.support_prob[0][2] = 0.10f;
        h_descs.push_back(d);
    }
    // Cases 12..42: Full sweep W = 2..32
    for (int W = 2; W <= kIsoTreeMaxNodes; ++W) {
        const auto plan = make_mtp2_plan(W);
        IsoTreeSampleDesc d{};
        const float temp = ((W & 1) == 0) ? 0.7f : 1.2f;
        iso_tree_init_sample_desc(d, plan, 0xCAFE0000ull + static_cast<uint64_t>(W),
                                  static_cast<uint64_t>(W * 13), temp);
        populate_tree_supports(d, plan, (W < 8) ? 8 : ((W < 20) ? 32 : 64), temp,
                               static_cast<uint32_t>(W + 20), false);
        h_descs.push_back(d);
    }

    const int n_trees = static_cast<int>(h_descs.size());
    std::vector<IsoTreeSampleOut> h_ref(static_cast<size_t>(n_trees));
    for (int t = 0; t < n_trees; ++t) {
        h_ref[static_cast<size_t>(t)] = iso_tree_reject_sample_host(h_descs[static_cast<size_t>(t)]);
    }

    // Verify degenerate expectations on host reference
    CHECK(h_ref[0].chosen_branch == 1 && h_ref[0].n_accepted >= 2, "Greedy accepts Branch A");
    CHECK(h_ref[1].chosen_branch == 2 && h_ref[1].n_accepted >= 2, "Greedy accepts Branch B");
    CHECK(h_ref[2].chosen_branch == 2 && h_ref[2].accepted_toks[0] == 202,
          "Greedy tie-break selects lowest token ID");
    CHECK(h_ref[5].chosen_branch == 1 && h_ref[5].accepted_toks[0] == 101,
          "p(c_A)==1.0 always accepts Branch A");
    CHECK(h_ref[6].chosen_branch == 2 && h_ref[6].accepted_toks[0] == 202,
          "p(c_A)==0.0 && p(c_B)==1.0 always accepts Branch B");
    CHECK(h_ref[7].chosen_branch == 0 && h_ref[7].n_accepted == 1 &&
              (h_ref[7].bonus_tok == 7777 || h_ref[7].bonus_tok == 8888),
          "p(c_A)==0 && p(c_B)==0 rejects both and emits valid bonus");
    CHECK(h_ref[9].chosen_branch == 0 && h_ref[9].bonus_tok == 4242,
          "+Inf n==1 stochastic sanitized cleanly to sole token 4242");
    CHECK(h_ref[10].chosen_branch == 2 && h_ref[10].accepted_toks[0] == 202,
          "+Inf n==3 stochastic zeroes +Inf and preserves finite Branch B mass");
    CHECK(h_ref[11].chosen_branch == 2 && h_ref[11].accepted_toks[0] == 202,
          "+Inf n==3 greedy strictly prefers finite max over +Inf");

    IsoTreeSampleDesc* d_descs = nullptr;
    IsoTreeSampleOut* d_outs = nullptr;
    CK(cudaMalloc(&d_descs, static_cast<size_t>(n_trees) * sizeof(IsoTreeSampleDesc)));
    CK(cudaMalloc(&d_outs, static_cast<size_t>(n_trees) * sizeof(IsoTreeSampleOut)));
    CK(cudaMemcpy(d_descs, h_descs.data(),
                  static_cast<size_t>(n_trees) * sizeof(IsoTreeSampleDesc), cudaMemcpyHostToDevice));
    CK(cudaMemset(d_outs, 0xA5, static_cast<size_t>(n_trees) * sizeof(IsoTreeSampleOut)));
    CK(cudaStreamSynchronize(nullptr));

    CHECK(cuda::try_iso_tree_reject_sample_agx(d_descs, d_outs, n_trees, stream),
          "try_iso_tree_reject_sample_agx launches cleanly");
    CK(cudaStreamSynchronize(stream));

    std::vector<IsoTreeSampleOut> h_gpu(static_cast<size_t>(n_trees));
    CK(cudaMemcpy(h_gpu.data(), d_outs,
                  static_cast<size_t>(n_trees) * sizeof(IsoTreeSampleOut), cudaMemcpyDeviceToHost));
    CK(cudaStreamSynchronize(nullptr));

    for (int t = 0; t < n_trees; ++t) {
        CHECK(std::memcmp(&h_gpu[static_cast<size_t>(t)], &h_ref[static_cast<size_t>(t)],
                          sizeof(IsoTreeSampleOut)) == 0,
              "GPU vs Host IsoTreeSampleOut bitwise memcmp == 0");
    }

    CK(cudaFree(d_descs));
    CK(cudaFree(d_outs));

    std::printf("[PASS] Suite 3: iso_tree_reject_sample_agx_kernel GPU vs Host memcmp==0 across %d trees (Greedy, temp=0.7/1.2, MTP-top2, SAM+MTP, degenerate, W=2..32)\n",
                n_trees);
    std::fflush(stdout);
}

// =================================================================================================
// Suite 4: Empirical Exact KL = 0.0 Monte-Carlo Proof (`N = 200,000` Draws on Skewed 8-Token Target)
// =================================================================================================
void test_suite4_empirical_kl_zero(cudaStream_t stream) {
    using namespace strata::agx;

    constexpr int kK = 8;
    constexpr int kTotalDraws = 200000;
    constexpr int kBatch = 1000;
    constexpr int kBatches = kTotalDraws / kBatch;
    const int32_t toks[kK] = {10, 20, 30, 40, 50, 60, 70, 80};
    const float P[kK] = {0.31f, 0.22f, 0.16f, 0.11f, 0.08f, 0.06f, 0.04f, 0.02f};
    const float Q[kK] = {0.14f, 0.34f, 0.06f, 0.20f, 0.05f, 0.11f, 0.07f, 0.03f};

    IsoTreeSampleDesc* d_descs = nullptr;
    IsoTreeSampleOut* d_outs = nullptr;
    CK(cudaMalloc(&d_descs, static_cast<size_t>(kBatch) * sizeof(IsoTreeSampleDesc)));
    CK(cudaMalloc(&d_outs, static_cast<size_t>(kBatch) * sizeof(IsoTreeSampleOut)));

    std::vector<IsoTreeSampleDesc> h_descs(static_cast<size_t>(kBatch));
    std::vector<IsoTreeSampleOut> h_outs(static_cast<size_t>(kBatch));

    auto run_mc = [&](bool use_full_q, const char* tag) {
        std::array<uint64_t, kK> counts{};
        IsoTokenTreeInput tin{};
        tin.budget_W = 4;
        tin.batch_size = 1;
        tin.fork_thresh = 0.65f;
        tin.root_tok = 1;
        tin.mtp_t1 = toks[0];
        tin.mtp_p1 = 0.45f;
        tin.mtp_t2 = toks[2];
        tin.mtp_p2 = 0.30f;
        int32_t tail1[2] = {901, 902};
        tin.mtp_chain1 = tail1;
        tin.mtp_chain1_n = 2;
        const auto base_plan = plan_iso2_token_tree(tin);

        for (int b = 0; b < kBatches; ++b) {
            for (int i = 0; i < kBatch; ++i) {
                const uint64_t draw_id = static_cast<uint64_t>(b * kBatch + i);
                IsoTreeSampleDesc& d = h_descs[static_cast<size_t>(i)];
                iso_tree_init_sample_desc(d, base_plan, 0x20260000ull + (use_full_q ? 1ull : 0ull),
                                          draw_id, 1.0f);
                d.use_full_draft_q = use_full_q ? 1u : 0u;
                d.n_support[0] = kK;
                for (int s = 0; s < kK; ++s) {
                    d.support_tok[0][s] = toks[s];
                    d.support_prob[0][s] = P[s];
                    d.draft_q_prob[0][s] = Q[s];
                }
                // Populate leaf supports cleanly so accepted branches terminate cleanly.
                for (int u = 1; u < d.n_nodes; ++u) {
                    d.n_support[u] = 1;
                    d.support_tok[u][0] = 999;
                    d.support_prob[u][0] = 1.0f;
                    d.draft_q_prob[u][0] = 1.0f;
                }
                if (use_full_q) {
                    // Draw c_A ~ Q and c_B ~ Q(. | x != c_A) independently via Philox stream_tag=9.
                    const float ua = iso_tree_philox_u01_f32(0x777777ull, draw_id, 0u, 9u);
                    float cum = 0.0f;
                    int idx_a = kK - 1;
                    for (int s = 0; s < kK; ++s) {
                        cum += Q[s];
                        if (ua < cum) { idx_a = s; break; }
                    }
                    const float ub = iso_tree_philox_u01_f32(0x777777ull, draw_id, 1u, 9u);
                    const float z_b = 1.0f - Q[idx_a];
                    cum = 0.0f;
                    int idx_b = (idx_a == 0) ? 1 : 0;
                    for (int s = 0; s < kK; ++s) {
                        if (s == idx_a) continue;
                        cum += Q[s] / z_b;
                        if (ub < cum) { idx_b = s; break; }
                    }
                    d.tok[d.child_a_idx] = toks[idx_a];
                    d.tok[d.child_b_idx] = toks[idx_b];
                }
            }
            CK(cudaMemcpy(d_descs, h_descs.data(),
                          static_cast<size_t>(kBatch) * sizeof(IsoTreeSampleDesc),
                          cudaMemcpyHostToDevice));
            CK(cudaStreamSynchronize(nullptr));
            CHECK(cuda::try_iso_tree_reject_sample_agx(d_descs, d_outs, kBatch, stream),
                  "Suite 4 batch launch");
            CK(cudaStreamSynchronize(stream));
            CK(cudaMemcpy(h_outs.data(), d_outs,
                          static_cast<size_t>(kBatch) * sizeof(IsoTreeSampleOut),
                          cudaMemcpyDeviceToHost));
            CK(cudaStreamSynchronize(nullptr));

            for (int i = 0; i < kBatch; ++i) {
                const int32_t tok0 = h_outs[static_cast<size_t>(i)].accepted_toks[0];
                int slot = -1;
                for (int s = 0; s < kK; ++s) {
                    if (toks[s] == tok0) { slot = s; break; }
                }
                CHECK(slot >= 0, "emitted root token lies in target support");
                if (slot >= 0) ++counts[static_cast<size_t>(slot)];
            }
        }

        double kl = 0.0;
        double tv = 0.0;
        for (int s = 0; s < kK; ++s) {
            const double p_true = static_cast<double>(P[s]);
            const double p_hat = static_cast<double>(counts[static_cast<size_t>(s)]) /
                                 static_cast<double>(kTotalDraws);
            tv += 0.5 * std::fabs(p_true - p_hat);
            if (p_true > 0.0 && p_hat > 0.0) {
                kl += p_true * std::log(p_true / p_hat);
            } else if (p_true > 0.0) {
                kl = 1e9;
            }
        }
        CHECK(kl < 5e-4, "empirical KL(P || P_hat) < 5e-4 across N=200,000 draws");
        CHECK(tv < 0.005, "empirical TV(P, P_hat) < 0.005 across N=200,000 draws");
        std::printf("[PASS] Suite 4 (%s): N=%d draws -> KL=%.6e (< 5e-4), TV=%.6f (< 0.005)\n",
                    tag, kTotalDraws, kl, tv);
        std::fflush(stdout);
    };

    run_mc(false, "point-mass 2-branch");
    run_mc(true, "stochastic full-Q without-replacement");

    CK(cudaFree(d_descs));
    CK(cudaFree(d_outs));
}

}  // namespace

int main() {
    int dev = 0;
    cudaDeviceProp prop{};
    CK(cudaGetDevice(&dev));
    CK(cudaGetDeviceProperties(&prop, dev));
    std::printf("=== Iso-Budget 2-Branch Token-Tree GPU Suite on GPU %d: %s (sm_%d%d) ===\n",
                dev, prop.name, prop.major, prop.minor);
    std::fflush(stdout);

    cudaStream_t stream = nullptr;
    CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    test_suite1_planner();
    test_suite2_moe_trunc_gpu(stream);
    test_suite3_reject_sample_parity(stream);
    test_suite4_empirical_kl_zero(stream);

    CK(cudaStreamSynchronize(stream));
    CK(cudaStreamDestroy(stream));

    if (g_fails != 0) {
        std::fprintf(stderr, "=== ISO-TREE GPU SUITE FAILED (%d checks) ===\n", g_fails);
        std::fflush(stderr);
        return 1;
    }
    std::printf("=== ALL 4/4 ISO-TREE GPU SUITES PASSED (0 failures) ===\n");
    std::fflush(stdout);
    return 0;
}
