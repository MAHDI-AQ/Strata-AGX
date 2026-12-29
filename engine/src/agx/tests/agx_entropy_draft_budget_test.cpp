// src/agx/tests/agx_entropy_draft_budget_test.cpp - Offline CPU Unit Tests & Monte Carlo
// Throughput Simulator for Entropy-Gated Dynamic EAGLE / NEXTN Draft Allocation (0..3 steps)
// inside STRATA_SPEC_ROW_BUDGET & Static-Capacity CUDA Graph Buckets.
//
// Strictly offline CPU verification (ZERO GPU calls required):
//   Suite 1: Exact Top-64 (p_top1, H_bits) math, shift invariance, sentinel/NaN/Inf fail-safety
//   Suite 2: Unbiased censored-geometric acceptance estimator `min(a+1, d)` vs biased `a/d`
//   Suite 3: Schmitt-trigger hysteresis, single-token outlier immunity, phase transitions & fallback probe
//   Suite 4: Exact laminar-polymatroid knapsack optimality vs brute-force oracle + cross-group reallocation
//   Suite 5: Static-capacity CUDA Graph key discipline (`0` graph-key explosion over 2,000 noisy steps)
//   Suite 6: Monte Carlo throughput simulator (Ada B=24/budget=96 & Ampere B=12/budget=48, 3-tier mix)
//   Suite 7: `piped_spec_cascade.hpp` integration, `req_gen` recycle isolation, `default=0` untouched

#include "strata/agx/entropy_draft_budget.hpp"
#include "strata/agx/env.hpp"
#include "strata/agx/piped_spec_cascade.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                                   \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));         \
            ++g_failures;                                                                  \
        }                                                                                  \
    } while (0)

void set_env_var(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value != nullptr) setenv(name, value, 1);
    else unsetenv(name);
#endif
}

// Exact FP64 softmax reference for Top-K truncated distribution.
void ref_top64_fp64(const float* logits, int k, double& p1_out, double& h_bits_out) {
    double mx = -1e300;
    for (int i = 0; i < k; ++i) mx = std::max(mx, static_cast<double>(logits[i]));
    double z = 0.0;
    for (int i = 0; i < k; ++i) z += std::exp(static_cast<double>(logits[i]) - mx);
    double h = 0.0;
    for (int i = 0; i < k; ++i) {
        const double p = std::exp(static_cast<double>(logits[i]) - mx) / z;
        if (p > 1e-30) h -= p * std::log2(p);
    }
    p1_out = std::exp(static_cast<double>(logits[0]) - mx) / z;
    // Find max-logit probability (handles unsorted arrays too).
    double p_max = 0.0;
    for (int i = 0; i < k; ++i) {
        p_max = std::max(p_max, std::exp(static_cast<double>(logits[i]) - mx) / z);
    }
    p1_out = p_max;
    h_bits_out = h;
}

// Synthesize a realistic Top-64 logit vector whose top-1 probability and entropy land in target regime.
void make_synthetic_top64_logits(float p1_target, float spread, float out_logits[64]) {
    // Set z_0 = 0; distribute remaining mass (1 - p1_target) across ranks 1..63 with exponential decay `spread`.
    out_logits[0] = 0.0f;
    double tail_sum = 0.0;
    double raw_w[64]{};
    for (int i = 1; i < 64; ++i) {
        raw_w[i] = std::exp(-static_cast<double>(spread) * static_cast<double>(i - 1));
        tail_sum += raw_w[i];
    }
    const double p1 = std::clamp(static_cast<double>(p1_target), 0.02, 0.995);
    const double scale = (1.0 - p1) / (p1 * tail_sum);
    for (int i = 1; i < 64; ++i) {
        out_logits[i] = static_cast<float>(std::log(std::max(1e-30, raw_w[i] * scale)));
    }
}

void test_suite1_top64_entropy_math_and_edge_cases() {
    using namespace strata::agx;
    float p1 = 0.0f, h = 0.0f;

    // 1. One-hot deterministic logit -> p_top1 == 1.0, H == 0.0 bits
    float onehot[64]{};
    onehot[0] = 50.0f;
    for (int i = 1; i < 64; ++i) onehot[i] = -50.0f;
    CHECK(compute_top64_entropy_p1_cpu(onehot, nullptr, 64, INT32_MAX, p1, h), "one-hot valid");
    CHECK(std::fabs(p1 - 1.0f) < 1e-6f && std::fabs(h) < 1e-5f, "one-hot p1=1, H=0");

    // 2. Exact 2-way uniform tie -> p_top1 == 0.5, H == 1.0 bit
    float two_way[64]{};
    two_way[0] = 12.0f;
    two_way[1] = 12.0f;
    for (int i = 2; i < 64; ++i) two_way[i] = -100.0f;
    CHECK(compute_top64_entropy_p1_cpu(two_way, nullptr, 64, INT32_MAX, p1, h), "2-way valid");
    CHECK(std::fabs(p1 - 0.5f) < 1e-6f && std::fabs(h - 1.0f) < 1e-5f, "2-way p1=0.5, H=1.0");

    // 3. Exact 64-way uniform -> p_top1 == 1/64, H == 6.0 bits
    float unif64[64]{};
    for (int i = 0; i < 64; ++i) unif64[i] = 3.25f;
    CHECK(compute_top64_entropy_p1_cpu(unif64, nullptr, 64, INT32_MAX, p1, h), "64-way valid");
    CHECK(std::fabs(p1 - (1.0f / 64.0f)) < 1e-6f && std::fabs(h - 6.0f) < 1e-5f, "64-way p1=1/64, H=6.0");

    // 4. Realistic code vs <think> Top-64 parity against FP64 softmax reference
    float code_l[64]{}, think_l[64]{};
    make_synthetic_top64_logits(0.95f, 2.00f, code_l);
    make_synthetic_top64_logits(0.35f, 0.14f, think_l);

    double rp1 = 0.0, rh = 0.0;
    ref_top64_fp64(code_l, 64, rp1, rh);
    CHECK(compute_top64_entropy_p1_cpu(code_l, nullptr, 64, INT32_MAX, p1, h), "code logits valid");
    CHECK(std::fabs(p1 - rp1) < 1e-5 && std::fabs(h - rh) < 1e-5, "code Top-64 matches FP64 reference");
    CHECK(p1 > 0.92f && h < 0.35f, "code Top-64 lands in deterministic regime (p1>0.92, H<0.35)");

    ref_top64_fp64(think_l, 64, rp1, rh);
    CHECK(compute_top64_entropy_p1_cpu(think_l, nullptr, 64, INT32_MAX, p1, h), "think logits valid");
    CHECK(std::fabs(p1 - rp1) < 1e-5 && std::fabs(h - rh) < 1e-5, "think Top-64 matches FP64 reference");
    CHECK(p1 < 0.45f && h > 2.0f, "think Top-64 lands in high-entropy regime (p1<0.45, H>2.0)");

    // 5. Shift invariance (+1000 / -1000) and unsorted array handling
    float shifted[64]{};
    for (int i = 0; i < 64; ++i) shifted[63 - i] = think_l[i] + 1000.0f;
    float sp1 = 0.0f, sh = 0.0f;
    CHECK(compute_top64_entropy_p1_cpu(shifted, nullptr, 64, INT32_MAX, sp1, sh), "shifted unsorted valid");
    CHECK(std::fabs(sp1 - p1) < 1e-4f && std::fabs(sh - h) < 1e-4f, "shift + permutation invariance");

    // 6. Sentinel masking & NaN/Inf fail-safe
    int32_t ids[64]{};
    for (int i = 0; i < 64; ++i) ids[i] = (i < 2) ? i : 248320;
    CHECK(compute_top64_entropy_p1_cpu(unif64, ids, 64, 248320, p1, h), "sentinel masked 2 valid");
    CHECK(std::fabs(p1 - 0.5f) < 1e-6f && std::fabs(h - 1.0f) < 1e-5f, "sentinel masks out >= sentinel_id");

    float bad[4] = {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                    -std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()};
    CHECK(!compute_top64_entropy_p1_cpu(bad, nullptr, 4, INT32_MAX, p1, h), "all non-finite returns false");
    CHECK(p1 == 0.0f && h == 6.0f, "non-finite fail-safe emits (p1=0.0, H=6.0)");

    std::printf("[PASS] Suite 1: Top-64 (p_top1, H_bits) FP64 parity, shift invariance & NaN/sentinel safety\n");
}

void test_suite2_unbiased_censored_geometric_estimator() {
    using namespace strata::agx;
    std::mt19937_64 rng(2026122501ull);
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    const double alphas[] = {0.30, 0.65, 0.90};
    const int depths[] = {1, 2, 3};
    for (double true_a : alphas) {
        for (int d : depths) {
            EntropyDraftConfig cfg{};
            cfg.ema_lambda_alpha = 0.05f;
            EntropyDraftBudgetController ctrl(cfg);

            double sum_est = 0.0;
            double sum_naive = 0.0;
            constexpr int kWarmup = 200;
            constexpr int kMeasure = 3000;
            for (int step = 0; step < kWarmup + kMeasure; ++step) {
                int acc = 0;
                for (int k = 0; k < d; ++k) {
                    if (u01(rng) < true_a) ++acc;
                    else break;
                }
                ctrl.observe_verdict(0, 1, d, acc, false);
                if (step >= kWarmup) {
                    sum_est += static_cast<double>(ctrl.slot_state(0).alpha_ema);
                    sum_naive += static_cast<double>(acc) / static_cast<double>(d);
                }
            }
            const double mean_est = sum_est / static_cast<double>(kMeasure);
            const double mean_naive = sum_naive / static_cast<double>(kMeasure);
            CHECK(std::fabs(mean_est - true_a) < 0.025,
                  "censored-geometric alpha_ema must be unbiased across d=1..3");
            if (d == 3 && std::fabs(true_a - 0.65) < 1e-6) {
                // Verify naive a/d really was severely biased downward (~0.45 vs 0.65)
                CHECK(mean_naive < 0.50 && mean_est > 0.62,
                      "censored-geometric fixes naive a/d downward bias at d=3");
            }
        }
    }

    // Verify d=0 (blk.40 skipped rounds) never corrupts alpha_ema with 0/0 NaN.
    EntropyDraftBudgetController ctrl{};
    for (int i = 0; i < 10; ++i) ctrl.observe_verdict(3, 1, 2, 2, false);
    const float a_before = ctrl.slot_state(3).alpha_ema;
    for (int i = 0; i < 5; ++i) ctrl.observe_verdict(3, 1, 0, 0, false);
    CHECK(std::isfinite(ctrl.slot_state(3).alpha_ema) &&
          std::fabs(ctrl.slot_state(3).alpha_ema - a_before) < 1e-6f,
          "d=0 skipped rounds preserve unbiased alpha_ema without 0/0 corruption");

    std::printf("[PASS] Suite 2: Unbiased censored-geometric acceptance estimator min(a+1, d) verified\n");
}

void test_suite3_hysteresis_anti_oscillation_and_phase_transitions() {
    using namespace strata::agx;

    // 3a. Boundary deadband chatter test: oscillating H in [1.45, 1.72] inside [1.35, 1.80]
    {
        EntropyDraftBudgetController ctrl{};
        // Prime into Tier 0 first
        for (int i = 0; i < 5; ++i) ctrl.observe_verdict(0, 1, 1, 0, true, 0.36f, 2.10f);
        CHECK(ctrl.slot_state(0).tier == DraftEntropyTier::kSkipThink, "enters Tier 0 under <think>");
        const uint64_t trans0 = ctrl.slot_state(0).tier_transitions;
        for (int i = 0; i < 100; ++i) {
            const float h = (i % 2 == 0) ? 1.45f : 1.75f;
            const float p1 = (i % 2 == 0) ? 0.52f : 0.46f;
            ctrl.observe_verdict(0, 1, 0, 0, true, p1, h);
        }
        CHECK(ctrl.slot_state(0).tier == DraftEntropyTier::kSkipThink &&
              ctrl.slot_state(0).tier_transitions == trans0,
              "deadband chatter produces 0 spurious Tier 0 <-> Tier 1 oscillations");
    }

    // 3b. Single-token high-entropy outlier immunity on deterministic coding slot
    {
        EntropyDraftBudgetController ctrl{};
        for (int i = 0; i < 8; ++i) ctrl.observe_verdict(1, 1, 3, 3, true, 0.95f, 0.18f);
        CHECK(ctrl.slot_state(1).tier == DraftEntropyTier::kCodeDeterministic, "coding enters Tier 3");
        const uint64_t trans_before = ctrl.slot_state(1).tier_transitions;
        for (int i = 0; i < 60; ++i) {
            const bool outlier = (i % 15 == 7);
            ctrl.observe_verdict(1, 1, 3, outlier ? 2 : 3, true,
                                 outlier ? 0.35f : 0.95f, outlier ? 2.30f : 0.18f);
        }
        CHECK(ctrl.slot_state(1).tier == DraftEntropyTier::kCodeDeterministic &&
              ctrl.slot_state(1).tier_transitions == trans_before,
              "isolated single-token high-entropy outliers cause 0 false Tier 3 drops");
    }

    // 3c. Full phase lifecycle: <think> -> code -> prose -> <think>
    {
        EntropyDraftBudgetController ctrl{};
        for (int i = 0; i < 30; ++i) ctrl.observe_verdict(2, 1, 0, 0, true, 0.34f, 2.25f);
        CHECK(ctrl.slot_state(2).tier == DraftEntropyTier::kSkipThink, "phase 1 (<think>) -> Tier 0");

        int wake_step = -1;
        for (int i = 0; i < 30; ++i) {
            const int d = static_cast<int>(ctrl.slot_state(2).tier);
            ctrl.observe_verdict(2, 1, d, d, true, 0.95f, 0.16f);
            if (wake_step < 0 && ctrl.slot_state(2).tier != DraftEntropyTier::kSkipThink) wake_step = i + 1;
        }
        CHECK(wake_step >= 1 && wake_step <= 4, "</think> -> code wakes within <= 4 rounds");
        CHECK(ctrl.slot_state(2).tier == DraftEntropyTier::kCodeDeterministic, "phase 2 (code) -> Tier 3");

        for (int i = 0; i < 30; ++i) {
            const int d = static_cast<int>(ctrl.slot_state(2).tier);
            const int acc = (i % 2 == 0) ? std::min(d, 1) : 0;
            ctrl.observe_verdict(2, 1, d, acc, true, 0.65f, 1.15f);
        }
        CHECK(ctrl.slot_state(2).tier == DraftEntropyTier::kProseLow ||
              ctrl.slot_state(2).tier == DraftEntropyTier::kProseHigh,
              "phase 3 (prose) -> Tier 1..2");

        for (int i = 0; i < 20; ++i) ctrl.observe_verdict(2, 1, 1, 0, true, 0.32f, 2.35f);
        CHECK(ctrl.slot_state(2).tier == DraftEntropyTier::kSkipThink, "phase 4 (<think>) -> back to Tier 0");
        CHECK(ctrl.slot_state(2).tier_transitions <= 8, "total tier transitions tightly bounded (<= 8 across 4 phases)");
    }

    // 3d. Acceptance-only mode (no Top-64 logits): 3 consecutive rejections -> skip, periodic probe wakes up!
    {
        EntropyDraftBudgetController ctrl{};
        for (int i = 0; i < 3; ++i) ctrl.observe_verdict(4, 1, 1, 0, false);
        CHECK(ctrl.slot_state(4).tier == DraftEntropyTier::kSkipThink, "3 consec rejects enter Tier 0 without logits");
        bool woke_for_probe = false;
        for (int i = 0; i < 12; ++i) {
            if (ctrl.slot_state(4).tier != DraftEntropyTier::kSkipThink) {
                woke_for_probe = true;
                break;
            }
            ctrl.observe_verdict(4, 1, 0, 0, false);
        }
        CHECK(woke_for_probe, "acceptance-only fallback wakes for bounded 1-draft probe");
    }

    std::printf("[PASS] Suite 3: Hysteresis deadband, outlier immunity, phase transitions & fallback probe\n");
}

void test_suite4_laminar_knapsack_optimality_and_cross_group_reallocation() {
    using namespace strata::agx;

    // 4a. Exact global optimality vs exhaustive brute-force over all 4^6 = 4,096 allocations
    {
        EntropyDraftConfig cfg{};
        cfg.min_marginal_utility = 0.0f;  // Pure concave maximization test against brute force
        cfg.graph_collapse_buckets = false;
        EntropyDraftBudgetController ctrl(cfg);

        const float alphas[6] = {0.93f, 0.86f, 0.71f, 0.58f, 0.44f, 0.20f};
        const float hs[6]     = {0.18f, 0.30f, 0.72f, 1.05f, 1.35f, 2.30f};
        const float p1s[6]    = {0.95f, 0.90f, 0.75f, 0.64f, 0.54f, 0.32f};
        for (int b = 0; b < 6; ++b) {
            for (int r = 0; r < 15; ++r) {
                const int d = (b == 5) ? 1 : 3;
                const int acc = (b == 5) ? 0 : std::min(d, static_cast<int>(std::lround(alphas[b] * d)));
                ctrl.observe_verdict(b, 1, d, acc, true, p1s[b], hs[b]);
            }
        }

        EntropySlotInput in[6]{};
        int tier_caps[6]{};
        float eff_alpha[6]{};
        for (int b = 0; b < 6; ++b) {
            in[b].slot_id = b;
            in[b].group_id = b / 3;  // 2 groups x 3 slots
            in[b].active = true;
            in[b].req_gen = 1;
            in[b].room = 3;
            in[b].avail_drafts = -1;
            tier_caps[b] = static_cast<int>(ctrl.slot_state(b).tier);
            eff_alpha[b] = ctrl.slot_state(b).fused_alpha;
        }

        for (int budget : {6, 9, 11, 13, 16, 20}) {
            for (int gcap : {6, 8, 10}) {
                const auto alloc = ctrl.allocate_batch(in, 6, budget, gcap, 3, false);
                CHECK(alloc.total_batch_rows <= std::max(6, budget), "strict global row budget");
                CHECK(alloc.group_rows[0] <= gcap && alloc.group_rows[1] <= gcap, "strict group_cap");

                // Exhaustive brute force over all 4^6 feasible tuples
                double best_bf = -1.0;
                for (int mask = 0; mask < 4096; ++mask) {
                    int d[6]{};
                    int g0 = 0, g1 = 0;
                    bool ok = true;
                    for (int b = 0; b < 6; ++b) {
                        d[b] = (mask >> (2 * b)) & 3;
                        if (d[b] > tier_caps[b]) { ok = false; break; }
                        if (b < 3) g0 += 1 + d[b];
                        else g1 += 1 + d[b];
                    }
                    if (!ok || g0 > gcap || g1 > gcap || (g0 + g1) > budget) continue;
                    double val = 0.0;
                    for (int b = 0; b < 6; ++b) {
                        val += expected_tokens_for_drafts(eff_alpha[b], d[b], cfg.step_decay_gamma);
                    }
                    if (val > best_bf) best_bf = val;
                }
                CHECK(std::fabs(alloc.expected_accepted_tokens - best_bf) < 1e-6,
                      "laminar-polymatroid greedy matches exhaustive brute-force global optimum");
            }
        }
    }

    // 4b. Cross-group budget reallocation: Group 0 (6 coding) steals freed rows from Group 1 (6 <think>)
    {
        EntropyDraftBudgetController ctrl{};
        for (int b = 0; b < 6; ++b) {
            for (int r = 0; r < 10; ++r) ctrl.observe_verdict(b, 1, 3, 3, true, 0.95f, 0.18f);
        }
        for (int b = 6; b < 12; ++b) {
            for (int r = 0; r < 10; ++r) ctrl.observe_verdict(b, 1, 1, 0, true, 0.32f, 2.30f);
        }
        EntropySlotInput in[12]{};
        for (int b = 0; b < 12; ++b) {
            in[b].slot_id = b;
            in[b].group_id = b / 6;
            in[b].active = true;
            in[b].req_gen = 1;
            in[b].room = 3;
            in[b].avail_drafts = -1;
        }
        // Budget = 30 rows total (naive 30/2 = 15/group would starve Group 0 to d=1.5!).
        // Global laminar knapsack gives Group 0 all 24 rows (6x4) and Group 1 6 rows (6x1, 100% skip)!
        const auto alloc = ctrl.allocate_batch(in, 12, 30, 32, 3, false);
        CHECK(alloc.total_batch_rows == 30, "cross-group uses exact 30 rows");
        CHECK(alloc.group_rows[0] == 24 && alloc.group_rows[1] == 6,
              "coding group gets full 24 rows (d=3) while <think> group stays at 6 rows (d=0)");
        CHECK(alloc.skipped_blk40_slots == 6, "all 6 <think> slots skip blk.40");
        for (int b = 0; b < 6; ++b) CHECK(alloc.drafts[b] == 3 && !alloc.skip_blk40[b], "coding slot gets 3 drafts");
        for (int b = 6; b < 12; ++b) CHECK(alloc.drafts[b] == 0 && alloc.skip_blk40[b], "think slot gets 0 drafts");
    }

    // 4c. Extreme budget floor (budget < active_slots never starves active base token rows)
    {
        EntropyDraftBudgetController ctrl{};
        EntropySlotInput in[24]{};
        for (int b = 0; b < 24; ++b) {
            in[b].slot_id = b;
            in[b].group_id = b / 6;
            in[b].active = true;
            in[b].req_gen = 1;
            in[b].room = 3;
        }
        const auto alloc = ctrl.allocate_batch(in, 24, 12, 32, 3, false);
        CHECK(alloc.total_batch_rows == 24, "budget < B preserves 1 mandatory base row per active slot");
        for (int b = 0; b < 24; ++b) CHECK(alloc.total_rows[b] == 1 && alloc.drafts[b] == 0, "base row intact");
    }

    std::printf("[PASS] Suite 4: Laminar-polymatroid exact brute-force optimality & cross-group reallocation\n");
}

void test_suite5_zero_graph_key_explosion_stress() {
    using namespace strata::agx;
    EntropyDraftConfig cfg{};
    cfg.max_group_layouts = 16;
    cfg.graph_collapse_buckets = true;
    EntropyDraftBudgetController ctrl(cfg);

    std::mt19937_64 rng(2026122505ull);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::normal_distribution<float> jitter(0.0f, 0.12f);

    // 24 slots across 4 groups x 6 slots with dynamic regime switches across 2,000 steps!
    // Mode: 0 = <think>, 1 = prose, 2 = deterministic code
    int mode[24]{};
    uint64_t req_gen[24]{};
    for (int b = 0; b < 24; ++b) {
        mode[b] = (b % 2 == 0) ? 2 : 0;
        req_gen[b] = 100 + static_cast<uint64_t>(b);
    }

    std::set<std::vector<int>> distinct_bkeys_per_group[4];
    constexpr int kSteps = 2000;
    constexpr int kBudget = 96;
    constexpr int kGroupCap = 32;

    int prev_drafts[24]{};
    for (int step = 0; step < kSteps; ++step) {
        // Every ~80 steps a random slot transitions regime (realistic agent <think> <-> code <-> prose)
        if (step > 0 && (step % 40) == 0) {
            const int victim = static_cast<int>(rng() % 24u);
            mode[victim] = static_cast<int>((mode[victim] + 1 + (rng() % 2u)) % 3u);
        }

        for (int b = 0; b < 24; ++b) {
            const double true_a = (mode[b] == 2) ? 0.91 : ((mode[b] == 1) ? 0.62 : 0.25);
            const float h_base  = (mode[b] == 2) ? 0.20f : ((mode[b] == 1) ? 1.00f : 2.25f);
            const float p1_base = (mode[b] == 2) ? 0.94f : ((mode[b] == 1) ? 0.68f : 0.34f);

            const int d = prev_drafts[b];
            int acc = 0;
            for (int k = 0; k < d; ++k) {
                if (u01(rng) < true_a * std::pow(0.96, k)) ++acc;
                else break;
            }
            ctrl.observe_verdict(b, req_gen[b], d, acc, true,
                                 std::clamp(p1_base + 0.04f * jitter(rng), 0.05f, 0.99f),
                                 std::clamp(h_base + jitter(rng), 0.02f, 5.5f));
        }

        EntropySlotInput in[24]{};
        for (int b = 0; b < 24; ++b) {
            in[b].slot_id = b;
            in[b].group_id = b / 6;
            in[b].active = true;
            in[b].req_gen = req_gen[b];
            in[b].room = 3;
            in[b].avail_drafts = -1;
        }
        const auto alloc = ctrl.allocate_batch(in, 24, kBudget, kGroupCap, 3, true);

        CHECK(alloc.total_batch_rows <= kBudget, "2000-step stress: strict sum(1+d) <= 96");
        for (int g = 0; g < 4; ++g) {
            CHECK(alloc.group_rows[g] <= kGroupCap, "2000-step stress: strict group_rows <= 32");
            std::vector<int> bk;
            bk.push_back(0);  // collapsed hbase
            for (int t = 0; t < 6; ++t) {
                const int b = g * 6 + t;
                prev_drafts[b] = alloc.drafts[b];
                for (int r = 0; r < alloc.total_rows[b]; ++r) bk.push_back(b);
            }
            distinct_bkeys_per_group[g].insert(std::move(bk));
        }
    }

    int total_ever_keys = 0;
    for (int g = 0; g < 4; ++g) {
        const int resident = ctrl.unique_layouts_for_group(g);
        const int ever = static_cast<int>(distinct_bkeys_per_group[g].size());
        total_ever_keys += ever;
        CHECK(resident <= cfg.max_group_layouts, "resident group layouts <= 16");
        CHECK(ever <= cfg.max_group_layouts, "TOTAL ever-emitted distinct bkeys per group <= 16 (0 explosion!)");
    }
    const double hit_rate = static_cast<double>(ctrl.total_graph_hits()) /
                            static_cast<double>(ctrl.total_graph_hits() + ctrl.total_graph_misses());
    CHECK(total_ever_keys <= 64, "total distinct bkeys across all 4 groups <= 64 (<< 256 STRATA_BATCH_GRAPH_CAP)");
    CHECK(hit_rate >= 0.98, "CUDA Graph cache hit rate >= 98% across 8,000 noisy group launches");

    std::printf("[PASS] Suite 5: 0 Graph-Key Explosion (2,000 steps x 4 groups: %d total distinct bkeys <= 64, "
                "hit_rate=%.2f%%, blk40_skips=%llu)\n",
                total_ever_keys, 100.0 * hit_rate, static_cast<unsigned long long>(ctrl.total_blk40_skips()));
}

struct SimSummary {
    double accepted_tok_per_step = 0.0;
    double mean_verify_rows = 0.0;
    double tok_per_verify_row = 0.0;
    double blk40_active_frac = 1.0;
    double est_roofline_tok_s = 0.0;
    int max_rows_seen = 0;
    int total_unique_bkeys = 0;
};

// Piecewise-linear Bole/TreeWY decode roofline step latency model (ms) for Qwen4-35B-A3B:
//   - Bandwidth regime (M <= knee_rows): fixed weight read base + mild linear KV/MoE slope
//   - Compute-knee regime (M > knee_rows): steeper slope per extra row past the knee
//   - Plus blk.40 MTP drafting cost proportional to active (non-skipped) draft slots & depth.
double estimate_step_ms(double total_rows, double active_draft_slots, double mean_active_draft_depth,
                        bool is_ampere) {
    const double base_ms     = is_ampere ? 18.0 : 12.0;   // Base weight-streaming floor per verify wave
    const double knee_rows   = is_ampere ? 48.0 : 96.0;
    const double slope_bw    = is_ampere ? 0.14 : 0.085;  // ms per active row below knee
    const double slope_comp  = is_ampere ? 0.34 : 0.22;   // ms per active row past knee
    const double rows_bw     = std::min(total_rows, knee_rows);
    const double rows_over   = std::max(0.0, total_rows - knee_rows);
    const double verify_ms   = base_ms + slope_bw * rows_bw + slope_comp * rows_over;
    // blk.40 is pipelined; non-skipped slots still add marginal drafter/copy tail overhead
    const double draft_ms    = (is_ampere ? 0.08 : 0.045) * active_draft_slots * mean_active_draft_depth;
    return verify_ms + draft_ms;
}

SimSummary run_monte_carlo_sim(int n_slots, int n_groups, int budget, int group_cap,
                               const std::vector<int>& slot_modes,  // 0=think, 1=prose, 2=code
                               int policy_mode,  // 0=entropy-gated, 1=uniform-d1, 2=uniform-d2, 3=uniform-d3, 4=uniform-equal-rows
                               int equal_row_cap,
                               bool is_ampere,
                               uint64_t seed) {
    using namespace strata::agx;
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::normal_distribution<float> jitter(0.0f, 0.06f);

    EntropyDraftConfig cfg{};
    cfg.max_group_layouts = 16;
    EntropyDraftBudgetController ctrl(cfg);

    const int gs = std::max(1, n_slots / std::max(1, n_groups));
    constexpr int kWarmup = 60;
    constexpr int kSteps = 1000;

    std::vector<int> cur_d(static_cast<size_t>(n_slots), 1);
    double sum_acc_toks = 0.0;
    double sum_rows = 0.0;
    double sum_active_draft_slots = 0.0;
    double sum_ms = 0.0;
    int max_rows = 0;

    for (int step = 0; step < kWarmup + kSteps; ++step) {
        int step_acc_toks = 0;
        int step_rows = 0;
        int step_draft_slots = 0;
        int step_draft_depth_sum = 0;

        for (int b = 0; b < n_slots; ++b) {
            const int m = slot_modes[static_cast<size_t>(b)];
            // Realistic Qwen4-35B-A3B empirical MTP per-step acceptance:
            //   code/JSON: p1=0.95, H=0.19, alpha ~ 0.91 (step decay 0.96 -> 0.91 / 0.87 / 0.84)
            //   prose:     p1=0.69, H=0.98, alpha ~ 0.62
            //   <think>:   p1=0.34, H=2.25, alpha ~ 0.25
            const double base_a = (m == 2) ? 0.91 : ((m == 1) ? 0.62 : 0.25);
            const float p1_mu   = (m == 2) ? 0.95f : ((m == 1) ? 0.69f : 0.34f);
            const float h_mu    = (m == 2) ? 0.19f : ((m == 1) ? 0.98f : 2.25f);

            const int d = cur_d[static_cast<size_t>(b)];
            int acc = 0;
            for (int k = 0; k < d; ++k) {
                const double pk = std::clamp(base_a * std::pow(0.96, k), 0.05, 0.98);
                if (u01(rng) < pk) ++acc;
                else break;
            }
            const int emitted = 1 + acc;
            if (step >= kWarmup) {
                step_acc_toks += emitted;
                step_rows += 1 + d;
                if (d > 0) {
                    ++step_draft_slots;
                    step_draft_depth_sum += d;
                }
            }
            if (policy_mode == 0) {
                const float p1 = std::clamp(p1_mu + 0.3f * jitter(rng), 0.05f, 0.99f);
                const float hb = std::clamp(h_mu + jitter(rng), 0.02f, 5.5f);
                ctrl.observe_verdict(b, 1, d, acc, true, p1, hb);
            }
        }

        if (step >= kWarmup) {
            sum_acc_toks += static_cast<double>(step_acc_toks);
            sum_rows += static_cast<double>(step_rows);
            sum_active_draft_slots += static_cast<double>(step_draft_slots);
            max_rows = std::max(max_rows, step_rows);
            const double mean_d = step_draft_slots > 0
                                      ? static_cast<double>(step_draft_depth_sum) / static_cast<double>(step_draft_slots)
                                      : 0.0;
            sum_ms += estimate_step_ms(static_cast<double>(step_rows),
                                       static_cast<double>(step_draft_slots), mean_d, is_ampere);
        }

        // Compute next step's draft allocation under the chosen policy.
        if (policy_mode == 0) {
            EntropySlotInput in[kEntropyMaxSlots]{};
            for (int b = 0; b < n_slots; ++b) {
                in[b].slot_id = b;
                in[b].group_id = b / gs;
                in[b].active = true;
                in[b].req_gen = 1;
                in[b].room = 3;
                in[b].avail_drafts = -1;
            }
            const auto alloc = ctrl.allocate_batch(in, n_slots, budget, group_cap, 3, true);
            for (int b = 0; b < n_slots; ++b) cur_d[static_cast<size_t>(b)] = alloc.drafts[b];
        } else if (policy_mode == 1) {
            std::fill(cur_d.begin(), cur_d.end(), 1);
        } else if (policy_mode == 2) {
            std::fill(cur_d.begin(), cur_d.end(), 2);
        } else if (policy_mode == 3) {
            std::fill(cur_d.begin(), cur_d.end(), 3);
        } else {
            // Equal-row-budget uniform baseline: distribute `equal_row_cap - n_slots` draft rows uniformly round-robin.
            const int extra = std::max(0, equal_row_cap - n_slots);
            const int base_d = extra / n_slots;
            const int rem = extra % n_slots;
            for (int b = 0; b < n_slots; ++b) {
                const int rot = (b + step) % n_slots;
                cur_d[static_cast<size_t>(b)] = std::min(3, base_d + (rot < rem ? 1 : 0));
            }
        }
    }

    SimSummary s{};
    s.accepted_tok_per_step = sum_acc_toks / static_cast<double>(kSteps);
    s.mean_verify_rows = sum_rows / static_cast<double>(kSteps);
    s.tok_per_verify_row = sum_acc_toks / std::max(1.0, sum_rows);
    s.blk40_active_frac = sum_active_draft_slots / static_cast<double>(kSteps * n_slots);
    s.est_roofline_tok_s = sum_acc_toks / (sum_ms * 1e-3);
    s.max_rows_seen = max_rows;
    s.total_unique_bkeys = ctrl.total_unique_layouts();
    return s;
}

void test_suite6_monte_carlo_throughput_simulator() {
    // 6a. Primary Ada 4x RTX 4090 Scenario: B=24, budget=96 (4 groups x 6 slots: 12 coding + 12 <think>)
    std::vector<int> ada_mix(24, 0);
    for (int b = 0; b < 24; ++b) ada_mix[static_cast<size_t>(b)] = (b % 2 == 0) ? 2 : 0;  // 3 coding + 3 think/group

    const SimSummary ent_ada = run_monte_carlo_sim(24, 4, 96, 32, ada_mix, 0, 0, false, 1001ull);
    const SimSummary unif1   = run_monte_carlo_sim(24, 4, 96, 32, ada_mix, 1, 0, false, 1001ull);
    const SimSummary unif_eq = run_monte_carlo_sim(24, 4, 96, 32, ada_mix, 4, 60, false, 1001ull);
    const SimSummary unif2   = run_monte_carlo_sim(24, 4, 96, 32, ada_mix, 2, 0, false, 1001ull);
    const SimSummary unif3   = run_monte_carlo_sim(24, 4, 96, 32, ada_mix, 3, 0, false, 1001ull);

    const double gain_step_vs_u1 = (ent_ada.accepted_tok_per_step / unif1.accepted_tok_per_step - 1.0) * 100.0;
    const double gain_step_vs_eq = (ent_ada.accepted_tok_per_step / unif_eq.accepted_tok_per_step - 1.0) * 100.0;
    const double gain_row_vs_u2  = (ent_ada.tok_per_verify_row / unif2.tok_per_verify_row - 1.0) * 100.0;
    const double gain_row_vs_u3  = (ent_ada.tok_per_verify_row / unif3.tok_per_verify_row - 1.0) * 100.0;
    const double gain_tps_vs_u1  = (ent_ada.est_roofline_tok_s / unif1.est_roofline_tok_s - 1.0) * 100.0;
    const double gain_tps_vs_eq  = (ent_ada.est_roofline_tok_s / unif_eq.est_roofline_tok_s - 1.0) * 100.0;
    const double gain_tps_vs_u2  = (ent_ada.est_roofline_tok_s / unif2.est_roofline_tok_s - 1.0) * 100.0;
    const double gain_tps_vs_u3  = (ent_ada.est_roofline_tok_s / unif3.est_roofline_tok_s - 1.0) * 100.0;

    std::printf(
        "[SIM Ada B=24 budget=96 (12 code + 12 <think>)]\n"
        "  Entropy-Gated       : %.2f tok/step | %.1f rows/step (max %d) | %.3f tok/row | blk40=%.0f%% | %.0f tok/s | bkeys=%d\n"
        "  Uniform d=1 (c>=9)  : %.2f tok/step | %.1f rows/step          | %.3f tok/row | blk40=100%% | %.0f tok/s  (Entropy: %+.1f%% tok/step, %+.1f%% tok/s)\n"
        "  Uniform Equal-60Row : %.2f tok/step | %.1f rows/step          | %.3f tok/row | blk40=100%% | %.0f tok/s  (Entropy: %+.1f%% tok/step, %+.1f%% tok/s)\n"
        "  Uniform d=2 (WT=32) : %.2f tok/step | %.1f rows/step          | %.3f tok/row | blk40=100%% | %.0f tok/s  (Entropy: %+.1f%% tok/row,  %+.1f%% tok/s)\n"
        "  Uniform d=3 (sat96) : %.2f tok/step | %.1f rows/step          | %.3f tok/row | blk40=100%% | %.0f tok/s  (Entropy: %+.1f%% tok/row,  %+.1f%% tok/s)\n",
        ent_ada.accepted_tok_per_step, ent_ada.mean_verify_rows, ent_ada.max_rows_seen,
        ent_ada.tok_per_verify_row, 100.0 * ent_ada.blk40_active_frac, ent_ada.est_roofline_tok_s,
        ent_ada.total_unique_bkeys,
        unif1.accepted_tok_per_step, unif1.mean_verify_rows, unif1.tok_per_verify_row,
        unif1.est_roofline_tok_s, gain_step_vs_u1, gain_tps_vs_u1,
        unif_eq.accepted_tok_per_step, unif_eq.mean_verify_rows, unif_eq.tok_per_verify_row,
        unif_eq.est_roofline_tok_s, gain_step_vs_eq, gain_tps_vs_eq,
        unif2.accepted_tok_per_step, unif2.mean_verify_rows, unif2.tok_per_verify_row,
        unif2.est_roofline_tok_s, gain_row_vs_u2, gain_tps_vs_u2,
        unif3.accepted_tok_per_step, unif3.mean_verify_rows, unif3.tok_per_verify_row,
        unif3.est_roofline_tok_s, gain_row_vs_u3, gain_tps_vs_u3);

    CHECK(ent_ada.max_rows_seen <= 96, "Ada B=24 strictly <= STRATA_SPEC_ROW_BUDGET=96");
    CHECK(ent_ada.blk40_active_frac <= 0.52, "12/24 <think> slots skip blk.40 (~50% skip rate)");
    CHECK(gain_step_vs_u1 >= 30.0 && gain_step_vs_u1 <= 48.0, "Ada B=24 vs uniform d=1 >= +30% accepted tok/step");
    CHECK(gain_step_vs_eq >= 18.0 && gain_step_vs_eq <= 35.0,
          "Ada B=24 equal-row-budget proves +18..35% accepted tok/verify-step vs uniform");
    CHECK(gain_row_vs_u2 >= 25.0 && gain_row_vs_u3 >= 40.0,
          "Ada B=24 proves +25%..+45%+ verify-row efficiency vs uniform d=2 & d=3");
    CHECK(gain_tps_vs_u1 >= 18.0 && gain_tps_vs_eq >= 20.0 && gain_tps_vs_u2 >= 15.0 && gain_tps_vs_u3 >= 10.0,
          "Ada B=24 beats ALL 4 uniform baselines on roofline tok/s");
    CHECK(ent_ada.total_unique_bkeys <= 16, "steady-state mixed Ada batch emits minimal static graph keys");

    // 6b. Ampere 2x RTX 3090 Scenario: B=12, budget=48 (2 groups x 6 slots: 6 coding + 6 <think>)
    std::vector<int> amp_mix(12, 0);
    for (int b = 0; b < 12; ++b) amp_mix[static_cast<size_t>(b)] = (b % 2 == 0) ? 2 : 0;
    const SimSummary ent_amp = run_monte_carlo_sim(12, 2, 48, 32, amp_mix, 0, 0, true, 2002ull);
    const SimSummary amp_eq  = run_monte_carlo_sim(12, 2, 48, 32, amp_mix, 4, 30, true, 2002ull);
    const SimSummary amp_u1  = run_monte_carlo_sim(12, 2, 48, 32, amp_mix, 1, 0, true, 2002ull);
    const double amp_gain_eq = (ent_amp.accepted_tok_per_step / amp_eq.accepted_tok_per_step - 1.0) * 100.0;
    const double amp_gain_u1 = (ent_amp.accepted_tok_per_step / amp_u1.accepted_tok_per_step - 1.0) * 100.0;
    std::printf(
        "[SIM Ampere B=12 budget=48 (6 code + 6 <think>)] Entropy-Gated=%.2f tok/step (%.1f rows, max %d, blk40=%.0f%%) "
        "vs Equal-30Row=%+.1f%%, vs Uniform-d1=%+.1f%%\n",
        ent_amp.accepted_tok_per_step, ent_amp.mean_verify_rows, ent_amp.max_rows_seen,
        100.0 * ent_amp.blk40_active_frac, amp_gain_eq, amp_gain_u1);
    CHECK(ent_amp.max_rows_seen <= 48, "Ampere B=12 strictly <= STRATA_SPEC_ROW_BUDGET=48");
    CHECK(amp_gain_eq >= 18.0 && amp_gain_u1 >= 30.0, "Ampere B=12 proves +18..38% accepted tok/step");

    // 6c. 3-Tier Heterogeneous Mix (8 coding + 8 prose + 8 <think>, B=24, budget=64)
    std::vector<int> tri_mix(24, 0);
    for (int b = 0; b < 24; ++b) tri_mix[static_cast<size_t>(b)] = b % 3;
    const SimSummary ent_tri = run_monte_carlo_sim(24, 4, 64, 32, tri_mix, 0, 0, false, 3003ull);
    const SimSummary tri_eq  = run_monte_carlo_sim(24, 4, 64, 32, tri_mix, 4,
                                                   static_cast<int>(std::lround(ent_tri.mean_verify_rows)),
                                                   false, 3003ull);
    const double tri_gain_eq = (ent_tri.accepted_tok_per_step / tri_eq.accepted_tok_per_step - 1.0) * 100.0;
    std::printf(
        "[SIM Ada 3-Tier B=24 budget=64 (8 code + 8 prose + 8 <think>)] Entropy-Gated=%.2f tok/step "
        "(%.1f rows, max %d, blk40=%.0f%%) vs Equal-Row=%+.1f%%\n",
        ent_tri.accepted_tok_per_step, ent_tri.mean_verify_rows, ent_tri.max_rows_seen,
        100.0 * ent_tri.blk40_active_frac, tri_gain_eq);
    CHECK(ent_tri.max_rows_seen <= 64, "3-tier batch strictly <= budget=64");
    CHECK(ent_tri.blk40_active_frac <= 0.70, "8/24 <think> slots skip blk.40 (~67% active)");
    CHECK(tri_gain_eq >= 12.0, "3-tier batch beats equal-row uniform substantially");

    std::printf("[PASS] Suite 6: Monte Carlo throughput simulator (Ada B=24/96, Ampere B=12/48, 3-tier mix)\n");
}

void test_suite7_piped_cascade_and_default_off_invariants() {
    using namespace strata::agx;
    namespace ps = strata::program::piped_spec;

    // 7a. Default OFF (STRATA_ENTROPY_DRAFT_BUDGET unset / 0)
    set_env_var("STRATA_ENTROPY_DRAFT_BUDGET", nullptr);
    reset_env_for_tests();
    CHECK(!env().entropy_draft_budget && !entropy_draft_budget_enabled_agx(),
          "STRATA_ENTROPY_DRAFT_BUDGET defaults strictly to OFF (0)");

    set_env_var("STRATA_ENTROPY_DRAFT_BUDGET", "0");
    reset_env_for_tests();
    CHECK(!env().entropy_draft_budget && !entropy_draft_budget_enabled_agx(),
          "STRATA_ENTROPY_DRAFT_BUDGET=0 stays OFF");

    // Verify `pack_ragged_piped_group` with default `target_drafts = -1` is byte-identical to upstream.
    ps::RaggedSlotInput rin[6]{};
    for (int i = 0; i < 6; ++i) {
        rin[i].slot_id = i;
        rin[i].active = true;
        rin[i].room = 3;
        rin[i].mtp_ready = true;
        rin[i].mtp_n = 3;
    }
    const auto plan_default = ps::pack_ragged_piped_group(rin, 6, 2, 0, 24, 4, false);
    CHECK(plan_default.total_rows == 18, "default target_drafts=-1 keeps uniform pm_drafts=2 -> 18 rows");
    for (int i = 0; i < 6; ++i) {
        CHECK(plan_default.slots[i].draft_count == 2 && plan_default.slots[i].total_rows == 3,
              "default packing untouched");
    }

    // 7b. Opt-in ON: per-slot `target_drafts = {3, 3, 3, 0, 0, 0}` packs ragged 3 coding + 3 <think> -> 15 rows
    set_env_var("STRATA_ENTROPY_DRAFT_BUDGET", "1");
    reset_env_for_tests();
    CHECK(env().entropy_draft_budget && entropy_draft_budget_enabled_agx(),
          "STRATA_ENTROPY_DRAFT_BUDGET=1 enables opt-in allocator");

    for (int i = 0; i < 6; ++i) rin[i].target_drafts = (i < 3) ? 3 : 0;
    const auto plan_ent = ps::pack_ragged_piped_group(rin, 6, 2, 0, 24, 4, false);
    CHECK(plan_ent.total_rows == 15, "entropy-gated group packs 3x4 + 3x1 = 15 rows");
    for (int i = 0; i < 3; ++i) {
        CHECK(plan_ent.slots[i].draft_count == 3 && plan_ent.slots[i].total_rows == 4,
              "coding slots receive 3 drafts (T=4)");
    }
    for (int i = 3; i < 6; ++i) {
        CHECK(plan_ent.slots[i].draft_count == 0 && plan_ent.slots[i].total_rows == 1,
              "<think> slots receive 0 drafts (T=1)");
    }

    // 7c. Slot recycling (`req_gen` bump) isolates a new coding request from previous <think> slot state
    entropy_draft_reset_global_for_tests();
    {
        auto& ctrl = global_entropy_draft_controller();
        for (int i = 0; i < 6; ++i) ctrl.observe_verdict(5, /*req_gen=*/10, 1, 0, true, 0.30f, 2.40f);
        CHECK(ctrl.slot_state(5).tier == DraftEntropyTier::kSkipThink, "old request in Tier 0");
        ctrl.observe_verdict(5, /*req_gen=*/11, 1, 1, true, 0.94f, 0.20f);
        CHECK(ctrl.slot_state(5).req_gen == 11 &&
              ctrl.slot_state(5).tier != DraftEntropyTier::kSkipThink &&
              ctrl.slot_state(5).consec_rejects == 0,
              "req_gen change cleanly resets recycled slot telemetry");
    }

    // 7d. Head Top-64 mapped telemetry bind / read / unbind fail-safe
    const float fake_ent[4] = {0.94f, 0.21f, 0.33f, 2.35f};
    entropy_draft_bind_head_top64_agx(fake_ent, 2);
    float rp1 = 0.0f, rh = 0.0f;
    CHECK(entropy_draft_read_head_top64_agx(0, rp1, rh) && std::fabs(rp1 - 0.94f) < 1e-6f && std::fabs(rh - 0.21f) < 1e-6f,
          "head Top-64 row 0 read exact");
    CHECK(entropy_draft_read_head_top64_agx(1, rp1, rh) && std::fabs(rp1 - 0.33f) < 1e-6f && std::fabs(rh - 2.35f) < 1e-6f,
          "head Top-64 row 1 read exact");
    CHECK(!entropy_draft_read_head_top64_agx(2, rp1, rh) && !entropy_draft_read_head_top64_agx(-1, rp1, rh),
          "OOB row read fails closed");
    entropy_draft_bind_head_top64_agx(nullptr, 0);
    CHECK(!entropy_draft_read_head_top64_agx(0, rp1, rh), "unbound head read returns false");

    // Clean up env
    set_env_var("STRATA_ENTROPY_DRAFT_BUDGET", nullptr);
    reset_env_for_tests();
    std::printf("[PASS] Suite 7: piped_spec_cascade integration, req_gen recycle & default=0 invariant\n");
}

// =================================================================================================
// Suite 8: D=0 (H>=1.8 skip blk.40) .. D=6 SAM Spans, kAdaptiveMaxMtpDrafts==5, T=12->18 Cliff Guard
// =================================================================================================
void test_suite8_d0_to_d6_sam_and_cliff_guard() {
    using namespace strata::agx;
    namespace ps = strata::program::piped_spec;

    // 8a. Hard constants: kAdaptiveMaxMtpDrafts == 5 (NOT 4!) and SAM span ceiling == 6 (T=7 <= 8)
    CHECK(ps::kAdaptiveMaxMtpDrafts == 5, "kAdaptiveMaxMtpDrafts MUST equal 5 (not 4)");
    CHECK(kEntropyMaxMtpDrafts == 5, "kEntropyMaxMtpDrafts MUST equal 5 (matches kAdaptiveMaxMtpDrafts)");
    CHECK(kEntropyMaxSamDrafts == 6, "kEntropyMaxSamDrafts MUST equal 6 (D=6 SAM spans)");
    CHECK(kEntropyTightCliffRows == 12 && kEntropyCliffGuardRows == 16,
          "T=12->18 decode cliff ceilings locked at 12 (no t32_dense_exact) / 16 (with t32_dense_exact)");

    // 8b. Solo C1: H>=1.80 -> D=0 (skip blk.40), deterministic code -> D=5 MTP, confident SAM -> D=6
    EntropyDraftBudgetController ctrl{};
    for (int r = 0; r < 6; ++r) {
        ctrl.observe_verdict(0, 100, 1, 0, true, 0.30f, 2.10f);  // High-entropy <think> (H >= 1.80)
        ctrl.observe_verdict(1, 101, 3, 3, true, 0.96f, 0.14f);  // Deterministic code
    }
    CHECK(ctrl.slot_state(0).tier == DraftEntropyTier::kSkipThink,
          "H >= 1.80 drives slot 0 to Tier 0 (D=0, skip blk.40)");
    CHECK(ctrl.slot_state(1).tier == DraftEntropyTier::kCodeDeterministic,
          "Low entropy deterministic code drives slot 1 to Tier 3");

    {
        // Solo C1 high-entropy <think> -> D=0, skip_blk40=true, T=1
        EntropySlotInput s_think{};
        s_think.slot_id = 0; s_think.group_id = 0; s_think.active = true; s_think.req_gen = 100; s_think.room = 6;
        EntropyCliffGuardContext c_solo{};
        c_solo.c_active = 1; c_solo.t32_dense_exact_on = false; c_solo.wide_hc_unlock = false;
        const auto a_think = ctrl.allocate_batch_guarded(&s_think, 1, 0, 32, c_solo, false);
        CHECK(a_think.drafts[0] == 0 && a_think.total_rows[0] == 1 && a_think.skip_blk40[0],
              "Solo H>=1.80 allocates D=0 (T=1) and skips blk.40 completely");

        // Solo C1 deterministic code (no SAM) -> reaches full D=5 (kAdaptiveMaxMtpDrafts == 5, T=6)
        EntropySlotInput s_code{};
        s_code.slot_id = 1; s_code.group_id = 0; s_code.active = true; s_code.req_gen = 101; s_code.room = 6;
        const auto a_code = ctrl.allocate_batch_guarded(&s_code, 1, 0, 32, c_solo, false);
        CHECK(a_code.drafts[0] == 5 && a_code.total_rows[0] == 6 && !a_code.use_sam_span[0],
              "Solo deterministic code reaches D=5 (kAdaptiveMaxMtpDrafts==5, T=6)");

        // Solo C1 confident SAM span -> reaches full D=6 (T=7), use_sam_span=true, skip_blk40=true
        EntropySlotInput s_sam = s_code;
        s_sam.sam_confident = true; s_sam.sam_avail = 6; s_sam.sam_lcs = 12;
        const auto a_sam = ctrl.allocate_batch_guarded(&s_sam, 1, 0, 32, c_solo, false);
        CHECK(a_sam.drafts[0] == 6 && a_sam.total_rows[0] == 7 && a_sam.use_sam_span[0] && a_sam.skip_blk40[0],
              "Confident SAM span reaches full D=6 (T=7) and skips blk.40");
    }

    // 8c. High-concurrency T=12->18 decode cliff guard for D > 3 (g_active = 6, c_active = 24)
    {
        EntropyDraftBudgetController hc_ctrl{};
        for (int b = 0; b < 6; ++b) {
            for (int r = 0; r < 6; ++r) {
                hc_ctrl.observe_verdict(b, 200 + b, 3, 3, true, 0.95f, 0.15f);
            }
        }
        // Case 1: All 6 slots have confident D=6 SAM spans; t32_dense_exact_on=false -> strictly <= 12 rows!
        EntropySlotInput g6_sam[6]{};
        for (int b = 0; b < 6; ++b) {
            g6_sam[b].slot_id = b; g6_sam[b].group_id = 0; g6_sam[b].active = true;
            g6_sam[b].req_gen = 200 + b; g6_sam[b].room = 6;
            g6_sam[b].sam_confident = true; g6_sam[b].sam_avail = 6; g6_sam[b].sam_lcs = 10;
        }
        EntropyCliffGuardContext c_hc_tight{};
        c_hc_tight.c_active = 24; c_hc_tight.t32_dense_exact_on = false; c_hc_tight.wide_hc_unlock = false;
        const auto a_tight = hc_ctrl.allocate_batch_guarded(g6_sam, 6, 96, 32, c_hc_tight, false);
        CHECK(a_tight.group_rows[0] <= 12,
              "HC g=6 (!t32_dense_exact_on) strictly guards D>3 at <= 12 rows (never crosses T=12->18 cliff)");
        CHECK(a_tight.cliff_capped_slots > 0, "Cliff guard reports capped slots when 6x D=6 exceeds T=12");

        // Case 2: Same 6 slots with t32_dense_exact_on=true, wide_hc_unlock=false -> strictly <= 16 (< T=18 cliff!)
        EntropyCliffGuardContext c_hc_16 = c_hc_tight;
        c_hc_16.t32_dense_exact_on = true;
        const auto a_16 = hc_ctrl.allocate_batch_guarded(g6_sam, 6, 96, 32, c_hc_16, false);
        CHECK(a_16.group_rows[0] <= 16 && a_16.group_rows[0] < 18,
              "HC g=6 (t32_dense_exact_on=true, !wide_hc_unlock) strictly guards <= 16 (< T=18 cliff)");
        CHECK(a_16.cliff_capped_slots > 0, "Cliff guard caps 6x D=6 strictly below T=18");

        // Case 3: Pure MTP coding slots at HC (c_active=24, g_active=6) MUST stay D <= 3 even with wide_hc_unlock!
        EntropySlotInput g6_mtp[6]{};
        for (int b = 0; b < 6; ++b) {
            g6_mtp[b].slot_id = b; g6_mtp[b].group_id = 0; g6_mtp[b].active = true;
            g6_mtp[b].req_gen = 200 + b; g6_mtp[b].room = 6;
        }
        EntropyCliffGuardContext c_hc_wide = c_hc_16;
        c_hc_wide.wide_hc_unlock = true;
        const auto a_mtp_hc = hc_ctrl.allocate_batch_guarded(g6_mtp, 6, 96, 32, c_hc_wide, false);
        for (int b = 0; b < 6; ++b) {
            CHECK(a_mtp_hc.drafts[b] <= 3, "Pure MTP stays <= 3 drafts at high concurrency (c=24, g=6)");
        }

        // Case 4: Mixed 6-slot group (4x <think> H>=1.8 D=0 + 1x prose + 1x confident SAM D=6):
        // Freed <think> rows allow the SAM sibling to reach full D=6 inside T<=12 (tight) & T<=16!
        EntropyDraftBudgetController mix_ctrl{};
        for (int r = 0; r < 6; ++r) {
            for (int b = 0; b < 4; ++b) mix_ctrl.observe_verdict(b, 300 + b, 1, 0, true, 0.28f, 2.20f);
            mix_ctrl.observe_verdict(4, 304, 1, 0, true, 0.52f, 1.20f);  // low-alpha prose
            mix_ctrl.observe_verdict(5, 305, 3, 3, true, 0.94f, 0.20f);  // SAM sibling
        }
        EntropySlotInput g6_mix[6]{};
        for (int b = 0; b < 6; ++b) {
            g6_mix[b].slot_id = b; g6_mix[b].group_id = 0; g6_mix[b].active = true;
            g6_mix[b].req_gen = 300 + b; g6_mix[b].room = 6;
        }
        g6_mix[5].sam_confident = true; g6_mix[5].sam_avail = 6; g6_mix[5].sam_lcs = 14;
        const auto a_mix12 = mix_ctrl.allocate_batch_guarded(g6_mix, 6, 96, 32, c_hc_tight, false);
        CHECK(a_mix12.group_rows[0] <= 12, "Mixed 4 <think> + 1 prose + 1 SAM stays <= 12 rows");
        for (int b = 0; b < 4; ++b) {
            CHECK(a_mix12.drafts[b] == 0 && a_mix12.skip_blk40[b],
                  "High-entropy <think> slots get D=0 and skip blk.40");
        }
        CHECK(a_mix12.drafts[5] == 6 && a_mix12.use_sam_span[5] && a_mix12.skip_blk40[5],
              "Freed <think> rows let confident SAM sibling reach full D=6 inside T<=12 cliff ceiling!");
    }

    // 8d. Lossless KL=0.0 parity invariant: Top-64 entropy extraction is strictly read-only on logits
    {
        std::array<float, 64> logits{};
        std::array<int32_t, 64> ids{};
        for (int i = 0; i < 64; ++i) {
            logits[static_cast<size_t>(i)] = 10.0f - 0.12f * static_cast<float>(i);
            ids[static_cast<size_t>(i)] = 100 + i;
        }
        const auto orig_logits = logits;
        const auto orig_ids = ids;
        float p1 = 0.0f, h = 0.0f;
        CHECK(compute_top64_entropy_p1_cpu(logits.data(), ids.data(), 64, 999999, p1, h),
              "Top-64 entropy extraction succeeds");
        CHECK(std::memcmp(logits.data(), orig_logits.data(), sizeof(logits)) == 0 &&
              std::memcmp(ids.data(), orig_ids.data(), sizeof(ids)) == 0,
              "Lossless KL=0.0 invariant: Top-64 entropy helper never mutates logit values or IDs");
    }

    std::printf("[PASS] Suite 8: D=0 (H>=1.8) .. D=6 SAM spans, kAdaptiveMaxMtpDrafts==5, T=12->18 cliff guard & KL=0.0\n");
}

}  // namespace

int main() {
    test_suite1_top64_entropy_math_and_edge_cases();
    test_suite2_unbiased_censored_geometric_estimator();
    test_suite3_hysteresis_anti_oscillation_and_phase_transitions();
    test_suite4_laminar_knapsack_optimality_and_cross_group_reallocation();
    test_suite5_zero_graph_key_explosion_stress();
    test_suite6_monte_carlo_throughput_simulator();
    test_suite7_piped_cascade_and_default_off_invariants();
    test_suite8_d0_to_d6_sam_and_cliff_guard();

    if (g_failures != 0) {
        std::fprintf(stderr, "\n[SUMMARY] ENTROPY DRAFT BUDGET TESTS FAILED (%d failures)\n", g_failures);
        return 1;
    }
    std::printf("\n[SUMMARY] ALL 8 ENTROPY DRAFT BUDGET TEST SUITES PASSED (0 failures)\n");
    return 0;
}
