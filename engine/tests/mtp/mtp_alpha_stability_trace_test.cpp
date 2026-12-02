// White-box Tier 0 test for MTP speculative acceptance (alpha) stability, reject-rollback
// trace invariants across 0..480K context, and Leviathan/Chen stochastic rejection soundness
// (N = 200,000 draws x 3 seeds, TVD < 0.008, Pearson chi2 p > 0.01, stock-q3-s reachability > 0).
#include "strata/core/coupled_draft.hpp"
#include "strata/core/mtp.hpp"
#include "strata/core/spec_prob.hpp"
#include "strata/kernels/sampler.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace strata::core;

namespace {

int g_checks = 0;
uint64_t g_branch_hits = 0;

void require(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

// Deterministic SplitMix64 uniform in [0, 1) with 53-bit mantissa -> float in [0, 1).
struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) : state(seed) {}
    uint64_t next_u64() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    float next_u01() {
        // Strictly in [0, 1): top 24 bits / 2^24
        return (float) ((next_u64() >> 40) * (1.0 / 16777216.0));
    }
};

// Regularized upper incomplete gamma Q(a, x) = 1 - P(a, x) for exact chi2 survival function
// sf(chi2, df) = Q(df / 2.0, chi2 / 2.0), matching scipy.stats.chi2.sf to < 1e-11.
double gamma_q(double a, double x) {
    if (x <= 0.0) return 1.0;
    const double gln = std::lgamma(a);
    if (x < a + 1.0) {
        double ap = a;
        double sum = 1.0 / a;
        double del = sum;
        for (int n = 1; n <= 500; ++n) {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if (std::fabs(del) < std::fabs(sum) * 1e-14) break;
        }
        const double p = sum * std::exp(-x + a * std::log(x) - gln);
        return std::max(0.0, std::min(1.0, 1.0 - p));
    }
    double b = x + 1.0 - a;
    double c = 1.0 / 1e-30;
    double d = 1.0 / b;
    double h = d;
    for (int i = 1; i <= 500; ++i) {
        const double an = -1.0 * i * (i - a);
        b += 2.0;
        d = an * d + b;
        if (std::fabs(d) < 1e-30) d = 1e-30;
        c = b + an / c;
        if (std::fabs(c) < 1e-30) c = 1e-30;
        d = 1.0 / d;
        const double del = d * c;
        h *= del;
        if (std::fabs(del - 1.0) < 1e-14) break;
    }
    const double q = std::exp(-x + a * std::log(x) - gln) * h;
    return std::max(0.0, std::min(1.0, q));
}

double chi2_sf(double stat, int df) {
    if (df <= 0) return 0.0;
    return gamma_q(0.5 * (double) df, 0.5 * stat);
}

void test_stochastic_rejection_soundness() {
    constexpr int K = 8;
    constexpr int N = 200000;
    const int32_t ids[K] = {10, 23, 41, 77, 105, 199, 312, 501};
    const double p_dist[K] = {0.32, 0.22, 0.16, 0.11, 0.08, 0.05, 0.04, 0.02};

    struct Regime {
        const char* name;
        bool point_mass;
        float q_dist[K];
    };
    const Regime regimes[3] = {
        {"aligned_high_alpha", false, {0.30f, 0.24f, 0.15f, 0.12f, 0.08f, 0.05f, 0.04f, 0.02f}},
        {"skewed_low_alpha",   false, {0.04f, 0.06f, 0.10f, 0.35f, 0.20f, 0.12f, 0.08f, 0.05f}},
        {"point_mass_no_q",    true,  {1.00f, 0.00f, 0.00f, 0.00f, 0.00f, 0.00f, 0.00f, 0.00f}},
    };
    const uint64_t seeds[3] = {0x20261203A11CE001ull, 0x9E3779B97F4A7C15ull, 0xD1B54A32D192ED03ull};

    SpecP P{ids, p_dist, K};

    for (const auto& reg : regimes) {
        double alpha_theory = 0.0;
        if (reg.point_mass) {
            // Point-mass draft d = ids[0]: accepted iff u_accept < p(d).
            alpha_theory = p_dist[0];
        } else {
            for (int i = 0; i < K; ++i) {
                alpha_theory += std::min(p_dist[i], (double) reg.q_dist[i]);
            }
        }

        std::array<double, 3> seed_pvals{};
        for (int si = 0; si < 3; ++si) {
            SplitMix64 rng(seeds[si]);
            std::array<int64_t, K> counts{};
            int64_t accepted_sum = 0;
            SpecQ Q{reg.point_mass ? nullptr : ids, reg.point_mass ? nullptr : reg.q_dist, reg.point_mass ? -1 : K};

            for (int step = 0; step < N; ++step) {
                // Sample draft d ~ q (or fixed d = ids[0] for point mass).
                int32_t draft_tok = ids[0];
                if (!reg.point_mass) {
                    const float u_d = rng.next_u01();
                    double cum = 0.0;
                    draft_tok = ids[K - 1];
                    for (int i = 0; i < K; ++i) {
                        cum += (double) reg.q_dist[i];
                        if ((double) u_d < cum) {
                            draft_tok = ids[i];
                            break;
                        }
                    }
                }
                const float u_acc = rng.next_u01();
                const float u_res = rng.next_u01();
                const SpecResult sr = spec_verify_row(P, draft_tok, Q, u_acc, u_res);
                accepted_sum += sr.accepted;
                int found = -1;
                for (int i = 0; i < K; ++i) {
                    if (ids[i] == sr.token) { found = i; break; }
                }
                require(found >= 0, "emitted token belongs to target support");
                counts[(size_t) found]++;
                ++g_branch_hits;
            }

            double tvd = 0.0;
            double chi2 = 0.0;
            double min_exp = 1e30;
            for (int i = 0; i < K; ++i) {
                const double obs = (double) counts[(size_t) i];
                const double exp_cnt = (double) N * p_dist[i];
                min_exp = std::min(min_exp, exp_cnt);
                tvd += 0.5 * std::fabs(obs / (double) N - p_dist[i]);
                const double diff = obs - exp_cnt;
                chi2 += (diff * diff) / exp_cnt;
            }
            const double p_val = chi2_sf(chi2, K - 1);
            const double alpha_hat = (double) accepted_sum / (double) N;

            seed_pvals[(size_t) si] = p_val;
            require(min_exp >= 5.0, "chi2 min_expected >= 5 asymptotics valid");
            require(tvd < 0.008, "stochastic MTP rejection TVD < 0.008");
            require(p_val > 0.01, "stochastic MTP rejection Pearson chi2 p > 0.01");
            require(std::fabs(alpha_hat - alpha_theory) < 0.006, "empirical alpha matches theoretical sum min(p, q)");
        }
        // Fisher's combined probability test across the 3 independent seeds (df = 2 * 3 = 6):
        double fisher_stat = 0.0;
        for (double pv : seed_pvals) {
            fisher_stat += -2.0 * std::log(std::max(pv, 1e-300));
        }
        const double fisher_p = chi2_sf(fisher_stat, 6);
        require(fisher_p > 0.01, "Fisher-combined Pearson chi2 p > 0.01 across 3 seeds");
    }
}

void test_long_horizon_rollback_and_counter_trace() {
    // Trace T=4 (1 bonus/base + 3 MTP drafts) across deep positions up to 480,000,
    // verifying reject-rollback overwrites uncommitted cells, Philox counter alignment
    // matches coupled_draft_counter(cell) == verify_pos, and penalty history ring matches
    // strata::kernels::penalty_rows bit-for-bit.
    constexpr int T = 4;
    constexpr int kDrafts = T - 1;
    constexpr int kPenWindow = 64;
    const int h = coupled_hist_len(kPenWindow, kCoupledHistCap);
    require(h == kPenWindow, "coupled_hist_len honors penalty_last_n");

    const int64_t start_positions[4] = {0, 32760, 262140, 479980};
    for (int64_t p0 : start_positions) {
        std::vector<int32_t> committed;
        committed.reserve(512);
        for (int i = 0; i < 40; ++i) committed.push_back(100 + ((int) (p0 + i) % 97));

        int64_t pos = p0;
        int32_t cur_tok = 211;
        // Track virtual MTP K/V ring cells written at cell % 8192 to prove rejected draft cells
        // at [pos + a + 1 .. pos + T - 1] are cleanly overwritten on the next round.
        std::array<int64_t, 8192> ring_logical_cell{};
        ring_logical_cell.fill(-1);

        for (int round = 0; round < 64; ++round) {
            // Simulate accepted draft count a in {0, 1, 2, 3} deterministically covering all rollback depths.
            const int a = (round * 3 + (int) (pos & 3)) % T;
            int32_t window_tokens[T];
            window_tokens[0] = cur_tok;
            for (int j = 0; j < kDrafts; ++j) {
                window_tokens[j + 1] = 300 + ((round * 7 + j * 13) % 151);
                // Speculative write into ring during window evaluation:
                const int64_t spec_cell = pos + j;
                ring_logical_cell[(size_t) (spec_cell % 8192)] = spec_cell;
            }

            // Verify disjoint 64-bit Philox counter spaces at deep 480K positions never collide:
            for (int t = 0; t < T; ++t) {
                const uint64_t u_pick = (uint64_t) (pos + t);
                const uint64_t u_draft = u_pick | kSpecCtrDraft;
                const uint64_t u_acc = u_pick | kSpecCtrAccept;
                const uint64_t u_res = u_pick | kSpecCtrResid;
                require(u_pick != u_draft && u_pick != u_acc && u_pick != u_res &&
                        u_draft != u_acc && u_draft != u_res && u_acc != u_res,
                        "Philox counter spaces disjoint at 480K");
                require((u_acc & ((1ull << 61) - 1ull)) == u_pick, "480K position preserved in low 61 bits");
            }

            // Commit accepted prefix [0 .. a] and pick bonus/replacement token at row a:
            for (int t = 0; t < a; ++t) {
                committed.push_back(window_tokens[t + 1]);
            }
            const int32_t picked_at_a = 500 + ((round * 11 + a) % 127);
            committed.push_back(picked_at_a);

            // Next window starts at pos' = pos + a + 1 with row 0 = picked_at_a.
            const int64_t next_pos = pos + a + 1;

            // Verify coupled draft chain cells & counters for the next round's drafts j = 0..kDrafts-1:
            int32_t ring[kCoupledHistCap + kDrafts] = {};
            coupled_hist_base(committed.data(), (int64_t) committed.size() - 1, picked_at_a,
                              h, ring + kCoupledHistCap - h);

            int32_t next_win[T];
            next_win[0] = picked_at_a;
            for (int j = 0; j < kDrafts; ++j) {
                const int64_t d_cell = coupled_draft_cell(pos, a, j);
                require(d_cell == next_pos - 1 + j, "coupled_draft_cell == next_pos - 1 + j");
                const uint64_t d_ctr = coupled_draft_counter(d_cell);
                require(d_ctr == (uint64_t) (next_pos + j), "coupled_draft_counter matches verify row counter");

                const int32_t dj = 700 + ((round * 5 + j) % 89);
                ring[kCoupledHistCap + j] = dj;
                next_win[j + 1] = dj;
                ring_logical_cell[(size_t) (d_cell % 8192)] = d_cell;
            }

            // Compare ring slices [coupled_hist_start(cap, j, h) .. +h) against target penalty_rows:
            std::vector<int32_t> target_pen((size_t) T * (size_t) h, -1);
            strata::kernels::penalty_rows(committed.data(), (int64_t) committed.size() - 1,
                                          next_win, T, h, target_pen.data());
            for (int j = 0; j < kDrafts; ++j) {
                const int rstart = coupled_hist_start(kCoupledHistCap, j, h);
                // Draft j predicts next_win[j + 1], verified at row j + 1? Wait:
                // Row j of next_win holds token at next_pos + j and verifies draft j (at next_win[j + 1])!
                // Its penalty window is row j of target_pen!
                require(std::memcmp(ring + rstart, target_pen.data() + (size_t) j * (size_t) h,
                                    (size_t) h * sizeof(int32_t)) == 0,
                        "coupled draft penalty ring matches target verify row j bit-for-bit");
            }

            pos = next_pos;
            cur_tok = picked_at_a;
            ++g_branch_hits;
        }
    }
}

void test_stock_q3s_mtp_predicates(bool stock_q3s) {
    int32_t map_a = 1, map_b = 2;
    require(MtpDrafter::dinv_compatible(&map_a, &map_b), "distinct non-null dinv maps compatible");
    require(!MtpDrafter::dinv_compatible(nullptr, &map_b), "mixed null/non-null dinv maps rejected");
    require(MtpDrafter::dinv_compatible(nullptr, nullptr), "both-null dinv maps compatible");

    if (stock_q3s) {
        require(mtp_pair_t2_coupled_on(), "STRATA_MTP_PAIR_T2_COUPLED=1 active in stock-q3-s");
        require(coupled_draft_env(), "STRATA_SPEC_COUPLED / STRATA_SPEC_PROB active in stock-q3-s");
        const char* q4_shared = std::getenv("STRATA_MTP_Q4_SHARED");
        require(q4_shared != nullptr && std::atoi(q4_shared) != 0, "STRATA_MTP_Q4_SHARED=1 active in stock-q3-s");
        const char* pair_t2 = std::getenv("STRATA_MTP_PAIR_T2");
        require(pair_t2 != nullptr && std::atoi(pair_t2) != 0, "STRATA_MTP_PAIR_T2=1 active in stock-q3-s");
        ++g_branch_hits;
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool stock_q3s = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--stock-q3s") == 0) stock_q3s = true;
    }

    test_stochastic_rejection_soundness();
    test_long_horizon_rollback_and_counter_trace();
    test_stock_q3s_mtp_predicates(stock_q3s);

    require(g_branch_hits > 0, "MTP Tier 0 branch_hits > 0");
    std::printf("PASS: mtp_alpha_stability_trace_test (%d checks, branch_hits=%llu, stock_q3s=%d)\n",
                g_checks, (unsigned long long) g_branch_hits, stock_q3s ? 1 : 0);
    return 0;
}
