// src/agx/tests/agx_mtp_conf_tau_piped_test.cpp - Standalone CPU unit tests for piped MTP
// cumulative confidence stopping (`mtp_continue_draft` + `PolicyBinding::Scope` confidence tau).
#include "strata/execution/runtime_policy.hpp"
#include "strata/spec/window_rule.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

// Mirrors the exact piped poll loop used at all 4 sites (`poll_wide_slot`, `poll_cond_sam_slot`
// full_chain_cond & cond_handoff, and `pmtp_poll_draft` fallback).
int run_piped_keep_loop(const float* probs, int avail, float min_p) {
    const float cum_tau = strata::spec::mtp_conf_tau_env();
    float cum_p = 1.0f;
    int n_keep = 1;
    while (n_keep < avail &&
           strata::spec::mtp_continue_draft(probs[n_keep - 1], min_p, cum_tau, cum_p)) {
        ++n_keep;
    }
    return n_keep;
}

void test_cum_tau_stops_when_min_p_zero() {
    strata::execution::RuntimePolicy pol{};
    pol.spec.confidence = 0.25f;
    strata::execution::PolicyBinding::Scope scope(pol);

    check(std::fabs(strata::spec::mtp_conf_tau_env() - 0.25f) < 1e-6f,
          "mtp_conf_tau_env reads bound confidence 0.25");

    // 0.8 -> 0.4 -> 0.20 (< 0.25): keeps drafts 0, 1, 2 (n_keep = 3) even with min_p = 0.0.
    const float p1[5] = {0.8f, 0.5f, 0.5f, 0.95f, 0.95f};
    check(run_piped_keep_loop(p1, 5, 0.0f) == 3,
          "cum_tau=0.25 stops chain at 3 drafts when min_p=0.0");

    // First draft below tau: keeps minimum 1 draft (never 0).
    const float p2[4] = {0.20f, 0.95f, 0.95f, 0.95f};
    check(run_piped_keep_loop(p2, 4, 0.0f) == 1,
          "cum_tau=0.25 keeps minimum 1 draft when p[0] < tau");

    // High confidence chain: 0.9^4 = 0.6561 >= 0.25 -> keeps all 5 drafts.
    const float p3[5] = {0.9f, 0.9f, 0.9f, 0.9f, 0.9f};
    check(run_piped_keep_loop(p3, 5, 0.0f) == 5,
          "cum_tau=0.25 keeps full 5-draft chain when cum_p stays >= 0.25");

    // Exact boundary equality: 0.5 * 0.5 = 0.25 >= 0.25 -> keeps 3 drafts, 3rd step 0.125 < 0.25 stops.
    const float p4[5] = {0.5f, 0.5f, 0.5f, 0.9f, 0.9f};
    check(run_piped_keep_loop(p4, 5, 0.0f) == 3,
          "cum_tau=0.25 treats exact equality cum_p == tau as continue");

    // Zero probability stops immediately at 1 draft.
    const float p5[4] = {0.0f, 0.9f, 0.9f, 0.9f};
    check(run_piped_keep_loop(p5, 4, 0.0f) == 1,
          "cum_tau=0.25 stops at 1 draft on zero p[0]");

    // Single available draft always returns 1.
    check(run_piped_keep_loop(p1, 1, 0.0f) == 1,
          "avail=1 always keeps 1 draft");
}

void test_legacy_min_p_when_cum_tau_zero() {
    strata::execution::RuntimePolicy pol{};
    pol.spec.confidence = 0.0f;
    strata::execution::PolicyBinding::Scope scope(pol);

    check(strata::spec::mtp_conf_tau_env() == 0.0f, "default/zero confidence returns 0.0");

    const float p[5] = {0.8f, 0.5f, 0.4f, 0.9f, 0.9f};
    // min_p = 0.0 keeps all avail when cum_tau == 0.
    check(run_piped_keep_loop(p, 5, 0.0f) == 5, "cum_tau=0, min_p=0 keeps all drafts");
    // min_p = 0.5 stops at p[2]=0.4 -> keeps 3 drafts.
    check(run_piped_keep_loop(p, 5, 0.5f) == 3, "cum_tau=0, min_p=0.5 stops at p < 0.5");
    // min_p = 0.85 stops at p[0]=0.8 -> keeps 1 draft.
    check(run_piped_keep_loop(p, 5, 0.85f) == 1, "cum_tau=0, min_p=0.85 keeps minimum 1 draft");
}

void test_matches_choose_window_with_cum_tau() {
    const float seqs[4][6] = {
        {0.9f, 0.8f, 0.6f, 0.5f, 0.4f, 0.9f},
        {0.4f, 0.4f, 0.4f, 0.9f, 0.9f, 0.9f},
        {0.1f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f},
        {0.95f, 0.95f, 0.95f, 0.95f, 0.95f, 0.95f},
    };
    const float taus[4] = {0.15f, 0.25f, 0.50f, 0.85f};
    for (int s = 0; s < 4; ++s) {
        for (float tau : taus) {
            strata::execution::RuntimePolicy pol{};
            pol.spec.confidence = tau;
            strata::execution::PolicyBinding::Scope scope(pol);
            for (int avail = 1; avail <= 6; ++avail) {
                const int n_keep = run_piped_keep_loop(seqs[s], avail, 0.0f);
                strata::spec::WindowRuleIn win{};
                win.use_mtp = true;
                win.draft_on = true;
                win.cap = 1 + avail;
                win.start = 1 + avail;
                win.spec_min_p = 0.0;
                win.dprob = seqs[s];
                const int expected_T = strata::spec::choose_window_with_cum_tau(win, tau);
                // choose_window_with_cum_tau returns T = 1 + n_drafts.
                check(1 + n_keep == expected_T,
                      "piped poll n_keep matches choose_window_with_cum_tau 1-to-1");
            }
        }
    }
}

void test_parse_mtp_tau_edges() {
    check(strata::spec::parse_mtp_tau(nullptr) == 0.0f, "parse_mtp_tau(nullptr) == 0");
    check(strata::spec::parse_mtp_tau("") == 0.0f, "parse_mtp_tau(empty) == 0");
    check(strata::spec::parse_mtp_tau("0") == 0.0f, "parse_mtp_tau(0) == 0");
    check(strata::spec::parse_mtp_tau("-0.25") == 0.0f, "parse_mtp_tau(-0.25) == 0");
    check(strata::spec::parse_mtp_tau("1.01") == 0.0f, "parse_mtp_tau(1.01) == 0");
    check(strata::spec::parse_mtp_tau("abc") == 0.0f, "parse_mtp_tau(abc) == 0");
    check(std::fabs(strata::spec::parse_mtp_tau("0.25") - 0.25f) < 1e-6f, "parse_mtp_tau(0.25)");
    check(std::fabs(strata::spec::parse_mtp_tau("0.25 ") - 0.25f) < 1e-6f, "parse_mtp_tau(0.25 )");
    check(std::fabs(strata::spec::parse_mtp_tau("1.0") - 1.0f) < 1e-6f, "parse_mtp_tau(1.0)");
}

}  // namespace

int main() {
    test_cum_tau_stops_when_min_p_zero();
    test_legacy_min_p_when_cum_tau_zero();
    test_matches_choose_window_with_cum_tau();
    test_parse_mtp_tau_edges();
    std::printf("agx_mtp_conf_tau_piped_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
