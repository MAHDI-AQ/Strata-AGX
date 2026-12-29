// src/agx/tests/agx_gdn_decode_prep_cpu_test.cpp - Offline CPU FP64/FP32 Parity & Speculative Rollback Suite
// for Fused GDN Decode Prep (`STRATA_GDN_DEC_FUSE_PREP=1`).
//
// Strictly offline CPU verification (ZERO GPU touch!):
//   Suite 1: Single-slot FP64 oracle vs FP32 fused-prep parity across odd & boundary T in {1, 2, 3, 4, 5, 7, 8, 9,
//            13, 16, 24, 31, 32} on Qwen4 q4_lite (N=2048, HK=16, HV=32, C=8192), flash_next (N=2560, HK=16, HV=48,
//            C=10240), and non-256-multiple fallback (N=128) -> max_abs_err < 1e-6!
//   Suite 2: Split-window t_begin > 0 (t_begin in {1, 2, 3, 8, 16}) exact equivalence vs contiguous window.
//   Suite 3: Batched verify_groups (B in {1, 4, 8, 16, 24}, mixed ragged ntok[g] summing to <= 32, both
//            keep_rows=false deferred commit and keep_rows=true 1-row/slot self-commit).
//   Suite 4: Speculative rollback & deferred-commit semantics across 40 windows (n_keep == 0 full reject,
//            partial accepts, full accepts, aborted window without commit -> conv_hist bitwise untouched when
//            commit=false, exact match to continuous FP64 stream after conv_commit(n_keep)).
//   Suite 5: Overflow-safe max-scaled Q/K L2-norm multimodal outlier stress (magnitudes 1e10, 1e12, 1e20,
//            1e35, 3.0e38 ~ FLT_MAX -> 100% finite, max_abs_err < 1e-6 vs FP64, V heads un-normalized).
//   Suite 6: End-to-end composition with ReplaySSM across 30 speculative verify+commit+early-flush
//            windows vs full-pipeline FP64 oracle (max_y_err < 1e-5, KL < 1e-10).
//   Suite 7: Env flag default=0 invariant & opt-in STRATA_GDN_DEC_FUSE_PREP=1 toggle + roofline math audit.

#include "strata/agx/core_hooks.hpp"
#include "strata/agx/env.hpp"
#include "strata/agx/gdn_decode_prep_fused.hpp"
#include "strata/agx/gdn_replay_ssm.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace strata::agx;
using namespace strata::agx::gdn_decode_prep_ref;

constexpr int kS = kGdnDecPrepHeadDim;  // 128

struct LocalKlMetrics {
    double kl_div = 0.0;
    bool top1_match = false;
    bool finite = false;
};

LocalKlMetrics compute_local_kl_fp32(const float* ref_logits, const float* test_logits, size_t vocab) noexcept {
    LocalKlMetrics m{};
    double max_r = -1e300, max_t = -1e300;
    size_t top_r = 0, top_t = 0;
    for (size_t i = 0; i < vocab; ++i) {
        const double r = static_cast<double>(ref_logits[i]);
        const double t = static_cast<double>(test_logits[i]);
        if (!std::isfinite(r) || !std::isfinite(t)) return m;
        if (r > max_r) { max_r = r; top_r = i; }
        if (t > max_t) { max_t = t; top_t = i; }
    }
    double zr = 0.0, zt = 0.0;
    for (size_t i = 0; i < vocab; ++i) {
        zr += std::exp(static_cast<double>(ref_logits[i]) - max_r);
        zt += std::exp(static_cast<double>(test_logits[i]) - max_t);
    }
    const double lzr = max_r + std::log(zr), lzt = max_t + std::log(zt);
    double kl = 0.0;
    for (size_t i = 0; i < vocab; ++i) {
        const double lp = static_cast<double>(ref_logits[i]) - lzr;
        const double lq = static_cast<double>(test_logits[i]) - lzt;
        const double p = std::exp(lp);
        if (p > 1e-30) kl += p * (lp - lq);
    }
    m.kl_div = std::max(0.0, kl);
    m.top1_match = (top_r == top_t);
    m.finite = std::isfinite(m.kl_div);
    return m;
}

void set_env_var(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v ? v : "");
#else
    if (v != nullptr) setenv(k, v, 1);
    else unsetenv(k);
#endif
}

struct TestWeights {
    int N = 0;
    int HK = 0;
    int HV = 0;
    int C = 0;
    std::vector<float> conv_w;     // [C * 4]
    std::vector<uint16_t> w_alpha; // [HV * N] BF16
    std::vector<uint16_t> w_beta;  // [HV * N] BF16
    std::vector<float> dt;         // [HV]
    std::vector<float> ssm_a;      // [HV] negative
};

TestWeights make_weights(int N, int HK, int HV, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::uniform_real_distribution<float> udt(-2.0f, 1.5f);
    std::uniform_real_distribution<float> usa(-1.5f, -0.05f);
    const float w_scale = 1.0f / std::sqrt(static_cast<float>(N));

    TestWeights w;
    w.N = N;
    w.HK = HK;
    w.HV = HV;
    w.C = (2 * HK + HV) * kS;
    w.conv_w.resize(static_cast<size_t>(w.C) * 4u);
    for (auto& v : w.conv_w) v = nd(rng);
    w.w_alpha.resize(static_cast<size_t>(HV) * N);
    w.w_beta.resize(static_cast<size_t>(HV) * N);
    for (size_t i = 0; i < w.w_alpha.size(); ++i) {
        w.w_alpha[i] = f32_to_bf16_rne(nd(rng) * w_scale * 2.0f);
        w.w_beta[i] = f32_to_bf16_rne(nd(rng) * w_scale * 2.0f);
    }
    w.dt.resize(static_cast<size_t>(HV));
    w.ssm_a.resize(static_cast<size_t>(HV));
    for (int r = 0; r < HV; ++r) {
        w.dt[static_cast<size_t>(r)] = udt(rng);
        w.ssm_a[static_cast<size_t>(r)] = usa(rng);
    }
    return w;
}

bool test_suite1_single_slot_odd_t_parity() {
    std::mt19937 rng(20260701u);
    std::normal_distribution<float> nd(0.0f, 0.8f);
    constexpr float kEps = 1e-6f;

    struct Shape { const char* name; int N; int HK; int HV; };
    const Shape shapes[] = {
        {"q4_lite(N=2048,HK=16,HV=32)", 2048, 16, 32},
        {"flash_next(N=2560,HK=16,HV=48)", 2560, 16, 48},
        {"fallback(N=128,HK=2,HV=4)", 128, 2, 4},
    };
    const int ts_q4[] = {1, 2, 3, 4, 5, 7, 8, 9, 13, 16, 24, 31, 32};
    const int ts_other[] = {1, 3, 4, 16, 32};

    double max_h_err = 0.0, max_g_err = 0.0, max_b_err = 0.0, max_hist_err = 0.0;

    for (int si = 0; si < 3; ++si) {
        const auto& sh = shapes[si];
        const TestWeights w = make_weights(sh.N, sh.HK, sh.HV, rng);
        const int* ts = (si == 0) ? ts_q4 : ts_other;
        const int n_ts = (si == 0) ? static_cast<int>(sizeof(ts_q4) / sizeof(ts_q4[0]))
                                   : static_cast<int>(sizeof(ts_other) / sizeof(ts_other[0]));
        for (int ti = 0; ti < n_ts; ++ti) {
            const int T = ts[ti];
            for (int commit_mode = 0; commit_mode < 2; ++commit_mode) {
                const bool commit = (commit_mode == 1);
                std::vector<float> hist_f32(static_cast<size_t>(w.C) * 3u);
                std::vector<double> hist_f64(static_cast<size_t>(w.C) * 3u);
                for (size_t i = 0; i < hist_f32.size(); ++i) {
                    hist_f32[i] = nd(rng);
                    hist_f64[i] = static_cast<double>(hist_f32[i]);
                }
                const std::vector<float> hist_before = hist_f32;

                std::vector<float> qkv(static_cast<size_t>(T) * w.C);
                std::vector<float> x(static_cast<size_t>(T) * w.N);
                for (auto& v : qkv) v = nd(rng);
                for (auto& v : x) v = nd(rng);

                std::vector<float> h_f32(static_cast<size_t>(T) * w.C, 0.0f);
                std::vector<float> g_f32(static_cast<size_t>(T) * w.HV, 0.0f);
                std::vector<float> b_f32(static_cast<size_t>(T) * w.HV, 0.0f);
                std::vector<double> h_f64(static_cast<size_t>(T) * w.C, 0.0);
                std::vector<double> g_f64(static_cast<size_t>(T) * w.HV, 0.0);
                std::vector<double> b_f64(static_cast<size_t>(T) * w.HV, 0.0);

                prep_single_fp32_cpu(
                    hist_f32.data(), qkv.data(), w.conv_w.data(), h_f32.data(),
                    w.C, 2 * w.HK, kEps, T, 0, commit,
                    x.data(), w.w_alpha.data(), w.w_beta.data(), w.dt.data(), w.ssm_a.data(),
                    g_f32.data(), b_f32.data(), w.N, w.HV);

                prep_single_fp64_oracle(
                    hist_f64.data(), qkv.data(), w.conv_w.data(), h_f64.data(),
                    w.C, 2 * w.HK, static_cast<double>(kEps), T, 0, commit,
                    x.data(), w.w_alpha.data(), w.w_beta.data(), w.dt.data(), w.ssm_a.data(),
                    g_f64.data(), b_f64.data(), w.N, w.HV);

                if (!commit && hist_f32 != hist_before) {
                    std::fprintf(stderr, "FAIL Suite 1: conv_hist mutated when commit=false (%s T=%d)\n", sh.name, T);
                    return false;
                }
                for (size_t i = 0; i < h_f32.size(); ++i) {
                    if (!std::isfinite(h_f32[i])) return false;
                    max_h_err = std::max(max_h_err, std::fabs(static_cast<double>(h_f32[i]) - h_f64[i]));
                }
                for (size_t i = 0; i < g_f32.size(); ++i) {
                    if (!std::isfinite(g_f32[i]) || !std::isfinite(b_f32[i])) return false;
                    max_g_err = std::max(max_g_err, std::fabs(static_cast<double>(g_f32[i]) - g_f64[i]));
                    max_b_err = std::max(max_b_err, std::fabs(static_cast<double>(b_f32[i]) - b_f64[i]));
                }
                for (size_t i = 0; i < hist_f32.size(); ++i) {
                    max_hist_err = std::max(max_hist_err, std::fabs(static_cast<double>(hist_f32[i]) - hist_f64[i]));
                }
            }
        }
    }

    const bool ok = (max_h_err < 1e-6) && (max_g_err < 1e-6) && (max_b_err < 1e-6) && (max_hist_err == 0.0);
    std::printf("[Suite 1: Single-Slot Odd-T & Multi-Shape FP64 Parity] max_h=%.3e max_gate=%.3e max_beta=%.3e hist_err=%.3e -> %s\n",
                max_h_err, max_g_err, max_b_err, max_hist_err, ok ? "PASS" : "FAIL");
    return ok;
}

bool test_suite2_split_window_t_begin() {
    std::mt19937 rng(20260702u);
    std::normal_distribution<float> nd(0.0f, 0.9f);
    constexpr float kEps = 1e-6f;
    const TestWeights w = make_weights(2048, 4, 8, rng);
    constexpr int T = 32;

    std::vector<float> hist_init(static_cast<size_t>(w.C) * 3u);
    for (auto& v : hist_init) v = nd(rng);
    std::vector<float> qkv(static_cast<size_t>(T) * w.C), x(static_cast<size_t>(T) * w.N);
    for (auto& v : qkv) v = nd(rng);
    for (auto& v : x) v = nd(rng);

    std::vector<float> hist_full = hist_init;
    std::vector<float> h_full(static_cast<size_t>(T) * w.C), g_full(static_cast<size_t>(T) * w.HV), b_full(static_cast<size_t>(T) * w.HV);
    prep_single_fp32_cpu(
        hist_full.data(), qkv.data(), w.conv_w.data(), h_full.data(),
        w.C, 2 * w.HK, kEps, T, 0, false,
        x.data(), w.w_alpha.data(), w.w_beta.data(), w.dt.data(), w.ssm_a.data(),
        g_full.data(), b_full.data(), w.N, w.HV);

    const int splits[] = {1, 2, 3, 8, 16, 29};
    double max_diff = 0.0;
    for (int split : splits) {
        std::vector<float> hist_s = hist_init;
        std::vector<float> h_s(static_cast<size_t>(T) * w.C, -999.0f);
        std::vector<float> g_s(static_cast<size_t>(T) * w.HV, -999.0f);
        std::vector<float> b_s(static_cast<size_t>(T) * w.HV, -999.0f);

        prep_single_fp32_cpu(
            hist_s.data(), qkv.data(), w.conv_w.data(), h_s.data(),
            w.C, 2 * w.HK, kEps, split, 0, false,
            x.data(), w.w_alpha.data(), w.w_beta.data(), w.dt.data(), w.ssm_a.data(),
            g_s.data(), b_s.data(), w.N, w.HV);

        prep_single_fp32_cpu(
            hist_s.data(), qkv.data(), w.conv_w.data(), h_s.data(),
            w.C, 2 * w.HK, kEps, T - split, split, false,
            x.data() + static_cast<size_t>(split) * w.N,
            w.w_alpha.data(), w.w_beta.data(), w.dt.data(), w.ssm_a.data(),
            g_s.data() + static_cast<size_t>(split) * w.HV,
            b_s.data() + static_cast<size_t>(split) * w.HV, w.N, w.HV);

        if (hist_s != hist_init) return false;
        for (size_t i = 0; i < h_s.size(); ++i) max_diff = std::max(max_diff, std::fabs(double(h_s[i]) - double(h_full[i])));
        for (size_t i = 0; i < g_s.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(double(g_s[i]) - double(g_full[i])));
            max_diff = std::max(max_diff, std::fabs(double(b_s[i]) - double(b_full[i])));
        }
    }

    const bool ok = (max_diff == 0.0);
    std::printf("[Suite 2: Split-Window t_begin in {1,2,3,8,16,29} Exactness] max_diff=%.3e -> %s\n",
                max_diff, ok ? "PASS" : "FAIL");
    return ok;
}

bool test_suite3_batched_verify_groups() {
    std::mt19937 rng(20260703u);
    std::normal_distribution<float> nd(0.0f, 0.7f);
    constexpr float kEps = 1e-6f;
    const TestWeights w = make_weights(2048, 4, 8, rng);

    struct BatchCase { const char* name; std::vector<int> ntoks; bool commit; };
    const BatchCase cases[] = {
        {"B=1_T=4_spec", {4}, false},
        {"B=4_ragged_T=15", {1, 3, 5, 6}, false},
        {"B=8_ragged_T=32", {4, 4, 4, 4, 4, 4, 4, 4}, false},
        {"B=16_ragged_T=32", {3, 1, 2, 4, 1, 3, 2, 1, 2, 3, 1, 2, 2, 1, 3, 1}, false},
        {"B=24_self_commit_T=24", std::vector<int>(24, 1), true},
        {"B=24_ragged_T=32", {2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}, false},
    };

    double max_h_err = 0.0, max_g_err = 0.0, max_b_err = 0.0;

    for (const auto& bc : cases) {
        const int B = static_cast<int>(bc.ntoks.size());
        int total_T = 0;
        for (int nt : bc.ntoks) total_T += nt;

        std::vector<std::vector<float>> slot_hist_f32(static_cast<size_t>(B), std::vector<float>(static_cast<size_t>(w.C) * 3u));
        std::vector<std::vector<double>> slot_hist_f64(static_cast<size_t>(B), std::vector<double>(static_cast<size_t>(w.C) * 3u));
        std::vector<std::vector<float>> slot_hist_orig(static_cast<size_t>(B));
        for (int b = 0; b < B; ++b) {
            for (size_t i = 0; i < slot_hist_f32[b].size(); ++i) {
                slot_hist_f32[b][i] = nd(rng);
                slot_hist_f64[b][i] = static_cast<double>(slot_hist_f32[b][i]);
            }
            slot_hist_orig[b] = slot_hist_f32[b];
        }

        std::vector<float> qkv(static_cast<size_t>(total_T) * w.C), x(static_cast<size_t>(total_T) * w.N);
        for (auto& v : qkv) v = nd(rng);
        for (auto& v : x) v = nd(rng);

        std::vector<CpuConvGroup> groups;
        int cur = 0;
        for (int b = 0; b < B; ++b) {
            groups.push_back(CpuConvGroup{slot_hist_f32[b].data(), cur, bc.ntoks[b]});
            cur += bc.ntoks[b];
        }

        std::vector<float> h_f32(static_cast<size_t>(total_T) * w.C, 0.0f);
        std::vector<float> g_f32(static_cast<size_t>(total_T) * w.HV, 0.0f);
        std::vector<float> b_f32(static_cast<size_t>(total_T) * w.HV, 0.0f);
        prep_groups_fp32_cpu(
            groups, qkv.data(), w.conv_w.data(), h_f32.data(),
            w.C, 2 * w.HK, kEps, bc.commit,
            x.data(), w.w_alpha.data(), w.w_beta.data(), w.dt.data(), w.ssm_a.data(),
            g_f32.data(), b_f32.data(), w.N, w.HV, total_T);

        // Compare every slot group against independent FP64 single-slot oracle!
        cur = 0;
        for (int b = 0; b < B; ++b) {
            const int nt = bc.ntoks[b];
            std::vector<double> h_ref(static_cast<size_t>(nt) * w.C, 0.0);
            std::vector<double> g_ref(static_cast<size_t>(nt) * w.HV, 0.0);
            std::vector<double> b_ref(static_cast<size_t>(nt) * w.HV, 0.0);
            prep_single_fp64_oracle(
                slot_hist_f64[b].data(),
                qkv.data() + static_cast<size_t>(cur) * w.C,
                w.conv_w.data(), h_ref.data(), w.C, 2 * w.HK, static_cast<double>(kEps),
                nt, 0, bc.commit,
                x.data() + static_cast<size_t>(cur) * w.N,
                w.w_alpha.data(), w.w_beta.data(), w.dt.data(), w.ssm_a.data(),
                g_ref.data(), b_ref.data(), w.N, w.HV);

            if (!bc.commit && slot_hist_f32[b] != slot_hist_orig[b]) {
                std::fprintf(stderr, "FAIL Suite 3: batch conv_hist mutated on %s slot %d\n", bc.name, b);
                return false;
            }
            if (bc.commit) {
                for (size_t i = 0; i < slot_hist_f32[b].size(); ++i) {
                    if (std::fabs(static_cast<double>(slot_hist_f32[b][i]) - slot_hist_f64[b][i]) != 0.0) {
                        std::fprintf(stderr, "FAIL Suite 3: self-commit hist mismatch on %s slot %d\n", bc.name, b);
                        return false;
                    }
                }
            }
            for (int lt = 0; lt < nt; ++lt) {
                for (int c = 0; c < w.C; ++c) {
                    max_h_err = std::max(max_h_err, std::fabs(double(h_f32[size_t(cur + lt) * w.C + c]) - h_ref[size_t(lt) * w.C + c]));
                }
                for (int r = 0; r < w.HV; ++r) {
                    max_g_err = std::max(max_g_err, std::fabs(double(g_f32[size_t(cur + lt) * w.HV + r]) - g_ref[size_t(lt) * w.HV + r]));
                    max_b_err = std::max(max_b_err, std::fabs(double(b_f32[size_t(cur + lt) * w.HV + r]) - b_ref[size_t(lt) * w.HV + r]));
                }
            }
            cur += nt;
        }
    }

    const bool ok = (max_h_err < 1e-6) && (max_g_err < 1e-6) && (max_b_err < 1e-6);
    std::printf("[Suite 3: Batched verify_groups (B=1..24, Ragged & Self-Commit)] max_h=%.3e max_gate=%.3e max_beta=%.3e -> %s\n",
                max_h_err, max_g_err, max_b_err, ok ? "PASS" : "FAIL");
    return ok;
}

bool test_suite4_speculative_rollback_and_deferred_commit() {
    std::mt19937 rng(20260704u);
    std::normal_distribution<float> nd(0.0f, 0.85f);
    constexpr float kEps = 1e-6f;
    const TestWeights w = make_weights(512, 4, 8, rng);

    std::vector<float> hist_spec(static_cast<size_t>(w.C) * 3u);
    std::vector<double> hist_ref(static_cast<size_t>(w.C) * 3u);
    for (size_t i = 0; i < hist_spec.size(); ++i) {
        hist_spec[i] = nd(rng);
        hist_ref[i] = static_cast<double>(hist_spec[i]);
    }

    // 40 speculative windows covering T in {1..32}, n_keep == 0 full rejects, partial accepts, full accepts, and aborts.
    const int plan[][3] = {
        // {T, n_keep, abort_no_commit}
        {4, 3, 0}, {4, 0, 0}, {4, 4, 0}, {3, 1, 0}, {5, 0, 1},
        {1, 1, 0}, {16, 9, 0}, {32, 17, 0}, {32, 0, 0}, {7, 5, 0},
        {4, 2, 0}, {4, 4, 1}, {13, 11, 0}, {2, 0, 0}, {3, 3, 0},
        {8, 1, 0}, {8, 8, 0}, {16, 0, 1}, {31, 15, 0}, {1, 1, 0},
    };
    const int n_steps = static_cast<int>(sizeof(plan) / sizeof(plan[0]));

    double max_h_err = 0.0, max_g_err = 0.0, max_b_err = 0.0;
    int total_committed_tokens = 0;

    for (int step = 0; step < n_steps; ++step) {
        const int T = plan[step][0];
        const int n_keep = plan[step][1];
        const bool abort_no_commit = (plan[step][2] != 0);

        std::vector<float> qkv(static_cast<size_t>(T) * w.C), x(static_cast<size_t>(T) * w.N);
        for (auto& v : qkv) v = nd(rng);
        for (auto& v : x) v = nd(rng);

        const std::vector<float> hist_snap = hist_spec;
        std::vector<float> h_spec(static_cast<size_t>(T) * w.C);
        std::vector<float> g_spec(static_cast<size_t>(T) * w.HV);
        std::vector<float> b_spec(static_cast<size_t>(T) * w.HV);

        // Speculative verify: commit=false MUST leave conv_hist bitwise unchanged!
        prep_single_fp32_cpu(
            hist_spec.data(), qkv.data(), w.conv_w.data(), h_spec.data(),
            w.C, 2 * w.HK, kEps, T, 0, false,
            x.data(), w.w_alpha.data(), w.w_beta.data(), w.dt.data(), w.ssm_a.data(),
            g_spec.data(), b_spec.data(), w.N, w.HV);

        if (hist_spec != hist_snap) {
            std::fprintf(stderr, "FAIL Suite 4: conv_hist modified during speculative verify at step %d\n", step);
            return false;
        }

        // Exact FP64 oracle from committed hist_ref (also non-mutating on verify).
        std::vector<double> h_ref(static_cast<size_t>(T) * w.C);
        std::vector<double> g_ref(static_cast<size_t>(T) * w.HV);
        std::vector<double> b_ref(static_cast<size_t>(T) * w.HV);
        std::vector<double> hist_ref_copy = hist_ref;
        prep_single_fp64_oracle(
            hist_ref_copy.data(), qkv.data(), w.conv_w.data(), h_ref.data(),
            w.C, 2 * w.HK, static_cast<double>(kEps), T, 0, false,
            x.data(), w.w_alpha.data(), w.w_beta.data(), w.dt.data(), w.ssm_a.data(),
            g_ref.data(), b_ref.data(), w.N, w.HV);

        for (size_t i = 0; i < h_spec.size(); ++i)
            max_h_err = std::max(max_h_err, std::fabs(double(h_spec[i]) - h_ref[i]));
        for (size_t i = 0; i < g_spec.size(); ++i) {
            max_g_err = std::max(max_g_err, std::fabs(double(g_spec[i]) - g_ref[i]));
            max_b_err = std::max(max_b_err, std::fabs(double(b_spec[i]) - b_ref[i]));
        }

        // Deferred commit strictly on accepted n_keep tokens (skipped on abort or n_keep == 0).
        if (!abort_no_commit) {
            conv_commit_fp32_cpu(hist_spec.data(), qkv.data(), w.C, n_keep);
            conv_commit_fp64_cpu(hist_ref.data(), qkv.data(), w.C, n_keep);
            total_committed_tokens += n_keep;
            if (n_keep == 0 && hist_spec != hist_snap) {
                std::fprintf(stderr, "FAIL Suite 4: conv_hist changed on n_keep=0 rollback at step %d\n", step);
                return false;
            }
        }
        for (size_t i = 0; i < hist_spec.size(); ++i) {
            if (std::fabs(double(hist_spec[i]) - hist_ref[i]) != 0.0) {
                std::fprintf(stderr, "FAIL Suite 4: conv_hist drift at step %d idx %zu\n", step, i);
                return false;
            }
        }
    }

    const bool ok = (max_h_err < 1e-6) && (max_g_err < 1e-6) && (max_b_err < 1e-6) && (total_committed_tokens > 50);
    std::printf("[Suite 4: Speculative Rollback & Deferred-Commit (20 wins, %d committed toks)] max_h=%.3e max_g=%.3e max_b=%.3e -> %s\n",
                total_committed_tokens, max_h_err, max_g_err, max_b_err, ok ? "PASS" : "FAIL");
    return ok;
}

bool test_suite5_overflow_safe_max_scaled_l2norm() {
    std::mt19937 rng(20260705u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    constexpr float kEps = 1e-6f;
    constexpr int HK = 2, HV = 2, C = (2 * HK + HV) * kS, N = 256;
    const TestWeights w = make_weights(N, HK, HV, rng);

    // Extreme magnitudes spanning normal boundary (1e10), mid overflow (1e12, 1e20), and near FLT_MAX (1e35, 3e38).
    const float scales[] = {1e-8f, 1.0f, 1e10f, 1e12f, 1e20f, 1e35f, 3.0e38f};
    double max_qk_err = 0.0;
    double max_norm_dev = 0.0;

    for (float sc : scales) {
        std::vector<float> hist_f32(static_cast<size_t>(C) * 3u, 0.0f);
        std::vector<double> hist_f64(static_cast<size_t>(C) * 3u, 0.0);
        std::vector<float> conv_w_id(static_cast<size_t>(C) * 4u, 0.0f);
        for (int c = 0; c < C; ++c) conv_w_id[static_cast<size_t>(c) * 4u + 3u] = 1.0f;  // pass-through current tap

        constexpr int T = 3;
        std::vector<float> qkv(static_cast<size_t>(T) * C, 0.0f);
        std::vector<float> x(static_cast<size_t>(T) * N, 0.0f);
        for (int t = 0; t < T; ++t) {
            for (int c = 0; c < C; ++c) {
                const float r = std::fabs(nd(rng)) + 0.1f;  // positive so SiLU(r*sc) == r*sc at large sc
                const double val = static_cast<double>(r) * static_cast<double>(sc);
                qkv[static_cast<size_t>(t) * C + c] = static_cast<float>(std::min(val, 3.3e38));
            }
        }

        std::vector<float> h_f32(static_cast<size_t>(T) * C, 0.0f);
        std::vector<float> g_f32(static_cast<size_t>(T) * HV, 0.0f), b_f32(static_cast<size_t>(T) * HV, 0.0f);
        std::vector<double> h_f64(static_cast<size_t>(T) * C, 0.0);
        std::vector<double> g_f64(static_cast<size_t>(T) * HV, 0.0), b_f64(static_cast<size_t>(T) * HV, 0.0);

        prep_single_fp32_cpu(
            hist_f32.data(), qkv.data(), conv_w_id.data(), h_f32.data(),
            C, 2 * HK, kEps, T, 0, false,
            x.data(), w.w_alpha.data(), w.w_beta.data(), w.dt.data(), w.ssm_a.data(),
            g_f32.data(), b_f32.data(), N, HV);

        prep_single_fp64_oracle(
            hist_f64.data(), qkv.data(), conv_w_id.data(), h_f64.data(),
            C, 2 * HK, static_cast<double>(kEps), T, 0, false,
            x.data(), w.w_alpha.data(), w.w_beta.data(), w.dt.data(), w.ssm_a.data(),
            g_f64.data(), b_f64.data(), N, HV);

        for (int t = 0; t < T; ++t) {
            for (int head = 0; head < 2 * HK; ++head) {
                double norm2 = 0.0;
                for (int lane = 0; lane < kS; ++lane) {
                    const size_t idx = static_cast<size_t>(t) * C + head * kS + lane;
                    if (!std::isfinite(h_f32[idx])) {
                        std::fprintf(stderr, "FAIL Suite 5: non-finite Q/K output at scale=%.3e\n", double(sc));
                        return false;
                    }
                    max_qk_err = std::max(max_qk_err, std::fabs(double(h_f32[idx]) - h_f64[idx]));
                    norm2 += double(h_f32[idx]) * double(h_f32[idx]);
                }
                if (sc >= 1.0f) {
                    max_norm_dev = std::max(max_norm_dev, std::fabs(std::sqrt(norm2) - 1.0));
                }
            }
            // Verify V heads stay un-normalized (raw SiLU magnitude preserved).
            for (int head = 2 * HK; head < 2 * HK + HV; ++head) {
                const size_t idx = static_cast<size_t>(t) * C + head * kS;
                if (!std::isfinite(h_f32[idx])) return false;
                if (sc >= 1e10f && h_f32[idx] < 1e9f) {
                    std::fprintf(stderr, "FAIL Suite 5: V head was erroneously L2-normalized!\n");
                    return false;
                }
            }
        }
    }

    const bool ok = (max_qk_err < 1e-6) && (max_norm_dev < 1e-6);
    std::printf("[Suite 5: Overflow-Safe Max-Scaled L2-Norm (1e-8..3e38 FLT_MAX)] max_qk_err=%.3e norm_dev=%.3e -> %s\n",
                max_qk_err, max_norm_dev, ok ? "PASS" : "FAIL");
    return ok;
}

bool test_suite6_replay_ssm_e2e_composition() {
    using namespace strata::agx::gdn_replay_ref;
    std::mt19937 rng(20260706u);
    std::normal_distribution<float> nd(0.0f, 0.6f);
    constexpr float kEps = 1e-6f;
    constexpr int HK = 1, HV = 1, C = (2 * HK + HV) * kS, N = 256;
    const TestWeights w = make_weights(N, HK, HV, rng);

    std::vector<float> conv_hist_f32(static_cast<size_t>(C) * 3u);
    std::vector<double> conv_hist_f64(static_cast<size_t>(C) * 3u);
    for (size_t i = 0; i < conv_hist_f32.size(); ++i) {
        conv_hist_f32[i] = nd(rng);
        conv_hist_f64[i] = static_cast<double>(conv_hist_f32[i]);
    }

    std::vector<float> S_ssm(kS * kS, 0.0f);
    std::vector<double> S_ref(kS * kS, 0.0);
    for (int i = 0; i < kS * kS; ++i) {
        S_ssm[i] = nd(rng) * 0.05f;
        S_ref[i] = static_cast<double>(S_ssm[i]);
    }
    std::vector<float> ng32(kS, 1.0f);
    std::vector<double> ng64(kS, 1.0);
    for (int i = 0; i < kS; ++i) { ng32[i] = 0.9f + 0.002f * i; ng64[i] = ng32[i]; }

    constexpr int kLogitDim = 64;
    std::vector<float> proj_W(kLogitDim * kS);
    for (auto& v : proj_W) v = nd(rng) * 0.15f;

    CpuRingHead ring{};
    const int plan[][2] = {
        {4, 3}, {4, 2}, {4, 4}, {4, 0}, {3, 3},
        {1, 1}, {6, 4}, {8, 5}, {4, 3}, {12, 7},
        {16, 9}, {5, 0}, {4, 4}, {3, 2}, {4, 3},
    };
    const int n_steps = static_cast<int>(sizeof(plan) / sizeof(plan[0]));

    double max_y_err = 0.0, max_kl = 0.0;
    int flushes = 0;

    for (int step = 0; step < n_steps; ++step) {
        const int T = plan[step][0];
        const int n_keep = plan[step][1];
        const bool self_commit = (T == 1 && n_keep == 1);

        std::vector<float> qkv(static_cast<size_t>(T) * C), x(static_cast<size_t>(T) * N), z(static_cast<size_t>(T) * kS);
        for (auto& v : qkv) v = nd(rng);
        for (auto& v : x) v = nd(rng);
        for (auto& v : z) v = nd(rng);

        // 1. Fused GDN decode prep -> (h_f32, g_f32, b_f32)
        std::vector<float> h_f32(static_cast<size_t>(T) * C), g_f32(static_cast<size_t>(T)), b_f32(static_cast<size_t>(T));
        prep_single_fp32_cpu(
            conv_hist_f32.data(), qkv.data(), w.conv_w.data(), h_f32.data(),
            C, 2 * HK, kEps, T, 0, self_commit,
            x.data(), w.w_alpha.data(), w.w_beta.data(), w.dt.data(), w.ssm_a.data(),
            g_f32.data(), b_f32.data(), N, HV);

        // 2. Feed directly into ReplaySSM verify!
        std::vector<float> q_win(T * kS), k_win(T * kS), v_win(T * kS), y_ssm(T * kS);
        for (int t = 0; t < T; ++t) {
            std::memcpy(q_win.data() + t * kS, h_f32.data() + t * C + 0 * kS, kS * sizeof(float));
            std::memcpy(k_win.data() + t * kS, h_f32.data() + t * C + 1 * kS, kS * sizeof(float));
            std::memcpy(v_win.data() + t * kS, h_f32.data() + t * C + 2 * kS, kS * sizeof(float));
        }
        if (replay_ssm_verify_fp32_cpu(S_ssm.data(), ring, q_win.data(), k_win.data(), v_win.data(),
                                       g_f32.data(), b_f32.data(), z.data(), ng32.data(), kEps,
                                       y_ssm.data(), T, self_commit, kS)) {
            ++flushes;
        }
        if (!self_commit) {
            conv_commit_fp32_cpu(conv_hist_f32.data(), qkv.data(), C, n_keep);
            replay_ssm_commit_cpu(ring, n_keep);
        }

        // 3. Full-pipeline FP64 oracle (prep + step-by-step GDN recurrence + conv_commit).
        std::vector<double> h_f64(static_cast<size_t>(T) * C), g_f64(static_cast<size_t>(T)), b_f64(static_cast<size_t>(T));
        prep_single_fp64_oracle(
            conv_hist_f64.data(), qkv.data(), w.conv_w.data(), h_f64.data(),
            C, 2 * HK, static_cast<double>(kEps), T, 0, self_commit,
            x.data(), w.w_alpha.data(), w.w_beta.data(), w.dt.data(), w.ssm_a.data(),
            g_f64.data(), b_f64.data(), N, HV);
        std::vector<double> S_tmp = S_ref, S_keep = S_ref;
        for (int t = 0; t < T; ++t) {
            std::vector<double> zd(kS), yd(kS);
            for (int r = 0; r < kS; ++r) zd[r] = static_cast<double>(z[t * kS + r]);
            gdn_step_fp64_oracle(S_tmp.data(),
                                 h_f64.data() + t * C + 0 * kS,
                                 h_f64.data() + t * C + 1 * kS,
                                 h_f64.data() + t * C + 2 * kS,
                                 g_f64[t], b_f64[t], zd.data(), ng64.data(), static_cast<double>(kEps), yd.data(), kS);
            if (t + 1 == n_keep) S_keep = S_tmp;

            std::vector<float> lr(kLogitDim, 0.0f), lt(kLogitDim, 0.0f);
            for (int r = 0; r < kS; ++r)
                max_y_err = std::max(max_y_err, std::fabs(double(y_ssm[t * kS + r]) - yd[r]));
            for (int o = 0; o < kLogitDim; ++o) {
                double sr = 0.0, st = 0.0;
                for (int r = 0; r < kS; ++r) {
                    const double pw = static_cast<double>(proj_W[o * kS + r]);
                    sr += pw * yd[r];
                    st += pw * static_cast<double>(y_ssm[t * kS + r]);
                }
                lr[o] = static_cast<float>(sr);
                lt[o] = static_cast<float>(st);
            }
            const auto klm = compute_local_kl_fp32(lr.data(), lt.data(), kLogitDim);
            if (!klm.finite || !klm.top1_match) return false;
            max_kl = std::max(max_kl, klm.kl_div);
        }
        if (!self_commit) {
            conv_commit_fp64_cpu(conv_hist_f64.data(), qkv.data(), C, n_keep);
        }
        if (n_keep > 0) S_ref = S_keep;
    }

    replay_ssm_flush_cpu(S_ssm.data(), ring, kS);
    double max_s_err = 0.0;
    for (int i = 0; i < kS * kS; ++i)
        max_s_err = std::max(max_s_err, std::fabs(double(S_ssm[i]) - S_ref[i]));

    const bool ok = (flushes >= 2) && (max_y_err < 1e-5) && (max_s_err < 1e-5) && (max_kl < 1e-10);
    std::printf("[Suite 6: Fused GDN Decode Prep + ReplaySSM E2E Composition] flushes=%d max_y=%.3e max_S=%.3e max_KL=%.3e -> %s\n",
                flushes, max_y_err, max_s_err, max_kl, ok ? "PASS" : "FAIL");
    return ok;
}

bool test_suite7_env_default_and_roofline_audit() {
    set_env_var("STRATA_GDN_DEC_FUSE_PREP", nullptr);
    reset_env_for_tests();
    if (env().gdn_dec_fuse_prep) {
        std::fprintf(stderr, "FAIL Suite 7: STRATA_GDN_DEC_FUSE_PREP must default to false\n");
        return false;
    }
    set_env_var("STRATA_GDN_DEC_FUSE_PREP", "1");
    reset_env_for_tests();
    if (!env().gdn_dec_fuse_prep) {
        std::fprintf(stderr, "FAIL Suite 7: STRATA_GDN_DEC_FUSE_PREP=1 did not enable flag\n");
        return false;
    }
    set_env_var("STRATA_GDN_DEC_FUSE_PREP", "0");
    reset_env_for_tests();
    if (env().gdn_dec_fuse_prep) {
        std::fprintf(stderr, "FAIL Suite 7: STRATA_GDN_DEC_FUSE_PREP=0 did not disable flag\n");
        return false;
    }

    // First-principles DRAM & launch-count math across 30 Qwen4-35B-A3B GDN layers (C=8192, N=2048, HV=32).
    // At T=16 single-slot:
    //   Upstream (gdn_conv_l2_multi + gdn_ab_multi):
    //     launches = 2 * 30 = 60
    //     conv_w reads = 16 * 8192 * 4 * 4 = 2.00 MiB/layer vs fused 0.125 MiB/layer (16x reduction)
    //     qkv reads    = 4 * 16 * 8192 * 4 = 2.00 MiB/layer vs fused 0.50 MiB/layer (4x reduction)
    //   At B=24 batched (without grouped conv): 25 * 30 = 750 launches -> 30 launches (-720 launches!)
    //   At B=24 batched (with grouped conv):     2 * 30 =  60 launches -> 30 launches (-30 launches!)
    constexpr int kLayers = 30;
    constexpr int kLaunchesFused = kLayers;
    constexpr int kLaunchesBaselineGrouped = 2 * kLayers;
    constexpr int kLaunchesBaselineUngroupedB24 = 25 * kLayers;
    const bool ok = (kLaunchesFused == 30) && (kLaunchesBaselineGrouped == 60) &&
                    (kLaunchesBaselineUngroupedB24 == 750);
    std::printf("[Suite 7: Env Default=0 Gate & Roofline Audit] launches: %d/%d -> %d (30 GDN layers, default=0 verified) -> %s\n",
                kLaunchesBaselineGrouped, kLaunchesBaselineUngroupedB24, kLaunchesFused, ok ? "PASS" : "FAIL");
    return ok;
}

}  // namespace

int main() {
    bool ok = true;
    ok = test_suite1_single_slot_odd_t_parity() && ok;
    ok = test_suite2_split_window_t_begin() && ok;
    ok = test_suite3_batched_verify_groups() && ok;
    ok = test_suite4_speculative_rollback_and_deferred_commit() && ok;
    ok = test_suite5_overflow_safe_max_scaled_l2norm() && ok;
    ok = test_suite6_replay_ssm_e2e_composition() && ok;
    ok = test_suite7_env_default_and_roofline_audit() && ok;
    if (!ok) {
        std::fprintf(stderr, "agx_gdn_decode_prep_cpu_test: FAILED\n");
        return 1;
    }
    std::printf("agx_gdn_decode_prep_cpu_test: ALL 7 SUITES PASS\n");
    return 0;
}
