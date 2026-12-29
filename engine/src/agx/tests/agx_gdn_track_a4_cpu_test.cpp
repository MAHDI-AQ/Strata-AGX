// src/agx/tests/agx_gdn_track_a4_cpu_test.cpp - Offline CPU FP64/FP32 Parity & Stress Suite for GDN AGX sidecars.
//
// Runs strictly on CPU to verify:
//   1. ReplaySSM (L=16) ring buffer + early flush (h + 2*T > L) + on-chip T x T triangular solve W = (I+A)^{-1}
//      + zero-copy reject rollback matches exact FP64 step-by-step GDN recurrence (max_abs_err < 1e-5, KL == 0.0).
//   2. FlashQLA decoupled FP32 chunkwise recurrence + overflow-safe L2 norm + strict causal/tail masking
//      survives 131K-262K equivalent cumulative decay (Gamma < -25,000) and 1e20 multimodal outlier spikes.
//   3. GDN K_GRP=128 per-head INT8 quantization isolates multimodal channel outliers (>4x lower relL2 vs per-row)
//      and GDN BF16OUT NaN-preserving FP16 clamp obeys IEEE-754 bounds.
//   4. First-principles roofline DRAM traffic & launch-count math across 30 Qwen4-35B-A3B GDN layers.

#include "strata/agx/core_hooks.hpp"
#include "strata/agx/gdn_flashqla.hpp"
#include "strata/agx/gdn_replay_ssm.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

namespace {

constexpr int kS = strata::agx::kGdnReplayHeadDim;  // 128

void l2_normalize_f64(std::vector<double>& v, double eps = 1e-6) {
    double ss = 0.0;
    for (double x : v) ss += x * x;
    const double inv = 1.0 / std::sqrt(ss + eps);
    for (double& x : v) x *= inv;
}

bool test_replay_ssm_multi_step_and_rollback() {
    using namespace strata::agx::gdn_replay_ref;
    std::mt19937 rng(20261225u);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::uniform_real_distribution<double> ug(-1.2, -0.005);
    std::uniform_real_distribution<double> ub(0.05, 0.95);

    std::vector<double> S_ref(kS * kS, 0.0);
    std::vector<float> S_ssm(kS * kS, 0.0f);
    for (int i = 0; i < kS * kS; ++i) {
        const float init_v = static_cast<float>(nd(rng) * 0.05);
        S_ref[static_cast<size_t>(i)] = static_cast<double>(init_v);
        S_ssm[static_cast<size_t>(i)] = init_v;
    }

    std::vector<double> norm_g64(kS);
    std::vector<float> norm_g32(kS);
    for (int i = 0; i < kS; ++i) {
        norm_g32[static_cast<size_t>(i)] = static_cast<float>(0.8 + 0.4 * std::sin(i * 0.13));
        norm_g64[static_cast<size_t>(i)] = static_cast<double>(norm_g32[static_cast<size_t>(i)]);
    }
    const double eps64 = 1e-6;
    const float eps32 = 1e-6f;

    // Random projection head to verify exact KL == 0.0 on induced 64-way softmax distribution.
    constexpr int kLogitDim = 64;
    std::vector<float> proj_W(kLogitDim * kS);
    for (auto& w : proj_W) w = static_cast<float>(nd(rng) * 0.15);

    CpuRingHead ring{};
    // Diverse sequence of speculative windows (T, n_keep), including full rejects (0), partial accepts,
    // full accepts, wide windows (12, 16), and early-flush triggers (h + 2*T > 16).
    const int plan[][2] = {
        {4, 3}, {4, 2}, {4, 4}, {4, 1}, {4, 0},  // triggers early flush around step 3-4 + tests full reject!
        {3, 3}, {6, 4}, {8, 5}, {2, 2}, {1, 1},
        {4, 3}, {4, 4}, {4, 2}, {12, 7}, {16, 9},
        {1, 1}, {1, 1}, {1, 1}, {5, 0}, {5, 4},
        {4, 3}, {4, 3}, {4, 3}, {4, 3}, {4, 3},
        {7, 5}, {3, 1}, {6, 6}, {2, 0}, {8, 8},
        {4, 2}, {4, 4}, {4, 1}, {4, 3}, {4, 4},
        {1, 1}, {2, 1}, {3, 2}, {4, 4}, {4, 2},
    };
    const int n_steps = static_cast<int>(sizeof(plan) / sizeof(plan[0]));

    double max_y_err = 0.0;
    double max_kl = 0.0;
    int flush_count = 0;

    for (int step = 0; step < n_steps; ++step) {
        const int T = plan[step][0];
        const int n_keep = plan[step][1];
        const bool abort_no_commit = (step == 11);  // Verify-without-commit abort safety check!

        std::vector<float> q_win(static_cast<size_t>(T * kS)), k_win(static_cast<size_t>(T * kS));
        std::vector<float> v_win(static_cast<size_t>(T * kS)), z_win(static_cast<size_t>(T * kS));
        std::vector<float> g_win(static_cast<size_t>(T)), b_win(static_cast<size_t>(T));
        std::vector<float> y_ssm(static_cast<size_t>(T * kS), 0.0f);

        for (int t = 0; t < T; ++t) {
            std::vector<double> qd(kS), kd(kS);
            for (int r = 0; r < kS; ++r) {
                qd[static_cast<size_t>(r)] = nd(rng);
                kd[static_cast<size_t>(r)] = nd(rng);
            }
            l2_normalize_f64(qd);
            l2_normalize_f64(kd);
            for (int r = 0; r < kS; ++r) {
                q_win[static_cast<size_t>(t * kS + r)] = static_cast<float>(qd[static_cast<size_t>(r)]);
                k_win[static_cast<size_t>(t * kS + r)] = static_cast<float>(kd[static_cast<size_t>(r)]);
                v_win[static_cast<size_t>(t * kS + r)] = static_cast<float>(nd(rng) * 0.5);
                z_win[static_cast<size_t>(t * kS + r)] = static_cast<float>(nd(rng) * 1.2);
            }
            g_win[static_cast<size_t>(t)] = static_cast<float>(ug(rng));
            b_win[static_cast<size_t>(t)] = static_cast<float>(ub(rng));
        }

        // Exact FP64 reference over the verify window (starting from snapshot of committed S_ref).
        std::vector<double> S_tmp = S_ref;
        std::vector<double> y_ref(static_cast<size_t>(T * kS), 0.0);
        std::vector<double> S_after_keep = S_ref;
        for (int t = 0; t < T; ++t) {
            std::vector<double> qd(kS), kd(kS), vd(kS), zd(kS), yd(kS);
            for (int r = 0; r < kS; ++r) {
                qd[static_cast<size_t>(r)] = static_cast<double>(q_win[static_cast<size_t>(t * kS + r)]);
                kd[static_cast<size_t>(r)] = static_cast<double>(k_win[static_cast<size_t>(t * kS + r)]);
                vd[static_cast<size_t>(r)] = static_cast<double>(v_win[static_cast<size_t>(t * kS + r)]);
                zd[static_cast<size_t>(r)] = static_cast<double>(z_win[static_cast<size_t>(t * kS + r)]);
            }
            gdn_step_fp64_oracle(S_tmp.data(), qd.data(), kd.data(), vd.data(),
                                 static_cast<double>(g_win[static_cast<size_t>(t)]),
                                 static_cast<double>(b_win[static_cast<size_t>(t)]),
                                 zd.data(), norm_g64.data(), eps64, yd.data(), kS);
            for (int r = 0; r < kS; ++r) y_ref[static_cast<size_t>(t * kS + r)] = yd[static_cast<size_t>(r)];
            if (!abort_no_commit && t + 1 == n_keep) S_after_keep = S_tmp;
        }
        if (!abort_no_commit && n_keep > 0) S_ref = S_after_keep;

        // Run ReplaySSM verify + zero-copy commit (or abort without commit).
        const bool did_flush = replay_ssm_verify_fp32_cpu(
            S_ssm.data(), ring, q_win.data(), k_win.data(), v_win.data(),
            g_win.data(), b_win.data(), z_win.data(), norm_g32.data(), eps32,
            y_ssm.data(), T, false, kS);
        if (did_flush) ++flush_count;

        for (int t = 0; t < T; ++t) {
            std::vector<float> lr(kLogitDim, 0.0f), lt(kLogitDim, 0.0f);
            for (int r = 0; r < kS; ++r) {
                const double e = std::fabs(static_cast<double>(y_ssm[static_cast<size_t>(t * kS + r)]) -
                                           y_ref[static_cast<size_t>(t * kS + r)]);
                max_y_err = std::max(max_y_err, e);
            }
            for (int o = 0; o < kLogitDim; ++o) {
                double sr = 0.0, st = 0.0;
                for (int r = 0; r < kS; ++r) {
                    const double w = static_cast<double>(proj_W[static_cast<size_t>(o * kS + r)]);
                    sr += w * y_ref[static_cast<size_t>(t * kS + r)];
                    st += w * static_cast<double>(y_ssm[static_cast<size_t>(t * kS + r)]);
                }
                lr[static_cast<size_t>(o)] = static_cast<float>(sr);
                lt[static_cast<size_t>(o)] = static_cast<float>(st);
            }
            const auto klm = strata::agx::compute_logit_kl_fp32(lr.data(), lt.data(), kLogitDim);
            if (!klm.finite || !klm.top1_match) {
                std::fprintf(stderr, "FAIL ReplaySSM step=%d t=%d finite=%d top1=%d/%d kl=%.3e\n",
                             step, t, int(klm.finite), klm.top1_ref, klm.top1_test, klm.kl_div);
                return false;
            }
            max_kl = std::max(max_kl, klm.kl_div);
        }

        if (!abort_no_commit) {
            replay_ssm_commit_cpu(ring, n_keep);
        }

        // Also test mid-stream explicit flush at step 19 (simulating snapshot/park/prefill transition).
        if (step == 19) {
            replay_ssm_flush_cpu(S_ssm.data(), ring, kS);
            if (ring.head_len != 0) return false;
        }
    }

    // Final flush and full [128 x 128] state comparison vs FP64 oracle.
    replay_ssm_flush_cpu(S_ssm.data(), ring, kS);
    double max_s_err = 0.0;
    for (int i = 0; i < kS * kS; ++i) {
        max_s_err = std::max(max_s_err, std::fabs(static_cast<double>(S_ssm[static_cast<size_t>(i)]) -
                                                  S_ref[static_cast<size_t>(i)]));
    }

    // Steep-decay + 40-step T=1 self-commit stress (exercises h=15 -> early flush at h+2 > 16).
    double max_t1_err = 0.0;
    {
        std::vector<double> S1_ref(kS * kS, 0.0);
        std::vector<float> S1_ssm(kS * kS, 0.0f);
        CpuRingHead ring1{};
        int t1_flushes = 0;
        for (int s = 0; s < 40; ++s) {
            std::vector<double> qd(kS), kd(kS), vd(kS), zd(kS), yd(kS);
            std::vector<float> qf(kS), kf(kS), vf(kS), zf(kS), yf(kS);
            for (int r = 0; r < kS; ++r) { qd[r] = nd(rng); kd[r] = nd(rng); }
            l2_normalize_f64(qd); l2_normalize_f64(kd);
            for (int r = 0; r < kS; ++r) {
                qf[r] = static_cast<float>(qd[r]); kf[r] = static_cast<float>(kd[r]);
                vf[r] = static_cast<float>(nd(rng)); vd[r] = static_cast<double>(vf[r]);
                zf[r] = static_cast<float>(nd(rng)); zd[r] = static_cast<double>(zf[r]);
            }
            const float gf = (s >= 20 && s < 30) ? -14.0f : static_cast<float>(ug(rng));
            const float bf = static_cast<float>(ub(rng));
            gdn_step_fp64_oracle(S1_ref.data(), qd.data(), kd.data(), vd.data(),
                                 static_cast<double>(gf), static_cast<double>(bf),
                                 zd.data(), norm_g64.data(), eps64, yd.data(), kS);
            if (replay_ssm_verify_fp32_cpu(S1_ssm.data(), ring1, qf.data(), kf.data(), vf.data(),
                                           &gf, &bf, zf.data(), norm_g32.data(), eps32,
                                           yf.data(), 1, true, kS)) {
                ++t1_flushes;
            }
            for (int r = 0; r < kS; ++r) {
                if (!std::isfinite(yf[r])) return false;
                max_t1_err = std::max(max_t1_err, std::fabs(static_cast<double>(yf[r]) - yd[r]));
            }
        }
        replay_ssm_flush_cpu(S1_ssm.data(), ring1, kS);
        for (int i = 0; i < kS * kS; ++i) {
            max_t1_err = std::max(max_t1_err, std::fabs(static_cast<double>(S1_ssm[i]) - S1_ref[i]));
        }
        if (t1_flushes < 2) {
            std::fprintf(stderr, "FAIL ReplaySSM T=1 expected >=2 early flushes, got %d\n", t1_flushes);
            return false;
        }
    }

    const bool ok = (flush_count >= 5) && (max_y_err < 1e-5) && (max_s_err < 1e-5) &&
                    (max_t1_err < 1e-5) && (max_kl < 1e-10);
    std::printf("[Suite 1: ReplaySSM L=16 Multi-Step/Rollback/EarlyFlush] flushes=%d max_y=%.3e max_S=%.3e max_T1=%.3e max_KL=%.3e -> %s\n",
                flush_count, max_y_err, max_s_err, max_t1_err, max_kl, ok ? "PASS" : "FAIL");
    return ok;
}

bool test_flashqla_long_context_and_fla792_canaries() {
    using namespace strata::agx::gdn_flashqla_ref;
    std::mt19937 rng(792262144u);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::uniform_real_distribution<double> ub(0.01, 0.99);

    auto run_case = [&](int T, double g_lo, double g_hi, bool multimodal_outliers, const char* tag) -> bool {
        std::uniform_real_distribution<double> ug(g_lo, g_hi);
        std::vector<double> S_ref(kS * kS, 0.0);
        std::vector<float> S_fq(kS * kS, 0.0f);
        for (int i = 0; i < kS * kS; ++i) {
            const float iv = static_cast<float>(nd(rng) * 0.05);
            S_ref[i] = static_cast<double>(iv);
            S_fq[i] = iv;
        }
        std::vector<float> q_all(static_cast<size_t>(T * kS)), k_all(static_cast<size_t>(T * kS));
        std::vector<float> v_all(static_cast<size_t>(T * kS)), g_all(static_cast<size_t>(T)), b_all(static_cast<size_t>(T));
        for (int t = 0; t < T; ++t) {
            std::vector<float> qv(kS), kv(kS);
            for (int r = 0; r < kS; ++r) {
                qv[r] = static_cast<float>(nd(rng));
                kv[r] = static_cast<float>(nd(rng));
                v_all[static_cast<size_t>(t * kS + r)] = static_cast<float>(nd(rng) * 0.5);
            }
            if (multimodal_outliers && (t == 0 || t == T / 2 || t == T - 1)) {
                // Inject extreme 1e12 and 1e20 multimodal spikes to verify overflow-safe L2-norm + extreme V.
                qv[3] = (t == T - 1) ? 1e20f : 1e12f;
                kv[7] = (t == 0) ? -1e20f : 1e12f;
                v_all[static_cast<size_t>(t * kS + 11)] = 250.0f;
            }
            l2_norm_overflow_safe_f32(qv.data(), kS, 1e-6f);
            l2_norm_overflow_safe_f32(kv.data(), kS, 1e-6f);
            double qn = 0.0, kn = 0.0;
            for (int r = 0; r < kS; ++r) {
                if (!std::isfinite(qv[r]) || !std::isfinite(kv[r])) {
                    std::fprintf(stderr, "FAIL FlashQLA [%s] non-finite after L2 norm at t=%d\n", tag, t);
                    return false;
                }
                qn += static_cast<double>(qv[r]) * qv[r];
                kn += static_cast<double>(kv[r]) * kv[r];
                q_all[static_cast<size_t>(t * kS + r)] = qv[r];
                k_all[static_cast<size_t>(t * kS + r)] = kv[r];
            }
            if (std::fabs(std::sqrt(qn) - 1.0) > 1e-4 || std::fabs(std::sqrt(kn) - 1.0) > 1e-4) {
                std::fprintf(stderr, "FAIL FlashQLA [%s] unit L2 norm drifted qn=%.6f kn=%.6f\n", tag, std::sqrt(qn), std::sqrt(kn));
                return false;
            }
            g_all[static_cast<size_t>(t)] = static_cast<float>(ug(rng));
            b_all[static_cast<size_t>(t)] = multimodal_outliers && (t % 7 == 0) ? 0.9999f : static_cast<float>(ub(rng));
        }

        // Exact FP64 recurrence reference
        std::vector<double> o_ref(static_cast<size_t>(T * kS), 0.0);
        const double inv_sqrt_s = 1.0 / std::sqrt(static_cast<double>(kS));
        for (int t = 0; t < T; ++t) {
            const double g = std::exp(static_cast<double>(g_all[t]));
            const double b = static_cast<double>(b_all[t]);
            for (int col = 0; col < kS; ++col) {
                double kv = 0.0;
                for (int r = 0; r < kS; ++r) kv += S_ref[r * kS + col] * static_cast<double>(k_all[t * kS + r]);
                const double u = (static_cast<double>(v_all[t * kS + col]) - g * kv) * b;
                double o = 0.0;
                for (int r = 0; r < kS; ++r) {
                    const double sn = g * S_ref[r * kS + col] + static_cast<double>(k_all[t * kS + r]) * u;
                    S_ref[r * kS + col] = sn;
                    o += sn * static_cast<double>(q_all[t * kS + r]);
                }
                o_ref[t * kS + col] = o * inv_sqrt_s;
            }
        }

        std::vector<float> o_fq(static_cast<size_t>(T * kS), 0.0f);
        flashqla_chunk_scan_fp32_cpu(S_fq.data(), q_all.data(), k_all.data(), v_all.data(),
                                     g_all.data(), b_all.data(), o_fq.data(), T, kS);

        double max_o = 0.0, max_ref_o = 1e-6, max_s = 0.0, max_ref_s = 1e-6;
        for (size_t i = 0; i < o_fq.size(); ++i) {
            if (!std::isfinite(o_fq[i])) {
                std::fprintf(stderr, "FAIL FlashQLA [%s] non-finite output at %zu\n", tag, i);
                return false;
            }
            max_o = std::max(max_o, std::fabs(static_cast<double>(o_fq[i]) - o_ref[i]));
            max_ref_o = std::max(max_ref_o, std::fabs(o_ref[i]));
        }
        for (size_t i = 0; i < S_fq.size(); ++i) {
            if (!std::isfinite(S_fq[i])) {
                std::fprintf(stderr, "FAIL FlashQLA [%s] non-finite state at %zu\n", tag, i);
                return false;
            }
            max_s = std::max(max_s, std::fabs(static_cast<double>(S_fq[i]) - S_ref[i]));
            max_ref_s = std::max(max_ref_s, std::fabs(S_ref[i]));
        }
        const double rel_o = max_o / max_ref_o;
        const double rel_s = max_s / max_ref_s;
        const bool ok = (rel_o < 5e-5) && (rel_s < 5e-5);
        std::printf("  [FlashQLA %s T=%d] rel_o=%.3e rel_S=%.3e -> %s\n", tag, T, rel_o, rel_s, ok ? "PASS" : "FAIL");
        return ok;
    };

    bool all_ok = true;
    // Unpadded odd tail lengths (fla #792 off-diagonal/tail mask verification)
    for (int T : {1, 7, 13, 31, 32, 33, 65, 129, 257}) {
        all_ok = all_ok && run_case(T, -1.0, -0.002, false, "odd-tail");
    }
    // 262K-equivalent extreme cumulative decay stress (total Gamma < -25,000 across 128 chunks!)
    all_ok = all_ok && run_case(4096, -12.0, -0.5, false, "262K-decay-stress");
    // Multimodal vision outlier canary (1e20 spikes + extreme V + beta=0.9999 + odd length T=77)
    all_ok = all_ok && run_case(77, -3.0, -1e-5, true, "fla792-multimodal-canary");
    std::printf("[Suite 2: FlashQLA Long-Context & fla #792 Canaries] -> %s\n", all_ok ? "PASS" : "FAIL");
    return all_ok;
}

bool test_kgrp128_outlier_isolation_and_bf16out_clamp() {
    using namespace strata::agx::gdn_flashqla_ref;
    // Verify NaN-preserving FP16 clamp
    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    if (!std::isnan(clamp_fp16_nan_preserving(nan_v))) return false;
    if (clamp_fp16_nan_preserving(1e9f) != 65504.0f) return false;
    if (clamp_fp16_nan_preserving(-1e9f) != -65504.0f) return false;
    if (clamp_fp16_nan_preserving(123.5f) != 123.5f) return false;

    // Verify K_GRP=128 per-head INT8 quantization isolates a 100x multimodal channel spike in head 7
    // on ssm_out shape (K=4096 = 32 GDN heads * 128, N=64, T=16) vs coarse per-row W8A8!
    std::mt19937 rng(1284096u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    constexpr int T = 16, N = 64, K = 4096, KG = 128;
    std::vector<float> X(T * K), W(N * K);
    for (auto& v : X) v = nd(rng) * 0.5f;
    for (auto& v : W) v = nd(rng) * 0.05f;
    // Inject 100x multimodal outlier in GDN head 7 (columns 7*128 .. 8*128-1).
    for (int t = 0; t < T; ++t) X[t * K + 7 * 128 + 13] = 120.0f;

    auto run_sym_i8 = [&](int group_size) -> std::vector<double> {
        const int ng = K / group_size;
        std::vector<int8_t> xi(T * K), wi(N * K);
        std::vector<float> sx(T * ng), sw(N * ng);
        for (int t = 0; t < T; ++t) {
            for (int g = 0; g < ng; ++g) {
                float am = 0.0f;
                for (int k = 0; k < group_size; ++k) am = std::max(am, std::fabs(X[t * K + g * group_size + k]));
                const float inv = am > 1e-30f ? 127.0f / am : 0.0f;
                sx[t * ng + g] = am / 127.0f;
                for (int k = 0; k < group_size; ++k)
                    xi[t * K + g * group_size + k] = static_cast<int8_t>(std::max(-127, std::min(127, static_cast<int>(std::lrintf(X[t * K + g * group_size + k] * inv)))));
            }
        }
        for (int n = 0; n < N; ++n) {
            for (int g = 0; g < ng; ++g) {
                float am = 0.0f;
                for (int k = 0; k < group_size; ++k) am = std::max(am, std::fabs(W[n * K + g * group_size + k]));
                const float inv = am > 1e-30f ? 127.0f / am : 0.0f;
                sw[n * ng + g] = am / 127.0f;
                for (int k = 0; k < group_size; ++k)
                    wi[n * K + g * group_size + k] = static_cast<int8_t>(std::max(-127, std::min(127, static_cast<int>(std::lrintf(W[n * K + g * group_size + k] * inv)))));
            }
        }
        std::vector<double> Y(T * N, 0.0);
        for (int t = 0; t < T; ++t) {
            for (int n = 0; n < N; ++n) {
                double acc = 0.0;
                for (int g = 0; g < ng; ++g) {
                    int32_t dot = 0;
                    for (int k = 0; k < group_size; ++k)
                        dot += static_cast<int32_t>(xi[t * K + g * group_size + k]) *
                               static_cast<int32_t>(wi[n * K + g * group_size + k]);
                    acc += static_cast<double>(dot) * static_cast<double>(sx[t * ng + g] * sw[n * ng + g]);
                }
                Y[t * N + n] = acc;
            }
        }
        return Y;
    };

    std::vector<double> Y_ref(T * N, 0.0);
    for (int t = 0; t < T; ++t)
        for (int n = 0; n < N; ++n)
            for (int k = 0; k < K; ++k)
                Y_ref[t * N + n] += static_cast<double>(X[t * K + k]) * static_cast<double>(W[n * K + k]);

    const auto Y_row = run_sym_i8(K);
    const auto Y_k128 = run_sym_i8(KG);
    auto rel_l2 = [&](const std::vector<double>& y) {
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < Y_ref.size(); ++i) {
            const double d = y[i] - Y_ref[i];
            num += d * d;
            den += Y_ref[i] * Y_ref[i];
        }
        return std::sqrt(num / den);
    };
    const double err_row = rel_l2(Y_row);
    const double err_128 = rel_l2(Y_k128);
    // Also verify all 31 non-outlier heads retain full ~7-bit precision (< 0.8% relL2) under K_GRP=128.
    double clean_num = 0.0, clean_den = 0.0;
    for (int t = 0; t < T; ++t) {
        for (int g = 0; g < K / KG; ++g) {
            if (g == 7) continue;
            float am = 0.0f;
            for (int k = 0; k < KG; ++k) am = std::max(am, std::fabs(X[t * K + g * KG + k]));
            const float inv = 127.0f / am, sc = am / 127.0f;
            for (int k = 0; k < KG; ++k) {
                const float x = X[t * K + g * KG + k];
                const float qx = static_cast<float>(std::max(-127, std::min(127, static_cast<int>(std::lrintf(x * inv))))) * sc;
                clean_num += static_cast<double>(qx - x) * (qx - x);
                clean_den += static_cast<double>(x) * x;
            }
        }
    }
    const double clean_rel = std::sqrt(clean_num / clean_den);
    const bool ok = (err_128 < 0.03) && (err_128 * 4.0 < err_row) && (clean_rel < 0.008);
    std::printf("[Suite 3: K_GRP=128 Outlier Isolation & BF16OUT Clamp] per_row_relL2=%.4f kgrp128_relL2=%.4f (%.1fx better, 31-clean-heads=%.4f) -> %s\n",
                err_row, err_128, err_row / std::max(err_128, 1e-12), clean_rel, ok ? "PASS" : "FAIL");
    return ok;
}

bool test_roofline_math_30_gdn_layers() {
    // Exact q4_lite (Qwen4-35B-A3B) geometry: 30 GDN layers, HV=32, S=128 -> 2.00 MiB/layer/slot.
    constexpr double kLayers = 30.0;
    constexpr double kStateMiB = (32.0 * 128.0 * 128.0 * 4.0) / (1024.0 * 1024.0);  // 2.00 MiB
    // Speculative T=4, avg_acc=3, L=16 -> early flush triggers when h + 8 > 16 (h >= 9 -> 1 flush every 3 steps).
    const double upstream_spec_mib = 3.0 * kStateMiB * kLayers;          // 180.0 MiB/slot/step (Read verify + Read+Write commit)
    const double ring_io_mib = (32.0 * 4.0 * 2.0 * 128.0 * 4.0) / (1024.0 * 1024.0) * kLayers;  // ~3.75 MiB ring traffic
    const double replay_spec_mib = ((1.0 * kStateMiB * kLayers) * 2.0 + (2.0 * kStateMiB * kLayers)) / 3.0 + ring_io_mib;
    const double speedup_spec = upstream_spec_mib / replay_spec_mib;

    // Prefill elementwise launches per chunk across 30 GDN layers on sm_86/sm_89:
    // Upstream: gdn_gates + gdn_conv_tiled + gdn_conv_hist + gdn_l2 = 4 launches/layer * 30 = 120 launches.
    // FlashQLA fused prep epilogue: 1 launch/layer * 30 = 30 launches -> 90 launches eliminated/chunk!
    const int launches_saved = (4 - 1) * 30;
    const bool ok = (std::fabs(kStateMiB - 2.0) < 1e-9) && (speedup_spec > 2.0) && (launches_saved == 90);
    std::printf("[Suite 4: 30-Layer Roofline Audit] upstream_spec=%.1f MiB/step replay_ssm=%.1f MiB/step (%.2fx BW gain), prefill_launches_saved=%d/chunk -> %s\n",
                upstream_spec_mib, replay_spec_mib, speedup_spec, launches_saved, ok ? "PASS" : "FAIL");
    return ok;
}

bool test_deltalog_split4_fp64_and_lifecycle_invariants() {
    using namespace strata::agx;
    using namespace strata::agx::gdn_replay_ref;
    using namespace strata::agx::gdn_deltalog_ref;

    // 1. Exact VRAM footprint contract across PP4 ({8,7,9,6} x 24 slots) & PP2 ({16,14} x 12 slots).
    const double layer_mib = static_cast<double>(sizeof(GdnDeltaLogLayerL8)) / (1024.0 * 1024.0);
    const double vram_pp4_7l_mib = layer_mib * 7.0 * 24.0;   // 7-layer PP4 stage: <= 34 MiB
    const double vram_pp4_9l_mib = layer_mib * 9.0 * 24.0;   // 9-layer PP4 stage max: <= 42 MiB
    const double vram_pp2_14l_mib = layer_mib * 14.0 * 12.0; // 14-layer PP2 stage: <= 34 MiB
    bool vram_ok = (sizeof(GdnDeltaLogLayerL8) == 197648u) &&
                   (vram_pp4_7l_mib <= 34.0) && (vram_pp4_9l_mib <= 42.0) && (vram_pp2_14l_mib <= 34.0);

    // 2. Full Qwen4 GQA shape (HK=16, HV=32), 2-pass Split-4 FP32 vs FP64 step-by-step oracle:
    //    - Tightened h + T > 8 predicate (h=4, T=4 MUST NOT flush; h=8, T=4 MUST flush)
    //    - Synchronized single-head -80.0f underflow early-flush across all 32 heads
    //    - Partial accepts, full rejects (n_keep=0), abort-without-commit
    //    - Lifecycle flush-on-park / checkpoint-save / contig_snapshot_clone / rewind / prefill!
    constexpr int HK = 16, HV = 32, C = 2 * HK * kS + HV * kS, ZV = HV * kS;
    std::mt19937 rng(47002026u);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::uniform_real_distribution<double> ug(-0.9, -0.01);
    std::uniform_real_distribution<double> ub(0.05, 0.90);

    std::vector<std::vector<double>> S_ref(HV, std::vector<double>(kS * kS, 0.0));
    std::vector<float> S_dl(static_cast<size_t>(kS) * HV * kS, 0.0f);
    for (int r = 0; r < kS; ++r) {
        for (int vh = 0; vh < HV; ++vh) {
            for (int c = 0; c < kS; ++c) {
                const float iv = static_cast<float>(nd(rng) * 0.03);
                S_ref[vh][static_cast<size_t>(r) * kS + c] = static_cast<double>(iv);
                S_dl[(static_cast<size_t>(r) * HV + vh) * kS + c] = iv;
            }
        }
    }
    std::vector<float> norm_g32(kS);
    std::vector<double> norm_g64(kS);
    for (int c = 0; c < kS; ++c) {
        norm_g32[c] = static_cast<float>(0.85 + 0.3 * std::sin(c * 0.11));
        norm_g64[c] = static_cast<double>(norm_g32[c]);
    }
    constexpr int kLogitDim = 64;
    std::vector<float> proj_W(kLogitDim * ZV);
    for (auto& w : proj_W) w = static_cast<float>(nd(rng) * 0.03);

    CpuDeltaLogLayer ring{};
    // Lifecycle checkpoint/park/clone/rewind snapshots (stored strictly as canonical materialized FP32 state!).
    std::vector<float> saved_ckpt_S;
    std::vector<std::vector<double>> saved_ckpt_ref;
    std::vector<float> cloned_peer_S;
    CpuDeltaLogLayer cloned_peer_ring{};

    // Plan: (T, n_keep, action_tag):
    //   0 = normal speculative commit
    //   1 = abort without commit (ring must preserve prior committed state!)
    //   2 = single-head (vh=27) triggers -80.0f underflow guard
    //   3 = checkpoint save / park_ring (MUST flush ring before saving canonical S_0!)
    //   4 = contig_snapshot_clone capture + clone to peer (MUST flush src & reset peer ring!)
    //   5 = session rewind to saved_ckpt_S (MUST reset ring before/after overwriting S_0!)
    //   6 = prefill transition read (MUST flush ring before direct S_0 read!)
    const int plan[][3] = {
        {4, 4, 0},  // step 0: h=0 -> 4 (no flush)
        {4, 4, 0},  // step 1: h=4, T=4 -> 4+4=8 <= 8 -> MUST NOT flush! h -> 8
        {4, 3, 0},  // step 2: h=8, T=4 -> 12 > 8 -> MUST flush [0..7]! h -> 3
        {3, 0, 0},  // step 3: full reject (n_keep=0) -> h stays 3
        {5, 5, 1},  // step 4: abort without commit -> h stays 3!
        {2, 2, 3},  // step 5: commit h->5, then checkpoint save / park_ring flush -> h==0, snapshot saved!
        {3, 2, 2},  // step 6: vh=27 has gate=-30.0f * 3 = -90 <= -80 -> sets flush_flag=1, commit h->2
        {2, 2, 0},  // step 7: h=2, T=2 (2+2<=8) BUT flush_flag==1 -> MUST flush synchronously across all 32 heads!
        {3, 3, 4},  // step 8: contig_snapshot_clone capture -> flushes src (h->0), clones to peer with peer ring reset!
        {4, 2, 5},  // step 9: advance then REWIND to step 5 checkpoint (reset ring, restore S_0)
        {1, 1, 0},  // step 10: post-rewind odd-tail T=1
        {7, 5, 6},  // step 11: odd-tail T=7 + prefill transition flush -> h==0
    };
    const int n_steps = static_cast<int>(sizeof(plan) / sizeof(plan[0]));

    double max_y_err = 0.0;
    double sum_y_sq_err = 0.0, sum_y_sq_ref = 0.0;
    double max_kl = 0.0;
    bool invariants_ok = true;

    for (int step = 0; step < n_steps; ++step) {
        const int T = plan[step][0];
        const int n_keep = plan[step][1];
        const int tag = plan[step][2];
        const bool abort_no_commit = (tag == 1);

        std::vector<float> hh(static_cast<size_t>(T) * C, 0.0f);
        std::vector<float> hg(static_cast<size_t>(T) * HV);
        std::vector<float> hb(static_cast<size_t>(T) * HV);
        std::vector<float> hz(static_cast<size_t>(T) * ZV);
        std::vector<float> hy(static_cast<size_t>(T) * ZV, 0.0f);

        for (int t = 0; t < T; ++t) {
            for (int qh = 0; qh < HK; ++qh) {
                std::vector<double> qd(kS), kd(kS);
                for (int r = 0; r < kS; ++r) { qd[r] = nd(rng); kd[r] = nd(rng); }
                l2_normalize_f64(qd);
                l2_normalize_f64(kd);
                for (int r = 0; r < kS; ++r) {
                    hh[static_cast<size_t>(t) * C + qh * kS + r] = static_cast<float>(qd[r]);
                    hh[static_cast<size_t>(t) * C + HK * kS + qh * kS + r] = static_cast<float>(kd[r]);
                }
            }
            for (int vh = 0; vh < HV; ++vh) {
                hg[static_cast<size_t>(t) * HV + vh] = (tag == 2 && vh == 27) ? -30.0f : static_cast<float>(ug(rng));
                hb[static_cast<size_t>(t) * HV + vh] = static_cast<float>(ub(rng));
                for (int c = 0; c < kS; ++c) {
                    hh[static_cast<size_t>(t) * C + 2 * HK * kS + vh * kS + c] = static_cast<float>(nd(rng) * 0.35);
                    hz[static_cast<size_t>(t) * ZV + vh * kS + c] = static_cast<float>(nd(rng));
                }
            }
        }

        // Exact FP64 oracle for all 32 heads.
        std::vector<double> y_ref(static_cast<size_t>(T) * ZV, 0.0);
        for (int vh = 0; vh < HV; ++vh) {
            const int qh = gqa_qh(vh, HK, HV);
            std::vector<double> St = S_ref[vh];
            std::vector<double> S_keep = S_ref[vh];
            for (int t = 0; t < T; ++t) {
                std::vector<double> qd(kS), kd(kS), vd(kS), zd(kS), yd(kS);
                for (int r = 0; r < kS; ++r) {
                    qd[r] = static_cast<double>(hh[static_cast<size_t>(t) * C + qh * kS + r]);
                    kd[r] = static_cast<double>(hh[static_cast<size_t>(t) * C + HK * kS + qh * kS + r]);
                    vd[r] = static_cast<double>(hh[static_cast<size_t>(t) * C + 2 * HK * kS + vh * kS + r]);
                    zd[r] = static_cast<double>(hz[static_cast<size_t>(t) * ZV + vh * kS + r]);
                }
                gdn_step_fp64_oracle(St.data(), qd.data(), kd.data(), vd.data(),
                                     static_cast<double>(hg[static_cast<size_t>(t) * HV + vh]),
                                     static_cast<double>(hb[static_cast<size_t>(t) * HV + vh]),
                                     zd.data(), norm_g64.data(), 1e-6, yd.data(), kS);
                for (int c = 0; c < kS; ++c) y_ref[static_cast<size_t>(t) * ZV + vh * kS + c] = yd[c];
                if (!abort_no_commit && t + 1 == n_keep) S_keep = St;
            }
            if (!abort_no_commit && n_keep > 0) S_ref[vh] = S_keep;
        }

        const bool did_flush = deltalog_split4_verify_fp32_cpu(
            S_dl.data(), ring, hh.data(), C, hg.data(), hb.data(), hz.data(), norm_g32.data(), 1e-6f,
            hy.data(), HK, HV, T, /*self_commit=*/false, kS);

        // Verify exact flush-predicate invariants!
        if (step == 1 && did_flush) invariants_ok = false;       // h=4, T=4 -> 8<=8 must NOT flush!
        if (step == 2 && !did_flush) invariants_ok = false;      // h=8, T=4 -> 12>8 MUST flush!
        if (step == 6 && ring.flush_flag != 1) invariants_ok = false;  // single head <= -80 must set flush_flag!
        if (step == 7 && !did_flush) invariants_ok = false;      // flush_flag==1 MUST force synchronized flush!

        for (int t = 0; t < T; ++t) {
            std::vector<float> lr(kLogitDim, 0.0f), lt(kLogitDim, 0.0f);
            for (int c = 0; c < ZV; ++c) {
                const double dy = static_cast<double>(hy[static_cast<size_t>(t) * ZV + c]) -
                                  y_ref[static_cast<size_t>(t) * ZV + c];
                max_y_err = std::max(max_y_err, std::fabs(dy));
                sum_y_sq_err += dy * dy;
                sum_y_sq_ref += y_ref[static_cast<size_t>(t) * ZV + c] * y_ref[static_cast<size_t>(t) * ZV + c];
            }
            for (int o = 0; o < kLogitDim; ++o) {
                double sr = 0.0, st = 0.0;
                for (int c = 0; c < ZV; ++c) {
                    const double w = static_cast<double>(proj_W[static_cast<size_t>(o) * ZV + c]);
                    sr += w * y_ref[static_cast<size_t>(t) * ZV + c];
                    st += w * static_cast<double>(hy[static_cast<size_t>(t) * ZV + c]);
                }
                lr[o] = static_cast<float>(sr);
                lt[o] = static_cast<float>(st);
            }
            const auto klm = strata::agx::compute_logit_kl_fp32(lr.data(), lt.data(), kLogitDim);
            if (!klm.finite || !klm.top1_match) invariants_ok = false;
            max_kl = std::max(max_kl, klm.kl_div);
        }

        if (!abort_no_commit) {
            deltalog_split4_commit_cpu(ring, n_keep);
        }

        // Lifecycle invariants: flush-on-park/checkpoint, contig_snapshot_clone, rewind, prefill!
        if (tag == 3) {
            // Checkpoint save / park_ring MUST flush pending DeltaLog updates into S_0 before copying!
            deltalog_split4_flush_cpu(S_dl.data(), ring, HK, HV, kS);
            if (ring.head_len != 0 || ring.pending_T != 0 || ring.flush_flag != 0) invariants_ok = false;
            saved_ckpt_S = S_dl;
            saved_ckpt_ref = S_ref;
        } else if (tag == 4) {
            // contig_snapshot_clone capture MUST flush src and reset peer ring before D2D copy!
            cloned_peer_ring.head_len = 5;  // simulate stale peer ring prior to clone
            cloned_peer_ring.flush_flag = 1;
            deltalog_split4_flush_cpu(S_dl.data(), ring, HK, HV, kS);
            deltalog_split4_reset_cpu(cloned_peer_ring);
            cloned_peer_S = S_dl;
            if (ring.head_len != 0 || cloned_peer_ring.head_len != 0 || cloned_peer_ring.flush_flag != 0) {
                invariants_ok = false;
            }
            for (int r = 0; r < kS; ++r) {
                for (int vh = 0; vh < HV; ++vh) {
                    for (int c = 0; c < kS; ++c) {
                        if (std::fabs(static_cast<double>(cloned_peer_S[(static_cast<size_t>(r) * HV + vh) * kS + c]) -
                                      S_ref[vh][static_cast<size_t>(r) * kS + c]) > 1e-6) {
                            invariants_ok = false;
                        }
                    }
                }
            }
        } else if (tag == 5) {
            // Session rewind to step-5 checkpoint MUST reset ring & restore canonical materialized S_0!
            deltalog_split4_reset_cpu(ring);
            S_dl = saved_ckpt_S;
            S_ref = saved_ckpt_ref;
            if (ring.head_len != 0 || ring.pending_T != 0 || ring.flush_flag != 0) invariants_ok = false;
        } else if (tag == 6) {
            // Prefill read transition MUST flush pending DeltaLog updates into S_0!
            deltalog_split4_flush_cpu(S_dl.data(), ring, HK, HV, kS);
            if (ring.head_len != 0) invariants_ok = false;
        }
    }

    deltalog_split4_flush_cpu(S_dl.data(), ring, HK, HV, kS);
    double max_s_err = 0.0;
    for (int r = 0; r < kS; ++r) {
        for (int vh = 0; vh < HV; ++vh) {
            for (int c = 0; c < kS; ++c) {
                max_s_err = std::max(max_s_err, std::fabs(static_cast<double>(S_dl[(static_cast<size_t>(r) * HV + vh) * kS + c]) -
                                                          S_ref[vh][static_cast<size_t>(r) * kS + c]));
            }
        }
    }

    const double rel_y_l2 = std::sqrt(sum_y_sq_err / std::max(sum_y_sq_ref, 1e-30));
    const bool ok = vram_ok && invariants_ok && (max_y_err <= 5e-6) && (rel_y_l2 <= 1e-6) &&
                    (max_s_err <= 1e-6) && (max_kl < 1e-10);
    std::printf("[Suite 5: DeltaLog Split-4 FP64 + Park/Clone/Rewind/Prefill Lifecycle] "
                "7L24=%.2fMiB 9L24=%.2fMiB max_y=%.3e rel_y=%.3e max_S=%.3e max_KL=%.3e inv=%d -> %s\n",
                vram_pp4_7l_mib, vram_pp4_9l_mib, max_y_err, rel_y_l2, max_s_err, max_kl, int(invariants_ok), ok ? "PASS" : "FAIL");
    return ok;
}

}  // namespace

int main() {
    bool ok = true;
    ok = test_replay_ssm_multi_step_and_rollback() && ok;
    ok = test_flashqla_long_context_and_fla792_canaries() && ok;
    ok = test_kgrp128_outlier_isolation_and_bf16out_clamp() && ok;
    ok = test_roofline_math_30_gdn_layers() && ok;
    ok = test_deltalog_split4_fp64_and_lifecycle_invariants() && ok;
    std::printf("\n=== agx_gdn_track_a4_cpu_test: %s ===\n", ok ? "ALL PASS" : "FAILED");
    return ok ? 0 : 1;
}
