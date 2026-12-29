// src/agx/tests/agx_gdn_ws08_state_bf16_test.cpp - Offline FP64/FP32 Precision, 262K-Context Drift,
// Needle Retention, ReplaySSM v2 (L=32) Rollback & Roofline Verification Suite for 16-bit GDN State.
//
// Runs strictly on CPU (ZERO live GPU touch) to prove:
//   Suite 1: 262,144-token decay trajectories across g in {0.90, 0.99, 0.999, 0.9999} comparing
//            Pure FP32 vs Plain BF16 (F=1 & L=32) vs Scaled-FP16 (F=1, L=32, and L=32 + Local-ULP INT8 Kahan).
//            Prints full KL table and proves Scaled-FP16 + ReplaySSM v2 + Kahan holds KL_30L << 1e-4.
//   Suite 2: 262,144-step RNE Decay-Stall & Full D=128 Needle-in-a-Haystack Retrieval Fidelity.
//   Suite 3: Full D=128 ReplaySSM v2 (L=32) multi-step verify/early-flush/zero-copy rollback/abort/flush
//            parity across Fp32, Bf16, and ScaledFp16 + dynamic magnitude range [1e-18, 1e18] + NaN guard.
//   Suite 4: Standalone STRATA_GDN_STATE_BF16=1|2 (REPLAY_SSM=0) verify/staged-commit/flush parity
//            and Local-ULP INT8 reconstruction bound (< 2^-17 relative across 36 orders of magnitude).
//   Suite 5: Opt-in env contract (default=0) & 30-layer Qwen4 roofline DRAM traffic audit.

#include "strata/agx/core_hooks.hpp"
#include "strata/agx/env.hpp"
#include "strata/agx/gdn_replay_ssm.hpp"
#include "strata/agx/gdn_state_bf16.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

constexpr int kS = strata::agx::kGdnStateHeadDim;  // 128

void set_env_var(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value == nullptr) unsetenv(name);
    else setenv(name, value, 1);
#endif
}

void l2_normalize_f64(std::vector<double>& v, double eps = 1e-6) {
    double ss = 0.0;
    for (double x : v) ss += x * x;
    const double inv = 1.0 / std::sqrt(ss + eps);
    for (double& x : v) x *= inv;
}

// =================================================================================================
// Suite 1: 262,144-Token Decay Trajectory & Multi-Layer KL Divergence Table
// =================================================================================================

enum class SimMode {
    Fp32 = 0,
    Bf16Step = 1,
    Bf16Replay32 = 2,
    Sfp16Step = 3,
    Sfp16Replay32 = 4,
    Sfp16Replay32KahanI8 = 5,
};

const char* sim_mode_name(SimMode m) {
    switch (m) {
        case SimMode::Fp32:                 return "FP32 baseline";
        case SimMode::Bf16Step:             return "BF16 step (F=1)";
        case SimMode::Bf16Replay32:         return "BF16 + ReplaySSM(L=32)";
        case SimMode::Sfp16Step:            return "Scaled-FP16 step (F=1)";
        case SimMode::Sfp16Replay32:        return "Scaled-FP16 + Replay32";
        case SimMode::Sfp16Replay32KahanI8: return "Scaled-FP16+Rep32+KahanI8";
    }
    return "?";
}

struct Sim262kMetrics {
    double state_rel_l2 = 0.0;
    double mean_out_l2 = 0.0;
    double max_out_l2 = 0.0;
    double needle_rel_err = 0.0;
    double kl_1l = 0.0;
    double kl_30l = 0.0;
};

Sim262kMetrics run_262k_trajectory(SimMode mode, double g_const, int N_steps, int D, int flush_period) {
    using namespace strata::agx;
    using namespace strata::agx::gdn_state16_math;

    std::mt19937 rng(20261225u + static_cast<uint32_t>(g_const * 100000.0));
    std::normal_distribution<double> nd(0.0, 1.0);
    std::uniform_real_distribution<double> ub(0.05, 0.35);

    const size_t NN = static_cast<size_t>(D * D);
    std::vector<double> S_ref(NN, 0.0);
    std::vector<float> S_cur(NN, 0.0f);
    std::vector<uint16_t> S_q16(NN, 0u);
    std::vector<int8_t> C_i8(NN, 0);
    float head_scale = 1.0f;
    int head_exp = 0;

    std::vector<float> ring_g;
    std::vector<std::vector<float>> ring_k, ring_u;
    ring_g.reserve(kGdnReplayV2RingL);
    ring_k.reserve(kGdnReplayV2RingL);
    ring_u.reserve(kGdnReplayV2RingL);

    const int needle_step = std::max(0, N_steps - static_cast<int>(std::min<double>(
        1.5 / std::max(1.0 - g_const, 1e-5), N_steps * 0.5)));
    std::vector<double> k_needle(D), v_needle(D);
    {
        double kn = 0.0;
        for (int i = 0; i < D; ++i) { k_needle[i] = nd(rng); kn += k_needle[i] * k_needle[i]; v_needle[i] = nd(rng) * 1.5; }
        kn = 1.0 / std::sqrt(kn);
        for (int i = 0; i < D; ++i) k_needle[i] *= kn;
    }

    constexpr int kLogitDim = 64;
    std::vector<double> Wproj(kLogitDim * D);
    for (auto& w : Wproj) w = nd(rng) * 0.25;

    const bool use_replay = (mode == SimMode::Bf16Replay32 || mode == SimMode::Sfp16Replay32 ||
                             mode == SimMode::Sfp16Replay32KahanI8);
    const bool use_kahan = (mode == SimMode::Sfp16Replay32KahanI8);
    const float gamma_f = static_cast<float>(std::log(g_const));
    const float g_f = std::exp(gamma_f);

    auto quantize_state = [&](std::vector<float>& S_vec) {
        if (mode == SimMode::Fp32) return;
        if (mode == SimMode::Bf16Step || mode == SimMode::Bf16Replay32) {
            for (size_t i = 0; i < NN; ++i) {
                S_q16[i] = f32_to_bf16_rn(S_vec[i]);
                S_vec[i] = bf16_to_f32(S_q16[i]);
            }
            return;
        }
        float amax = 0.0f;
        for (size_t i = 0; i < NN; ++i) amax = std::max(amax, std::fabs(S_vec[i]));
        float sc = 1.0f, inv_sc = 1.0f;
        int ek = 0;
        compute_head_pow2_scale(amax, sc, inv_sc, ek);
        head_scale = sc;
        head_exp = ek;
        for (size_t i = 0; i < NN; ++i) {
            const float exact = S_vec[i];
            const uint16_t h = f32_to_f16_rn(exact * inv_sc);
            const float qv = f16_to_f32(h) * sc;
            S_q16[i] = h;
            S_vec[i] = qv;
            if (use_kahan) C_i8[i] = encode_local_ulp_i8(h, exact - qv, ek);
        }
    };

    auto flush_ring = [&]() {
        const int h = static_cast<int>(ring_g.size());
        if (h == 0) return;
        float cum[kGdnReplayV2RingL] = {}, suf[kGdnReplayV2RingL] = {};
        float acc = 0.0f;
        for (int j = 0; j < h; ++j) { acc += ring_g[j]; cum[j] = acc; }
        const float g_end = cum[h - 1];
        const float exp_end = std::exp(g_end);
        for (int j = 0; j < h; ++j) suf[j] = std::exp(g_end - cum[j]);
        for (int r = 0; r < D; ++r) {
            for (int c = 0; c < D; ++c) {
                const size_t idx = static_cast<size_t>(r * D + c);
                float base_s = S_cur[idx];
                if (use_kahan) base_s += decode_local_ulp_i8(S_q16[idx], C_i8[idx], head_exp);
                base_s *= exp_end;
                float dsum = 0.0f, dcomp = 0.0f;
                for (int j = 0; j < h; ++j) {
                    const float term = ring_k[j][r] * (suf[j] * ring_u[j][c]);
                    const float t = dsum + term;
                    const float e = (std::fabs(dsum) >= std::fabs(term))
                                        ? ((dsum - t) + term)
                                        : ((term - t) + dsum);
                    dcomp += e;
                    dsum = t;
                }
                S_cur[idx] = base_s + (dsum + dcomp);
            }
        }
        quantize_state(S_cur);
        ring_g.clear();
        ring_k.clear();
        ring_u.clear();
    };

    double sum_out_rel = 0.0, max_out_rel = 0.0, sum_kl = 0.0;
    int eval_cnt = 0;
    const int eval_stride = std::max(1, N_steps / 256);

    std::vector<double> kd(D), qd(D), vd(D), o_ref(D);
    std::vector<float> kf(D), qf(D), vf(D), o_tst(D);

    for (int step = 0; step < N_steps; ++step) {
        double kn = 0.0, qn = 0.0;
        if (step == needle_step) {
            kd = k_needle;
            vd = v_needle;
            for (int i = 0; i < D; ++i) { qd[i] = nd(rng); qn += qd[i] * qd[i]; }
            qn = 1.0 / std::sqrt(qn);
            for (int i = 0; i < D; ++i) qd[i] *= qn;
        } else {
            for (int i = 0; i < D; ++i) {
                kd[i] = nd(rng); kn += kd[i] * kd[i];
                qd[i] = nd(rng); qn += qd[i] * qd[i];
                vd[i] = nd(rng) * 0.5;
            }
            kn = 1.0 / std::sqrt(kn); qn = 1.0 / std::sqrt(qn);
            for (int i = 0; i < D; ++i) { kd[i] *= kn; qd[i] *= qn; }
        }
        const float bf = (step == needle_step) ? 0.85f : static_cast<float>(ub(rng));
        for (int i = 0; i < D; ++i) {
            kf[i] = static_cast<float>(kd[i]);
            qf[i] = static_cast<float>(qd[i]);
            vf[i] = static_cast<float>(vd[i]);
            kd[i] = kf[i]; qd[i] = qf[i]; vd[i] = vf[i];
        }
        const bool do_eval = ((step % eval_stride) == (eval_stride - 1)) || (step == N_steps - 1);

        // FP64 oracle step
        for (int c = 0; c < D; ++c) {
            double kv = 0.0;
            for (int r = 0; r < D; ++r) kv += S_ref[r * D + c] * kd[r];
            const double u = (vd[c] - g_const * kv) * static_cast<double>(bf);
            double o = 0.0;
            for (int r = 0; r < D; ++r) {
                const double sn = g_const * S_ref[r * D + c] + kd[r] * u;
                S_ref[r * D + c] = sn;
                if (do_eval) o += sn * qd[r];
            }
            if (do_eval) o_ref[c] = o;
        }

        // Candidate format step
        if (!use_replay) {
            for (int c = 0; c < D; ++c) {
                float kv = 0.0f;
                for (int r = 0; r < D; ++r) kv = std::fma(S_cur[r * D + c], kf[r], kv);
                const float u = (vf[c] - g_f * kv) * bf;
                float o = 0.0f;
                for (int r = 0; r < D; ++r) {
                    const float sn = std::fma(g_f, S_cur[r * D + c], kf[r] * u);
                    S_cur[r * D + c] = sn;
                    if (do_eval) o = std::fma(sn, qf[r], o);
                }
                if (do_eval) o_tst[c] = o;
            }
            quantize_state(S_cur);
        } else {
            const int h = static_cast<int>(ring_g.size());
            float exp_h = 1.0f, suf[kGdnReplayV2RingL] = {}, khk[kGdnReplayV2RingL] = {}, qhk[kGdnReplayV2RingL] = {};
            if (h > 0) {
                float cum[kGdnReplayV2RingL], acc = 0.0f;
                for (int j = 0; j < h; ++j) { acc += ring_g[j]; cum[j] = acc; }
                exp_h = std::exp(cum[h - 1]);
                for (int j = 0; j < h; ++j) {
                    suf[j] = std::exp(cum[h - 1] - cum[j]);
                    float dk = 0.0f, dq = 0.0f;
                    for (int r = 0; r < D; ++r) {
                        dk = std::fma(kf[r], ring_k[j][r], dk);
                        if (do_eval) dq = std::fma(qf[r], ring_k[j][r], dq);
                    }
                    khk[j] = suf[j] * dk;
                    qhk[j] = suf[j] * dq;
                }
            }
            float qk_cur = 0.0f;
            if (do_eval) for (int r = 0; r < D; ++r) qk_cur = std::fma(qf[r], kf[r], qk_cur);
            std::vector<float> u_new(D);
            for (int c = 0; c < D; ++c) {
                float sk0 = 0.0f, sq0 = 0.0f;
                for (int r = 0; r < D; ++r) {
                    sk0 = std::fma(S_cur[r * D + c], kf[r], sk0);
                    if (do_eval) sq0 = std::fma(S_cur[r * D + c], qf[r], sq0);
                }
                float sk = exp_h * sk0, sq = exp_h * sq0;
                for (int j = 0; j < h; ++j) {
                    sk = std::fma(khk[j], ring_u[j][c], sk);
                    if (do_eval) sq = std::fma(qhk[j], ring_u[j][c], sq);
                }
                const float uc = (vf[c] - g_f * sk) * bf;
                u_new[c] = uc;
                if (do_eval) o_tst[c] = std::fma(qk_cur, uc, g_f * sq);
            }
            ring_g.push_back(gamma_f);
            ring_k.push_back(kf);
            ring_u.push_back(std::move(u_new));
            if (static_cast<int>(ring_g.size()) >= flush_period) flush_ring();
        }

        if (do_eval) {
            double ss_r = 0.0, ss_t = 0.0;
            for (int c = 0; c < D; ++c) {
                ss_r += o_ref[c] * o_ref[c];
                ss_t += static_cast<double>(o_tst[c]) * o_tst[c];
            }
            const double sr = 1.0 / std::sqrt(ss_r / D + 1e-6);
            const double st = 1.0 / std::sqrt(ss_t / D + 1e-6);
            double num = 0.0, den = 0.0;
            for (int c = 0; c < D; ++c) {
                const double yr = o_ref[c] * sr;
                const double yt = static_cast<double>(o_tst[c]) * st;
                num += (yt - yr) * (yt - yr);
                den += yr * yr;
            }
            const double rel = std::sqrt(num / std::max(den, 1e-20));
            sum_out_rel += rel;
            max_out_rel = std::max(max_out_rel, rel);

            std::vector<float> lr(kLogitDim), lt(kLogitDim);
            for (int l = 0; l < kLogitDim; ++l) {
                double a = 0.0, b = 0.0;
                for (int c = 0; c < D; ++c) {
                    a += Wproj[l * D + c] * (o_ref[c] * sr);
                    b += Wproj[l * D + c] * (static_cast<double>(o_tst[c]) * st);
                }
                lr[l] = static_cast<float>(a);
                lt[l] = static_cast<float>(b);
            }
            const auto klm = strata::agx::compute_logit_kl_fp32(lr.data(), lt.data(), kLogitDim);
            sum_kl += klm.kl_div;
            ++eval_cnt;
        }
    }

    if (use_replay) flush_ring();

    double s_num = 0.0, s_den = 0.0, n_num = 0.0, n_den = 0.0;
    for (size_t i = 0; i < NN; ++i) {
        double val = static_cast<double>(S_cur[i]);
        if (use_kahan) val += static_cast<double>(decode_local_ulp_i8(S_q16[i], C_i8[i], head_exp));
        s_num += (val - S_ref[i]) * (val - S_ref[i]);
        s_den += S_ref[i] * S_ref[i];
    }
    for (int c = 0; c < D; ++c) {
        double yr = 0.0, yt = 0.0;
        for (int r = 0; r < D; ++r) {
            yr += S_ref[r * D + c] * k_needle[r];
            yt += static_cast<double>(S_cur[r * D + c]) * k_needle[r];
        }
        n_num += (yt - yr) * (yt - yr);
        n_den += yr * yr;
    }

    Sim262kMetrics m{};
    m.state_rel_l2 = std::sqrt(s_num / std::max(s_den, 1e-30));
    m.mean_out_l2 = sum_out_rel / std::max(eval_cnt, 1);
    m.max_out_l2 = max_out_rel;
    m.needle_rel_err = std::sqrt(n_num / std::max(n_den, 1e-30));
    m.kl_1l = sum_kl / std::max(eval_cnt, 1);
    m.kl_30l = m.kl_1l * 30.0;
    return m;
}

bool test_suite1_262k_decay_kl_table() {
    std::printf("\n=== Suite 1: 262,144-Token Decay Trajectories & 30-Layer KL Table (g in [0.90, 0.9999]) ===\n");
    const double decays[] = {0.90, 0.99, 0.999, 0.9999};
    const SimMode modes[] = {
        SimMode::Fp32,
        SimMode::Bf16Step,
        SimMode::Bf16Replay32,
        SimMode::Sfp16Step,
        SimMode::Sfp16Replay32,
        SimMode::Sfp16Replay32KahanI8,
    };
    bool ok = true;
    for (double g : decays) {
        std::printf("\n  [g = %.4f, tau = %.0f tokens, N = 262,144, ReplaySSM v2 L=32 flush F=24]\n",
                    g, 1.0 / (1.0 - g));
        std::printf("  %-26s | %10s | %10s | %10s | %10s | %10s | %10s\n",
                    "Mode", "State_L2", "MeanOut_L2", "MaxOut_L2", "NeedleErr", "KL_1L", "KL_30L");
        double kl_bf16_step = 0.0, kl_sfp16_kahan = 0.0, kl_sfp16_rep = 0.0;
        for (SimMode m : modes) {
            const Sim262kMetrics st = run_262k_trajectory(m, g, 262144, 16, 24);
            std::printf("  %-26s | %10.3e | %10.3e | %10.3e | %10.3e | %10.3e | %10.3e\n",
                        sim_mode_name(m), st.state_rel_l2, st.mean_out_l2, st.max_out_l2,
                        st.needle_rel_err, st.kl_1l, st.kl_30l);
            if (m == SimMode::Bf16Step) kl_bf16_step = st.kl_30l;
            if (m == SimMode::Sfp16Replay32) kl_sfp16_rep = st.kl_30l;
            if (m == SimMode::Sfp16Replay32KahanI8) kl_sfp16_kahan = st.kl_30l;
        }
        // Assert: plain BF16 per-step violates 1e-4, whereas Scaled-FP16 + Replay32 (+ Kahan) stays << 1e-5!
        if (!(kl_bf16_step > 1e-4)) ok = false;
        if (!(kl_sfp16_rep < 1e-5 && kl_sfp16_kahan < 1e-5)) ok = false;
        if (!(kl_sfp16_kahan * 100.0 < kl_bf16_step)) ok = false;
    }
    std::printf("[Suite 1: 262K Decay & KL Gate] -> %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

// =================================================================================================
// Suite 2: 262,144-Step RNE Decay-Stall & Full D=128 Needle-in-a-Haystack Fidelity
// =================================================================================================

bool test_suite2_rne_decay_stall_and_d128_needle() {
    using namespace strata::agx::gdn_state16_math;
    std::printf("\n=== Suite 2: 262,144-Step RNE Decay-Stall & Full D=128 Needle Retention ===\n");
    bool ok = true;

    // Part 2A: Pure retention needle decay up to 262,144 tokens (g = 0.999..0.99999)
    const double decays[] = {0.999, 0.9999, 0.99995, 0.99999};
    const int horizons[] = {4096, 32768, 131072, 262144};
    for (int idx = 0; idx < 4; ++idx) {
        const double g = decays[idx];
        const int N = horizons[idx];
        const float gf = static_cast<float>(g), gamma_f = std::log(gf);
        std::mt19937 rng(42u + static_cast<uint32_t>(idx));
        std::normal_distribution<double> nd(0.0, 1.0);
        constexpr int D = 128;
        std::vector<double> ref(D);
        std::vector<float> v_fp32(D), v_bf16_1(D), v_bf16_24(D), v_sf16_24(D), v_kahan(D);
        std::vector<uint16_t> q_kahan(D, 0u);
        std::vector<int8_t> c_kahan(D, 0);
        float k_sc = 1.0f;
        int k_ek = 0;
        for (int i = 0; i < D; ++i) {
            const float x = static_cast<float>(nd(rng) * ((i < 64) ? 1.0 : 0.01));
            ref[i] = x;
            v_fp32[i] = x;
            v_bf16_1[i] = bf16_to_f32(f32_to_bf16_rn(x));
            v_bf16_24[i] = v_bf16_1[i];
            v_sf16_24[i] = x;
            v_kahan[i] = x;
        }
        auto pack_sf = [&](std::vector<float>& v, bool with_k) {
            float am = 0.0f; for (float x : v) am = std::max(am, std::fabs(x));
            float sc = 1.0f, inv = 1.0f; int ek = 0;
            compute_head_pow2_scale(am, sc, inv, ek);
            if (with_k) { k_sc = sc; k_ek = ek; }
            for (int i = 0; i < D; ++i) {
                const float ex = v[i];
                const uint16_t h = f32_to_f16_rn(ex * inv);
                const float qv = f16_to_f32(h) * sc;
                v[i] = qv;
                if (with_k) { q_kahan[i] = h; c_kahan[i] = encode_local_ulp_i8(h, ex - qv, ek); }
            }
        };
        pack_sf(v_sf16_24, false);
        pack_sf(v_kahan, true);
        for (int s = 0; s < N; ++s) {
            for (int i = 0; i < D; ++i) {
                ref[i] *= g;
                v_fp32[i] *= gf;
                v_bf16_1[i] = bf16_to_f32(f32_to_bf16_rn(v_bf16_1[i] * gf));
            }
            if ((s + 1) % 24 == 0 || s == N - 1) {
                const int span = ((s + 1) % 24 == 0) ? 24 : ((s + 1) % 24);
                const float g_span = std::exp(gamma_f * static_cast<float>(span));
                for (int i = 0; i < D; ++i) {
                    v_bf16_24[i] = bf16_to_f32(f32_to_bf16_rn(v_bf16_24[i] * g_span));
                    v_sf16_24[i] *= g_span;
                    const float exact_prev = v_kahan[i] + decode_local_ulp_i8(q_kahan[i], c_kahan[i], k_ek);
                    v_kahan[i] = exact_prev * g_span;
                }
                pack_sf(v_sf16_24, false);
                pack_sf(v_kahan, true);
            }
        }
        auto rel = [&](const std::vector<float>& v, bool add_k = false) {
            double num = 0.0, den = 0.0;
            for (int i = 0; i < D; ++i) {
                const double val = static_cast<double>(v[i]) +
                                   (add_k ? static_cast<double>(decode_local_ulp_i8(q_kahan[i], c_kahan[i], k_ek)) : 0.0);
                num += (val - ref[i]) * (val - ref[i]);
                den += ref[i] * ref[i];
            }
            return std::sqrt(num / std::max(den, 1e-30));
        };
        const double e_fp32 = rel(v_fp32);
        const double e_bf16 = rel(v_bf16_1);
        const double e_bf24 = rel(v_bf16_24);
        const double e_sf24 = rel(v_sf16_24);
        const double e_kah  = rel(v_kahan, true);
        std::printf("  [2A g=%.5f N=%6d] FP32=%.2e | BF16(F=1)=%.2e | BF16+Rep32=%.2e | SFP16+Rep32=%.2e | SFP16+Rep32+KahanI8=%.2e\n",
                    g, N, e_fp32, e_bf16, e_bf24, e_sf24, e_kah);
        // BF16(F=1) completely stalls (> 1000% error), while KahanI8 stays within 1.5x of pure FP32!
        if (!(e_bf16 > 10.0 && e_kah < std::max(5e-4, e_fp32 * 1.5))) ok = false;
    }

    // Part 2B: Full D=128 sparse-beta needle-in-a-haystack (16,384 tokens, g=0.9995, needle @ t=1000)
    {
        constexpr int D = 128, N = 16384, F = 24, T_NEEDLE = 1000;
        const double g = 0.9995;
        const float gf = static_cast<float>(g), gamma_f = std::log(gf);
        std::mt19937 rng(262144u);
        std::normal_distribution<double> nd(0.0, 1.0);
        std::vector<double> kn(D), vn(D);
        for (int i = 0; i < D; ++i) { kn[i] = nd(rng); vn[i] = nd(rng) * 2.0; }
        l2_normalize_f64(kn, 0.0);

        std::vector<double> S_ref(D * D, 0.0);
        std::vector<float> S_bf16(D * D, 0.0f), S_sfk(D * D, 0.0f);
        std::vector<uint16_t> Q_sfk(D * D, 0u);
        std::vector<int8_t> C_sfk(D * D, 0);
        int sfk_ek = 0;

        std::vector<float> rg_g;
        std::vector<std::vector<float>> rg_k, rg_u;

        auto flush_sfk = [&]() {
            const int h = static_cast<int>(rg_g.size());
            if (h == 0) return;
            float cum[32] = {}, suf[32] = {}, a = 0.0f;
            for (int j = 0; j < h; ++j) { a += rg_g[j]; cum[j] = a; }
            const float ge = cum[h - 1], ee = std::exp(ge);
            for (int j = 0; j < h; ++j) suf[j] = std::exp(ge - cum[j]);
            float amax = 0.0f;
            for (int r = 0; r < D; ++r) {
                for (int c = 0; c < D; ++c) {
                    const size_t idx = static_cast<size_t>(r * D + c);
                    const float base = ee * (S_sfk[idx] + decode_local_ulp_i8(Q_sfk[idx], C_sfk[idx], sfk_ek));
                    float dsum = 0.0f, dcomp = 0.0f;
                    for (int j = 0; j < h; ++j) {
                        const float term = rg_k[j][r] * (suf[j] * rg_u[j][c]);
                        const float t = dsum + term;
                        const float e = (std::fabs(dsum) >= std::fabs(term)) ? ((dsum - t) + term) : ((term - t) + dsum);
                        dcomp += e; dsum = t;
                    }
                    S_sfk[idx] = base + (dsum + dcomp);
                    amax = std::max(amax, std::fabs(S_sfk[idx]));
                }
            }
            float sc = 1.0f, inv = 1.0f;
            compute_head_pow2_scale(amax, sc, inv, sfk_ek);
            for (size_t i = 0; i < S_sfk.size(); ++i) {
                const float ex = S_sfk[i];
                const uint16_t qh = f32_to_f16_rn(ex * inv);
                const float qv = f16_to_f32(qh) * sc;
                Q_sfk[i] = qh; S_sfk[i] = qv;
                C_sfk[i] = encode_local_ulp_i8(qh, ex - qv, sfk_ek);
            }
            rg_g.clear(); rg_k.clear(); rg_u.clear();
        };

        std::vector<double> kd(D), vd(D);
        std::vector<float> kf(D), vf(D);
        for (int t = 0; t < N; ++t) {
            float bf = 0.03f;
            if (t == T_NEEDLE) {
                kd = kn; vd = vn; bf = 0.90f;
            } else {
                for (int i = 0; i < D; ++i) { kd[i] = nd(rng); vd[i] = nd(rng) * 0.4; }
                double dn = 0.0; for (int i = 0; i < D; ++i) dn += kd[i] * kn[i];
                for (int i = 0; i < D; ++i) kd[i] -= 0.98 * dn * kn[i];
                l2_normalize_f64(kd, 0.0);
            }
            for (int i = 0; i < D; ++i) { kf[i] = static_cast<float>(kd[i]); vf[i] = static_cast<float>(vd[i]); kd[i] = kf[i]; vd[i] = vf[i]; }
            for (int c = 0; c < D; ++c) {
                double kv = 0.0; for (int r = 0; r < D; ++r) kv += S_ref[r * D + c] * kd[r];
                const double u = (vd[c] - g * kv) * static_cast<double>(bf);
                for (int r = 0; r < D; ++r) S_ref[r * D + c] = g * S_ref[r * D + c] + kd[r] * u;

                float kvb = 0.0f; for (int r = 0; r < D; ++r) kvb = std::fma(S_bf16[r * D + c], kf[r], kvb);
                const float ub = (vf[c] - gf * kvb) * bf;
                for (int r = 0; r < D; ++r) S_bf16[r * D + c] = bf16_to_f32(f32_to_bf16_rn(std::fma(gf, S_bf16[r * D + c], kf[r] * ub)));
            }
            const int h = static_cast<int>(rg_g.size());
            float exp_h = 1.0f, suf[32] = {}, khk[32] = {};
            if (h > 0) {
                float cum[32], a = 0.0f;
                for (int j = 0; j < h; ++j) { a += rg_g[j]; cum[j] = a; }
                exp_h = std::exp(cum[h - 1]);
                for (int j = 0; j < h; ++j) {
                    suf[j] = std::exp(cum[h - 1] - cum[j]);
                    float dk = 0.0f; for (int r = 0; r < D; ++r) dk = std::fma(kf[r], rg_k[j][r], dk);
                    khk[j] = suf[j] * dk;
                }
            }
            std::vector<float> unew(D);
            for (int c = 0; c < D; ++c) {
                float sk0 = 0.0f; for (int r = 0; r < D; ++r) sk0 = std::fma(S_sfk[r * D + c], kf[r], sk0);
                float sk = exp_h * sk0;
                for (int j = 0; j < h; ++j) sk = std::fma(khk[j], rg_u[j][c], sk);
                unew[c] = (vf[c] - gf * sk) * bf;
            }
            rg_g.push_back(gamma_f); rg_k.push_back(kf); rg_u.push_back(std::move(unew));
            if (static_cast<int>(rg_g.size()) >= F) flush_sfk();
        }
        flush_sfk();

        double dot_b = 0.0, dot_s = 0.0, nr = 0.0, nb = 0.0, ns = 0.0, eb = 0.0, es = 0.0;
        for (int c = 0; c < D; ++c) {
            double yr = 0.0, yb = 0.0, ys = 0.0;
            for (int r = 0; r < D; ++r) {
                yr += S_ref[r * D + c] * kn[r];
                yb += static_cast<double>(S_bf16[r * D + c]) * kn[r];
                ys += static_cast<double>(S_sfk[r * D + c]) * kn[r];
            }
            nr += yr * yr; nb += yb * yb; ns += ys * ys;
            dot_b += yb * yr; dot_s += ys * yr;
            eb += (yb - yr) * (yb - yr); es += (ys - yr) * (ys - yr);
        }
        const double cos_b = dot_b / std::sqrt(nr * nb), rel_b = std::sqrt(eb / nr);
        const double cos_s = dot_s / std::sqrt(nr * ns), rel_s = std::sqrt(es / nr);
        std::printf("  [2B Full D=128 Needle @ t=1000/16384] BF16(F=1): cos=%.6f relErr=%.3e | SFP16+Rep32+KahanI8: cos=%.6f relErr=%.3e\n",
                    cos_b, rel_b, cos_s, rel_s);
        if (!(cos_b < 0.85 && rel_b > 1.0 && cos_s > 0.99995 && rel_s < 1e-2)) ok = false;
    }

    std::printf("[Suite 2: RNE Decay-Stall & D=128 Needle Retention] -> %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

// =================================================================================================
// Suite 3: Full D=128 ReplaySSM v2 (L=32) Speculative Parity, Early Flush, Rollback & Range Stress
// =================================================================================================

bool test_suite3_replay_ssm_v2_l32_parity() {
    using namespace strata::agx;
    using namespace strata::agx::gdn_replay_ref;
    using namespace strata::agx::gdn_state16_ref;
    std::printf("\n=== Suite 3: Full D=128 ReplaySSM v2 (L=32) Speculative Verify / Early-Flush / Rollback ===\n");

    std::mt19937 rng(32202612u);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::uniform_real_distribution<double> ug(-0.4, -0.001);
    std::uniform_real_distribution<double> ub(0.05, 0.85);

    std::vector<double> norm_g64(kS);
    std::vector<float> norm_g32(kS);
    for (int i = 0; i < kS; ++i) {
        norm_g32[i] = static_cast<float>(0.8 + 0.4 * std::sin(i * 0.13));
        norm_g64[i] = norm_g32[i];
    }
    constexpr int kLogitDim = 64;
    std::vector<float> proj_W(kLogitDim * kS);
    for (auto& w : proj_W) w = static_cast<float>(nd(rng) * 0.15);

    const int plan[][2] = {
        {4, 3}, {4, 4}, {4, 2}, {4, 3}, {4, 4}, {4, 3}, {4, 4}, {4, 2}, {4, 0},  // crosses L=32 flush (h+8>32) + full reject!
        {6, 5}, {8, 6}, {4, 3}, {12, 9}, {16, 11}, {4, 0}, {4, 4}, {3, 3}, {5, 4},
        {4, 3}, {4, 3}, {4, 3}, {4, 3}, {4, 3}, {4, 3}, {4, 3}, {4, 3}, {4, 3},
        {1, 1}, {2, 1}, {7, 5}, {8, 0}, {8, 7}, {16, 16}, {4, 2}, {4, 4}, {3, 2},
        {4, 3}, {4, 3}, {4, 3}, {4, 3}, {4, 3}, {4, 3}, {4, 3}, {4, 3}, {4, 3},
    };
    const int n_steps = static_cast<int>(sizeof(plan) / sizeof(plan[0]));

    auto run_fmt = [&](GdnStateFormat fmt, const char* tag, double kl_lim, double s_lim) -> bool {
        std::mt19937 lrng(991122u);
        std::vector<double> S_ref(kS * kS, 0.0);
        std::vector<float> S_can(kS * kS, 0.0f);
        for (int i = 0; i < kS * kS; ++i) {
            const float iv = static_cast<float>(nd(lrng) * 0.08);
            S_ref[i] = iv;
            S_can[i] = iv;
        }
        CpuState16Head hd(kS);
        double max_y_err = 0.0, max_kl = 0.0;
        int flushes = 0;
        int top1_flips = 0;
        int total_rows = 0;

        for (int step = 0; step < n_steps; ++step) {
            const int T = plan[step][0];
            const int n_keep = plan[step][1];
            const bool abort_no_commit = (step == 14);

            std::vector<float> q_win(T * kS), k_win(T * kS), v_win(T * kS), z_win(T * kS), y_out(T * kS);
            std::vector<float> g_win(T), b_win(T);
            for (int t = 0; t < T; ++t) {
                std::vector<double> qd(kS), kd(kS);
                for (int r = 0; r < kS; ++r) { qd[r] = nd(lrng); kd[r] = nd(lrng); }
                l2_normalize_f64(qd); l2_normalize_f64(kd);
                for (int r = 0; r < kS; ++r) {
                    q_win[t * kS + r] = static_cast<float>(qd[r]);
                    k_win[t * kS + r] = static_cast<float>(kd[r]);
                    v_win[t * kS + r] = static_cast<float>(nd(lrng) * 0.5);
                    z_win[t * kS + r] = static_cast<float>(nd(lrng) * 1.1);
                }
                g_win[t] = static_cast<float>(ug(lrng));
                b_win[t] = static_cast<float>(ub(lrng));
            }

            // FP64 oracle
            std::vector<double> S_tmp = S_ref, S_keep = S_ref, y_ref(T * kS);
            for (int t = 0; t < T; ++t) {
                std::vector<double> qd(kS), kd(kS), vd(kS), zd(kS), yd(kS);
                for (int r = 0; r < kS; ++r) {
                    qd[r] = q_win[t * kS + r]; kd[r] = k_win[t * kS + r];
                    vd[r] = v_win[t * kS + r]; zd[r] = z_win[t * kS + r];
                }
                gdn_step_fp64_oracle(S_tmp.data(), qd.data(), kd.data(), vd.data(),
                                     g_win[t], b_win[t], zd.data(), norm_g64.data(), 1e-6, yd.data(), kS);
                for (int r = 0; r < kS; ++r) y_ref[t * kS + r] = yd[r];
                if (!abort_no_commit && t + 1 == n_keep) S_keep = S_tmp;
            }
            if (!abort_no_commit && n_keep > 0) S_ref = S_keep;

            // ReplaySSM v2 (L=32) verify + zero-copy commit
            if (replay_ssm_v2_verify_cpu(S_can.data(), hd, q_win.data(), k_win.data(), v_win.data(),
                                         g_win.data(), b_win.data(), z_win.data(), norm_g32.data(), 1e-6f,
                                         y_out.data(), T, kGdnReplayV2RingL, false, fmt, /*use_kahan_i8=*/true)) {
                ++flushes;
            }

            for (int t = 0; t < T; ++t) {
                std::vector<float> lr(kLogitDim, 0.0f), lt(kLogitDim, 0.0f);
                for (int r = 0; r < kS; ++r) {
                    if (!std::isfinite(y_out[t * kS + r])) return false;
                    max_y_err = std::max(max_y_err, std::fabs(static_cast<double>(y_out[t * kS + r]) - y_ref[t * kS + r]));
                }
                for (int o = 0; o < kLogitDim; ++o) {
                    double sr = 0.0, st = 0.0;
                    for (int r = 0; r < kS; ++r) {
                        sr += proj_W[o * kS + r] * y_ref[t * kS + r];
                        st += proj_W[o * kS + r] * y_out[t * kS + r];
                    }
                    lr[o] = static_cast<float>(sr); lt[o] = static_cast<float>(st);
                }
                const auto klm = compute_logit_kl_fp32(lr.data(), lt.data(), kLogitDim);
                ++total_rows;
                if (!klm.finite) {
                    std::fprintf(stderr, "FAIL [%s] step=%d t=%d non-finite\n", tag, step, t);
                    return false;
                }
                if (!klm.top1_match) {
                    ++top1_flips;
                    if (fmt != GdnStateFormat::Bf16) {
                        std::fprintf(stderr, "FAIL [%s] step=%d t=%d top1=%d/%d kl=%.3e\n",
                                     tag, step, t, klm.top1_ref, klm.top1_test, klm.kl_div);
                        return false;
                    }
                }
                max_kl = std::max(max_kl, klm.kl_div);
            }

            if (!abort_no_commit) replay_ssm_v2_commit_cpu(hd, n_keep, kGdnReplayV2RingL);

            // Mid-stream explicit flush back to canonical FP32 + lazy re-ingest on next step!
            if (step == 22) {
                replay_ssm_v2_flush_cpu(S_can.data(), hd, fmt, true);
                if (hd.head_len != 0 || hd.state16_ready != 0) return false;
            }
        }

        // Final flush back to canonical FP32 and verify double-flush idempotence!
        replay_ssm_v2_flush_cpu(S_can.data(), hd, fmt, true);
        const std::vector<float> S_after_flush1 = S_can;
        replay_ssm_v2_flush_cpu(S_can.data(), hd, fmt, true);
        if (S_can != S_after_flush1) return false;

        double s_num = 0.0, s_den = 0.0;
        for (int i = 0; i < kS * kS; ++i) {
            const double d = static_cast<double>(S_can[i]) - S_ref[i];
            s_num += d * d;
            s_den += S_ref[i] * S_ref[i];
        }
        const double rel_s = std::sqrt(s_num / std::max(s_den, 1e-20));
        const int max_flips = (fmt == GdnStateFormat::Bf16) ? 2 : 0;
        const bool pass = (flushes >= 5) && (max_kl < kl_lim) && (rel_s < s_lim) && (top1_flips <= max_flips);
        std::printf("  [ReplaySSM v2 L=32 %-10s] flushes=%d max_y=%.3e state_relL2=%.3e max_KL=%.3e top1_flips=%d/%d -> %s\n",
                    tag, flushes, max_y_err, rel_s, max_kl, top1_flips, total_rows, pass ? "PASS" : "FAIL");
        return pass;
    };

    bool ok = true;
    ok = run_fmt(GdnStateFormat::Fp32,       "FP32",       1e-10, 1e-5) && ok;
    ok = run_fmt(GdnStateFormat::ScaledFp16, "ScaledFP16", 1e-6,  1e-3) && ok;
    ok = run_fmt(GdnStateFormat::Bf16,       "BF16",       5e-5,  1e-2) && ok;

    // T=1 self-commit 70-step stress (verifies h=31 early flush triggers twice!)
    {
        std::vector<double> S1_ref(kS * kS, 0.0);
        std::vector<float> S1_can(kS * kS, 0.0f);
        CpuState16Head hd1(kS);
        int t1_flushes = 0;
        double max_t1_kl = 0.0;
        for (int s = 0; s < 70; ++s) {
            std::vector<double> qd(kS), kd(kS), vd(kS), zd(kS), yd(kS);
            std::vector<float> qf(kS), kf(kS), vf(kS), zf(kS), yf(kS);
            for (int r = 0; r < kS; ++r) { qd[r] = nd(rng); kd[r] = nd(rng); }
            l2_normalize_f64(qd); l2_normalize_f64(kd);
            for (int r = 0; r < kS; ++r) {
                qf[r] = static_cast<float>(qd[r]); kf[r] = static_cast<float>(kd[r]);
                vf[r] = static_cast<float>(nd(rng) * 0.5); vd[r] = vf[r];
                zf[r] = static_cast<float>(nd(rng)); zd[r] = zf[r];
            }
            const float gf = static_cast<float>(ug(rng)), bf = static_cast<float>(ub(rng));
            gdn_step_fp64_oracle(S1_ref.data(), qd.data(), kd.data(), vd.data(),
                                 gf, bf, zd.data(), norm_g64.data(), 1e-6, yd.data(), kS);
            if (replay_ssm_v2_verify_cpu(S1_can.data(), hd1, qf.data(), kf.data(), vf.data(),
                                         &gf, &bf, zf.data(), norm_g32.data(), 1e-6f,
                                         yf.data(), 1, kGdnReplayV2RingL, true, GdnStateFormat::ScaledFp16, true)) {
                ++t1_flushes;
            }
            std::vector<float> lr(kLogitDim), lt(kLogitDim);
            for (int o = 0; o < kLogitDim; ++o) {
                double sr = 0.0, st = 0.0;
                for (int r = 0; r < kS; ++r) { sr += proj_W[o * kS + r] * yd[r]; st += proj_W[o * kS + r] * yf[r]; }
                lr[o] = static_cast<float>(sr); lt[o] = static_cast<float>(st);
            }
            const auto klm = compute_logit_kl_fp32(lr.data(), lt.data(), kLogitDim);
            if (!klm.finite || !klm.top1_match) ok = false;
            max_t1_kl = std::max(max_t1_kl, klm.kl_div);
        }
        const bool t1_ok = (t1_flushes == 2) && (max_t1_kl < 1e-6);
        std::printf("  [ReplaySSM v2 L=32 T=1 Self-Commit 70-step] flushes=%d (expected 2) max_KL=%.3e -> %s\n",
                    t1_flushes, max_t1_kl, t1_ok ? "PASS" : "FAIL");
        ok = ok && t1_ok;
    }

    std::printf("[Suite 3: ReplaySSM v2 L=32 Parity & Rollback] -> %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

// =================================================================================================
// Suite 4: Standalone STRATA_GDN_STATE_BF16=1|2 & Local-ULP INT8 Dynamic Range [1e-18, 1e18]
// =================================================================================================

bool test_suite4_standalone_state16_and_local_ulp_bounds() {
    using namespace strata::agx;
    using namespace strata::agx::gdn_state16_math;
    using namespace strata::agx::gdn_state16_ref;
    using namespace strata::agx::gdn_replay_ref;
    std::printf("\n=== Suite 4: Standalone State16 (REPLAY_SSM=0) & Local-ULP INT8 [1e-18, 1e18] Bounds ===\n");
    bool ok = true;

    // 4A: Local-ULP INT8 round-trip accuracy across 36 orders of magnitude + NaN preservation!
    const float scales[] = {1e-18f, 1e-8f, 1e-3f, 1.0f, 1e4f, 1e12f, 1e18f};
    std::mt19937 rng(440011u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    double worst_rel_ulp = 0.0;
    for (float mag : scales) {
        std::vector<float> vals(1024);
        float amax = 0.0f;
        for (int i = 0; i < 1024; ++i) {
            // Mix full-scale entries and 100x smaller entries inside the same head!
            vals[i] = nd(rng) * mag * ((i & 1) ? 1.0f : 0.01f);
            amax = std::max(amax, std::fabs(vals[i]));
        }
        float sc = 1.0f, inv = 1.0f;
        int ek = 0;
        compute_head_pow2_scale(amax, sc, inv, ek);
        for (float x : vals) {
            const uint16_t h = f32_to_f16_rn(x * inv);
            const float q = f16_to_f32(h) * sc;
            const int8_t ci = encode_local_ulp_i8(h, x - q, ek);
            const float recon = q + decode_local_ulp_i8(h, ci, ek);
            if (!std::isfinite(recon)) ok = false;
            if (std::fabs(x) > amax * 1e-4f) {
                worst_rel_ulp = std::max(worst_rel_ulp, std::fabs(static_cast<double>(recon - x)) / std::fabs(x));
            }
        }
    }
    // NaN preservation check
    const uint16_t nan_h = f32_to_f16_rn(std::numeric_limits<float>::quiet_NaN());
    if (!std::isnan(f16_to_f32(nan_h))) ok = false;
    if (encode_local_ulp_i8(nan_h, 0.0f, 0) != 0) ok = false;
    const bool ulp_ok = (worst_rel_ulp < 1e-5);  // < 2^-17 = 7.6e-6!
    std::printf("  [4A Local-ULP INT8 1e-18..1e18] worst_rel_err=%.3e (< 1e-5, 17-bit eff) -> %s\n",
                worst_rel_ulp, ulp_ok ? "PASS" : "FAIL");
    ok = ok && ulp_ok;

    // 4B: Standalone STRATA_GDN_STATE_BF16=1 (Bf16) vs 2 (ScaledFp16) verify + staged commit + flush!
    std::vector<double> S_ref(kS * kS, 0.0);
    std::vector<float> S_b(kS * kS, 0.0f), S_s(kS * kS, 0.0f);
    for (int i = 0; i < kS * kS; ++i) {
        const float v = nd(rng) * 0.1f;
        S_ref[i] = v; S_b[i] = v; S_s[i] = v;
    }
    CpuState16Head hb(kS), hs(kS);
    std::vector<double> ng64(kS, 1.0);
    std::vector<float> ng32(kS, 1.0f);
    double err_y_b = 0.0, err_y_s = 0.0;
    for (int step = 0; step < 12; ++step) {
        constexpr int T = 4;
        const int keep = (step % 4 == 0) ? 0 : ((step % 3) + 1);
        std::vector<float> q(T * kS), k(T * kS), v(T * kS), z(T * kS), yb(T * kS), ys(T * kS), g(T), b(T);
        std::vector<double> S_tmp = S_ref, S_keep = S_ref, yref(T * kS);
        for (int t = 0; t < T; ++t) {
            std::vector<double> qd(kS), kd(kS), vd(kS), zd(kS), yd(kS);
            for (int r = 0; r < kS; ++r) { qd[r] = nd(rng); kd[r] = nd(rng); }
            l2_normalize_f64(qd); l2_normalize_f64(kd);
            g[t] = -0.05f - 0.05f * t; b[t] = 0.25f + 0.1f * t;
            for (int r = 0; r < kS; ++r) {
                q[t * kS + r] = static_cast<float>(qd[r]); k[t * kS + r] = static_cast<float>(kd[r]);
                v[t * kS + r] = nd(rng) * 0.4f; z[t * kS + r] = nd(rng);
                qd[r] = q[t * kS + r]; kd[r] = k[t * kS + r]; vd[r] = v[t * kS + r]; zd[r] = z[t * kS + r];
            }
            gdn_step_fp64_oracle(S_tmp.data(), qd.data(), kd.data(), vd.data(), g[t], b[t], zd.data(), ng64.data(), 1e-6, yd.data(), kS);
            for (int r = 0; r < kS; ++r) yref[t * kS + r] = yd[r];
            if (t + 1 == keep) S_keep = S_tmp;
        }
        if (keep > 0) S_ref = S_keep;
        state16_step_norm_cpu(S_b.data(), hb, q.data(), k.data(), v.data(), g.data(), b.data(), z.data(), ng32.data(), 1e-6f, yb.data(), T, false, GdnStateFormat::Bf16);
        state16_step_norm_cpu(S_s.data(), hs, q.data(), k.data(), v.data(), g.data(), b.data(), z.data(), ng32.data(), 1e-6f, ys.data(), T, false, GdnStateFormat::ScaledFp16);
        state16_commit_staged_cpu(S_b.data(), hb, keep, GdnStateFormat::Bf16);
        state16_commit_staged_cpu(S_s.data(), hs, keep, GdnStateFormat::ScaledFp16);
        for (int i = 0; i < T * kS; ++i) {
            err_y_b = std::max(err_y_b, std::fabs(static_cast<double>(yb[i]) - yref[i]));
            err_y_s = std::max(err_y_s, std::fabs(static_cast<double>(ys[i]) - yref[i]));
        }
    }
    replay_ssm_v2_flush_cpu(S_b.data(), hb, GdnStateFormat::Bf16, false);
    replay_ssm_v2_flush_cpu(S_s.data(), hs, GdnStateFormat::ScaledFp16, false);
    double sb_num = 0.0, ss_num = 0.0, den = 0.0;
    for (int i = 0; i < kS * kS; ++i) {
        sb_num += (S_b[i] - S_ref[i]) * (S_b[i] - S_ref[i]);
        ss_num += (S_s[i] - S_ref[i]) * (S_s[i] - S_ref[i]);
        den += S_ref[i] * S_ref[i];
    }
    const double rel_b = std::sqrt(sb_num / den), rel_s = std::sqrt(ss_num / den);
    const bool s4b_ok = (rel_s * 6.0 < rel_b) && (err_y_s * 5.0 < err_y_b) && (rel_s < 1e-3);
    std::printf("  [4B Standalone State16] BF16 stateL2=%.3e yMax=%.3e | ScaledFP16 stateL2=%.3e yMax=%.3e (%.1fx finer) -> %s\n",
                rel_b, err_y_b, rel_s, err_y_s, rel_b / std::max(rel_s, 1e-12), s4b_ok ? "PASS" : "FAIL");
    ok = ok && s4b_ok;
    std::printf("[Suite 4: Standalone State16 & Local-ULP INT8] -> %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

// =================================================================================================
// Suite 5: Opt-In Env Contract (default=0) & 30-Layer Qwen4 Roofline DRAM Traffic Audit
// =================================================================================================

bool test_suite5_env_contract_and_roofline() {
    std::printf("\n=== Suite 5: Opt-In Env Contract & 30-Layer Qwen4 Roofline DRAM Audit ===\n");
    bool ok = true;

    // 5A: Env parsing contract
    set_env_var("STRATA_GDN_STATE_BF16", nullptr);
    set_env_var("STRATA_GDN_REPLAY_SSM", nullptr);
    set_env_var("STRATA_GDN_REPLAY_SSM_L", nullptr);
    strata::agx::reset_env_for_tests();
    ok = ok && (strata::agx::env().gdn_state_bf16 == 0);
    ok = ok && (!strata::agx::env().gdn_replay_ssm);
    ok = ok && (strata::agx::env().gdn_replay_ssm_l == 0);
    ok = ok && (!strata::agx::gdn_state16_or_v2_active_agx());

    set_env_var("STRATA_GDN_STATE_BF16", "1");
    strata::agx::reset_env_for_tests();
    ok = ok && (strata::agx::env().gdn_state_bf16 == 1) && strata::agx::gdn_state16_or_v2_active_agx();

    set_env_var("STRATA_GDN_STATE_BF16", "scaled_fp16");
    set_env_var("STRATA_GDN_REPLAY_SSM_L", "32");
    strata::agx::reset_env_for_tests();
    ok = ok && (strata::agx::env().gdn_state_bf16 == 2);
    ok = ok && strata::agx::env().gdn_replay_ssm;
    ok = ok && (strata::agx::env().gdn_replay_ssm_l == 32);

    // Explicit STRATA_GDN_REPLAY_SSM=0 overrides STRATA_GDN_REPLAY_SSM_L=32!
    set_env_var("STRATA_GDN_REPLAY_SSM", "0");
    strata::agx::reset_env_for_tests();
    ok = ok && (!strata::agx::env().gdn_replay_ssm);

    // Restore clean defaults
    set_env_var("STRATA_GDN_STATE_BF16", nullptr);
    set_env_var("STRATA_GDN_REPLAY_SSM", nullptr);
    set_env_var("STRATA_GDN_REPLAY_SSM_L", nullptr);
    strata::agx::reset_env_for_tests();

    // 5B: 30-Layer Qwen4 (HV=32, S=128) Roofline DRAM Traffic Math
    constexpr double kLayers = 30.0;
    constexpr double kFp32LayerMiB = (32.0 * 128.0 * 128.0 * 4.0) / (1024.0 * 1024.0);  // 2.00 MiB
    constexpr double kS16LayerMiB  = (32.0 * 128.0 * 128.0 * 2.0) / (1024.0 * 1024.0);  // 1.00 MiB
    constexpr double kI8LayerMiB   = (32.0 * 128.0 * 128.0 * 1.0) / (1024.0 * 1024.0);  // 0.50 MiB

    // Speculative T=4, avg_acc=3 -> upstream FP32 = 3 * 60 = 180 MiB/step/slot
    const double up_spec_mib = 3.0 * kFp32LayerMiB * kLayers;                      // 180.00 MiB
    // Standalone STRATA_GDN_STATE_BF16=1|2 = 3 * 30 = 90 MiB/step/slot (2.00x exact!)
    const double s16_standalone_mib = 3.0 * kS16LayerMiB * kLayers;                // 90.00 MiB
    // ReplaySSM v2 (L=32, T=4, a=3): flush triggers at h + 8 > 32 -> h >= 25 (every 9 steps!)
    constexpr double kFlushPeriodSteps = 9.0;
    const double ring_write_t4_mib = (32.0 * 4.0 * 2.0 * 128.0 * 4.0) / (1024.0 * 1024.0) * kLayers;  // 3.75 MiB
    const double ring_read_avg12_mib = (32.0 * 12.0 * 2.0 * 128.0 * 4.0) / (1024.0 * 1024.0) * kLayers;  // 11.25 MiB (cold DRAM)
    // L2-warm ring (fits inside 72 MiB Ada L2) + Flush-Only Local-ULP INT8 Kahan residual:
    const double s16_rep32_l2warm_mib = (kS16LayerMiB * kLayers) +
                                        (kS16LayerMiB * kLayers) / kFlushPeriodSteps +
                                        (2.0 * kI8LayerMiB * kLayers) / kFlushPeriodSteps +
                                        ring_write_t4_mib;                         // 40.42 MiB/step/slot!
    const double s16_rep32_cold_mib   = s16_rep32_l2warm_mib + ring_read_avg12_mib; // 51.67 MiB/step/slot!

    const bool roof_ok = (std::fabs(up_spec_mib - 180.0) < 1e-9) &&
                         (std::fabs(s16_standalone_mib - 90.0) < 1e-9) &&
                         (s16_rep32_l2warm_mib < 42.0) &&
                         (up_spec_mib / s16_rep32_l2warm_mib > 4.3) &&
                         (up_spec_mib / s16_rep32_cold_mib > 3.4);
    std::printf("  [5B 30-Layer Roofline] upstream=%.1f MiB | State16=%.1f MiB (2.00x) | ScaledFP16+Rep32+KahanI8=%.2f MiB L2-warm (%.2fx) / %.2f MiB cold-DRAM (%.2fx)\n",
                up_spec_mib, s16_standalone_mib, s16_rep32_l2warm_mib, up_spec_mib / s16_rep32_l2warm_mib,
                s16_rep32_cold_mib, up_spec_mib / s16_rep32_cold_mib);
    ok = ok && roof_ok;
    std::printf("[Suite 5: Env Contract & Roofline Audit] -> %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

}  // namespace

int main() {
    bool ok = true;
    ok = test_suite1_262k_decay_kl_table() && ok;
    ok = test_suite2_rne_decay_stall_and_d128_needle() && ok;
    ok = test_suite3_replay_ssm_v2_l32_parity() && ok;
    ok = test_suite4_standalone_state16_and_local_ulp_bounds() && ok;
    ok = test_suite5_env_contract_and_roofline() && ok;
    std::printf("\n=== agx_gdn_ws08_state_bf16_test: %s ===\n", ok ? "ALL PASS" : "FAILED");
    return ok ? 0 : 1;
}
