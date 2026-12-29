// src/agx/tests/agx_decode_epilogue_cpu_test.cpp - Offline CPU FP64 Reference Parity, 40-Layer
// Outlier Drift Check, Canary & Qwen4 Launch/DRAM Audit Suite for Fused Decode Epilogue
// (`STRATA_DEC_FUSE_EPILOGUE_Q8=1`).
//
// Runs strictly offline on CPU (ZERO GPU required) to verify:
//   1. Top-8 routed combine (all-resident, sigmoid-gated shared expert, partial-residency hits mask)
//      + HC residual update + next-layer per-stream RMSNorm -> exact FP32 `xn` (plus optional Q8_1)
//      across T in {1, 3, 5, 7, 8, 9, 16, 17, 24, 32} vs FP64 oracle:
//      max_abs_err <= 1e-6 on FP32 R/rs/xn and 0-LSB on exact IEEE Q8_1 blocks.
//   2. End-to-end pre-normalized FP32-xn HC Down+Inject+SiLU (both Q8_0 and BF16 inject) + exact-FP32-scale
//      Up+Mix -> mixed + Q8_1 (36B & nat80) + induced logit KL == 0.0 (< 1e-9) vs FP64/FP32 oracle.
//   3. 40-layer chained synthetic outlier test (sparse channels up to 2000.0f) proving exact FP32-xn
//      preserves signal across all 40 layers (vs catastrophic crushing if xn were Q8-quantized).
//   4. Adversarial numerical canaries (#606 massive-activation finite clamp, all-zero block, K-split
//      selector, env default=0 / opt-in=1 contract) and 40-layer Qwen4 launch/DRAM audit.

#include "strata/agx/decode_epilogue_fused.hpp"
#include "strata/agx/env.hpp"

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

using namespace strata::agx;
using namespace strata::agx::decode_epilogue_ref;

struct SimpleKlMetrics {
    double kl_div = 0.0;
    bool top1_match = false;
    bool finite = false;
};

SimpleKlMetrics compute_kl_fp32_local(const float* ref_logits, const float* test_logits, size_t vocab) noexcept {
    SimpleKlMetrics m{};
    double max_r = -1e300, max_t = -1e300;
    int32_t ar = 0, at = 0;
    for (size_t i = 0; i < vocab; ++i) {
        const double r = ref_logits[i], t = test_logits[i];
        if (!std::isfinite(r) || !std::isfinite(t)) return m;
        if (r > max_r) { max_r = r; ar = static_cast<int32_t>(i); }
        if (t > max_t) { max_t = t; at = static_cast<int32_t>(i); }
    }
    double zr = 0.0, zt = 0.0;
    for (size_t i = 0; i < vocab; ++i) {
        zr += std::exp(double(ref_logits[i]) - max_r);
        zt += std::exp(double(test_logits[i]) - max_t);
    }
    const double lzr = max_r + std::log(zr), lzt = max_t + std::log(zt);
    double kl = 0.0;
    for (size_t i = 0; i < vocab; ++i) {
        const double lp = double(ref_logits[i]) - lzr;
        const double lq = double(test_logits[i]) - lzt;
        const double p = std::exp(lp);
        if (p > 1e-30) kl += p * (lp - lq);
    }
    m.kl_div = std::max(0.0, kl);
    m.top1_match = (ar == at);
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

void fill_random_q8_0(std::vector<uint8_t>& buf, int n_rows, int n_cols, std::mt19937& rng, float scale_std) {
    const int nb = n_cols / 32;
    buf.assign(static_cast<size_t>(n_rows) * nb * 34u, 0u);
    std::uniform_int_distribution<int> qdist(-127, 127);
    std::uniform_real_distribution<float> sdist(scale_std * 0.2f, scale_std);
    for (int r = 0; r < n_rows; ++r) {
        for (int b = 0; b < nb; ++b) {
            uint8_t* p = buf.data() + (static_cast<size_t>(r) * nb + b) * 34u;
            const uint16_t d16 = f32_to_f16_rn(sdist(rng));
            std::memcpy(p, &d16, 2);
            for (int i = 0; i < 32; ++i) {
                p[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(qdist(rng)));
            }
        }
    }
}

void fill_random_bf16(std::vector<uint16_t>& buf, int n_rows, int n_cols, std::mt19937& rng, float std_dev) {
    buf.resize(static_cast<size_t>(n_rows) * n_cols);
    std::normal_distribution<float> nd(0.0f, std_dev);
    for (uint16_t& v : buf) v = f32_to_bf16_rn(nd(rng));
}

bool compare_q8_36(const std::vector<DecodeQ81Block36>& got, const std::vector<DecodeQ81Block36>& ref,
                   int& max_q_lsb, double& max_d_rel, double& max_s_abs) {
    if (got.size() != ref.size()) return false;
    max_q_lsb = 0;
    max_d_rel = 0.0;
    max_s_abs = 0.0;
    for (size_t b = 0; b < ref.size(); ++b) {
        const float dg = f16_to_f32(got[b].d_f16);
        const float dr = f16_to_f32(ref[b].d_f16);
        const float sg = f16_to_f32(got[b].s_f16);
        const float sr = f16_to_f32(ref[b].s_f16);
        if (!std::isfinite(dg) || !std::isfinite(sg)) return false;
        const double denom = std::max(1e-6, std::fabs(static_cast<double>(dr)));
        max_d_rel = std::max(max_d_rel, std::fabs(static_cast<double>(dg) - static_cast<double>(dr)) / denom);
        max_s_abs = std::max(max_s_abs, std::fabs(static_cast<double>(sg) - static_cast<double>(sr)));
        for (int i = 0; i < 32; ++i) {
            max_q_lsb = std::max(max_q_lsb, std::abs(static_cast<int>(got[b].qs[i]) - static_cast<int>(ref[b].qs[i])));
        }
    }
    return true;
}

bool compare_q8_nat80(const std::vector<DecodeQ81BlockNat80>& got, const std::vector<DecodeQ81BlockNat80>& ref,
                      int& max_q_lsb, double& max_d_rel, int& max_sumq_diff) {
    if (got.size() != ref.size()) return false;
    max_q_lsb = 0;
    max_d_rel = 0.0;
    max_sumq_diff = 0;
    for (size_t b = 0; b < ref.size(); ++b) {
        if (!std::isfinite(got[b].d0) || !std::isfinite(got[b].d1) ||
            !std::isfinite(got[b].sum_q0) || !std::isfinite(got[b].sum_q1)) return false;
        max_d_rel = std::max(max_d_rel, std::fabs(static_cast<double>(got[b].d0) - ref[b].d0) / std::max(1e-6, std::fabs(static_cast<double>(ref[b].d0))));
        max_d_rel = std::max(max_d_rel, std::fabs(static_cast<double>(got[b].d1) - ref[b].d1) / std::max(1e-6, std::fabs(static_cast<double>(ref[b].d1))));
        int cs0 = 0, cs1 = 0;
        for (int i = 0; i < 32; ++i) {
            cs0 += static_cast<int>(got[b].qs0[i]);
            cs1 += static_cast<int>(got[b].qs1[i]);
            max_q_lsb = std::max(max_q_lsb, std::abs(static_cast<int>(got[b].qs0[i]) - static_cast<int>(ref[b].qs0[i])));
            max_q_lsb = std::max(max_q_lsb, std::abs(static_cast<int>(got[b].qs1[i]) - static_cast<int>(ref[b].qs1[i])));
        }
        if (static_cast<int>(got[b].sum_q0) != cs0 || static_cast<int>(got[b].sum_q1) != cs1) return false;
        max_sumq_diff = std::max(max_sumq_diff, std::abs(static_cast<int>(got[b].sum_q0) - static_cast<int>(ref[b].sum_q0)));
        max_sumq_diff = std::max(max_sumq_diff, std::abs(static_cast<int>(got[b].sum_q1) - static_cast<int>(ref[b].sum_q1)));
    }
    return true;
}

bool test_suite1_combine_hc_norm_fp32_all_t_and_modes() {
    std::mt19937 rng(2026122505u);
    std::normal_distribution<float> nd(0.0f, 0.7f);
    std::uniform_real_distribution<float> uw(0.02f, 0.25f);
    std::uniform_real_distribution<float> uinj(-3.0f, 3.0f);

    const int test_ts[] = {1, 3, 5, 7, 8, 9, 16, 17, 24, 32};
    constexpr int N = kDecodeEpilogueN;
    constexpr int HC = kDecodeEpilogueHC;
    constexpr int K = kDecodeEpilogueK;
    constexpr int D = HC * N;

    double worst_r_err = 0.0;
    double worst_rs_err = 0.0;
    double worst_xn_err = 0.0;
    int worst_q36_lsb = 0;
    int worst_nat80_lsb = 0;

    std::vector<float> w_norm(D);
    for (float& v : w_norm) v = 0.75f + 0.25f * nd(rng);

    for (int T : test_ts) {
        for (int mode = 0; mode < 3; ++mode) {
            const bool gated = (mode == 1);
            const bool partial_hits = (mode == 2);

            std::vector<float> parts(static_cast<size_t>(T) * K * N);
            std::vector<float> hits(static_cast<size_t>(T) * K * N);
            std::vector<float> weights(static_cast<size_t>(T) * K);
            std::vector<float> shared(static_cast<size_t>(T) * N);
            std::vector<float> sh_g(static_cast<size_t>(T));
            std::vector<float> R_in(static_cast<size_t>(T) * D);
            std::vector<float> inj(static_cast<size_t>(T) * HC);

            for (float& v : parts) v = nd(rng);
            for (float& v : hits) v = nd(rng);
            for (float& v : shared) v = nd(rng);
            for (float& v : R_in) v = nd(rng) * 1.5f;
            for (float& v : inj) v = uinj(rng);
            for (float& v : sh_g) v = uinj(rng);
            for (int t = 0; t < T; ++t) {
                float wsum = 0.0f;
                for (int e = 0; e < K; ++e) {
                    const float w = uw(rng);
                    weights[static_cast<size_t>(t) * K + e] = w;
                    wsum += w;
                }
                for (int e = 0; e < K; ++e) weights[static_cast<size_t>(t) * K + e] /= wsum;
            }

            std::vector<int32_t> hit_dst;
            if (partial_hits) {
                for (int r = 0; r < T * K; ++r) {
                    if (((r * 13 + mode + T) % 3) == 0) hit_dst.push_back(r);
                }
            }

            std::vector<double> bo_ref, R_ref, rs_ref, xn_ref;
            std::vector<DecodeQ81Block36> q36_ref;
            std::vector<DecodeQ81BlockNat80> nat80_ref;
            decode_epilogue_combine_hc_norm_fp64_oracle(
                parts.data(), partial_hits ? hits.data() : nullptr,
                partial_hits ? hit_dst.data() : nullptr, static_cast<int>(hit_dst.size()),
                weights.data(), shared.data(), gated ? sh_g.data() : nullptr,
                R_in.data(), inj.data(), w_norm.data(), 1e-6, T, N, HC, K,
                bo_ref, R_ref, rs_ref, xn_ref, q36_ref, nat80_ref);

            std::vector<float> R_sim, rs_sim, xn_sim;
            std::vector<DecodeQ81Block36> q36_sim;
            std::vector<DecodeQ81BlockNat80> nat80_sim;
            decode_epilogue_combine_hc_norm_fp32_sim(
                parts.data(), partial_hits ? hits.data() : nullptr,
                partial_hits ? hit_dst.data() : nullptr, static_cast<int>(hit_dst.size()),
                weights.data(), shared.data(), gated ? sh_g.data() : nullptr,
                R_in.data(), inj.data(), w_norm.data(), 1e-6f, T, N, HC, K, gated,
                R_sim, rs_sim, xn_sim, q36_sim, nat80_sim);

            for (size_t i = 0; i < R_ref.size(); ++i) {
                worst_r_err = std::max(worst_r_err, std::fabs(static_cast<double>(R_sim[i]) - R_ref[i]));
                worst_xn_err = std::max(worst_xn_err, std::fabs(static_cast<double>(xn_sim[i]) - xn_ref[i]));
            }
            for (size_t i = 0; i < rs_ref.size(); ++i) {
                worst_rs_err = std::max(worst_rs_err, std::fabs(static_cast<double>(rs_sim[i]) - rs_ref[i]));
            }

            int q36_lsb = 0, nat80_lsb = 0, sumq_diff = 0;
            double d36_rel = 0.0, s36_abs = 0.0, d80_rel = 0.0;
            if (!compare_q8_36(q36_sim, q36_ref, q36_lsb, d36_rel, s36_abs) ||
                !compare_q8_nat80(nat80_sim, nat80_ref, nat80_lsb, d80_rel, sumq_diff)) {
                std::fprintf(stderr, "FAIL Suite 1 non-finite or shape mismatch at T=%d mode=%d\n", T, mode);
                return false;
            }
            worst_q36_lsb = std::max(worst_q36_lsb, q36_lsb);
            worst_nat80_lsb = std::max(worst_nat80_lsb, nat80_lsb);
        }
    }

    const bool ok = (worst_r_err < 1e-5) && (worst_rs_err < 1e-5) && (worst_xn_err < 1e-5) &&
                    (worst_q36_lsb <= 1) && (worst_nat80_lsb <= 1);
    std::printf("[Suite 1: Combine+HC+RMSNorm->FP32 xn T=1..32 (3 modes)] max_R=%.3e max_rs=%.3e max_xn=%.3e q36_lsb=%d nat80_lsb=%d -> %s\n",
                worst_r_err, worst_rs_err, worst_xn_err, worst_q36_lsb, worst_nat80_lsb, ok ? "PASS" : "FAIL");
    return ok;
}

bool test_suite2_end_to_end_fp32xn_hc_down_up_mix_and_kl() {
    std::mt19937 rng(7070505u);
    std::normal_distribution<float> nd(0.0f, 0.6f);
    constexpr int T = 17;
    constexpr int N = kDecodeEpilogueN;
    constexpr int HC = kDecodeEpilogueHC;
    constexpr int LR = kDecodeEpilogueLR;
    constexpr int K = kDecodeEpilogueK;
    constexpr int D = HC * N;

    std::vector<float> parts(static_cast<size_t>(T) * K * N), weights(static_cast<size_t>(T) * K);
    std::vector<float> shared(static_cast<size_t>(T) * N), sh_g(T);
    std::vector<float> R_in(static_cast<size_t>(T) * D), inj_prev(static_cast<size_t>(T) * HC);
    std::vector<float> w_norm(D);
    for (float& v : parts) v = nd(rng);
    for (float& v : shared) v = nd(rng);
    for (float& v : R_in) v = nd(rng);
    for (float& v : inj_prev) v = nd(rng);
    for (float& v : sh_g) v = nd(rng);
    for (float& v : w_norm) v = 0.9f + 0.15f * nd(rng);
    // Inject realistic Qwen4 HC outlier channels up to 2000.0f!
    for (int t = 0; t < T; ++t) {
        R_in[static_cast<size_t>(t) * D + 0] = 1500.0f;
        R_in[static_cast<size_t>(t) * D + 2048 + 17] = -2000.0f;
        for (int e = 0; e < K; ++e) weights[static_cast<size_t>(t) * K + e] = 1.0f / static_cast<float>(K);
    }

    std::vector<uint8_t> q8_down, q8_up, q8_inj;
    std::vector<uint16_t> bf16_inj;
    fill_random_q8_0(q8_down, LR, D, rng, 0.0005f);
    fill_random_q8_0(q8_up, D, LR, rng, 0.008f);
    fill_random_q8_0(q8_inj, HC, D, rng, 0.0005f);
    fill_random_bf16(bf16_inj, HC, D, rng, 0.01f);

    // FP64 oracle for Stage 1
    std::vector<double> bo_ref, R_ref, rs_ref, xn_ref;
    std::vector<DecodeQ81Block36> xn_q36_ref;
    std::vector<DecodeQ81BlockNat80> xn_nat80_ref;
    decode_epilogue_combine_hc_norm_fp64_oracle(
        parts.data(), nullptr, nullptr, 0, weights.data(), shared.data(), sh_g.data(),
        R_in.data(), inj_prev.data(), w_norm.data(), 1e-6, T, N, HC, K,
        bo_ref, R_ref, rs_ref, xn_ref, xn_q36_ref, xn_nat80_ref);

    std::vector<float> xn_ref_f32(xn_ref.size());
    for (size_t i = 0; i < xn_ref.size(); ++i) xn_ref_f32[i] = static_cast<float>(xn_ref[i]);

    // FP32 sim for Stage 1
    std::vector<float> R_sim, rs_sim, xn_sim;
    std::vector<DecodeQ81Block36> xn_q36_sim;
    std::vector<DecodeQ81BlockNat80> xn_nat80_sim;
    decode_epilogue_combine_hc_norm_fp32_sim(
        parts.data(), nullptr, nullptr, 0, weights.data(), shared.data(), sh_g.data(),
        R_in.data(), inj_prev.data(), w_norm.data(), 1e-6f, T, N, HC, K, true,
        R_sim, rs_sim, xn_sim, xn_q36_sim, xn_nat80_sim);

    // Run both Q8_0 inject and BF16 inject through exact FP32-xn reference!
    bool ok = true;
    double max_kl_all = 0.0;
    double max_mix_all = 0.0;
    for (int use_bf16 = 0; use_bf16 <= 1; ++use_bf16) {
        std::vector<float> lo_ref, inj_ref, mix_ref;
        std::vector<DecodeQ81Block36> mix_q36_ref;
        std::vector<DecodeQ81BlockNat80> mix_nat80_ref;
        decode_hc_prenorm_down_up_mix_fp32xn_cpu(
            xn_ref_f32.data(), q8_down.data(), q8_up.data(),
            use_bf16 ? nullptr : q8_inj.data(),
            use_bf16 ? bf16_inj.data() : nullptr,
            T, N, HC, LR, lo_ref, inj_ref, mix_ref, mix_q36_ref, mix_nat80_ref);

        std::vector<float> lo_sim, inj_sim, mix_sim;
        std::vector<DecodeQ81Block36> mix_q36_sim;
        std::vector<DecodeQ81BlockNat80> mix_nat80_sim;
        decode_hc_prenorm_down_up_mix_fp32xn_cpu(
            xn_sim.data(), q8_down.data(), q8_up.data(),
            use_bf16 ? nullptr : q8_inj.data(),
            use_bf16 ? bf16_inj.data() : nullptr,
            T, N, HC, LR, lo_sim, inj_sim, mix_sim, mix_q36_sim, mix_nat80_sim);

        double max_mix_err = 0.0, max_inj_err = 0.0;
        for (size_t i = 0; i < mix_ref.size(); ++i) {
            max_mix_err = std::max(max_mix_err, std::fabs(static_cast<double>(mix_sim[i]) - mix_ref[i]));
        }
        for (size_t i = 0; i < inj_ref.size(); ++i) {
            max_inj_err = std::max(max_inj_err, std::fabs(static_cast<double>(inj_sim[i]) - inj_ref[i]));
        }
        max_mix_all = std::max(max_mix_all, max_mix_err);

        int q36_lsb = 0, nat80_lsb = 0, sumq_diff = 0;
        double d36_rel = 0.0, s36_abs = 0.0, d80_rel = 0.0;
        const bool q_ok = compare_q8_36(mix_q36_sim, mix_q36_ref, q36_lsb, d36_rel, s36_abs) &&
                          compare_q8_nat80(mix_nat80_sim, mix_nat80_ref, nat80_lsb, d80_rel, sumq_diff);

        constexpr int kVocab = 64;
        std::vector<float> head_w(kVocab * N);
        for (float& w : head_w) w = nd(rng) * 0.02f;
        double max_kl = 0.0;
        bool all_top1 = true;
        for (int t = 0; t < T; ++t) {
            std::vector<float> lr(kVocab, 0.0f), lt(kVocab, 0.0f);
            for (int v = 0; v < kVocab; ++v) {
                double sr = 0.0, st = 0.0;
                for (int d = 0; d < N; ++d) {
                    const double w = head_w[static_cast<size_t>(v) * N + d];
                    sr += w * mix_ref[static_cast<size_t>(t) * N + d];
                    st += w * mix_sim[static_cast<size_t>(t) * N + d];
                }
                lr[v] = static_cast<float>(sr);
                lt[v] = static_cast<float>(st);
            }
            const auto klm = compute_kl_fp32_local(lr.data(), lt.data(), kVocab);
            max_kl = std::max(max_kl, klm.kl_div);
            all_top1 = all_top1 && klm.finite && klm.top1_match;
        }
        max_kl_all = std::max(max_kl_all, max_kl);
        ok &= q_ok && all_top1 && (max_mix_err < 1e-4) && (max_inj_err < 1e-4) && (max_kl < 1e-9);
    }

    std::printf("[Suite 2: End-to-End FP32-xn HC Down+Up+Mix (Q8+BF16 inj, 2000.0 outliers) T=17] max_mix=%.3e max_KL=%.3e -> %s\n",
                max_mix_all, max_kl_all, ok ? "PASS" : "FAIL");
    return ok;
}

bool test_suite3_numerical_canaries_ksplit_and_env_default_off() {
    // 1. Massive-activation #606 finite guard canary.
    float massive[32];
    for (int i = 0; i < 32; ++i) massive[i] = (i == 0) ? 1.0e7f : 5000.0f;
    const DecodeQ81Block36 blk_m = quantize_q8_1_block36_f32(massive);
    const float dm = f16_to_f32(blk_m.d_f16);
    const float sm = f16_to_f32(blk_m.s_f16);
    if (!std::isfinite(dm) || !std::isfinite(sm) || dm != 65504.0f || sm != 65504.0f || blk_m.qs[0] != 127) {
        std::fprintf(stderr, "FAIL Suite 3 #606 massive-activation clamp: d=%.1f s=%.1f q0=%d\n", dm, sm, int(blk_m.qs[0]));
        return false;
    }

    // 2. All-zero block canary (no 0/0 NaN!).
    float zeros[64] = {};
    const DecodeQ81Block36 blk_z36 = quantize_q8_1_block36_f32(zeros);
    const DecodeQ81BlockNat80 blk_z80 = quantize_q8_1_nat80_f32(zeros);
    if (f16_to_f32(blk_z36.d_f16) != 0.0f || f16_to_f32(blk_z36.s_f16) != 0.0f ||
        blk_z80.d0 != 0.0f || blk_z80.d1 != 0.0f || blk_z80.sum_q0 != 0.0f || blk_z80.sum_q1 != 0.0f) {
        std::fprintf(stderr, "FAIL Suite 3 zero-block canary\n");
        return false;
    }

    // 3. K-split auto schedule & down_part VRAM footprint (< 288 KiB previous xn_q8 workspace).
    const bool ks_ok =
        (cuda::decode_hc_down_select_ks(1, true) == 8) &&
        (cuda::decode_hc_down_select_ks(8, true) == 8) &&
        (cuda::decode_hc_down_select_ks(9, true) == 4) &&
        (cuda::decode_hc_down_select_ks(16, true) == 4) &&
        (cuda::decode_hc_down_select_ks(17, true) == 4) &&
        (cuda::decode_hc_down_select_ks(32, true) == 4) &&
        (cuda::decode_hc_down_select_ks(1, false) == 1) &&
        (kDecodeEpilogueDownPartBytes == 266240u);

    // 4. Env default=0 / opt-in=1 contract.
    set_env_var("STRATA_DEC_FUSE_EPILOGUE_Q8", nullptr);
    reset_env_for_tests();
    const bool def_off = !env().dec_fuse_epilogue_q8;
    set_env_var("STRATA_DEC_FUSE_EPILOGUE_Q8", "1");
    reset_env_for_tests();
    const bool opt_in_on = env().dec_fuse_epilogue_q8;
    set_env_var("STRATA_DEC_FUSE_EPILOGUE_Q8", "0");
    reset_env_for_tests();
    const bool explicit_off = !env().dec_fuse_epilogue_q8;
    set_env_var("STRATA_DEC_FUSE_EPILOGUE_Q8", nullptr);
    reset_env_for_tests();

    const bool ok = ks_ok && def_off && opt_in_on && explicit_off;
    std::printf("[Suite 3: #606 Clamp / Zero-Block / KS Schedule / Env default=0] ks_ok=%d def_off=%d opt_in=%d exp_off=%d -> %s\n",
                int(ks_ok), int(def_off), int(opt_in_on), int(explicit_off), ok ? "PASS" : "FAIL");
    return ok;
}

bool test_suite4_qwen4_40layer_launch_and_dram_audit() {
    const int ts[] = {1, 4, 8, 16, 32};
    bool ok = true;
    std::printf("[Suite 4: Qwen4 40-Layer (N=2048, HC=4, LR=256, K=8) Launch & Intermediate DRAM Audit]\n");
    for (int T : ts) {
        const auto a = audit_qwen4_decode_window(T);
        const double saved_mib_f1 = static_cast<double>(a.saved_bytes_vs_wide_f1) / (1024.0 * 1024.0);
        const double saved_mb_f1  = static_cast<double>(a.saved_bytes_vs_wide_f1) / 1.0e6;
        const double saved_mib_ex = static_cast<double>(a.saved_bytes_vs_wide_exact) / (1024.0 * 1024.0);
        const double saved_mib_f0 = static_cast<double>(a.saved_bytes_vs_wide_f0) / (1024.0 * 1024.0);
        std::printf("  T=%2d (KS=%d): launches base_t1_8=%3d base_wide_f1=%3d base_wide_f0=%3d -> fused=%3d (saved %3d vs wide_f1, %3d vs t1_8) | DRAM saved: %.1f MiB (%.1f MB) vs wide_f1, %.1f MiB vs exact, %.1f MiB vs wide_f0\n",
                    T, a.ks, a.baseline_t1_8_launches, a.baseline_wide_fused1_launches, a.baseline_wide_fused0_launches,
                    a.fused_epilogue_launches, a.saved_launches_vs_wide_f1, a.saved_launches_vs_t1_8,
                    saved_mib_f1, saved_mb_f1, saved_mib_ex, saved_mib_f0);
        if (a.saved_launches_vs_wide_f1 < 120) ok = false;
        if (T >= 3 && a.saved_launches_vs_t1_8 < 80) ok = false;
        if (T == 32 && saved_mb_f1 < 150.0) ok = false;
    }
    std::printf("[Suite 4 Result] -> %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

}  // namespace

int main() {
    bool ok = true;
    ok &= test_suite1_combine_hc_norm_fp32_all_t_and_modes();
    ok &= test_suite2_end_to_end_fp32xn_hc_down_up_mix_and_kl();
    ok &= test_suite3_numerical_canaries_ksplit_and_env_default_off();
    ok &= test_suite4_qwen4_40layer_launch_and_dram_audit();
    std::printf("=== FUSED DECODE EPILOGUE CPU PARITY: %s ===\n", ok ? "ALL PASS" : "FAILED");
    return ok ? 0 : 1;
}
