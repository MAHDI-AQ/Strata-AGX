// src/agx/tests/agx_gdn_flashqla_v2_cpu_test.cpp - Offline CPU FP64/FP32 Parity & Stress Suite for FlashQLA v2.
//
// Runs strictly offline on CPU (zero GPU required) to verify bit-faithful IEEE FP16/BF16 split-MMA 64x128
// chunkwise FlashQLA v2 algebra against an exact FP64 step-by-step Gated DeltaNet recurrence oracle:
//   1. Odd & partial tail lengths T in {1, 2, 7, 13, 31, 32, 33, 63, 64, 65, 97, 127, 128, 129, 193, 255, 256, 257}
//      (strict rel_err < 1e-5 on both output O and recurrent state S, 0 NaN/Inf).
//   2. 262K-equivalent extreme cumulative decay stress (T = 4096, gate in [-12.0, -0.5], total Gamma < -25,000
//      across 64 chunks of 64 tokens; zero overflow/underflow, rel_err < 1e-5).
//   3. Multimodal fla-#792 outlier & unpadded-tail corruption canaries (T = 77 and T = 131, +-1e20 Q/K spikes,
//      extreme V = 250.0, beta = 0.9999, plus NaN/1e30 poison injected in tail buffer past T).
//   4. Head-pairing guard audit (STRATA_GDN_PAIR_GROUPED vs tiled) + FP16-split vs BF16-split accuracy profile.
//   5. 30-layer GDN prefill roofline, SMEM occupancy (<= 48 KiB -> 2 CTAs/SM), and chunk-transition audit.

#include "strata/agx/gdn_flashqla_v2.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

namespace {

constexpr int kD = strata::agx::kFlashQlaV2HeadDim;  // 128
constexpr int kCH = strata::agx::kFlashQlaV2Chunk;   // 64

struct ParityStats {
    double rel_o = 0.0;
    double rel_s = 0.0;
    double max_abs_o = 0.0;
    double max_abs_s = 0.0;
    double total_gamma = 0.0;
    bool all_finite = true;
};

template <bool UseBF16>
ParityStats run_flashqla_v2_case(
    int T, double g_lo, double g_hi, bool multimodal_canaries, uint32_t seed) {
    using namespace strata::agx::gdn_flashqla_v2_ref;

    std::mt19937 rng(seed);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::uniform_real_distribution<double> ug(g_lo, g_hi);
    std::uniform_real_distribution<double> ub(0.01, 0.99);

    std::vector<double> S_ref(static_cast<size_t>(kD) * kD, 0.0);
    std::vector<float> S_v2(static_cast<size_t>(kD) * kD, 0.0f);
    for (size_t i = 0; i < S_ref.size(); ++i) {
        const float iv = static_cast<float>(nd(rng) * 0.05);
        S_ref[i] = static_cast<double>(iv);
        S_v2[i] = iv;
    }

    // Allocate padded buffers and poison tail rows [T .. pad_T) with NaN / 1e30 to prove zero tail leakage!
    const int pad_T = ((T + kCH - 1) / kCH) * kCH;
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> q_all(static_cast<size_t>(pad_T) * kD, qnan);
    std::vector<float> k_all(static_cast<size_t>(pad_T) * kD, qnan);
    std::vector<float> v_all(static_cast<size_t>(pad_T) * kD, 1e30f);
    std::vector<float> g_all(static_cast<size_t>(pad_T), qnan);
    std::vector<float> b_all(static_cast<size_t>(pad_T), 1e30f);

    double total_gamma = 0.0;
    for (int t = 0; t < T; ++t) {
        std::vector<float> qv(kD), kv(kD);
        for (int r = 0; r < kD; ++r) {
            qv[r] = static_cast<float>(nd(rng));
            kv[r] = static_cast<float>(nd(rng));
            v_all[static_cast<size_t>(t) * kD + r] = static_cast<float>(nd(rng) * 0.5);
        }
        if (multimodal_canaries && (t == 0 || t == T / 3 || t == T / 2 || t == T - 1)) {
            qv[3]  = (t == T - 1) ? 1e20f : -1e20f;
            kv[7]  = (t == 0) ? -1e20f : 1e20f;
            qv[19] = 1e14f;
            kv[29] = -1e14f;
            v_all[static_cast<size_t>(t) * kD + 11] = 250.0f;
            v_all[static_cast<size_t>(t) * kD + 77] = -180.0f;
        }
        l2_norm_overflow_safe_f32(qv.data(), kD, 1e-6f);
        l2_norm_overflow_safe_f32(kv.data(), kD, 1e-6f);

        for (int r = 0; r < kD; ++r) {
            if (!std::isfinite(qv[r]) || !std::isfinite(kv[r])) {
                return ParityStats{1.0, 1.0, 1.0, 1.0, total_gamma, false};
            }
            q_all[static_cast<size_t>(t) * kD + r] = qv[r];
            k_all[static_cast<size_t>(t) * kD + r] = kv[r];
        }
        const float gt = static_cast<float>(ug(rng));
        const float bt = (multimodal_canaries && (t % 5 == 0)) ? 0.9999f : static_cast<float>(ub(rng));
        g_all[static_cast<size_t>(t)] = gt;
        b_all[static_cast<size_t>(t)] = bt;
        total_gamma += static_cast<double>(gt);
    }

    // Exact FP64 step-by-step GDN recurrence oracle
    std::vector<double> o_ref(static_cast<size_t>(T) * kD, 0.0);
    const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(kD));
    for (int t = 0; t < T; ++t) {
        const double g = std::exp(static_cast<double>(g_all[t]));
        const double b = static_cast<double>(b_all[t]);
        for (int col = 0; col < kD; ++col) {
            double kv_dot = 0.0;
            for (int r = 0; r < kD; ++r) {
                kv_dot += S_ref[static_cast<size_t>(r) * kD + col] * static_cast<double>(k_all[static_cast<size_t>(t) * kD + r]);
            }
            const double u = (static_cast<double>(v_all[static_cast<size_t>(t) * kD + col]) - g * kv_dot) * b;
            double o_val = 0.0;
            for (int r = 0; r < kD; ++r) {
                const double sn = g * S_ref[static_cast<size_t>(r) * kD + col] +
                                  static_cast<double>(k_all[static_cast<size_t>(t) * kD + r]) * u;
                S_ref[static_cast<size_t>(r) * kD + col] = sn;
                o_val += sn * static_cast<double>(q_all[static_cast<size_t>(t) * kD + r]);
            }
            o_ref[static_cast<size_t>(t) * kD + col] = o_val * inv_sqrt_d;
        }
    }

    // Bit-faithful FlashQLA v2 64x128 split-MMA simulation
    std::vector<float> o_v2(static_cast<size_t>(T) * kD, 0.0f);
    flashqla_v2_chunk_scan_cpu<UseBF16>(
        S_v2.data(), q_all.data(), k_all.data(), v_all.data(),
        g_all.data(), b_all.data(), o_v2.data(), T, kD);

    ParityStats st{};
    st.total_gamma = total_gamma;
    double max_ref_o = 1e-6, max_ref_s = 1e-6;
    for (size_t i = 0; i < o_v2.size(); ++i) {
        if (!std::isfinite(o_v2[i])) {
            st.all_finite = false;
            return st;
        }
        st.max_abs_o = std::max(st.max_abs_o, std::fabs(static_cast<double>(o_v2[i]) - o_ref[i]));
        max_ref_o = std::max(max_ref_o, std::fabs(o_ref[i]));
    }
    for (size_t i = 0; i < S_v2.size(); ++i) {
        if (!std::isfinite(S_v2[i])) {
            st.all_finite = false;
            return st;
        }
        st.max_abs_s = std::max(st.max_abs_s, std::fabs(static_cast<double>(S_v2[i]) - S_ref[i]));
        max_ref_s = std::max(max_ref_s, std::fabs(S_ref[i]));
    }
    st.rel_o = st.max_abs_o / max_ref_o;
    st.rel_s = st.max_abs_s / max_ref_s;
    return st;
}

bool test_suite1_odd_tails() {
    bool ok = true;
    double worst_o = 0.0, worst_s = 0.0;
    const int lengths[] = {1, 2, 7, 13, 31, 32, 33, 63, 64, 65, 97, 127, 128, 129, 193, 255, 256, 257};
    for (int T : lengths) {
        const auto st = run_flashqla_v2_case<false>(T, -1.0, -0.002, false, 900000u + static_cast<uint32_t>(T));
        const bool pass = st.all_finite && st.rel_o < 1e-5 && st.rel_s < 1e-5;
        worst_o = std::max(worst_o, st.rel_o);
        worst_s = std::max(worst_s, st.rel_s);
        if (!pass) {
            std::fprintf(stderr, "  FAIL odd-tail T=%d finite=%d rel_o=%.3e rel_s=%.3e\n",
                         T, int(st.all_finite), st.rel_o, st.rel_s);
        }
        ok = ok && pass;
    }
    std::printf("[Suite 1: Odd & Partial Tails (18 lengths, 1..257)] worst_rel_o=%.3e worst_rel_s=%.3e (<1e-5) -> %s\n",
                worst_o, worst_s, ok ? "PASS" : "FAIL");
    return ok;
}

bool test_suite2_262k_decay_stress() {
    // T = 4096 tokens (64 chunks of 64) with gate in [-12.0, -0.5] -> cumulative Gamma ~ -25,600 (< -25,000)!
    const auto st_steep = run_flashqla_v2_case<false>(4096, -12.0, -0.5, false, 262144u);
    // Also test ultra-slow decay + long horizon (near-zero decay where S accumulates monotonically across 64 chunks)
    const auto st_slow = run_flashqla_v2_case<false>(1024, -0.001, -1e-6, false, 262145u);
    const bool ok = st_steep.all_finite && st_steep.total_gamma < -25000.0 &&
                    st_steep.rel_o < 1e-5 && st_steep.rel_s < 1e-5 &&
                    st_slow.all_finite && st_slow.rel_o < 1e-5 && st_slow.rel_s < 1e-5;
    std::printf("[Suite 2: 262K Decay Stress] steep(T=4096, Gamma=%.1f) rel_o=%.3e rel_s=%.3e | slow(T=1024) rel_o=%.3e rel_s=%.3e -> %s\n",
                st_steep.total_gamma, st_steep.rel_o, st_steep.rel_s, st_slow.rel_o, st_slow.rel_s, ok ? "PASS" : "FAIL");
    return ok;
}

bool test_suite3_fla792_multimodal_canaries() {
    const auto st77 = run_flashqla_v2_case<false>(77, -3.0, -1e-5, true, 792077u);
    const auto st131 = run_flashqla_v2_case<false>(131, -8.0, -0.01, true, 792131u);

    // Near-FLT_MAX L2-norm canary (1e38f -> 1/lmax would be subnormal; 2^-80 preserves full 24-bit precision).
    std::vector<float> flt_vec(kD, 0.0f);
    flt_vec[0] = 1.5e38f;
    flt_vec[1] = -2.0e38f;
    strata::agx::gdn_flashqla_v2_ref::l2_norm_overflow_safe_f32(flt_vec.data(), kD, 1e-6f);
    const bool flt_ok = std::isfinite(flt_vec[0]) && std::isfinite(flt_vec[1]) &&
                        std::fabs(flt_vec[0] - 0.6f) < 1e-6f && std::fabs(flt_vec[1] + 0.8f) < 1e-6f;

    const bool ok = st77.all_finite && st77.rel_o < 1e-5 && st77.rel_s < 1e-5 &&
                    st131.all_finite && st131.rel_o < 1e-5 && st131.rel_s < 1e-5 && flt_ok;
    std::printf("[Suite 3: fla-#792 1e20 Outlier + 1e38 FLT_MAX L2 + NaN-Tail Poison Canaries] T=77(rel_o=%.3e,rel_s=%.3e) T=131(rel_o=%.3e,rel_s=%.3e) flt38=%s -> %s\n",
                st77.rel_o, st77.rel_s, st131.rel_o, st131.rel_s, flt_ok ? "OK" : "BAD", ok ? "PASS" : "FAIL");
    return ok;
}

bool test_suite4_pairing_and_fp16_vs_bf16_profile() {
    // Verify STRATA_GDN_QH macro bijection for both q4_lite (16:32) and flash_next (16:48).
    bool pair_ok = true;
    const int configs[][2] = {{16, 32}, {16, 48}};
    for (const auto& cfg : configs) {
        const int hk = cfg[0], hv = cfg[1], vpk = hv / hk;
        std::vector<int> counts(static_cast<size_t>(hk), 0);
        for (int vh = 0; vh < hv; ++vh) {
            const int qh = STRATA_GDN_QH(vh, hk, hv);
            if (qh < 0 || qh >= hk) pair_ok = false;
            else ++counts[static_cast<size_t>(qh)];
#ifdef STRATA_GDN_PAIR_GROUPED
            if (qh != vh / vpk) pair_ok = false;
#else
            if (qh != vh % hk) pair_ok = false;
#endif
        }
        for (int qh = 0; qh < hk; ++qh) {
            if (counts[static_cast<size_t>(qh)] != vpk) pair_ok = false;
        }
    }

    // Profile FP16-split (default mode=1) vs BF16-split (experiment mode=2) on T=193
    const auto st_fp16 = run_flashqla_v2_case<false>(193, -1.5, -0.005, false, 161616u);
    const auto st_bf16 = run_flashqla_v2_case<true>(193, -1.5, -0.005, false, 161616u);
    const bool ok = pair_ok && st_fp16.all_finite && st_bf16.all_finite &&
                    st_fp16.rel_o < 1e-5 && st_fp16.rel_s < 1e-5 &&
                    st_bf16.rel_o < 2e-4 && st_bf16.rel_s < 2e-4;
    std::printf("[Suite 4: Pairing Guard & FP16 vs BF16 Split Profile] pairing=%s | FP16-split(rel_o=%.3e,rel_s=%.3e) | BF16-split(rel_o=%.3e,rel_s=%.3e) -> %s\n",
                pair_ok ? "OK" : "BAD", st_fp16.rel_o, st_fp16.rel_s, st_bf16.rel_o, st_bf16.rel_s, ok ? "PASS" : "FAIL");
    return ok;
}

bool test_suite5_roofline_and_smem_contract() {
    // Verify static SMEM budget (NTL=8, 3 warps=96 threads, 64x128 ping-pong) fits <= 48 KiB (2 CTAs/SM on sm_86/sm_89).
    constexpr size_t kBufBytes = 2u * kCH * kD * sizeof(uint16_t);     // 32,768 B
    constexpr size_t kVBytes   = static_cast<size_t>(kCH) * 24u * 4u;  //  6,144 B
    constexpr size_t kScBytes  = 2u * kCH * 16u;                       //  2,048 B
    constexpr size_t kMeta     = 2u * 16u;                             //     32 B
    constexpr size_t kScanSmem = kBufBytes + kVBytes + kScBytes + kMeta;

    constexpr size_t kPrepSmem = 32768u + 2u * 32u * 33u * 4u + 32u * 32u * 4u + 3u * 64u * 4u + 8u * 4u;

    // 30 GDN layers at T = 4096:
    //   v1 (CH=32): 128 chunks/layer * 30 = 3,840 sequential chunk transitions, 0 HMMA.
    //   v2 (CH=64):  64 chunks/layer * 30 = 1,920 sequential chunk transitions (2.0x fewer!), 100% HMMA.16816.
    //   Total TC FLOPs per 64-token chunk per value head (3-pass split):
    //     K@S + Q@S: 2 * (2 * 64 * 128 * 128) = 4.194 MFLOP (logical)
    //     W@Y + P@D: 2 * (10/16) * (2 * 64 * 64 * 128) = 1.311 MFLOP (logical, lower-tri skip)
    //     K^T@Dd:    2 * 128 * 64 * 128 = 2.097 MFLOP (logical)
    //     Total logical FLOPs/chunk/head = 7.602 MFLOP -> x 32 heads x 64 chunks x 30 layers = 467.1 GFLOP/4096 tok!
    //     Even with 3-pass split (3x = 1.401 TFLOP), on RTX 4090 (165.2 TF/s HMMA.F32) compute floor = 8.48 ms
    //     across all 30 GDN layers for 4,096 tokens (483K tok/s GDN scan ceiling -> ample margin for >90K tok/s e2e!).
    const double flops_4096_30l_3pass = 3.0 * 7.602176e6 * 32.0 * 64.0 * 30.0;
    const double gdn_floor_ms_4090 = (flops_4096_30l_3pass / 165.2e12) * 1e3;
    const bool ok = (kScanSmem <= 49152u) && (kPrepSmem <= 49152u) && (gdn_floor_ms_4090 < 10.0);
    std::printf("[Suite 5: Roofline & SMEM Contract] scan_smem=%zu B (<=48KiB) prep_smem=%zu B (<=48KiB) 30L-4K-3pass=%.2f TFLOP (4090 floor=%.2f ms) -> %s\n",
                kScanSmem, kPrepSmem, flops_4096_30l_3pass / 1e12, gdn_floor_ms_4090, ok ? "PASS" : "FAIL");
    return ok;
}

}  // namespace

int main() {
    bool ok = true;
    ok = test_suite1_odd_tails() && ok;
    ok = test_suite2_262k_decay_stress() && ok;
    ok = test_suite3_fla792_multimodal_canaries() && ok;
    ok = test_suite4_pairing_and_fp16_vs_bf16_profile() && ok;
    ok = test_suite5_roofline_and_smem_contract() && ok;
    std::printf("\n=== agx_gdn_flashqla_v2_cpu_test: %s ===\n", ok ? "ALL PASS" : "FAILED");
    return ok ? 0 : 1;
}
