// src/agx/tests/agx_gdn_tc_fp16_cross_test.cpp - Deterministic pure-CPU unit tests for
// 2x-rate FP16-accumulated cross terms with per-k16 FP32 fold (`STRATA_GDN_TC_FP16_CROSS`)
// and pure-SFU base-2 GDN gates/prep (`STRATA_GDN_TC_BASE2_EX2`).
//
// Zero GPU dependency (runs cleanly under CUDA_VISIBLE_DEVICES="").

#include "strata/agx/env.hpp"
#include "strata/agx/gdn_tc_fp16_cross.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_fail;
    }
}

void set_env_var(const char* name, const char* val) {
#if defined(_WIN32)
    _putenv_s(name, val ? val : "");
#else
    if (val == nullptr || val[0] == '\0') {
        unsetenv(name);
    } else {
        setenv(name, val, 1);
    }
#endif
}

void test_env_defaults() {
    set_env_var("STRATA_GDN_TC_FP16_CROSS", nullptr);
    set_env_var("STRATA_GDN_TC_BASE2_EX2", nullptr);
    strata::agx::reset_env_for_tests();
    check(!strata::agx::env().gdn_tc_fp16_cross, "STRATA_GDN_TC_FP16_CROSS defaults to false");
    check(!strata::agx::env().gdn_tc_base2_ex2, "STRATA_GDN_TC_BASE2_EX2 defaults to false");

    set_env_var("STRATA_GDN_TC_FP16_CROSS", "1");
    set_env_var("STRATA_GDN_TC_BASE2_EX2", "1");
    strata::agx::reset_env_for_tests();
    check(strata::agx::env().gdn_tc_fp16_cross, "STRATA_GDN_TC_FP16_CROSS=1 parses true");
    check(strata::agx::env().gdn_tc_base2_ex2, "STRATA_GDN_TC_BASE2_EX2=1 parses true");

    set_env_var("STRATA_GDN_TC_FP16_CROSS", nullptr);
    set_env_var("STRATA_GDN_TC_BASE2_EX2", nullptr);
    strata::agx::reset_env_for_tests();
}

void test_overflow_bound_and_fp16_roundtrip() {
    using namespace strata::agx;
    // Exact worst-case per-k16 cross-term bound for [2^14, 2^15) x [2^14, 2^15) operands.
    const float bound = gdn_host_fp16_cross_step_bound(32768.0f, 32768.0f);
    check(bound <= kGdnCrossMaxStepBound && bound < kGdnFp16MaxFinite,
          "Per-k16 2^-10 cross-term bound <= 16,384 < 65,504 (zero FP16 overflow)");

    // Exact FP16 round-trip sanity across normals, subnormals, zero, negative.
    check(gdn_host_f16_round(0.0f) == 0.0f, "FP16 zero exact");
    check(gdn_host_f16_round(1.5f) == 1.5f, "FP16 normal exact");
    check(gdn_host_f16_round(-1024.0f) == -1024.0f, "FP16 negative power-of-two exact");
    const float tiny = gdn_host_pow2(-20);  // FP16 subnormal
    check(std::fabs(gdn_host_f16_round(tiny) - tiny) == 0.0f, "FP16 subnormal 2^-20 preserved");
}

void test_base2_sfu_gates_and_base_e_abi() {
    using namespace strata::agx;
    double max_sp_err = 0.0;
    double max_sig_err = 0.0;
    for (int idx = -300; idx <= 300; ++idx) {
        const float v = static_cast<float>(idx) * 0.1f;
        const double ref_sp = (v > 20.0f) ? static_cast<double>(v) : std::log1p(std::exp(static_cast<double>(v)));
        const double got_sp = static_cast<double>(gdn_host_softplus_sfu_ref(v));
        const double sp_err = std::fabs(got_sp - ref_sp) / std::max(1.0, std::fabs(ref_sp));
        if (sp_err > max_sp_err) max_sp_err = sp_err;

        const double ref_sig = 1.0 / (1.0 + std::exp(-static_cast<double>(v)));
        const double got_sig = static_cast<double>(gdn_host_sigmoid_sfu_ref(v));
        const double sig_err = std::fabs(got_sig - ref_sig);
        if (sig_err > max_sig_err) max_sig_err = sig_err;
    }
    check(max_sp_err < 1e-5, "Pure-SFU base-2 softplus matches exact log1p(exp(v)) within 1e-5");
    check(max_sig_err < 1e-6, "Pure-SFU base-2 sigmoid matches exact 1/(1+exp(-x)) within 1e-6");

    // Verify base-2 hoisted prefix sum + sc.w = gam * ln(2) preserves exact base-e ABI.
    double max_decay_err = 0.0;
    double max_scw_err = 0.0;
    float gam_e = 0.0f;
    float gam_2 = 0.0f;
    for (int t = 0; t < 32; ++t) {
        const float g = -0.05f * static_cast<float>((t % 5) + 1);
        gam_e += g;
        gam_2 += g * kGdnLog2E;
        const double e_ref = std::exp(static_cast<double>(gam_e));
        const double e_got = static_cast<double>(std::exp2(gam_2));
        max_decay_err = std::max(max_decay_err, std::fabs(e_got - e_ref));
        max_scw_err   = std::max(max_scw_err, std::fabs(static_cast<double>(gam_2 * kGdnLn2) - static_cast<double>(gam_e)));
    }
    check(max_decay_err < 1e-5, "Hoisted base-2 cumsum exp2 matches exp(cumsum(g)) within 1e-5");
    check(max_scw_err < 1e-5, "Restored sc.w = gam_2 * ln(2) preserves base-e ABI within 1e-5");
}

void run_stress_matmul_case(const char* label,
                            int M,
                            int N,
                            int K,
                            float a_scale,
                            float b_scale,
                            bool unit_rows_a,
                            bool coherent,
                            uint32_t seed) {
    using namespace strata::agx;
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    std::vector<float> A(static_cast<size_t>(M) * K);
    std::vector<float> B(static_cast<size_t>(K) * N);
    std::vector<float> base_vec(static_cast<size_t>(K));
    for (int k = 0; k < K; ++k) base_vec[static_cast<size_t>(k)] = dist(rng);

    for (int m = 0; m < M; ++m) {
        double sq = 0.0;
        for (int k = 0; k < K; ++k) {
            const float v = coherent ? (base_vec[static_cast<size_t>(k)] + 0.05f * dist(rng)) : (a_scale * dist(rng));
            A[static_cast<size_t>(m) * K + k] = v;
            sq += static_cast<double>(v) * static_cast<double>(v);
        }
        if (unit_rows_a && sq > 0.0) {
            const float inv = static_cast<float>(1.0 / std::sqrt(sq));
            for (int k = 0; k < K; ++k) A[static_cast<size_t>(m) * K + k] *= inv;
        }
    }
    for (int k = 0; k < K; ++k) {
        for (int n = 0; n < N; ++n) {
            B[static_cast<size_t>(k) * N + n] = coherent ? (b_scale * (1.0f + 0.05f * dist(rng))) : (b_scale * dist(rng));
        }
    }

    float max_a = 0.0f, max_b = 0.0f;
    for (float v : A) max_a = std::max(max_a, std::fabs(v));
    for (float v : B) max_b = std::max(max_b, std::fabs(v));
    const float sA = unit_rows_a ? 256.0f : gdn_host_pow2(gdn_host_scale_exp(max_a));
    const float sB = gdn_host_pow2(gdn_host_scale_exp(max_b));

    std::vector<float> out(static_cast<size_t>(M) * N, 0.0f);
    float max_d16 = 0.0f;
    gdn_host_matmul_fp16_cross_ref(A.data(), B.data(), M, N, K, sA, sB, out.data(), &max_d16);

    double num = 0.0, den = 0.0;
    bool all_finite = true;
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            double ref = 0.0;
            for (int k = 0; k < K; ++k) {
                ref += static_cast<double>(A[static_cast<size_t>(m) * K + k]) *
                       static_cast<double>(B[static_cast<size_t>(k) * N + n]);
            }
            const float got = out[static_cast<size_t>(m) * N + n];
            if (!std::isfinite(got)) all_finite = false;
            const double diff = static_cast<double>(got) - ref;
            num += diff * diff;
            den += ref * ref;
        }
    }
    const double rel = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    std::fprintf(stderr, "  [cpu-stress] %-14s rel_l2=%.3e max_d16=%.2f finite=%d\n",
                 label, rel, max_d16, all_finite ? 1 : 0);
    check(all_finite, label);
    check(max_d16 <= kGdnCrossMaxStepBound, "max |d16| <= 16,384 (zero FP16 overflow)");
    check(rel <= 1e-4, "FP16-acc cross-term relative L2 error <= 1e-4 vs FP64 oracle");
}

void test_stress_regimes() {
    run_stress_matmul_case("normal",        32, 32, 128,   1.0f,    1.0f, true,  false, 101u);
    run_stress_matmul_case("state-big",     32, 32, 128,   1.0f, 1000.0f, true,  false, 202u);
    run_stress_matmul_case("v-x50",         32, 32,  32,  50.0f,   50.0f, false, false, 303u);
    run_stress_matmul_case("coherent-keys", 32, 32, 128,   1.0f,  100.0f, true,  true,  404u);
}

}  // namespace

int main() {
    test_env_defaults();
    test_overflow_bound_and_fp16_roundtrip();
    test_base2_sfu_gates_and_base_e_abi();
    test_stress_regimes();

    if (g_fail != 0) {
        std::fprintf(stderr, "agx_gdn_tc_fp16_cross_test: FAILED (%d failures)\n", g_fail);
        return 1;
    }
    std::fprintf(stderr, "agx_gdn_tc_fp16_cross_test: PASS (all FP16-cross & base-2 SFU CPU checks)\n");
    return 0;
}
