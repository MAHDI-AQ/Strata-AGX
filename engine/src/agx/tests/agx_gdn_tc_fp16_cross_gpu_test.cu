// src/agx/tests/agx_gdn_tc_fp16_cross_gpu_test.cu - Live CUDA GPU parity, odd-tail dual-canary,
// 4-regime stress (`normal`, `state-big`, `v-x50`, `coherent-keys`), and Cold-L2 ABBA benchmark
// for `STRATA_GDN_TC_FP16_CROSS=1` and `STRATA_GDN_TC_BASE2_EX2=1`.
//
// Honors `STRATA_TEST_QUICK_SAN=1` for fast compute-sanitizer memcheck/racecheck/initcheck/synccheck.

#include "strata/agx/gdn_tc_fp16_cross.hpp"
#include "strata/core/geometry.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr int kS   = static_cast<int>(strata::core::kCompiledGeometry.ssm_state_size);    // 128
constexpr int kHK  = static_cast<int>(strata::core::kCompiledGeometry.ssm_k_heads);       // 16
constexpr int kHV  = static_cast<int>(strata::core::kCompiledGeometry.ssm_v_heads);       // 32
constexpr int kC   = static_cast<int>(strata::core::kCompiledGeometry.ssm_conv_channels); // 8192
constexpr int kGCH = 32;
constexpr uint32_t kCanaryHead = 0xDEADBEEFu;
constexpr uint32_t kCanaryTail = 0xCAFEBABEu;
constexpr size_t   kCanaryPad  = 64u;

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_fail;
    }
}

bool quick_san_mode() {
    const char* v = std::getenv("STRATA_TEST_QUICK_SAN");
    return v != nullptr && std::atoi(v) != 0;
}

template <typename T>
struct GuardedBuf {
    T*     raw   = nullptr;
    size_t count = 0;

    bool alloc(size_t n) {
        count = n;
        const size_t total = n + 2u * kCanaryPad;
        if (cudaMalloc(reinterpret_cast<void**>(&raw), total * sizeof(T)) != cudaSuccess) {
            raw = nullptr;
            return false;
        }
        std::vector<T> head_pad(kCanaryPad), tail_pad(kCanaryPad);
        for (size_t i = 0; i < kCanaryPad; ++i) {
            uint32_t ch = kCanaryHead, ct = kCanaryTail;
            std::memset(&head_pad[i], 0, sizeof(T));
            std::memset(&tail_pad[i], 0, sizeof(T));
            std::memcpy(&head_pad[i], &ch, std::min(sizeof(T), sizeof(ch)));
            std::memcpy(&tail_pad[i], &ct, std::min(sizeof(T), sizeof(ct)));
        }
        if (cudaMemcpy(raw, head_pad.data(), kCanaryPad * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(raw + kCanaryPad + n, tail_pad.data(), kCanaryPad * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemset(raw + kCanaryPad, 0, n * sizeof(T)) != cudaSuccess ||
            cudaStreamSynchronize(nullptr) != cudaSuccess) {
            (void) cudaFree(raw);
            raw = nullptr;
            return false;
        }
        return true;
    }

    T* ptr() const { return raw ? (raw + kCanaryPad) : nullptr; }

    bool verify_canaries(const char* name) const {
        if (!raw) return false;
        std::vector<T> head_pad(kCanaryPad), tail_pad(kCanaryPad);
        if (cudaMemcpy(head_pad.data(), raw, kCanaryPad * sizeof(T), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(tail_pad.data(), raw + kCanaryPad + count, kCanaryPad * sizeof(T), cudaMemcpyDeviceToHost) != cudaSuccess) {
            std::fprintf(stderr, "[FAIL] Canary D2H failed on %s\n", name);
            return false;
        }
        for (size_t i = 0; i < kCanaryPad; ++i) {
            uint32_t exp_h = kCanaryHead, exp_t = kCanaryTail;
            uint32_t got_h = 0u, got_t = 0u;
            std::memcpy(&got_h, &head_pad[i], std::min(sizeof(T), sizeof(got_h)));
            std::memcpy(&got_t, &tail_pad[i], std::min(sizeof(T), sizeof(got_t)));
            const uint32_t mask = (sizeof(T) >= 4) ? 0xffffffffu : ((1u << (sizeof(T) * 8u)) - 1u);
            if ((got_h & mask) != (exp_h & mask) || (got_t & mask) != (exp_t & mask)) {
                std::fprintf(stderr, "[FAIL] Canary clobbered on %s at pad idx=%zu\n", name, i);
                return false;
            }
        }
        return true;
    }

    ~GuardedBuf() {
        if (raw) (void) cudaFree(raw);
    }
};

// Exact FP64 CPU GDN recurrence reference for a subset of value heads (`0..n_check_vh-1`).
void gdn_cpu_fp64_reference(const std::vector<float>& h_in,
                            const std::vector<float>& gate_in,
                            const std::vector<float>& beta_in,
                            const std::vector<float>& s0_in,
                            int T,
                            int n_check_vh,
                            std::vector<double>& y_ref,
                            std::vector<double>& s_ref) {
    const size_t rs = static_cast<size_t>(kHV) * kS;
    s_ref.assign(static_cast<size_t>(kS) * rs, 0.0);
    for (size_t i = 0; i < s0_in.size(); ++i) s_ref[i] = static_cast<double>(s0_in[i]);
    y_ref.assign(static_cast<size_t>(T) * rs, 0.0);
    const double out_scale = 1.0 / std::sqrt(static_cast<double>(kS));

    for (int vh = 0; vh < n_check_vh; ++vh) {
        const int qh = vh % kHK;
        std::vector<double> S(static_cast<size_t>(kS) * kS, 0.0);
        for (int r = 0; r < kS; ++r) {
            for (int c = 0; c < kS; ++c) {
                S[static_cast<size_t>(r) * kS + c] =
                    s_ref[static_cast<size_t>(r) * rs + static_cast<size_t>(vh) * kS + c];
            }
        }
        std::vector<double> kv(kS, 0.0);
        for (int t = 0; t < T; ++t) {
            const double decay = std::exp(static_cast<double>(gate_in[static_cast<size_t>(t) * kHV + vh]));
            const double bt    = static_cast<double>(beta_in[static_cast<size_t>(t) * kHV + vh]);
            const float* qrow  = &h_in[static_cast<size_t>(t) * kC + static_cast<size_t>(qh) * kS];
            const float* krow  = &h_in[static_cast<size_t>(t) * kC + static_cast<size_t>(kHK + qh) * kS];
            const float* vrow  = &h_in[static_cast<size_t>(t) * kC + static_cast<size_t>(2 * kHK + vh) * kS];
            for (int c = 0; c < kS; ++c) {
                double sum = 0.0;
                for (int r = 0; r < kS; ++r) {
                    S[static_cast<size_t>(r) * kS + c] *= decay;
                    sum += static_cast<double>(krow[r]) * S[static_cast<size_t>(r) * kS + c];
                }
                kv[static_cast<size_t>(c)] = bt * (static_cast<double>(vrow[c]) - sum);
            }
            for (int r = 0; r < kS; ++r) {
                const double kr = static_cast<double>(krow[r]);
                for (int c = 0; c < kS; ++c) {
                    S[static_cast<size_t>(r) * kS + c] += kr * kv[static_cast<size_t>(c)];
                }
            }
            for (int c = 0; c < kS; ++c) {
                double o = 0.0;
                for (int r = 0; r < kS; ++r) {
                    o += static_cast<double>(qrow[r]) * S[static_cast<size_t>(r) * kS + c];
                }
                y_ref[static_cast<size_t>(t) * rs + static_cast<size_t>(vh) * kS + c] = o * out_scale;
            }
        }
        for (int r = 0; r < kS; ++r) {
            for (int c = 0; c < kS; ++c) {
                s_ref[static_cast<size_t>(r) * rs + static_cast<size_t>(vh) * kS + c] =
                    S[static_cast<size_t>(r) * kS + c];
            }
        }
    }
}

void test_gdn_gates_gpu(cudaStream_t cs) {
    const int64_t T = 129;  // odd tail
    std::mt19937 rng(17u);
    std::uniform_real_distribution<float> dist(-25.0f, 25.0f);
    std::vector<float> h_ab(static_cast<size_t>(T) * 2 * kHV);
    std::vector<float> h_dt(kHV), h_sa(kHV);
    for (float& x : h_ab) x = dist(rng);
    for (int h = 0; h < kHV; ++h) {
        h_dt[h] = -1.0f + 0.05f * static_cast<float>(h);
        h_sa[h] = -0.02f - 0.005f * static_cast<float>(h % 8);
    }

    GuardedBuf<float> d_ab, d_dt, d_sa, d_g_ref, d_b_ref, d_g_sfu, d_b_sfu, d_g_log2, d_b_log2;
    check(d_ab.alloc(h_ab.size()) && d_dt.alloc(kHV) && d_sa.alloc(kHV) &&
          d_g_ref.alloc(static_cast<size_t>(T) * kHV) && d_b_ref.alloc(static_cast<size_t>(T) * kHV) &&
          d_g_sfu.alloc(static_cast<size_t>(T) * kHV) && d_b_sfu.alloc(static_cast<size_t>(T) * kHV) &&
          d_g_log2.alloc(static_cast<size_t>(T) * kHV) && d_b_log2.alloc(static_cast<size_t>(T) * kHV),
          "Alloc gates buffers");
    check(cudaMemcpy(d_ab.ptr(), h_ab.data(), h_ab.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
          cudaMemcpy(d_dt.ptr(), h_dt.data(), h_dt.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
          cudaMemcpy(d_sa.ptr(), h_sa.data(), h_sa.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
          cudaStreamSynchronize(nullptr) == cudaSuccess,
          "Gates H2D copy");

    check(strata::agx::cuda::run_gdn_gates4_agx_for_test(d_ab.ptr(), d_dt.ptr(), d_sa.ptr(), d_g_ref.ptr(), d_b_ref.ptr(), T, false, false, cs),
          "Run gdn_gates4 ref");
    check(strata::agx::cuda::run_gdn_gates4_agx_for_test(d_ab.ptr(), d_dt.ptr(), d_sa.ptr(), d_g_sfu.ptr(), d_b_sfu.ptr(), T, true, false, cs),
          "Run gdn_gates4 SFU base-e");
    check(strata::agx::cuda::run_gdn_gates4_agx_for_test(d_ab.ptr(), d_dt.ptr(), d_sa.ptr(), d_g_log2.ptr(), d_b_log2.ptr(), T, true, true, cs),
          "Run gdn_gates4 SFU pre-scaled log2");
    check(cudaGetLastError() == cudaSuccess && cudaStreamSynchronize(cs) == cudaSuccess, "Gates sync");

    check(d_ab.verify_canaries("ab") && d_dt.verify_canaries("dt") && d_sa.verify_canaries("ssm_a") &&
          d_g_sfu.verify_canaries("gate_sfu") && d_b_sfu.verify_canaries("beta_sfu") &&
          d_g_log2.verify_canaries("gate_log2"), "Gates odd-tail dual canaries intact");

    std::vector<float> g_ref(static_cast<size_t>(T) * kHV), g_sfu(g_ref.size()), g_log2(g_ref.size());
    std::vector<float> b_ref(g_ref.size()), b_sfu(g_ref.size());
    check(cudaMemcpy(g_ref.data(), d_g_ref.ptr(), g_ref.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
          cudaMemcpy(g_sfu.data(), d_g_sfu.ptr(), g_sfu.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
          cudaMemcpy(g_log2.data(), d_g_log2.ptr(), g_log2.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
          cudaMemcpy(b_ref.data(), d_b_ref.ptr(), b_ref.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
          cudaMemcpy(b_sfu.data(), d_b_sfu.ptr(), b_sfu.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
          "Gates D2H copy");

    double max_g_err = 0.0, max_b_err = 0.0, max_l2_err = 0.0;
    for (size_t i = 0; i < g_ref.size(); ++i) {
        check(std::isfinite(g_sfu[i]) && std::isfinite(b_sfu[i]) && std::isfinite(g_log2[i]), "Gates outputs finite");
        const double ge = std::fabs(static_cast<double>(g_sfu[i]) - static_cast<double>(g_ref[i])) /
                          std::max(1.0, std::fabs(static_cast<double>(g_ref[i])));
        const double be = std::fabs(static_cast<double>(b_sfu[i]) - static_cast<double>(b_ref[i]));
        const double l2e = std::fabs(static_cast<double>(g_log2[i]) -
                                     static_cast<double>(g_ref[i]) * static_cast<double>(strata::agx::kGdnLog2E)) /
                           std::max(1.0, std::fabs(static_cast<double>(g_ref[i])));
        max_g_err  = std::max(max_g_err, ge);
        max_b_err  = std::max(max_b_err, be);
        max_l2_err = std::max(max_l2_err, l2e);
    }
    std::fprintf(stderr, "  [gpu-gates] odd T=%lld max_gate_rel=%.3e max_beta_abs=%.3e max_log2_rel=%.3e\n",
                 static_cast<long long>(T), max_g_err, max_b_err, max_l2_err);
    check(max_g_err < 1e-5, "gdn_gates4 SFU base-e rel err < 1e-5");
    check(max_b_err < 2e-6, "gdn_gates4 SFU sigmoid abs err < 2e-6");
    check(max_l2_err < 1e-5, "gdn_gates4 SFU pre-scaled log2 rel err < 1e-5");
}

void run_gpu_stress_case(const char* label,
                         int T,
                         int np,
                         float s0_scale,
                         float v_scale,
                         bool coherent,
                         uint32_t seed,
                         cudaStream_t cs) {
    const int nch = (T + kGCH - 1) / kGCH;
    const size_t rs = static_cast<size_t>(kHV) * kS;

    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> gd(-0.15f, -0.01f);
    std::uniform_real_distribution<float> bd(0.05f, 0.90f);

    std::vector<float> h_in(static_cast<size_t>(T) * kC, 0.0f);
    std::vector<float> base_k(static_cast<size_t>(kHK) * kS);
    for (float& x : base_k) x = nd(rng);

    for (int t = 0; t < T; ++t) {
        for (int qh = 0; qh < kHK; ++qh) {
            double sq_q = 0.0, sq_k = 0.0;
            for (int r = 0; r < kS; ++r) {
                const float qv = coherent ? (base_k[qh * kS + r] + 0.05f * nd(rng)) : nd(rng);
                const float kv = coherent ? (base_k[qh * kS + r] + 0.05f * nd(rng)) : nd(rng);
                h_in[static_cast<size_t>(t) * kC + qh * kS + r] = qv;
                h_in[static_cast<size_t>(t) * kC + (kHK + qh) * kS + r] = kv;
                sq_q += static_cast<double>(qv) * qv;
                sq_k += static_cast<double>(kv) * kv;
            }
            const float iq = static_cast<float>(1.0 / std::sqrt(sq_q + 1e-12));
            const float ik = static_cast<float>(1.0 / std::sqrt(sq_k + 1e-12));
            for (int r = 0; r < kS; ++r) {
                h_in[static_cast<size_t>(t) * kC + qh * kS + r] *= iq;
                h_in[static_cast<size_t>(t) * kC + (kHK + qh) * kS + r] *= ik;
            }
        }
        for (int vh = 0; vh < kHV; ++vh) {
            for (int r = 0; r < kS; ++r) {
                h_in[static_cast<size_t>(t) * kC + (2 * kHK + vh) * kS + r] = v_scale * nd(rng);
            }
        }
    }

    std::vector<float> gate_in(static_cast<size_t>(T) * kHV);
    std::vector<float> beta_in(static_cast<size_t>(T) * kHV);
    for (size_t i = 0; i < gate_in.size(); ++i) {
        gate_in[i] = gd(rng);
        beta_in[i] = bd(rng);
    }
    std::vector<float> s0(static_cast<size_t>(kS) * rs);
    for (float& x : s0) x = s0_scale * nd(rng);

    GuardedBuf<float> d_h, d_gate, d_beta, d_te, d_s_ref, d_s_opt, d_y_ref, d_y_opt;
    GuardedBuf<uint16_t> d_ti, d_kq, d_pi;
    GuardedBuf<float4> d_sc;

    check(d_h.alloc(h_in.size()) && d_gate.alloc(gate_in.size()) && d_beta.alloc(beta_in.size()) &&
          d_ti.alloc(static_cast<size_t>(nch) * kHV * 2 * kGCH * kGCH) &&
          d_te.alloc(static_cast<size_t>(nch) * kHV) &&
          d_sc.alloc(static_cast<size_t>(nch) * kHV * kGCH) &&
          d_kq.alloc(static_cast<size_t>(nch) * kHK * 4 * kGCH * kS) &&
          d_pi.alloc(static_cast<size_t>(nch) * kHV * 2 * kGCH * kGCH) &&
          d_s_ref.alloc(s0.size()) && d_s_opt.alloc(s0.size()) &&
          d_y_ref.alloc(static_cast<size_t>(T) * rs) && d_y_opt.alloc(static_cast<size_t>(T) * rs),
          "Alloc GDN TC GPU stress buffers");

    check(cudaMemcpy(d_h.ptr(), h_in.data(), h_in.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
          cudaMemcpy(d_gate.ptr(), gate_in.data(), gate_in.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
          cudaMemcpy(d_beta.ptr(), beta_in.data(), beta_in.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
          cudaMemcpy(d_s_ref.ptr(), s0.data(), s0.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
          cudaMemcpy(d_s_opt.ptr(), s0.data(), s0.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
          cudaStreamSynchronize(nullptr) == cudaSuccess,
          "Stress H2D copy");

    // Reference: FP32-acc split-FP16 + libm expf.
    check(strata::agx::cuda::run_gdn_tc_prep_agx_for_test(
              d_h.ptr(), d_gate.ptr(), d_beta.ptr(), d_ti.ptr(), d_te.ptr(), d_sc.ptr(), d_kq.ptr(), d_pi.ptr(),
              0, nch, T, np, /*base2_ex2=*/false, /*fp16_cross=*/false, cs),
          "Prep ref");
    check(strata::agx::cuda::run_gdn_tc_scan_8c_agx_for_test(
              d_s_ref.ptr(), d_h.ptr(), d_ti.ptr(), d_te.ptr(), d_sc.ptr(), d_kq.ptr(), d_pi.ptr(), d_y_ref.ptr(),
              0, nch, T, np, /*fp16_cross=*/false, cs),
          "Scan ref");

    // Candidate: FP16-acc cross-terms (2^-10 per-k16 fold) + Base-2 MUFU.EX2.
    check(strata::agx::cuda::run_gdn_tc_prep_agx_for_test(
              d_h.ptr(), d_gate.ptr(), d_beta.ptr(), d_ti.ptr(), d_te.ptr(), d_sc.ptr(), d_kq.ptr(), d_pi.ptr(),
              0, nch, T, np, /*base2_ex2=*/true, /*fp16_cross=*/true, cs),
          "Prep fp16_cross + base2_ex2");
    check(strata::agx::cuda::run_gdn_tc_scan_8c_agx_for_test(
              d_s_opt.ptr(), d_h.ptr(), d_ti.ptr(), d_te.ptr(), d_sc.ptr(), d_kq.ptr(), d_pi.ptr(), d_y_opt.ptr(),
              0, nch, T, np, /*fp16_cross=*/true, cs),
          "Scan fp16_cross");
    check(cudaGetLastError() == cudaSuccess && cudaStreamSynchronize(cs) == cudaSuccess, "Stress sync");

    check(d_h.verify_canaries("h") && d_gate.verify_canaries("gate") && d_beta.verify_canaries("beta") &&
          d_ti.verify_canaries("ti") && d_te.verify_canaries("te") && d_sc.verify_canaries("sc") &&
          d_kq.verify_canaries("kq") && d_pi.verify_canaries("pi") &&
          d_s_ref.verify_canaries("state_ref") && d_y_ref.verify_canaries("out_ref") &&
          d_s_opt.verify_canaries("state") && d_y_opt.verify_canaries("out"),
          "Dual canaries intact after prep + scan");

    std::vector<float> y_ref(static_cast<size_t>(T) * rs), y_opt(y_ref.size());
    std::vector<float> s_ref(s0.size()), s_opt(s0.size());
    check(cudaMemcpy(y_ref.data(), d_y_ref.ptr(), y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
          cudaMemcpy(y_opt.data(), d_y_opt.ptr(), y_opt.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
          cudaMemcpy(s_ref.data(), d_s_ref.ptr(), s_ref.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
          cudaMemcpy(s_opt.data(), d_s_opt.ptr(), s_opt.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
          "Stress D2H copy");

    double y_num = 0.0, y_den = 0.0, s_num = 0.0, s_den = 0.0;
    bool all_finite = true;
    for (size_t i = 0; i < y_ref.size(); ++i) {
        if (!std::isfinite(y_opt[i])) all_finite = false;
        const double d = static_cast<double>(y_opt[i]) - static_cast<double>(y_ref[i]);
        y_num += d * d;
        y_den += static_cast<double>(y_ref[i]) * static_cast<double>(y_ref[i]);
    }
    for (size_t i = 0; i < s_ref.size(); ++i) {
        if (!std::isfinite(s_opt[i])) all_finite = false;
        const double d = static_cast<double>(s_opt[i]) - static_cast<double>(s_ref[i]);
        s_num += d * d;
        s_den += static_cast<double>(s_ref[i]) * static_cast<double>(s_ref[i]);
    }
    const double y_rel_vs_ref = std::sqrt(y_num / std::max(1e-30, y_den));
    const double s_rel_vs_ref = std::sqrt(s_num / std::max(1e-30, s_den));

    // Also verify heads 0..1 against exact FP64 CPU recurrence oracle when np == 3.
    double y_rel_fp64 = 0.0, s_rel_fp64 = 0.0;
    if (np == 3 && T <= 129) {
        std::vector<double> y64, s64;
        gdn_cpu_fp64_reference(h_in, gate_in, beta_in, s0, T, 2, y64, s64);
        double yn = 0.0, yd = 0.0, sn = 0.0, sd = 0.0;
        for (int t = 0; t < T; ++t) {
            for (int vh = 0; vh < 2; ++vh) {
                for (int c = 0; c < kS; ++c) {
                    const size_t idx = static_cast<size_t>(t) * rs + static_cast<size_t>(vh) * kS + c;
                    const double d = static_cast<double>(y_opt[idx]) - y64[idx];
                    yn += d * d;
                    yd += y64[idx] * y64[idx];
                }
            }
        }
        for (int r = 0; r < kS; ++r) {
            for (int vh = 0; vh < 2; ++vh) {
                for (int c = 0; c < kS; ++c) {
                    const size_t idx = static_cast<size_t>(r) * rs + static_cast<size_t>(vh) * kS + c;
                    const double d = static_cast<double>(s_opt[idx]) - s64[idx];
                    sn += d * d;
                    sd += s64[idx] * s64[idx];
                }
            }
        }
        y_rel_fp64 = std::sqrt(yn / std::max(1e-30, yd));
        s_rel_fp64 = std::sqrt(sn / std::max(1e-30, sd));
    }

    std::fprintf(stderr,
                 "  [gpu-stress] %-14s T=%3d np=%d finite=%d vs_fp32(y=%.3e s=%.3e) vs_fp64(y=%.3e s=%.3e)\n",
                 label, T, np, all_finite ? 1 : 0, y_rel_vs_ref, s_rel_vs_ref, y_rel_fp64, s_rel_fp64);
    check(all_finite, "All GPU outputs finite");
    check(y_rel_vs_ref <= 1e-4 && s_rel_vs_ref <= 1e-4, "FP16-cross+base2 rel err <= 1e-4 vs FP32-acc ref");
    if (np == 3 && T <= 129) {
        check(y_rel_fp64 <= 1e-4 && s_rel_fp64 <= 1e-4, "FP16-cross+base2 rel err <= 1e-4 vs FP64 oracle");
    }
}

void test_fused_norm_ld16_gpu(int64_t req_ld16, bool out_bf16, cudaStream_t cs, int T = 65) {
    const int nch = (T + kGCH - 1) / kGCH;
    const size_t rs = static_cast<size_t>(kHV) * kS;
    const int64_t eff_ld16 = (req_ld16 > 0) ? req_ld16 : static_cast<int64_t>(rs);
    const float eps = 1e-6f;

    std::mt19937 rng(out_bf16 ? 909u : 808u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> gd(-0.12f, -0.01f);
    std::uniform_real_distribution<float> bd(0.10f, 0.85f);

    std::vector<float> h_in(static_cast<size_t>(T) * kC, 0.0f);
    for (int t = 0; t < T; ++t) {
        for (int qh = 0; qh < kHK; ++qh) {
            double sq_q = 0.0, sq_k = 0.0;
            for (int r = 0; r < kS; ++r) {
                const float qv = nd(rng), kv = nd(rng);
                h_in[static_cast<size_t>(t) * kC + qh * kS + r] = qv;
                h_in[static_cast<size_t>(t) * kC + (kHK + qh) * kS + r] = kv;
                sq_q += static_cast<double>(qv) * qv;
                sq_k += static_cast<double>(kv) * kv;
            }
            const float iq = static_cast<float>(1.0 / std::sqrt(sq_q + 1e-12));
            const float ik = static_cast<float>(1.0 / std::sqrt(sq_k + 1e-12));
            for (int r = 0; r < kS; ++r) {
                h_in[static_cast<size_t>(t) * kC + qh * kS + r] *= iq;
                h_in[static_cast<size_t>(t) * kC + (kHK + qh) * kS + r] *= ik;
            }
        }
        for (int vh = 0; vh < kHV; ++vh) {
            for (int r = 0; r < kS; ++r) {
                h_in[static_cast<size_t>(t) * kC + (2 * kHK + vh) * kS + r] = nd(rng);
            }
        }
    }
    std::vector<float> gate_in(static_cast<size_t>(T) * kHV), beta_in(static_cast<size_t>(T) * kHV);
    std::vector<float> s0(static_cast<size_t>(kS) * rs), z_in(static_cast<size_t>(T) * rs), gamma_in(kS);
    for (size_t i = 0; i < gate_in.size(); ++i) { gate_in[i] = gd(rng); beta_in[i] = bd(rng); }
    for (float& x : s0) x = nd(rng);
    for (float& x : z_in) x = nd(rng);
    for (int i = 0; i < kS; ++i) gamma_in[i] = 0.5f + 0.01f * static_cast<float>(i);

    GuardedBuf<float> d_h, d_gate, d_beta, d_te, d_s_ref, d_s_fn, d_y_ref, d_y_scr, d_z, d_gamma;
    GuardedBuf<uint16_t> d_ti, d_kq, d_pi, d_y16;
    GuardedBuf<float4> d_sc;

    check(d_h.alloc(h_in.size()) && d_gate.alloc(gate_in.size()) && d_beta.alloc(beta_in.size()) &&
          d_ti.alloc(static_cast<size_t>(nch) * kHV * 2 * kGCH * kGCH) &&
          d_te.alloc(static_cast<size_t>(nch) * kHV) &&
          d_sc.alloc(static_cast<size_t>(nch) * kHV * kGCH) &&
          d_kq.alloc(static_cast<size_t>(nch) * kHK * 4 * kGCH * kS) &&
          d_pi.alloc(static_cast<size_t>(nch) * kHV * 2 * kGCH * kGCH) &&
          d_s_ref.alloc(s0.size()) && d_s_fn.alloc(s0.size()) &&
          d_y_ref.alloc(static_cast<size_t>(T) * rs) &&
          d_y_scr.alloc(static_cast<size_t>(nch) * kGCH * rs) &&
          d_z.alloc(z_in.size()) && d_gamma.alloc(gamma_in.size()) &&
          d_y16.alloc(static_cast<size_t>(T) * static_cast<size_t>(eff_ld16)),
          "Alloc fused-norm buffers");

    // Pre-fill y16 with sentinel 0xBEEF to verify pad columns beyond rs stay untouched.
    std::vector<uint16_t> y16_init(static_cast<size_t>(T) * static_cast<size_t>(eff_ld16), 0xBEEFu);
    check(cudaMemcpy(d_h.ptr(), h_in.data(), h_in.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
          cudaMemcpy(d_gate.ptr(), gate_in.data(), gate_in.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
          cudaMemcpy(d_beta.ptr(), beta_in.data(), beta_in.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
          cudaMemcpy(d_s_ref.ptr(), s0.data(), s0.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
          cudaMemcpy(d_s_fn.ptr(), s0.data(), s0.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
          cudaMemcpy(d_z.ptr(), z_in.data(), z_in.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
          cudaMemcpy(d_gamma.ptr(), gamma_in.data(), gamma_in.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
          cudaMemcpy(d_y16.ptr(), y16_init.data(), y16_init.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess &&
          cudaStreamSynchronize(nullptr) == cudaSuccess,
          "Fused-norm H2D copy");

    check(strata::agx::cuda::run_gdn_tc_prep_agx_for_test(
              d_h.ptr(), d_gate.ptr(), d_beta.ptr(), d_ti.ptr(), d_te.ptr(), d_sc.ptr(), d_kq.ptr(), d_pi.ptr(),
              0, nch, T, 3, true, true, cs),
          "Prep for fused-norm test");
    check(strata::agx::cuda::run_gdn_tc_scan_8c_agx_for_test(
              d_s_ref.ptr(), d_h.ptr(), d_ti.ptr(), d_te.ptr(), d_sc.ptr(), d_kq.ptr(), d_pi.ptr(), d_y_ref.ptr(),
              0, nch, T, 3, true, cs),
          "Standalone FP16-cross scan ref");
    check(strata::agx::cuda::run_gdn_tc_scan_8c_fused_norm_agx_for_test(
              d_s_fn.ptr(), d_h.ptr(), d_ti.ptr(), d_te.ptr(), d_sc.ptr(), d_kq.ptr(), d_pi.ptr(), d_y_scr.ptr(),
              d_z.ptr(), d_gamma.ptr(), eps, d_y16.ptr(), req_ld16, out_bf16, true, 0, nch, T, 3, cs),
          "Fused-norm FP16-cross scan");
    check(cudaGetLastError() == cudaSuccess && cudaStreamSynchronize(cs) == cudaSuccess, "Fused-norm sync");

    check(d_y16.verify_canaries("y16") && d_y_scr.verify_canaries("y_scr") && d_s_fn.verify_canaries("state_fn"),
          "Fused-norm dual canaries intact");

    std::vector<float> y_ref(static_cast<size_t>(T) * rs);
    std::vector<uint16_t> y16_got(y16_init.size());
    check(cudaMemcpy(y_ref.data(), d_y_ref.ptr(), y_ref.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
          cudaMemcpy(y16_got.data(), d_y16.ptr(), y16_got.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess,
          "Fused-norm D2H copy");

    double num = 0.0, den = 0.0;
    bool pad_ok = true;
    for (int t = 0; t < T; ++t) {
        for (int vh = 0; vh < kHV; ++vh) {
            double ss = 0.0;
            for (int c = 0; c < kS; ++c) {
                const double o = static_cast<double>(y_ref[static_cast<size_t>(t) * rs + static_cast<size_t>(vh) * kS + c]);
                ss += o * o;
            }
            const double rn = 1.0 / std::sqrt(ss / static_cast<double>(kS) + static_cast<double>(eps));
            for (int c = 0; c < kS; ++c) {
                const size_t ridx = static_cast<size_t>(t) * rs + static_cast<size_t>(vh) * kS + c;
                const double sig = 1.0 / (1.0 + std::exp(-static_cast<double>(z_in[ridx])));
                const double exp_v = static_cast<double>(y_ref[ridx]) * rn * static_cast<double>(gamma_in[c]) * sig;
                const uint16_t bits = y16_got[static_cast<size_t>(t) * static_cast<size_t>(eff_ld16) + static_cast<size_t>(vh) * kS + c];
                float got_f = 0.0f;
                if (out_bf16) {
                    const uint32_t u = static_cast<uint32_t>(bits) << 16;
                    std::memcpy(&got_f, &u, sizeof(got_f));
                } else {
                    got_f = strata::agx::gdn_host_f16_bits_to_f32(bits);
                }
                const double d = static_cast<double>(got_f) - exp_v;
                num += d * d;
                den += exp_v * exp_v;
            }
        }
        for (int64_t pad = static_cast<int64_t>(rs); pad < eff_ld16; ++pad) {
            if (y16_got[static_cast<size_t>(t) * static_cast<size_t>(eff_ld16) + static_cast<size_t>(pad)] != 0xBEEFu) {
                pad_ok = false;
            }
        }
    }
    const double rel = std::sqrt(num / std::max(1e-30, den));
    const double tol = out_bf16 ? 5e-3 : 5e-4;
    std::fprintf(stderr, "  [gpu-fused-norm] T=%d req_ld16=%lld bf16=%d pad_ok=%d rel_l2=%.3e\n",
                 T, static_cast<long long>(req_ld16), out_bf16 ? 1 : 0, pad_ok ? 1 : 0, rel);
    check(pad_ok, "Fused-norm pad columns untouched");
    check(rel <= tol, "Fused-norm y16 matches standalone RMSNorm+SiLU reference");
}

void run_cold_l2_abba_bench(cudaStream_t cs) {
    const int T = 2048;
    const int nch = T / kGCH;
    const size_t rs = static_cast<size_t>(kHV) * kS;

    // 96 MiB L2 flush scratch (exceeds AD102 72 MiB L2).
    void* l2_flush = nullptr;
    constexpr size_t kFlushBytes = size_t(96) << 20;
    if (cudaMalloc(&l2_flush, kFlushBytes) != cudaSuccess) return;

    GuardedBuf<float> d_h, d_gate, d_beta, d_te, d_s, d_y;
    GuardedBuf<uint16_t> d_ti, d_kq, d_pi;
    GuardedBuf<float4> d_sc;
    if (!d_h.alloc(static_cast<size_t>(T) * kC) || !d_gate.alloc(static_cast<size_t>(T) * kHV) ||
        !d_beta.alloc(static_cast<size_t>(T) * kHV) ||
        !d_ti.alloc(static_cast<size_t>(nch) * kHV * 2 * kGCH * kGCH) ||
        !d_te.alloc(static_cast<size_t>(nch) * kHV) ||
        !d_sc.alloc(static_cast<size_t>(nch) * kHV * kGCH) ||
        !d_kq.alloc(static_cast<size_t>(nch) * kHK * 4 * kGCH * kS) ||
        !d_pi.alloc(static_cast<size_t>(nch) * kHV * 2 * kGCH * kGCH) ||
        !d_s.alloc(static_cast<size_t>(kS) * rs) || !d_y.alloc(static_cast<size_t>(T) * rs)) {
        (void) cudaFree(l2_flush);
        return;
    }

    // Seed realistic non-zero inputs so Cold-L2 ABBA exercises dynamic scaling & normal/subnormal paths.
    {
        std::mt19937 rng(777u);
        std::normal_distribution<float> nd(0.0f, 0.25f);
        std::uniform_real_distribution<float> gd(-0.10f, -0.01f);
        std::uniform_real_distribution<float> bd(0.10f, 0.85f);
        std::vector<float> h_h(static_cast<size_t>(T) * kC);
        std::vector<float> h_g(static_cast<size_t>(T) * kHV);
        std::vector<float> h_b(static_cast<size_t>(T) * kHV);
        std::vector<float> h_s(static_cast<size_t>(kS) * rs);
        for (float& x : h_h) x = nd(rng);
        for (float& x : h_g) x = gd(rng);
        for (float& x : h_b) x = bd(rng);
        for (float& x : h_s) x = nd(rng);
        check(cudaMemcpy(d_h.ptr(), h_h.data(), h_h.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(d_gate.ptr(), h_g.data(), h_g.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(d_beta.ptr(), h_b.data(), h_b.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(d_s.ptr(), h_s.data(), h_s.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaStreamSynchronize(nullptr) == cudaSuccess,
              "Bench H2D copy");
    }

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    check(cudaEventCreate(&ev0) == cudaSuccess && cudaEventCreate(&ev1) == cudaSuccess, "Bench event create");

    auto measure = [&](bool opt) -> float {
        check(cudaMemsetAsync(l2_flush, 0xA5, kFlushBytes, cs) == cudaSuccess, "Bench L2 flush");
        check(cudaEventRecord(ev0, cs) == cudaSuccess, "Bench ev0 record");
        check(strata::agx::cuda::run_gdn_tc_prep_agx_for_test(
                  d_h.ptr(), d_gate.ptr(), d_beta.ptr(), d_ti.ptr(), d_te.ptr(), d_sc.ptr(), d_kq.ptr(), d_pi.ptr(),
                  0, nch, T, 3, opt, opt, cs),
              "Bench prep");
        check(strata::agx::cuda::run_gdn_tc_scan_8c_agx_for_test(
                  d_s.ptr(), d_h.ptr(), d_ti.ptr(), d_te.ptr(), d_sc.ptr(), d_kq.ptr(), d_pi.ptr(), d_y.ptr(),
                  0, nch, T, 3, opt, cs),
              "Bench scan");
        check(cudaEventRecord(ev1, cs) == cudaSuccess, "Bench ev1 record");
        check(cudaEventSynchronize(ev1) == cudaSuccess, "Bench ev1 sync");
        float ms = 0.0f;
        check(cudaEventElapsedTime(&ms, ev0, ev1) == cudaSuccess, "Bench elapsed time");
        return ms;
    };

    // Warmup
    (void) measure(false);
    (void) measure(true);

    // Cold-L2 ABBA interleaved measurement (8 pairs).
    std::vector<float> a_ms, b_ms;
    for (int it = 0; it < 4; ++it) {
        a_ms.push_back(measure(false));
        b_ms.push_back(measure(true));
        b_ms.push_back(measure(true));
        a_ms.push_back(measure(false));
    }
    std::sort(a_ms.begin(), a_ms.end());
    std::sort(b_ms.begin(), b_ms.end());
    const float med_a = a_ms[a_ms.size() / 2];
    const float med_b = b_ms[b_ms.size() / 2];
    const float pct = (med_a > 0.0f) ? ((med_a - med_b) / med_a * 100.0f) : 0.0f;
    std::fprintf(stderr, "  [cold-L2 ABBA T=%d np=3] ref_fp32=%.3f ms  opt_fp16cross+b2=%.3f ms  delta=%+.2f%%\n",
                 T, med_a, med_b, pct);

    check(cudaEventDestroy(ev0) == cudaSuccess && cudaEventDestroy(ev1) == cudaSuccess, "Bench event destroy");
    (void) cudaFree(l2_flush);
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        (void) cudaGetLastError();
        std::fprintf(stderr, "agx_gdn_tc_fp16_cross_gpu_test: SKIP (no CUDA device visible)\n");
        return 77;
    }
    int maj = 0, minr = 0;
    cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, 0);
    cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, 0);
    if (maj < 8) {
        std::fprintf(stderr, "agx_gdn_tc_fp16_cross_gpu_test: SKIP (sm_%d%d < sm_80)\n", maj, minr);
        return 77;
    }

    cudaStream_t cs = nullptr;
    check(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking) == cudaSuccess, "Create stream");

    test_gdn_gates_gpu(cs);

    const bool quick = quick_san_mode();
    if (quick) {
        run_gpu_stress_case("odd-tail-33",   33, 3,    1.0f,  1.0f, false, 11u, cs);
        run_gpu_stress_case("state-big-64",  64, 3, 1000.0f,  1.0f, false, 22u, cs);
        test_fused_norm_ld16_gpu(0, false, cs);
    } else {
        run_gpu_stress_case("odd-tail-1",     1, 3,    1.0f,  1.0f, false,  1u, cs);
        run_gpu_stress_case("odd-tail-31",   31, 3,    1.0f,  1.0f, false,  2u, cs);
        run_gpu_stress_case("odd-tail-33",   33, 3,    1.0f,  1.0f, false,  3u, cs);
        run_gpu_stress_case("normal-np3",   128, 3,    1.0f,  1.0f, false, 10u, cs);
        run_gpu_stress_case("normal-np2",   128, 2,    1.0f,  1.0f, false, 11u, cs);
        run_gpu_stress_case("state-big",    128, 3, 1000.0f,  1.0f, false, 20u, cs);
        run_gpu_stress_case("v-x50",        128, 3,    1.0f, 50.0f, false, 30u, cs);
        run_gpu_stress_case("coherent-keys",128, 3,    5.0f,  2.0f, true,  40u, cs);
        run_gpu_stress_case("odd-tail-129", 129, 3,    2.0f,  3.0f, false, 50u, cs);
        test_fused_norm_ld16_gpu(0, false, cs);
        test_fused_norm_ld16_gpu(static_cast<int64_t>(kHV) * kS + 64, true, cs);
        test_fused_norm_ld16_gpu(0, false, cs, 1001);  // nch=32 lockstep + odd tail
        run_cold_l2_abba_bench(cs);
    }

    check(cudaStreamDestroy(cs) == cudaSuccess, "Destroy stream");

    if (g_fail != 0) {
        std::fprintf(stderr, "agx_gdn_tc_fp16_cross_gpu_test: FAILED (%d failures)\n", g_fail);
        return 1;
    }
    std::fprintf(stderr, "agx_gdn_tc_fp16_cross_gpu_test: PASS (sm_%d%d, quick=%d)\n", maj, minr, quick ? 1 : 0);
    return 0;
}
