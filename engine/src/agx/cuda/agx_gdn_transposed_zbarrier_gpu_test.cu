// src/agx/cuda/agx_gdn_transposed_zbarrier_gpu_test.cu - Standalone GPU parity, 30-layer stability,
// fail-closed guard, transpose/.strata-conv round-trip, CUDA Graph replay & Cold-L2 ABBA test for
// FP32 Transposed Zero-Barrier GDN (`STRATA_GDN_STATE_TRANSPOSED=1`).

#define STRATA_Q81_FASTMATH_DIV 1
#include "strata/agx/core_hooks.hpp"
#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/gdn_replay_ssm.hpp"
#include "strata/agx/gdn_transposed_zbarrier.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/fused_gdn.hpp"
#include "strata/kernels/gdn_pairing.hpp"
#include "strata/kernels/native_gdn.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr int kS  = 128;
constexpr int kHK = static_cast<int>(strata::core::kCompiledGeometry.ssm_k_heads);
constexpr int kHV = static_cast<int>(strata::core::kCompiledGeometry.ssm_v_heads);
constexpr int kC  = static_cast<int>(strata::core::kCompiledGeometry.ssm_conv_channels);
constexpr size_t kStateFloats = static_cast<size_t>(kHV) * kS * kS;
constexpr size_t kConvFloats  = 3u * static_cast<size_t>(kC);
constexpr size_t kLayerFloats = kStateFloats + kConvFloats;
constexpr size_t kCanaryBytes = 4096u;
constexpr uint8_t kCanaryPat  = 0xA5u;

#define CK(expr) do { \
    const cudaError_t _e = (expr); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(2); \
    } \
} while (0)

struct CanaryBuf {
    uint8_t* raw = nullptr;
    size_t payload = 0;

    void alloc(size_t bytes) {
        free();
        payload = bytes;
        const size_t total = bytes + 2u * kCanaryBytes;
        CK(cudaMalloc(&raw, total));
        CK(cudaMemset(raw, kCanaryPat, kCanaryBytes));
        CK(cudaMemset(raw + kCanaryBytes + bytes, kCanaryPat, kCanaryBytes));
        CK(cudaMemset(raw + kCanaryBytes, 0, bytes));
    }
    void free() {
        if (raw) { (void) cudaFree(raw); raw = nullptr; payload = 0; }
    }
    void* ptr() const { return raw ? (raw + kCanaryBytes) : nullptr; }
    template <typename T> T* as() const { return reinterpret_cast<T*>(ptr()); }
    bool check_canaries() const {
        if (!raw) return true;
        std::vector<uint8_t> lo(kCanaryBytes), hi(kCanaryBytes);
        CK(cudaMemcpy(lo.data(), raw, kCanaryBytes, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hi.data(), raw + kCanaryBytes + payload, kCanaryBytes, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < kCanaryBytes; ++i) {
            if (lo[i] != kCanaryPat || hi[i] != kCanaryPat) return false;
        }
        return true;
    }
    ~CanaryBuf() { free(); }
};

struct Q81Host {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81Host) == 36, "Q81Host size");

inline size_t leg_idx(int dk, int hv, int dv) {
    return (static_cast<size_t>(dk) * kHV + static_cast<size_t>(hv)) * kS + static_cast<size_t>(dv);
}
inline size_t tr_idx(int hv, int dv, int dk) {
    return (static_cast<size_t>(hv) * kS + static_cast<size_t>(dv)) * kS + static_cast<size_t>(dk);
}

void set_transposed_env(bool on) {
#ifdef _WIN32
    _putenv_s("STRATA_GDN_STATE_TRANSPOSED", on ? "1" : "0");
#else
    setenv("STRATA_GDN_STATE_TRANSPOSED", on ? "1" : "0", 1);
#endif
    strata::agx::gdn_state_transposed_reset_for_tests_agx();
}

void cpu_gdn_ref_f64(std::vector<double>& state_tr, const float* h, const float* gate, const float* beta,
                     const float* z, const float* gamma, double eps, float* y_out,
                     int n_tok, int t_out_begin, bool do_out, bool silu_gate, bool do_norm,
                     double scale_out = 1.0 / std::sqrt(128.0)) {
    const int qk = kS * kHK;
    const int vdim = kS * kHV;
    for (int t = 0; t < n_tok; ++t) {
        const float* ht = h + static_cast<size_t>(t) * kC;
        for (int hv = 0; hv < kHV; ++hv) {
            const int qh = STRATA_GDN_QH(hv, kHK, kHV);
            const double g = std::exp(static_cast<double>(gate[static_cast<size_t>(t) * kHV + hv]));
            const double b = static_cast<double>(beta[static_cast<size_t>(t) * kHV + hv]);
            double oc[kS];
            double ss = 0.0;
            for (int dv = 0; dv < kS; ++dv) {
                double kv = 0.0;
                for (int dk = 0; dk < kS; ++dk) {
                    kv += state_tr[tr_idx(hv, dv, dk)] * static_cast<double>(ht[qk + qh * kS + dk]);
                }
                const double v_val = static_cast<double>(ht[2 * qk + hv * kS + dv]);
                const double delta = (v_val - g * kv) * b;
                double o = 0.0;
                for (int dk = 0; dk < kS; ++dk) {
                    const double s_new = g * state_tr[tr_idx(hv, dv, dk)] +
                                         static_cast<double>(ht[qk + qh * kS + dk]) * delta;
                    state_tr[tr_idx(hv, dv, dk)] = s_new;
                    o += s_new * static_cast<double>(ht[qh * kS + dk]);
                }
                oc[dv] = o * scale_out;
                ss += oc[dv] * oc[dv];
            }
            if (do_out && t >= t_out_begin) {
                const double inv_rms = 1.0 / std::sqrt(ss / static_cast<double>(kS) + eps);
                for (int dv = 0; dv < kS; ++dv) {
                    const size_t idx = static_cast<size_t>(t) * vdim + hv * kS + dv;
                    if (!do_norm) {
                        y_out[idx] = static_cast<float>(oc[dv]);
                    } else {
                        const double zz = static_cast<double>(z[idx]);
                        const double gz = silu_gate ? (zz / (1.0 + std::exp(-zz))) : (1.0 / (1.0 + std::exp(-zz)));
                        y_out[idx] = static_cast<float>(oc[dv] * inv_rms * static_cast<double>(gamma[dv]) * gz);
                    }
                }
            }
        }
    }
}

struct ErrStats {
    double max_abs = 0.0;
    double rel_l2 = 0.0;
    int nonfinite = 0;
};

ErrStats compare_f32_f64(const float* got, const double* ref, size_t n) {
    ErrStats s{};
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const float g = got[i];
        if (!std::isfinite(g)) { ++s.nonfinite; continue; }
        const double d = static_cast<double>(g) - ref[i];
        const double ad = std::abs(d);
        if (ad > s.max_abs) s.max_abs = ad;
        num += d * d;
        den += ref[i] * ref[i];
    }
    s.rel_l2 = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    return s;
}

ErrStats compare_f32(const float* got, const float* ref, size_t n) {
    ErrStats s{};
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const float g = got[i];
        if (!std::isfinite(g)) { ++s.nonfinite; continue; }
        const double d = static_cast<double>(g) - static_cast<double>(ref[i]);
        const double ad = std::abs(d);
        if (ad > s.max_abs) s.max_abs = ad;
        num += d * d;
        den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    s.rel_l2 = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    return s;
}

void fill_inputs(std::mt19937& rng, int T,
                 std::vector<float>& h, std::vector<float>& gate,
                 std::vector<float>& beta, std::vector<float>& z, std::vector<float>& gamma) {
    std::uniform_real_distribution<float> u_sm(-0.25f, 0.25f);
    std::uniform_real_distribution<float> u_g(-0.6f, -0.02f);
    std::uniform_real_distribution<float> u_b(0.05f, 0.95f);
    std::uniform_real_distribution<float> u_gam(0.5f, 1.5f);
    h.resize(static_cast<size_t>(T) * kC);
    gate.resize(static_cast<size_t>(T) * kHV);
    beta.resize(static_cast<size_t>(T) * kHV);
    z.resize(static_cast<size_t>(T) * kHV * kS);
    gamma.resize(kS);
    for (auto& v : h) v = u_sm(rng);
    // L2-normalize q and k per head so recurrence matches real post-conv L2-norm scaling.
    for (int t = 0; t < T; ++t) {
        float* ht = h.data() + static_cast<size_t>(t) * kC;
        for (int qh = 0; qh < 2 * kHK; ++qh) {
            float ss = 1e-6f;
            for (int d = 0; d < kS; ++d) ss += ht[qh * kS + d] * ht[qh * kS + d];
            const float inv = 1.0f / std::sqrt(ss);
            for (int d = 0; d < kS; ++d) ht[qh * kS + d] *= inv;
        }
    }
    for (auto& v : gate) v = u_g(rng);
    for (auto& v : beta) v = u_b(rng);
    for (auto& v : z) v = u_sm(rng) * 4.0f;
    for (auto& v : gamma) v = u_gam(rng);
}

// =================================================================================================
// Suite 1: FP32 Transposed Zero-Barrier Parity vs FP64 across T in {1, 2, 7, 8, 12, 16, 24, 32}
// =================================================================================================
bool run_suite1_parity() {
    std::printf("\n[Suite 1] FP32 Transposed Multi Parity (T in {1,2,7,8,12,16,24,32}, RO/Commit/Q8_1)\n");
    std::mt19937 rng(20261227u);
    std::uniform_real_distribution<float> u_st(-0.15f, 0.15f);
    const int t_cases[] = {1, 2, 7, 8, 12, 16, 24, 32};
    constexpr float kEps = 1e-6f;
    bool ok = true;

    std::vector<float> init_tr(kStateFloats);
    for (auto& v : init_tr) v = u_st(rng);

    set_transposed_env(true);
    for (int T : t_cases) {
        std::vector<float> h, gate, beta, z, gamma;
        fill_inputs(rng, T, h, gate, beta, z, gamma);

        const int t_out_begin = (T >= 8) ? 3 : 0;
        const int keep_n = (T >= 4) ? (T - 1) : T;
        const size_t y_n = static_cast<size_t>(T) * kHV * kS;
        const size_t xq_n = static_cast<size_t>(T - t_out_begin) * (kHV * kS / 32);

        CanaryBuf d_st, d_h, d_g, d_b, d_z, d_gam, d_y, d_xq, d_keep;
        d_st.alloc(kStateFloats * sizeof(float));
        d_h.alloc(h.size() * sizeof(float));
        d_g.alloc(gate.size() * sizeof(float));
        d_b.alloc(beta.size() * sizeof(float));
        d_z.alloc(z.size() * sizeof(float));
        d_gam.alloc(gamma.size() * sizeof(float));
        d_y.alloc(y_n * sizeof(float));
        d_xq.alloc(xq_n * sizeof(Q81Host));
        d_keep.alloc(sizeof(int32_t));

        CK(cudaMemcpy(d_h.ptr(), h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_g.ptr(), gate.data(), gate.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_b.ptr(), beta.data(), beta.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_z.ptr(), z.data(), z.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_gam.ptr(), gamma.data(), gamma.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_keep.ptr(), &keep_n, sizeof(int32_t), cudaMemcpyHostToDevice));

        // 1A: Verify (RO_STATE=true, n_keep=nullptr, t_out_begin, Q8_1)
        CK(cudaMemcpy(d_st.ptr(), init_tr.data(), kStateFloats * sizeof(float), cudaMemcpyHostToDevice));
        strata::kernels::gdn_step_norm_multi(
            d_st.as<float>(), d_h.as<float>(), kC, d_g.as<float>(), d_b.as<float>(),
            d_z.as<float>(), d_gam.as<float>(), kEps, d_y.as<float>(),
            kHK, kHV, T, nullptr, nullptr, t_out_begin, d_xq.ptr());
        CK(cudaDeviceSynchronize());

        std::vector<float> got_st_ro(kStateFloats), got_y_ro(y_n);
        std::vector<Q81Host> got_xq(xq_n);
        CK(cudaMemcpy(got_st_ro.data(), d_st.ptr(), kStateFloats * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(got_y_ro.data(), d_y.ptr(), y_n * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(got_xq.data(), d_xq.ptr(), xq_n * sizeof(Q81Host), cudaMemcpyDeviceToHost));

        const bool ro_intact = (std::memcmp(got_st_ro.data(), init_tr.data(), kStateFloats * sizeof(float)) == 0);
        std::vector<double> ref_st_ro(init_tr.begin(), init_tr.end());
        std::vector<float> ref_y_ro(y_n, 0.0f);
        cpu_gdn_ref_f64(ref_st_ro, h.data(), gate.data(), beta.data(), z.data(), gamma.data(),
                        kEps, ref_y_ro.data(), T, t_out_begin, true, false, true);
        const size_t y_off = static_cast<size_t>(t_out_begin) * kHV * kS;
        const ErrStats ey_ro = compare_f32(got_y_ro.data() + y_off, ref_y_ro.data() + y_off, y_n - y_off);

        // Verify Q8_1 blocks match got_y_ro directly.
        double max_q8_err = 0.0;
        for (size_t blk = 0; blk < xq_n; ++blk) {
            __half h_d{};
            std::memcpy(&h_d, &got_xq[blk].ds, sizeof(__half));
            const float d = __half2float(h_d);
            for (int lane = 0; lane < 32; ++lane) {
                const float recon = d * static_cast<float>(got_xq[blk].qs[lane]);
                const float orig  = got_y_ro[y_off + blk * 32u + lane];
                max_q8_err = std::max(max_q8_err, static_cast<double>(std::abs(recon - orig)));
            }
        }

        // 1B: Commit (RO_STATE=false, n_keep=keep_n)
        CK(cudaMemcpy(d_st.ptr(), init_tr.data(), kStateFloats * sizeof(float), cudaMemcpyHostToDevice));
        strata::kernels::gdn_step_norm_multi(
            d_st.as<float>(), d_h.as<float>(), kC, d_g.as<float>(), d_b.as<float>(),
            d_z.as<float>(), d_gam.as<float>(), kEps, d_y.as<float>(),
            kHK, kHV, T, d_keep.as<int32_t>(), nullptr, 0, nullptr);
        CK(cudaDeviceSynchronize());

        std::vector<float> got_st_cm(kStateFloats), got_y_cm(y_n);
        CK(cudaMemcpy(got_st_cm.data(), d_st.ptr(), kStateFloats * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(got_y_cm.data(), d_y.ptr(), y_n * sizeof(float), cudaMemcpyDeviceToHost));

        std::vector<double> ref_st_cm(init_tr.begin(), init_tr.end());
        std::vector<float> ref_y_cm(y_n, 0.0f);
        cpu_gdn_ref_f64(ref_st_cm, h.data(), gate.data(), beta.data(), z.data(), gamma.data(),
                        kEps, ref_y_cm.data(), keep_n, 0, true, false, true);
        const ErrStats es_cm = compare_f32_f64(got_st_cm.data(), ref_st_cm.data(), kStateFloats);
        const ErrStats ey_cm = compare_f32(got_y_cm.data(), ref_y_cm.data(), static_cast<size_t>(keep_n) * kHV * kS);

        const bool can_ok = d_st.check_canaries() && d_h.check_canaries() && d_y.check_canaries() && d_xq.check_canaries();
        const bool pass = ro_intact && can_ok &&
                          ey_ro.nonfinite == 0 && ey_ro.max_abs <= 5e-6 && ey_ro.rel_l2 <= 1e-6 &&
                          es_cm.nonfinite == 0 && es_cm.max_abs <= 5e-6 && es_cm.rel_l2 <= 1e-6 &&
                          ey_cm.nonfinite == 0 && ey_cm.max_abs <= 5e-6 && ey_cm.rel_l2 <= 1e-6 &&
                          max_q8_err <= 2.5e-2;
        std::printf("  T=%2d (tb=%d, keep=%2d): ro_intact=%d y_ro=%.2e/%.2e st_cm=%.2e/%.2e q8=%.2e can=%d -> %s\n",
                    T, t_out_begin, keep_n, ro_intact ? 1 : 0,
                    ey_ro.max_abs, ey_ro.rel_l2, es_cm.max_abs, es_cm.rel_l2, max_q8_err,
                    can_ok ? 1 : 0, pass ? "PASS" : "FAIL");
        ok = ok && pass;
    }
    return ok;
}

// =================================================================================================
// Suite 2: 30-Layer Chained FP32 Recurrence Stability (Trap #3 Proof: 30 x 16 = 480 steps!)
// =================================================================================================
bool run_suite2_30layer_chain() {
    std::printf("\n[Suite 2] 30-Layer Chained FP32 Recurrence Stability (30 layers x T=16 = 480 steps)\n");
    std::mt19937 rng(303030u);
    std::uniform_real_distribution<float> u_st(-0.1f, 0.1f);
    constexpr int kLayers = 30;
    constexpr int T = 16;
    constexpr float kEps = 1e-6f;
    set_transposed_env(true);

    std::vector<float> st_init(kStateFloats);
    for (auto& v : st_init) v = u_st(rng);
    std::vector<double> ref_st(st_init.begin(), st_init.end());

    CanaryBuf d_st, d_h, d_g, d_b, d_z, d_gam, d_y, d_keep;
    d_st.alloc(kStateFloats * sizeof(float));
    d_h.alloc(static_cast<size_t>(T) * kC * sizeof(float));
    d_g.alloc(static_cast<size_t>(T) * kHV * sizeof(float));
    d_b.alloc(static_cast<size_t>(T) * kHV * sizeof(float));
    d_z.alloc(static_cast<size_t>(T) * kHV * kS * sizeof(float));
    d_gam.alloc(kS * sizeof(float));
    d_y.alloc(static_cast<size_t>(T) * kHV * kS * sizeof(float));
    d_keep.alloc(sizeof(int32_t));
    CK(cudaMemcpy(d_st.ptr(), st_init.data(), kStateFloats * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_keep.ptr(), &T, sizeof(int32_t), cudaMemcpyHostToDevice));

    double worst_y_abs = 0.0, worst_y_rel = 0.0;
    for (int l = 0; l < kLayers; ++l) {
        std::vector<float> h, gate, beta, z, gamma;
        fill_inputs(rng, T, h, gate, beta, z, gamma);
        CK(cudaMemcpy(d_h.ptr(), h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_g.ptr(), gate.data(), gate.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_b.ptr(), beta.data(), beta.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_z.ptr(), z.data(), z.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_gam.ptr(), gamma.data(), gamma.size() * sizeof(float), cudaMemcpyHostToDevice));

        strata::kernels::gdn_step_norm_multi(
            d_st.as<float>(), d_h.as<float>(), kC, d_g.as<float>(), d_b.as<float>(),
            d_z.as<float>(), d_gam.as<float>(), kEps, d_y.as<float>(),
            kHK, kHV, T, d_keep.as<int32_t>(), nullptr, 0, nullptr);
        CK(cudaDeviceSynchronize());

        std::vector<float> got_y(static_cast<size_t>(T) * kHV * kS);
        std::vector<float> ref_y(static_cast<size_t>(T) * kHV * kS);
        CK(cudaMemcpy(got_y.data(), d_y.ptr(), got_y.size() * sizeof(float), cudaMemcpyDeviceToHost));
        cpu_gdn_ref_f64(ref_st, h.data(), gate.data(), beta.data(), z.data(), gamma.data(),
                        kEps, ref_y.data(), T, 0, true, false, true);
        const ErrStats ey = compare_f32(got_y.data(), ref_y.data(), got_y.size());
        worst_y_abs = std::max(worst_y_abs, ey.max_abs);
        worst_y_rel = std::max(worst_y_rel, ey.rel_l2);
    }

    std::vector<float> got_st(kStateFloats);
    CK(cudaMemcpy(got_st.data(), d_st.ptr(), kStateFloats * sizeof(float), cudaMemcpyDeviceToHost));
    const ErrStats es = compare_f32_f64(got_st.data(), ref_st.data(), kStateFloats);
    const bool pass = es.nonfinite == 0 && es.max_abs <= 1e-5 && es.rel_l2 <= 5e-6 &&
                      worst_y_abs <= 1e-5 && worst_y_rel <= 5e-6 && d_st.check_canaries();
    std::printf("  30L chain: state max_abs=%.2e rel_l2=%.2e | worst_y max_abs=%.2e rel_l2=%.2e -> %s\n",
                es.max_abs, es.rel_l2, worst_y_abs, worst_y_rel, pass ? "PASS" : "FAIL");
    return pass;
}

// =================================================================================================
// Suite 3: Grouped G=6 SUS24, commit_layers, commit_slots, commit_mega, single/native step & guards
// =================================================================================================
bool run_suite3_all_paths_and_guards() {
    std::printf("\n[Suite 3] Grouped G=6 SUS24, commit_layers, commit_slots, commit_mega, single/native & fail-closed guards\n");
    std::mt19937 rng(777888u);
    std::uniform_real_distribution<float> u_st(-0.12f, 0.12f);
    constexpr float kEps = 1e-6f;
    set_transposed_env(true);

    // 3A: Fail-closed guards for replay_ssm / state16 when STRATA_GDN_STATE_TRANSPOSED=1
    const bool guard_ok = (strata::agx::gdn_replay_ssm_effective_l_agx() == 0) &&
                          (!strata::agx::gdn_replay_ssm_or_state16_active_agx());

    // 3B: Grouped G=6 verify + commit + Q8_1 (SUS24 ragged ntok={4,1,5,3,6,5}, total=24)
    constexpr int G = 6;
    const int ntoks[G] = {4, 1, 5, 3, 6, 5};
    const int keeps[G] = {3, 1, 4, 2, 5, 3};
    int total_T = 0;
    int firsts[G];
    for (int i = 0; i < G; ++i) { firsts[i] = total_T; total_T += ntoks[i]; }

    std::vector<float> h, gate, beta, z, gamma;
    fill_inputs(rng, total_T, h, gate, beta, z, gamma);

    std::vector<std::vector<float>> init_st(G, std::vector<float>(kStateFloats));
    CanaryBuf d_st_all, d_h, d_g, d_b, d_z, d_gam, d_y, d_xq, d_keeps;
    d_st_all.alloc(static_cast<size_t>(G) * kStateFloats * sizeof(float));
    d_h.alloc(h.size() * sizeof(float));
    d_g.alloc(gate.size() * sizeof(float));
    d_b.alloc(beta.size() * sizeof(float));
    d_z.alloc(z.size() * sizeof(float));
    d_gam.alloc(gamma.size() * sizeof(float));
    d_y.alloc(static_cast<size_t>(total_T) * kHV * kS * sizeof(float));
    d_xq.alloc(static_cast<size_t>(total_T) * (kHV * kS / 32) * sizeof(Q81Host));
    d_keeps.alloc(G * sizeof(int32_t));
    for (int i = 0; i < G; ++i) {
        for (auto& v : init_st[i]) v = u_st(rng);
        CK(cudaMemcpy(d_st_all.as<float>() + static_cast<size_t>(i) * kStateFloats,
                      init_st[i].data(), kStateFloats * sizeof(float), cudaMemcpyHostToDevice));
    }
    CK(cudaMemcpy(d_h.ptr(), h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_g.ptr(), gate.data(), gate.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_b.ptr(), beta.data(), beta.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_z.ptr(), z.data(), z.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_gam.ptr(), gamma.data(), gamma.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_keeps.ptr(), keeps, G * sizeof(int32_t), cudaMemcpyHostToDevice));

    strata::kernels::GdnGroups gg{};
    gg.n = G;
    for (int i = 0; i < G; ++i) {
        gg.state[i] = d_st_all.as<float>() + static_cast<size_t>(i) * kStateFloats;
        gg.first[i] = firsts[i];
        gg.ntok[i]  = ntoks[i];
        gg.keep[i]  = d_keeps.as<int32_t>() + i;
    }

    // Grouped verify with Q8_1
    strata::kernels::gdn_step_norm_groups_q8(
        gg, d_h.as<float>(), kC, d_g.as<float>(), d_b.as<float>(),
        d_z.as<float>(), d_gam.as<float>(), kEps, d_y.as<float>(),
        kHK, kHV, /*commit=*/false, nullptr, /*state_only=*/false, d_xq.ptr());
    CK(cudaDeviceSynchronize());

    std::vector<float> got_y(static_cast<size_t>(total_T) * kHV * kS);
    CK(cudaMemcpy(got_y.data(), d_y.ptr(), got_y.size() * sizeof(float), cudaMemcpyDeviceToHost));

    double grp_y_max = 0.0;
    for (int i = 0; i < G; ++i) {
        std::vector<double> ref_st(init_st[i].begin(), init_st[i].end());
        std::vector<float> ref_y(static_cast<size_t>(ntoks[i]) * kHV * kS);
        cpu_gdn_ref_f64(ref_st,
                        h.data() + static_cast<size_t>(firsts[i]) * kC,
                        gate.data() + static_cast<size_t>(firsts[i]) * kHV,
                        beta.data() + static_cast<size_t>(firsts[i]) * kHV,
                        z.data() + static_cast<size_t>(firsts[i]) * kHV * kS,
                        gamma.data(), kEps, ref_y.data(), ntoks[i], 0, true, false, true);
        const ErrStats e = compare_f32(got_y.data() + static_cast<size_t>(firsts[i]) * kHV * kS,
                                       ref_y.data(), ref_y.size());
        grp_y_max = std::max(grp_y_max, e.max_abs);
    }

    // Grouped state_only commit
    strata::kernels::gdn_step_norm_groups(
        gg, d_h.as<float>(), kC, d_g.as<float>(), d_b.as<float>(),
        d_z.as<float>(), d_gam.as<float>(), kEps, d_y.as<float>(),
        kHK, kHV, /*commit=*/true, nullptr, /*state_only=*/true);
    CK(cudaDeviceSynchronize());

    double grp_st_max = 0.0;
    for (int i = 0; i < G; ++i) {
        std::vector<float> got_s(kStateFloats);
        CK(cudaMemcpy(got_s.data(), gg.state[i], kStateFloats * sizeof(float), cudaMemcpyDeviceToHost));
        std::vector<double> ref_st(init_st[i].begin(), init_st[i].end());
        cpu_gdn_ref_f64(ref_st,
                        h.data() + static_cast<size_t>(firsts[i]) * kC,
                        gate.data() + static_cast<size_t>(firsts[i]) * kHV,
                        beta.data() + static_cast<size_t>(firsts[i]) * kHV,
                        nullptr, nullptr, kEps, nullptr, keeps[i], 0, false, false, false);
        const ErrStats es = compare_f32_f64(got_s.data(), ref_st.data(), kStateFloats);
        grp_st_max = std::max(grp_st_max, es.max_abs);
    }

    // 3C: Batched commit_layers (3 layers, keep=4) + commit_mega_stage_direct_agx (G=2 runs, 2 layers)
    constexpr int kCL = 3;
    constexpr int kCM = 5;
    const int kKeepCL = 4;
    std::vector<float> cl_st(static_cast<size_t>(kCL) * kLayerFloats, 0.0f);
    std::vector<float> cl_qkv(static_cast<size_t>(kCL) * kCM * kC);
    std::vector<float> cl_h(static_cast<size_t>(kCL) * kCM * kC);
    std::vector<float> cl_g(static_cast<size_t>(kCL) * kCM * kHV);
    std::vector<float> cl_b(static_cast<size_t>(kCL) * kCM * kHV);
    for (int l = 0; l < kCL; ++l) {
        for (size_t i = 0; i < kStateFloats; ++i) cl_st[l * kLayerFloats + i] = u_st(rng);
        std::vector<float> hl, gl, bl, zl, gaml;
        fill_inputs(rng, kCM, hl, gl, bl, zl, gaml);
        std::memcpy(cl_h.data() + static_cast<size_t>(l) * kCM * kC, hl.data(), hl.size() * sizeof(float));
        std::memcpy(cl_qkv.data() + static_cast<size_t>(l) * kCM * kC, hl.data(), hl.size() * sizeof(float));
        std::memcpy(cl_g.data() + static_cast<size_t>(l) * kCM * kHV, gl.data(), gl.size() * sizeof(float));
        std::memcpy(cl_b.data() + static_cast<size_t>(l) * kCM * kHV, bl.data(), bl.size() * sizeof(float));
    }
    CanaryBuf d_cl_st, d_cl_qkv, d_cl_h, d_cl_g, d_cl_b, d_cl_keep;
    d_cl_st.alloc(cl_st.size() * sizeof(float));
    d_cl_qkv.alloc(cl_qkv.size() * sizeof(float));
    d_cl_h.alloc(cl_h.size() * sizeof(float));
    d_cl_g.alloc(cl_g.size() * sizeof(float));
    d_cl_b.alloc(cl_b.size() * sizeof(float));
    d_cl_keep.alloc(sizeof(int32_t));
    CK(cudaMemcpy(d_cl_st.ptr(), cl_st.data(), cl_st.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_cl_qkv.ptr(), cl_qkv.data(), cl_qkv.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_cl_h.ptr(), cl_h.data(), cl_h.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_cl_g.ptr(), cl_g.data(), cl_g.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_cl_b.ptr(), cl_b.data(), cl_b.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_cl_keep.ptr(), &kKeepCL, sizeof(int32_t), cudaMemcpyHostToDevice));

    const bool cl_ran = strata::kernels::gdn_commit_layers(
        d_cl_st.as<float>(), static_cast<int64_t>(kLayerFloats), static_cast<int64_t>(kStateFloats),
        d_cl_qkv.as<float>(), static_cast<int64_t>(kCM) * kC,
        d_cl_h.as<float>(), static_cast<int64_t>(kCM) * kC,
        d_cl_g.as<float>(), d_cl_b.as<float>(), static_cast<int64_t>(kCM) * kHV,
        kC, kHK, kHV, kCM, kCL, d_cl_keep.as<int32_t>(), nullptr);
    CK(cudaDeviceSynchronize());

    std::vector<float> got_cl_st(cl_st.size());
    CK(cudaMemcpy(got_cl_st.data(), d_cl_st.ptr(), cl_st.size() * sizeof(float), cudaMemcpyDeviceToHost));
    double cl_st_max = 0.0;
    for (int l = 0; l < kCL; ++l) {
        std::vector<double> ref_st(cl_st.begin() + static_cast<ptrdiff_t>(l * kLayerFloats),
                                   cl_st.begin() + static_cast<ptrdiff_t>(l * kLayerFloats + kStateFloats));
        cpu_gdn_ref_f64(ref_st,
                        cl_h.data() + static_cast<size_t>(l) * kCM * kC,
                        cl_g.data() + static_cast<size_t>(l) * kCM * kHV,
                        cl_b.data() + static_cast<size_t>(l) * kCM * kHV,
                        nullptr, nullptr, kEps, nullptr, kKeepCL, 0, false, false, false);
        const ErrStats es = compare_f32_f64(got_cl_st.data() + l * kLayerFloats, ref_st.data(), kStateFloats);
        cl_st_max = std::max(cl_st_max, es.max_abs);
    }

    // commit_mega_stage_direct_agx transposed parity vs commit_layers (0-ULP bitwise equal!)
    CanaryBuf d_cm_st, d_cm_rec;
    d_cm_st.alloc(cl_st.size() * sizeof(float));
    d_cm_rec.alloc(8 * sizeof(int32_t));
    CK(cudaMemcpy(d_cm_st.ptr(), cl_st.data(), cl_st.size() * sizeof(float), cudaMemcpyHostToDevice));
    int32_t cm_rec[8] = {kKeepCL, -1, 0, 1, 2, 3, 0, 0};
    CK(cudaMemcpy(d_cm_rec.ptr(), cm_rec, sizeof(cm_rec), cudaMemcpyHostToDevice));
    strata::agx::cuda::CommitMegaParamAgx cmp{};
    cmp.n_runs = 1;
    cmp.commit_stride = 8;
    cmp.n_gdn = kCL;
    cmp.conv_channels = kC;
    cmp.h_k = kHK;
    cmp.h_v = kHV;
    cmp.gdn_layer_rows = kCM;
    cmp.gdn_floats = kLayerFloats;
    cmp.gdn_conv_off = kStateFloats;
    cmp.qkv_base = d_cl_qkv.as<float>();
    cmp.h_base   = d_cl_h.as<float>();
    cmp.gate_base = d_cl_g.as<float>();
    cmp.beta_base = d_cl_b.as<float>();
    cmp.runs[0].commit_src = d_cm_rec.as<int32_t>();
    cmp.runs[0].first = 0;
    cmp.runs[0].ntok = kCM;
    cmp.runs[0].gdn_state_base = d_cm_st.as<float>();
    const bool cm_ran = strata::agx::cuda::commit_mega_stage_direct_agx(cmp, nullptr);
    CK(cudaDeviceSynchronize());
    std::vector<float> got_cm_st(cl_st.size());
    CK(cudaMemcpy(got_cm_st.data(), d_cm_st.ptr(), cl_st.size() * sizeof(float), cudaMemcpyDeviceToHost));
    const bool cm_exact = cm_ran && (std::memcmp(got_cm_st.data(), got_cl_st.data(), cl_st.size() * sizeof(float)) == 0);

    // 3D: fused_gdn_step_norm (sigmoid + SiLU) & native_gdn_step
    std::vector<float> h1, g1, b1, z1, gam1;
    fill_inputs(rng, 1, h1, g1, b1, z1, gam1);
    CanaryBuf d_s1, d_h1, d_g1, d_b1, d_z1, d_gam1, d_y1;
    d_s1.alloc(kStateFloats * sizeof(float));
    d_h1.alloc(kC * sizeof(float));
    d_g1.alloc(kHV * sizeof(float));
    d_b1.alloc(kHV * sizeof(float));
    d_z1.alloc(kHV * kS * sizeof(float));
    d_gam1.alloc(kS * sizeof(float));
    d_y1.alloc(kHV * kS * sizeof(float));
    CK(cudaMemcpy(d_s1.ptr(), init_st[0].data(), kStateFloats * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_h1.ptr(), h1.data(), kC * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_g1.ptr(), g1.data(), kHV * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_b1.ptr(), b1.data(), kHV * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_z1.ptr(), z1.data(), kHV * kS * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_gam1.ptr(), gam1.data(), kS * sizeof(float), cudaMemcpyHostToDevice));

    const int qk = kS * kHK;
    strata::kernels::fused_gdn_step_norm_silu(
        d_s1.as<float>(), d_h1.as<float>(), d_h1.as<float>() + qk, d_h1.as<float>() + 2 * qk,
        d_g1.as<float>(), d_b1.as<float>(), d_z1.as<float>(), d_gam1.as<float>(), kEps,
        d_y1.as<float>(), kHK, kHV, nullptr);
    CK(cudaDeviceSynchronize());
    std::vector<float> got_y1(kHV * kS), got_s1(kStateFloats), ref_y1(kHV * kS);
    std::vector<double> ref_s1(init_st[0].begin(), init_st[0].end());
    CK(cudaMemcpy(got_y1.data(), d_y1.ptr(), got_y1.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(got_s1.data(), d_s1.ptr(), kStateFloats * sizeof(float), cudaMemcpyDeviceToHost));
    cpu_gdn_ref_f64(ref_s1, h1.data(), g1.data(), b1.data(), z1.data(), gam1.data(),
                    kEps, ref_y1.data(), 1, 0, true, /*silu_gate=*/true, true);
    const ErrStats e_silu_y = compare_f32(got_y1.data(), ref_y1.data(), got_y1.size());
    const ErrStats e_silu_s = compare_f32_f64(got_s1.data(), ref_s1.data(), kStateFloats);

    // native_gdn_step (no norm)
    CK(cudaMemcpy(d_s1.ptr(), init_st[0].data(), kStateFloats * sizeof(float), cudaMemcpyHostToDevice));
    strata::kernels::GdnShapes sh{kS, kHK, kHV};
    cudaStream_t st_nat = nullptr;
    CK(cudaStreamCreate(&st_nat));
    strata::kernels::native_gdn_step(
        d_s1.as<float>(), d_h1.as<float>(), d_h1.as<float>() + qk, d_h1.as<float>() + 2 * qk,
        d_g1.as<float>(), d_b1.as<float>(), d_y1.as<float>(), sh, st_nat);
    CK(cudaStreamSynchronize(st_nat));
    CK(cudaStreamDestroy(st_nat));
    CK(cudaMemcpy(got_y1.data(), d_y1.ptr(), got_y1.size() * sizeof(float), cudaMemcpyDeviceToHost));
    std::vector<double> ref_s1n(init_st[0].begin(), init_st[0].end());
    cpu_gdn_ref_f64(ref_s1n, h1.data(), g1.data(), b1.data(), nullptr, nullptr,
                    kEps, ref_y1.data(), 1, 0, true, false, /*do_norm=*/false);
    const ErrStats e_nat_y = compare_f32(got_y1.data(), ref_y1.data(), got_y1.size());

    const bool pass = guard_ok && cl_ran && cm_exact &&
                      grp_y_max <= 5e-6 && grp_st_max <= 5e-6 && cl_st_max <= 5e-6 &&
                      e_silu_y.max_abs <= 5e-6 && e_silu_s.max_abs <= 5e-6 && e_nat_y.max_abs <= 5e-6;
    std::printf("  guards=%d grp_y=%.2e grp_st=%.2e cl_st=%.2e cm_0ulp=%d silu=%.2e/%.2e nat=%.2e -> %s\n",
                guard_ok ? 1 : 0, grp_y_max, grp_st_max, cl_st_max, cm_exact ? 1 : 0,
                e_silu_y.max_abs, e_silu_s.max_abs, e_nat_y.max_abs, pass ? "PASS" : "FAIL");
    return pass;
}

// =================================================================================================
// Suite 4: 1-Shot GPU Transpose + `.strata-conv` Host Round-Trip + ScopedGdnStateLegacyViewAgx
// =================================================================================================
bool run_suite4_transpose_and_conv_file() {
    std::printf("\n[Suite 4] GPU 30L Transpose + .strata-conv Host Round-Trip + Nested ScopedGdnStateLegacyViewAgx\n");
    std::mt19937 rng(424242u);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    constexpr int kL = 4;
    set_transposed_env(true);

    std::vector<float> host_leg(static_cast<size_t>(kL) * kLayerFloats);
    for (auto& v : host_leg) v = u(rng);

    // Build expected transposed on CPU via gdn_host_transpose_bytes_agx
    std::array<int64_t, 18> geom{};
    geom[3] = kS; geom[5] = kHV; geom[6] = 4; geom[7] = kC;
    const size_t total_bytes = host_leg.size() * sizeof(float);
    std::vector<uint8_t> raw_leg(total_bytes), raw_tr(total_bytes);
    std::memcpy(raw_leg.data(), host_leg.data(), total_bytes);
    const bool h_ok = strata::agx::gdn_host_transpose_bytes_agx(
        raw_tr.data(), raw_leg.data(), total_bytes, kS, kHV, 4, kC, /*to_transposed=*/true);

    // .strata-conv save_view (transposed -> legacy disk) + load_fixup (legacy disk -> transposed)
    std::vector<uint8_t> scratch;
    const auto& disk_view = strata::agx::gdn_conv_file_save_view_agx(raw_tr, geom, scratch);
    const bool disk_is_legacy = (disk_view.size() == total_bytes) &&
                                (std::memcmp(disk_view.data(), raw_leg.data(), total_bytes) == 0);
    std::vector<uint8_t> reloaded = disk_view;
    const bool load_ok = strata::agx::gdn_conv_file_load_fixup_agx(reloaded, geom) &&
                         (std::memcmp(reloaded.data(), raw_tr.data(), total_bytes) == 0);

    // GPU out-of-place legacy -> transposed -> legacy
    CanaryBuf d_leg, d_tr, d_rt;
    d_leg.alloc(total_bytes);
    d_tr.alloc(total_bytes);
    d_rt.alloc(total_bytes);
    CK(cudaMemcpy(d_leg.ptr(), raw_leg.data(), total_bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tr.ptr(), raw_leg.data(), total_bytes, cudaMemcpyHostToDevice));  // keep trailing conv intact
    CK(cudaMemcpy(d_rt.ptr(), raw_leg.data(), total_bytes, cudaMemcpyHostToDevice));

    const bool g_fwd = strata::agx::cuda::gdn_state_legacy_to_transposed_agx(
        d_tr.as<float>(), d_leg.as<float>(), kHV, kL, static_cast<int64_t>(kLayerFloats), nullptr);
    const bool g_inv = strata::agx::cuda::gdn_state_transposed_to_legacy_agx(
        d_rt.as<float>(), d_tr.as<float>(), kHV, kL, static_cast<int64_t>(kLayerFloats), nullptr);
    CK(cudaDeviceSynchronize());

    std::vector<uint8_t> gpu_tr(total_bytes), gpu_rt(total_bytes);
    CK(cudaMemcpy(gpu_tr.data(), d_tr.ptr(), total_bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(gpu_rt.data(), d_rt.ptr(), total_bytes, cudaMemcpyDeviceToHost));
    const bool gpu_eq_host = g_fwd && (std::memcmp(gpu_tr.data(), raw_tr.data(), total_bytes) == 0);
    const bool gpu_rt_ok   = g_inv && (std::memcmp(gpu_rt.data(), raw_leg.data(), total_bytes) == 0);

    // Nested ScopedGdnStateLegacyViewAgx on single layer
    bool scoped_mid_is_leg = false;
    {
        strata::agx::cuda::ScopedGdnStateLegacyViewAgx outer(d_tr.as<float>(), kHV, nullptr);
        {
            strata::agx::cuda::ScopedGdnStateLegacyViewAgx inner(d_tr.as<float>(), kHV, nullptr);
            CK(cudaDeviceSynchronize());
            std::vector<uint8_t> mid(kStateFloats * sizeof(float));
            CK(cudaMemcpy(mid.data(), d_tr.ptr(), mid.size(), cudaMemcpyDeviceToHost));
            scoped_mid_is_leg = (std::memcmp(mid.data(), raw_leg.data(), mid.size()) == 0);
        }
    }
    CK(cudaDeviceSynchronize());
    std::vector<uint8_t> after(kStateFloats * sizeof(float));
    CK(cudaMemcpy(after.data(), d_tr.ptr(), after.size(), cudaMemcpyDeviceToHost));
    const bool scoped_restored = (std::memcmp(after.data(), raw_tr.data(), after.size()) == 0);

    const bool pass = h_ok && disk_is_legacy && load_ok && gpu_eq_host && gpu_rt_ok &&
                      scoped_mid_is_leg && scoped_restored &&
                      d_leg.check_canaries() && d_tr.check_canaries() && d_rt.check_canaries();
    std::printf("  disk_leg=%d load_tr=%d gpu==host=%d gpu_rt=%d scoped_mid=%d scoped_rest=%d -> %s\n",
                disk_is_legacy ? 1 : 0, load_ok ? 1 : 0, gpu_eq_host ? 1 : 0, gpu_rt_ok ? 1 : 0,
                scoped_mid_is_leg ? 1 : 0, scoped_restored ? 1 : 0, pass ? "PASS" : "FAIL");
    return pass;
}

// =================================================================================================
// Suite 5: CUDA Graph Capture & Replay (x5 replays bit-identical vs eager!)
// =================================================================================================
bool run_suite5_cuda_graph() {
    std::printf("\n[Suite 5] CUDA Graph Capture & 5x Replay Bit-Identical Check\n");
    std::mt19937 rng(55555u);
    std::uniform_real_distribution<float> u_st(-0.1f, 0.1f);
    constexpr int T = 5;
    constexpr float kEps = 1e-6f;
    set_transposed_env(true);

    std::vector<float> init_tr(kStateFloats), h, gate, beta, z, gamma;
    for (auto& v : init_tr) v = u_st(rng);
    fill_inputs(rng, T, h, gate, beta, z, gamma);

    CanaryBuf d_st, d_h, d_g, d_b, d_z, d_gam, d_y_eager, d_y_graph;
    d_st.alloc(kStateFloats * sizeof(float));
    d_h.alloc(h.size() * sizeof(float));
    d_g.alloc(gate.size() * sizeof(float));
    d_b.alloc(beta.size() * sizeof(float));
    d_z.alloc(z.size() * sizeof(float));
    d_gam.alloc(gamma.size() * sizeof(float));
    d_y_eager.alloc(static_cast<size_t>(T) * kHV * kS * sizeof(float));
    d_y_graph.alloc(static_cast<size_t>(T) * kHV * kS * sizeof(float));

    CK(cudaMemcpy(d_st.ptr(), init_tr.data(), kStateFloats * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_h.ptr(), h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_g.ptr(), gate.data(), gate.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_b.ptr(), beta.data(), beta.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_z.ptr(), z.data(), z.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_gam.ptr(), gamma.data(), gamma.size() * sizeof(float), cudaMemcpyHostToDevice));

    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));
    strata::kernels::gdn_step_norm_multi(
        d_st.as<float>(), d_h.as<float>(), kC, d_g.as<float>(), d_b.as<float>(),
        d_z.as<float>(), d_gam.as<float>(), kEps, d_y_eager.as<float>(),
        kHK, kHV, T, nullptr, st, 0, nullptr);
    CK(cudaStreamSynchronize(st));

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    strata::kernels::gdn_step_norm_multi(
        d_st.as<float>(), d_h.as<float>(), kC, d_g.as<float>(), d_b.as<float>(),
        d_z.as<float>(), d_gam.as<float>(), kEps, d_y_graph.as<float>(),
        kHK, kHV, T, nullptr, st, 0, nullptr);
    CK(cudaStreamEndCapture(st, &graph));
    CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    std::vector<float> eager(static_cast<size_t>(T) * kHV * kS);
    std::vector<float> replay(eager.size());
    CK(cudaMemcpy(eager.data(), d_y_eager.ptr(), eager.size() * sizeof(float), cudaMemcpyDeviceToHost));

    bool all_exact = true;
    for (int r = 0; r < 5; ++r) {
        CK(cudaMemsetAsync(d_y_graph.ptr(), 0, eager.size() * sizeof(float), st));
        CK(cudaGraphLaunch(exec, st));
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(replay.data(), d_y_graph.ptr(), replay.size() * sizeof(float), cudaMemcpyDeviceToHost));
        if (std::memcmp(eager.data(), replay.data(), eager.size() * sizeof(float)) != 0) all_exact = false;
    }
    CK(cudaGraphExecDestroy(exec));
    CK(cudaGraphDestroy(graph));
    CK(cudaStreamDestroy(st));

    std::printf("  graph 5x replay memcmp==0: %d -> %s\n", all_exact ? 1 : 0, all_exact ? "PASS" : "FAIL");
    return all_exact;
}

// =================================================================================================
// Suite 6: Cold-L2 ABBA Microbenchmark (Legacy verify_kernels vs Transposed Zero-Barrier)
// =================================================================================================
void run_suite6_cold_l2_abba() {
    std::printf("\n[Suite 6] Cold-L2 ABBA Microbenchmark (128 MiB L2 flush, C1 T=5 & SUS24 G=6 T=24)\n");
    constexpr size_t kFlushBytes = 128u * 1024u * 1024u;
    void* d_flush = nullptr;
    CK(cudaMalloc(&d_flush, kFlushBytes));
    CK(cudaMemset(d_flush, 1, kFlushBytes));

    constexpr int G = 6;
    constexpr int T_tot = 24;
    constexpr float kEps = 1e-6f;
    CanaryBuf d_st, d_h, d_g, d_b, d_z, d_gam, d_y;
    d_st.alloc(static_cast<size_t>(G) * kStateFloats * sizeof(float));
    d_h.alloc(static_cast<size_t>(T_tot) * kC * sizeof(float));
    d_g.alloc(static_cast<size_t>(T_tot) * kHV * sizeof(float));
    d_b.alloc(static_cast<size_t>(T_tot) * kHV * sizeof(float));
    d_z.alloc(static_cast<size_t>(T_tot) * kHV * kS * sizeof(float));
    d_gam.alloc(kS * sizeof(float));
    d_y.alloc(static_cast<size_t>(T_tot) * kHV * kS * sizeof(float));

    strata::kernels::GdnGroups gg{};
    gg.n = G;
    for (int i = 0; i < G; ++i) {
        gg.state[i] = d_st.as<float>() + static_cast<size_t>(i) * kStateFloats;
        gg.first[i] = i * 4;
        gg.ntok[i]  = 4;
    }

    auto bench_mode = [&](bool transposed, bool grouped) -> double {
        set_transposed_env(transposed);
        cudaEvent_t e0{}, e1{};
        CK(cudaEventCreate(&e0));
        CK(cudaEventCreate(&e1));
        std::vector<double> us;
        constexpr int kIters = 11;
        for (int it = 0; it < kIters; ++it) {
            CK(cudaMemsetAsync(d_flush, it & 0xFF, kFlushBytes, nullptr));
            CK(cudaEventRecord(e0, nullptr));
            if (!grouped) {
                strata::kernels::gdn_step_norm_multi(
                    d_st.as<float>(), d_h.as<float>(), kC, d_g.as<float>(), d_b.as<float>(),
                    d_z.as<float>(), d_gam.as<float>(), kEps, d_y.as<float>(),
                    kHK, kHV, 5, nullptr, nullptr, 0, nullptr);
            } else {
                strata::kernels::gdn_step_norm_groups(
                    gg, d_h.as<float>(), kC, d_g.as<float>(), d_b.as<float>(),
                    d_z.as<float>(), d_gam.as<float>(), kEps, d_y.as<float>(),
                    kHK, kHV, false, nullptr, false);
            }
            CK(cudaEventRecord(e1, nullptr));
            CK(cudaEventSynchronize(e1));
            float ms = 0.0f;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            if (it >= 2) us.push_back(static_cast<double>(ms) * 1000.0);
        }
        CK(cudaEventDestroy(e0));
        CK(cudaEventDestroy(e1));
        std::sort(us.begin(), us.end());
        return us[us.size() / 2];
    };

    const double c1_a1 = bench_mode(false, false);
    const double c1_b1 = bench_mode(true,  false);
    const double c1_b2 = bench_mode(true,  false);
    const double c1_a2 = bench_mode(false, false);
    const double c1_leg = 0.5 * (c1_a1 + c1_a2);
    const double c1_tr  = 0.5 * (c1_b1 + c1_b2);

    const double s24_a1 = bench_mode(false, true);
    const double s24_b1 = bench_mode(true,  true);
    const double s24_b2 = bench_mode(true,  true);
    const double s24_a2 = bench_mode(false, true);
    const double s24_leg = 0.5 * (s24_a1 + s24_a2);
    const double s24_tr  = 0.5 * (s24_b1 + s24_b2);

    const double c1_bw  = (2.097152) / (c1_tr * 1e-6) / 1000.0;   // GB/s (2 MiB state read)
    const double s24_bw = (G * 2.097152) / (s24_tr * 1e-6) / 1000.0;
    std::printf("  C1  (G=1, T=5):  legacy=%.1f us  transposed=%.1f us (%.2fx, ~%.0f GB/s)\n",
                c1_leg, c1_tr, c1_leg / std::max(c1_tr, 0.1), c1_bw);
    std::printf("  S24 (G=6, T=24): legacy=%.1f us  transposed=%.1f us (%.2fx, ~%.0f GB/s)\n",
                s24_leg, s24_tr, s24_leg / std::max(s24_tr, 0.1), s24_bw);
    CK(cudaFree(d_flush));
}

}  // namespace

int main() {
    int dev = 0;
    cudaDeviceProp prop{};
    CK(cudaGetDevice(&dev));
    CK(cudaGetDeviceProperties(&prop, dev));
    std::printf("=== agx_gdn_transposed_zbarrier_gpu_test (dev=%d %s sm_%d%d) ===\n",
                dev, prop.name, prop.major, prop.minor);

    const bool s1 = run_suite1_parity();
    const bool s2 = run_suite2_30layer_chain();
    const bool s3 = run_suite3_all_paths_and_guards();
    const bool s4 = run_suite4_transpose_and_conv_file();
    const bool s5 = run_suite5_cuda_graph();
    run_suite6_cold_l2_abba();

    set_transposed_env(false);
    const bool all_ok = s1 && s2 && s3 && s4 && s5;
    std::printf("\n=== SUMMARY: %s ===\n", all_ok ? "ALL PASS" : "FAILED");
    return all_ok ? 0 : 1;
}
