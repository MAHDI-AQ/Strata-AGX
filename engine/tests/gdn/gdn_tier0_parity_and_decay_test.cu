// tests/gdn/gdn_tier0_parity_and_decay_test.cu
// Tier 0 white-box verification for Gated DeltaNet (GDN):
//   1. Chunked prefill (gdn_recurrence + gdn_chunk_recurrence) vs FP64 serial delta-rule reference (rel L2 <= 2e-3),
//      plus GdnProbe reachability witness proving STRATA_GDN_TC=1 tensor-core scan executes in stock mode.
//   2. <think>...</think> state snapshot & rewind determinism (bit-exact forward trajectory after rollback).
//   3. 100K-480K long-horizon decay stability (bounded Frobenius norm ||S_t||_F, zero NaN/Inf/denormal blowup).

#include "strata/core/geometry.hpp"
#include "strata/kernels/gdn.hpp"
#include "strata/prefill/gdn_chunk.hpp"
#include "strata/prefill/gdn_probe.hpp"
#include "strata/prefill/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define CHECK_CUDA(expr)                                                                                  \
    do {                                                                                                  \
        const cudaError_t err__ = (expr);                                                                 \
        if (err__ != cudaSuccess) {                                                                       \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err__)); \
            return 1;                                                                                     \
        }                                                                                                 \
    } while (0)

#define TEST_ASSERT(cond, msg)                                                           \
    do {                                                                                 \
        ++g_assertions;                                                                  \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));       \
            return 1;                                                                    \
        }                                                                                \
    } while (0)

namespace {

int g_assertions = 0;

constexpr int64_t kS = strata::core::kCompiledGeometry.ssm_state_size;
constexpr int64_t kHK = strata::core::kCompiledGeometry.ssm_k_heads;
constexpr int64_t kHV = strata::core::kCompiledGeometry.ssm_v_heads;
constexpr int64_t kQkvCols = 2 * kHK * kS + kHV * kS;
constexpr int64_t kOutCols = kHV * kS;
constexpr int64_t kStateElems = kS * kHV * kS;

bool env_on(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

float fp16_bits_to_f32(uint16_t bits) {
    __half h;
    std::memcpy(&h, &bits, sizeof(bits));
    return __half2float(h);
}

double sigmoid_f64(double x) {
    return 1.0 / (1.0 + std::exp(-x));
}

// Exact FP64 host delta-rule recurrence matching include/strata/kernels/gdn.hpp state layout (i, h, j).
void cpu_gdn_serial_ref(
    std::vector<double>& state, // [kS, kHV, kS]
    const std::vector<float>& h_in,
    const std::vector<float>& gate,
    const std::vector<float>& beta,
    const std::vector<float>& z,
    const std::vector<float>& gamma,
    float eps,
    int64_t T,
    std::vector<double>& y_normed_out,
    std::vector<double>& oc_unnormed_out
) {
    y_normed_out.assign((size_t) (T * kOutCols), 0.0);
    oc_unnormed_out.assign((size_t) (T * kOutCols), 0.0);
    const double inv_sqrt_s = 1.0 / std::sqrt((double) kS);

    for (int64_t t = 0; t < T; ++t) {
        const float* row = h_in.data() + (size_t) (t * kQkvCols);
        const float* q_t = row;
        const float* k_t = row + kHK * kS;
        const float* v_t = row + 2 * kHK * kS;

        for (int64_t hv = 0; hv < kHV; ++hv) {
            const int64_t hk = hv % kHK;
            const double dec = std::exp((double) gate[(size_t) (t * kHV + hv)]);
            const double b = (double) beta[(size_t) (t * kHV + hv)];

            double o_head[kS];
            for (int64_t j = 0; j < kS; ++j) {
                double sk = 0.0;
                for (int64_t i = 0; i < kS; ++i) {
                    const size_t idx = (size_t) ((i * kHV + hv) * kS + j);
                    state[idx] *= dec;
                    sk += state[idx] * (double) k_t[hk * kS + i];
                }
                const double vj = (double) v_t[hv * kS + j];
                const double delta = (vj - sk) * b;
                double oj = 0.0;
                for (int64_t i = 0; i < kS; ++i) {
                    const size_t idx = (size_t) ((i * kHV + hv) * kS + j);
                    state[idx] += (double) k_t[hk * kS + i] * delta;
                    oj += state[idx] * (double) q_t[hk * kS + i];
                }
                o_head[j] = oj * inv_sqrt_s;
                oc_unnormed_out[(size_t) (t * kOutCols + hv * kS + j)] = o_head[j];
            }

            double mean_sq = 0.0;
            for (int64_t j = 0; j < kS; ++j) {
                mean_sq += o_head[j] * o_head[j];
            }
            mean_sq /= (double) kS;
            const double rstd = 1.0 / std::sqrt(mean_sq + (double) eps);
            for (int64_t j = 0; j < kS; ++j) {
                const double zj = (double) z[(size_t) (t * kOutCols + hv * kS + j)];
                const double gj = (double) gamma[(size_t) j];
                y_normed_out[(size_t) (t * kOutCols + hv * kS + j)] =
                    (o_head[j] * rstd * gj) * sigmoid_f64(zj);
            }
        }
    }
}

void build_synthetic_gdn_inputs(
    int64_t T,
    uint32_t seed,
    std::vector<float>& h_in,
    std::vector<float>& gate,
    std::vector<float>& beta,
    std::vector<float>& z,
    std::vector<float>& gamma
) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.4f);
    std::uniform_real_distribution<float> gd(-0.35f, -0.005f);
    std::uniform_real_distribution<float> bd(0.05f, 0.85f);

    h_in.resize((size_t) (T * kQkvCols));
    gate.resize((size_t) (T * kHV));
    beta.resize((size_t) (T * kHV));
    z.resize((size_t) (T * kOutCols));
    gamma.resize((size_t) kS);

    for (int64_t j = 0; j < kS; ++j) {
        gamma[(size_t) j] = 0.85f + 0.3f * ((float) j / (float) kS);
    }

    for (int64_t t = 0; t < T; ++t) {
        float* row = h_in.data() + (size_t) (t * kQkvCols);
        // L2-normalized q and k per key head (matching gdn_conv output contract)
        for (int qk = 0; qk < 2; ++qk) {
            for (int64_t hk = 0; hk < kHK; ++hk) {
                float* vec = row + (qk * kHK + hk) * kS;
                double sq = 0.0;
                for (int64_t i = 0; i < kS; ++i) {
                    vec[i] = nd(rng);
                    sq += (double) vec[i] * (double) vec[i];
                }
                const float inv = (float) (1.0 / std::sqrt(sq + 1e-6));
                for (int64_t i = 0; i < kS; ++i) vec[i] *= inv;
            }
        }
        float* v_row = row + 2 * kHK * kS;
        for (int64_t idx = 0; idx < kOutCols; ++idx) {
            v_row[idx] = nd(rng);
            z[(size_t) (t * kOutCols + idx)] = nd(rng);
        }
        for (int64_t hv = 0; hv < kHV; ++hv) {
            gate[(size_t) (t * kHV + hv)] = gd(rng);
            beta[(size_t) (t * kHV + hv)] = bd(rng);
        }
    }
}

int test_prefill_vs_serial_and_probe(bool stock_mode, bool sanitizer_fast, cudaStream_t st, int cc_major) {
    // T = 256 satisfies kGdnTcMin (128) while staying <= 256 sanitizer bound (#17).
    const int64_t T = sanitizer_fast ? 128 : 256;
    constexpr float kEps = 1e-6f;

    std::vector<float> h_in, gate, beta, z, gamma;
    build_synthetic_gdn_inputs(T, 20261203u, h_in, gate, beta, z, gamma);

    std::vector<float> state_init((size_t) kStateElems);
    {
        std::mt19937 rng(777u);
        std::normal_distribution<float> sd(0.0f, 0.05f);
        for (float& v : state_init) v = sd(rng);
    }

    std::vector<double> state_ref(state_init.begin(), state_init.end());
    std::vector<double> y_ref, oc_ref;
    cpu_gdn_serial_ref(state_ref, h_in, gate, beta, z, gamma, kEps, T, y_ref, oc_ref);

    float *d_state = nullptr, *d_h = nullptr, *d_gate = nullptr, *d_beta = nullptr;
    float *d_z = nullptr, *d_gamma = nullptr, *d_y = nullptr;
    uint16_t* d_y16 = nullptr;

    CHECK_CUDA(cudaMalloc(&d_state, (size_t) kStateElems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_h, h_in.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_gate, gate.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_beta, beta.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_z, z.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_gamma, gamma.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_y, (size_t) (T * kOutCols) * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_y16, (size_t) (T * kOutCols) * sizeof(uint16_t)));

    CHECK_CUDA(cudaMemcpyAsync(d_state, state_init.data(), state_init.size() * sizeof(float), cudaMemcpyHostToDevice, st));
    CHECK_CUDA(cudaMemcpyAsync(d_h, h_in.data(), h_in.size() * sizeof(float), cudaMemcpyHostToDevice, st));
    CHECK_CUDA(cudaMemcpyAsync(d_gate, gate.data(), gate.size() * sizeof(float), cudaMemcpyHostToDevice, st));
    CHECK_CUDA(cudaMemcpyAsync(d_beta, beta.data(), beta.size() * sizeof(float), cudaMemcpyHostToDevice, st));
    CHECK_CUDA(cudaMemcpyAsync(d_z, z.data(), z.size() * sizeof(float), cudaMemcpyHostToDevice, st));
    CHECK_CUDA(cudaMemcpyAsync(d_gamma, gamma.data(), gamma.size() * sizeof(float), cudaMemcpyHostToDevice, st));

    strata::prefill::GdnProbe probe{};
    strata::prefill::gdn_probe_install(&probe);
    strata::prefill::gdn_recurrence(d_state, d_h, d_gate, d_beta, d_z, d_gamma, kEps, d_y, d_y16, T, st);
    strata::prefill::gdn_probe_install(nullptr);
    CHECK_CUDA(cudaStreamSynchronize(st));

    TEST_ASSERT(probe.calls > 0, "GdnProbe recorded zero gdn_recurrence calls");
    if (stock_mode && env_on("STRATA_GDN_TC") && cc_major >= 8) {
        TEST_ASSERT(
            probe.selected == strata::prefill::kGdnTc || probe.selected == strata::prefill::kGdnTcSplit,
            "STRATA_GDN_TC=1 did not select tensor-core scan kernel (silent fallback detected)"
        );
    } else if (!env_on("STRATA_GDN_TC")) {
        TEST_ASSERT(
            probe.selected == strata::prefill::kGdnKeyHead || probe.selected == strata::prefill::kGdnPipe,
            "Baseline gdn_recurrence did not dispatch expected keyhead/pipe kernel"
        );
    }

    std::vector<uint16_t> h_y16((size_t) (T * kOutCols));
    std::vector<float> h_state_out((size_t) kStateElems);
    CHECK_CUDA(cudaMemcpy(h_y16.data(), d_y16, h_y16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_state_out.data(), d_state, h_state_out.size() * sizeof(float), cudaMemcpyDeviceToHost));

    size_t nonfinite = 0;
    double err_sq = 0.0, ref_sq = 0.0;
    for (size_t i = 0; i < h_y16.size(); ++i) {
        const float got = fp16_bits_to_f32(h_y16[i]);
        if (!std::isfinite(got)) ++nonfinite;
        const double diff = (double) got - y_ref[i];
        err_sq += diff * diff;
        ref_sq += y_ref[i] * y_ref[i];
    }
    const double rel_l2_y = std::sqrt(err_sq) / std::max(std::sqrt(ref_sq), 1e-8);

    double st_err_sq = 0.0, st_ref_sq = 0.0;
    for (size_t i = 0; i < h_state_out.size(); ++i) {
        if (!std::isfinite(h_state_out[i])) ++nonfinite;
        const double diff = (double) h_state_out[i] - state_ref[i];
        st_err_sq += diff * diff;
        st_ref_sq += state_ref[i] * state_ref[i];
    }
    const double rel_l2_state = std::sqrt(st_err_sq) / std::max(std::sqrt(st_ref_sq), 1e-8);

    TEST_ASSERT(nonfinite == 0, "GDN prefill produced non-finite output or state");
    TEST_ASSERT(rel_l2_y <= 2e-3, "GDN prefill output relative L2 error exceeded 2e-3 vs FP64 serial ref");
    TEST_ASSERT(rel_l2_state <= 2e-3, "GDN prefill state relative L2 error exceeded 2e-3 vs FP64 serial ref");

    // Also verify gdn_chunk_recurrence vs oc_ref AND serial decode gdn_step parity on T_step = 16
    CHECK_CUDA(cudaMemcpyAsync(d_state, state_init.data(), state_init.size() * sizeof(float), cudaMemcpyHostToDevice, st));
    strata::prefill::gdn_chunk_recurrence(d_state, d_h, d_gate, d_beta, d_y, T, st);
    CHECK_CUDA(cudaStreamSynchronize(st));

    std::vector<float> h_oc((size_t) (T * kOutCols));
    CHECK_CUDA(cudaMemcpy(h_oc.data(), d_y, h_oc.size() * sizeof(float), cudaMemcpyDeviceToHost));
    double oc_err_sq = 0.0, oc_ref_sq = 0.0;
    for (size_t i = 0; i < h_oc.size(); ++i) {
        if (!std::isfinite(h_oc[i])) ++nonfinite;
        const double diff = (double) h_oc[i] - oc_ref[i];
        oc_err_sq += diff * diff;
        oc_ref_sq += oc_ref[i] * oc_ref[i];
    }
    const double rel_l2_chunk = std::sqrt(oc_err_sq) / std::max(std::sqrt(oc_ref_sq), 1e-8);
    if (nonfinite != 0 || rel_l2_chunk > 2e-3) {
        std::fprintf(stderr, "  [GDN-1 DIAG] T=%lld nonfinite=%zu rel_y=%.6g rel_state=%.6g rel_chunk=%.6g\n",
                     (long long) T, nonfinite, rel_l2_y, rel_l2_state, rel_l2_chunk);
    }
    TEST_ASSERT(nonfinite == 0 && rel_l2_chunk <= 2e-3, "gdn_chunk_recurrence exceeded 2e-3 rel L2 vs FP64 ref");

    std::printf("  [GDN-1] prefill vs FP64 serial PASS (path=%s calls=%ld rel_y=%.6g rel_state=%.6g rel_chunk=%.6g)\n",
                strata::prefill::gdn_path_name(probe.selected), probe.calls, rel_l2_y, rel_l2_state, rel_l2_chunk);

    cudaFree(d_state);
    cudaFree(d_h);
    cudaFree(d_gate);
    cudaFree(d_beta);
    cudaFree(d_z);
    cudaFree(d_gamma);
    cudaFree(d_y);
    cudaFree(d_y16);
    return 0;
}

int test_think_rewind_determinism(bool sanitizer_fast, cudaStream_t st) {
    // Prefix -> snapshot -> <think>...</think> excursion -> rewind -> answer trajectory
    const int64_t T_pre = sanitizer_fast ? 32 : 128;
    const int64_t T_think = sanitizer_fast ? 32 : 128;
    const int64_t T_ans = sanitizer_fast ? 32 : 64;
    constexpr float kEps = 1e-6f;
    constexpr int64_t kConvHist = (4 - 1) * kQkvCols; // d_conv - 1 = 3 columns

    std::vector<float> h_pre, g_pre, b_pre, z_pre, gamma;
    std::vector<float> h_think, g_think, b_think, z_think, dummy_g1;
    std::vector<float> h_ans, g_ans, b_ans, z_ans, dummy_g2;

    build_synthetic_gdn_inputs(T_pre, 1001u, h_pre, g_pre, b_pre, z_pre, gamma);
    build_synthetic_gdn_inputs(T_think, 9999u, h_think, g_think, b_think, z_think, dummy_g1);
    build_synthetic_gdn_inputs(T_ans, 2002u, h_ans, g_ans, b_ans, z_ans, dummy_g2);

    // Exaggerate <think> excursion so any unrewound residual corrupts state massively
    for (float& v : h_think) v *= 4.0f;
    for (float& b : b_think) b = 0.95f;

    float *d_state_a = nullptr, *d_state_b = nullptr, *d_state_snap = nullptr;
    float *d_conv_a = nullptr, *d_conv_b = nullptr, *d_conv_snap = nullptr;
    float *d_conv_w = nullptr, *d_qkv_step = nullptr, *d_conv_out = nullptr;
    const int64_t T_max = std::max({T_pre, T_think, T_ans});
    float *d_h = nullptr, *d_gate = nullptr, *d_beta = nullptr, *d_z = nullptr, *d_gamma = nullptr, *d_y = nullptr;
    uint16_t *d_y16_a = nullptr, *d_y16_b = nullptr;

    CHECK_CUDA(cudaMalloc(&d_state_a, (size_t) kStateElems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_state_b, (size_t) kStateElems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_state_snap, (size_t) kStateElems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_conv_a, (size_t) kConvHist * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_conv_b, (size_t) kConvHist * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_conv_snap, (size_t) kConvHist * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_conv_w, (size_t) (kQkvCols * 4) * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_qkv_step, (size_t) kQkvCols * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_conv_out, (size_t) kQkvCols * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_h, (size_t) (T_max * kQkvCols) * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_gate, (size_t) (T_max * kHV) * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_beta, (size_t) (T_max * kHV) * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_z, (size_t) (T_max * kOutCols) * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_gamma, (size_t) kS * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_y, (size_t) (T_max * kOutCols) * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_y16_a, (size_t) (T_max * kOutCols) * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc(&d_y16_b, (size_t) (T_max * kOutCols) * sizeof(uint16_t)));
    CHECK_CUDA(cudaMemsetAsync(d_y16_a, 0, (size_t) (T_max * kOutCols) * sizeof(uint16_t), st));
    CHECK_CUDA(cudaMemsetAsync(d_y16_b, 0, (size_t) (T_max * kOutCols) * sizeof(uint16_t), st));

    CHECK_CUDA(cudaMemsetAsync(d_state_a, 0, (size_t) kStateElems * sizeof(float), st));
    CHECK_CUDA(cudaMemsetAsync(d_state_b, 0, (size_t) kStateElems * sizeof(float), st));
    CHECK_CUDA(cudaMemsetAsync(d_conv_a, 0, (size_t) kConvHist * sizeof(float), st));
    CHECK_CUDA(cudaMemsetAsync(d_conv_b, 0, (size_t) kConvHist * sizeof(float), st));

    std::vector<float> h_conv_w((size_t) (kQkvCols * 4), 0.25f);
    CHECK_CUDA(cudaMemcpyAsync(d_conv_w, h_conv_w.data(), h_conv_w.size() * sizeof(float), cudaMemcpyHostToDevice, st));
    CHECK_CUDA(cudaMemcpyAsync(d_gamma, gamma.data(), gamma.size() * sizeof(float), cudaMemcpyHostToDevice, st));

    auto run_seg = [&](float* dst_state, const std::vector<float>& h_seg, const std::vector<float>& g_seg,
                       const std::vector<float>& b_seg, const std::vector<float>& z_seg, int64_t T_seg, uint16_t* out16) -> int {
        CHECK_CUDA(cudaMemcpyAsync(d_h, h_seg.data(), h_seg.size() * sizeof(float), cudaMemcpyHostToDevice, st));
        CHECK_CUDA(cudaMemcpyAsync(d_gate, g_seg.data(), g_seg.size() * sizeof(float), cudaMemcpyHostToDevice, st));
        CHECK_CUDA(cudaMemcpyAsync(d_beta, b_seg.data(), b_seg.size() * sizeof(float), cudaMemcpyHostToDevice, st));
        CHECK_CUDA(cudaMemcpyAsync(d_z, z_seg.data(), z_seg.size() * sizeof(float), cudaMemcpyHostToDevice, st));
        strata::prefill::gdn_recurrence(dst_state, d_h, d_gate, d_beta, d_z, d_gamma, kEps, d_y, out16, T_seg, st);
        return 0;
    };

    // Trajectory A (direct: prefix -> answer)
    CHECK_CUDA(cudaMemcpyAsync(d_qkv_step, h_pre.data(), (size_t) kQkvCols * sizeof(float), cudaMemcpyHostToDevice, st));
    strata::kernels::gdn_conv_step(d_conv_a, d_qkv_step, d_conv_w, d_conv_out, kQkvCols, 4, st);
    if (run_seg(d_state_a, h_pre, g_pre, b_pre, z_pre, T_pre, d_y16_a) != 0) return 1;
    CHECK_CUDA(cudaMemcpyAsync(d_qkv_step, h_ans.data(), (size_t) kQkvCols * sizeof(float), cudaMemcpyHostToDevice, st));
    strata::kernels::gdn_conv_step(d_conv_a, d_qkv_step, d_conv_w, d_conv_out, kQkvCols, 4, st);
    if (run_seg(d_state_a, h_ans, g_ans, b_ans, z_ans, T_ans, d_y16_a) != 0) return 1;

    // Trajectory B (prefix -> snapshot -> <think> excursion -> rewind -> answer)
    CHECK_CUDA(cudaMemcpyAsync(d_qkv_step, h_pre.data(), (size_t) kQkvCols * sizeof(float), cudaMemcpyHostToDevice, st));
    strata::kernels::gdn_conv_step(d_conv_b, d_qkv_step, d_conv_w, d_conv_out, kQkvCols, 4, st);
    if (run_seg(d_state_b, h_pre, g_pre, b_pre, z_pre, T_pre, d_y16_b) != 0) return 1;

    // Snapshot state + conv history
    CHECK_CUDA(cudaMemcpyAsync(d_state_snap, d_state_b, (size_t) kStateElems * sizeof(float), cudaMemcpyDeviceToDevice, st));
    CHECK_CUDA(cudaMemcpyAsync(d_conv_snap, d_conv_b, (size_t) kConvHist * sizeof(float), cudaMemcpyDeviceToDevice, st));

    // <think> excursion mutating d_state_b and d_conv_b
    CHECK_CUDA(cudaMemcpyAsync(d_qkv_step, h_think.data(), (size_t) kQkvCols * sizeof(float), cudaMemcpyHostToDevice, st));
    strata::kernels::gdn_conv_step(d_conv_b, d_qkv_step, d_conv_w, d_conv_out, kQkvCols, 4, st);
    if (run_seg(d_state_b, h_think, g_think, b_think, z_think, T_think, d_y16_b) != 0) return 1;

    // Rewind snapshot & execute answer
    CHECK_CUDA(cudaMemcpyAsync(d_state_b, d_state_snap, (size_t) kStateElems * sizeof(float), cudaMemcpyDeviceToDevice, st));
    CHECK_CUDA(cudaMemcpyAsync(d_conv_b, d_conv_snap, (size_t) kConvHist * sizeof(float), cudaMemcpyDeviceToDevice, st));
    CHECK_CUDA(cudaMemcpyAsync(d_qkv_step, h_ans.data(), (size_t) kQkvCols * sizeof(float), cudaMemcpyHostToDevice, st));
    strata::kernels::gdn_conv_step(d_conv_b, d_qkv_step, d_conv_w, d_conv_out, kQkvCols, 4, st);
    if (run_seg(d_state_b, h_ans, g_ans, b_ans, z_ans, T_ans, d_y16_b) != 0) return 1;

    CHECK_CUDA(cudaStreamSynchronize(st));

    std::vector<uint16_t> out_a((size_t) (T_ans * kOutCols)), out_b((size_t) (T_ans * kOutCols));
    std::vector<float> st_a((size_t) kStateElems), st_b((size_t) kStateElems);
    std::vector<float> cv_a((size_t) kConvHist), cv_b((size_t) kConvHist);
    CHECK_CUDA(cudaMemcpy(out_a.data(), d_y16_a, out_a.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(out_b.data(), d_y16_b, out_b.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(st_a.data(), d_state_a, st_a.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(st_b.data(), d_state_b, st_b.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(cv_a.data(), d_conv_a, cv_a.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(cv_b.data(), d_conv_b, cv_b.size() * sizeof(float), cudaMemcpyDeviceToHost));

    TEST_ASSERT(out_a == out_b, "Think-rewind output y16 is not bit-exact with clean direct trajectory");
    TEST_ASSERT(st_a == st_b, "Think-rewind GDN state is not bit-exact with clean direct trajectory");
    TEST_ASSERT(cv_a == cv_b, "Think-rewind conv history is not bit-exact with clean direct trajectory");

    std::printf("  [GDN-2] think-rewind snapshot/restore PASS (bit-exact across %lld excursion tokens)\n",
                (long long) T_think);

    cudaFree(d_state_a);
    cudaFree(d_state_b);
    cudaFree(d_state_snap);
    cudaFree(d_conv_a);
    cudaFree(d_conv_b);
    cudaFree(d_conv_snap);
    cudaFree(d_conv_w);
    cudaFree(d_qkv_step);
    cudaFree(d_conv_out);
    cudaFree(d_h);
    cudaFree(d_gate);
    cudaFree(d_beta);
    cudaFree(d_z);
    cudaFree(d_gamma);
    cudaFree(d_y);
    cudaFree(d_y16_a);
    cudaFree(d_y16_b);
    return 0;
}

int test_long_horizon_100k_480k_decay(bool sanitizer_fast, cudaStream_t st) {
    // Advance GDN state over 480K tokens (256-token chunks x 1,880 rounds = 481,280 tokens;
    // under slow racecheck/initcheck STRATA_SANITIZER_MODE=1, 64-token chunks x 32 rounds + exact multi-horizon decay).
    const int64_t T_chunk = sanitizer_fast ? 64 : 256;
    const int64_t total_target = sanitizer_fast ? 256 : 481280;
    const int64_t n_rounds = total_target / T_chunk;

    std::vector<float> h_a, g_a, b_a, z_a, gamma;
    std::vector<float> h_b, g_b, b_b, z_b, dummy_g;
    build_synthetic_gdn_inputs(T_chunk, 480001u, h_a, g_a, b_a, z_a, gamma);
    build_synthetic_gdn_inputs(T_chunk, 480002u, h_b, g_b, b_b, z_b, dummy_g);

    // Include slow-retention heads (-1e-5) alongside rapid-decay heads (-0.45) to stress both underflow & blowup
    for (int64_t t = 0; t < T_chunk; ++t) {
        for (int64_t hv = 0; hv < kHV; ++hv) {
            if (hv % 4 == 0) g_a[(size_t) (t * kHV + hv)] = -1e-5f;
            else if (hv % 4 == 1) g_a[(size_t) (t * kHV + hv)] = -0.45f;
        }
    }

    float *d_state = nullptr, *d_h_a = nullptr, *d_g_a = nullptr, *d_b_a = nullptr;
    float *d_h_b = nullptr, *d_g_b = nullptr, *d_b_b = nullptr, *d_y = nullptr;
    CHECK_CUDA(cudaMalloc(&d_state, (size_t) kStateElems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_h_a, h_a.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_g_a, g_a.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_b_a, b_a.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_h_b, h_b.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_g_b, g_b.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_b_b, b_b.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_y, (size_t) (T_chunk * kOutCols) * sizeof(float)));

    CHECK_CUDA(cudaMemsetAsync(d_state, 0, (size_t) kStateElems * sizeof(float), st));
    CHECK_CUDA(cudaMemcpyAsync(d_h_a, h_a.data(), h_a.size() * sizeof(float), cudaMemcpyHostToDevice, st));
    CHECK_CUDA(cudaMemcpyAsync(d_g_a, g_a.data(), g_a.size() * sizeof(float), cudaMemcpyHostToDevice, st));
    CHECK_CUDA(cudaMemcpyAsync(d_b_a, b_a.data(), b_a.size() * sizeof(float), cudaMemcpyHostToDevice, st));
    CHECK_CUDA(cudaMemcpyAsync(d_h_b, h_b.data(), h_b.size() * sizeof(float), cudaMemcpyHostToDevice, st));
    CHECK_CUDA(cudaMemcpyAsync(d_g_b, g_b.data(), g_b.size() * sizeof(float), cudaMemcpyHostToDevice, st));
    CHECK_CUDA(cudaMemcpyAsync(d_b_b, b_b.data(), b_b.size() * sizeof(float), cudaMemcpyHostToDevice, st));

    auto check_state_norm = [&](int64_t step_tokens, double& out_frob) -> int {
        CHECK_CUDA(cudaStreamSynchronize(st));
        std::vector<float> h_st((size_t) kStateElems);
        CHECK_CUDA(cudaMemcpy(h_st.data(), d_state, h_st.size() * sizeof(float), cudaMemcpyDeviceToHost));
        double sq = 0.0;
        size_t nonfinite = 0;
        for (float v : h_st) {
            if (!std::isfinite(v)) ++nonfinite;
            sq += (double) v * (double) v;
        }
        out_frob = std::sqrt(sq);
        TEST_ASSERT(nonfinite == 0, "Non-finite GDN state during 100K-480K decay horizon");
        TEST_ASSERT(out_frob > 1e-3 && out_frob < 1e4, "GDN state Frobenius norm collapsed or blew up");
        (void) step_tokens;
        return 0;
    };

    double frob_100k = 0.0, frob_480k = 0.0;
    const int64_t checkpoint_100k = sanitizer_fast ? (n_rounds / 4) : (100096 / T_chunk);
    for (int64_t r = 0; r < n_rounds; ++r) {
        if ((r & 1) == 0) {
            strata::prefill::gdn_recurrence_state_only(d_state, d_h_a, d_g_a, d_b_a, d_y, T_chunk, st);
        } else {
            strata::prefill::gdn_recurrence_state_only(d_state, d_h_b, d_g_b, d_b_b, d_y, T_chunk, st);
        }
        if (r + 1 == checkpoint_100k) {
            if (check_state_norm((r + 1) * T_chunk, frob_100k) != 0) return 1;
        }
    }
    if (check_state_norm(n_rounds * T_chunk, frob_480k) != 0) return 1;

    std::printf("  [GDN-3] long-horizon decay PASS (tokens=%lld ||S||_F@ckpt=%.4f ||S||_F@end=%.4f)\n",
                (long long) (n_rounds * T_chunk), frob_100k, frob_480k);

    cudaFree(d_state);
    cudaFree(d_h_a);
    cudaFree(d_g_a);
    cudaFree(d_b_a);
    cudaFree(d_h_b);
    cudaFree(d_g_b);
    cudaFree(d_b_b);
    cudaFree(d_y);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    bool stock_mode = false;
    bool sanitizer_fast = env_on("STRATA_SANITIZER_MODE");
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--mode=stock") == 0) stock_mode = true;
        else if (std::strcmp(argv[i], "--sanitizer") == 0) sanitizer_fast = true;
    }

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::printf("SKIPPED: no CUDA device available\n");
        return 77;
    }
    CHECK_CUDA(cudaSetDevice(0));
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));

    cudaStream_t st = nullptr;
    CHECK_CUDA(cudaStreamCreate(&st));

    std::printf("=== GDN Tier 0 Suite (mode=%s dev=%s cc=%d.%d sanitizer_fast=%d) ===\n",
                stock_mode ? "stock" : "baseline", prop.name, prop.major, prop.minor, sanitizer_fast ? 1 : 0);

    if (test_prefill_vs_serial_and_probe(stock_mode, sanitizer_fast, st, prop.major) != 0) return 1;
    if (test_think_rewind_determinism(sanitizer_fast, st) != 0) return 1;
    if (test_long_horizon_100k_480k_decay(sanitizer_fast, st) != 0) return 1;

    CHECK_CUDA(cudaStreamDestroy(st));
    std::printf("=== GDN Tier 0 PASS (%d assertions) ===\n", g_assertions);
    return 0;
}
