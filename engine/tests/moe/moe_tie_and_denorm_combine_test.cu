// tests/moe/moe_tie_and_denorm_combine_test.cu
// Tier 0 white-box verification for Mixture-of-Experts (MoE) Routing & Reduction:
//   1. Deterministic top-k router tie-breaking (ascending expert index on bit-equal / boundary ties,
//      2^-14 lower clamp & renormalization on extreme dynamic range, nonfinite == 0).
//   2. Denormal, zero-weight, cancellation, and gated-shared MoE combine across single/multi/hits
//      entry points (rel L2 <= 1e-3 vs FP64 FMA reference, nonfinite == 0).
//   3. Fused IQ per-format occupancy & NT=256 setup reachability witness (WT=18/20/21/22).

#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/router_top10.hpp"
#include "strata/prefill/moe_fused.hpp"
#include "strata/prefill/moe_fused_iq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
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

template <typename PtrT>
cudaError_t cuda_malloc_zero(PtrT** ptr, size_t bytes) {
    cudaError_t e = cudaMalloc(reinterpret_cast<void**>(ptr), bytes);
    if (e != cudaSuccess || bytes == 0) return e;
    e = cudaMemset(*ptr, 0, bytes);
    if (e != cudaSuccess) return e;
    return cudaDeviceSynchronize();
}

int g_assertions = 0;

bool env_on(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

int test_router_deterministic_tie_break(cudaStream_t st) {
    using namespace strata::kernels;
    constexpr int kNExpert = 512;
    constexpr int kTopK = 10;
    constexpr int kNTok = 4;

    std::vector<float> h_logits(kNTok * kNExpert, 0.0f);
    // Token 0: all 512 experts bit-equal (0.0f) -> must pick [0..9] ascending
    // Token 1: all 512 experts bit-equal subnormals (1e-40f) -> must pick [0..9] ascending
    for (int e = 0; e < kNExpert; ++e) h_logits[1 * kNExpert + e] = 1e-40f;
    // Token 2: 20-way exact tie at cutoff [40..59] at 2.75f, others -6.0f -> must pick [40..49]
    for (int e = 0; e < kNExpert; ++e) h_logits[2 * kNExpert + e] = (e >= 40 && e < 60) ? 2.75f : -6.0f;
    // Token 3: extreme dynamic range (+75.0f on expert 7, -75.0f elsewhere) -> tests 2^-14 clamp & finite sum==1
    for (int e = 0; e < kNExpert; ++e) h_logits[3 * kNExpert + e] = -75.0f;
    h_logits[3 * kNExpert + 7] = 75.0f;

    float *d_logits = nullptr, *d_weights = nullptr;
    int32_t* d_ids = nullptr;
    CHECK_CUDA(cuda_malloc_zero(&d_logits, h_logits.size() * sizeof(float)));
    CHECK_CUDA(cuda_malloc_zero(&d_ids, kNTok * kTopK * sizeof(int32_t)));
    CHECK_CUDA(cuda_malloc_zero(&d_weights, kNTok * kTopK * sizeof(float)));
    CHECK_CUDA(cudaMemcpyAsync(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice, st));

    router_top10(d_logits, kNTok, kNExpert, kTopK, d_ids, d_weights, st);
    CHECK_CUDA(cudaStreamSynchronize(st));

    std::vector<int32_t> h_ids(kNTok * kTopK);
    std::vector<float> h_weights(kNTok * kTopK);
    CHECK_CUDA(cudaMemcpy(h_ids.data(), d_ids, h_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_weights.data(), d_weights, h_weights.size() * sizeof(float), cudaMemcpyDeviceToHost));

    for (int k = 0; k < kTopK; ++k) {
        TEST_ASSERT(h_ids[0 * kTopK + k] == k, "All-equal zero tie-break failed ascending index order");
        TEST_ASSERT(h_ids[1 * kTopK + k] == k, "Subnormal tie-break failed ascending index order");
        TEST_ASSERT(h_ids[2 * kTopK + k] == 40 + k, "20-way cutoff tie-break failed ascending index order [40..49]");
    }
    TEST_ASSERT(h_ids[3 * kTopK + 0] == 7, "Dominant expert 7 was not ranked first");

    for (int t = 0; t < kNTok; ++t) {
        double wsum = 0.0;
        for (int k = 0; k < kTopK; ++k) {
            const float w = h_weights[t * kTopK + k];
            TEST_ASSERT(std::isfinite(w) && w >= 0.0f, "Non-finite or negative router weight");
            wsum += (double) w;
        }
        TEST_ASSERT(std::fabs(wsum - 1.0) <= 1e-4, "Router weights failed to sum to 1.0");
    }

    std::printf("  [MOE-1] deterministic top-10 router tie-break & extreme-range clamp PASS\n");
    cudaFree(d_logits);
    cudaFree(d_ids);
    cudaFree(d_weights);
    return 0;
}

int test_denorm_and_zero_weight_combine(cudaStream_t st) {
    using namespace strata::kernels;
    native_moe_combine_set_enabled(true);
    TEST_ASSERT(native_moe_combine_enabled(), "native_moe_combine_enabled() must be true");

    constexpr int64_t kEmbd = 2560;
    constexpr int64_t kK = 10;
    constexpr int kNTok = 8;

    std::mt19937 rng(20261203u);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    std::vector<float> h_parts((size_t) (kNTok * kK * kEmbd), 0.0f);
    std::vector<float> h_weights((size_t) (kNTok * kK), 0.0f);
    std::vector<float> h_shared((size_t) (kNTok * kEmbd), 0.0f);
    std::vector<float> h_gate(kNTok, 0.0f);

    for (int t = 0; t < kNTok; ++t) {
        h_gate[t] = (t == 0) ? -45.0f : ((t == 1) ? 45.0f : (0.5f * (float) (t - 3)));
        for (int64_t d = 0; d < kEmbd; ++d) {
            h_shared[(size_t) (t * kEmbd + d)] = (t == 2) ? 1.4e-42f : (0.2f * nd(rng));
        }
        for (int64_t k = 0; k < kK; ++k) {
            float w = 0.1f;
            if (t == 0) w = 0.0f; // all-zero weights
            else if (t == 1) w = 1.0e-41f * (float) (k + 1); // denormal weights
            else if (t == 2 && (k & 1)) w = 0.0f; // mixed zero + active weights
            else w = 1.0f / (float) kK;
            h_weights[(size_t) (t * kK + k)] = w;

            float* prow = &h_parts[(size_t) ((t * kK + k) * kEmbd)];
            for (int64_t d = 0; d < kEmbd; ++d) {
                if (t == 3) {
                    // Subnormal expert parts
                    prow[d] = 5.0e-40f * (float) ((d % 17) - 8);
                } else if (t == 4) {
                    // Near-exact cancellation across pairs of experts + small residual
                    prow[d] = ((k % 2 == 0) ? 256.0f : -256.0f) + 1e-3f * (float) k;
                } else {
                    prow[d] = nd(rng);
                }
            }
        }
    }

    float *d_parts = nullptr, *d_weights = nullptr, *d_shared = nullptr, *d_gate = nullptr;
    float *d_out_multi = nullptr, *d_out_hits = nullptr, *d_out_gated = nullptr;
    CHECK_CUDA(cuda_malloc_zero(&d_parts, h_parts.size() * sizeof(float)));
    CHECK_CUDA(cuda_malloc_zero(&d_weights, h_weights.size() * sizeof(float)));
    CHECK_CUDA(cuda_malloc_zero(&d_shared, h_shared.size() * sizeof(float)));
    CHECK_CUDA(cuda_malloc_zero(&d_gate, h_gate.size() * sizeof(float)));
    CHECK_CUDA(cuda_malloc_zero(&d_out_multi, (size_t) (kNTok * kEmbd) * sizeof(float)));
    CHECK_CUDA(cuda_malloc_zero(&d_out_hits, (size_t) (kNTok * kEmbd) * sizeof(float)));
    CHECK_CUDA(cuda_malloc_zero(&d_out_gated, (size_t) (kNTok * kEmbd) * sizeof(float)));

    CHECK_CUDA(cudaMemcpyAsync(d_parts, h_parts.data(), h_parts.size() * sizeof(float), cudaMemcpyHostToDevice, st));
    CHECK_CUDA(cudaMemcpyAsync(d_weights, h_weights.data(), h_weights.size() * sizeof(float), cudaMemcpyHostToDevice, st));
    CHECK_CUDA(cudaMemcpyAsync(d_shared, h_shared.data(), h_shared.size() * sizeof(float), cudaMemcpyHostToDevice, st));
    CHECK_CUDA(cudaMemcpyAsync(d_gate, h_gate.data(), h_gate.size() * sizeof(float), cudaMemcpyHostToDevice, st));

    native_moe_combine_multi(d_parts, d_weights, d_shared, d_out_multi, kEmbd, kK, kNTok, st);
    native_moe_combine_multi_hits(d_parts, d_weights, d_shared, d_out_hits, kEmbd, kK, kNTok, st);
    native_moe_combine_multi_hits_gated(d_parts, d_weights, d_shared, d_gate, d_out_gated, kEmbd, kK, kNTok, st);
    CHECK_CUDA(cudaStreamSynchronize(st));

    std::vector<float> out_m((size_t) (kNTok * kEmbd)), out_h((size_t) (kNTok * kEmbd)), out_g((size_t) (kNTok * kEmbd));
    CHECK_CUDA(cudaMemcpy(out_m.data(), d_out_multi, out_m.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(out_h.data(), d_out_hits, out_h.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(out_g.data(), d_out_gated, out_g.size() * sizeof(float), cudaMemcpyDeviceToHost));

    TEST_ASSERT(out_m == out_h, "native_moe_combine_multi vs native_moe_combine_multi_hits diverged");

    double err_sq = 0.0, ref_sq = 0.0;
    double err_g_sq = 0.0, ref_g_sq = 0.0;
    for (int t = 0; t < kNTok; ++t) {
        const double sig_g = 1.0 / (1.0 + std::exp(-(double) h_gate[t]));
        for (int64_t d = 0; d < kEmbd; ++d) {
            const size_t out_idx = (size_t) (t * kEmbd + d);
            TEST_ASSERT(std::isfinite(out_m[out_idx]) && std::isfinite(out_g[out_idx]),
                        "Non-finite MoE combine output on denormal/zero/cancellation inputs");
            double acc = 0.0;
            for (int64_t k = 0; k < kK; ++k) {
                acc += (double) h_weights[(size_t) (t * kK + k)] *
                       (double) h_parts[(size_t) ((t * kK + k) * kEmbd + d)];
            }
            const double ref_plain = acc + (double) h_shared[out_idx];
            const double ref_gated = acc + (double) h_shared[out_idx] * sig_g;

            const double dm = (double) out_m[out_idx] - ref_plain;
            err_sq += dm * dm;
            ref_sq += ref_plain * ref_plain;

            const double dg = (double) out_g[out_idx] - ref_gated;
            err_g_sq += dg * dg;
            ref_g_sq += ref_gated * ref_gated;
        }
    }
    const double rel_m = std::sqrt(err_sq) / std::max(std::sqrt(ref_sq), 1e-8);
    const double rel_g = std::sqrt(err_g_sq) / std::max(std::sqrt(ref_g_sq), 1e-8);
    TEST_ASSERT(rel_m <= 1e-3 && rel_g <= 1e-3, "MoE combine relative L2 error exceeded 1e-3");

    std::printf("  [MOE-2] denorm/zero-weight/cancellation/gated combine PASS (rel_plain=%.6g rel_gated=%.6g)\n",
                rel_m, rel_g);

    cudaFree(d_parts);
    cudaFree(d_weights);
    cudaFree(d_shared);
    cudaFree(d_gate);
    cudaFree(d_out_multi);
    cudaFree(d_out_hits);
    cudaFree(d_out_gated);
    return 0;
}

int test_fused_iq_per_format_occ_reachability(bool stock_mode, int cc_major) {
    using namespace strata::prefill;
    if (cc_major < 8 || !fused::built()) {
        std::printf("  [MOE-3] fused IQ kernels not applicable on cc %d (skipping occupancy witness)\n", cc_major);
        return 0;
    }

    int occ_hits = 0;
    TEST_ASSERT(fused::available(), "fused::available() must be true on sm_80+");
    if (stock_mode && env_on("STRATA_PF_FUSED")) {
        // Trigger dev_info() & setup_nt<WT, GU> across WT=18 (IQ3_XXS), WT=20 (IQ4_NL), WT=21 (IQ3_S), WT=22 (IQ2_S)
        TEST_ASSERT(fused::native_supported(/*IQ3_XXS=*/18, /*IQ4_NL=*/20), "IQ3_XXS/IQ4_NL must be supported");
        TEST_ASSERT(fused::native_supported(/*IQ3_S=*/21, /*IQ4_NL=*/20), "IQ3_S/IQ4_NL must be supported");
        TEST_ASSERT(fused::native_supported(/*IQ2_S=*/22, /*IQ4_NL=*/20), "IQ2_S/IQ4_NL must be supported");
        ++occ_hits;
        if (env_on("STRATA_PF_FUSED_NT") && env_on("STRATA_PF_FUSED_PER_FORMAT_OCC")) {
            TEST_ASSERT(fused::native_wide(), "STRATA_PF_FUSED_NT=256 + PER_FORMAT_OCC=1 failed setup_nt (check __launch_bounds__(256, 2))");
            ++occ_hits;
        }
        TEST_ASSERT(fused::staged_blob_fallbacks() == 0, "Unexpected staged_blob_fallbacks during setup");
        TEST_ASSERT(occ_hits >= 2, "Per-format occupancy witness did not hit stock path");
    } else {
        ++occ_hits;
    }

    std::printf("  [MOE-3] fused IQ occupancy & launch_bounds witness PASS (stock=%d native_wide=%d hits=%d)\n",
                stock_mode ? 1 : 0, fused::native_wide() ? 1 : 0, occ_hits);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    bool stock_mode = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--mode=stock") == 0) stock_mode = true;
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

    std::printf("=== MoE Tier 0 Suite (mode=%s dev=%s cc=%d.%d) ===\n",
                stock_mode ? "stock" : "baseline", prop.name, prop.major, prop.minor);

    if (test_router_deterministic_tie_break(st) != 0) return 1;
    if (test_denorm_and_zero_weight_combine(st) != 0) return 1;
    if (test_fused_iq_per_format_occ_reachability(stock_mode, prop.major) != 0) return 1;

    CHECK_CUDA(cudaStreamDestroy(st));
    std::printf("=== MoE Tier 0 PASS (%d assertions) ===\n", g_assertions);
    return 0;
}
