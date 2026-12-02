// tests/sampler/sampler_batch_invariance_and_adversarial_test.cu
// Tier 0 white-box verification for Sampler & P0-2 Constrained Decoding Soundness:
//   1. Dynamic batch slot invariance across B in {1, 2, 4, 8} (dense & sparse slot masks,
//      both inverse-CDF and STRATA_SPEC_GUMBEL=1): 100% identical sampled token ID (0/N mismatches)
//      and |logprob_diff| <= 1e-5.
//   2. P0-2 DRAM logit materialization guard (native_fp8.cu + native_head_gemv.cuh):
//      0/N banned-token emissions under logit_bias/penalties/filters, guard reachability hits > 0,
//      and non-zero (seed, counter) propagation.
//   3. Adversarial NaN / +Inf / -Inf / subnormal / all-banned masks: 0 hangs, 0 OOB, 0 CUDA errors.

#include "strata/core/native_fp8.hpp"
#include "strata/kernels/native_head_constraints.hpp"
#include "strata/kernels/sampler.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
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

double compute_token_logprob_f64(const float* logits, int V, int tok) {
    double m = -1e300;
    for (int v = 0; v < V; ++v) {
        if ((double) logits[v] > m) m = (double) logits[v];
    }
    double sum = 0.0;
    for (int v = 0; v < V; ++v) {
        sum += std::exp((double) logits[v] - m);
    }
    return ((double) logits[tok] - m) - std::log(sum);
}

int test_dynamic_batch_invariance(bool stock_mode, bool sanitizer_fast, cudaStream_t st) {
    using namespace strata::kernels;
    constexpr int V = 1024;
    constexpr int kHistLen = 16;
    const int n_trials = sanitizer_fast ? 2 : 32;

    std::mt19937 rng(20261203u);
    std::normal_distribution<float> nd(0.0f, 1.8f);

    std::vector<float> probe_logits(V);
    for (int v = 0; v < V; ++v) probe_logits[v] = nd(rng);
    int32_t probe_hist[kHistLen];
    for (int i = 0; i < kHistLen; ++i) probe_hist[i] = (i * 13) % V;

    float* d_logits = nullptr;
    int32_t *d_hist = nullptr, *d_out = nullptr;
    uint64_t* d_ctrs = nullptr;
    CHECK_CUDA(cuda_malloc_zero(&d_logits, 8 * V * sizeof(float)));
    CHECK_CUDA(cuda_malloc_zero(&d_hist, 8 * kHistLen * sizeof(int32_t)));
    CHECK_CUDA(cuda_malloc_zero(&d_out, 8 * sizeof(int32_t)));
    CHECK_CUDA(cuda_malloc_zero(&d_ctrs, 8 * sizeof(uint64_t)));

    const int batch_sizes[4] = {1, 2, 4, 8};
    int total_checks = 0;
    int mismatches = 0;

    for (int gumbel_mode = 0; gumbel_mode < 2; ++gumbel_mode) {
        if (gumbel_mode == 1 && !stock_mode && !env_on("STRATA_SPEC_GUMBEL")) {
            // Still test explicit sp.gumbel = true in both modes!
        }
        for (int trial = 0; trial < n_trials; ++trial) {
            const uint64_t target_ctr = 1000ull + (uint64_t) trial;
            SamplerParams sp{};
            sp.top_k = 32;
            sp.top_p = 0.92f;
            sp.min_p = 0.04f;
            sp.temperature = 0.85f;
            sp.penalty_last_n = kHistLen;
            sp.penalty_repeat = 1.15f;
            sp.penalty_freq = 0.08f;
            sp.penalty_present = 0.05f;
            sp.seed = 0xCAFEBABE12345678ull;
            sp.counter = target_ctr;
            sp.greedy = false;
            sp.gumbel = (gumbel_mode == 1);

            // Reference B=1 at slot 0
            CHECK_CUDA(cudaMemcpyAsync(d_logits, probe_logits.data(), V * sizeof(float), cudaMemcpyHostToDevice, st));
            CHECK_CUDA(cudaMemcpyAsync(d_hist, probe_hist, kHistLen * sizeof(int32_t), cudaMemcpyHostToDevice, st));
            CHECK_CUDA(cudaMemcpyAsync(d_ctrs, &target_ctr, sizeof(uint64_t), cudaMemcpyHostToDevice, st));
            sample_tokens(d_logits, 1, V, d_hist, kHistLen, sp, d_out, st, d_ctrs);
            CHECK_CUDA(cudaStreamSynchronize(st));

            int32_t ref_tok = -1;
            CHECK_CUDA(cudaMemcpy(&ref_tok, d_out, sizeof(int32_t), cudaMemcpyDeviceToHost));
            TEST_ASSERT(ref_tok >= 0 && ref_tok < V, "Reference B=1 produced OOB token");
            const double ref_logprob = compute_token_logprob_f64(probe_logits.data(), V, ref_tok);

            // Test every active slot b in {0 .. B-1} across B in {1, 2, 4, 8} with noisy / sparse neighbor slots
            for (int B : batch_sizes) {
                for (int b = 0; b < B; ++b) {
                    std::vector<float> h_batch_l((size_t) (B * V));
                    std::vector<int32_t> h_batch_h((size_t) (B * kHistLen), -1);
                    std::vector<uint64_t> h_ctrs((size_t) B, 0);

                    for (int r = 0; r < B; ++r) {
                        if (r == b) {
                            std::copy(probe_logits.begin(), probe_logits.end(), h_batch_l.begin() + (size_t) (r * V));
                            std::memcpy(&h_batch_h[(size_t) (r * kHistLen)], probe_hist, sizeof(probe_hist));
                            h_ctrs[(size_t) r] = target_ctr;
                        } else if ((r & 1) == 0) {
                            // Sparse inactive-like slot: extreme flat negative logits
                            std::fill(h_batch_l.begin() + (size_t) (r * V), h_batch_l.begin() + (size_t) ((r + 1) * V), -50.0f);
                            h_batch_l[(size_t) (r * V + (r % V))] = 10.0f;
                            h_ctrs[(size_t) r] = 999999ull + (uint64_t) r;
                        } else {
                            // Wildly different neighbor distribution
                            for (int v = 0; v < V; ++v) {
                                h_batch_l[(size_t) (r * V + v)] = 25.0f * std::cos(0.11f * (float) (v + r + trial));
                            }
                            for (int i = 0; i < kHistLen; ++i) h_batch_h[(size_t) (r * kHistLen + i)] = (i + r) % V;
                            h_ctrs[(size_t) r] = 50000ull + (uint64_t) (r * 17 + trial);
                        }
                    }

                    CHECK_CUDA(cudaMemcpyAsync(d_logits, h_batch_l.data(), h_batch_l.size() * sizeof(float), cudaMemcpyHostToDevice, st));
                    CHECK_CUDA(cudaMemcpyAsync(d_hist, h_batch_h.data(), h_batch_h.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st));
                    CHECK_CUDA(cudaMemcpyAsync(d_ctrs, h_ctrs.data(), h_ctrs.size() * sizeof(uint64_t), cudaMemcpyHostToDevice, st));

                    sample_tokens(d_logits, B, V, d_hist, kHistLen, sp, d_out, st, d_ctrs);
                    CHECK_CUDA(cudaStreamSynchronize(st));

                    std::vector<int32_t> h_out((size_t) B, -1);
                    CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, (size_t) B * sizeof(int32_t), cudaMemcpyDeviceToHost));

                    const int32_t got_tok = h_out[(size_t) b];
                    if (got_tok != ref_tok) ++mismatches;
                    const double got_logprob = compute_token_logprob_f64(&h_batch_l[(size_t) (b * V)], V, got_tok);
                    TEST_ASSERT(std::fabs(got_logprob - ref_logprob) <= 1e-5, "Slot logprob drifted > 1e-5");
                    ++total_checks;
                }
            }
        }
    }

    TEST_ASSERT(mismatches == 0 && total_checks > 0, "Dynamic batch invariance failed (non-zero slot mismatches)");
    std::printf("  [SAMPLER-1] dynamic batch slot invariance PASS (checks=%d mismatches=0 batch_rows_env=%d)\n",
                total_checks, env_on("STRATA_SAMPLER_BATCH_ROWS") ? 1 : 0);

    cudaFree(d_logits);
    cudaFree(d_hist);
    cudaFree(d_out);
    cudaFree(d_ctrs);
    return 0;
}

int test_p02_native_fp8_dram_guard_and_zero_banned(bool sanitizer_fast, cudaStream_t st, int cc_major, int cc_minor) {
    using namespace strata::core;
    using namespace strata::kernels;

    if (cc_major < 8 || (cc_major == 8 && cc_minor < 9)) {
        std::printf("  [SAMPLER-2] sm_%d%d < sm_89: skipping FP8 MMA head launch, checking host guard only\n",
                    cc_major, cc_minor);
        TEST_ASSERT(sampler_constraints_require_dram_logits(true, nullptr, 0, 1.0f, 0.0f, 0.0f, 0, 256, 1.0f, 0.0f, false),
                    "Filter must require DRAM logits");
        return 0;
    }

    constexpr int K = 256; // multiple of 256 required by init_native_head_fp8
    constexpr int V = 256;
    constexpr int T = 4;

    // Build Q8_0 weight blocks (type 8: 2-byte fp16 d + 32 int8 qs = 34 bytes per 32 elements)
    constexpr int kBlocksPerRow = K / 32;
    constexpr size_t kRowBytes = kBlocksPerRow * 34;
    std::vector<uint8_t> h_q8_weights((size_t) V * kRowBytes, 0);

    const uint16_t one_f16 = 0x3C00u; // 1.0 in IEEE FP16
    for (int v = 0; v < V; ++v) {
        uint8_t* row = h_q8_weights.data() + (size_t) v * kRowBytes;
        for (int b = 0; b < kBlocksPerRow; ++b) {
            std::memcpy(row + b * 34, &one_f16, sizeof(uint16_t));
            int8_t qval = (v < 8) ? 60 : (int8_t) ((v % 15) - 7); // Make tokens 0..7 dominant raw winners!
            std::memset(row + b * 34 + 2, (uint8_t) qval, 32);
        }
    }

    NativeHeadFp8State fp8_state{};
    std::string err;
    TEST_ASSERT(init_native_head_fp8(fp8_state, h_q8_weights.data(), /*Q8_0=*/8, K, V, 0, err),
                ("init_native_head_fp8 failed: " + err).c_str());

    std::vector<float> h_mixed((size_t) (T * K), 0.25f);
    float *d_mixed = nullptr, *d_logits = nullptr, *d_bias = nullptr;
    int32_t *d_head_tok = nullptr, *d_sampled_tok = nullptr;
    CHECK_CUDA(cuda_malloc_zero(&d_mixed, h_mixed.size() * sizeof(float)));
    CHECK_CUDA(cuda_malloc_zero(&d_logits, (size_t) (T * V) * sizeof(float)));
    CHECK_CUDA(cuda_malloc_zero(&d_bias, (size_t) V * sizeof(float)));
    CHECK_CUDA(cuda_malloc_zero(&d_head_tok, (size_t) T * sizeof(int32_t)));
    CHECK_CUDA(cuda_malloc_zero(&d_sampled_tok, (size_t) T * sizeof(int32_t)));
    CHECK_CUDA(cudaMemcpyAsync(d_mixed, h_mixed.data(), h_mixed.size() * sizeof(float), cudaMemcpyHostToDevice, st));

    // Ban ALL dominant tokens 0..7 via logit_bias = -inf and boost token 42 (+5.0f)
    std::vector<float> h_bias(V, 0.0f);
    for (int b = 0; b < 8; ++b) h_bias[b] = -std::numeric_limits<float>::infinity();
    h_bias[42] = 5.0f;
    CHECK_CUDA(cudaMemcpyAsync(d_bias, h_bias.data(), h_bias.size() * sizeof(float), cudaMemcpyHostToDevice, st));

    SamplerParams sp{};
    sp.top_k = 24;
    sp.top_p = 0.90f;
    sp.temperature = 0.80f;
    sp.logit_bias = d_bias;
    sp.seed = 0x55AA55AA12349876ull;

    const bool need_dram = sampler_constraints_require_dram_logits(
        false, sp.logit_bias, sp.penalty_last_n, sp.penalty_repeat, sp.penalty_freq, sp.penalty_present,
        sp.top_k, V, sp.top_p, sp.min_p, /*need_logprobs=*/true
    );
    TEST_ASSERT(need_dram, "sampler_constraints_require_dram_logits failed to detect active bias/top_k/logprobs");

    reset_native_head_fp8_dram_guard_hits();
    // 1. Passing logits == nullptr MUST fail loud when requires_dram_logits == true!
    std::string reject_err;
    const bool rejected = !run_native_head_fp8(
        fp8_state, d_mixed, /*logits=*/nullptr, d_head_tok, T, st, reject_err,
        sp.temperature, /*spec_gumbel=*/true, sp.seed, 100ull, /*requires_dram_logits=*/true
    );
    TEST_ASSERT(rejected, "run_native_head_fp8 allowed logits==nullptr under active filter/bias/logprobs!");
    TEST_ASSERT(native_head_fp8_dram_guard_hits() >= 1, "native_head_fp8_dram_guard_hits did not increment");

    // 2. Passing valid d_logits materializes DRAM logits, disables register Gumbel bypass, and yields 0/512 banned tokens!
    int banned_emissions = 0;
    int total_sampled = 0;
    const int n_rounds = sanitizer_fast ? 8 : 128;
    for (int round = 0; round < n_rounds; ++round) {
        sp.counter = (uint64_t) (round * T);
        const bool ok = run_native_head_fp8(
            fp8_state, d_mixed, d_logits, d_head_tok, T, st, err,
            sp.temperature, /*spec_gumbel=*/true, sp.seed, sp.counter, /*requires_dram_logits=*/true
        );
        TEST_ASSERT(ok, ("run_native_head_fp8 failed with valid d_logits: " + err).c_str());
        sample_tokens(d_logits, T, V, nullptr, 0, sp, d_sampled_tok, st);
        CHECK_CUDA(cudaStreamSynchronize(st));

        int32_t h_picks[T] = {};
        CHECK_CUDA(cudaMemcpy(h_picks, d_sampled_tok, sizeof(h_picks), cudaMemcpyDeviceToHost));
        for (int t = 0; t < T; ++t) {
            TEST_ASSERT(h_picks[t] >= 0 && h_picks[t] < V, "Sampled OOB token");
            if (h_picks[t] < 8) ++banned_emissions;
            ++total_sampled;
        }
    }
    TEST_ASSERT(banned_emissions == 0 && total_sampled == n_rounds * T, "Banned token emitted under logit_bias constraint!");

    // 3. Verify non-zero (seed, counter) propagation in unconstrained zero-DRAM Gumbel produces varied draws across counters
    std::vector<int32_t> distinct_draws;
    std::vector<float> h_flat_mixed((size_t) (T * K), 0.0f); // uniform 0 logits -> Gumbel noise selects across all V!
    CHECK_CUDA(cudaMemcpyAsync(d_mixed, h_flat_mixed.data(), h_flat_mixed.size() * sizeof(float), cudaMemcpyHostToDevice, st));
    for (uint64_t ctr = 1; ctr <= 8; ++ctr) {
        TEST_ASSERT(run_native_head_fp8(fp8_state, d_mixed, nullptr, d_head_tok, T, st, err,
                                        1.0f, true, 0xABCDEF0123456789ull, ctr * 16ull, false),
                    "Unconstrained zero-DRAM Gumbel run failed");
        CHECK_CUDA(cudaStreamSynchronize(st));
        int32_t h_g[T] = {};
        CHECK_CUDA(cudaMemcpy(h_g, d_head_tok, sizeof(h_g), cudaMemcpyDeviceToHost));
        for (int t = 0; t < T; ++t) distinct_draws.push_back(h_g[t]);
    }
    std::sort(distinct_draws.begin(), distinct_draws.end());
    distinct_draws.erase(std::unique(distinct_draws.begin(), distinct_draws.end()), distinct_draws.end());
    TEST_ASSERT(distinct_draws.size() >= 8, "Zero-DRAM Gumbel failed to advance PRNG across (seed, counter)");

    const uint64_t total_guard_hits = native_head_fp8_dram_guard_hits();
    TEST_ASSERT(total_guard_hits >= (uint64_t) (n_rounds + 1), "Guard reachability counter too low");
    std::printf("  [SAMPLER-2] P0-2 DRAM materialization & 0/%d banned tokens PASS (guard_hits=%llu distinct_gumbel=%zu)\n",
                total_sampled, (unsigned long long) total_guard_hits, distinct_draws.size());

    free_native_head_fp8(fp8_state);
    cudaFree(d_mixed);
    cudaFree(d_logits);
    cudaFree(d_bias);
    cudaFree(d_head_tok);
    cudaFree(d_sampled_tok);
    return 0;
}

int test_adversarial_nan_inf_all_banned(cudaStream_t st) {
    using namespace strata::kernels;
    constexpr int V = 512;
    constexpr int B = 5;

    std::vector<float> h_logits(B * V, 0.0f);
    // Row 0: NaNs interspersed with finite values
    for (int v = 0; v < V; ++v) h_logits[0 * V + v] = (v % 3 == 0) ? std::numeric_limits<float>::quiet_NaN() : -1.0f;
    h_logits[0 * V + 17] = 2.5f;
    // Row 1: +Inf and -Inf
    for (int v = 0; v < V; ++v) h_logits[1 * V + v] = -std::numeric_limits<float>::infinity();
    h_logits[1 * V + 99] = std::numeric_limits<float>::infinity();
    // Row 2: All -Inf
    for (int v = 0; v < V; ++v) h_logits[2 * V + v] = -std::numeric_limits<float>::infinity();
    // Row 3: Denormals only
    for (int v = 0; v < V; ++v) h_logits[3 * V + v] = 1e-42f * (float) (v + 1);
    // Row 4: Normal logits, will be subjected to all-banned (-inf) logit_bias mask
    for (int v = 0; v < V; ++v) h_logits[4 * V + v] = 0.01f * (float) v;

    std::vector<float> h_all_banned(V, -std::numeric_limits<float>::infinity());

    float *d_logits = nullptr, *d_all_banned = nullptr;
    int32_t* d_out = nullptr;
    CHECK_CUDA(cuda_malloc_zero(&d_logits, h_logits.size() * sizeof(float)));
    CHECK_CUDA(cuda_malloc_zero(&d_all_banned, h_all_banned.size() * sizeof(float)));
    CHECK_CUDA(cuda_malloc_zero(&d_out, B * sizeof(int32_t)));
    CHECK_CUDA(cudaMemcpyAsync(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice, st));
    CHECK_CUDA(cudaMemcpyAsync(d_all_banned, h_all_banned.data(), h_all_banned.size() * sizeof(float), cudaMemcpyHostToDevice, st));

    for (bool greedy : {true, false}) {
        SamplerParams sp{};
        sp.greedy = greedy;
        sp.temperature = greedy ? 0.0f : 0.9f;
        sp.top_k = 32;
        sp.top_p = 0.95f;
        sp.seed = 42ull;
        sp.counter = 7ull;

        sample_tokens(d_logits, B, V, nullptr, 0, sp, d_out, st);
        CHECK_CUDA(cudaStreamSynchronize(st));
        CHECK_CUDA(cudaGetLastError());

        int32_t h_out[B] = {-1, -1, -1, -1, -1};
        CHECK_CUDA(cudaMemcpy(h_out, d_out, sizeof(h_out), cudaMemcpyDeviceToHost));
        for (int b = 0; b < B; ++b) {
            TEST_ASSERT(h_out[b] >= 0 && h_out[b] < V, "Adversarial NaN/Inf logits produced OOB token ID");
        }

        // All-banned mask check
        sp.logit_bias = d_all_banned;
        sample_tokens(d_logits, B, V, nullptr, 0, sp, d_out, st);
        CHECK_CUDA(cudaStreamSynchronize(st));
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaMemcpy(h_out, d_out, sizeof(h_out), cudaMemcpyDeviceToHost));
        for (int b = 0; b < B; ++b) {
            TEST_ASSERT(h_out[b] >= 0 && h_out[b] < V, "All-banned logit_bias mask produced OOB token ID");
        }
    }

    std::printf("  [SAMPLER-3] adversarial NaN/Inf/subnormal/all-banned PASS (0 errors, 0 OOB)\n");

    cudaFree(d_logits);
    cudaFree(d_all_banned);
    cudaFree(d_out);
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

    std::printf("=== Sampler Tier 0 Suite (mode=%s dev=%s cc=%d.%d sanitizer_fast=%d) ===\n",
                stock_mode ? "stock" : "baseline", prop.name, prop.major, prop.minor, sanitizer_fast ? 1 : 0);

    if (test_dynamic_batch_invariance(stock_mode, sanitizer_fast, st) != 0) return 1;
    if (test_p02_native_fp8_dram_guard_and_zero_banned(sanitizer_fast, st, prop.major, prop.minor) != 0) return 1;
    if (test_adversarial_nan_inf_all_banned(st) != 0) return 1;

    CHECK_CUDA(cudaStreamDestroy(st));
    std::printf("=== Sampler Tier 0 PASS (%d assertions) ===\n", g_assertions);
    return 0;
}
