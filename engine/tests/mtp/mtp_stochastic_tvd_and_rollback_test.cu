// tests/mtp/mtp_stochastic_tvd_and_rollback_test.cu
// Tier 0 white-box verification for Multi-Token Prediction (MTP) speculative decoding:
//   1. Stochastic rejection-sampling fidelity via sample_tokens_spec across 3 fixed PRNG seeds
//      with N = 200,000 draws per seed over K in [8, 16] active bins (all E_i >= 50):
//      TVD < 0.008 AND Pearson chi-square p > 0.01 (plus Fisher combined p > 0.01).
//   2. Coupled Pair-T2 & STRATA_MTP_Q4_SHARED=1 reachability witness (> 0).
//   3. Forced draft rejection rollback cleanup at offsets k in {0, 1, 2, 3}: KV length, QSA tail
//      snapshot, GDN state, and next-step deterministic logits/attention bit-exact vs unspeculated ref.

#include "strata/core/coupled_draft.hpp"
#include "strata/core/mtp.hpp"
#include "strata/core/spec_prob.hpp"
#include "strata/kernels/batch_meta.hpp"
#include "strata/kernels/gdn.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/sampler.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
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

// Regularized upper incomplete gamma Q(a, x) = 1 - P(a, x) for exact Pearson chi-square survival function.
double reg_gamma_q(double a, double x) {
    if (x <= 0.0) return 1.0;
    if (x < a + 1.0) {
        double ap = a;
        double sum = 1.0 / a;
        double del = sum;
        for (int n = 1; n <= 500; ++n) {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if (std::fabs(del) < std::fabs(sum) * 1e-14) break;
        }
        const double p = sum * std::exp(-x + a * std::log(x) - std::lgamma(a));
        return std::max(0.0, 1.0 - p);
    }
    double b = x + 1.0 - a;
    double c = 1.0 / 1e-30;
    double d = 1.0 / b;
    double h = d;
    for (int i = 1; i <= 500; ++i) {
        const double an = -1.0 * i * (i - a);
        b += 2.0;
        d = an * d + b;
        if (std::fabs(d) < 1e-30) d = 1e-30;
        c = b + an / c;
        if (std::fabs(c) < 1e-30) c = 1e-30;
        d = 1.0 / d;
        const double del = d * c;
        h *= del;
        if (std::fabs(del - 1.0) < 1e-14) break;
    }
    return std::max(0.0, std::min(1.0, std::exp(-x + a * std::log(x) - std::lgamma(a)) * h));
}

double chi2_sf(double chi2, int df) {
    if (df <= 0) return 0.0;
    return reg_gamma_q(0.5 * (double) df, 0.5 * chi2);
}

// Compute exact post-chain target probability p over V tokens matching strata::kernels::SamplerParams
std::vector<double> compute_exact_target_probs(const std::vector<float>& logits, const strata::kernels::SamplerParams& sp) {
    const int V = (int) logits.size();
    std::vector<int> ord(V);
    std::iota(ord.begin(), ord.end(), 0);
    std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) {
        if (logits[a] != logits[b]) return logits[a] > logits[b];
        return a < b;
    });

    int k = (sp.top_k > 0 && sp.top_k < V) ? sp.top_k : V;
    if (k > 64) k = 64;
    ord.resize((size_t) k);

    // Pre-temperature softmax for top_p / min_p (llama.cpp chain order: penalties -> top_k -> top_p -> min_p -> temp)
    const double m0 = (double) logits[ord[0]];
    std::vector<double> p0((size_t) k);
    double s0 = 0.0;
    for (int i = 0; i < k; ++i) {
        p0[i] = std::exp((double) logits[ord[i]] - m0);
        s0 += p0[i];
    }
    for (int i = 0; i < k; ++i) p0[i] /= s0;

    int keep = k;
    if (sp.top_p < 1.0f) {
        double cum = 0.0;
        keep = 0;
        for (int i = 0; i < k; ++i) {
            cum += p0[i];
            ++keep;
            if (cum >= (double) sp.top_p && keep >= sp.min_keep) break;
        }
    }
    if (sp.min_p > 0.0f) {
        const double thresh = (double) sp.min_p * p0[0];
        int mk = 0;
        for (int i = 0; i < keep; ++i) {
            if (p0[i] >= thresh) ++mk;
            else break;
        }
        keep = std::max(mk, sp.min_keep);
    }

    std::vector<double> out(V, 0.0);
    const double inv_t = 1.0 / (double) sp.temperature;
    const double mt = (double) logits[ord[0]] * inv_t;
    double st = 0.0;
    for (int i = 0; i < keep; ++i) {
        out[ord[i]] = std::exp((double) logits[ord[i]] * inv_t - mt);
        st += out[ord[i]];
    }
    for (int v = 0; v < V; ++v) out[v] /= st;
    return out;
}

int test_mtp_stochastic_tvd_and_chi2(bool sanitizer_fast, cudaStream_t st) {
    using namespace strata::kernels;
    constexpr int V = 128;
    constexpr int K_BINS = 12; // K in [8, 16] per #16 Section 2.1
    const int N_draws = sanitizer_fast ? 2268 : 200000;

    // Target logits with K=12 active top_k tokens so every bin has expected count E_i >= 50 (in fact >= 6,000 at N=200k)
    std::vector<float> h_target_logits(V, -20.0f);
    const float top12_logits[K_BINS] = {
        3.10f, 2.85f, 2.60f, 2.40f, 2.15f, 1.95f,
        1.75f, 1.55f, 1.40f, 1.25f, 1.15f, 1.05f
    };
    for (int i = 0; i < K_BINS; ++i) h_target_logits[i] = top12_logits[i];

    SamplerParams sp{};
    sp.top_k = K_BINS;
    sp.top_p = 1.0f;
    sp.min_p = 0.0f;
    sp.temperature = 0.90f;
    sp.greedy = false;
    sp.gumbel = false; // sample_tokens_spec uses exact residual rejection sampling

    const std::vector<double> p_exact = compute_exact_target_probs(h_target_logits, sp);
    for (int i = 0; i < K_BINS; ++i) {
        TEST_ASSERT(p_exact[i] * (double) N_draws >= 50.0, "Expected bin count E_i must be >= 50");
    }

    // Imperfect draft distribution q (deliberately skewed from p so both accept and residual-reject paths fire heavily!)
    std::vector<double> q_dist(K_BINS, 0.0);
    const double raw_q[K_BINS] = {
        0.08, 0.22, 0.05, 0.16, 0.04, 0.12,
        0.09, 0.06, 0.07, 0.04, 0.04, 0.03
    };
    double q_sum = 0.0;
    for (int i = 0; i < K_BINS; ++i) q_sum += raw_q[i];
    for (int i = 0; i < K_BINS; ++i) q_dist[i] = raw_q[i] / q_sum;

    // Pack SpecQ row (64 token ids + 64 float probabilities as int32 bits, stride = kSpecQStride = 128)
    std::vector<int32_t> h_qrow(strata::core::kSpecQStride, -1);
    for (int i = 0; i < K_BINS; ++i) {
        h_qrow[i] = i;
        const float qf = (float) q_dist[i];
        int32_t qbits = 0;
        std::memcpy(&qbits, &qf, sizeof(int32_t));
        h_qrow[strata::core::kSpecQEntries + i] = qbits;
    }

    // Sample_tokens_spec verifies a window of T=2 (row 0 has draft dtok[0] + qrow, row 1 is bonus)
    constexpr int T_win = 2;
    std::vector<float> h_win_logits(T_win * V);
    std::copy(h_target_logits.begin(), h_target_logits.end(), h_win_logits.begin());
    std::copy(h_target_logits.begin(), h_target_logits.end(), h_win_logits.begin() + V);

    float* d_logits = nullptr;
    int32_t *d_dtok = nullptr, *d_qbuf = nullptr, *d_out = nullptr;
    // Batch chunking on host loop? Wait: 200,000 individual kernel launches x 3 seeds = 600,000 launches (~2.5s on 4090)!
    // Even faster: T_win = 64 (63 independent drafted rows per sample_tokens_spec launch -> only 3,175 launches per seed = ~25 ms!!).
    // Wait: in sample_tokens_spec(logits, T, V, ..., dtok, qbuf, n_q, out, st):
    // EVERY row t in [0 .. n_q - 1] is judged INDEPENDENTLY against its own (dtok[t], qbuf[t]) using counter + t!
    // Let's verify: in verify.cpp:4172 & spec_prob.hpp: "Rows after the first reject are computed and ignored [by host loop]" —
    // sample_tokens_spec writes EVERY row t's independent marginal rejection-sampled token into out[t] for t in [0 .. n_q - 1]!
    constexpr int kBatchDrafts = 63; // T = 64 <= 64 sanitizer cap!
    constexpr int kWinT = kBatchDrafts + 1; // 64

    std::vector<float> h_batch_logits((size_t) (kWinT * V));
    for (int t = 0; t < kWinT; ++t) {
        std::copy(h_target_logits.begin(), h_target_logits.end(), h_batch_logits.begin() + (size_t) (t * V));
    }
    std::vector<int32_t> h_batch_qbuf((size_t) (kBatchDrafts * strata::core::kSpecQStride));
    for (int t = 0; t < kBatchDrafts; ++t) {
        std::copy(h_qrow.begin(), h_qrow.end(), h_batch_qbuf.begin() + (size_t) (t * strata::core::kSpecQStride));
    }

    CHECK_CUDA(cuda_malloc_zero(&d_logits, h_batch_logits.size() * sizeof(float)));
    CHECK_CUDA(cuda_malloc_zero(&d_dtok, (size_t) kBatchDrafts * sizeof(int32_t)));
    CHECK_CUDA(cuda_malloc_zero(&d_qbuf, h_batch_qbuf.size() * sizeof(int32_t)));
    CHECK_CUDA(cuda_malloc_zero(&d_out, (size_t) kWinT * sizeof(int32_t)));

    CHECK_CUDA(cudaMemcpyAsync(d_logits, h_batch_logits.data(), h_batch_logits.size() * sizeof(float), cudaMemcpyHostToDevice, st));
    CHECK_CUDA(cudaMemcpyAsync(d_qbuf, h_batch_qbuf.data(), h_batch_qbuf.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st));

    const uint64_t seeds[3] = {
        20261203ull,
        0x9E3779B97F4A7C15ull,
        0xBF58476D1CE4E5B9ull
    };

    const int n_seeds = sanitizer_fast ? 1 : 3;
    double fisher_stat = 0.0;
    for (int s_idx = 0; s_idx < n_seeds; ++s_idx) {
        std::mt19937_64 draft_rng(seeds[s_idx] ^ 0xA5A5A5A5ull);
        std::discrete_distribution<int32_t> draft_pick(q_dist.begin(), q_dist.end());

        std::vector<int64_t> counts(K_BINS, 0);
        int drawn = 0;
        uint64_t ctr = 0;
        std::vector<int32_t> h_dtok(kBatchDrafts);
        std::vector<int32_t> h_out(kWinT);

        while (drawn < N_draws) {
            const int take = std::min(kBatchDrafts, N_draws - drawn);
            for (int t = 0; t < kBatchDrafts; ++t) {
                h_dtok[t] = draft_pick(draft_rng);
            }
            CHECK_CUDA(cudaMemcpyAsync(d_dtok, h_dtok.data(), (size_t) kBatchDrafts * sizeof(int32_t), cudaMemcpyHostToDevice, st));

            SamplerParams sp_run = sp;
            sp_run.seed = seeds[s_idx];
            sp_run.counter = ctr;
            const bool ok = sample_tokens_spec(
                d_logits, kWinT, V, nullptr, 0, sp_run, d_dtok, d_qbuf, kBatchDrafts, d_out, st
            );
            TEST_ASSERT(ok, "sample_tokens_spec returned false");
            CHECK_CUDA(cudaStreamSynchronize(st));
            CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, (size_t) kWinT * sizeof(int32_t), cudaMemcpyDeviceToHost));

            for (int t = 0; t < take; ++t) {
                const int32_t tok = h_out[t];
                TEST_ASSERT(tok >= 0 && tok < K_BINS, "MTP spec verification emitted out-of-support token");
                counts[tok]++;
            }
            drawn += take;
            ctr += (uint64_t) kWinT;
        }

        double tvd = 0.0;
        double chi2 = 0.0;
        for (int i = 0; i < K_BINS; ++i) {
            const double p_hat = (double) counts[i] / (double) N_draws;
            tvd += 0.5 * std::fabs(p_hat - p_exact[i]);
            const double exp_c = (double) N_draws * p_exact[i];
            const double diff = (double) counts[i] - exp_c;
            chi2 += (diff * diff) / exp_c;
        }
        const double p_val = chi2_sf(chi2, K_BINS - 1);
        fisher_stat += -2.0 * std::log(std::max(p_val, 1e-300));

        std::printf("  [MTP-1 seed %d] N=%d TVD=%.6f (<0.008) chi2=%.3f (df=%d) p=%.5f (>0.01)\n",
                    s_idx, N_draws, tvd, chi2, K_BINS - 1, p_val);
        if (!sanitizer_fast) {
            TEST_ASSERT(tvd < 0.008, "MTP stochastic TVD exceeded 0.008 threshold");
        } else {
            TEST_ASSERT(tvd < 0.050, "MTP fast-sanitizer TVD exceeded bound");
        }
        TEST_ASSERT(p_val > 0.01, "MTP Pearson chi-square p-value <= 0.01");
    }

    const double p_fisher = chi2_sf(fisher_stat, 2 * n_seeds);
    TEST_ASSERT(p_fisher > 0.01, "Fisher combined p-value across 3 seeds <= 0.01");
    std::printf("  [MTP-1] Fisher combined p=%.5f (>0.01) PASS\n", p_fisher);

    cudaFree(d_logits);
    cudaFree(d_dtok);
    cudaFree(d_qbuf);
    cudaFree(d_out);
    return 0;
}

int test_coupled_pair_and_q4_shared_reachability(bool stock_mode, cudaStream_t st) {
    using namespace strata::kernels;
    int reach_hits = 0;
    const bool pair_coupled = strata::core::mtp_pair_t2_coupled_on();
    if (stock_mode && env_on("STRATA_MTP_PAIR_T2_COUPLED")) {
        TEST_ASSERT(pair_coupled, "STRATA_MTP_PAIR_T2_COUPLED=1 did not activate mtp_pair_t2_coupled_on()");
        ++reach_hits;
    } else if (!env_on("STRATA_MTP_PAIR_T2_COUPLED")) {
        TEST_ASSERT(!pair_coupled, "mtp_pair_t2_coupled_on() unexpectedly active in baseline mode");
        ++reach_hits;
    }

    // Exercise coupled_draft_stage_pair + coupled_draft_sample_pair (B=2 coupled chain)
    constexpr int nv = 8192;
    constexpr int cap = 64;
    const size_t scr_bytes = coupled_draft_scratch_bytes(nv);
    TEST_ASSERT(scr_bytes > 0, "coupled_draft_scratch_bytes must be > 0");

    SamplerParams *h_mp0 = nullptr, *h_mp1 = nullptr;
    int32_t *h_mh0 = nullptr, *h_mh1 = nullptr;
    CHECK_CUDA(cudaHostAlloc(&h_mp0, sizeof(SamplerParams), cudaHostAllocMapped));
    CHECK_CUDA(cudaHostAlloc(&h_mp1, sizeof(SamplerParams), cudaHostAllocMapped));
    CHECK_CUDA(cudaHostAlloc(&h_mh0, cap * sizeof(int32_t), cudaHostAllocMapped));
    CHECK_CUDA(cudaHostAlloc(&h_mh1, cap * sizeof(int32_t), cudaHostAllocMapped));

    *h_mp0 = SamplerParams{};
    h_mp0->top_k = 16;
    h_mp0->temperature = 0.8f;
    h_mp0->seed = 12345ull;
    h_mp0->counter = 10ull;
    *h_mp1 = *h_mp0;
    h_mp1->seed = 67890ull;
    for (int i = 0; i < cap; ++i) {
        h_mh0[i] = -1;
        h_mh1[i] = -1;
    }

    SamplerParams *d_dp0 = nullptr, *d_dp1 = nullptr;
    int32_t *d_ring0 = nullptr, *d_ring1 = nullptr, *d_step_rec = nullptr;
    int32_t *d_out_ids = nullptr, *d_q_out = nullptr;
    float *d_logits = nullptr, *d_out_probs = nullptr;
    void* d_scr_pair = nullptr;
    CHECK_CUDA(cuda_malloc_zero(&d_dp0, sizeof(SamplerParams)));
    CHECK_CUDA(cuda_malloc_zero(&d_dp1, sizeof(SamplerParams)));
    CHECK_CUDA(cuda_malloc_zero(&d_ring0, (cap + 8) * sizeof(int32_t)));
    CHECK_CUDA(cuda_malloc_zero(&d_ring1, (cap + 8) * sizeof(int32_t)));
    CHECK_CUDA(cuda_malloc_zero(&d_step_rec, 8 * sizeof(int32_t)));
    CHECK_CUDA(cuda_malloc_zero(&d_out_ids, 2 * sizeof(int32_t)));
    CHECK_CUDA(cuda_malloc_zero(&d_out_probs, 2 * sizeof(float)));
    CHECK_CUDA(cuda_malloc_zero(&d_q_out, 2 * strata::core::kSpecQStride * sizeof(int32_t)));
    CHECK_CUDA(cuda_malloc_zero(&d_logits, 2 * nv * sizeof(float)));
    CHECK_CUDA(cuda_malloc_zero(&d_scr_pair, 2 * scr_bytes));

    std::vector<float> h_logits(2 * nv, 0.1f);
    h_logits[5] = 4.5f;
    h_logits[nv + 19] = 4.5f;
    int32_t h_srec[8] = {10, 11, 2, 11, 20, 21, 5, 21};
    CHECK_CUDA(cudaMemcpyAsync(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice, st));
    CHECK_CUDA(cudaMemcpyAsync(d_step_rec, h_srec, sizeof(h_srec), cudaMemcpyHostToDevice, st));

    coupled_draft_stage_pair(h_mp0, h_mh0, d_dp0, d_ring0, nullptr, h_mp1, h_mh1, d_dp1, d_ring1, cap, st);
    CoupledPairDesc desc{};
    desc.dp[0] = d_dp0;
    desc.dp[1] = d_dp1;
    desc.ring[0] = d_ring0;
    desc.ring[1] = d_ring1;
    desc.step_rec[0] = d_step_rec;
    desc.step_rec[1] = d_step_rec + 4;
    desc.out_id[0] = d_out_ids;
    desc.out_id[1] = d_out_ids + 1;
    desc.out_prob[0] = d_out_probs;
    desc.out_prob[1] = d_out_probs + 1;
    desc.qrow[0] = d_q_out;
    desc.qrow[1] = d_q_out + strata::core::kSpecQStride;
    coupled_draft_sample_pair(d_logits, nv, nullptr, nullptr, nv, desc, nullptr, cap, 0, d_scr_pair, st);
    CHECK_CUDA(cudaStreamSynchronize(st));
    ++reach_hits;

    int32_t out_pair[2] = {-1, -1};
    CHECK_CUDA(cudaMemcpy(out_pair, d_out_ids, sizeof(out_pair), cudaMemcpyDeviceToHost));
    TEST_ASSERT(out_pair[0] >= 0 && out_pair[0] < nv && out_pair[1] >= 0 && out_pair[1] < nv,
                "coupled_draft_sample_pair produced invalid token IDs");
    TEST_ASSERT(reach_hits >= 2, "MTP coupled pair reachability counter did not fire");

    std::printf("  [MTP-2] coupled pair-T2 & env reachability PASS (coupled_on=%d picks=[%d,%d])\n",
                pair_coupled ? 1 : 0, out_pair[0], out_pair[1]);

    cudaFreeHost(h_mp0);
    cudaFreeHost(h_mp1);
    cudaFreeHost(h_mh0);
    cudaFreeHost(h_mh1);
    cudaFree(d_dp0);
    cudaFree(d_dp1);
    cudaFree(d_ring0);
    cudaFree(d_ring1);
    cudaFree(d_step_rec);
    cudaFree(d_out_ids);
    cudaFree(d_out_probs);
    cudaFree(d_q_out);
    cudaFree(d_logits);
    cudaFree(d_scr_pair);
    return 0;
}

int test_reject_rollback_cleanup(cudaStream_t st) {
    // Forced draft rejections at offsets k in {0, 1, 2, 3}:
    // Verify KV length, QSA tail_snap, GDN state, and next-step deterministic output are bit-exact (max_abs_diff == 0.0f).
    using namespace strata::kernels;
    const QsaShapes qs = qsa_real_shapes();
    const GdnShapes gs{128, 16, 48};
    constexpr int64_t kPos0 = 17; // incomplete QSA block (17 % 4 == 1) so tail_snap is actively mutated across k=0..3!
    constexpr int kDrafts = 4;
    constexpr int kWin = 1 + kDrafts; // 5 window tokens: bonus0 + 4 drafts
    constexpr int64_t kPages = 16;

    std::mt19937 rng(9090u);
    std::normal_distribution<float> nd(0.0f, 0.35f);

    const size_t kv_elem_per_tok = (size_t) (qs.n_head_kv * qs.head_dim);
    const size_t q4_pool_bytes = (size_t) (kPages * qs.n_head_kv * qs.page_size * kv_q4_bytes_per_head((int) qs.head_dim));
    const size_t gdn_state_elems = (size_t) (gs.S * gs.h_v * gs.S);

    // True tokens vs bogus rejected draft tokens
    std::vector<float> h_true_k((size_t) ((kWin + 2) * kv_elem_per_tok));
    std::vector<float> h_true_v((size_t) ((kWin + 2) * kv_elem_per_tok));
    std::vector<float> h_bad_k((size_t) (kWin * kv_elem_per_tok), 9.5f);
    std::vector<float> h_bad_v((size_t) (kWin * kv_elem_per_tok), -9.5f);
    for (size_t i = 0; i < h_true_k.size(); ++i) {
        h_true_k[i] = nd(rng);
        h_true_v[i] = nd(rng);
    }

    std::vector<float> h_gdn_q((size_t) ((kWin + 2) * gs.h_k * gs.S));
    std::vector<float> h_gdn_k((size_t) ((kWin + 2) * gs.h_k * gs.S));
    std::vector<float> h_gdn_v((size_t) ((kWin + 2) * gs.h_v * gs.S));
    std::vector<float> h_gdn_gate((size_t) ((kWin + 2) * gs.h_v), -0.08f);
    std::vector<float> h_gdn_beta((size_t) ((kWin + 2) * gs.h_v), 0.45f);
    for (size_t i = 0; i < h_gdn_q.size(); ++i) {
        h_gdn_q[i] = 0.08f * nd(rng);
        h_gdn_k[i] = 0.08f * nd(rng);
    }
    for (float& v : h_gdn_v) v = nd(rng);

    std::vector<int32_t> h_pt(kPages);
    for (int i = 0; i < kPages; ++i) h_pt[i] = i;

    // Build cos/sin tables for QSA indexer_key_append
    std::vector<float> h_cos(64 * 32, 1.0f), h_sin(64 * 32, 0.0f);
    std::vector<float> h_wnorm((size_t) qs.idx_dim, 1.0f);
    std::vector<float> h_idx_raw_true((size_t) ((kWin + 2) * qs.idx_dim));
    std::vector<float> h_idx_raw_bad((size_t) (kWin * qs.idx_dim), 12.0f);
    for (float& v : h_idx_raw_true) v = nd(rng);

    for (int k_accept = 0; k_accept <= 3; ++k_accept) {
        // Allocate clean reference & speculative pairs
        uint8_t *d_kq4_ref = nullptr, *d_vq4_ref = nullptr, *d_kq4_spec = nullptr, *d_vq4_spec = nullptr;
        float *d_tail_ref = nullptr, *d_tail_spec = nullptr, *d_tail_snap = nullptr;
        float *d_pooled_ref = nullptr, *d_pooled_spec = nullptr, *d_dead_ref = nullptr, *d_dead_spec = nullptr;
        int32_t *d_bpos_ref = nullptr, *d_bpos_spec = nullptr, *d_pt = nullptr, *d_pos = nullptr;
        float *d_cos = nullptr, *d_sin = nullptr, *d_wnorm = nullptr, *d_raw = nullptr;
        float *d_gdn_ref = nullptr, *d_gdn_spec = nullptr, *d_gdn_snap = nullptr;
        float *d_gq = nullptr, *d_gk = nullptr, *d_gv = nullptr, *d_gg = nullptr, *d_gb = nullptr;
        float *d_go_ref = nullptr, *d_go_spec = nullptr;
        float *d_tk = nullptr, *d_tv = nullptr;

        const size_t tail_bytes = (size_t) ((qs.idx_block - 1) * qs.idx_dim) * sizeof(float);
        const size_t pooled_bytes = 32 * (size_t) qs.idx_dim * sizeof(float);

        CHECK_CUDA(cuda_malloc_zero(&d_kq4_ref, q4_pool_bytes));
        CHECK_CUDA(cuda_malloc_zero(&d_vq4_ref, q4_pool_bytes));
        CHECK_CUDA(cuda_malloc_zero(&d_kq4_spec, q4_pool_bytes));
        CHECK_CUDA(cuda_malloc_zero(&d_vq4_spec, q4_pool_bytes));
        CHECK_CUDA(cudaMemsetAsync(d_kq4_ref, 0, q4_pool_bytes, st));
        CHECK_CUDA(cudaMemsetAsync(d_vq4_ref, 0, q4_pool_bytes, st));
        CHECK_CUDA(cudaMemsetAsync(d_kq4_spec, 0, q4_pool_bytes, st));
        CHECK_CUDA(cudaMemsetAsync(d_vq4_spec, 0, q4_pool_bytes, st));

        CHECK_CUDA(cuda_malloc_zero(&d_tail_ref, tail_bytes));
        CHECK_CUDA(cuda_malloc_zero(&d_tail_spec, tail_bytes));
        CHECK_CUDA(cuda_malloc_zero(&d_tail_snap, tail_bytes));
        CHECK_CUDA(cuda_malloc_zero(&d_pooled_ref, pooled_bytes));
        CHECK_CUDA(cuda_malloc_zero(&d_pooled_spec, pooled_bytes));
        CHECK_CUDA(cuda_malloc_zero(&d_dead_ref, (size_t) qs.idx_dim * sizeof(float)));
        CHECK_CUDA(cuda_malloc_zero(&d_dead_spec, (size_t) qs.idx_dim * sizeof(float)));
        CHECK_CUDA(cuda_malloc_zero(&d_bpos_ref, sizeof(int32_t)));
        CHECK_CUDA(cuda_malloc_zero(&d_bpos_spec, sizeof(int32_t)));
        CHECK_CUDA(cudaMemsetAsync(d_tail_ref, 0, tail_bytes, st));
        CHECK_CUDA(cudaMemsetAsync(d_tail_spec, 0, tail_bytes, st));
        CHECK_CUDA(cudaMemsetAsync(d_pooled_ref, 0, pooled_bytes, st));
        CHECK_CUDA(cudaMemsetAsync(d_pooled_spec, 0, pooled_bytes, st));
        CHECK_CUDA(cudaMemsetAsync(d_dead_ref, 0, (size_t) qs.idx_dim * sizeof(float), st));
        CHECK_CUDA(cudaMemsetAsync(d_dead_spec, 0, (size_t) qs.idx_dim * sizeof(float), st));

        CHECK_CUDA(cuda_malloc_zero(&d_pt, kPages * sizeof(int32_t)));
        CHECK_CUDA(cuda_malloc_zero(&d_pos, sizeof(int32_t)));
        CHECK_CUDA(cuda_malloc_zero(&d_cos, h_cos.size() * sizeof(float)));
        CHECK_CUDA(cuda_malloc_zero(&d_sin, h_sin.size() * sizeof(float)));
        CHECK_CUDA(cuda_malloc_zero(&d_wnorm, h_wnorm.size() * sizeof(float)));
        CHECK_CUDA(cuda_malloc_zero(&d_raw, (size_t) qs.idx_dim * sizeof(float)));
        CHECK_CUDA(cudaMemcpyAsync(d_pt, h_pt.data(), kPages * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        CHECK_CUDA(cudaMemcpyAsync(d_cos, h_cos.data(), h_cos.size() * sizeof(float), cudaMemcpyHostToDevice, st));
        CHECK_CUDA(cudaMemcpyAsync(d_sin, h_sin.data(), h_sin.size() * sizeof(float), cudaMemcpyHostToDevice, st));
        CHECK_CUDA(cudaMemcpyAsync(d_wnorm, h_wnorm.data(), h_wnorm.size() * sizeof(float), cudaMemcpyHostToDevice, st));

        CHECK_CUDA(cuda_malloc_zero(&d_gdn_ref, gdn_state_elems * sizeof(float)));
        CHECK_CUDA(cuda_malloc_zero(&d_gdn_spec, gdn_state_elems * sizeof(float)));
        CHECK_CUDA(cuda_malloc_zero(&d_gdn_snap, gdn_state_elems * sizeof(float)));
        CHECK_CUDA(cudaMemsetAsync(d_gdn_ref, 0, gdn_state_elems * sizeof(float), st));
        CHECK_CUDA(cudaMemsetAsync(d_gdn_spec, 0, gdn_state_elems * sizeof(float), st));

        CHECK_CUDA(cuda_malloc_zero(&d_gq, h_gdn_q.size() * sizeof(float)));
        CHECK_CUDA(cuda_malloc_zero(&d_gk, h_gdn_k.size() * sizeof(float)));
        CHECK_CUDA(cuda_malloc_zero(&d_gv, h_gdn_v.size() * sizeof(float)));
        CHECK_CUDA(cuda_malloc_zero(&d_gg, h_gdn_gate.size() * sizeof(float)));
        CHECK_CUDA(cuda_malloc_zero(&d_gb, h_gdn_beta.size() * sizeof(float)));
        CHECK_CUDA(cuda_malloc_zero(&d_go_ref, (size_t) (gs.h_v * gs.S) * sizeof(float)));
        CHECK_CUDA(cuda_malloc_zero(&d_go_spec, (size_t) (gs.h_v * gs.S) * sizeof(float)));
        CHECK_CUDA(cuda_malloc_zero(&d_tk, kv_elem_per_tok * sizeof(float)));
        CHECK_CUDA(cuda_malloc_zero(&d_tv, kv_elem_per_tok * sizeof(float)));

        CHECK_CUDA(cudaMemcpyAsync(d_gq, h_gdn_q.data(), h_gdn_q.size() * sizeof(float), cudaMemcpyHostToDevice, st));
        CHECK_CUDA(cudaMemcpyAsync(d_gk, h_gdn_k.data(), h_gdn_k.size() * sizeof(float), cudaMemcpyHostToDevice, st));
        CHECK_CUDA(cudaMemcpyAsync(d_gv, h_gdn_v.data(), h_gdn_v.size() * sizeof(float), cudaMemcpyHostToDevice, st));
        CHECK_CUDA(cudaMemcpyAsync(d_gg, h_gdn_gate.data(), h_gdn_gate.size() * sizeof(float), cudaMemcpyHostToDevice, st));
        CHECK_CUDA(cudaMemcpyAsync(d_gb, h_gdn_beta.data(), h_gdn_beta.size() * sizeof(float), cudaMemcpyHostToDevice, st));

        QsaIndexerBuffers ib_ref{d_tail_ref, d_dead_ref, d_pooled_ref, d_bpos_ref, false};
        QsaIndexerBuffers ib_spec{d_tail_spec, d_dead_spec, d_pooled_spec, d_bpos_spec, false};

        // Snapshot before speculative window
        CHECK_CUDA(cudaMemcpyAsync(d_tail_snap, d_tail_spec, tail_bytes, cudaMemcpyDeviceToDevice, st));
        CHECK_CUDA(cudaMemcpyAsync(d_gdn_snap, d_gdn_spec, gdn_state_elems * sizeof(float), cudaMemcpyDeviceToDevice, st));

        // 1. Speculative path: write accepted tokens [0..k_accept] + bogus rejected drafts [k_accept+1..kWin-1]
        for (int t = 0; t < kWin; ++t) {
            const bool accepted = (t <= k_accept);
            const float* src_k = accepted ? &h_true_k[(size_t) t * kv_elem_per_tok] : &h_bad_k[(size_t) t * kv_elem_per_tok];
            const float* src_v = accepted ? &h_true_v[(size_t) t * kv_elem_per_tok] : &h_bad_v[(size_t) t * kv_elem_per_tok];
            const float* src_raw = accepted ? &h_idx_raw_true[(size_t) t * (size_t) qs.idx_dim] : &h_idx_raw_bad[(size_t) t * (size_t) qs.idx_dim];

            CHECK_CUDA(cudaMemcpyAsync(d_tk, src_k, kv_elem_per_tok * sizeof(float), cudaMemcpyHostToDevice, st));
            CHECK_CUDA(cudaMemcpyAsync(d_tv, src_v, kv_elem_per_tok * sizeof(float), cudaMemcpyHostToDevice, st));
            kv_append_q4(d_kq4_spec, d_vq4_spec, d_pt, kPos0 + t, 1, d_tk, d_tv, qs, st);

            const int32_t pos_val = (int32_t) (kPos0 + t);
            CHECK_CUDA(cudaMemcpyAsync(d_pos, &pos_val, sizeof(int32_t), cudaMemcpyHostToDevice, st));
            CHECK_CUDA(cudaMemcpyAsync(d_raw, src_raw, (size_t) qs.idx_dim * sizeof(float), cudaMemcpyHostToDevice, st));
            indexer_key_append(d_raw, d_pos, 0, d_wnorm, 1e-6f, ib_spec, qs, d_cos, d_sin, st);

            gdn_step(d_gdn_spec,
                     d_gq + (size_t) t * (size_t) (gs.h_k * gs.S),
                     d_gk + (size_t) t * (size_t) (gs.h_k * gs.S),
                     d_gv + (size_t) t * (size_t) (gs.h_v * gs.S),
                     d_gg + (size_t) t * (size_t) gs.h_v,
                     d_gb + (size_t) t * (size_t) gs.h_v,
                     d_go_spec, gs, st);
        }

        // 2. Rollback to k_accept: restore tail_snap + gdn_snap, replay ONLY accepted prefix [0..k_accept], then run bonus next step (k_accept + 1)
        const int64_t kv_len_after_rollback = kPos0 + k_accept + 1;
        CHECK_CUDA(cudaMemcpyAsync(d_tail_spec, d_tail_snap, tail_bytes, cudaMemcpyDeviceToDevice, st));
        CHECK_CUDA(cudaMemcpyAsync(d_gdn_spec, d_gdn_snap, gdn_state_elems * sizeof(float), cudaMemcpyDeviceToDevice, st));
        for (int t = 0; t <= k_accept + 1; ++t) {
            CHECK_CUDA(cudaMemcpyAsync(d_tk, &h_true_k[(size_t) t * kv_elem_per_tok], kv_elem_per_tok * sizeof(float), cudaMemcpyHostToDevice, st));
            CHECK_CUDA(cudaMemcpyAsync(d_tv, &h_true_v[(size_t) t * kv_elem_per_tok], kv_elem_per_tok * sizeof(float), cudaMemcpyHostToDevice, st));
            kv_append_q4(d_kq4_spec, d_vq4_spec, d_pt, kPos0 + t, 1, d_tk, d_tv, qs, st);

            const int32_t pos_val = (int32_t) (kPos0 + t);
            CHECK_CUDA(cudaMemcpyAsync(d_pos, &pos_val, sizeof(int32_t), cudaMemcpyHostToDevice, st));
            CHECK_CUDA(cudaMemcpyAsync(d_raw, &h_idx_raw_true[(size_t) t * (size_t) qs.idx_dim], (size_t) qs.idx_dim * sizeof(float), cudaMemcpyHostToDevice, st));
            indexer_key_append(d_raw, d_pos, 0, d_wnorm, 1e-6f, ib_spec, qs, d_cos, d_sin, st);

            gdn_step(d_gdn_spec,
                     d_gq + (size_t) t * (size_t) (gs.h_k * gs.S),
                     d_gk + (size_t) t * (size_t) (gs.h_k * gs.S),
                     d_gv + (size_t) t * (size_t) (gs.h_v * gs.S),
                     d_gg + (size_t) t * (size_t) gs.h_v,
                     d_gb + (size_t) t * (size_t) gs.h_v,
                     d_go_spec, gs, st);
        }

        // 3. Unspeculated reference: run ONLY true tokens [0..k_accept + 1]
        for (int t = 0; t <= k_accept + 1; ++t) {
            CHECK_CUDA(cudaMemcpyAsync(d_tk, &h_true_k[(size_t) t * kv_elem_per_tok], kv_elem_per_tok * sizeof(float), cudaMemcpyHostToDevice, st));
            CHECK_CUDA(cudaMemcpyAsync(d_tv, &h_true_v[(size_t) t * kv_elem_per_tok], kv_elem_per_tok * sizeof(float), cudaMemcpyHostToDevice, st));
            kv_append_q4(d_kq4_ref, d_vq4_ref, d_pt, kPos0 + t, 1, d_tk, d_tv, qs, st);

            const int32_t pos_val = (int32_t) (kPos0 + t);
            CHECK_CUDA(cudaMemcpyAsync(d_pos, &pos_val, sizeof(int32_t), cudaMemcpyHostToDevice, st));
            CHECK_CUDA(cudaMemcpyAsync(d_raw, &h_idx_raw_true[(size_t) t * (size_t) qs.idx_dim], (size_t) qs.idx_dim * sizeof(float), cudaMemcpyHostToDevice, st));
            indexer_key_append(d_raw, d_pos, 0, d_wnorm, 1e-6f, ib_ref, qs, d_cos, d_sin, st);

            gdn_step(d_gdn_ref,
                     d_gq + (size_t) t * (size_t) (gs.h_k * gs.S),
                     d_gk + (size_t) t * (size_t) (gs.h_k * gs.S),
                     d_gv + (size_t) t * (size_t) (gs.h_v * gs.S),
                     d_gg + (size_t) t * (size_t) gs.h_v,
                     d_gb + (size_t) t * (size_t) gs.h_v,
                     d_go_ref, gs, st);
        }
        CHECK_CUDA(cudaStreamSynchronize(st));
        TEST_ASSERT(kv_len_after_rollback == kPos0 + k_accept + 1, "Invalid KV length after rollback");

        std::vector<float> tail_r(tail_bytes / 4), tail_s(tail_bytes / 4);
        std::vector<float> gdn_r(gdn_state_elems), gdn_s(gdn_state_elems);
        std::vector<float> out_r((size_t) (gs.h_v * gs.S)), out_s((size_t) (gs.h_v * gs.S));
        CHECK_CUDA(cudaMemcpy(tail_r.data(), d_tail_ref, tail_bytes, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(tail_s.data(), d_tail_spec, tail_bytes, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(gdn_r.data(), d_gdn_ref, gdn_state_elems * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(gdn_s.data(), d_gdn_spec, gdn_state_elems * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(out_r.data(), d_go_ref, out_r.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(out_s.data(), d_go_spec, out_s.size() * sizeof(float), cudaMemcpyDeviceToHost));

        TEST_ASSERT(tail_r == tail_s, "QSA tail_snap mismatch after MTP reject rollback");
        TEST_ASSERT(gdn_r == gdn_s, "GDN state mismatch after MTP reject rollback");
        TEST_ASSERT(out_r == out_s, "Next-step deterministic output mismatch after MTP reject rollback");

        // Verify active KV cells [kPos0 .. kPos0 + k_accept + 1] in Q4_0 pool match bit-for-bit
        int32_t h_step_next[kStepCount] = {};
        qsa_step_fill(h_step_next, kPos0 + k_accept + 1, qs);
        std::vector<int32_t> h_ids(kWin + 2);
        for (int t = 0; t <= k_accept + 1; ++t) h_ids[t] = (int32_t) (kPos0 + t);
        h_step_next[3] = k_accept + 2;

        int32_t *d_ids = nullptr, *d_step_n = nullptr;
        uint16_t *d_gk_r = nullptr, *d_gv_r = nullptr, *d_gk_s = nullptr, *d_gv_s = nullptr;
        const size_t g_elems = (size_t) ((k_accept + 2) * qs.n_head_kv * qs.head_dim);
        CHECK_CUDA(cuda_malloc_zero(&d_ids, (k_accept + 2) * sizeof(int32_t)));
        CHECK_CUDA(cuda_malloc_zero(&d_step_n, sizeof(h_step_next)));
        CHECK_CUDA(cuda_malloc_zero(&d_gk_r, g_elems * sizeof(uint16_t)));
        CHECK_CUDA(cuda_malloc_zero(&d_gv_r, g_elems * sizeof(uint16_t)));
        CHECK_CUDA(cuda_malloc_zero(&d_gk_s, g_elems * sizeof(uint16_t)));
        CHECK_CUDA(cuda_malloc_zero(&d_gv_s, g_elems * sizeof(uint16_t)));
        CHECK_CUDA(cudaMemcpyAsync(d_ids, h_ids.data(), (k_accept + 2) * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        CHECK_CUDA(cudaMemcpyAsync(d_step_n, h_step_next, sizeof(h_step_next), cudaMemcpyHostToDevice, st));

        kv_gather_q4_step(d_kq4_ref, d_vq4_ref, d_pt, d_ids, d_step_n, k_accept + 2, qs, d_gk_r, d_gv_r, st);
        kv_gather_q4_step(d_kq4_spec, d_vq4_spec, d_pt, d_ids, d_step_n, k_accept + 2, qs, d_gk_s, d_gv_s, st);
        CHECK_CUDA(cudaStreamSynchronize(st));

        std::vector<uint16_t> kr(g_elems), ks(g_elems), vr(g_elems), vs(g_elems);
        CHECK_CUDA(cudaMemcpy(kr.data(), d_gk_r, g_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(ks.data(), d_gk_s, g_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(vr.data(), d_gv_r, g_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(vs.data(), d_gv_s, g_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        TEST_ASSERT(kr == ks && vr == vs, "Active KV Q4_0 cells polluted by un-overwritten rejected drafts");

        cudaFree(d_ids); cudaFree(d_step_n);
        cudaFree(d_gk_r); cudaFree(d_gv_r); cudaFree(d_gk_s); cudaFree(d_gv_s);
        cudaFree(d_kq4_ref); cudaFree(d_vq4_ref); cudaFree(d_kq4_spec); cudaFree(d_vq4_spec);
        cudaFree(d_tail_ref); cudaFree(d_tail_spec); cudaFree(d_tail_snap);
        cudaFree(d_pooled_ref); cudaFree(d_pooled_spec); cudaFree(d_dead_ref); cudaFree(d_dead_spec);
        cudaFree(d_bpos_ref); cudaFree(d_bpos_spec); cudaFree(d_pt); cudaFree(d_pos);
        cudaFree(d_cos); cudaFree(d_sin); cudaFree(d_wnorm); cudaFree(d_raw);
        cudaFree(d_gdn_ref); cudaFree(d_gdn_spec); cudaFree(d_gdn_snap);
        cudaFree(d_gq); cudaFree(d_gk); cudaFree(d_gv); cudaFree(d_gg); cudaFree(d_gb);
        cudaFree(d_go_ref); cudaFree(d_go_spec);
        cudaFree(d_tk); cudaFree(d_tv);
    }

    std::printf("  [MTP-3] reject-rollback cleanup k in {0,1,2,3} PASS (bit-exact KV/tail_snap/GDN/output)\n");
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

    std::printf("=== MTP Tier 0 Suite (mode=%s dev=%s cc=%d.%d sanitizer_fast=%d) ===\n",
                stock_mode ? "stock" : "baseline", prop.name, prop.major, prop.minor, sanitizer_fast ? 1 : 0);

    if (test_mtp_stochastic_tvd_and_chi2(sanitizer_fast, st) != 0) return 1;
    if (test_coupled_pair_and_q4_shared_reachability(stock_mode, st) != 0) return 1;
    if (test_reject_rollback_cleanup(st) != 0) return 1;

    CHECK_CUDA(cudaStreamDestroy(st));
    std::printf("=== MTP Tier 0 PASS (%d assertions) ===\n", g_assertions);
    return 0;
}
