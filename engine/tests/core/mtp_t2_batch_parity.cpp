#include "strata/core/coupled_draft.hpp"
#include "strata/core/spec_prob.hpp"
#include "strata/kernels/batch_meta.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/spec/draft_policy.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#define CHECK_CUDA(expr)                                                                             \
    do {                                                                                             \
        const cudaError_t e_ = (expr);                                                               \
        if (e_ != cudaSuccess) {                                                                     \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); \
            return 1;                                                                                \
        }                                                                                            \
    } while (0)

namespace {
bool check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        return true;
    }
    return false;
}
}  // namespace

int main() {
    using namespace strata::kernels;
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }
    CHECK_CUDA(cudaSetDevice(0));
    cudaStream_t st = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    // 1. Heterogeneous B=2 coupled_draft_stage_pair + coupled_draft_sample_pair (direct AND PairChainCtrl ctrl1 != nullptr)
    constexpr int nv = 8192;
    constexpr int cap = 64;
    constexpr int j = 1;
    const size_t scr_bytes = coupled_draft_scratch_bytes(nv);
    if (check(scr_bytes > 0, "coupled_draft_scratch_bytes > 0")) return 1;

    std::vector<float> h_logits(2 * nv);
    for (int t = 0; t < 2; ++t) {
        for (int v = 0; v < nv; ++v) {
            h_logits[(size_t) t * nv + v] = (t == 0 ? 1.0f : 0.7f) * std::sin(0.013f * v + t * 1.3f) - 0.0002f * v;
        }
        h_logits[(size_t) t * nv + (t == 0 ? 11 : 27)] += 6.5f;
        h_logits[(size_t) t * nv + (t == 0 ? 12 : 28)] += 6.1f;
        h_logits[(size_t) t * nv + (t == 0 ? 13 : 29)] += 5.4f;
    }

    SamplerParams *h_mp0 = nullptr, *m_mp0 = nullptr, *h_mp1 = nullptr, *m_mp1 = nullptr;
    int32_t *h_mh0 = nullptr, *m_mh0 = nullptr, *h_mh1 = nullptr, *m_mh1 = nullptr;
    CHECK_CUDA(cudaHostAlloc(&h_mp0, sizeof(SamplerParams), cudaHostAllocMapped));
    CHECK_CUDA(cudaHostGetDevicePointer(&m_mp0, h_mp0, 0));
    CHECK_CUDA(cudaHostAlloc(&h_mp1, sizeof(SamplerParams), cudaHostAllocMapped));
    CHECK_CUDA(cudaHostGetDevicePointer(&m_mp1, h_mp1, 0));
    CHECK_CUDA(cudaHostAlloc(&h_mh0, cap * sizeof(int32_t), cudaHostAllocMapped));
    CHECK_CUDA(cudaHostGetDevicePointer(&m_mh0, h_mh0, 0));
    CHECK_CUDA(cudaHostAlloc(&h_mh1, cap * sizeof(int32_t), cudaHostAllocMapped));
    CHECK_CUDA(cudaHostGetDevicePointer(&m_mh1, h_mh1, 0));

    *h_mp0 = SamplerParams{};
    h_mp0->top_k = 20; h_mp0->top_p = 0.8f; h_mp0->min_p = 0.05f; h_mp0->temperature = 0.7f;
    h_mp0->penalty_last_n = 8; h_mp0->penalty_repeat = 1.15f; h_mp0->penalty_freq = 0.1f; h_mp0->seed = 11111ull;

    *h_mp1 = SamplerParams{};
    h_mp1->top_k = 32; h_mp1->top_p = 0.92f; h_mp1->min_p = 0.02f; h_mp1->temperature = 1.05f;
    h_mp1->penalty_last_n = 12; h_mp1->penalty_repeat = 1.25f; h_mp1->penalty_present = 0.2f; h_mp1->seed = 99999ull;

    std::fill(h_mh0, h_mh0 + cap, -1);
    std::fill(h_mh1, h_mh1 + cap, -1);
    h_mh0[cap - 2] = 11; h_mh0[cap - 1] = 12;
    h_mh1[cap - 3] = 27; h_mh1[cap - 1] = 28;

    float *d_log_ref = nullptr, *d_log_pair = nullptr, *d_prob_ref = nullptr, *d_prob_pair = nullptr;
    float *d_maxp_ref = nullptr, *d_maxp_pair = nullptr;
    int32_t *d_id_ref = nullptr, *d_id_pair = nullptr, *d_step = nullptr;
    SamplerParams *d_dp0_ref = nullptr, *d_dp1_ref = nullptr, *d_dp0_pair = nullptr, *d_dp1_pair = nullptr;
    int32_t *d_ring0_ref = nullptr, *d_ring1_ref = nullptr, *d_ring0_pair = nullptr, *d_ring1_pair = nullptr;
    int32_t *d_q_ref = nullptr, *d_q_pair = nullptr;
    void *d_scr_ref = nullptr, *d_scr_pair = nullptr;
    PairChainCtrl* d_ctrl = nullptr;

    CHECK_CUDA(cudaMalloc(&d_log_ref, 2 * nv * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_log_pair, 2 * nv * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_prob_ref, 2 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_prob_pair, 2 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_maxp_ref, 4 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_maxp_pair, 4 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_id_ref, 2 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_id_pair, 2 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_step, 8 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_dp0_ref, sizeof(SamplerParams)));
    CHECK_CUDA(cudaMalloc(&d_dp1_ref, sizeof(SamplerParams)));
    CHECK_CUDA(cudaMalloc(&d_dp0_pair, sizeof(SamplerParams)));
    CHECK_CUDA(cudaMalloc(&d_dp1_pair, sizeof(SamplerParams)));
    CHECK_CUDA(cudaMalloc(&d_ring0_ref, (cap + 4) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_ring1_ref, (cap + 4) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_ring0_pair, (cap + 4) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_ring1_pair, (cap + 4) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_q_ref, 2 * 4 * strata::core::kSpecQStride * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_q_pair, 2 * 4 * strata::core::kSpecQStride * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_scr_ref, scr_bytes));
    CHECK_CUDA(cudaMalloc(&d_scr_pair, 2 * scr_bytes));
    CHECK_CUDA(cudaMalloc(&d_ctrl, sizeof(PairChainCtrl)));

    std::vector<int32_t> h_step(8, 0);
    h_step[0] = 100; h_step[4] = 5000;
    CHECK_CUDA(cudaMemcpy(d_step, h_step.data(), 8 * sizeof(int32_t), cudaMemcpyHostToDevice));

    // 1a. Coupled path with PairChainCtrl indirection for slot 1
    CHECK_CUDA(cudaMemcpy(d_log_ref, h_logits.data(), 2 * nv * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_log_pair, h_logits.data(), 2 * nv * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(d_ring0_ref, 0xff, (cap + 4) * sizeof(int32_t)));
    CHECK_CUDA(cudaMemset(d_ring1_ref, 0xff, (cap + 4) * sizeof(int32_t)));
    CHECK_CUDA(cudaMemset(d_ring0_pair, 0xff, (cap + 4) * sizeof(int32_t)));
    CHECK_CUDA(cudaMemset(d_ring1_pair, 0xff, (cap + 4) * sizeof(int32_t)));
    int32_t seed_tok = 13;
    CHECK_CUDA(cudaMemcpy(d_ring0_ref + cap, &seed_tok, sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ring0_pair + cap, &seed_tok, sizeof(int32_t), cudaMemcpyHostToDevice));
    seed_tok = 29;
    CHECK_CUDA(cudaMemcpy(d_ring1_ref + cap, &seed_tok, sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ring1_pair + cap, &seed_tok, sizeof(int32_t), cudaMemcpyHostToDevice));

    PairChainCtrl h_ctrl{};
    h_ctrl.m_cparams1 = m_mp1;
    h_ctrl.m_chist1 = m_mh1;
    h_ctrl.cparams1 = d_dp1_pair;
    h_ctrl.cring1 = d_ring1_pair;
    h_ctrl.m_max_prob1 = d_maxp_pair + 2;
    h_ctrl.m_q1 = d_q_pair + 4 * strata::core::kSpecQStride;
    CHECK_CUDA(cudaMemcpy(d_ctrl, &h_ctrl, sizeof(PairChainCtrl), cudaMemcpyHostToDevice));

    coupled_draft_stage(m_mp0, m_mh0, d_dp0_ref, d_ring0_ref, cap, st);
    coupled_draft_stage(m_mp1, m_mh1, d_dp1_ref, d_ring1_ref, cap, st);
    coupled_draft_sample(d_log_ref, nv, nullptr, nullptr, nv, d_dp0_ref, d_ring0_ref, cap, j, d_step,
                         d_scr_ref, d_id_ref, d_prob_ref, st, d_maxp_ref + j);
    coupled_draft_sample(d_log_ref + nv, nv, nullptr, nullptr, nv, d_dp1_ref, d_ring1_ref, cap, j, d_step + 4,
                         d_scr_ref, d_id_ref + 1, d_prob_ref + 1, st, d_maxp_ref + 2 + j);

    CoupledPairDesc desc{};
    desc.dp[0] = d_dp0_pair; desc.ring[0] = d_ring0_pair; desc.step_rec[0] = d_step;
    desc.step_rec[1] = d_step + 4; desc.out_id[0] = d_id_pair; desc.out_id[1] = d_id_pair + 1;
    desc.out_prob[0] = d_prob_pair; desc.out_prob[1] = d_prob_pair + 1;
    desc.out_max_prob[0] = d_maxp_pair + j;
    desc.qrow[0] = d_q_pair + j * strata::core::kSpecQStride;
    coupled_draft_stage_pair(m_mp0, m_mh0, d_dp0_pair, d_ring0_pair, d_ctrl, nullptr, nullptr, nullptr, nullptr, cap, st);
    coupled_draft_sample_pair(d_log_pair, nv, nullptr, nullptr, nv, desc, d_ctrl, cap, j, d_scr_pair, st);
    CHECK_CUDA(cudaStreamSynchronize(st));

    int32_t id_r[2], id_p[2];
    float pr_r[2], pr_p[2], mp_r[4], mp_p[4];
    CHECK_CUDA(cudaMemcpy(id_r, d_id_ref, sizeof(id_r), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(id_p, d_id_pair, sizeof(id_p), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(pr_r, d_prob_ref, sizeof(pr_r), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(pr_p, d_prob_pair, sizeof(pr_p), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(mp_r, d_maxp_ref, sizeof(mp_r), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(mp_p, d_maxp_pair, sizeof(mp_p), cudaMemcpyDeviceToHost));
    if (check(std::memcmp(id_r, id_p, sizeof(id_r)) == 0, "coupled pair ids bitwise equal")) return 1;
    if (check(std::memcmp(pr_r, pr_p, sizeof(pr_r)) == 0, "coupled pair probs bitwise equal")) return 1;
    if (check(mp_r[j] == mp_p[j] && mp_r[2 + j] == mp_p[2 + j] && mp_p[j] >= pr_p[0] && mp_p[2 + j] >= pr_p[1],
              "coupled max_prob exact and >= realized prob"))
        return 1;

    // 1b. spec_draft_sample_pair with PairChainCtrl indirection
    CHECK_CUDA(cudaMemcpy(d_log_ref, h_logits.data(), 2 * nv * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_log_pair, h_logits.data(), 2 * nv * sizeof(float), cudaMemcpyHostToDevice));
    spec_draft_sample(d_log_ref, nv, nullptr, nullptr, nv, d_dp0_ref, d_ring0_ref, cap, j, d_step,
                      d_scr_ref, d_id_ref, d_prob_ref, d_q_ref, 1, 1.0f, st, d_maxp_ref + j);
    spec_draft_sample(d_log_ref + nv, nv, nullptr, nullptr, nv, d_dp1_ref, d_ring1_ref, cap, j, d_step + 4,
                      d_scr_ref, d_id_ref + 1, d_prob_ref + 1, d_q_ref + 4 * strata::core::kSpecQStride,
                      1, 1.0f, st, d_maxp_ref + 2 + j);
    spec_draft_sample_pair(d_log_pair, nv, nullptr, nullptr, nv, desc, d_ctrl, cap, j, d_scr_pair, 1, 1.0f, st);
    CHECK_CUDA(cudaStreamSynchronize(st));

    CHECK_CUDA(cudaMemcpy(id_r, d_id_ref, sizeof(id_r), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(id_p, d_id_pair, sizeof(id_p), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(mp_r, d_maxp_ref, sizeof(mp_r), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(mp_p, d_maxp_pair, sizeof(mp_p), cudaMemcpyDeviceToHost));
    if (check(std::memcmp(id_r, id_p, sizeof(id_r)) == 0, "spec pair ids bitwise equal")) return 1;
    if (check(mp_r[j] == mp_p[j] && mp_r[2 + j] == mp_p[2 + j], "spec max_prob bitwise equal")) return 1;

    // 2. Heterogeneous sample_tokens_hetero parity vs sequential sample_tokens across S=8 mixed rows
    constexpr int S = 8;
    std::vector<float> h_slog(S * nv);
    for (int t = 0; t < S; ++t)
        for (int v = 0; v < nv; ++v)
            h_slog[(size_t) t * nv + v] = std::cos(0.017f * v + 0.7f * t) + (v == 10 + t ? 5.0f : 0.0f);
    float *d_slog = nullptr, *d_bias = nullptr;
    int32_t *d_hist = nullptr, *d_out_seq = nullptr, *d_out_het = nullptr;
    uint64_t* d_ctrs = nullptr;
    HeteroSampleRow *h_het = nullptr, *d_het = nullptr;
    CHECK_CUDA(cudaMalloc(&d_slog, S * nv * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_bias, nv * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_hist, S * 8 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_out_seq, S * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_out_het, S * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_ctrs, S * sizeof(uint64_t)));
    CHECK_CUDA(cudaHostAlloc(&h_het, S * sizeof(HeteroSampleRow), cudaHostAllocDefault));
    CHECK_CUDA(cudaMalloc(&d_het, S * sizeof(HeteroSampleRow)));
    CHECK_CUDA(cudaMemcpy(d_slog, h_slog.data(), S * nv * sizeof(float), cudaMemcpyHostToDevice));

    std::vector<float> h_bias(nv, 0.0f);
    h_bias[12] = -1e9f; h_bias[22] = 3.0f;
    CHECK_CUDA(cudaMemcpy(d_bias, h_bias.data(), nv * sizeof(float), cudaMemcpyHostToDevice));
    std::vector<int32_t> h_hrows(S * 8, -1);
    h_hrows[2 * 8 + 7] = 12;
    h_hrows[5 * 8 + 7] = 15;
    CHECK_CUDA(cudaMemcpy(d_hist, h_hrows.data(), h_hrows.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    std::vector<uint64_t> h_ctrs = {10, 20, 30, 40, 50, 60, 70, 80};
    CHECK_CUDA(cudaMemcpy(d_ctrs, h_ctrs.data(), S * sizeof(uint64_t), cudaMemcpyHostToDevice));
    std::vector<int32_t> init_out(S, 777);
    for (int t = 0; t < S; ++t) init_out[t] = 900 + t;
    CHECK_CUDA(cudaMemcpy(d_out_seq, init_out.data(), S * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_out_het, init_out.data(), S * sizeof(int32_t), cudaMemcpyHostToDevice));

    for (int t = 0; t < S; ++t) {
        h_het[t] = HeteroSampleRow{};
        SamplerParams& sp = h_het[t].sp;
        sp.seed = 12345ull + t * 97ull;
        sp.counter = h_ctrs[t];
        if (t == 0 || t == 4) {
            sp.greedy = true; sp.temperature = 0.0f; h_het[t].mode = 0;
        } else if (t == 2) {
            sp.greedy = true; sp.temperature = 0.0f; sp.penalty_last_n = 8; sp.penalty_repeat = 2.5f;
            sp.logit_bias = d_bias; h_het[t].hist = d_hist + t * 8; h_het[t].hlen = 8; h_het[t].mode = 1;
        } else {
            sp.temperature = 0.7f + 0.1f * (t % 3); sp.top_k = 16 + (t % 4) * 8; sp.top_p = 0.85f;
            sp.min_p = 0.05f; sp.penalty_last_n = (t == 5 ? 8 : 0); sp.penalty_repeat = 1.2f;
            h_het[t].hist = (t == 5 ? d_hist + t * 8 : nullptr); h_het[t].hlen = (t == 5 ? 8 : 0);
            h_het[t].mode = 2;
        }
        if (h_het[t].mode != 0) {
            sample_tokens(d_slog + (size_t) t * nv, 1, nv, h_het[t].hist, h_het[t].hlen, sp, d_out_seq + t, st);
        }
    }
    if (check(sample_tokens_hetero(d_slog, S, nv, h_het, d_het, d_ctrs, d_out_het, st),
              "sample_tokens_hetero launched"))
        return 1;
    CHECK_CUDA(cudaStreamSynchronize(st));

    std::vector<int32_t> o_seq(S), o_het(S);
    CHECK_CUDA(cudaMemcpy(o_seq.data(), d_out_seq, S * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(o_het.data(), d_out_het, S * sizeof(int32_t), cudaMemcpyDeviceToHost));
    if (check(std::memcmp(o_seq.data(), o_het.data(), S * sizeof(int32_t)) == 0,
              "sample_tokens_hetero bitwise equal to sequential sample_tokens"))
        return 1;

    // 3. Statistical KL=0 guard test: F_{s-1}-measurable stopping time (max_v q_s(v)) preserves exact target distribution p.
    {
        std::mt19937_64 rng(20261130ull);
        const double p_targ[4] = {0.50, 0.25, 0.15, 0.10};
        const double q_hi[4] = {0.70, 0.15, 0.10, 0.05};   // max_v q = 0.70 -> kept
        const double q_lo[4] = {0.35, 0.30, 0.20, 0.15};   // max_v q = 0.35 -> stopped
        strata::spec::DraftPolicy pol(4);
        long long cnt[4] = {};
        constexpr int N_TRIALS = 120000;
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        auto draw_cat = [&](const double* dist) {
            const double u = u01(rng);
            double c = 0.0;
            for (int i = 0; i < 4; ++i) { c += dist[i]; if (u < c) return i; }
            return 3;
        };
        for (int n = 0; n < N_TRIALS; ++n) {
            const double* q = (n & 1) ? q_hi : q_lo;
            double max_q = 0.0;
            for (int i = 0; i < 4; ++i) max_q = std::max(max_q, q[i]);
            strata::spec::DraftPolicy::ChainState cs{};
            const bool keep = pol.keep_draft(cs, 0, (float) max_q, 4) || cs.kept > 0;
            int out_tok = 0;
            if (!keep) {
                out_tok = draw_cat(p_targ);   // un-drafted row draws from target directly
            } else {
                const int d = draw_cat(q);
                if (u01(rng) < std::min(1.0, p_targ[d] / q[d])) {
                    out_tok = d;
                } else {
                    double rw[4] = {}, rsum = 0.0;
                    for (int i = 0; i < 4; ++i) { rw[i] = std::max(0.0, p_targ[i] - q[i]); rsum += rw[i]; }
                    for (int i = 0; i < 4; ++i) rw[i] /= rsum;
                    out_tok = draw_cat(rw);
                }
            }
            ++cnt[out_tok];
        }
        for (int i = 0; i < 4; ++i) {
            const double emp = (double) cnt[i] / (double) N_TRIALS;
            if (check(std::fabs(emp - p_targ[i]) < 0.008, "KL=0 F_{s-1}-measurable gate preserves p")) return 1;
        }
    }

    cudaFreeHost(h_mp0); cudaFreeHost(h_mp1); cudaFreeHost(h_mh0); cudaFreeHost(h_mh1);
    cudaFree(d_log_ref); cudaFree(d_log_pair); cudaFree(d_prob_ref); cudaFree(d_prob_pair);
    cudaFree(d_maxp_ref); cudaFree(d_maxp_pair); cudaFree(d_id_ref); cudaFree(d_id_pair); cudaFree(d_step);
    cudaFree(d_dp0_ref); cudaFree(d_dp1_ref); cudaFree(d_dp0_pair); cudaFree(d_dp1_pair);
    cudaFree(d_ring0_ref); cudaFree(d_ring1_ref); cudaFree(d_ring0_pair); cudaFree(d_ring1_pair);
    cudaFree(d_q_ref); cudaFree(d_q_pair); cudaFree(d_scr_ref); cudaFree(d_scr_pair); cudaFree(d_ctrl);
    cudaFree(d_slog); cudaFree(d_bias); cudaFree(d_hist); cudaFree(d_out_seq); cudaFree(d_out_het);
    cudaFree(d_ctrs); cudaFreeHost(h_het); cudaFree(d_het);
    cudaStreamDestroy(st);

    std::printf("PASS: mtp_t2_batch_parity\n");
    return 0;
}
