#include "strata/core/coupled_draft.hpp"
#include "strata/core/spec_prob.hpp"
#include "strata/kernels/batch_meta.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/verify_kernels.hpp"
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

    // 4. STRATA_BATCH_MTP_FUSED=1 tier-2 (lT0=4, lT1=3, T_cap=8) kv_append_q4_pair_ctrl (slot_mode=0) +
    //    copy_row_to_idx 2-row gather bitwise parity against sequential lT0 + lT1 appends & per-slot gather.
    {
        const QsaShapes qs = qsa_real_shapes();
        const int NKV = (int) qs.n_head_kv, HD = (int) qs.head_dim, PS = (int) qs.page_size;
        constexpr int kTestPages = 32;
        const size_t row_q4_b = (size_t) kv_q4_bytes_per_head(HD);
        const size_t pool_b = (size_t) (kTestPages * NKV * PS) * row_q4_b;
        uint8_t *k0_ref = nullptr, *v0_ref = nullptr, *k1_ref = nullptr, *v1_ref = nullptr;
        uint8_t *k0_got = nullptr, *v0_got = nullptr, *k1_got = nullptr, *v1_got = nullptr;
        CHECK_CUDA(cudaMalloc(&k0_ref, pool_b)); CHECK_CUDA(cudaMalloc(&v0_ref, pool_b));
        CHECK_CUDA(cudaMalloc(&k1_ref, pool_b)); CHECK_CUDA(cudaMalloc(&v1_ref, pool_b));
        CHECK_CUDA(cudaMalloc(&k0_got, pool_b)); CHECK_CUDA(cudaMalloc(&v0_got, pool_b));
        CHECK_CUDA(cudaMalloc(&k1_got, pool_b)); CHECK_CUDA(cudaMalloc(&v1_got, pool_b));
        for (uint8_t* p : {k0_ref, v0_ref, k1_ref, v1_ref, k0_got, v0_got, k1_got, v1_got})
            CHECK_CUDA(cudaMemsetAsync(p, 0x5a, pool_b, st));

        std::vector<int32_t> h_pt0(kTestPages), h_pt1(kTestPages);
        for (int pg = 0; pg < kTestPages; ++pg) {
            h_pt0[(size_t) pg] = (kTestPages - 1) - pg;
            h_pt1[(size_t) pg] = (pg + 7) % kTestPages;
        }
        int32_t *d_pt0 = nullptr, *d_pt1 = nullptr;
        const size_t pt_b = (size_t) kTestPages * sizeof(int32_t);
        CHECK_CUDA(cudaMalloc(&d_pt0, pt_b)); CHECK_CUDA(cudaMalloc(&d_pt1, pt_b));
        CHECK_CUDA(cudaMemcpyAsync(d_pt0, h_pt0.data(), pt_b, cudaMemcpyHostToDevice, st));
        CHECK_CUDA(cudaMemcpyAsync(d_pt1, h_pt1.data(), pt_b, cudaMemcpyHostToDevice, st));

        constexpr int lT0 = 4, lT1 = 3, T_cap = 8;
        std::mt19937 rng8(20261202u);
        std::normal_distribution<float> nd8(0.0f, 1.0f);
        std::vector<float> h_kc(T_cap * NKV * HD), h_vc(T_cap * NKV * HD);
        for (auto& v : h_kc) v = nd8(rng8);
        for (auto& v : h_vc) v = nd8(rng8);
        float *d_kc = nullptr, *d_vc = nullptr;
        CHECK_CUDA(cudaMalloc(&d_kc, h_kc.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_vc, h_vc.size() * sizeof(float)));
        CHECK_CUDA(cudaMemcpyAsync(d_kc, h_kc.data(), h_kc.size() * sizeof(float), cudaMemcpyHostToDevice, st));
        CHECK_CUDA(cudaMemcpyAsync(d_vc, h_vc.data(), h_vc.size() * sizeof(float), cudaMemcpyHostToDevice, st));

        std::vector<int32_t> h_stp(T_cap * 4, 0);
        for (int t = 0; t < lT0; ++t) qsa_step_fill(h_stp.data() + t * 4, 12 + t, qs);
        for (int t = 0; t < lT1; ++t) qsa_step_fill(h_stp.data() + (lT0 + t) * 4, 70 + t, qs);
        // Padding row 7 points at cell 5: slot_mode=0 MUST skip step_idx >= T_total (7) and leave cell 5 untouched!
        qsa_step_fill(h_stp.data() + 7 * 4, 5, qs);
        int32_t* d_stp8 = nullptr;
        CHECK_CUDA(cudaMalloc(&d_stp8, h_stp.size() * sizeof(int32_t)));
        CHECK_CUDA(cudaMemcpyAsync(d_stp8, h_stp.data(), h_stp.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st));

        kv_append_q4_steps(k0_ref, v0_ref, d_pt0, d_stp8, 4, lT0, d_kc, d_vc, qs, st, nullptr);
        kv_append_q4_steps(k1_ref, v1_ref, d_pt1, d_stp8 + lT0 * 4, 4, lT1,
                           d_kc + (size_t) lT0 * NKV * HD, d_vc + (size_t) lT0 * NKV * HD, qs, st, nullptr);

        PairChainCtrl h_pc{};
        h_pc.st0_pools.k_q4 = k0_got; h_pc.st0_pools.v_q4 = v0_got; h_pc.st0_pools.page_table = d_pt0;
        h_pc.st1_pools.k_q4 = k1_got; h_pc.st1_pools.v_q4 = v1_got; h_pc.st1_pools.page_table = d_pt1;
        h_pc.lT0 = lT0; h_pc.lT1 = lT1; h_pc.T_total = lT0 + lT1; h_pc.kv_q4 = 1;
        CHECK_CUDA(cudaMemcpyAsync(d_ctrl, &h_pc, sizeof(h_pc), cudaMemcpyHostToDevice, st));
        kv_append_q4_pair_ctrl(d_ctrl, 0, d_stp8, 4, T_cap, d_kc, d_vc, qs, st);

        // Also verify copy_row_to_idx 2-row gather (a0=2, lT0+a1=5) matches exact host gather
        constexpr int HCN = 64, HC = 4, N = 16;
        std::vector<float> h_R(T_cap * HCN), h_inj(T_cap * HC), h_mix(T_cap * N);
        for (size_t i = 0; i < h_R.size(); ++i) h_R[i] = (float) (i + 1);
        for (size_t i = 0; i < h_inj.size(); ++i) h_inj[i] = (float) (100 + i);
        for (size_t i = 0; i < h_mix.size(); ++i) h_mix[i] = (float) (1000 + i);
        float *d_R = nullptr, *d_inj = nullptr, *d_mix = nullptr;
        CHECK_CUDA(cudaMalloc(&d_R, h_R.size() * 4));
        CHECK_CUDA(cudaMalloc(&d_inj, h_inj.size() * 4));
        CHECK_CUDA(cudaMalloc(&d_mix, h_mix.size() * 4));
        CHECK_CUDA(cudaMemcpyAsync(d_R, h_R.data(), h_R.size() * 4, cudaMemcpyHostToDevice, st));
        CHECK_CUDA(cudaMemcpyAsync(d_inj, h_inj.data(), h_inj.size() * 4, cudaMemcpyHostToDevice, st));
        CHECK_CUDA(cudaMemcpyAsync(d_mix, h_mix.data(), h_mix.size() * 4, cudaMemcpyHostToDevice, st));
        const int32_t h_rows[2] = {2, lT0 + 1};
        int32_t* d_rows = nullptr;
        CHECK_CUDA(cudaMalloc(&d_rows, 8));
        CHECK_CUDA(cudaMemcpyAsync(d_rows, h_rows, 8, cudaMemcpyHostToDevice, st));
        copy_row_to_idx(d_rows, 0, d_R, HCN, d_inj, HC, d_mix, N, st);
        copy_row_to_idx(d_rows + 1, 1, d_R, HCN, d_inj, HC, d_mix, N, st);
        CHECK_CUDA(cudaStreamSynchronize(st));

        auto check_pool = [&](uint8_t* ref_p, uint8_t* got_p, const char* label) {
            std::vector<uint8_t> a(pool_b), b(pool_b);
            cudaMemcpy(a.data(), ref_p, pool_b, cudaMemcpyDeviceToHost);
            cudaMemcpy(b.data(), got_p, pool_b, cudaMemcpyDeviceToHost);
            return check(std::memcmp(a.data(), b.data(), pool_b) == 0, label);
        };
        if (check_pool(k0_ref, k0_got, "tier-2 k0_got bitwise == k0_ref (padding row 7 skipped)")) return 1;
        if (check_pool(v0_ref, v0_got, "tier-2 v0_got bitwise == v0_ref")) return 1;
        if (check_pool(k1_ref, k1_got, "tier-2 k1_got bitwise == k1_ref")) return 1;
        if (check_pool(v1_ref, v1_got, "tier-2 v1_got bitwise == v1_ref")) return 1;

        // Also test slot_mode == 3 (1+1 paired draft step j=1,2) under both lT1 = 1 and lT1 = 3:
        // row 0 must write to st0_pools and row 1 must write to st1_pools (never dropped when lT1 == 1 and never
        // routed to st0_pools when lT1 >= 2).
        for (int test_lT1 : {1, 3}) {
            const int cell_s0 = (test_lT1 == 1) ? 20 : 25;
            const int cell_s1 = (test_lT1 == 1) ? 80 : 85;
            int32_t h_stp2[8] = {};
            qsa_step_fill(h_stp2 + 0, cell_s0, qs);
            qsa_step_fill(h_stp2 + 4, cell_s1, qs);
            CHECK_CUDA(cudaMemcpyAsync(d_stp8, h_stp2, sizeof(h_stp2), cudaMemcpyHostToDevice, st));

            kv_append_q4_step(k0_ref, v0_ref, d_pt0, d_stp8, d_kc, d_vc, qs, st, nullptr);
            kv_append_q4_step(k1_ref, v1_ref, d_pt1, d_stp8 + 4, d_kc + (size_t) NKV * HD, d_vc + (size_t) NKV * HD,
                              qs, st, nullptr);

            h_pc.lT0 = 4;
            h_pc.lT1 = test_lT1;
            h_pc.T_total = 4 + test_lT1;
            CHECK_CUDA(cudaMemcpyAsync(d_ctrl, &h_pc, sizeof(h_pc), cudaMemcpyHostToDevice, st));
            kv_append_q4_pair_ctrl(d_ctrl, 3, d_stp8, 4, 2, d_kc, d_vc, qs, st);
            CHECK_CUDA(cudaStreamSynchronize(st));

            if (check_pool(k0_ref, k0_got, "slot_mode=3 k0_got bitwise == k0_ref")) return 1;
            if (check_pool(v0_ref, v0_got, "slot_mode=3 v0_got bitwise == v0_ref")) return 1;
            if (check_pool(k1_ref, k1_got, "slot_mode=3 k1_got bitwise == k1_ref")) return 1;
            if (check_pool(v1_ref, v1_got, "slot_mode=3 v1_got bitwise == v1_ref")) return 1;
        }

        std::vector<float> got_R(2 * HCN), got_inj(2 * HC), got_mix(2 * N);
        CHECK_CUDA(cudaMemcpy(got_R.data(), d_R, 2 * HCN * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(got_inj.data(), d_inj, 2 * HC * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(got_mix.data(), d_mix, 2 * N * 4, cudaMemcpyDeviceToHost));
        if (check(std::memcmp(got_R.data(), h_R.data() + 2 * HCN, HCN * 4) == 0 &&
                  std::memcmp(got_R.data() + HCN, h_R.data() + (lT0 + 1) * HCN, HCN * 4) == 0,
                  "tier-2 copy_row_to_idx R_[0..1] exact")) return 1;
        if (check(std::memcmp(got_inj.data(), h_inj.data() + 2 * HC, HC * 4) == 0 &&
                  std::memcmp(got_inj.data() + HC, h_inj.data() + (lT0 + 1) * HC, HC * 4) == 0,
                  "tier-2 copy_row_to_idx inj_[0..1] exact")) return 1;
        if (check(std::memcmp(got_mix.data(), h_mix.data() + 2 * N, N * 4) == 0 &&
                  std::memcmp(got_mix.data() + N, h_mix.data() + (lT0 + 1) * N, N * 4) == 0,
                  "tier-2 copy_row_to_idx mixed_[0..1] exact")) return 1;

        cudaFree(d_rows); cudaFree(d_mix); cudaFree(d_inj); cudaFree(d_R);
        cudaFree(d_stp8); cudaFree(d_vc); cudaFree(d_kc); cudaFree(d_pt1); cudaFree(d_pt0);
        for (uint8_t* p : {k0_ref, v0_ref, k1_ref, v1_ref, k0_got, v0_got, k1_got, v1_got}) cudaFree(p);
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
