// tests/core/mtp_quad_opt_parity.cpp - Parity & CUDA Graph tests for STRATA_MTP_QUAD_OPT=1 (2-tier quad dhead,
// fused multi-slot coupled/spec draft staging & sampling S=1,4,8, batched fc_hidden, and hit_xq_ dedup).
#include "strata/core/coupled_draft.hpp"
#include "strata/core/mtp_head_rule.hpp"
#include "strata/core/q4_opt.hpp"
#include "strata/core/spec_prob.hpp"
#include "strata/kernels/batch_meta.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/sampler.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CHECK_CUDA(expr)                                                                                   \
    do {                                                                                                   \
        const cudaError_t e_ = (expr);                                                                     \
        if (e_ != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); \
            return 1;                                                                                      \
        }                                                                                                  \
    } while (0)

namespace {

bool fail_if(bool cond, const char* msg) {
    if (cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        return true;
    }
    return false;
}

// 1. Pure host verification of 2-tier draft_vocab quad aggregation (STRATA_MTP_2TIER_VOCAB=1 + STRATA_MTP_QUAD_OPT=1).
// Verifies Tier-0 (40,525 rows, -61.9% DRAM) on English/code and exact lossless Tier-1 (106,299 rows) promotion
// whenever ANY of the 4 quad slots observes a Tier-1 token, holding for kHoldRounds rounds before dropping back.
int test_quad_vocab_tier_controller() {
    using strata::core::MtpVocabTierState;
    constexpr int64_t kTier0 = 40525;
    constexpr int64_t kTotal = 106299;
    constexpr int64_t kVocab = 248320;

    std::vector<int32_t> ids((size_t) kTotal);
    for (int64_t i = 0; i < kTier0 - 1; ++i) ids[(size_t) i] = (int32_t) (2 * i);
    ids[(size_t) (kTier0 - 1)] = (int32_t) (kVocab - 1);  // 248319 -> descent at index 40525
    for (int64_t i = kTier0; i < kTotal; ++i) ids[(size_t) i] = (int32_t) (1 + 2 * (i - kTier0));

    if (fail_if(strata::core::mtp_draft_vocab_tier1_count(ids.data(), kTotal) != kTier0,
                "mtp_draft_vocab_tier1_count must detect 40525 boundary"))
        return 1;

    MtpVocabTierState ts[4];
    ts[0].init(ids.data(), kTotal, kVocab);
    for (int s = 1; s < 4; ++s) ts[s].init_shared_from(ts[0]);
    for (int s = 0; s < 4; ++s) {
        if (fail_if(!ts[s].enabled() || ts[s].n_tier1 != kTier0 || ts[s].n_total != kTotal,
                    "quad MtpVocabTierState init"))
            return 1;
    }

    auto quad_tier = [&](const int32_t toks[4]) {
        int tier = 0;
        for (int s = 0; s < 4; ++s) {
            if (!ts[s].enabled() || ts[s].step_round(&toks[s], 1) != 0) tier = 1;
        }
        return tier;
    };

    const int32_t all_t0[4] = {0, 2, 4, 248319};
    if (fail_if(quad_tier(all_t0) != 0 || ts[0].rows_for_tier(0) != kTier0,
                "all-Tier-0 quad must select 40525 rows"))
        return 1;

    // Single slot (slot 2) receives a Tier-1 token -> entire quad promotes losslessly to 106,299 rows.
    const int32_t slot2_t1[4] = {0, 2, ids[(size_t) kTier0], 6};
    if (fail_if(quad_tier(slot2_t1) != 1 || ts[0].rows_for_tier(1) != kTotal,
                "Tier-1 token on slot 2 must promote quad to 106299 rows"))
        return 1;

    // Hold for remaining (kHoldRounds - 1) consecutive all-Tier-0 rounds.
    for (int r = 1; r < MtpVocabTierState::kHoldRounds; ++r) {
        if (fail_if(quad_tier(all_t0) != 1, "quad must hold Tier-1 across kHoldRounds")) return 1;
    }
    // Next round returns to Tier-0.
    if (fail_if(quad_tier(all_t0) != 0 || ts[0].rows_for_tier(0) != kTier0,
                "quad must return to Tier-0 after kHoldRounds"))
        return 1;

    // Prefill promotion on slot 3 + reset on new prompt (cell0 == 0).
    const int32_t pf_t1[2] = {10, ids[(size_t) (kTier0 + 100)]};
    ts[3].note_prefill(pf_t1, 2, 0);
    if (fail_if(quad_tier(all_t0) != 1, "prefill Tier-1 hit must promote quad")) return 1;
    const int32_t pf_t0[2] = {10, 12};
    ts[3].note_prefill(pf_t0, 2, 0);
    if (fail_if(quad_tier(all_t0) != 0, "new Tier-0 prefill (cell0=0) must reset slot tier")) return 1;

    std::printf("  quad MtpVocabTierState (40525 <-> 106299, kHoldRounds=%d): OK\n",
                MtpVocabTierState::kHoldRounds);
    return 0;
}

#ifdef STRATA_Q4_OPT

struct SubVocabDevice {
    static constexpr int kTier0 = 40525;
    static constexpr int kTotal = 106299;
    static constexpr int kIdVocab = 248320;

    std::vector<int32_t> h_sub_to_id;
    std::vector<int32_t> h_id_to_sub;
    int32_t* d_sub_to_id = nullptr;
    int32_t* d_id_to_sub = nullptr;

    int init() {
        h_sub_to_id.resize(kTotal);
        h_id_to_sub.assign(kIdVocab, -1);
        for (int i = 0; i < kTier0 - 1; ++i) h_sub_to_id[i] = 2 * i;
        h_sub_to_id[kTier0 - 1] = kIdVocab - 1;
        for (int i = kTier0; i < kTotal; ++i) h_sub_to_id[i] = 1 + 2 * (i - kTier0);
        for (int i = 0; i < kTotal; ++i) h_id_to_sub[h_sub_to_id[i]] = i;

        CHECK_CUDA(cudaMalloc(&d_sub_to_id, (size_t) kTotal * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_id_to_sub, (size_t) kIdVocab * sizeof(int32_t)));
        CHECK_CUDA(cudaMemcpy(d_sub_to_id, h_sub_to_id.data(), (size_t) kTotal * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_id_to_sub, h_id_to_sub.data(), (size_t) kIdVocab * sizeof(int32_t), cudaMemcpyHostToDevice));
        return 0;
    }

    void destroy() {
        if (d_sub_to_id) { cudaFree(d_sub_to_id); d_sub_to_id = nullptr; }
        if (d_id_to_sub) { cudaFree(d_id_to_sub); d_id_to_sub = nullptr; }
    }
};

strata::kernels::SamplerParams make_slot_params(int slot) {
    strata::kernels::SamplerParams p{};
    p.seed = 100003ull + (uint64_t) slot * 7919ull;
    if (slot == 0) {
        // Greedy slot mixed into a coupled/spec batch
        p.greedy = true;
        p.temperature = 0.0f;
        p.top_k = 1;
        p.penalty_last_n = 16;
        p.penalty_repeat = 1.25f;
        p.penalty_freq = 0.15f;
        p.penalty_present = 0.1f;
    } else if (slot % 3 == 1) {
        p.greedy = false;
        p.temperature = 0.7f;
        p.top_k = 20;
        p.top_p = 0.85f;
        p.min_p = 0.04f;
        p.penalty_last_n = 12;
        p.penalty_repeat = 1.18f;
        p.penalty_freq = 0.08f;
        p.penalty_present = 0.05f;
    } else if (slot % 3 == 2) {
        p.greedy = false;
        p.temperature = 1.1f;
        p.top_k = 64;
        p.top_p = 0.95f;
        p.min_p = 0.01f;
        p.penalty_last_n = 24;
        p.penalty_repeat = 1.35f;
        p.penalty_freq = 0.0f;
        p.penalty_present = 0.25f;
    } else {
        p.greedy = false;
        p.temperature = 0.55f;
        p.top_k = 32;
        p.top_p = 1.0f;
        p.min_p = 0.0f;
        p.penalty_last_n = 0;  // penalty disabled on this slot
    }
    return p;
}

void fill_step_logits(int n_slots, int nv, int step_j, std::vector<float>& h_logits, bool boost_tier1) {
    h_logits.resize((size_t) n_slots * (size_t) nv);
    for (int t = 0; t < n_slots; ++t) {
        float* row = h_logits.data() + (size_t) t * (size_t) nv;
        for (int v = 0; v < nv; ++v) {
            row[v] = 0.85f * std::sin(0.0073f * (float) v + 0.9f * (float) t + 0.4f * (float) step_j) -
                     0.00001f * (float) (v & 255);
        }
        // Inject sharp peaks including an exact tie pair and (when Tier-1 active) peaks above index 40525.
        const int base_hi = (boost_tier1 && nv > SubVocabDevice::kTier0 + 1000)
                                ? (SubVocabDevice::kTier0 + 37 + t * 113 + step_j * 17)
                                : (19 + t * 29 + step_j * 13) % nv;
        row[base_hi % nv] = 7.25f;
        row[(base_hi + 1) % nv] = 7.25f;  // exact tie -> smaller index must win
        row[(base_hi + 7) % nv] = 6.90f;
        row[(base_hi + 15) % nv] = 6.45f;
        row[(base_hi + 31) % nv] = 6.10f;
        // Also put peaks near the very end of the active vocab (odd tail boundary!)
        row[nv - 1] = 6.30f;
        if (nv > 3) row[nv - 3] = 6.20f;
    }
}

int run_quad_sample_case(const char* tag, int n_slots, int nv, const SubVocabDevice* sub,
                         bool use_ctrl, bool is_spec, int gate_pick, float tscale,
                         bool capture_graph, cudaStream_t st) {
    using namespace strata::kernels;
    constexpr int kCap = 64;
    constexpr int kSteps = 3;
    const size_t scr_bytes = coupled_draft_scratch_bytes(nv);
    if (fail_if(scr_bytes == 0, "coupled_draft_scratch_bytes > 0")) return 1;

    const int32_t* d_sub_to_id = sub != nullptr ? sub->d_sub_to_id : nullptr;
    const int32_t* d_id_to_sub = sub != nullptr ? sub->d_id_to_sub : nullptr;
    const int id_vocab = sub != nullptr ? SubVocabDevice::kIdVocab : nv;

    // Mapped host params & history per slot
    std::vector<SamplerParams*> h_mp(n_slots, nullptr), m_mp(n_slots, nullptr);
    std::vector<int32_t*> h_mh(n_slots, nullptr), m_mh(n_slots, nullptr);
    for (int t = 0; t < n_slots; ++t) {
        CHECK_CUDA(cudaHostAlloc(&h_mp[t], sizeof(SamplerParams), cudaHostAllocMapped));
        CHECK_CUDA(cudaHostGetDevicePointer(&m_mp[t], h_mp[t], 0));
        CHECK_CUDA(cudaHostAlloc(&h_mh[t], kCap * sizeof(int32_t), cudaHostAllocMapped));
        CHECK_CUDA(cudaHostGetDevicePointer(&m_mh[t], h_mh[t], 0));
        *h_mp[t] = make_slot_params(t);
        std::fill(h_mh[t], h_mh[t] + kCap, -1);
    }

    auto populate_history = [&](int replay_epoch) {
        for (int t = 0; t < n_slots; ++t) {
            std::fill(h_mh[t], h_mh[t] + kCap, -1);
            const int peak0 = (nv > SubVocabDevice::kTier0 + 1000)
                                  ? (SubVocabDevice::kTier0 + 37 + t * 113)
                                  : ((19 + t * 29) % nv);
            const int tok0 = sub != nullptr ? sub->h_sub_to_id[peak0 % nv] : (peak0 % nv);
            const int tok1 = sub != nullptr ? sub->h_sub_to_id[(peak0 + 7) % nv] : ((peak0 + 7) % nv);
            // Include a Tier-1 token (> 40525) AND an unmapped token (id_to_sub == -1) in history!
            const int tok_t1 = sub != nullptr ? sub->h_sub_to_id[SubVocabDevice::kTier0 + 5 + t] : ((nv - 1) % nv);
            const int tok_unmapped = (sub != nullptr) ? (SubVocabDevice::kIdVocab - 2) : -1;
            h_mh[t][kCap - 6] = tok_unmapped;
            h_mh[t][kCap - 5] = tok_t1;
            h_mh[t][kCap - 4] = tok0;
            h_mh[t][kCap - 3] = tok0;  // repeated twice to test frequency + repeat penalties
            h_mh[t][kCap - 2] = tok1;
            h_mh[t][kCap - 1] = (sub != nullptr) ? sub->h_sub_to_id[(nv - 1 - replay_epoch) % nv]
                                                 : ((nv - 1 - replay_epoch) % nv);
        }
    };
    populate_history(0);

    // Device allocations: reference vs quad
    std::vector<SamplerParams*> d_dp_ref(n_slots), d_dp_quad(n_slots);
    std::vector<int32_t*> d_ring_ref(n_slots), d_ring_quad(n_slots);
    std::vector<void*> d_scr_ref(n_slots), d_scr_quad(n_slots);
    std::vector<float*> d_maxp_ref(n_slots), d_maxp_quad(n_slots);
    std::vector<int32_t*> d_q_ref(n_slots), d_q_quad(n_slots);
    const size_t q_slot_bytes = (size_t) kSteps * (size_t) strata::core::kSpecQStride * sizeof(int32_t);
    for (int t = 0; t < n_slots; ++t) {
        CHECK_CUDA(cudaMalloc(&d_dp_ref[t], sizeof(SamplerParams)));
        CHECK_CUDA(cudaMalloc(&d_dp_quad[t], sizeof(SamplerParams)));
        CHECK_CUDA(cudaMalloc(&d_ring_ref[t], (kCap + kSteps) * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_ring_quad[t], (kCap + kSteps) * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_scr_ref[t], scr_bytes));
        CHECK_CUDA(cudaMalloc(&d_scr_quad[t], scr_bytes));
        CHECK_CUDA(cudaMalloc(&d_maxp_ref[t], kSteps * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_maxp_quad[t], kSteps * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_q_ref[t], q_slot_bytes));
        CHECK_CUDA(cudaMalloc(&d_q_quad[t], q_slot_bytes));
    }

    float *d_log_ref = nullptr, *d_log_quad = nullptr;
    float *d_prob_ref = nullptr, *d_prob_quad = nullptr;
    int32_t *d_id_ref = nullptr, *d_id_quad = nullptr, *d_step = nullptr;
    QuadChainCtrl* d_ctrl = nullptr;
    CoupledQuadDesc* d_desc = nullptr;

    CHECK_CUDA(cudaMalloc(&d_log_ref, (size_t) kSteps * (size_t) n_slots * (size_t) nv * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_log_quad, (size_t) kSteps * (size_t) n_slots * (size_t) nv * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_prob_ref, (size_t) kSteps * (size_t) n_slots * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_prob_quad, (size_t) kSteps * (size_t) n_slots * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_id_ref, (size_t) kSteps * (size_t) n_slots * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_id_quad, (size_t) kSteps * (size_t) n_slots * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_step, (size_t) kSteps * (size_t) n_slots * 4u * sizeof(int32_t)));
    if (use_ctrl) CHECK_CUDA(cudaMalloc(&d_ctrl, sizeof(QuadChainCtrl)));
    else          CHECK_CUDA(cudaMalloc(&d_desc, sizeof(CoupledQuadDesc)));

    std::vector<int32_t> h_step((size_t) kSteps * (size_t) n_slots * 4u, 0);
    for (int j = 0; j < kSteps; ++j) {
        for (int t = 0; t < n_slots; ++t) {
            const int cell = 128 + t * 500 + j;
            const size_t base = ((size_t) j * (size_t) n_slots + (size_t) t) * 4u;
            h_step[base + 0] = cell;
            h_step[base + 1] = cell + 1;
            h_step[base + 2] = (cell + 1) / 4;
            h_step[base + 3] = cell + 1;
        }
    }
    CHECK_CUDA(cudaMemcpy(d_step, h_step.data(), h_step.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    std::vector<float> h_all_logits((size_t) kSteps * (size_t) n_slots * (size_t) nv);
    for (int j = 0; j < kSteps; ++j) {
        std::vector<float> step_log;
        fill_step_logits(n_slots, nv, j, step_log, sub != nullptr && nv > SubVocabDevice::kTier0);
        std::memcpy(h_all_logits.data() + (size_t) j * (size_t) n_slots * (size_t) nv,
                    step_log.data(), step_log.size() * sizeof(float));
    }
    CHECK_CUDA(cudaMemcpy(d_log_quad, h_all_logits.data(), h_all_logits.size() * sizeof(float), cudaMemcpyHostToDevice));

    if (use_ctrl) {
        QuadChainCtrl hc{};
        hc.n_slots = n_slots;
        for (int t = 0; t < n_slots; ++t) {
            hc.m_cparams[t] = m_mp[t];
            hc.m_chist[t] = m_mh[t];
            hc.cparams[t] = d_dp_quad[t];
            hc.cring[t] = d_ring_quad[t];
            hc.cscratch[t] = d_scr_quad[t];
            hc.m_max_prob[t] = d_maxp_quad[t];
            hc.m_q[t] = d_q_quad[t];
        }
        CHECK_CUDA(cudaMemcpy(d_ctrl, &hc, sizeof(QuadChainCtrl), cudaMemcpyHostToDevice));
    } else {
        CoupledQuadDesc hd{};
        for (int t = 0; t < n_slots; ++t) {
            hd.m_cparams[t] = m_mp[t];
            hd.m_chist[t] = m_mh[t];
            hd.dp[t] = d_dp_quad[t];
            hd.ring[t] = d_ring_quad[t];
            hd.scratch[t] = d_scr_quad[t];
            hd.out_max_prob[t] = d_maxp_quad[t];
            hd.qrows[t] = d_q_quad[t];
        }
        CHECK_CUDA(cudaMemcpy(d_desc, &hd, sizeof(CoupledQuadDesc), cudaMemcpyHostToDevice));
    }

    auto record_quad_chain = [&](cudaStream_t stream) {
        coupled_draft_stage_quad(d_ctrl, d_desc, n_slots, kCap, stream);
        for (int j = 0; j < kSteps; ++j) {
            const float* lj = d_log_quad + (size_t) j * (size_t) n_slots * (size_t) nv;
            const int32_t* stp_j = d_step + (size_t) j * (size_t) n_slots * 4u;
            int32_t* id_j = d_id_quad + (size_t) j * (size_t) n_slots;
            float* pr_j = d_prob_quad + (size_t) j * (size_t) n_slots;
            if (is_spec) {
                spec_draft_sample_quad(lj, nv, d_sub_to_id, d_id_to_sub, id_vocab,
                                       d_ctrl, d_desc, n_slots, kCap, j, stp_j,
                                       id_j, pr_j, gate_pick, tscale, stream);
            } else {
                coupled_draft_sample_quad(lj, nv, d_sub_to_id, d_id_to_sub, id_vocab,
                                          d_ctrl, d_desc, n_slots, kCap, j, stp_j,
                                          id_j, pr_j, stream);
            }
        }
    };

    auto run_ref_chain = [&](cudaStream_t stream) -> int {
        CHECK_CUDA(cudaMemcpyAsync(d_log_ref, h_all_logits.data(), h_all_logits.size() * sizeof(float),
                                   cudaMemcpyHostToDevice, stream));
        for (int t = 0; t < n_slots; ++t) {
            CHECK_CUDA(cudaMemsetAsync(d_ring_ref[t], 0xff, (kCap + kSteps) * sizeof(int32_t), stream));
            CHECK_CUDA(cudaMemsetAsync(d_q_ref[t], 0x5a, q_slot_bytes, stream));
            CHECK_CUDA(cudaMemsetAsync(d_maxp_ref[t], 0x00, kSteps * sizeof(float), stream));
            coupled_draft_stage(m_mp[t], m_mh[t], d_dp_ref[t], d_ring_ref[t], kCap, stream);
        }
        for (int j = 0; j < kSteps; ++j) {
            float* lj = d_log_ref + (size_t) j * (size_t) n_slots * (size_t) nv;
            const int32_t* stp_j = d_step + (size_t) j * (size_t) n_slots * 4u;
            int32_t* id_j = d_id_ref + (size_t) j * (size_t) n_slots;
            float* pr_j = d_prob_ref + (size_t) j * (size_t) n_slots;
            for (int t = 0; t < n_slots; ++t) {
                if (is_spec) {
                    spec_draft_sample(lj + (size_t) t * (size_t) nv, nv, d_sub_to_id, d_id_to_sub, id_vocab,
                                      d_dp_ref[t], d_ring_ref[t], kCap, j, stp_j + (size_t) t * 4u,
                                      d_scr_ref[t], id_j + t, pr_j + t, d_q_ref[t], gate_pick, tscale,
                                      stream, d_maxp_ref[t] + j);
                } else {
                    coupled_draft_sample(lj + (size_t) t * (size_t) nv, nv, d_sub_to_id, d_id_to_sub, id_vocab,
                                         d_dp_ref[t], d_ring_ref[t], kCap, j, stp_j + (size_t) t * 4u,
                                         d_scr_ref[t], id_j + t, pr_j + t, stream, d_maxp_ref[t] + j);
                }
            }
        }
        return 0;
    };

    cudaGraph_t gr = nullptr;
    cudaGraphExec_t ex = nullptr;
    if (capture_graph) {
        CHECK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        record_quad_chain(st);
        CHECK_CUDA(cudaStreamEndCapture(st, &gr));
        CHECK_CUDA(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0));
    }

    const int n_replays = capture_graph ? 5 : 1;
    for (int rep = 0; rep < n_replays; ++rep) {
        // Mutate mapped host params & history between graph replays to prove 0 host sync / dynamic device reads.
        for (int t = 0; t < n_slots; ++t) {
            h_mp[t]->seed = 100003ull + (uint64_t) t * 7919ull + (uint64_t) rep * 997ull;
        }
        populate_history(rep);

        for (int t = 0; t < n_slots; ++t) {
            CHECK_CUDA(cudaMemsetAsync(d_ring_quad[t], 0xff, (kCap + kSteps) * sizeof(int32_t), st));
            CHECK_CUDA(cudaMemsetAsync(d_q_quad[t], 0x5a, q_slot_bytes, st));
            CHECK_CUDA(cudaMemsetAsync(d_maxp_quad[t], 0x00, kSteps * sizeof(float), st));
        }

        if (run_ref_chain(st) != 0) return 1;
        if (capture_graph) {
            CHECK_CUDA(cudaGraphLaunch(ex, st));
        } else {
            record_quad_chain(st);
        }
        CHECK_CUDA(cudaStreamSynchronize(st));

        std::vector<int32_t> id_r((size_t) kSteps * (size_t) n_slots), id_q((size_t) kSteps * (size_t) n_slots);
        std::vector<float> pr_r((size_t) kSteps * (size_t) n_slots), pr_q((size_t) kSteps * (size_t) n_slots);
        CHECK_CUDA(cudaMemcpy(id_r.data(), d_id_ref, id_r.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(id_q.data(), d_id_quad, id_q.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(pr_r.data(), d_prob_ref, pr_r.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(pr_q.data(), d_prob_quad, pr_q.size() * sizeof(float), cudaMemcpyDeviceToHost));

        for (size_t idx = 0; idx < id_r.size(); ++idx) {
            if (id_r[idx] != id_q[idx]) {
                std::fprintf(stderr, "FAIL [%s rep=%d] token mismatch at idx=%zu: ref=%d quad=%d\n",
                             tag, rep, idx, id_r[idx], id_q[idx]);
                return 1;
            }
        }
        if (std::memcmp(pr_r.data(), pr_q.data(), pr_r.size() * sizeof(float)) != 0) {
            std::fprintf(stderr, "FAIL [%s rep=%d] out_probs bitwise mismatch\n", tag, rep);
            return 1;
        }
        for (int t = 0; t < n_slots; ++t) {
            std::vector<int32_t> rr(kCap + kSteps), rq(kCap + kSteps);
            std::vector<float> mr(kSteps), mq(kSteps);
            CHECK_CUDA(cudaMemcpy(rr.data(), d_ring_ref[t], rr.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(rq.data(), d_ring_quad[t], rq.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(mr.data(), d_maxp_ref[t], mr.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(mq.data(), d_maxp_quad[t], mq.size() * sizeof(float), cudaMemcpyDeviceToHost));
            if (std::memcmp(rr.data(), rq.data(), rr.size() * sizeof(int32_t)) != 0) {
                std::fprintf(stderr, "FAIL [%s rep=%d slot=%d] ring mismatch\n", tag, rep, t);
                return 1;
            }
            if (std::memcmp(mr.data(), mq.data(), mr.size() * sizeof(float)) != 0) {
                std::fprintf(stderr, "FAIL [%s rep=%d slot=%d] max_prob mismatch\n", tag, rep, t);
                return 1;
            }
            if (is_spec) {
                std::vector<int32_t> qr(q_slot_bytes / sizeof(int32_t)), qq(q_slot_bytes / sizeof(int32_t));
                CHECK_CUDA(cudaMemcpy(qr.data(), d_q_ref[t], q_slot_bytes, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(qq.data(), d_q_quad[t], q_slot_bytes, cudaMemcpyDeviceToHost));
                if (std::memcmp(qr.data(), qq.data(), q_slot_bytes) != 0) {
                    std::fprintf(stderr, "FAIL [%s rep=%d slot=%d] qrow bitwise mismatch\n", tag, rep, t);
                    return 1;
                }
            }
        }
    }

    // Verify quad sampler did NOT mutate its input logits buffer.
    std::vector<float> h_log_after(h_all_logits.size());
    CHECK_CUDA(cudaMemcpy(h_log_after.data(), d_log_quad, h_log_after.size() * sizeof(float), cudaMemcpyDeviceToHost));
    if (std::memcmp(h_all_logits.data(), h_log_after.data(), h_all_logits.size() * sizeof(float)) != 0) {
        std::fprintf(stderr, "FAIL [%s] quad sampler mutated input logits buffer\n", tag);
        return 1;
    }

    if (ex) cudaGraphExecDestroy(ex);
    if (gr) cudaGraphDestroy(gr);
    if (d_ctrl) cudaFree(d_ctrl);
    if (d_desc) cudaFree(d_desc);
    cudaFree(d_log_ref); cudaFree(d_log_quad);
    cudaFree(d_prob_ref); cudaFree(d_prob_quad);
    cudaFree(d_id_ref); cudaFree(d_id_quad); cudaFree(d_step);
    for (int t = 0; t < n_slots; ++t) {
        cudaFree(d_dp_ref[t]); cudaFree(d_dp_quad[t]);
        cudaFree(d_ring_ref[t]); cudaFree(d_ring_quad[t]);
        cudaFree(d_scr_ref[t]); cudaFree(d_scr_quad[t]);
        cudaFree(d_maxp_ref[t]); cudaFree(d_maxp_quad[t]);
        cudaFree(d_q_ref[t]); cudaFree(d_q_quad[t]);
        cudaFreeHost(h_mp[t]); cudaFreeHost(h_mh[t]);
    }
    std::printf("  %-38s S=%d nv=%6d (%s, %s%s): 0 token mismatch, bitwise OK\n",
                tag, n_slots, nv, use_ctrl ? "QuadCtrl" : "QuadDesc",
                is_spec ? "spec" : "coupled", capture_graph ? ", 5x graph" : "");
    return 0;
}

// 3. Verify batched fc_hidden (nc = 16, 24, 32) vs c0 += 8 loop AND deduplicated hit_xq_ Q8_1 bitwise parity.
int test_batched_fc_hidden_and_dedup_xq(cudaStream_t st) {
    using namespace strata::kernels;
    constexpr int N = 2048;
    std::mt19937 rng(20261221u);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    // Fill Q8_0 (type 8) and Q4_0 (type 2) N x N weights
    auto fill_q8_0 = [&](std::vector<uint8_t>& buf) {
        const int nb = N / 32;
        buf.resize((size_t) N * (size_t) nb * 34u);
        for (int r = 0; r < N; ++r) {
            for (int b = 0; b < nb; ++b) {
                uint8_t* p = buf.data() + ((size_t) r * (size_t) nb + (size_t) b) * 34u;
                const uint16_t d = __half_as_ushort(__float2half_rn(0.004f + 0.008f * ((float) (rng() & 255) / 255.0f)));
                p[0] = (uint8_t) (d & 0xffu); p[1] = (uint8_t) (d >> 8);
                for (int j = 0; j < 32; ++j) p[2 + j] = (uint8_t) (int8_t) ((int) (rng() % 255) - 127);
            }
        }
    };
    auto fill_q4_0 = [&](std::vector<uint8_t>& buf) {
        const int nb = N / 32;
        buf.resize((size_t) N * (size_t) nb * 18u);
        for (int r = 0; r < N; ++r) {
            for (int b = 0; b < nb; ++b) {
                uint8_t* p = buf.data() + ((size_t) r * (size_t) nb + (size_t) b) * 18u;
                const uint16_t d = __half_as_ushort(__float2half_rn(0.004f + 0.008f * ((float) (rng() & 255) / 255.0f)));
                p[0] = (uint8_t) (d & 0xffu); p[1] = (uint8_t) (d >> 8);
                for (int j = 0; j < 16; ++j) p[2 + j] = (uint8_t) (rng() & 0xffu);
            }
        }
    };

    std::vector<uint8_t> hw_q8, hw_q4;
    fill_q8_0(hw_q8);
    fill_q4_0(hw_q4);

    constexpr int kMaxNc = 32;
    std::vector<float> hx((size_t) kMaxNc * (size_t) N);
    for (float& v : hx) v = nd(rng);

    const size_t xq_row_b = native_q8_1_bytes(N, 1);
    uint8_t *dw_q8 = nullptr, *dw_q4 = nullptr, *dxq_ref = nullptr, *dxq_bat = nullptr;
    float *dx = nullptr, *dy_ref = nullptr, *dy_bat = nullptr;
    CHECK_CUDA(cudaMalloc(&dw_q8, hw_q8.size()));
    CHECK_CUDA(cudaMalloc(&dw_q4, hw_q4.size()));
    CHECK_CUDA(cudaMalloc(&dx, hx.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dxq_ref, (size_t) kMaxNc * xq_row_b));
    CHECK_CUDA(cudaMalloc(&dxq_bat, (size_t) kMaxNc * xq_row_b));
    CHECK_CUDA(cudaMalloc(&dy_ref, (size_t) kMaxNc * (size_t) N * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dy_bat, (size_t) kMaxNc * (size_t) N * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(dw_q8, hw_q8.data(), hw_q8.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dw_q4, hw_q4.data(), hw_q4.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));

    for (int nc : {16, 24, 32}) {
        // Deduplicated single-launch Q8_1 quantization must be bitwise identical to 8-row chunked quantization.
        for (int c0 = 0; c0 < nc; c0 += 8) {
            const int step = std::min(8, nc - c0);
            native_quantize_q8_1(dx + (size_t) c0 * N, dxq_ref + (size_t) c0 * xq_row_b, N, step, st);
        }
        native_quantize_q8_1(dx, dxq_bat, N * nc, 1, st);
        CHECK_CUDA(cudaStreamSynchronize(st));
        std::vector<uint8_t> hq_ref((size_t) nc * xq_row_b), hq_bat((size_t) nc * xq_row_b);
        CHECK_CUDA(cudaMemcpy(hq_ref.data(), dxq_ref, hq_ref.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hq_bat.data(), dxq_bat, hq_bat.size(), cudaMemcpyDeviceToHost));
        if (std::memcmp(hq_ref.data(), hq_bat.data(), hq_ref.size()) != 0) {
            std::fprintf(stderr, "FAIL batched Q8_1 quantize mismatch at nc=%d\n", nc);
            return 1;
        }

        const struct { int ty; const void* dw; const char* nm; } cases[] = {
            {8, dw_q8, "Q8_0"},
            {2, dw_q4, "Q4_0"},
        };
        for (const auto& cc : cases) {
            for (int c0 = 0; c0 < nc; c0 += 8) {
                const int step = std::min(8, nc - c0);
                native_mmvq(cc.ty, cc.dw, dxq_ref + (size_t) c0 * xq_row_b, dy_ref + (size_t) c0 * N, N, N, step, st);
            }
            native_mmvq(cc.ty, cc.dw, dxq_bat, dy_bat, N, N, nc, st);
            CHECK_CUDA(cudaStreamSynchronize(st));
            std::vector<float> hr((size_t) nc * N), hb((size_t) nc * N);
            CHECK_CUDA(cudaMemcpy(hr.data(), dy_ref, hr.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hb.data(), dy_bat, hb.size() * sizeof(float), cudaMemcpyDeviceToHost));
            double num = 0.0, den = 0.0;
            for (size_t i = 0; i < hr.size(); ++i) {
                const double df = (double) hb[i] - (double) hr[i];
                num += df * df;
                den += (double) hr[i] * (double) hr[i];
            }
            const double rel = den > 0.0 ? std::sqrt(num / den) : 0.0;
            if (!std::isfinite(rel) || rel > 1e-4) {
                std::fprintf(stderr, "FAIL batched fc_hidden %s nc=%d rel_rms=%.6e\n", cc.nm, nc, rel);
                return 1;
            }
        }
    }

    cudaFree(dw_q8); cudaFree(dw_q4); cudaFree(dx);
    cudaFree(dxq_ref); cudaFree(dxq_bat); cudaFree(dy_ref); cudaFree(dy_bat);
    std::printf("  batched fc_hidden (nc=16,24,32, Q8_0+Q4_0) & dedup hit_xq_ Q8_1: OK\n");
    return 0;
}

#endif  // STRATA_Q4_OPT

}  // namespace

int main() {
    if (test_quad_vocab_tier_controller() != 0) return 1;

#ifndef STRATA_Q4_OPT
    std::printf("mtp_quad_opt_parity: STRATA_Q4_OPT not enabled (CPU tier test OK; GPU parity skipped)\n");
    return 77;
#else
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::printf("mtp_quad_opt_parity: no CUDA device (CPU tier test OK; GPU parity skipped)\n");
        return 77;
    }
    CHECK_CUDA(cudaSetDevice(0));
    cudaStream_t st = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    SubVocabDevice sub;
    if (sub.init() != 0) return 1;

    int rc = 0;
    // Tier-0 (40,525) & Tier-1 (106,299) with QuadChainCtrl (S=1, 4) and CoupledQuadDesc (S=1, 4, 8)
    rc |= run_quad_sample_case("tier0_ctrl_spec_s1", 1, SubVocabDevice::kTier0, &sub, true, true, 0, 1.0f, false, st);
    rc |= run_quad_sample_case("tier0_ctrl_spec_s4", 4, SubVocabDevice::kTier0, &sub, true, true, 1, 0.85f, false, st);
    rc |= run_quad_sample_case("tier1_ctrl_spec_s4", 4, SubVocabDevice::kTotal, &sub, true, true, 0, 1.0f, false, st);
    rc |= run_quad_sample_case("tier0_ctrl_coupled_s4", 4, SubVocabDevice::kTier0, &sub, true, false, 0, 1.0f, false, st);
    rc |= run_quad_sample_case("tier1_ctrl_coupled_s4", 4, SubVocabDevice::kTotal, &sub, true, false, 0, 1.0f, false, st);
    rc |= run_quad_sample_case("tier0_desc_spec_s1", 1, SubVocabDevice::kTier0, &sub, false, true, 1, 1.0f, false, st);
    rc |= run_quad_sample_case("tier0_desc_spec_s4", 4, SubVocabDevice::kTier0, &sub, false, true, 0, 0.90f, false, st);
    rc |= run_quad_sample_case("tier0_desc_spec_s8", 8, SubVocabDevice::kTier0, &sub, false, true, 1, 1.0f, false, st);
    rc |= run_quad_sample_case("tier1_desc_spec_s8", 8, SubVocabDevice::kTotal, &sub, false, true, 0, 1.0f, false, st);
    rc |= run_quad_sample_case("tier1_desc_coupled_s8", 8, SubVocabDevice::kTotal, &sub, false, false, 0, 1.0f, false, st);
    rc |= run_quad_sample_case("odd_fullvocab_desc_s4", 4, 1025, nullptr, false, true, 1, 1.0f, false, st);

    // CUDA Graph capture + 5x replay (dynamic mapped SamplerParams/history, 0 host sync)
    rc |= run_quad_sample_case("tier0_ctrl_spec_s4_graph", 4, SubVocabDevice::kTier0, &sub, true, true, 1, 1.0f, true, st);
    rc |= run_quad_sample_case("tier1_ctrl_spec_s4_graph", 4, SubVocabDevice::kTotal, &sub, true, true, 0, 0.85f, true, st);
    rc |= run_quad_sample_case("tier1_desc_coupled_s8_graph", 8, SubVocabDevice::kTotal, &sub, false, false, 0, 1.0f, true, st);

    // Batched fc_hidden & hit_xq_ dedup parity
    rc |= test_batched_fc_hidden_and_dedup_xq(st);

    sub.destroy();
    cudaStreamDestroy(st);
    if (rc != 0) return 1;
    std::printf("mtp_quad_opt_parity: PASS\n");
    return 0;
#endif
}
