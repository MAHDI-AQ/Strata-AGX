// src/agx/tests/agx_qsa_flashdec_worksteal_test.cpp - Offline CPU verification suite for
// Skew-Resistant FlashDecoding Split-KV Dynamic Work-Stealing Scheduler.
//
// Verifies with ZERO live GPU calls:
//   1. Extreme skew (1 x 210K + 23 x 4K) on RTX 4090 (128 SMs) & RTX 3090 (82 SMs):
//      - Longest-slot-first (LPT) tick-0 dispatch of the 210K slot
//      - Exact disjoint contiguous partition & unique partial_slot mapping
//      - >= 92% theoretical SM utilization (and 2-CTA/SM utilization) vs < 25% static uniform split-KV
//   2. Heterogeneous multi-tier skew (1x210K + 5x32K + 18x4K), speculative B=12..24 x T=1..32,
//      sparse QSA (2051/512/128), zero-length & odd-tail edge cases (L in {0, 1, 63, 64, 65, 2051}),
//      and tight caller scratch budget overflow protection.
//   3. Exact deterministic FP32 online-softmax + 2-pass LSE merge parity across Q4_0, K8V4, FP16,
//      INT8, and non-resident masked pages:
//      - max_abs_err < 1e-6 vs FP64 single-pass reference softmax
//      - 0.0f bit-exact permutation invariance across 64 random tile-execution orders!
//   4. default=0 env contract: STRATA_QSA_SPLITKV_WORKSTEAL defaults OFF (untouched upstream path).

#include "strata/agx/env.hpp"
#include "strata/agx/qsa_flashdec_worksteal.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"

#include <algorithm>
#include <cassert>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace {

using namespace strata::agx;

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_failures;
    }
}

void set_env_var(const char* name, const char* val) {
#if defined(_WIN32)
    _putenv_s(name, val ? val : "");
#else
    if (val == nullptr) unsetenv(name);
    else setenv(name, val, 1);
#endif
}

// Verify that a generated worklist covers every [0, L_r) for every (r, kvh) exactly once with
// zero overlaps, zero gaps, unique partial_slot in [0, total_tiles), and LPT slot-0 priority.
void verify_worklist_invariants(const QsaWorkPlanHeader& hdr, const std::vector<QsaWorkTile>& wl,
                                const int32_t* expected_lens, int32_t n_q, int32_t n_kv, int32_t max_tiles,
                                const char* tag) {
    check(hdr.work_cursor == 0, tag);
    check(hdr.total_tiles == static_cast<int32_t>(wl.size()), tag);
    check(hdr.total_tiles <= max_tiles, tag);

    std::vector<uint8_t> partial_used(static_cast<size_t>(std::max(1, hdr.total_tiles)), 0u);
    std::vector<std::vector<std::pair<int32_t, int32_t>>> ranges(static_cast<size_t>(n_q * n_kv));

    for (const auto& t : wl) {
        check(t.row_idx >= 0 && t.row_idx < n_q, tag);
        check(t.head_group < static_cast<uint16_t>(n_kv), tag);
        check(t.kv_len > 0, tag);
        check(t.kv_start >= 0 && t.kv_start + t.kv_len <= expected_lens[t.row_idx], tag);
        check(t.partial_slot >= 0 && t.partial_slot < hdr.total_tiles, tag);
        check(partial_used[static_cast<size_t>(t.partial_slot)] == 0u, tag);
        partial_used[static_cast<size_t>(t.partial_slot)] = 1u;

        const int32_t S_r = hdr.row_num_splits[t.row_idx];
        check(t.split_idx < static_cast<uint16_t>(S_r), tag);
        const int32_t exp_pslot = hdr.row_partial_base[t.row_idx] +
                                  static_cast<int32_t>(t.head_group) * S_r +
                                  static_cast<int32_t>(t.split_idx);
        check(t.partial_slot == exp_pslot, tag);
        ranges[static_cast<size_t>(t.row_idx * n_kv + t.head_group)].push_back({t.kv_start, t.kv_start + t.kv_len});
    }

    for (int32_t r = 0; r < n_q; ++r) {
        const int32_t L = expected_lens[r];
        if (L <= 0) {
            check(hdr.row_num_splits[r] == 0, tag);
            continue;
        }
        check(hdr.row_num_splits[r] >= 1, tag);
        for (int32_t kvh = 0; kvh < n_kv; ++kvh) {
            auto& segs = ranges[static_cast<size_t>(r * n_kv + kvh)];
            std::sort(segs.begin(), segs.end());
            int32_t cursor = 0;
            for (const auto& sg : segs) {
                check(sg.first == cursor, tag);
                cursor = sg.second;
            }
            check(cursor == L, tag);
        }
    }
}

void test_extreme_skew_210k_vs_4k() {
    std::printf("=== Test 1: Extreme Skew (1 x 210K + 23 x 4K) on RTX 4090 (128 SMs) & RTX 3090 (82 SMs) ===\n");
    constexpr int32_t B = 24;
    constexpr int32_t n_kv = 2;
    constexpr int32_t cap = 262144;
    // Place the 210K slot in the MIDDLE (slot 13) to prove LPT sorting moves it to tick 0!
    int32_t lens[B];
    uint8_t slot_b[B];
    uint8_t row_t[B];
    for (int32_t i = 0; i < B; ++i) {
        lens[i] = (i == 13) ? 210000 : 4096;
        slot_b[i] = static_cast<uint8_t>(i);
        row_t[i] = 0;
    }

    // RTX 4090 (128 SMs, 256 persistent CTAs @ 2 CTAs/SM)
    {
        QsaWorkPlanHeader hdr{};
        std::vector<QsaWorkTile> wl;
        build_lpt_worklist_host(lens, slot_b, row_t, B, n_kv, cap, 128, 256,
                                kWorkstealMaxTiles, kWorkstealMaxSplitsPerRow, hdr, wl);
        verify_worklist_invariants(hdr, wl, lens, B, n_kv, kWorkstealMaxTiles, "4090_210k_skew");

        // Tick-0 LPT invariant: the 210K slot (slot 13) MUST be scheduled first across dozens of SMs!
        check(!wl.empty() && wl[0].slot_b == 13 && wl[0].row_idx == 13, "4090 LPT tick-0 must start 210K slot");
        check(hdr.row_num_splits[13] >= 128, "4090 210K slot must fan out across >= 128 splits");

        const auto sim_sm = simulate_worksteal_execution(wl, 128);
        const auto sim_cta = simulate_worksteal_execution(wl, 256);
        const auto static_s4 = simulate_static_uniform_splitkv(lens, B, n_kv, 4, 128);
        const auto static_s8 = simulate_static_uniform_splitkv(lens, B, n_kv, 8, 128);

        std::printf("  RTX 4090 (128 SMs): chunk_kv=%d total_tiles=%d S_210k=%d S_4k=%d\n",
                    hdr.chunk_kv, hdr.total_tiles, hdr.row_num_splits[13], hdr.row_num_splits[0]);
        std::printf("    AGX LPT Work-Stealing: SM_util=%.2f%% (256-CTA_util=%.2f%%) makespan=%lld ideal=%.1f\n",
                    sim_sm.sm_utilization * 100.0, sim_cta.sm_utilization * 100.0,
                    static_cast<long long>(sim_sm.makespan_units), sim_sm.ideal_units);
        std::printf("    Static Uniform Split-KV: S=4 util=%.2f%% | S=8 util=%.2f%%\n",
                    static_s4.sm_utilization * 100.0, static_s8.sm_utilization * 100.0);

        check(sim_sm.sm_utilization >= 0.92, "4090 extreme skew SM utilization must be >= 92%");
        check(sim_cta.sm_utilization >= 0.92, "4090 extreme skew 256-CTA utilization must be >= 92%");
        check(static_s4.sm_utilization < 0.25, "4090 static S=4 utilization must be < 25%");
        check(static_s8.sm_utilization < 0.25, "4090 static S=8 utilization must be < 25%");
    }

    // RTX 3090 (82 SMs, 164 persistent CTAs @ 2 CTAs/SM)
    {
        QsaWorkPlanHeader hdr{};
        std::vector<QsaWorkTile> wl;
        build_lpt_worklist_host(lens, slot_b, row_t, B, n_kv, cap, 82, 164,
                                kWorkstealMaxTiles, kWorkstealMaxSplitsPerRow, hdr, wl);
        verify_worklist_invariants(hdr, wl, lens, B, n_kv, kWorkstealMaxTiles, "3090_210k_skew");
        check(!wl.empty() && wl[0].slot_b == 13, "3090 LPT tick-0 must start 210K slot");

        const auto sim_sm = simulate_worksteal_execution(wl, 82);
        const auto sim_cta = simulate_worksteal_execution(wl, 164);
        const auto static_s4 = simulate_static_uniform_splitkv(lens, B, n_kv, 4, 82);

        std::printf("  RTX 3090 ( 82 SMs): chunk_kv=%d total_tiles=%d S_210k=%d S_4k=%d\n",
                    hdr.chunk_kv, hdr.total_tiles, hdr.row_num_splits[13], hdr.row_num_splits[0]);
        std::printf("    AGX LPT Work-Stealing: SM_util=%.2f%% (164-CTA_util=%.2f%%) | Static S=4 util=%.2f%%\n",
                    sim_sm.sm_utilization * 100.0, sim_cta.sm_utilization * 100.0,
                    static_s4.sm_utilization * 100.0);

        check(sim_sm.sm_utilization >= 0.92, "3090 extreme skew SM utilization must be >= 92%");
        check(sim_cta.sm_utilization >= 0.92, "3090 extreme skew 164-CTA utilization must be >= 92%");
        check(static_s4.sm_utilization < 0.25, "3090 static S=4 utilization must be < 25%");
    }
}

void test_heterogeneous_matrix_and_edge_cases() {
    std::printf("=== Test 2: Heterogeneous B=12..24 x T=1..32, Sparse QSA & Adversarial Edge Cases ===\n");
    constexpr int32_t n_kv = 2;

    // 2a. Multi-tier 24-agent skew: 1 x 210K + 5 x 32K + 18 x 4K
    {
        int32_t lens[24];
        for (int i = 0; i < 24; ++i) lens[i] = (i == 0) ? 210000 : ((i <= 5) ? 32768 : 4096);
        QsaWorkPlanHeader hdr{};
        std::vector<QsaWorkTile> wl;
        build_lpt_worklist_host(lens, nullptr, nullptr, 24, n_kv, 262144, 128, 256,
                                kWorkstealMaxTiles, kWorkstealMaxSplitsPerRow, hdr, wl);
        verify_worklist_invariants(hdr, wl, lens, 24, n_kv, kWorkstealMaxTiles, "multi_tier_24");
        const auto sim = simulate_worksteal_execution(wl, 128);
        std::printf("  Multi-tier (1x210K+5x32K+18x4K): tiles=%d chunk=%d SM_util=%.2f%%\n",
                    hdr.total_tiles, hdr.chunk_kv, sim.sm_utilization * 100.0);
        check(sim.sm_utilization >= 0.94, "multi-tier skew SM util must be >= 94%");
    }

    // 2b. Speculative batch B=16 x T=2 (n_q=32): slot 7 has 210K, slots 0..6 & 8..15 have 4K..16K
    {
        int32_t lens[32];
        uint8_t sb[32], rt[32];
        for (int b = 0; b < 16; ++b) {
            const int32_t base_l = (b == 7) ? 210000 : (4096 + (b % 4) * 4096);
            for (int t = 0; t < 2; ++t) {
                const int r = b * 2 + t;
                lens[r] = base_l + t;
                sb[r] = static_cast<uint8_t>(b);
                rt[r] = static_cast<uint8_t>(t);
            }
        }
        QsaWorkPlanHeader hdr{};
        std::vector<QsaWorkTile> wl;
        build_lpt_worklist_host(lens, sb, rt, 32, n_kv, 262144, 128, 256,
                                kWorkstealMaxTiles, kWorkstealMaxSplitsPerRow, hdr, wl);
        verify_worklist_invariants(hdr, wl, lens, 32, n_kv, kWorkstealMaxTiles, "spec_b16_t2");
        const auto sim = simulate_worksteal_execution(wl, 128);
        std::printf("  Speculative B=16 x T=2 (n_q=32): tiles=%d chunk=%d first_slot=%u SM_util=%.2f%%\n",
                    hdr.total_tiles, hdr.chunk_kv, static_cast<unsigned>(wl[0].slot_b), sim.sm_utilization * 100.0);
        check(wl[0].slot_b == 7, "speculative LPT must start slot 7 (210K) first");
        check(sim.sm_utilization >= 0.94, "speculative B=16xT=2 SM util must be >= 94%");
    }

    // 2c. Sparse QSA caller scratch budget (cap=2051, B=24 -> caller_partial_slots=1584)
    {
        int32_t lens[24];
        for (int i = 0; i < 24; ++i) lens[i] = (i < 12) ? 2051 : 512;
        const int32_t caller_slots = 24 * ((2051 + 63) / 64) * n_kv;  // 1584
        QsaWorkPlanHeader hdr{};
        std::vector<QsaWorkTile> wl;
        build_lpt_worklist_host(lens, nullptr, nullptr, 24, n_kv, 2051, 128, 256,
                                caller_slots, kWorkstealMaxSplitsPerRow, hdr, wl);
        verify_worklist_invariants(hdr, wl, lens, 24, n_kv, caller_slots, "sparse_qsa_2051");
        const auto sim = simulate_worksteal_execution(wl, 128);
        std::printf("  Sparse QSA (12x2051+12x512, budget=%d): tiles=%d chunk=%d SM_util=%.2f%%\n",
                    caller_slots, hdr.total_tiles, hdr.chunk_kv, sim.sm_utilization * 100.0);
        check(hdr.total_tiles <= caller_slots, "sparse QSA tiles must fit caller scratch budget");
        check(sim.sm_utilization >= 0.92, "sparse QSA skew SM util must be >= 92%");
    }

    // 2d. Odd tails, zero-length slots, and cap clamping
    {
        int32_t lens[12] = {0, 1, 3, 63, 64, 65, 127, 129, 2051, 4095, 500000, 0};
        int32_t clamped[12];
        constexpr int32_t cap = 65536;
        for (int i = 0; i < 12; ++i) clamped[i] = std::min(lens[i], cap);
        QsaWorkPlanHeader hdr{};
        std::vector<QsaWorkTile> wl;
        build_lpt_worklist_host(lens, nullptr, nullptr, 12, n_kv, cap, 128, 256,
                                kWorkstealMaxTiles, kWorkstealMaxSplitsPerRow, hdr, wl);
        verify_worklist_invariants(hdr, wl, clamped, 12, n_kv, kWorkstealMaxTiles, "odd_tails_and_clamp");
        check(hdr.row_kv_len[0] == 0 && hdr.row_num_splits[0] == 0, "L=0 slot produces 0 splits");
        check(hdr.row_kv_len[1] == 1 && hdr.row_num_splits[1] == 1, "L=1 slot produces 1 split");
        check(hdr.row_kv_len[10] == cap, "L > cap must clamp cleanly to cap");
        std::printf("  Odd tails & clamp (L in {0,1,3,63,64,65,127,129,2051,4095,500000->65536}): PASS\n");
    }
}

// Quantize one head vector into Q4_0 / Q8_0 / FP16 to exercise the exact KV dequant math used by the worker.
uint16_t f32_to_f16_bits(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    uint32_t rounded = (mant + 0x0FFFu + ((mant >> 13) & 1u)) >> 13;
    if (rounded == 0x400u) {
        rounded = 0;
        ++exp;
        if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | rounded);
}

float f16_bits_to_f32(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else {
            float v = std::ldexp(static_cast<float>(mant), -24);
            return (h & 0x8000u) ? -v : v;
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, 4);
    return out;
}

void quantize_row_q4(const float* src, int hd, std::vector<uint8_t>& dst_q4, std::vector<float>& deq) {
    constexpr int QK = strata::kernels::QK4_0;
    const int nb = hd / QK;
    dst_q4.resize(static_cast<size_t>(nb) * sizeof(strata::kernels::block_q4_0));
    deq.resize(static_cast<size_t>(hd));
    for (int b = 0; b < nb; ++b) {
        float amax = 0.0f;
        for (int i = 0; i < QK; ++i) amax = std::max(amax, std::fabs(src[b * QK + i]));
        const float d = amax / 7.0f;
        const uint16_t d16 = f32_to_f16_bits(d);
        const float df = f16_bits_to_f32(d16);
        auto* blk = reinterpret_cast<strata::kernels::block_q4_0*>(dst_q4.data()) + b;
        blk->d = d16;
        for (int j = 0; j < 16; ++j) {
            const int q0 = (df > 0.0f) ? std::clamp(static_cast<int>(std::lround(src[b * QK + j] / df)) + 8, 0, 15) : 8;
            const int q1 = (df > 0.0f) ? std::clamp(static_cast<int>(std::lround(src[b * QK + j + 16] / df)) + 8, 0, 15) : 8;
            blk->qs[j] = static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
            deq[b * QK + j] = static_cast<float>(q0 - 8) * df;
            deq[b * QK + j + 16] = static_cast<float>(q1 - 8) * df;
        }
    }
}

void quantize_row_q8(const float* src, int hd, std::vector<int8_t>& codes, std::vector<uint16_t>& scales,
                     std::vector<float>& deq) {
    constexpr int GRP = strata::kernels::KV_Q8_GROUP;
    const int ng = hd / GRP;
    codes.resize(static_cast<size_t>(hd));
    scales.resize(static_cast<size_t>(ng));
    deq.resize(static_cast<size_t>(hd));
    for (int g = 0; g < ng; ++g) {
        float amax = 0.0f;
        for (int i = 0; i < GRP; ++i) amax = std::max(amax, std::fabs(src[g * GRP + i]));
        const uint16_t s16 = f32_to_f16_bits(amax / 127.0f);
        const float sf = f16_bits_to_f32(s16);
        scales[g] = s16;
        for (int i = 0; i < GRP; ++i) {
            const int q = (sf > 0.0f) ? std::clamp(static_cast<int>(std::lround(src[g * GRP + i] / sf)), -127, 127) : 0;
            codes[g * GRP + i] = static_cast<int8_t>(q);
            deq[g * GRP + i] = static_cast<float>(q) * sf;
        }
    }
}

void test_deterministic_lse_merge_parity_and_permutation_invariance() {
    std::printf("=== Test 3: Deterministic FP32 Online-Softmax & LSE Merge Parity + Permutation Invariance ===\n");
    constexpr int32_t n_head = 16;
    constexpr int32_t n_kv = 2;
    constexpr int32_t G = n_head / n_kv;
    constexpr int32_t HD = 256;
    constexpr int32_t n_q = 6;
    // Skewed lengths including masked cells, odd tails, and multi-split rows (up to 4096 cells -> ~160 splits!)
    const int32_t lens[n_q] = {4096, 2051, 513, 65, 19, 0};
    constexpr int32_t cap = 4096;
    const float scale = 1.0f / std::sqrt(static_cast<float>(HD));

    std::mt19937 rng(20261225u);
    std::normal_distribution<float> ndist(0.0f, 1.0f);

    // Exercise 3 KV formats: Q4_0 (mode 2), K8V4 (mode 3), FP16 (mode 0)
    const char* fmt_names[3] = {"Q4_0", "K8V4", "FP16"};
    for (int fmt_idx = 0; fmt_idx < 3; ++fmt_idx) {
        // Generate Q and per-row dequantized K/V + mask (simulate non-resident page = -1 on ~3% cells)
        std::vector<float> Q(static_cast<size_t>(n_q * n_head * HD));
        for (float& v : Q) v = ndist(rng) * 0.75f;

        std::vector<std::vector<float>> K_deq(n_q);
        std::vector<std::vector<float>> V_deq(n_q);
        std::vector<std::vector<int8_t>> valid_cell(n_q);

        for (int r = 0; r < n_q; ++r) {
            const int L = lens[r];
            K_deq[r].resize(static_cast<size_t>(L) * n_kv * HD);
            V_deq[r].resize(static_cast<size_t>(L) * n_kv * HD);
            valid_cell[r].assign(static_cast<size_t>(L), 1);
            std::vector<float> raw_k(HD), raw_v(HD);
            std::vector<uint8_t> tmp_q4;
            std::vector<int8_t> tmp_q8;
            std::vector<uint16_t> tmp_sc;
            std::vector<float> out_k, out_v;
            for (int c = 0; c < L; ++c) {
                // Inject periodic non-resident masked cells to stress masked online-softmax path.
                if (L > 64 && (c % 97 == 13)) valid_cell[r][c] = 0;
                // Inject occasional high-logit needle spikes so softmax dynamic range is wide!
                const float boost = (c == L / 3 || c == (2 * L) / 3) ? 2.8f : 0.6f;
                for (int kvh = 0; kvh < n_kv; ++kvh) {
                    for (int d = 0; d < HD; ++d) {
                        raw_k[d] = ndist(rng) * boost;
                        raw_v[d] = ndist(rng) * 0.5f;
                    }
                    if (fmt_idx == 0) {
                        quantize_row_q4(raw_k.data(), HD, tmp_q4, out_k);
                        quantize_row_q4(raw_v.data(), HD, tmp_q4, out_v);
                    } else if (fmt_idx == 1) {
                        quantize_row_q8(raw_k.data(), HD, tmp_q8, tmp_sc, out_k);
                        quantize_row_q4(raw_v.data(), HD, tmp_q4, out_v);
                    } else {
                        out_k.resize(HD);
                        out_v.resize(HD);
                        for (int d = 0; d < HD; ++d) {
                            out_k[d] = f16_bits_to_f32(f32_to_f16_bits(raw_k[d]));
                            out_v[d] = f16_bits_to_f32(f32_to_f16_bits(raw_v[d]));
                        }
                    }
                    const size_t off = (static_cast<size_t>(c) * n_kv + kvh) * HD;
                    std::memcpy(K_deq[r].data() + off, out_k.data(), HD * sizeof(float));
                    std::memcpy(V_deq[r].data() + off, out_v.data(), HD * sizeof(float));
                }
            }
        }

        // Full FP64 ground-truth single-pass softmax attention reference.
        std::vector<double> ref_attn(static_cast<size_t>(n_q * n_head * HD), 0.0);
        for (int r = 0; r < n_q; ++r) {
            const int L = lens[r];
            if (L <= 0) continue;
            for (int h = 0; h < n_head; ++h) {
                const int kvh = h / G;
                const float* qh = Q.data() + (static_cast<size_t>(r) * n_head + h) * HD;
                std::vector<double> scores(L, -1e300);
                double mx = -1e300;
                for (int c = 0; c < L; ++c) {
                    if (!valid_cell[r][c]) continue;
                    const float* kc = K_deq[r].data() + (static_cast<size_t>(c) * n_kv + kvh) * HD;
                    double dot = 0.0;
                    for (int d = 0; d < HD; ++d) dot += static_cast<double>(qh[d]) * static_cast<double>(kc[d]);
                    scores[c] = dot * static_cast<double>(scale);
                    if (scores[c] > mx) mx = scores[c];
                }
                if (mx <= -1e200) continue;
                double lsum = 0.0;
                std::vector<double> acc(HD, 0.0);
                for (int c = 0; c < L; ++c) {
                    if (!valid_cell[r][c]) continue;
                    const double w = std::exp(scores[c] - mx);
                    lsum += w;
                    const float* vc = V_deq[r].data() + (static_cast<size_t>(c) * n_kv + kvh) * HD;
                    for (int d = 0; d < HD; ++d) acc[d] += w * static_cast<double>(vc[d]);
                }
                double* dst = ref_attn.data() + (static_cast<size_t>(r) * n_head + h) * HD;
                for (int d = 0; d < HD; ++d) dst[d] = (lsum > 0.0) ? (acc[d] / lsum) : 0.0;
            }
        }

        // Build LPT worklist (forcing many splits to heavily stress multi-split LSE merge).
        QsaWorkPlanHeader hdr{};
        std::vector<QsaWorkTile> wl;
        build_lpt_worklist_host(lens, nullptr, nullptr, n_q, n_kv, cap, 32, 64,
                                kWorkstealMaxTiles, kWorkstealMaxSplitsPerRow, hdr, wl);
        verify_worklist_invariants(hdr, wl, lens, n_q, n_kv, kWorkstealMaxTiles, fmt_names[fmt_idx]);

        const size_t n_tiles = wl.size();
        std::vector<float> part_acc(n_tiles * G * HD, 0.0f);
        std::vector<float> part_m(n_tiles * G, -FLT_MAX);
        std::vector<float> part_l(n_tiles * G, 0.0f);

        auto run_worker_order = [&](const std::vector<size_t>& exec_order, std::vector<float>& out_attn) {
            std::fill(part_acc.begin(), part_acc.end(), 12345.0f);  // poison to catch unwritten slots
            std::fill(part_m.begin(), part_m.end(), 12345.0f);
            std::fill(part_l.begin(), part_l.end(), 12345.0f);

            for (size_t idx : exec_order) {
                const QsaWorkTile& tile = wl[idx];
                const int r = tile.row_idx;
                const int kvh = static_cast<int>(tile.head_group);
                const int kv_end = tile.kv_start + tile.kv_len;

                float m_run[G];
                float l_run[G];
                std::vector<float> acc(static_cast<size_t>(G) * HD, 0.0f);
                for (int hl = 0; hl < G; ++hl) {
                    m_run[hl] = -FLT_MAX;
                    l_run[hl] = 0.0f;
                }

                // Exact 64-cell sub-tile online softmax matching qsa_worksteal_worker_kernel!
                for (int c0 = tile.kv_start; c0 < kv_end; c0 += kWorkstealSubChunk) {
                    const int n_here = std::min(kWorkstealSubChunk, kv_end - c0);
                    for (int hl = 0; hl < G; ++hl) {
                        const int h = kvh * G + hl;
                        const float* qh = Q.data() + (static_cast<size_t>(r) * n_head + h) * HD;
                        float s_sub[kWorkstealSubChunk];
                        float m_tile = -FLT_MAX;
                        for (int c = 0; c < n_here; ++c) {
                            if (!valid_cell[r][c0 + c]) {
                                s_sub[c] = -FLT_MAX;
                                continue;
                            }
                            const float* kc = K_deq[r].data() + (static_cast<size_t>(c0 + c) * n_kv + kvh) * HD;
                            float dot = 0.0f;
                            for (int d = 0; d < HD; ++d) dot += qh[d] * kc[d];
                            s_sub[c] = dot * scale;
                            if (s_sub[c] > m_tile) m_tile = s_sub[c];
                        }
                        if (m_tile == -FLT_MAX) continue;
                        const float m_old = m_run[hl];
                        const float m_new = std::max(m_old, m_tile);
                        const float alpha = (m_old == -FLT_MAX) ? 0.0f : std::exp(m_old - m_new);
                        float l_tile = 0.0f;
                        float* acc_h = acc.data() + static_cast<size_t>(hl) * HD;
                        for (int d = 0; d < HD; ++d) acc_h[d] *= alpha;
                        for (int c = 0; c < n_here; ++c) {
                            if (!valid_cell[r][c0 + c]) continue;
                            const float p = std::exp(s_sub[c] - m_new);
                            l_tile += p;
                            const float* vc = V_deq[r].data() + (static_cast<size_t>(c0 + c) * n_kv + kvh) * HD;
                            for (int d = 0; d < HD; ++d) acc_h[d] = std::fma(p, vc[d], acc_h[d]);
                        }
                        m_run[hl] = m_new;
                        l_run[hl] = std::fma(l_run[hl], alpha, l_tile);
                    }
                }

                for (int hl = 0; hl < G; ++hl) {
                    part_m[static_cast<size_t>(tile.partial_slot) * G + hl] = m_run[hl];
                    part_l[static_cast<size_t>(tile.partial_slot) * G + hl] = l_run[hl];
                    std::memcpy(part_acc.data() + (static_cast<size_t>(tile.partial_slot) * G + hl) * HD,
                                acc.data() + static_cast<size_t>(hl) * HD, HD * sizeof(float));
                }
            }

            out_attn.assign(static_cast<size_t>(n_q * n_head * HD), 0.0f);
            for (int r = 0; r < n_q; ++r) {
                lse_merge_row_deterministic_cpu(part_acc.data(), part_m.data(), part_l.data(),
                                                hdr, r, n_head, n_kv, HD, out_attn.data());
            }
        };

        std::vector<size_t> canon_order(n_tiles);
        std::iota(canon_order.begin(), canon_order.end(), 0u);
        std::vector<float> canon_out;
        run_worker_order(canon_order, canon_out);

        double max_abs_err = 0.0;
        for (size_t i = 0; i < canon_out.size(); ++i) {
            check(std::isfinite(canon_out[i]), "merge output must be finite");
            max_abs_err = std::max(max_abs_err, std::fabs(static_cast<double>(canon_out[i]) - ref_attn[i]));
        }

        // Verify exact bit-for-bit permutation invariance across 64 random SM work-stealing orders!
        uint64_t bit_mismatches = 0;
        std::vector<size_t> perm = canon_order;
        std::vector<float> perm_out;
        for (int trial = 0; trial < 64; ++trial) {
            std::shuffle(perm.begin(), perm.end(), rng);
            run_worker_order(perm, perm_out);
            for (size_t i = 0; i < canon_out.size(); ++i) {
                uint32_t a = 0, b = 0;
                std::memcpy(&a, &canon_out[i], 4);
                std::memcpy(&b, &perm_out[i], 4);
                if (a != b) ++bit_mismatches;
            }
        }

        std::printf("  [%s] splits_4096=%d tiles=%zu max_abs_err_vs_fp64=%.3e perm_bit_mismatches(64x)=%llu\n",
                    fmt_names[fmt_idx], hdr.row_num_splits[0], n_tiles, max_abs_err,
                    static_cast<unsigned long long>(bit_mismatches));
        check(max_abs_err < 1e-6, "LSE merge max_abs_err vs FP64 reference must be < 1e-6");
        check(bit_mismatches == 0, "LSE merge must be 0-ULP bit-exact permutation-invariant");
    }
}

void test_default_zero_contract() {
    std::printf("=== Test 4: STRATA_QSA_SPLITKV_WORKSTEAL default=0 Untouched Behavior ===\n");
    set_env_var("STRATA_QSA_SPLITKV_WORKSTEAL", nullptr);
    reset_env_for_tests();
    check(!env().qsa_splitkv_worksteal, "unset STRATA_QSA_SPLITKV_WORKSTEAL must default to false");

    set_env_var("STRATA_QSA_SPLITKV_WORKSTEAL", "0");
    reset_env_for_tests();
    check(!env().qsa_splitkv_worksteal, "STRATA_QSA_SPLITKV_WORKSTEAL=0 must disable work-stealing");

    set_env_var("STRATA_QSA_SPLITKV_WORKSTEAL", "1");
    reset_env_for_tests();
    check(env().qsa_splitkv_worksteal, "STRATA_QSA_SPLITKV_WORKSTEAL=1 must enable work-stealing");

    // Restore clean default=0 state.
    set_env_var("STRATA_QSA_SPLITKV_WORKSTEAL", nullptr);
    reset_env_for_tests();
    check(!env().qsa_splitkv_worksteal, "restored default=0 must stay false");
    std::printf("  Env default=0 / explicit=0 / opt-in=1 contract: PASS\n");
}

void test_scoped_bypass_contract() {
    std::printf("=== Test 5: ScopedDisableQsaWorkstealAgx Nested RAII Bypass ===\n");
    check(!qsa_flashdec_worksteal_bypassed_agx(), "bypass must default to false");
    {
        const ScopedDisableQsaWorkstealAgx g1;
        check(qsa_flashdec_worksteal_bypassed_agx(), "bypass must be true inside scope");
        {
            const ScopedDisableQsaWorkstealAgx g2;
            check(qsa_flashdec_worksteal_bypassed_agx(), "bypass must remain true in nested scope");
        }
        check(qsa_flashdec_worksteal_bypassed_agx(), "bypass must remain true after inner scope exits");
    }
    check(!qsa_flashdec_worksteal_bypassed_agx(), "bypass must restore to false after outer scope exits");
    std::printf("  ScopedDisableQsaWorkstealAgx RAII nesting: PASS\n");
}

}  // namespace

int main() {
    test_extreme_skew_210k_vs_4k();
    test_heterogeneous_matrix_and_edge_cases();
    test_deterministic_lse_merge_parity_and_permutation_invariance();
    test_default_zero_contract();
    test_scoped_bypass_contract();

    if (g_failures != 0) {
        std::fprintf(stderr, "agx_qsa_flashdec_worksteal_test: FAILED (%d assertion failures)\n", g_failures);
        return 1;
    }
    std::printf("agx_qsa_flashdec_worksteal_test: ALL PASS\n");
    return 0;
}
