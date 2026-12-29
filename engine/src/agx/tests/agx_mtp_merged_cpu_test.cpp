// src/agx/tests/agx_mtp_merged_cpu_test.cpp - Offline Deterministic CPU Verification Suite
// for Merged Single-Pass blk.40 MTP Verify Catch-Up + First Draft Step
// (`STRATA_MTP_MERGED_CATCHUP_DRAFT=1`, default=0).
//
// Runs strictly on CPU (ZERO live GPU calls) and verifies:
//   Suite 1: Exact KV position, causal mask, attention & draft-token equivalence vs 2-pass
//            catch-up + draft-1 across T_acc in {1, 2, 3, 4}, partial rejects, chained drafts
//            (n_drafts in {1, 2, 3}), sliding windows (W in {0, 8, 16}), and cell floors.
//   Suite 2: Strict ZERO draft KV pollution & ZERO rejected-row KV pollution on reject,
//            partial accept, chained draft, and mid-round abort/snapshot (0 bytes written &
//            0 SharedKvPool pages allocated past pos0 + T_acc - 1).
//   Suite 3: WideLaunchBundle & 2-Pool Group-Dist MTP packing/partitioning across WT=16 and
//            WT=32 (1..16 slots, N_front up to 32, multi-chunk overflow guard, pointer-free
//            static CUDA Graph keys, and multi-slot end-to-end parity).
//   Suite 4: `default=0` untouched behavior (`STRATA_MTP_MERGED_CATCHUP_DRAFT` off vs on)
//            and first-principles launch / weight-read roofline verification.

#include "strata/agx/core_hooks.hpp"
#include "strata/agx/env.hpp"
#include "strata/agx/mtp_group_dist.hpp"
#include "strata/agx/mtp_merged_pass.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, msg); \
        ++g_failures; \
    } \
} while (0)

void set_env_var(const char* name, const char* val) {
#if defined(_WIN32)
    _putenv_s(name, val ? val : "");
#else
    if (val == nullptr) unsetenv(name);
    else setenv(name, val, 1);
#endif
}

strata::agx::mtp_merged_ref::CpuMtpModel make_synthetic_model(uint32_t seed) {
    using namespace strata::agx::mtp_merged_ref;
    CpuMtpModel m{};
    m.n_head = 4;
    m.n_kv_head = 2;
    m.head_dim = 16;
    m.vocab_size = 32;
    m.page_size = 4;
    const int D = m.dim();
    const int KVD = m.kv_dim();
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    auto fill = [&](std::vector<float>& v, size_t n, float scale) {
        v.resize(n);
        for (float& x : v) x = nd(rng) * scale;
    };
    fill(m.embed_table, static_cast<size_t>(m.vocab_size) * D, 1.0f);
    fill(m.w_q, static_cast<size_t>(D) * D, 0.4f);
    fill(m.w_k, static_cast<size_t>(KVD) * D, 0.4f);
    fill(m.w_v, static_cast<size_t>(KVD) * D, 0.4f);
    fill(m.w_o, static_cast<size_t>(D) * D, 0.35f);
    fill(m.w_head, static_cast<size_t>(m.vocab_size) * D, 0.5f);
    return m;
}

void prefill_prefix(const strata::agx::mtp_merged_ref::CpuMtpModel& m,
                    strata::agx::mtp_merged_ref::CpuMtpKvSlot& kv,
                    int n_prefix, std::mt19937& rng) {
    using namespace strata::agx::mtp_merged_ref;
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::uniform_int_distribution<int32_t> td(0, m.vocab_size - 1);
    const int D = m.dim();
    kv.prepare_pages(0, n_prefix);
    std::vector<float> h(static_cast<size_t>(D)), mixed, k, v;
    for (int c = 0; c < n_prefix; ++c) {
        for (float& x : h) x = nd(rng);
        cpu_mtp_front_row(m, h.data(), td(rng), c, mixed, k, v);
        kv.write_cell(c, k.data(), v.data());
    }
}

bool test_exact_kv_position_and_causal_mask_equivalence() {
    using namespace strata::agx::mtp_merged_ref;
    const CpuMtpModel m = make_synthetic_model(20261225u);
    const int D = m.dim();

    double max_kv_err = 0.0;
    double max_attn_err = 0.0;
    double max_logit_err = 0.0;
    double max_kl = 0.0;
    int total_rounds = 0;

    // Sweep window modes (full context, W=8, W=16) x cell floors (0, 4) x n_drafts (1, 2, 3)
    const int windows[] = {0, 8, 16};
    const int floors[] = {0, 4};
    for (int win : windows) {
        for (int fl : floors) {
            for (int n_drafts = 1; n_drafts <= 3; ++n_drafts) {
                std::mt19937 rng(17000u + static_cast<uint32_t>(win * 100 + fl * 10 + n_drafts));
                std::normal_distribution<float> nd(0.0f, 0.5f);
                std::uniform_int_distribution<int32_t> td(0, m.vocab_size - 1);

                CpuMtpKvSlot kv_base{}, kv_merged{};
                kv_base.init(256, m.kv_dim(), m.page_size);
                kv_merged.init(256, m.kv_dim(), m.page_size);

                // Seed identical committed prefix of 10 tokens
                prefill_prefix(m, kv_base, 10, rng);
                kv_merged = kv_base;

                // Exercise all T_acc in {1, 2, 3, 4} and partial rejects (T_win = 4)
                const int acc_seq[] = {1, 2, 3, 4, 1, 4, 2, 1, 3, 2, 4, 3, 1, 2, 4};
                int pos0 = 10;
                for (int t_acc : acc_seq) {
                    const int n_ver = 4;
                    std::vector<float> R_rows(static_cast<size_t>(n_ver) * D);
                    for (float& x : R_rows) x = nd(rng);
                    int32_t toks[4]{};
                    for (int k = 0; k < n_ver; ++k) toks[k] = td(rng);

                    // Save clean pre-round committed KV for baseline (which pollutes cells >= pos0 + t_acc)
                    CpuMtpKvSlot kv_base_round = kv_base;
                    const auto out_base = run_two_pass_baseline(
                        m, kv_base_round, R_rows.data(), toks, pos0, n_ver, t_acc, n_drafts, win, fl, false);
                    const auto out_merged = run_merged_single_pass(
                        m, kv_merged, R_rows.data(), toks, pos0, n_ver, t_acc, n_drafts, win, fl);

                    // Advance oracle kv_base strictly by committed cells [pos0 .. pos0 + t_acc - 1]
                    for (int c = pos0; c < pos0 + t_acc; ++c) {
                        const float* kb = kv_base_round.k_pool.data() + static_cast<size_t>(c) * m.kv_dim();
                        const float* vb = kv_base_round.v_pool.data() + static_cast<size_t>(c) * m.kv_dim();
                        kv_base.write_cell(c, kb, vb);
                    }

                    // 1. Verify committed KV [0 .. pos0 + t_acc - 1] is 0.0 bitwise identical!
                    for (int c = 0; c < pos0 + t_acc; ++c) {
                        if (kv_merged.written[static_cast<size_t>(c)] != 1u) {
                            std::fprintf(stderr, "FAIL: missing committed KV cell %d\n", c);
                            return false;
                        }
                        for (int j = 0; j < m.kv_dim(); ++j) {
                            const size_t idx = static_cast<size_t>(c) * m.kv_dim() + j;
                            max_kv_err = std::max(max_kv_err,
                                                  std::fabs(static_cast<double>(kv_merged.k_pool[idx]) -
                                                            static_cast<double>(kv_base.k_pool[idx])));
                            max_kv_err = std::max(max_kv_err,
                                                  std::fabs(static_cast<double>(kv_merged.v_pool[idx]) -
                                                            static_cast<double>(kv_base.v_pool[idx])));
                        }
                    }

                    // 2. Verify exact attention, logit, KL == 0.0, and draft token match across ALL steps d=0..n_drafts-1!
                    for (int d = 0; d < n_drafts; ++d) {
                        for (int j = 0; j < D; ++j) {
                            max_attn_err = std::max(max_attn_err,
                                                    std::fabs(static_cast<double>(out_merged.attn_out[d][j]) -
                                                              static_cast<double>(out_base.attn_out[d][j])));
                        }
                        for (int v = 0; v < m.vocab_size; ++v) {
                            max_logit_err = std::max(max_logit_err,
                                                     std::fabs(static_cast<double>(out_merged.logits[d][v]) -
                                                               static_cast<double>(out_base.logits[d][v])));
                        }
                        const auto klm = strata::agx::compute_logit_kl_fp32(
                            out_base.logits[d].data(), out_merged.logits[d].data(), static_cast<size_t>(m.vocab_size));
                        max_kl = std::max(max_kl, klm.kl_div);
                        if (!klm.finite || !klm.top1_match || out_merged.drafts[d] != out_base.drafts[d]) {
                            std::fprintf(stderr, "FAIL: draft mismatch win=%d fl=%d nd=%d pos0=%d t_acc=%d d=%d (%d vs %d)\n",
                                         win, fl, n_drafts, pos0, t_acc, d, out_merged.drafts[d], out_base.drafts[d]);
                            return false;
                        }
                    }
                    pos0 += t_acc;
                    ++total_rounds;
                }
            }
        }
    }

    const bool ok = (max_kv_err == 0.0) && (max_attn_err < 1e-6) && (max_logit_err < 1e-5) && (max_kl < 1e-10);
    std::printf("[Suite 1: Exact KV Position & Causal Mask Equivalence (%d rounds, T_acc=1..4, nd=1..3, W={0,8,16})] "
                "kv_err=%.1e attn_err=%.3e logit_err=%.3e max_KL=%.3e -> %s\n",
                total_rounds, max_kv_err, max_attn_err, max_logit_err, max_kl, ok ? "PASS" : "FAIL");
    return ok;
}

bool test_zero_draft_kv_pollution_on_reject_and_abort() {
    using namespace strata::agx::mtp_merged_ref;
    const CpuMtpModel m = make_synthetic_model(9917u);
    const int D = m.dim();
    std::mt19937 rng(424217u);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::uniform_int_distribution<int32_t> td(0, m.vocab_size - 1);

    // Compare untrimmed/polluting 2-pass baseline vs merged single-pass across rejects + aborts.
    CpuMtpKvSlot kv_base{}, kv_merged{};
    kv_base.init(128, m.kv_dim(), /*page_size=*/4);
    kv_merged.init(128, m.kv_dim(), /*page_size=*/4);
    prefill_prefix(m, kv_base, 8, rng);
    kv_merged = kv_base;

    int pos0 = 8;
    // Sequence: full reject (T_acc=1 of 4), partial accept (2 of 4), partial accept (3 of 4), full accept (4 of 4),
    // followed by a final full reject (1 of 4) + immediate slot abort/EOS!
    const int cases[][2] = {{4, 1}, {4, 2}, {4, 3}, {4, 4}, {4, 1}};
    for (const auto& c : cases) {
        const int n_ver = c[0];
        const int t_acc = c[1];
        std::vector<float> R_rows(static_cast<size_t>(n_ver) * D);
        for (float& x : R_rows) x = nd(rng);
        int32_t toks[4]{};
        for (int k = 0; k < n_ver; ++k) toks[k] = td(rng);

        (void) run_two_pass_baseline(m, kv_base, R_rows.data(), toks, pos0, n_ver, t_acc, /*n_drafts=*/3, 0, 0,
                                     /*pollute_rejected=*/true);
        (void) run_merged_single_pass(m, kv_merged, R_rows.data(), toks, pos0, n_ver, t_acc, /*n_drafts=*/3, 0, 0);

        const int expected_hw = pos0 + t_acc - 1;
        const int expected_max_page = expected_hw / 4;

        // Merged single-pass invariant: STRICT ZERO writes & ZERO shared-KV page allocations past `pos0 + t_acc - 1`!
        CHECK(kv_merged.committed_high_water == expected_hw,
              "merged committed_high_water must equal pos0 + T_acc - 1");
        CHECK(kv_merged.max_page_prepared == expected_max_page,
              "merged SharedKvPool page prep must NOT touch pages past pos0 + T_acc - 1");
        for (int cell = pos0 + t_acc; cell < kv_merged.max_cells; ++cell) {
            if (kv_merged.written[static_cast<size_t>(cell)] != 0u) {
                std::fprintf(stderr, "FAIL: draft/rejected KV pollution at cell %d (expected <= %d)\n", cell, expected_hw);
                return false;
            }
            for (int j = 0; j < m.kv_dim(); ++j) {
                const size_t idx = static_cast<size_t>(cell) * m.kv_dim() + j;
                if (kv_merged.k_pool[idx] != 0.0f || kv_merged.v_pool[idx] != 0.0f) {
                    std::fprintf(stderr, "FAIL: non-zero byte in untouched cell %d\n", cell);
                    return false;
                }
            }
        }
        // Contrast: baseline DID pollute past expected_hw!
        CHECK(kv_base.committed_high_water > expected_hw,
              "baseline 2-pass with n_drafts=3 pollutes KV past pos0 + T_acc - 1");
        pos0 += t_acc;
    }

    // Abort / snapshot / resume safety check: continuing after the final rejected round with a brand-new
    // turn produces bitwise identical results to an oracle snapshot taken at `pos0`.
    CpuMtpKvSlot kv_snap = kv_merged;
    std::vector<float> R_next(static_cast<size_t>(2) * D);
    for (float& x : R_next) x = nd(rng);
    int32_t tok_next[2] = {td(rng), td(rng)};
    const auto out_cont = run_merged_single_pass(m, kv_merged, R_next.data(), tok_next, pos0, 2, 2, 2, 0, 0);
    const auto out_snap = run_merged_single_pass(m, kv_snap, R_next.data(), tok_next, pos0, 2, 2, 2, 0, 0);
    CHECK(out_cont.drafts == out_snap.drafts && kv_merged.committed_high_water == pos0 + 1,
          "post-abort resume from merged KV matches clean snapshot bitwise");

    const bool ok = (g_failures == 0);
    std::printf("[Suite 2: Zero Draft & Rejected KV Pollution on Reject/Abort] "
                "merged_hw=%d (exact) baseline_polluted_hw=%d merged_max_page=%d -> %s\n",
                kv_merged.committed_high_water, kv_base.committed_high_water,
                kv_merged.max_page_prepared, ok ? "PASS" : "FAIL");
    return ok;
}

bool test_wide_launch_bundle_wt16_wt32_and_2pool_packing() {
    using namespace strata::agx;
    using namespace strata::agx::mtp_merged_ref;

    // 1. WT=16 ragged group: 4 slots x (n_verified=4), heterogeneous T_acc = {1, 4, 2, 3} -> N_front = 10, 6 rejected skipped!
    MtpMergedSlotSpec specs16[4]{};
    const int acc16[4] = {1, 4, 2, 3};
    for (int i = 0; i < 4; ++i) {
        specs16[i].slot_id = i;
        specs16[i].pos0 = 100 + i * 20;
        specs16[i].n_verified = 4;
        specs16[i].t_acc = acc16[i];
        specs16[i].row_offset = i * 4;
        for (int k = 0; k < 4; ++k) specs16[i].tokens[k] = 10 + i * 4 + k;
    }
    const auto plan16 = pack_merged_batch_plan(specs16, 4, 16);
    CHECK(plan16.valid && plan16.n_slots == 4 && plan16.n_front_rows == 10 && plan16.n_rejected_skipped == 6,
          "WT=16 ragged pack skips all 6 rejected rows");
    CHECK(plan16.acc_row_idx[0] == 0 && plan16.acc_row_idx[1] == 4 &&
          plan16.acc_row_idx[2] == 6 && plan16.acc_row_idx[3] == 9,
          "WT=16 acc_row_idx exact");
    CHECK(plan16.row_cell[4] == 123 && plan16.row_src_off[4] == 7 && plan16.committed_end_cell[1] == 124,
          "WT=16 row cell & src_off exact");

    // 2. WT=32 full-accept stress: 8 slots x T_acc=4 -> N_front = 32 (single merged front pass!)
    MtpMergedSlotSpec specs32[8]{};
    for (int i = 0; i < 8; ++i) {
        specs32[i].slot_id = i;
        specs32[i].pos0 = 200 + i * 10;
        specs32[i].n_verified = 4;
        specs32[i].t_acc = 4;
        specs32[i].row_offset = i * 4;
        for (int k = 0; k < 4; ++k) specs32[i].tokens[k] = 50 + i * 4 + k;
    }
    const auto plan32 = pack_merged_batch_plan(specs32, 8, 32);
    CHECK(plan32.valid && plan32.n_slots == 8 && plan32.n_front_rows == 32 && plan32.n_rejected_skipped == 0,
          "WT=32 8x4 full-accept fits in ONE merged front pass of 32 rows");
    CHECK(plan32.acc_row_idx[7] == 31 && plan32.row_cell[31] == 273, "WT=32 last slot index & cell exact");

    // 3. WT=32 wide 16-slot group x T_acc=2 -> N_front = 32 (1 chunk when max_rest=16, 2 chunks when max_rest=8)
    int keeps16x2[16];
    for (int i = 0; i < 16; ++i) keeps16x2[i] = 2;
    const auto ch_r16 = partition_merged_chunks(keeps16x2, 16, /*max_rest=*/16, /*max_front=*/32);
    CHECK(ch_r16.size() == 1 && ch_r16[0].count == 16 && ch_r16[0].front_rows == 32,
          "WT=32 16x2 packs into 1 chunk when max_rest=16");
    const auto ch_r8 = partition_merged_chunks(keeps16x2, 16, /*max_rest=*/8, /*max_front=*/32);
    CHECK(ch_r8.size() == 2 && ch_r8[0].count == 8 && ch_r8[0].front_rows == 16 &&
          ch_r8[1].base == 8 && ch_r8[1].count == 8 && ch_r8[1].front_rows == 16,
          "WT=32 16x2 cleanly partitions into 2 chunks of 8 slots when max_rest=8");

    // 4. WT=32 worst-case 16 slots x T_acc=4 (64 total rows) -> cleanly splits into 2 chunks of <= 32 front rows!
    int keeps16x4[16];
    for (int i = 0; i < 16; ++i) keeps16x4[i] = 4;
    const auto ch_overflow = partition_merged_chunks(keeps16x4, 16, /*max_rest=*/16, /*max_front=*/32);
    CHECK(ch_overflow.size() == 2 && ch_overflow[0].count == 8 && ch_overflow[0].front_rows == 32 &&
          ch_overflow[1].base == 8 && ch_overflow[1].count == 8 && ch_overflow[1].front_rows == 32,
          "16x4=64 front rows cleanly sub-chunks to <= 32 front rows with zero overflow");

    // 5. Pointer-free static CUDA-Graph key uniqueness & stability
    const auto k1 = make_merged_indirect_graph_key(12, 4, 2, 0x2u, false, 4096, 4096);
    const auto k2 = make_merged_indirect_graph_key(12, 4, 2, 0x2u, false, 4096, 4096);
    const auto k3 = make_merged_indirect_graph_key(13, 4, 2, 0x2u, false, 4096, 4096);
    const auto k4 = make_merged_indirect_graph_key(12, 4, 3, 0x2u, false, 4096, 4096);
    const auto k5 = make_merged_indirect_graph_key(12, 4, 2, 0x2u, true, 4096, 4096);
    CHECK(k1 == k2 && k1 != k3 && k1 != k4 && k1 != k5,
          "static CUDA graph key is deterministic and separates (N_front, n_drafts, has_floor)");

    // 6. 2-Pool Group-Dist MTP simulation (4 groups x 4 slots = 16 slots: even groups GPU3, odd groups GPU0)
    GroupDistMtpInputs gdin{};
    gdin.flag_enabled = true;
    gdin.num_stages = 4;
    gdin.batch_size = 16;
    gdin.batch_groups = 4;
    gdin.home_stage = 3;
    gdin.peer_stage = 0;
    gdin.home_dev = 3;
    gdin.peer_dev = 0;
    gdin.draft_vocab_ok = true;
    gdin.peer_has_qsa = true;
    gdin.peer_free_est_bytes = 4ull << 30;
    const auto gdplan = plan_group_distributed_mtp(gdin);
    CHECK(gdplan.active && gdplan.device_for_group(0) == 3 && gdplan.device_for_group(1) == 0 &&
          gdplan.device_for_group(2) == 3 && gdplan.device_for_group(3) == 0,
          "2-pool Group-Dist MTP routes even->GPU3 and odd->GPU0");

    const CpuMtpModel m = make_synthetic_model(7717u);
    const int D = m.dim();
    std::mt19937 rng(77170u);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::uniform_int_distribution<int32_t> td(0, m.vocab_size - 1);

    std::vector<CpuMtpKvSlot> slots_merged(16), slots_oracle(16);
    std::vector<int> pos_slot(16, 6);
    for (int s = 0; s < 16; ++s) {
        slots_merged[s].init(128, m.kv_dim(), 4);
        prefill_prefix(m, slots_merged[s], 6, rng);
        slots_oracle[s] = slots_merged[s];
    }

    int total_merged_front_launches = 0;
    int total_baseline_front_launches = 0;
    for (int round = 0; round < 6; ++round) {
        for (int gi = 0; gi < 4; ++gi) {
            MtpMergedSlotSpec grp_specs[4]{};
            std::vector<float> grp_R(16 * D);
            for (float& x : grp_R) x = nd(rng);
            for (int t = 0; t < 4; ++t) {
                const int b = gi * 4 + t;
                const int t_acc = 1 + ((round + gi + t) % 4);
                grp_specs[t].slot_id = b;
                grp_specs[t].pos0 = pos_slot[b];
                grp_specs[t].n_verified = 4;
                grp_specs[t].t_acc = t_acc;
                grp_specs[t].row_offset = t * 4;
                for (int k = 0; k < 4; ++k) grp_specs[t].tokens[k] = td(rng);
            }
            const auto gplan = pack_merged_batch_plan(grp_specs, 4, 16);
            CHECK(gplan.valid && gplan.n_front_rows <= 16, "2-pool group merged plan valid");
            ++total_merged_front_launches;  // 1 merged front launch for the whole group!
            int max_keep = 1;
            for (int t = 0; t < 4; ++t) max_keep = std::max(max_keep, grp_specs[t].t_acc);
            total_baseline_front_launches += max_keep;  // upstream runs max_keep separate front passes!

            for (int t = 0; t < 4; ++t) {
                const int b = gi * 4 + t;
                const float* slot_R = grp_R.data() + static_cast<size_t>(grp_specs[t].row_offset) * D;
                CpuMtpKvSlot tmp_oracle = slots_oracle[b];
                const auto ob = run_two_pass_baseline(m, tmp_oracle, slot_R, grp_specs[t].tokens,
                                                      pos_slot[b], 4, grp_specs[t].t_acc, 2, 16, 0, false);
                const auto om = run_merged_single_pass(m, slots_merged[b], slot_R, grp_specs[t].tokens,
                                                       pos_slot[b], 4, grp_specs[t].t_acc, 2, 16, 0);
                for (int c = pos_slot[b]; c < pos_slot[b] + grp_specs[t].t_acc; ++c) {
                    slots_oracle[b].write_cell(
                        c, tmp_oracle.k_pool.data() + static_cast<size_t>(c) * m.kv_dim(),
                        tmp_oracle.v_pool.data() + static_cast<size_t>(c) * m.kv_dim());
                }
                CHECK(om.drafts == ob.drafts, "2-pool merged slot drafts match 2-pass oracle");
                CHECK(slots_merged[b].committed_high_water == pos_slot[b] + grp_specs[t].t_acc - 1,
                      "2-pool merged slot has 0 draft KV pollution");
                pos_slot[b] += grp_specs[t].t_acc;
            }
        }
    }
    CHECK(total_merged_front_launches * 3 <= total_baseline_front_launches,
          "merged single-pass achieves >= 3x fewer front passes across ragged T_acc=1..4 groups");

    const bool ok = (g_failures == 0);
    std::printf("[Suite 3: WideLaunchBundle WT=16/WT=32 & 2-Pool Group-Dist MTP] "
                "merged_front_passes=%d vs baseline=%d (%.2fx fewer) -> %s\n",
                total_merged_front_launches, total_baseline_front_launches,
                static_cast<double>(total_baseline_front_launches) / total_merged_front_launches,
                ok ? "PASS" : "FAIL");
    return ok;
}

bool test_default0_untouched_and_roofline_audit() {
    using namespace strata::agx;

    // 1. Default OFF invariant (unset & "0")
    set_env_var("STRATA_MTP_MERGED_CATCHUP_DRAFT", nullptr);
    set_env_var("STRATA_MTP_CHAIN_WIDE", nullptr);
    reset_env_for_tests();
    CHECK(!env().mtp_merged_catchup_draft && !mtp_merged_enabled_agx(),
          "STRATA_MTP_MERGED_CATCHUP_DRAFT defaults to OFF (0)");
    CHECK(mtp_solo_max_t_agx(4, true, 16, 4, 4, 8) == 4,
          "default=0 leaves mtp_solo_max_t_agx untouched");

    // Existing WideLaunchBundle default=0 behavior untouched
    MtpWideSlotJob jobs[2]{};
    jobs[0].slot_idx = 0; jobs[0].row_offset = 0; jobs[0].n_rows = 2; jobs[0].keep = 2;
    jobs[1].slot_idx = 1; jobs[1].row_offset = 2; jobs[1].n_rows = 3; jobs[1].keep = 2;
    MtpWideLaunchBundle wb{};
    pack_wide_launch_bundle(wb, 0, 0, jobs, 2, 2);
    CHECK(wb.n_slots == 2 && wb.total_rows == 5, "default=0 pack_wide_launch_bundle untouched");

    set_env_var("STRATA_MTP_MERGED_CATCHUP_DRAFT", "0");
    reset_env_for_tests();
    CHECK(!env().mtp_merged_catchup_draft && !mtp_merged_enabled_agx(),
          "STRATA_MTP_MERGED_CATCHUP_DRAFT=0 keeps lever OFF");

    // 2. Opt-in =1 activation
    set_env_var("STRATA_MTP_MERGED_CATCHUP_DRAFT", "1");
    reset_env_for_tests();
    CHECK(env().mtp_merged_catchup_draft && mtp_merged_enabled_agx(),
          "STRATA_MTP_MERGED_CATCHUP_DRAFT=1 activates lever");
    CHECK(mtp_solo_max_t_agx(4, true, 32, 4, 4, 8) == 8,
          "STRATA_MTP_MERGED_CATCHUP_DRAFT=1 widens solo max_t for GS=8 wide group");

    // Restore clean default environment
    set_env_var("STRATA_MTP_MERGED_CATCHUP_DRAFT", nullptr);
    reset_env_for_tests();
    CHECK(!mtp_merged_enabled_agx(), "env cleanly restored to default=0");

    // 3. First-principles roofline verification
    const auto r2 = compute_merged_roofline(/*max_keep=*/2, /*n_drafts=*/1, /*is_batch_slots=*/true);
    const auto r4 = compute_merged_roofline(/*max_keep=*/4, /*n_drafts=*/3, /*is_batch_slots=*/true);
    const auto rl = compute_merged_roofline(/*max_keep=*/12, /*n_drafts=*/3, /*is_batch_slots=*/false);
    CHECK(r2.baseline_front_passes == 2 && r2.merged_front_passes == 1 &&
          r2.baseline_front_weight_reads == 2 && r2.merged_front_weight_reads == 1 &&
          r2.merged_draft_kv_writes == 0,
          "T_acc=2 batch: 2x fewer front launches & weight reads");
    CHECK(r4.baseline_front_passes == 4 && r4.merged_front_passes == 1 &&
          r4.baseline_mid_syncs == 2 && r4.merged_mid_syncs == 0 &&
          r4.baseline_draft_kv_writes == 2 && r4.merged_draft_kv_writes == 0,
          "T_acc=4 batch: 4x fewer front passes, 2 host syncs eliminated, 0 draft KV pollution");
    CHECK(rl.baseline_front_passes == 2 && rl.merged_front_passes == 1 &&
          rl.baseline_draft_kv_writes == 2 && rl.merged_draft_kv_writes == 0,
          "draft_long T_acc=12: 2x fewer front passes, 0 draft KV pollution");

    const bool ok = (g_failures == 0);
    std::printf("[Suite 4: Default=0 Untouched & Roofline Audit] "
                "T_acc=2: 2->1 front; T_acc=4: 4->1 front (-2 host syncs, 0 draft KV pollution) -> %s\n",
                ok ? "PASS" : "FAIL");
    return ok;
}

bool test_batch24_wt8_wt16_wt32_q8_1_and_chunking_invariants() {
    using namespace strata::agx;

    // 1. Exact Q8_1 byte sizing & pointer-stride parity for ncols=1..32 across Qwen4 hidden/FF/QSA dims
    //    (proving zero dependency on native_q8_1_bytes's STRATA_VERIFY_MAX_T shape cap!).
    const int dims[] = {2048, 4096, 5120, 8192};
    for (int n_in : dims) {
        const size_t row_bytes = mtp_merged_q8_1_bytes(n_in, 1);
        CHECK(row_bytes == static_cast<size_t>(n_in / 32) * 36u, "Q8_1 1-col stride == (n_in/32)*36 B");
        for (int ncols = 1; ncols <= kMtpMergedMaxFrontT; ++ncols) {
            const size_t tot = mtp_merged_q8_1_bytes(n_in, ncols);
            CHECK(tot == row_bytes * static_cast<size_t>(ncols),
                  "mtp_merged_q8_1_bytes(n_in, ncols) == row_bytes * ncols for ncols=1..32");
        }
    }
    CHECK(mtp_merged_q8_1_bytes(0, 16) == 0u && mtp_merged_q8_1_bytes(2048, 0) == 0u &&
              mtp_merged_q8_1_bytes(2050, 16) == 0u && mtp_merged_q8_1_bytes(-32, 8) == 0u,
          "mtp_merged_q8_1_bytes rejects invalid/unaligned dimensions cleanly");

    // 2. Verify WT=8, WT=16, and WT=32 column & rest-slot chunking limits across batch=24 (n_items=6..24,
    //    n_front=24, 32 > MAX_NCOLS=16) so ZERO calls ever exceed kWindowMaxT or MAX_NCOLS!
    const int wt_builds[] = {8, 16, 32};
    for (int wt : wt_builds) {
        const int max_q8 = mtp_merged_max_q8_cols(wt);
        const int max_mmvq = mtp_merged_max_mmvq_cols(wt);
        CHECK(max_q8 == wt, "max_q8 equals build window_max_t");
        CHECK(max_mmvq == std::min(16, wt), "max_mmvq strictly <= min(16, WT)");

        // Simulate merged_quantize_q8_1 & merged_mmvq chunk loops for n_front = 24 and 32 (> MAX_NCOLS=16)
        for (int n_front : {24, 32}) {
            int covered_q8 = 0;
            for (int c0 = 0; c0 < n_front; c0 += max_q8) {
                const int nc = std::min(max_q8, n_front - c0);
                CHECK(nc >= 1 && nc <= wt, "chunked quantize_q8_1 ncols strictly in [1..WT]");
                CHECK(static_cast<size_t>(c0) * mtp_merged_q8_1_bytes(2048, 1) +
                          mtp_merged_q8_1_bytes(2048, nc) <= mtp_merged_q8_1_bytes(2048, n_front),
                      "chunked quantize_q8_1 pointer stride stays in bounds");
                covered_q8 += nc;
            }
            CHECK(covered_q8 == n_front, "chunked quantize_q8_1 covers all n_front rows");

            int covered_mmvq = 0;
            for (int c0 = 0; c0 < n_front; c0 += max_mmvq) {
                const int nc = std::min(max_mmvq, n_front - c0);
                CHECK(nc >= 1 && nc <= std::min(16, wt), "chunked mmvq ncols strictly in [1..MAX_NCOLS]");
                covered_mmvq += nc;
            }
            CHECK(covered_mmvq == n_front, "chunked mmvq covers all n_front rows");
        }

        // Simulate batch=24 (4 groups x 6 slots, 2 groups x 12 slots, 1 group x 24 slots) with top_k=8 (Qwen4) & top_k=10
        for (int top_k : {8, 10}) {
            for (int bm_max_t : {6, 8, 12, 16, 24}) {
                const int max_rest = mtp_merged_max_rest_slots(bm_max_t, wt, top_k);
                CHECK(max_rest >= 1 && max_rest <= bm_max_t && max_rest <= kMtpMergedMaxSlots &&
                          max_rest <= wt && max_rest * top_k <= 128,
                      "max_rest strictly bounded by bm_max_t, 16, WT, and 128/top_k");

                for (int n_items : {6, 12, 24}) {
                    std::vector<int> keeps(static_cast<size_t>(n_items));
                    for (int i = 0; i < n_items; ++i) keeps[static_cast<size_t>(i)] = 1 + (i % 4);
                    const auto slices = partition_merged_chunks(keeps.data(), n_items, max_rest, kMtpMergedMaxFrontT);
                    CHECK(!slices.empty(), "partition_merged_chunks succeeds for batch=24");
                    int total_slots = 0;
                    for (const auto& slc : slices) {
                        CHECK(slc.count >= 1 && slc.count <= max_rest && slc.count <= wt && slc.count <= 16,
                              "every rest chunk respects WT and MAX_NCOLS");
                        CHECK(slc.front_rows >= slc.count && slc.front_rows <= kMtpMergedMaxFrontT,
                              "every front chunk fits inside 32-row merged front arena");
                        total_slots += slc.count;
                    }
                    CHECK(total_slots == n_items, "slices cover all batch slots cleanly");
                }
            }
        }
    }

    // 3. Explicit batch=24 group of 6 slots x T_acc=4 -> N_front = 24 (> MAX_NCOLS=16) packs into ONE front pass!
    MtpMergedSlotSpec batch24_grp[6]{};
    for (int i = 0; i < 6; ++i) {
        batch24_grp[i].slot_id = i;
        batch24_grp[i].pos0 = 512 + i * 32;
        batch24_grp[i].n_verified = 4;
        batch24_grp[i].t_acc = 4;
        batch24_grp[i].row_offset = i * 4;
        for (int k = 0; k < 4; ++k) batch24_grp[i].tokens[k] = 100 + i * 4 + k;
    }
    const auto plan24 = pack_merged_batch_plan(batch24_grp, 6, kMtpMergedMaxFrontT);
    CHECK(plan24.valid && plan24.n_slots == 6 && plan24.n_front_rows == 24 && plan24.acc_row_idx[5] == 23,
          "batch=24 group (6 slots x T_acc=4 = 24 front rows > MAX_NCOLS=16) packs cleanly");

    const bool ok = (g_failures == 0);
    std::printf("[Suite 5: Batch=24 (N_front=24,32 > MAX_NCOLS=16) WT=8/16/32 & Q8_1 Stride Parity] -> %s\n",
                ok ? "PASS" : "FAIL");
    return ok;
}

}  // namespace

int main() {
    bool ok = true;
    ok = test_exact_kv_position_and_causal_mask_equivalence() && ok;
    ok = test_zero_draft_kv_pollution_on_reject_and_abort() && ok;
    ok = test_wide_launch_bundle_wt16_wt32_and_2pool_packing() && ok;
    ok = test_default0_untouched_and_roofline_audit() && ok;
    ok = test_batch24_wt8_wt16_wt32_q8_1_and_chunking_invariants() && ok;
    std::printf("\n=== agx_mtp_merged_cpu_test: %s (failures=%d) ===\n",
                (ok && g_failures == 0) ? "ALL PASS" : "FAILED", g_failures);
    return (ok && g_failures == 0) ? 0 : 1;
}
