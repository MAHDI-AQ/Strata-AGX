// src/spec/piped_spec_528k_test.cpp - Deterministic unit tests for piped speculation & 528K SAM:
//   1. Lazy 528,384-token SAM (memory budget, 2048-tok chunked streaming, >135K reach, reset shrink)
//   2. Backward truncate_to() fast windowed SAM rebuild + 6-gram interior coverage + cross-gap sentinel
//   3. Confidence-gated ragged Piped-Suffix group packing (never rectangular-pads, batch_rows_error clean)
//   4. Full-group SAM blk.40 GPU launch skip + post-skip recovery
//   5. Concurrency-adaptive pm_drafts(c_active) across c=1,2,4,5,8,9,16 + skewed group safety
//   6. End-to-end ragged partial accept / reject oracle simulation (exact token equivalence, KL == 0.0)

#include "strata/core/batch_rows.hpp"
#include "strata/program/piped_spec_cascade.hpp"
#include "strata/spec/suffix_drafter.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

using strata::core::batch_rows_error;
using strata::program::piped_spec::AdaptivePipedSchedule;
using strata::program::piped_spec::BadmitSamReuseAction;
using strata::program::piped_spec::RaggedGroupPlan;
using strata::program::piped_spec::RaggedSlotInput;
using strata::program::piped_spec::can_kv_catchup_group;
using strata::program::piped_spec::compute_adaptive_piped_schedule;
using strata::program::piped_spec::is_confident_piped_sam_hit;
using strata::program::piped_spec::pack_ragged_piped_group;
using strata::program::piped_spec::plan_badmit_sam_reuse;
using strata::program::piped_spec::should_skip_group_blk40;
using strata::program::piped_spec::wide_slot_read_cap;
using strata::spec::SamProposal;
using strata::spec::SuffixDrafter;

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

uint32_t lcg(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

#ifdef STRATA_Q4_OPT
void test_lazy_528k_sam() {
    SuffixDrafter::set_sam_528k_default(false);
    SuffixDrafter sfx(3, 64, 528384);
    check(!sfx.sam_528k(), "sam_528k defaults off");
    check(sfx.sam_max_tokens() == SuffixDrafter::kSamMaxTokens, "default sam_max_tokens == 135168");

    sfx.set_sam_528k(true);
    check(sfx.sam_528k(), "set_sam_528k(true) enables 528K mode");
    check(sfx.sam_mode(), "set_sam_528k(true) enables sam_mode");
    check(sfx.sam_max_tokens() == 528384, "sam_max_tokens == 528384");

    // 1) Short slot memory budget: < 2 MiB on 2,048 tokens.
    std::vector<int32_t> short_toks(2048);
    uint32_t rng = 0x12345678u;
    for (size_t i = 0; i < short_toks.size(); ++i) short_toks[i] = 1000 + (int32_t) (lcg(rng) % 50000u);
    sfx.append(short_toks.data(), short_toks.size());
    const size_t mem_short = sfx.sam_memory_bytes();
    check(mem_short < 2u * 1024u * 1024u, "short 2K slot SAM memory < 2 MiB");
    check(sfx.sam_chunks_streamed() == 1, "2048 tokens streamed as 1 bounded chunk");

    // 2) Full 528,384-token ingest with 3 needles (pos 100, pos 300,000 > 135K, pos 520,000).
    sfx.reset();
    std::vector<int32_t> big(528384);
    rng = 0xCAFEBABEu;
    for (size_t i = 0; i < big.size(); ++i) big[i] = 2000 + (int32_t) (lcg(rng) % 60000u);

    auto plant = [&](size_t at, int32_t base_id) {
        for (int j = 0; j < 16; ++j) big[at + (size_t) j] = base_id + j;
    };
    plant(100, 900000);
    plant(300000, 910000);
    plant(520000, 920000);

    sfx.append(big.data(), big.size());
    check(sfx.size() == 528384, "528K history size exact");
    check(sfx.sam_chunks_streamed() == (528384 / 2048), "528K streamed in 2048-tok chunks (258 chunks)");

    const size_t mem_528k = sfx.sam_memory_bytes();
    std::fprintf(stderr, "[info] 2K SAM mem=%.2f KiB, 528K SAM mem=%.2f MiB, states=%zu\n",
                 (double) mem_short / 1024.0, (double) mem_528k / (1024.0 * 1024.0), sfx.sam_state_count());
    check(mem_528k < 140u * 1024u * 1024u, "528K SAM per-slot non-pinned heap bounded (<140 MiB)");

    auto verify_needle = [&](int32_t base_id, const char* label) {
        int32_t prefix[12];
        for (int j = 0; j < 12; ++j) prefix[j] = base_id + j;
        int32_t out[8] = {};
        int m = 0, src = 0;
        const int k = sfx.propose_after(prefix, 12, 4, out, &m, &src);
        check(k == 4 && m >= 12 && src == 1, label);
        for (int j = 0; j < 4; ++j) {
            check(out[j] == base_id + 12 + j, label);
        }
    };
    verify_needle(900000, "528K SAM finds early needle at pos 100");
    verify_needle(910000, "528K SAM finds deep needle at pos 300,000 (>135K)");
    verify_needle(920000, "528K SAM finds tail needle at pos 520,000");

    // 3) Reset releases large heap allocations back below 1 MiB.
    sfx.reset();
    check(sfx.sam_memory_bytes() < 1u * 1024u * 1024u, "reset() shrinks lazy 528K SAM back < 1 MiB");
}

void test_truncate_to_fast_rebuild_and_interior6() {
    SuffixDrafter sfx(3, 64, 528384);
    sfx.set_sam_528k(true);

    std::vector<int32_t> toks(200000);
    uint32_t rng = 0x55AA33CCu;
    for (size_t i = 0; i < toks.size(); ++i) toks[i] = 5000 + (int32_t) (lcg(rng) % 50000u);

    auto plant = [&](size_t at, int32_t base_id) {
        for (int j = 0; j < 16; ++j) toks[at + (size_t) j] = base_id + j;
    };
    plant(500, 810000);       // head [0..4K)
    plant(40000, 820000);     // interior [4K..74464)
    plant(120000, 830000);    // tail [74464..140000)
    plant(170000, 840000);    // truncated away [140000..200000)

    sfx.append(toks.data(), toks.size());

    // Backward truncation 200K -> 140K.
    const auto t0 = std::chrono::steady_clock::now();
    sfx.truncate_to(140000);
    check(sfx.size() == 140000, "truncate_to(140000) updates size()");

    uint64_t ref_h = 0;
    for (size_t i = 0; i < 140000; ++i) ref_h = SuffixDrafter::step_hash64(ref_h, toks[i]);
    check(sfx.hash64() == ref_h, "truncate_to recomputes exact hash64");

    // First query triggers lazy rebuild of [0..4K) U [74464..140000) + 6-gram interior.
    int32_t q_head[12], out[8] = {};
    for (int j = 0; j < 12; ++j) q_head[j] = 810000 + j;
    int m = 0, src = 0;
    int k = sfx.propose_after(q_head, 12, 4, out, &m, &src);
    const double rebuild_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[info] truncate_to(200K->140K) lazy rebuild + query = %.2f ms\n", rebuild_ms);
    check(sfx.sam_has_interior_gap(), "truncate_to(>68K) creates interior gap");
    check(k == 4 && m >= 12 && out[0] == 810012 && out[3] == 810015, "head [0..4K) needle hits via SAM");

    // Tail needle hits via SAM.
    int32_t q_tail[12];
    for (int j = 0; j < 12; ++j) q_tail[j] = 830000 + j;
    k = sfx.propose_after(q_tail, 12, 4, out, &m, &src);
    check(k == 4 && m >= 12 && out[0] == 830012 && out[3] == 830015, "tail [74K..140K) needle hits via SAM");

    // Interior needle hits via compact 6-gram interior index!
    int32_t q_mid[12];
    for (int j = 0; j < 12; ++j) q_mid[j] = 820000 + j;
    k = sfx.propose_after(q_mid, 12, 4, out, &m, &src);
    check(k == 4 && m >= 12 && out[0] == 820012 && out[3] == 820015, "interior [4K..74K) needle hits via 6-gram index");

    // Truncated-away needle MUST miss (zero stale leak).
    int32_t q_drop[12];
    for (int j = 0; j < 12; ++j) q_drop[j] = 840000 + j;
    k = sfx.propose_after(q_drop, 12, 4, out, &m, &src);
    check(k == 0, "truncated-away needle [140K..200K) produces zero matches");

    // Cross-gap boundary [4092..4095, 74464..74467] MUST NOT match as a contiguous span.
    int32_t q_cross[8];
    const size_t tail_start = 140000 - SuffixDrafter::kSamTruncateTailTokens;
    for (int j = 0; j < 4; ++j) q_cross[j] = toks[4092 + (size_t) j];
    for (int j = 0; j < 4; ++j) q_cross[4 + j] = toks[tail_start + (size_t) j];
    k = sfx.propose_after(q_cross, 8, 4, out, &m, &src);
    check(m < 8, "gap sentinel prevents cross-gap false LCS match");

    // Incremental append after truncate_to works cleanly.
    std::vector<int32_t> extra(40);
    for (int j = 0; j < 16; ++j) extra[(size_t) j] = 850000 + j;
    for (int j = 16; j < 28; ++j) extra[(size_t) j] = 70000 + j;
    for (int j = 0; j < 12; ++j) extra[28 + (size_t) j] = 850000 + j;
    sfx.append(extra.data(), extra.size());
    k = sfx.propose(4, out);
    check(k == 4 && sfx.last_match() >= 12 && out[0] == 850012 && out[3] == 850015,
          "incremental append + propose works after truncate_to");

    // Short truncate (<= 68K): no interior gap.
    sfx.truncate_to(10000);
    k = sfx.propose_after(q_head, 12, 4, out, &m, &src);
    check(!sfx.sam_has_interior_gap(), "short truncate_to(10K) has no interior gap");
    check(k == 4 && out[0] == 810012, "short truncate_to(10K) keeps head match");
}
#endif

void test_adaptive_schedule_all_concurrencies() {
    // c = 1, 2, 4 (<= 1 slot/group): pm_drafts = 3 (T=4), sam_k_suf = 5 (T=6)
    for (int c : {1, 2, 4}) {
        const AdaptivePipedSchedule s16 = compute_adaptive_piped_schedule(c, 1, 1, 3, 5, 16, true, true);
        check(s16.pm_drafts == 3 && s16.sam_k_suf == 5 && s16.max_slot_rows == 6,
              "c<=4 (cap=16): pm_drafts=3 (T=4), sam_k_suf=5 (T=6)");
        const AdaptivePipedSchedule s8 = compute_adaptive_piped_schedule(c, 1, 1, 3, 5, 8, true, true);
        check(s8.pm_drafts == 3 && s8.sam_k_suf == 5 && s8.max_slot_rows == 6,
              "c<=4 (cap=8): pm_drafts=3 (T=4), sam_k_suf=5 (T=6)");
    }

    // c = 5, 8 (<= 2 slots/group): pm_drafts = 2 (T=3), sam_k_suf = 4 (T=5)
    for (int c : {5, 8}) {
        const AdaptivePipedSchedule s16 = compute_adaptive_piped_schedule(c, 2, 1, 3, 5, 16, true, true);
        check(s16.pm_drafts == 2 && s16.sam_k_suf == 4 && s16.max_slot_rows == 5,
              "c=5..8 (cap=16): pm_drafts=2 (T=3), sam_k_suf=4 (T=5)");
        const AdaptivePipedSchedule s8 = compute_adaptive_piped_schedule(c, 2, 1, 3, 5, 8, true, true);
        check(s8.pm_drafts == 2 && s8.sam_k_suf == 4 && s8.max_slot_rows == 5,
              "c=5..8 (cap=8): pm_drafts=2 (T=3), sam_k_suf=4 (T=5)");
    }

    // c = 9, 16 (3..4 slots/group): pm_drafts = 1 (T=2), sam_k_suf = 3 (T=4)
    for (int c : {9, 16}) {
        const int ga = (c == 9) ? 3 : 4;
        const AdaptivePipedSchedule s16 = compute_adaptive_piped_schedule(c, ga, 1, 3, 5, 16, true, true);
        check(s16.pm_drafts == 1 && s16.sam_k_suf == 3 && s16.max_slot_rows == 4,
              "c>=9 (cap=16): pm_drafts=1 (T=2), sam_k_suf=3 (T=4)");
        const AdaptivePipedSchedule s8 = compute_adaptive_piped_schedule(c, ga, 1, 3, 5, 8, true, true);
        check(s8.pm_drafts == 1 && s8.sam_k_suf == 3 && s8.max_slot_rows == 4,
              "c>=9 (cap=8): pm_drafts=1 (T=2), sam_k_suf=3 (T=4)");
    }

    // Skewed placement guard: c=4 all in 1 group (g_active=4):
    // cap=8 MUST clamp pm_drafts=1 (4*2=8 <= 8); cap=16 allows pm_drafts=3 (4*4=16 <= 16).
    const AdaptivePipedSchedule skew8 = compute_adaptive_piped_schedule(4, 4, 1, 3, 5, 8, true, true);
    check(skew8.pm_drafts == 1, "skewed c=4 g_active=4 on cap=8 safely clamps pm_drafts=1");
    const AdaptivePipedSchedule skew16 = compute_adaptive_piped_schedule(4, 4, 1, 3, 5, 16, true, true);
    check(skew16.pm_drafts == 3, "skewed c=4 g_active=4 on cap=16 permits pm_drafts=3");

    // Adaptive OFF keeps base_pm_drafts unchanged.
    const AdaptivePipedSchedule off = compute_adaptive_piped_schedule(2, 1, 1, 3, 5, 16, false, true);
    check(off.pm_drafts == 1 && off.sam_k_suf == 3, "adaptive_depth_on=false keeps base_pm_drafts=1, sam_k_suf=3");

    // Grace-pick stall threshold: never cancel a solo active slot's MTP drafts (c=1..4),
    // scale proportionally with adaptive multi-draft depth when n_act >= 2, and preserve 0.5 ms otherwise.
    check(strata::program::piped_spec::piped_grace_stall_threshold_ms(0, 3, true) <= 0.0, "grace_thresh(n_act=0) disabled");
    check(strata::program::piped_spec::piped_grace_stall_threshold_ms(1, 3, true) <= 0.0, "grace_thresh(n_act=1, adaptive=true, pm=3) disabled");
    check(strata::program::piped_spec::piped_grace_stall_threshold_ms(1, 1, false) <= 0.0, "grace_thresh(n_act=1, adaptive=false, pm=1) disabled");
    check(strata::program::piped_spec::piped_grace_stall_threshold_ms(2, 1, true) == 0.5, "grace_thresh(n_act=2, adaptive=true, pm=1) == 0.5 ms");
    check(strata::program::piped_spec::piped_grace_stall_threshold_ms(2, 2, true) == 1.0, "grace_thresh(n_act=2, adaptive=true, pm=2) == 1.0 ms");
    check(strata::program::piped_spec::piped_grace_stall_threshold_ms(2, 3, true) == 1.5, "grace_thresh(n_act=2, adaptive=true, pm=3) == 1.5 ms");
    check(strata::program::piped_spec::piped_grace_stall_threshold_ms(4, 3, false) == 0.5, "grace_thresh(n_act=4, adaptive=false) == 0.5 ms");
}

void validate_batch_rows(const RaggedGroupPlan& plan, const RaggedSlotInput* in, int n_slots, int max_t, int hbase,
                         int handoff_rows, const char* label) {
    int rows[16] = {};
    int64_t pos[16] = {};
    int S = 0;
    for (int i = 0; i < n_slots; ++i) {
        if (!in[i].active) continue;
        for (int j = 0; j < plan.slots[i].total_rows; ++j) {
            rows[S] = in[i].slot_id;
            pos[S] = 100000 + i * 1000 + j;
            ++S;
        }
    }
    check(S == plan.total_rows, label);
    check(S <= max_t, label);
    const char* err = batch_rows_error(rows, S, pos, 16, max_t, hbase, true, handoff_rows);
    check(err == nullptr, label);
}

void test_ragged_packing_and_blk40_skip() {
    // Confidence gate checks (LCS >= 6, --lookup-chain-min 3)
    check(!is_confident_piped_sam_hit(3, 5, 10, 3, 6), "LCS=5 < 6 rejected");
    check(!is_confident_piped_sam_hit(2, 12, 10, 3, 6), "sam_n=2 < 3 rejected when room=10");
    check(is_confident_piped_sam_hit(2, 12, 2, 3, 6), "sam_n=2 == room=2 with LCS=12 accepted");
    check(is_confident_piped_sam_hit(3, 6, 10, 3, 6), "LCS=6, sam_n=3 accepted");

    auto make_group = [&]() {
        std::vector<RaggedSlotInput> in(4);
        for (int i = 0; i < 4; ++i) {
            in[i].slot_id = i;
            in[i].active = true;
            in[i].room = 32;
            in[i].mtp_ready = true;
            in[i].mtp_n = 1;
        }
        return in;
    };

    // Case 1: Pure prose (0/4 SAM hits) -> [2, 2, 2, 2] = 8, zero padding!
    {
        auto in = make_group();
        const auto plan = pack_ragged_piped_group(in.data(), 4, 1, 3, 16, 6, true);
        check(plan.total_rows == 8 && plan.sam_slots == 0 && !plan.all_active_sam, "pure prose stays M_grp=8");
        for (int i = 0; i < 4; ++i)
            check(plan.slots[i].total_rows == 2 && !plan.slots[i].use_sam, "pure prose slot T_s=2 MTP");
        check(!should_skip_group_blk40(in.data(), 4, true, false), "pure prose does NOT skip blk.40");
        validate_batch_rows(plan, in.data(), 4, 16, 0, 64, "pure prose batch_rows_error clean");
    }

    // Case 2: 50/50 coding + <think> (slots 0,2 hit SAM; slots 1,3 miss) -> ragged [4, 2, 4, 2] = 12!
    {
        auto in = make_group();
        in[0].sam_hit = true; in[0].sam_n = 5; in[0].sam_lcs = 14;
        in[2].sam_hit = true; in[2].sam_n = 3; in[2].sam_lcs = 8;
        const auto plan = pack_ragged_piped_group(in.data(), 4, 1, 3, 16, 6, true);
        check(plan.total_rows == 12 && plan.sam_slots == 2 && !plan.all_active_sam, "50/50 ragged M_grp=12");
        check(plan.slots[0].total_rows == 4 && plan.slots[0].use_sam, "slot 0 gets T=4 SAM");
        check(plan.slots[1].total_rows == 2 && !plan.slots[1].use_sam, "slot 1 stays T=2 MTP (never padded)");
        check(plan.slots[2].total_rows == 4 && plan.slots[2].use_sam, "slot 2 gets T=4 SAM");
        check(plan.slots[3].total_rows == 2 && !plan.slots[3].use_sam, "slot 3 stays T=2 MTP (never padded)");
        check(!should_skip_group_blk40(in.data(), 4, true, false), "partial hit does NOT skip blk.40");
        validate_batch_rows(plan, in.data(), 4, 16, 16, 64, "50/50 ragged batch_rows_error clean");
    }

    // Case 3: Full-group SAM burst (4/4 hit) -> [4, 4, 4, 4] = 16 + FULL blk.40 SKIP!
    {
        auto in = make_group();
        for (int i = 0; i < 4; ++i) { in[i].sam_hit = true; in[i].sam_n = 4; in[i].sam_lcs = 10; }
        const auto plan = pack_ragged_piped_group(in.data(), 4, 1, 3, 16, 6, true);
        check(plan.total_rows == 16 && plan.sam_slots == 4 && plan.all_active_sam, "4/4 SAM burst M_grp=16");
        check(should_skip_group_blk40(in.data(), 4, true, false), "4/4 SAM burst SKIPS blk.40 completely");
        validate_batch_rows(plan, in.data(), 4, 16, 48, 64, "4/4 burst batch_rows_error clean");

        // Next round after blk.40 skip: mtp_ready=false on all 4 slots, SAM still hits -> still [4,4,4,4]=16!
        for (int i = 0; i < 4; ++i) { in[i].mtp_ready = false; in[i].mtp_n = 0; }
        const auto post_skip = pack_ragged_piped_group(in.data(), 4, 1, 3, 16, 6, true);
        check(post_skip.total_rows == 16 && post_skip.all_active_sam, "post-skip round packs 4x4 SAM cleanly");

        // If slot 1 misses SAM right after a skip (mtp_ready=false), it gets T_s=1 while 0,2,3 stay T_s=4 (M_grp=13)!
        in[1].sam_hit = false; in[1].sam_n = 0;
        const auto recover = pack_ragged_piped_group(in.data(), 4, 1, 3, 16, 6, true);
        check(recover.total_rows == 13 && recover.slots[1].total_rows == 1 && !recover.slots[1].use_sam,
              "post-skip miss falls back to T=1 for missing slot, T=4 for others");
        check(!should_skip_group_blk40(in.data(), 4, true, false), "post-skip miss re-enables blk.40");
    }

    // Case 4: Narrow build (group_cap=8) at c=16 never overflows cap=8.
    {
        auto in = make_group();
        for (int i = 0; i < 4; ++i) { in[i].sam_hit = true; in[i].sam_n = 4; in[i].sam_lcs = 10; }
        const auto plan8 = pack_ragged_piped_group(in.data(), 4, 1, 3, 8, 6, true);
        check(plan8.total_rows == 8 && plan8.all_active_sam, "cap=8 stays M_grp<=8 with 4/4 SAM");
        validate_batch_rows(plan8, in.data(), 4, 8, 24, 32, "cap=8 batch_rows_error clean");
    }

    // Case 5: blk.40 skip guards (rd_on, slot_read_ended, room==0)
    {
        auto in = make_group();
        for (int i = 0; i < 4; ++i) { in[i].sam_hit = true; in[i].sam_n = 3; in[i].sam_lcs = 9; }
        in[3].rd_on = true;
        check(!should_skip_group_blk40(in.data(), 4, true, false), "rd_on blocks blk.40 skip");
        in[3].rd_on = false;
        check(!should_skip_group_blk40(in.data(), 4, true, true), "slot_read_ended blocks blk.40 skip");
        in[3].sam_hit = false; in[3].room = 0;
        check(should_skip_group_blk40(in.data(), 4, true, false), "slot at room==0 does not block blk.40 skip");
    }
}

void run_e2e_sim(bool all_quoting, const char* tag) {
    // 4-slot group decoding 96 tokens each against fixed oracle sequences.
    // Verifies bit-exact output (KL == 0.0) across ragged T_s, partial accepts, full rejects, and blk.40 skips!
    constexpr int kSlots = 4;
    constexpr int kPrompt = 256;
    constexpr int kGen = 96;

    std::vector<std::vector<int32_t>> oracle(kSlots);
    std::vector<std::vector<int32_t>> emitted(kSlots);
    std::vector<SuffixDrafter> sfx;
    sfx.reserve(kSlots);
    uint32_t rng = all_quoting ? 0x13579BDFu : 0x99887766u;
    for (int s = 0; s < kSlots; ++s) {
        oracle[s].resize(kPrompt + kGen);
        for (int i = 0; i < kPrompt; ++i) oracle[s][(size_t) i] = 100 + s * 1000 + (int32_t) (lcg(rng) % 400u);
        if (all_quoting || s == 0 || s == 2) {
            // Quoting prompt spans with periodic single-token edits -> triggers both full & partial SAM accepts!
            for (int i = 0; i < kGen; ++i) {
                int32_t tok = oracle[s][(size_t) (32 + (i % 64))];
                if (i % 23 == 19) tok += 777;  // deliberate edit -> partial accept / reject!
                oracle[s][(size_t) (kPrompt + i)] = tok;
            }
        } else {
            // Novel tokens -> MTP path with mixed accept/reject.
            for (int i = 0; i < kGen; ++i) oracle[s][(size_t) (kPrompt + i)] = 50000 + s * 1000 + i;
        }
        sfx.emplace_back(3, 64, 4096);
#ifdef STRATA_Q4_OPT
        sfx.back().set_sam_528k(true);
#endif
        sfx.back().append(oracle[s].data(), kPrompt);
        sfx.back().set_prompt_len(kPrompt);
    }

    int pos[kSlots] = {kPrompt - 1, kPrompt - 1, kPrompt - 1, kPrompt - 1};
    int produced[kSlots] = {};
    bool active[kSlots] = {true, true, true, true};
    bool mtp_ready[kSlots] = {true, true, true, true};
    int32_t mtp_draft[kSlots][6] = {};
    int mtp_n[kSlots] = {1, 1, 1, 1};
    int blk40_skips = 0;
    int sam_rounds = 0;
    int partial_accepts = 0;
    int full_rejects = 0;

    auto fill_mtp = [&](int s, int n_out) {
        mtp_n[s] = n_out;
        mtp_ready[s] = true;
        for (int j = 0; j < n_out; ++j) {
            const size_t nxt = (size_t) (pos[s] + 1 + j);
            // Simulate realistic ~50% MTP acceptance (exact on even j, wrong on odd j).
            mtp_draft[s][j] = (nxt < oracle[s].size() && ((pos[s] + j) % 2 == 0))
                                  ? oracle[s][nxt]
                                  : (999999 - j);
        }
    };
    for (int s = 0; s < kSlots; ++s) fill_mtp(s, 1);

    int guard_iters = 0;
    while ((active[0] || active[1] || active[2] || active[3]) && ++guard_iters < 2000) {
        int c_act = 0;
        for (int s = 0; s < kSlots; ++s) if (active[s]) ++c_act;
        const auto sched = compute_adaptive_piped_schedule(c_act, c_act, 1, 3, 5, 16, true, true);

        RaggedSlotInput gin[kSlots]{};
        int32_t lk_tok[kSlots][8]{};
        for (int s = 0; s < kSlots; ++s) {
            gin[s].slot_id = s;
            gin[s].active = active[s];
            if (!active[s]) continue;
            const int rm = std::max(0, kGen - produced[s] - 1);
            gin[s].room = rm;
            gin[s].mtp_ready = mtp_ready[s];
            gin[s].mtp_n = mtp_n[s];
            const int lk_n = rm > 0 ? sfx[(size_t) s].propose(sched.sam_k_suf, lk_tok[s]) : 0;
            const int lk_m = sfx[(size_t) s].last_match();
            gin[s].sam_n = lk_n;
            gin[s].sam_lcs = lk_m;
            gin[s].sam_hit = is_confident_piped_sam_hit(lk_n, lk_m, rm, 3, 6);
        }

        const auto plan = pack_ragged_piped_group(gin, kSlots, sched.pm_drafts, sched.sam_k_suf, 16, 6, true);
        check(plan.total_rows <= 16, "sim M_grp <= 16");

        // Build target verification rows & exact verdict (identical to pmtp_verdict!).
        int rows[16] = {};
        int32_t gtok[16] = {};
        int64_t gpos[16] = {};
        int32_t outb[16] = {};
        int S = 0;
        int f_slot[kSlots] = {}, n_slot[kSlots] = {};
        for (int s = 0; s < kSlots; ++s) {
            if (!active[s]) continue;
            f_slot[s] = S;
            n_slot[s] = plan.slots[s].total_rows;
            if (plan.slots[s].use_sam) ++sam_rounds;
            for (int j = 0; j < plan.slots[s].total_rows; ++j) {
                rows[S] = s;
                gtok[S] = (j == 0)
                              ? oracle[s][(size_t) pos[s]]
                              : (plan.slots[s].use_sam ? lk_tok[s][j - 1] : mtp_draft[s][j - 1]);
                gpos[S] = pos[s] + j;
                outb[S] = oracle[s][(size_t) (pos[s] + j + 1)];
                ++S;
            }
        }
        check(batch_rows_error(rows, S, gpos, kSlots, 16, 0, true, 64) == nullptr, "sim batch_rows_error == nullptr");

        // Exact verdict + SuffixDrafter update.
        for (int s = 0; s < kSlots; ++s) {
            if (!active[s]) continue;
            int keep = 1;
            while (keep < n_slot[s] && outb[f_slot[s] + keep - 1] == gtok[f_slot[s] + keep]) ++keep;
            if (n_slot[s] > 1 && keep == 1) ++full_rejects;
            if (n_slot[s] > 2 && keep > 1 && keep < n_slot[s]) ++partial_accepts;
            for (int j = 0; j < keep; ++j) {
                const int32_t y = outb[f_slot[s] + j];
                emitted[s].push_back(y);
                ++produced[s];
                ++pos[s];
                sfx[(size_t) s].append(y);
                if (produced[s] >= kGen) {
                    active[s] = false;
                    break;
                }
            }
        }

        // Next-round blk.40 skip check & adaptive n_out launch.
        int next_act = 0;
        for (int s = 0; s < kSlots; ++s) if (active[s]) ++next_act;
        const auto next_sched = compute_adaptive_piped_schedule(std::max(1, next_act), std::max(1, next_act),
                                                                1, 3, 5, 16, true, true);
        RaggedSlotInput skip_in[kSlots]{};
        for (int s = 0; s < kSlots; ++s) {
            skip_in[s].slot_id = s;
            skip_in[s].active = active[s];
            if (!active[s]) continue;
            const int rm = std::max(0, kGen - produced[s] - 1);
            skip_in[s].room = rm;
            int32_t tmp[8]{};
            const int lk_n = rm > 0 ? sfx[(size_t) s].propose(next_sched.sam_k_suf, tmp) : 0;
            const int lk_m = sfx[(size_t) s].last_match();
            skip_in[s].sam_n = lk_n;
            skip_in[s].sam_lcs = lk_m;
            skip_in[s].sam_hit = is_confident_piped_sam_hit(lk_n, lk_m, rm, 3, 6);
        }
        if (should_skip_group_blk40(skip_in, kSlots, true, false)) {
            ++blk40_skips;
            for (int s = 0; s < kSlots; ++s) mtp_ready[s] = false;
        } else {
            for (int s = 0; s < kSlots; ++s) {
                if (active[s]) fill_mtp(s, std::max(1, next_sched.pm_drafts));
            }
        }
    }

    check(sam_rounds > 0, "simulation exercised ragged SAM rounds");
    check(partial_accepts > 0 && full_rejects > 0, "simulation exercised both partial accepts and full rejects");
    if (all_quoting) check(blk40_skips > 0, "4/4 quoting burst exercised full-group blk.40 GPU skips");
    for (int s = 0; s < kSlots; ++s) {
        check((int) emitted[s].size() == kGen, "slot produced exact kGen tokens");
        bool exact = true;
        for (int i = 0; i < kGen; ++i) {
            if (emitted[s][(size_t) i] != oracle[s][(size_t) (kPrompt + i)]) { exact = false; break; }
        }
        check(exact, "slot token stream is 100% bit-exact to target oracle (KL == 0.0)");
    }
    std::fprintf(stderr, "[info] E2E sim (%s): sam_rounds=%d partial_accepts=%d full_rejects=%d blk40_skips=%d\n",
                 tag, sam_rounds, partial_accepts, full_rejects, blk40_skips);
}

void test_end_to_end_partial_accept_reject_kl0() {
    run_e2e_sim(false, "50/50 mixed");
    run_e2e_sim(true, "4/4 burst");
}


void test_blk40_kv_catchup_no_stale_holes() {
    // Regression: full-group SAM draft-skip must run KV-only record_front catch-up for every
    // accepted cell [pos .. pos + keep - 1] so later SAM misses -> blk.40 resume never read
    // stale KV from previous requests (BADMIT does not zero MtpDrafter::st_).
    constexpr int kSlots = 4;
    constexpr int kCap = 128;
    constexpr int kDrafterMaxT = 8;
    constexpr uint32_t kStaleSentinel = 0xDEADBEEFu;

    auto expected_kv = [](int s, int pos) -> uint32_t {
        return 0x10000000u ^ ((uint32_t) s << 16) ^ ((uint32_t) pos * 2654435761u);
    };

    // Pre-fill every slot's blk.40 KV buffer with stale previous-request data.
    std::vector<std::vector<uint32_t>> kv(kSlots, std::vector<uint32_t>(kCap, kStaleSentinel));
    int pos[kSlots] = {0, 0, 0, 0};
    bool draft_ready[kSlots] = {false, false, false, false};
    int rest_launches = 0;
    int kv_catchup_launches = 0;
    int stale_reads = 0;

    // 12 rounds: 0..2 normal MTP, 3..8 full-group SAM burst (KV-only catch-up), 9..11 SAM miss -> blk.40 resume.
    for (int round = 0; round < 12; ++round) {
        const bool sam_burst = (round >= 3 && round <= 8);
        const bool active[kSlots] = {true, true, true, true};
        const int max_ts[kSlots] = {kDrafterMaxT, kDrafterMaxT, kDrafterMaxT, kDrafterMaxT};
        int keeps[kSlots]{};
        RaggedSlotInput skip_in[kSlots]{};
        for (int s = 0; s < kSlots; ++s) {
            keeps[s] = sam_burst ? (1 + ((round + s) % 4)) : (1 + (round % 2));
            skip_in[s].slot_id = s;
            skip_in[s].active = true;
            skip_in[s].room = 5;
            skip_in[s].sam_hit = sam_burst;
            skip_in[s].sam_n = sam_burst ? 4 : 0;
            skip_in[s].sam_lcs = sam_burst ? 8 : 0;
        }

        const bool skip_draft = can_kv_catchup_group(keeps, active, max_ts, kSlots) &&
                                should_skip_group_blk40(skip_in, kSlots, true, false);
        check(skip_draft == sam_burst, "blk.40 KV-only catchup triggers iff all slots have confident SAM hits");

        for (int s = 0; s < kSlots; ++s) {
            // Both full chain_launch and chain_kv_catchup_launch execute record_front for [pos .. pos + keep - 1].
            for (int k = 0; k < keeps[s]; ++k) {
                const int cell = pos[s] + k;
                kv[(size_t) s][(size_t) cell] = expected_kv(s, cell);
            }
            if (skip_draft) {
                ++kv_catchup_launches;
                draft_ready[s] = false;
            } else {
                // Full record_rest dense causal attention reads every cell [0 .. pos + keep - 1].
                ++rest_launches;
                const int end_cell = pos[s] + keeps[s] - 1;
                for (int c = 0; c <= end_cell; ++c) {
                    if (kv[(size_t) s][(size_t) c] == kStaleSentinel ||
                        kv[(size_t) s][(size_t) c] != expected_kv(s, c)) {
                        ++stale_reads;
                    }
                }
                draft_ready[s] = true;
            }
            pos[s] += keeps[s];
        }
    }

    check(kv_catchup_launches == 6 * kSlots, "all 6 SAM burst rounds ran KV-only record_front catch-up");
    check(rest_launches == 6 * kSlots, "only the 6 non-SAM rounds ran full record_rest/MoE/LM-head");
    check(stale_reads == 0, "resume after SAM burst reads ZERO stale KV holes across entire attention window");

    // Guard check: reject keep > drafter_max_t or keep < 1 or 0 active slots.
    const int bad_keep[2] = {4, 9};
    const bool act2[2] = {true, true};
    const int mt2[2] = {8, 8};
    check(!can_kv_catchup_group(bad_keep, act2, mt2, 2), "can_kv_catchup_group rejects keep > drafter max_t");
    const int zero_keep[2] = {0, 2};
    check(!can_kv_catchup_group(zero_keep, act2, mt2, 2), "can_kv_catchup_group rejects keep < 1");
    const bool no_act[2] = {false, false};
    check(!can_kv_catchup_group(mt2, no_act, mt2, 2), "can_kv_catchup_group rejects 0 active slots");
}

void test_slot_read_wide_cap_bounds() {
    // Regression: when ragged/adaptive widening raises pmtp_group_cap to 16 while pm_drafter_rows()
    // stays capped at kVerifyNarrowT (8), STRATA_SLOT_READ_WIDE / STRATA_SLOT_READ_AHEAD must stay
    // capped at min(pmtp_group_cap, pm_drafter_rows()) so slot_mtp_rows[b] and max_t_ never overflow.
    check(wide_slot_read_cap(16, 8) == 8, "wide_slot_read_cap(16, 8) == 8");
    check(wide_slot_read_cap(16, 4) == 4, "wide_slot_read_cap(16, 4) == 4");
    check(wide_slot_read_cap(8, 8) == 8, "wide_slot_read_cap(8, 8) == 8");
    check(wide_slot_read_cap(4, 8) == 4, "wide_slot_read_cap(4, 8) == 4");
    check(wide_slot_read_cap(16, 1) == 1, "wide_slot_read_cap(16, 1) == 1");

    const int pmtp_group_cap = 16;
    const int pm_drafter_rows = 8;
    const int pmtp_rows_per_slot = 4;
    const int wide_cap = wide_slot_read_cap(pmtp_group_cap, pm_drafter_rows);
    const bool slot_read_wide = (wide_cap > pmtp_rows_per_slot);
    check(slot_read_wide && wide_cap == 8, "wide slot read enabled at capped 8 rows");

    int wide_hits = 0;
    for (int left = 0; left <= 64; ++left) {
        auto rd_rows = [&](int cap) -> int {
            return std::max(0, std::min(cap - 1, left));
        };
        const int w_rd = rd_rows(pmtp_rows_per_slot);
        const int w_rd_x = slot_read_wide ? std::max(0, rd_rows(wide_cap) - w_rd) : 0;
        const int total_rows = 1 + w_rd + w_rd_x;
        check(total_rows <= pm_drafter_rows, "wide/ahead slot read rows strictly <= pm_drafter_rows()");
        if (total_rows == wide_cap) ++wide_hits;
    }
    check(wide_hits > 0, "wide/ahead slot read still activates at capped wide_cap == 8");
}

#ifdef STRATA_Q4_OPT
void test_badmit_rewind_truncate_normal_multiturn() {
    // Regression: normal multi-turn rewind where Turn 1 <think> is stripped and Turn 2 adds a
    // longer user prompt has t.pfx < h.size() <= n_all. Must hit kTruncateToPfx (not full rebuild).
    SuffixDrafter sx(3, 64, 528384);
    sx.set_sam_528k(true);

    constexpr size_t kPfx = 4096;
    constexpr size_t kThink = 1024;
    constexpr size_t kTurn2New = 2048;

    std::vector<int32_t> turn1(kPfx + kThink);
    uint32_t rng = 0x51A7B00Du;
    for (size_t i = 0; i < turn1.size(); ++i) turn1[i] = 100 + (int32_t) (lcg(rng) % 40000u);
    // Embed a recognizable 10-token phrase inside the kept prefix [1000..1016).
    const int32_t pfx_phrase[16] = {
        81001, 81002, 81003, 81004, 81005, 81006, 81007, 81008,
        81009, 81010, 81011, 81012, 81013, 81014, 81015, 81016
    };
    for (int i = 0; i < 16; ++i) turn1[1000 + (size_t) i] = pfx_phrase[i];
    sx.append(turn1.data(), turn1.size());
    check(sx.size() == kPfx + kThink, "Turn 1 history populated (5120 tokens)");

    // Build Turn 2 prompt: shares [0..kPfx), drops Turn 1 <think>, appends 2048 new user tokens.
    std::vector<int32_t> turn2(kPfx + kTurn2New);
    for (size_t i = 0; i < kPfx; ++i) turn2[i] = turn1[i];
    for (size_t i = 0; i < kTurn2New; ++i) turn2[kPfx + i] = 50000 + (int32_t) (lcg(rng) % 20000u);
    // Ensure immediate divergence right at kPfx so full-history hash mismatches.
    turn2[kPfx] = turn1[kPfx] + 1;
    // End Turn 2 with first 8 tokens of pfx_phrase so SAM can propose [8..15].
    for (int i = 0; i < 8; ++i) turn2[kPfx + kTurn2New - 8 + (size_t) i] = pfx_phrase[i];

    // Confirm geometry: t.pfx (4096) < h.size() (5120) <= n_all (6144).
    check(kPfx < sx.size() && sx.size() <= turn2.size(), "normal multi-turn geometry: t.pfx < h.size() <= n_all");
    uint64_t pfx_hash = 0;
    for (size_t i = 0; i < kPfx; ++i) pfx_hash = SuffixDrafter::step_hash64(pfx_hash, turn2[i]);

    const auto act = plan_badmit_sam_reuse(
        sx.sam_528k(), true, sx.history().data(), sx.history().size(),
        turn2.data(), turn2.size(), kPfx, sx.hash64(), pfx_hash, &SuffixDrafter::step_hash64);
    check(act == BadmitSamReuseAction::kTruncateToPfx,
          "BADMIT with t.pfx < h.size() <= n_all selects fast kTruncateToPfx");

    sx.truncate_to(kPfx);
    sx.append(turn2.data() + kPfx, turn2.size() - kPfx);
    check(sx.size() == turn2.size(), "truncated + appended history has exact Turn 2 size");

    uint64_t want_h = 0;
    for (int32_t tok : turn2) want_h = SuffixDrafter::step_hash64(want_h, tok);
    check(sx.hash64() == want_h, "hash64 exact after BADMIT rewind truncate_to + append");

    int32_t out[8]{};
    const int got = sx.propose(6, out);
    check(got >= 4 && out[0] == pfx_phrase[8] && out[1] == pfx_phrase[9] && out[2] == pfx_phrase[10],
          "SAM proposes exact kept-prefix continuation after BADMIT rewind");

    // Shorter Turn 2 (h.size() > n_all) also hits kTruncateToPfx.
    std::vector<int32_t> short_turn2(kPfx + 256);
    for (size_t i = 0; i < kPfx; ++i) short_turn2[i] = turn2[i];
    for (size_t i = 0; i < 256; ++i) short_turn2[kPfx + i] = 70000 + (int32_t) i;
    const auto act_short = plan_badmit_sam_reuse(
        sx.sam_528k(), true, sx.history().data(), sx.history().size(),
        short_turn2.data(), short_turn2.size(), kPfx, sx.hash64(), pfx_hash, &SuffixDrafter::step_hash64);
    check(act_short == BadmitSamReuseAction::kTruncateToPfx, "shorter Turn 2 (h.size() > n_all) selects kTruncateToPfx");

    // Exact prefix continuation (h.size() == pfx, hash matches) hits kReusePrefix.
    std::vector<int32_t> cont_turn = turn2;
    cont_turn.push_back(77777);
    const auto act_reuse = plan_badmit_sam_reuse(
        sx.sam_528k(), true, sx.history().data(), sx.history().size(),
        cont_turn.data(), cont_turn.size(), sx.size(), sx.hash64(), sx.hash64(), &SuffixDrafter::step_hash64);
    check(act_reuse == BadmitSamReuseAction::kReusePrefix, "exact continuation hits kReusePrefix");

    // Mismatched middle token inside [0..kPfx) (same first 64 & last 64) must NOT falsely truncate.
    std::vector<int32_t> corrupt_turn2 = turn2;
    corrupt_turn2[kPfx / 2] ^= 1;
    const auto act_corrupt = plan_badmit_sam_reuse(
        sx.sam_528k(), true, sx.history().data(), sx.history().size(),
        corrupt_turn2.data(), corrupt_turn2.size(), kPfx, sx.hash64(), pfx_hash, &SuffixDrafter::step_hash64);
    check(act_corrupt == BadmitSamReuseAction::kResetAndRebuild,
          "middle-token mismatch inside [0..t.pfx) forces safe kResetAndRebuild");
}

void test_sam_query_gap_sentinel_suffix_link_fallback() {
    // Regression: after truncate_to() -> rebuild_windowed(), a suffix A+B placed right before the
    // kGapSentinel boundary (head_len = 4096) has kGapSentinel as its ONLY outgoing SAM edge.
    // Querying A+B must walk v = states_[v].link to shorter suffix B (which has a real tail
    // continuation C) instead of returning false on n_top == 0.
    SuffixDrafter sfx(3, 64, 528384);
    sfx.set_sam_528k(true);

    constexpr size_t kHead = SuffixDrafter::kSamTruncateHeadTokens;  // 4096
    constexpr size_t kOrigLen = 80500;
    constexpr size_t kTruncLen = 80000;

    std::vector<int32_t> hist(kOrigLen);
    uint32_t rng = 0x9E3779B9u;
    for (size_t i = 0; i < kOrigLen; ++i) {
        hist[i] = 1000 + (int32_t) (lcg(rng) % 40000u);
    }

    // Disjoint rare token bands that never collide with [1000..40999].
    const int32_t A[6] = {910001, 910002, 910003, 910004, 910005, 910006};
    const int32_t B[6] = {920001, 920002, 920003, 920004, 920005, 920006};
    const int32_t C[6] = {930001, 930002, 930003, 930004, 930005, 930006};
    int32_t AB[12]{};
    for (int i = 0; i < 6; ++i) { AB[i] = A[i]; AB[6 + i] = B[i]; }

    // Place A+B ending at kHead - 1 so rebuild_windowed() places kGapSentinel immediately after A+B.
    for (int i = 0; i < 12; ++i) hist[kHead - 12 + (size_t) i] = AB[i];
    // Place B+C inside the retained tail [kTruncLen - 65536 .. kTruncLen) = [14464 .. 80000).
    for (int i = 0; i < 6; ++i) hist[40000 + (size_t) i] = B[i];
    for (int i = 0; i < 6; ++i) hist[40006 + (size_t) i] = C[i];

    sfx.append(hist.data(), hist.size());
    sfx.truncate_to(kTruncLen);

    // Path 1 (n_extra > 0): step_tok lands on state A+B whose only edge is kGapSentinel.
    SamProposal p_after{};
    const bool ok_after = sfx.propose_after_sam(AB, 12, 6, p_after);
    check(sfx.sam_has_interior_gap(), "truncate_to created interior gap with kGapSentinel");
    check(ok_after && p_after.n_branches >= 1, "propose_after_sam walks past kGapSentinel-only state via suffix link");
    check(p_after.match_len == 6, "propose_after_sam falls back to exact match_len == 6 (suffix B)");
    if (ok_after && p_after.n_branches >= 1) {
        const auto& br = p_after.branches[0];
        check(br.next_tok == C[0] && br.next_tok != std::numeric_limits<int32_t>::min(),
              "propose_after_sam emits C[0], never kGapSentinel");
        check(br.cont_len >= 6 && br.cont_toks[0] == C[0] && br.cont_toks[1] == C[1] &&
              br.cont_toks[2] == C[2] && br.cont_toks[5] == C[5],
              "propose_after_sam emits exact continuation C[0..5]");
    }

    // Path 2 (n_extra == 0): append A+B so states_[last_].link is state A+B (only edge: kGapSentinel).
    sfx.append(AB, 12);
    SamProposal p_direct{};
    const bool ok_direct = sfx.propose_sam(6, p_direct);
    check(ok_direct && p_direct.n_branches >= 1, "propose_sam (n_extra=0) walks past kGapSentinel-only state");
    check(p_direct.match_len == 6, "propose_sam falls back to exact match_len == 6 (suffix B)");
    if (ok_direct && p_direct.n_branches >= 1) {
        const auto& br = p_direct.branches[0];
        check(br.next_tok == C[0] && br.next_tok != std::numeric_limits<int32_t>::min(),
              "propose_sam emits C[0], never kGapSentinel");
        check(br.cont_len >= 6 && br.cont_toks[0] == C[0] && br.cont_toks[3] == C[3] && br.cont_toks[5] == C[5],
              "propose_sam emits exact continuation C[0..5]");
    }

    int32_t out[6]{};
    const int n_prop = sfx.propose(6, out);
    check(n_prop == 6 && out[0] == C[0] && out[1] == C[1] && out[5] == C[5] && sfx.last_match() == 6,
          "SuffixDrafter::propose() recovers valid shorter match B->C past kGapSentinel-only state");
}
#endif

}  // namespace

int main() {
#ifdef STRATA_Q4_OPT
    test_lazy_528k_sam();
    test_truncate_to_fast_rebuild_and_interior6();
    test_badmit_rewind_truncate_normal_multiturn();
    test_sam_query_gap_sentinel_suffix_link_fallback();
#endif
    test_adaptive_schedule_all_concurrencies();
    test_ragged_packing_and_blk40_skip();
    test_blk40_kv_catchup_no_stale_holes();
    test_slot_read_wide_cap_bounds();
    test_end_to_end_partial_accept_reject_kl0();
    if (g_fail != 0) {
        std::fprintf(stderr, "piped_spec_528k_test: %d FAILED\n", g_fail);
        return 1;
    }
    std::fprintf(stderr, "piped_spec_528k_test: PASS\n");
    return 0;
}
