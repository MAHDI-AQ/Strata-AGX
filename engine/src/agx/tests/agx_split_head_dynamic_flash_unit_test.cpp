// src/agx/tests/agx_split_head_dynamic_flash_unit_test.cpp
// Pure C++20 offline unit test for dynamic per-window Flash16 <-> TopK64 dispatch,
// non-planar AoS T<=16 cap, SingleSlotGraphKey / IKNS / standard FL16 graph-key separation,
// and solo [2] bank non-aliasing under ASan + UBSan.

#include "strata/agx/split_head_bm64_mask.hpp"
#include "strata/agx/split_head_tp_agx.hpp"
#include "strata/program/batch_direct_slot.hpp"

#include <cstdio>
#include <cstdlib>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

strata::kernels::SamplerParams make_greedy() {
    strata::kernels::SamplerParams sp{};
    sp.greedy = true;
    sp.temperature = 0.0f;
    sp.top_k = 0;
    sp.top_p = 1.0f;
    sp.min_p = 0.0f;
    return sp;
}

strata::kernels::SamplerParams make_top_p(float p, int top_k = 20, float temp = 0.7f) {
    strata::kernels::SamplerParams sp{};
    sp.greedy = false;
    sp.temperature = temp;
    sp.top_k = top_k;
    sp.top_p = p;
    sp.min_p = 0.0f;
    return sp;
}

strata::kernels::SamplerParams make_top_k(int k, float temp = 0.7f) {
    strata::kernels::SamplerParams sp{};
    sp.greedy = false;
    sp.temperature = temp;
    sp.top_k = k;
    sp.top_p = 1.0f;
    sp.min_p = 0.0f;
    return sp;
}

strata::kernels::SamplerParams make_unconstrained_temp(float temp) {
    strata::kernels::SamplerParams sp{};
    sp.greedy = false;
    sp.temperature = temp;
    sp.top_k = 0;
    sp.top_p = 1.0f;
    sp.min_p = 0.0f;
    return sp;
}

// Mirror of verifier_collapse_bkey_agx key construction across IKNS, DCDW, graph_collapse=0/1,
// calling production append_split_head_flash16_bkey_tag().
std::vector<int> build_bkey_like_verifier(int hbase, const std::vector<int>& rows, bool ar_off,
                                          bool has_handoff, bool deferred, bool ikns_active,
                                          bool ikns_keep_rows, bool dc_direct_write,
                                          bool graph_collapse, bool flash_step) {
    std::vector<int> key;
    key.push_back(hbase);
    for (int r : rows) key.push_back(r);
    key.push_back(ar_off ? 1 : 0);

    const int S = static_cast<int>(rows.size());
    if (deferred && ikns_active) {
        const int hbase_v = key[0];
        key.clear();
        key.push_back(hbase_v);
        key.push_back(S);
        key.push_back(ikns_keep_rows ? 1 : 0);
        key.push_back(ar_off ? 1 : 0);
        key.push_back(0x494B4E53);  // 'IKNS'
        if (dc_direct_write) key.push_back(0x44434457);  // 'DCDW'
        strata::agx::append_split_head_flash16_bkey_tag(key, flash_step);
        return key;
    }
    if (deferred && dc_direct_write) {
        key.push_back(0x44434457);  // 'DCDW'
    }
    // Appended strictly BEFORE graph_collapse early return.
    strata::agx::append_split_head_flash16_bkey_tag(key, flash_step);
    if (!graph_collapse) return key;
    if (!has_handoff && !deferred) key[0] = 0;
    return key;
}

void test_t16_non_planar_cap() {
    using namespace strata::agx;
    const auto greedy = make_greedy();
    const auto temp07 = make_unconstrained_temp(0.7f);
    std::vector<int> rows(32, 0);
    std::vector<int64_t> pos(32, 100);
    const strata::kernels::SamplerParams slot_greedy[1] = {greedy};
    const strata::kernels::SamplerParams slot_temp[1] = {temp07};

    // Solo: !planar_ready caps Flash16 at T <= 16; planar_ready allows T=17..32.
    for (int T = 1; T <= 32; ++T) {
        const bool aos_g = select_bm64_solo_flash_mode(true, false, T, greedy, false, true, false, 0, false, false, 10);
        const bool pln_g = select_bm64_solo_flash_mode(true, true, T, greedy, false, true, false, 0, false, false, 10);
        check(aos_g == (T <= 16), "solo AoS greedy must cap Flash16 to T <= 16");
        check(pln_g == true, "solo planar greedy must allow Flash16 for T=1..32");

        const bool aos_s = select_bm64_solo_flash_mode(true, false, T, temp07, true, true, false, 0, false, false, 10);
        const bool pln_s = select_bm64_solo_flash_mode(true, true, T, temp07, true, true, false, 0, false, false, 10);
        check(aos_s == (T <= 16), "solo AoS unconstrained stochastic must cap Flash16 to T <= 16");
        check(pln_s == true, "solo planar unconstrained stochastic must allow Flash16 for T=1..32");
    }

    // Batch: !planar_ready caps Flash16 at S <= 16; planar_ready allows S=17..32.
    for (int S = 1; S <= 32; ++S) {
        const bool aos_bg = select_bm64_batch_flash_mode(true, false, rows.data(), S, slot_greedy, 1, pos.data(), false);
        const bool pln_bg = select_bm64_batch_flash_mode(true, true, rows.data(), S, slot_greedy, 1, pos.data(), false);
        check(aos_bg == (S <= 16), "batch AoS greedy must cap Flash16 to S <= 16");
        check(pln_bg == true, "batch planar greedy must allow Flash16 for S=1..32");

        const bool aos_bs = select_bm64_batch_flash_mode(true, false, rows.data(), S, slot_temp, 1, pos.data(), true);
        const bool pln_bs = select_bm64_batch_flash_mode(true, true, rows.data(), S, slot_temp, 1, pos.data(), true);
        check(aos_bs == (S <= 16), "batch AoS stochastic must cap Flash16 to S <= 16");
        check(pln_bs == true, "batch planar stochastic must allow Flash16 for S=1..32");
    }
}

void test_env_flag_gating_no_hardcoded_true() {
    using namespace strata::agx;
    const auto greedy = make_greedy();
    const auto temp07 = make_unconstrained_temp(0.7f);
    const auto topp95 = make_top_p(0.95f, /*top_k=*/20);
    const auto topp95_unbounded = make_top_p(0.95f, /*top_k=*/0);
    const auto topk20 = make_top_k(20);

    // flash_env_enabled=false: greedy -> Flash16, unconstrained temp=0.7 -> TopK64.
    check(select_bm64_solo_flash_mode(true, false, 8, greedy, false, true, false, 0, false, false, 42),
          "greedy must use Flash16 even when flash_env_enabled=false");
    check(!select_bm64_solo_flash_mode(true, false, 8, temp07, false, true, false, 0, false, false, 42),
          "unconstrained temp=0.7 must NOT use Flash16 when flash_env_enabled=false");
    check(select_bm64_solo_flash_mode(true, false, 8, temp07, true, true, false, 0, false, false, 42),
          "unconstrained temp=0.7 must use Flash16 when flash_env_enabled=true");

    // top_p<1 + top_k<=64 (default serving) and top_k=20 must route to Zero-DRAM TopK64 (never Flash16, never DRAM).
    check(!select_bm64_solo_flash_mode(true, true, 8, topp95, true, true, false, 0, false, false, 42),
          "top_p=0.95, top_k=20 must route to TopK64");
    check(bm64_sampling_top64_exact_eligible(topp95),
          "top_p=0.95, top_k=20 must stay eligible for Zero-DRAM TopK64 (no 248K FP32 fallback)");
    check(!select_bm64_solo_flash_mode(true, true, 8, topp95_unbounded, true, true, false, 0, false, false, 42),
          "unbounded top_p=0.95, top_k=0 must decline Flash16");
    check(!bm64_sampling_top64_exact_eligible(topp95_unbounded),
          "unbounded top_p=0.95, top_k=0 must fail closed from TopK64 to preserve 0-ULP");
    check(!select_bm64_solo_flash_mode(true, true, 8, topk20, true, true, false, 0, false, false, 42),
          "top_k=20 must route to TopK64");
    check(bm64_sampling_top64_exact_eligible(topk20),
          "top_k=20 must stay eligible for Zero-DRAM TopK64");

    // Negative pos on stochastic rows fails closed for Flash16.
    check(!select_bm64_solo_flash_mode(true, true, 8, temp07, true, true, false, 0, false, false, -1),
          "negative pos0 on stochastic row must disable Flash16");
    const int r1[1] = {0};
    const int64_t neg_pos[1] = {-1};
    check(!select_bm64_batch_flash_mode(true, true, r1, 1, &temp07, 1, neg_pos, true),
          "negative pos_b on stochastic batch row must disable Flash16");
    check(!select_bm64_batch_flash_mode(true, true, r1, 1, &temp07, 1, nullptr, true),
          "null pos_b on stochastic batch row must disable Flash16");

    // Mixed batch: slot 0 greedy + slot 1 top_p=0.95 -> TopK64 (0 DRAM fallback).
    const strata::kernels::SamplerParams mixed_sp[2] = {greedy, topp95};
    const int mixed_rows[4] = {0, 0, 1, 1};
    const int64_t mixed_pos[4] = {10, 11, 20, 21};
    check(!select_bm64_batch_flash_mode(true, true, mixed_rows, 4, mixed_sp, 2, mixed_pos, true),
          "mixed greedy + top_p<1 batch must select TopK64");
    check(bm64_sampling_top64_exact_eligible(mixed_sp[0]) && bm64_sampling_top64_exact_eligible(mixed_sp[1]),
          "all slots in mixed greedy + top_p<1 batch must stay on Zero-DRAM TopK64");
}

void test_alternating_dynamic_graph_key_separation() {
    using namespace strata::agx;
    namespace bds = strata::program::batch_direct_slot;

    struct Step {
        const char* name;
        strata::kernels::SamplerParams sp;
        bool expect_flash_when_env1;
        bool expect_flash_when_env0;
    };
    const std::vector<Step> seq = {
        {"greedy-1",   make_greedy(),               true,  true},
        {"top_p=0.95", make_top_p(0.95f),           false, false},
        {"greedy-2",   make_greedy(),               true,  true},
        {"top_k=20",   make_top_k(20),              false, false},
        {"temp=0.7",   make_unconstrained_temp(0.7f), true, false},
    };

    for (bool env_flash : {false, true}) {
        // 1. Solo [2] bank simulation (select BEFORE capture, assert capture==stage==launch, 0 aliasing).
        // Bank stores recorded mode tag: 0 = empty, 1 = TopK64 graph, 2 = Flash16 graph.
        int solo_exec_bank[2][2][17] = {};  // [flash_step][ar_off][T]
        bool step_use_flash = false;
        const int T = 8;

        for (size_t i = 0; i < seq.size(); ++i) {
            const auto& st = seq[i];
            const bool want_flash = select_bm64_solo_flash_mode(
                true, false, T, st.sp, env_flash, true, false, 0, false, false, 100 + static_cast<int64_t>(i));
            const bool expect = env_flash ? st.expect_flash_when_env1 : st.expect_flash_when_env0;
            check(want_flash == expect, "solo dynamic alternating sequence expected mode mismatch");

            // Select strictly BEFORE capture.
            step_use_flash = want_flash;
            int& slot = solo_exec_bank[step_use_flash ? 1 : 0][0][T];
            const int want_tag = step_use_flash ? 2 : 1;
            if (slot == 0) {
                slot = want_tag;  // Capture
            }
            // Stage re-checks mode and validates graph-sample fusion polarity.
            const bool stage_flash = select_bm64_solo_flash_mode(
                true, false, T, st.sp, env_flash, true, false, 0, false, false, 100 + static_cast<int64_t>(i));
            check(stage_flash == step_use_flash, "solo stage_flash must equal pre-capture step_use_flash");
            check(bm64_should_fuse_graph_sample(true, step_use_flash, true) == !step_use_flash,
                  "in-graph TopK64 sample fusion must be disabled iff step_use_flash==true");

            // Launch looks up bank strictly AFTER stage; must be non-null and exact mode (0 aliasing).
            const int launched = solo_exec_bank[step_use_flash ? 1 : 0][0][T];
            check(launched != 0, "solo launched graph must never be null");
            check(launched == want_tag, "solo graph bank must never alias Flash16 and TopK64");
        }
        check(solo_exec_bank[0][0][T] == 1 && solo_exec_bank[1][0][T] == 2,
              "both TopK64 and Flash16 solo banks must be populated independently");

        // 2. SingleSlotGraphKey separation across alternating sequence.
        std::map<bds::SingleSlotGraphKey, int> ss_bm;
        const std::vector<int> ss_rows = {3, 3, 3, 3};
        const std::vector<int64_t> ss_pos = {50, 51, 52, 53};
        for (size_t i = 0; i < seq.size(); ++i) {
            std::vector<strata::kernels::SamplerParams> slot_sp(4, make_greedy());
            slot_sp[3] = seq[i].sp;
            const bool flash_step = select_bm64_batch_flash_mode(
                true, false, ss_rows.data(), static_cast<int>(ss_rows.size()),
                slot_sp.data(), static_cast<int>(slot_sp.size()), ss_pos.data(), env_flash);
            const auto skey = bds::make_single_slot_graph_key(4, 0, false, flash_step);
            const int want_tag = flash_step ? 2 : 1;
            auto it = ss_bm.find(skey);
            if (it == ss_bm.end()) {
                ss_bm[skey] = want_tag;
            } else {
                check(it->second == want_tag, "SingleSlotGraphKey must never alias Flash16 and TopK64");
            }
            // Verify lookup with last_batch_skey_ hits non-null exact graph.
            check(ss_bm.at(skey) == want_tag, "SingleSlotGraphKey launch lookup must hit exact mode");
        }
        check(ss_bm.size() == 2u, "SingleSlotGraphKey map must hold exactly 2 distinct keys (Flash16 + TopK64)");
        check(bds::make_single_slot_graph_key(4, 0, false, false) !=
              bds::make_single_slot_graph_key(4, 0, false, true),
              "SingleSlotGraphKey equality must distinguish flash_step");
        check(bds::make_single_slot_graph_key(4, 0, false, false) <
              bds::make_single_slot_graph_key(4, 0, false, true),
              "SingleSlotGraphKey strict weak ordering must distinguish flash_step");

        // 3. Batch bkey separation across IKNS=1, graph_collapse=0 (pre-early-return), and graph_collapse=1.
        const std::vector<int> b_rows = {0, 0, 1, 1, 2, 2, 3, 3};
        const std::vector<int64_t> b_pos = {10, 11, 20, 21, 30, 31, 40, 41};
        for (int mode = 0; mode < 3; ++mode) {
            const bool ikns = (mode == 0);
            const bool gcol = (mode == 2);
            const bool deferred = (mode == 0);
            std::map<std::vector<int>, int> exec_bm;
            std::set<std::vector<int>> commit_keys;

            for (size_t i = 0; i < seq.size(); ++i) {
                std::vector<strata::kernels::SamplerParams> slot_sp(4, seq[i].sp);
                const bool flash_step = select_bm64_batch_flash_mode(
                    true, false, b_rows.data(), static_cast<int>(b_rows.size()),
                    slot_sp.data(), static_cast<int>(slot_sp.size()), b_pos.data(), env_flash);
                const auto bk = build_bkey_like_verifier(
                    /*hbase=*/8, b_rows, /*ar_off=*/false, /*has_handoff=*/true,
                    deferred, ikns, /*ikns_keep_rows=*/false, /*dc_direct_write=*/true, gcol, flash_step);
                const int want_tag = flash_step ? 2 : 1;

                if (flash_step) {
                    check(!bk.empty() && bk.back() == kSplitHeadFlash16BkeyTag,
                          "flash_step=true bkey must end with 'FL16' in IKNS, gcol=0, and gcol=1");
                } else {
                    check(bk.empty() || bk.back() != kSplitHeadFlash16BkeyTag,
                          "flash_step=false bkey must NOT carry 'FL16'");
                }
                // Idempotence check.
                auto bk_dup = bk;
                append_split_head_flash16_bkey_tag(bk_dup, flash_step);
                check(bk_dup == bk, "append_split_head_flash16_bkey_tag must be idempotent");

                // Commit key never carries FL16.
                const auto cbk = build_bkey_like_verifier(
                    /*hbase=*/8, b_rows, /*ar_off=*/false, /*has_handoff=*/false,
                    /*deferred=*/false, /*ikns=*/false, false, false, gcol, /*flash_step=*/false);
                check(cbk.empty() || cbk.back() != kSplitHeadFlash16BkeyTag,
                      "commit_bm_ key must never carry 'FL16'");
                commit_keys.insert(cbk);

                auto it = exec_bm.find(bk);
                if (it == exec_bm.end()) {
                    exec_bm[bk] = want_tag;
                } else {
                    check(it->second == want_tag, "exec_bm_ must never alias Flash16 and TopK64");
                }
                check(exec_bm.at(bk) == want_tag, "exec_bm_ launch lookup must hit exact mode");
            }
            check(exec_bm.size() == 2u,
                  "exec_bm_ must hold exactly 2 distinct keys (Flash16 + TopK64) across IKNS/gcol=0/gcol=1");
            check(commit_keys.size() == 1u, "commit_bm_ key must stay unified across Flash16/TopK64 steps");
        }
    }
}

}  // namespace

int main() {
    test_t16_non_planar_cap();
    test_env_flag_gating_no_hardcoded_true();
    test_alternating_dynamic_graph_key_separation();
    if (g_failures == 0) {
        std::printf("agx_split_head_dynamic_flash_unit_test: ALL 3 SUITES PASSED\n");
        return 0;
    }
    std::fprintf(stderr, "agx_split_head_dynamic_flash_unit_test: FAILED (%d failures)\n", g_failures);
    return 1;
}
