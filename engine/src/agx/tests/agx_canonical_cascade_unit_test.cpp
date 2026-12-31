// src/agx/tests/agx_canonical_cascade_unit_test.cpp - CPU unit tests for:
//   Suite 1: Default-0 & env parsing (STRATA_GRAPH_KEY_COLLAPSE={0,1,2}, STRATA_GROUP_DIST_MTP_EXCLUDE_DEVS,
//            STRATA_MTP_FULL_CHAIN_GRAPH, STRATA_TOKEN_TREE_ISO2, STRATA_TOKEN_TREE_ISO2_FORK_THRESH).
//   Suite 2: 10,000-round 24-slot (4x6) simulation for WT=32 (pm_drafts=2) & WT=16 (pm_drafts=1)
//            proving STRATA_GRAPH_KEY_COLLAPSE=2 collapses >= 200 ragged (hbase, rows[]) keys to <= 12
//            with 0 LRU evictions inside cap=128.
//   Suite 3: CanonicalPadRegistry (slot_id, anchor_pos) clamping, SharedKV shrink safety, stale-pos
//            isolation, slot-reuse clearing, and max_context / drafter_row_cap fail-closed invariants.
//   Suite 4: plan_group_distributed_mtp_multi with protected_dev_mask=(1u<<1) on 4-GPU topology
//            proving 3-Pool -> {3,0,2} and 4-Pool -> clean degradation to 3-Pool {3,0,2} (0 on dev 1).

#include "strata/agx/canonical_graph_collapse.hpp"
#include "strata/agx/env.hpp"
#include "strata/agx/mtp_group_dist.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <string>
#include <vector>

namespace {

int g_fails = 0;

void check_impl(bool cond, const char* msg, int line) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, msg);
        ++g_fails;
    }
}

#define CHECK(cond, msg) check_impl((cond), (msg), __LINE__)

void set_env_var(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v != nullptr ? v : "");
#else
    if (v == nullptr) unsetenv(k);
    else setenv(k, v, 1);
#endif
}

struct MockBSlot {
    bool active = false;
    bool rd_on = false;
    bool stop = false;
    bool draft_ready = false;
    bool w_lk = false;
    int w_n = 0;
    int n_drafts = 0;
    int fly = 0;
    int pen_n = 0;
    int64_t p = 0;
    int64_t produced = 0;
    int64_t rd_ck = 0;
    size_t rd_at = 0;
    uint64_t req_gen = 1;
    int32_t x = 100;
    int64_t lk_at = -1;
    int lk_n = 0;
    int lk_m = 0;
    std::vector<int32_t> rd;
    std::array<int32_t, 8> draft{};
    std::array<float, 8> dprob{};
    std::array<int32_t, 8> lk_tok{};
};

struct MockPGroup {
    int S = 0;
    int active = 0;
    std::array<int, 64> rows{};
    std::array<int32_t, 64> tok{};
    std::array<int64_t, 64> pos{};
};

struct MockSuffixDrafter {
    int propose(int, int32_t*) const noexcept { return 0; }
    int last_match() const noexcept { return 0; }
    int last_source() const noexcept { return 0; }
    bool has_active_shadow_cue() const noexcept { return false; }
    bool confident_wide() const noexcept { return false; }
    int wide_target_t() const noexcept { return 0; }
};

uint64_t splitmix64(uint64_t& x) noexcept {
    uint64_t z = (x += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

// =================================================================================================
// Suite 1: Strict Default=0 & Env Parsing Verification
// =================================================================================================
void test_env_defaults_and_parsing() {
    using namespace strata::agx;
    const char* keys[] = {
        "STRATA_GRAPH_KEY_COLLAPSE",
        "STRATA_GRAPH_COLLAPSE",
        "STRATA_GROUP_DIST_MTP_EXCLUDE_DEVS",
        "STRATA_MTP_FULL_CHAIN_GRAPH",
        "STRATA_TOKEN_TREE_ISO2",
        "STRATA_TOKEN_TREE_ISO2_FORK_THRESH",
    };
    for (const char* k : keys) set_env_var(k, nullptr);
    reset_env_for_tests();

    CHECK(env().graph_collapse_mode == 0, "STRATA_GRAPH_KEY_COLLAPSE defaults to mode 0");
    CHECK(!env().graph_collapse, "graph_collapse defaults false");
    CHECK(env().group_dist_mtp_exclude_mask == 0u, "STRATA_GROUP_DIST_MTP_EXCLUDE_DEVS defaults to 0");
    CHECK(!env().mtp_full_chain_graph, "STRATA_MTP_FULL_CHAIN_GRAPH defaults false");
    CHECK(!env().token_tree_iso2, "STRATA_TOKEN_TREE_ISO2 defaults false");
    CHECK(std::fabs(env().token_tree_iso2_fork_thresh - 0.60f) < 1e-6f,
          "STRATA_TOKEN_TREE_ISO2_FORK_THRESH defaults to 0.60");

    // STRATA_GRAPH_KEY_COLLAPSE = {0, 1, 2, true, off, 3}
    set_env_var("STRATA_GRAPH_KEY_COLLAPSE", "1");
    reset_env_for_tests();
    CHECK(env().graph_collapse_mode == 1 && env().graph_collapse, "mode=1 parses cleanly");

    set_env_var("STRATA_GRAPH_KEY_COLLAPSE", "true");
    reset_env_for_tests();
    CHECK(env().graph_collapse_mode == 1 && env().graph_collapse, "mode=true parses as 1");

    set_env_var("STRATA_GRAPH_KEY_COLLAPSE", "2");
    reset_env_for_tests();
    CHECK(env().graph_collapse_mode == 2 && env().graph_collapse, "mode=2 parses cleanly");

    set_env_var("STRATA_GRAPH_KEY_COLLAPSE", "5");
    reset_env_for_tests();
    CHECK(env().graph_collapse_mode == 2 && env().graph_collapse, "mode>=2 clamps to 2");

    set_env_var("STRATA_GRAPH_KEY_COLLAPSE", "off");
    reset_env_for_tests();
    CHECK(env().graph_collapse_mode == 0 && !env().graph_collapse, "mode=off parses as 0");

    set_env_var("STRATA_GRAPH_KEY_COLLAPSE", nullptr);
    set_env_var("STRATA_GRAPH_COLLAPSE", "2");
    reset_env_for_tests();
    CHECK(env().graph_collapse_mode == 2 && env().graph_collapse, "alias STRATA_GRAPH_COLLAPSE=2 works");

    // STRATA_GROUP_DIST_MTP_EXCLUDE_DEVS parsing & out-of-range filtering
    set_env_var("STRATA_GROUP_DIST_MTP_EXCLUDE_DEVS", "1");
    reset_env_for_tests();
    CHECK(env().group_dist_mtp_exclude_mask == (1u << 1), "EXCLUDE_DEVS='1' -> (1u << 1)");

    set_env_var("STRATA_GROUP_DIST_MTP_EXCLUDE_DEVS", " 0, 1 , 3 , -1, 32, bad ");
    reset_env_for_tests();
    CHECK(env().group_dist_mtp_exclude_mask == ((1u << 0) | (1u << 1) | (1u << 3)),
          "EXCLUDE_DEVS parses valid IDs and ignores invalid/OOB tokens");

    // STRATA_MTP_FULL_CHAIN_GRAPH & STRATA_TOKEN_TREE_ISO2*
    set_env_var("STRATA_MTP_FULL_CHAIN_GRAPH", "1");
    set_env_var("STRATA_TOKEN_TREE_ISO2", "1");
    set_env_var("STRATA_TOKEN_TREE_ISO2_FORK_THRESH", "0.42");
    reset_env_for_tests();
    CHECK(env().mtp_full_chain_graph, "STRATA_MTP_FULL_CHAIN_GRAPH=1 active");
    CHECK(env().token_tree_iso2, "STRATA_TOKEN_TREE_ISO2=1 active");
    CHECK(std::fabs(env().token_tree_iso2_fork_thresh - 0.42f) < 1e-5f, "ISO2_FORK_THRESH=0.42 parsed");

    set_env_var("STRATA_TOKEN_TREE_ISO2_FORK_THRESH", "0.99");
    reset_env_for_tests();
    CHECK(std::fabs(env().token_tree_iso2_fork_thresh - 0.95f) < 1e-5f, "ISO2_FORK_THRESH clamped <= 0.95");

    for (const char* k : keys) set_env_var(k, nullptr);
    reset_env_for_tests();
    std::printf("[PASS] Suite 1: Default=0 & env parsing (GRAPH_KEY_COLLAPSE={0,1,2}, EXCLUDE_DEVS, FULL_CHAIN_GRAPH, ISO2)\n");
}

// =================================================================================================
// Suite 2: 10,000-Round 24-Slot (4x6) Graph Cardinality Collapse Simulation (WT=32 & WT=16)
// =================================================================================================
void run_sus24_sim(int group_cap, int pm_drafts, const char* tag,
                   size_t& out_ragged_keys, size_t& out_canon_keys, size_t& out_canon_evictions) {
    using namespace strata::agx;
    constexpr int kGroups = 4;
    constexpr int kGroupSize = 6;
    constexpr int kSlots = kGroups * kGroupSize;
    constexpr int kRounds = 10000;
    constexpr int64_t kMaxCtx = 131072;

    std::vector<MockBSlot> bs(kSlots);
    std::vector<MockSuffixDrafter> sfx(kSlots);
    auto slot_cap_fn = [](const MockBSlot&) -> int64_t { return 8192; };

    auto simulate_mode = [&](int mode, size_t cap, size_t& evictions_out) -> size_t {
        canonical_pad_reset_all_for_tests_agx();
        set_env_var("STRATA_GRAPH_KEY_COLLAPSE", mode == 2 ? "2" : "1");
        set_env_var("STRATA_PIPED_MTP_ADAPTIVE_DEPTH", "1");
        set_env_var("STRATA_PIPED_SUFFIX", "0");
        set_env_var("STRATA_GPU_SAM_TRIE", "0");
        set_env_var("STRATA_SPEC_ROW_BUDGET", "0");
        set_env_var("STRATA_ENTROPY_DRAFT_BUDGET", "0");
        reset_env_for_tests();

        uint64_t rng = 0x51A7A2026ull ^ static_cast<uint64_t>(group_cap * 17 + pm_drafts * 31);
        std::set<std::vector<int>> unique_keys;
        std::vector<std::vector<int>> lru;
        size_t evictions = 0;

        for (int b = 0; b < kSlots; ++b) {
            bs[static_cast<size_t>(b)] = MockBSlot{};
            bs[static_cast<size_t>(b)].active = true;
            bs[static_cast<size_t>(b)].p = 512 + b * 3;
            bs[static_cast<size_t>(b)].x = 1000 + b;
            bs[static_cast<size_t>(b)].draft_ready = true;
        }

        for (int r = 0; r < kRounds; ++r) {
            const int g = r % kGroups;
            for (int t = 0; t < kGroupSize; ++t) {
                const int b = g * kGroupSize + t;
                auto& sl = bs[static_cast<size_t>(b)];
                // Simulate realistic --spec-min-p 0.50 pruning: n_drafts randomly in [0..pm_drafts]
                // (including occasional draft_ready=false when a slot stalls / restarts).
                const uint64_t u = splitmix64(rng) % 100u;
                if (pm_drafts >= 2) {
                    sl.draft_ready = (u >= 10u);
                    sl.n_drafts = !sl.draft_ready ? 0 : (u < 35u ? 0 : (u < 68u ? 1 : 2));
                } else {
                    sl.draft_ready = (u >= 12u);
                    sl.n_drafts = !sl.draft_ready ? 0 : (u < 45u ? 0 : 1);
                }
                for (int j = 0; j < sl.n_drafts; ++j) {
                    sl.draft[static_cast<size_t>(j)] = 2000 + ((r + b + j) % 50000);
                    sl.dprob[static_cast<size_t>(j)] = 0.75f;
                }
            }

            MockPGroup G{};
            const bool packed = piped_pack_group_ragged_agx(
                G, g, kGroupSize, group_cap, pm_drafts, pm_drafts, kMaxCtx,
                bs, sfx, slot_cap_fn, group_cap, nullptr);
            CHECK(packed && G.S >= kGroupSize && G.S <= group_cap, "pack succeeds within group_cap");

            // Build exact deferred Verifier graph key: {hbase = g * group_cap, rows[0..G.S-1]}
            std::vector<int> key;
            key.reserve(static_cast<size_t>(1 + G.S));
            key.push_back(g * group_cap);
            for (int i = 0; i < G.S; ++i) key.push_back(G.rows[static_cast<size_t>(i)]);
            unique_keys.insert(key);

            auto it = std::find(lru.begin(), lru.end(), key);
            if (it == lru.end()) {
                if (lru.size() >= cap) {
                    lru.erase(lru.begin());
                    ++evictions;
                }
                lru.push_back(key);
            } else {
                lru.erase(it);
                lru.push_back(key);
            }

            // Simulate verdict clamping & advance positions for every slot in group g
            int t = 0;
            while (t < G.S) {
                const int b = G.rows[static_cast<size_t>(t)];
                const int f = t;
                while (t < G.S && G.rows[static_cast<size_t>(t)] == b) ++t;
                const int blk_n = t - f;
                auto& sl = bs[static_cast<size_t>(b)];
                const int real_rows = 1 + sl.w_n;
                // Verify tail pad tokens & positions are valid
                for (int j = real_rows; j < blk_n; ++j) {
                    CHECK(G.tok[static_cast<size_t>(f + j)] == G.tok[static_cast<size_t>(f + real_rows - 1)],
                          "pad token repeats last valid in-vocab real token");
                    CHECK(G.pos[static_cast<size_t>(f + j)] == sl.p + j && G.pos[static_cast<size_t>(f + j)] < kMaxCtx,
                          "pad pos strictly < max_context");
                }
                const int clamped = piped_moe_trunc_active_len_agx(blk_n, sl, b);
                CHECK(clamped <= real_rows && clamped >= 1, "verdict clamp strictly <= real_rows");
                sl.p += 1;
                if (sl.p > 4096) sl.p = 512;
            }
        }
        evictions_out = evictions;
        return unique_keys.size();
    };

    size_t ragged_evictions = 0;
    out_ragged_keys = simulate_mode(1, 64u, ragged_evictions);
    out_canon_keys  = simulate_mode(2, 128u, out_canon_evictions);
    const auto telem = canonical_telemetry_snapshot_agx();

    std::printf("[INFO] 24-slot 10K-round (%s): ragged_keys=%zu (evict@64=%zu) -> mode2_keys=%zu (evict@128=%zu, padded_grps=%llu, pad_rows=%llu)\n",
                tag, out_ragged_keys, ragged_evictions, out_canon_keys, out_canon_evictions,
                static_cast<unsigned long long>(telem.canonical_groups_padded),
                static_cast<unsigned long long>(telem.canonical_pad_rows_total));
    CHECK(out_ragged_keys >= 200u, "baseline ragged 24-slot workload produces >= 200 unique (hbase, rows[]) keys");
    CHECK(out_canon_keys <= 12u, "STRATA_GRAPH_KEY_COLLAPSE=2 collapses keys to <= 12");
    CHECK(out_canon_evictions == 0u, "STRATA_GRAPH_KEY_COLLAPSE=2 has 0 LRU evictions inside cap=128");
    CHECK(telem.canonical_groups_padded > 0u && telem.canonical_pad_rows_total > 0u,
          "canonical telemetry records padded groups and rows");

    set_env_var("STRATA_GRAPH_KEY_COLLAPSE", nullptr);
    set_env_var("STRATA_PIPED_MTP_ADAPTIVE_DEPTH", nullptr);
    reset_env_for_tests();
}

void test_sus24_10k_round_graph_collapse() {
    size_t r32 = 0, c32 = 0, e32 = 0;
    run_sus24_sim(32, 2, "WT=32 pm_drafts=2", r32, c32, e32);
    size_t r16 = 0, c16 = 0, e16 = 0;
    run_sus24_sim(16, 1, "WT=16 pm_drafts=1", r16, c16, e16);
    std::printf("[PASS] Suite 2: 10K-round 24-slot collapse verified (WT=32: %zu->%zu, WT=16: %zu->%zu, 0 evictions)\n",
                r32, c32, r16, c16);
}

// =================================================================================================
// Suite 3: CanonicalPadRegistry Safety, Clamping, SharedKV, Stale-Pos & Fail-Closed Guards
// =================================================================================================
void test_canonical_pad_registry_and_fail_closed() {
    using namespace strata::agx;
    canonical_pad_reset_all_for_tests_agx();
    set_env_var("STRATA_GRAPH_KEY_COLLAPSE", "2");
    set_env_var("STRATA_VERIFY_MOE_TRUNC_TAU", "0.0");
    reset_env_for_tests();

    // 3a. real_rows=1 padded to 3 -> query returns 1, consume returns 1 & clears.
    canonical_pad_record_slot_agx(5, 1024, 1, 3);
    CHECK(canonical_pad_query_real_rows_agx(5, 1024, 3) == 1, "query returns real_rows=1 on exact (slot, pos)");
    // Stale pos mismatch -> NEVER falsely clamps.
    CHECK(canonical_pad_query_real_rows_agx(5, 1025, 3) == 3, "query ignores mismatched anchor_pos");
    CHECK(canonical_pad_consume_real_rows_agx(5, 1025, 3) == 3, "consume ignores mismatched anchor_pos");
    // Exact match through piped_moe_trunc_active_len_agx (simulating verdict match on pad row)
    MockBSlot sl5{};
    sl5.p = 1024;
    sl5.n_drafts = 0;
    const int keep1 = piped_moe_trunc_active_len_agx(3, sl5, 5);
    CHECK(keep1 == 1, "real_rows=1 padded to 3 clamps verdict keep to 1 (0 pad KV writes / 0 fake tokens)");
    // Second consume after already consumed -> cleared (slot reuse safe)
    CHECK(canonical_pad_query_real_rows_agx(5, 1024, 3) == 3, "consume atomically cleared slot entry");

    // 3b. real_rows=2 padded to 3 -> clamps keep <= 2 (both tau=0 and tau=0.12)
    canonical_pad_record_slot_agx(7, 2048, 2, 3);
    MockBSlot sl7{};
    sl7.p = 2048;
    sl7.n_drafts = 1;
    sl7.dprob[0] = 0.90f;
    CHECK(piped_moe_trunc_active_len_agx(3, sl7, 7) == 2, "real_rows=2 padded to 3 clamps keep <= 2 (tau=0)");

    set_env_var("STRATA_VERIFY_MOE_TRUNC_TAU", "0.12");
    reset_env_for_tests();
    canonical_pad_record_slot_agx(8, 3000, 3, 4);
    MockBSlot sl8{};
    sl8.p = 3000;
    sl8.n_drafts = 2;
    sl8.dprob[0] = 0.50f;
    sl8.dprob[1] = 0.10f;  // p_cum = 0.05 < 0.12 -> prob_len = 2 < real_rows = 3
    CHECK(piped_moe_trunc_active_len_agx(4, sl8, 8) == 2,
          "combined tau=0.12 + pad clamps min(prob_len=2, real_rows=3) == 2");

    canonical_pad_record_slot_agx(9, 4000, 2, 4);
    MockBSlot sl9{};
    sl9.p = 4000;
    sl9.n_drafts = 1;
    sl9.dprob[0] = 0.95f;  // prob_len would be 4, real_rows = 2 -> clamp to 2.
    CHECK(piped_moe_trunc_active_len_agx(4, sl9, 9) == 2,
          "combined tau=0.12 + pad clamps min(prob_len=4, real_rows=2) == 2");

    // 3c. SharedKV shrink invariant: committed end cell = sl.p + keep <= sl.p + real_rows
    canonical_pad_record_slot_agx(10, 5000, 1, 3);
    MockBSlot sl10{};
    sl10.p = 5000;
    const int keep10 = piped_moe_trunc_active_len_agx(3, sl10, 10);
    CHECK(sl10.p + keep10 == 5001, "SharedKV committed end strictly respects real_rows=1 (0 pad pages written)");

    // 3d. Explicit clear on slot reuse & OOM/retry unpadded re-pack at SAME anchor_pos
    canonical_pad_record_slot_agx(11, 6000, 1, 3);
    canonical_pad_clear_slot_agx(11);
    CHECK(canonical_pad_query_real_rows_agx(11, 6000, 3) == 3, "explicit clear prevents stale leakage across reuse");
    {
        // Simulate padded pack followed by rollback/retry at SAME sl.p without padding (solo active slot -> fail closed)
        std::vector<MockBSlot> retry_bs(6);
        std::vector<MockSuffixDrafter> retry_sfx(6);
        retry_bs[0].active = true;
        retry_bs[0].p = 7000;
        retry_bs[0].draft_ready = true;
        retry_bs[0].n_drafts = 2;
        canonical_pad_record_slot_agx(0, 7000, 1, 3);  // stale padded record from rolled-back attempt
        MockPGroup rG{};
        auto cap_fn = [](const MockBSlot&) -> int64_t { return 8192; };
        const bool ok_retry = piped_pack_group_ragged_agx(
            rG, 0, 6, 32, 2, 2, 131072, retry_bs, retry_sfx, cap_fn, 32, nullptr);
        CHECK(ok_retry && rG.S == 3, "solo retry packs exact 3 real rows without padding");
        CHECK(canonical_pad_query_real_rows_agx(0, 7000, 3) == 3,
              "unpadded retry at same anchor_pos clears stale CanonicalPadRegistry entry");
    }

    // 3e. Bucket planner fail-closed invariants
    {
        // Solo g_active == 1 -> fail closed
        const int r1[1] = {1};
        const int s1[1] = {8};
        const auto b_solo = plan_canonical_uniform_group_bucket(r1, s1, 1, 32, 6);
        CHECK(!b_solo.padded && b_solo.bucket_width == 0, "g_active < 2 fails closed");

        // eff_group_cap exceeded (6 slots * T_bucket=6 = 36 > 32) -> fail closed
        const int r6[6] = {2, 2, 5, 2, 2, 2};
        const int s6[6] = {8, 8, 8, 8, 8, 8};
        const auto b_cap = plan_canonical_uniform_group_bucket(r6, s6, 6, 32, 6);
        CHECK(!b_cap.padded && b_cap.bucket_width == 0, "g_active * T_bucket > eff_group_cap fails closed");

        // pack_slot_cap exceeded (max_real=3 -> T_bucket=3 > pack_slot_cap=2) -> fail closed
        const int r3[3] = {1, 3, 2};
        const int s3[3] = {8, 8, 8};
        const auto b_slotcap = plan_canonical_uniform_group_bucket(r3, s3, 3, 32, 2);
        CHECK(!b_slotcap.padded && b_slotcap.bucket_width == 0, "T_bucket > pack_slot_cap fails closed");

        // max_context / drafter_row_cap boundary (slot 2 has max_safe_rows = 2 < T_bucket = 3) -> fail closed
        const int s3_tight[3] = {8, 8, 2};
        const auto b_ctx = plan_canonical_uniform_group_bucket(r3, s3_tight, 3, 32, 6);
        CHECK(!b_ctx.padded && b_ctx.bucket_width == 0, "T_bucket > max_safe_rows[i] fails closed");

        // Ladder quantization checks {2, 3, 4, 6}
        const int q2[2] = {1, 2};
        const int q3[2] = {1, 3};
        const int q4[2] = {2, 4};
        const int q5[2] = {2, 5};
        const int safe8[2] = {8, 8};
        CHECK(plan_canonical_uniform_group_bucket(q2, safe8, 2, 32, 6).bucket_width == 2, "ladder <=2 -> 2");
        CHECK(plan_canonical_uniform_group_bucket(q3, safe8, 2, 32, 6).bucket_width == 3, "ladder 3 -> 3");
        CHECK(plan_canonical_uniform_group_bucket(q4, safe8, 2, 32, 6).bucket_width == 4, "ladder 4 -> 4");
        CHECK(plan_canonical_uniform_group_bucket(q5, safe8, 2, 32, 6).bucket_width == 6, "ladder 5 -> 6");
    }

    // 3f. Live STRATA_TOKEN_TREE_ISO2=1 wiring inside piped_pack_group_ragged_agx (c_active<=4 vs >4)
    {
        set_env_var("STRATA_GRAPH_KEY_COLLAPSE", "0");
        set_env_var("STRATA_TOKEN_TREE_ISO2", "1");
        set_env_var("STRATA_TOKEN_TREE_ISO2_FORK_THRESH", "0.60");
        set_env_var("STRATA_GPU_SAM_TRIE", "1");
        reset_env_for_tests();
        std::vector<MockBSlot> iso_bs(6);
        std::vector<MockSuffixDrafter> iso_sfx(6);
        for (int b = 0; b < 2; ++b) {
            iso_bs[static_cast<size_t>(b)].active = true;
            iso_bs[static_cast<size_t>(b)].p = 200;
            iso_bs[static_cast<size_t>(b)].x = 50 + b;
            iso_bs[static_cast<size_t>(b)].draft_ready = true;
            iso_bs[static_cast<size_t>(b)].n_drafts = 2;
            iso_bs[static_cast<size_t>(b)].draft = {101, 102, 103, 104, 0, 0, 0, 0};
            iso_bs[static_cast<size_t>(b)].dprob = {0.40f, 0.40f, 0.40f, 0.40f, 0, 0, 0, 0};
            iso_bs[static_cast<size_t>(b)].lk_at = 200;
            iso_bs[static_cast<size_t>(b)].lk_n = 4;
            iso_bs[static_cast<size_t>(b)].lk_m = 7;
            iso_bs[static_cast<size_t>(b)].lk_tok = {201, 202, 203, 204, 0, 0, 0, 0};
        }
        MockPGroup iG{};
        auto cap_fn = [](const MockBSlot&) -> int64_t { return 8192; };
        const bool ok_iso = piped_pack_group_ragged_agx(
            iG, 0, 6, 32, 2, 4, 131072, iso_bs, iso_sfx, cap_fn, 32, nullptr);
        CHECK(ok_iso && iG.S >= 4 && iso_bs[0].w_lk, "TOKEN_TREE_ISO2=1 live wiring packs dual-source SAM at c_active<=4");
        set_env_var("STRATA_TOKEN_TREE_ISO2", nullptr);
        set_env_var("STRATA_TOKEN_TREE_ISO2_FORK_THRESH", nullptr);
        set_env_var("STRATA_GPU_SAM_TRIE", nullptr);
        reset_env_for_tests();
    }

    set_env_var("STRATA_GRAPH_KEY_COLLAPSE", nullptr);
    set_env_var("STRATA_VERIFY_MOE_TRUNC_TAU", nullptr);
    reset_env_for_tests();
    std::printf("[PASS] Suite 3: CanonicalPadRegistry clamping, SharedKV safety, stale-pos isolation & fail-closed guards\n");
}

// =================================================================================================
// Suite 4: Multi-Pool MTP Placement with protected_dev_mask = (1u << 1) (Exclude Device 1)
// =================================================================================================
void test_protected_dev_mask_multi_pool() {
    using namespace strata::agx;
    auto make_4gpu_inputs = [](int req_pools, uint32_t excl_mask) {
        GroupDistMtpMultiInputs in{};
        in.requested_pools = req_pools;
        in.num_stages = 4;
        in.batch_size = 24;
        in.batch_groups = 4;
        in.home_stage = 3;
        in.home_dev = 3;
        in.draft_vocab_ok = true;
        in.min_post_alloc_free_bytes = kGroupDistMtpPostAllocFloorBytes;
        in.protected_dev_mask = excl_mask;
        in.n_peers = 3;
        const int peer_st[3]  = {0, 1, 2};
        const int peer_dev[3] = {0, 1, 2};
        for (int i = 0; i < 3; ++i) {
            in.peers[i].stage = peer_st[i];
            in.peers[i].dev = peer_dev[i];
            in.peers[i].has_qsa = true;
            in.peers[i].free_now_bytes = 6ull << 30;  // 6 GiB ample headroom on all peers
            in.peers[i].mtp_blk40_bytes = 420ull << 20;
            in.peers[i].mtp_draft_vocab_bytes = 96ull << 20;
            in.peers[i].mtp_extra_slot_bytes = 24ull << 20;
        }
        return in;
    };

    // 4a. 3-Pool with device 1 excluded -> strictly {3, 0, 2} (0 on device 1)
    {
        const auto in = make_4gpu_inputs(3, (1u << 1));
        const auto plan = plan_group_distributed_mtp_multi(in);
        CHECK(plan.active && !plan.degraded && plan.n_pools == 3, "3-Pool with dev1 excluded stays 3-Pool non-degraded");
        CHECK(plan.pool_devs[0] == 3 && plan.pool_devs[1] == 0 && plan.pool_devs[2] == 2,
              "3-Pool places pools strictly on {3, 0, 2}");
        CHECK((plan.rejected_peer_mask & (1u << 1)) != 0u, "dev1 candidate marked rejected in mask");
        for (int g = 0; g < plan.n_groups; ++g) {
            CHECK(plan.device_for_group(g) != 1, "no group placed on excluded device 1");
        }
        for (int s = 0; s < 24; ++s) {
            CHECK(plan.device_for_slot(s) != 1, "no slot placed on excluded device 1");
        }
        CHECK(plan.pool_index_for_device(1) == -1, "excluded device 1 owns 0 pools");
    }

    // 4b. 4-Pool with device 1 excluded -> degrades cleanly to 3-Pool {3, 0, 2} (0 on device 1)
    {
        const auto in = make_4gpu_inputs(4, (1u << 1));
        const auto plan = plan_group_distributed_mtp_multi(in);
        CHECK(plan.active && plan.degraded && plan.n_pools == 3,
              "4-Pool with dev1 excluded degrades cleanly to 3-Pool");
        CHECK(plan.pool_devs[0] == 3 && plan.pool_devs[1] == 0 && plan.pool_devs[2] == 2,
              "degraded 4-Pool places pools strictly on {3, 0, 2}");
        CHECK((plan.rejected_peer_mask & (1u << 1)) != 0u, "dev1 candidate marked rejected");
        CHECK(plan.pool_index_for_device(1) == -1, "excluded device 1 owns 0 pools after degradation");
    }

    // 4c. All peers excluded -> fail-closed 1-pool home device 3
    {
        const auto in = make_4gpu_inputs(3, (1u << 0) | (1u << 1) | (1u << 2));
        const auto plan = plan_group_distributed_mtp_multi(in);
        CHECK(!plan.active && plan.n_pools == 1 && plan.pool_devs[0] == 3,
              "excluding all peers fails closed cleanly to 1-pool home device 3");
    }

    std::printf("[PASS] Suite 4: protected_dev_mask=(1u<<1) places 3-Pool->{3,0,2} & degrades 4-Pool->{3,0,2} (0 on dev1)\n");
}

// =================================================================================================
// Suite 5: `t32_dense_exact_on` + `EMA=2` `d=2 T=18` Unlock & High-Concurrency Cap
// =================================================================================================
void test_d2_t18_ema2_unlock_and_caps() {
    using namespace strata::agx;
    namespace ps = strata::program::piped_spec;

    // 5a. Env parsing: T32_DENSE_2CTA=1 unlocks t32_dense_exact_on; DENSE_Q6K_NOSPILL=1 is decoupled
    //     from t32_dense_exact_on and STRATA_PIPED_MTP_WIDE cap (WIDE=1 stays 16, explicit WIDE=32 stays 32);
    //     EMA=2 sets mode==2.
    set_env_var("STRATA_T32_DENSE_EXACT", nullptr);
    set_env_var("STRATA_T32_DENSE_2CTA", nullptr);
    set_env_var("STRATA_DENSE_Q6K_NOSPILL", nullptr);
    set_env_var("STRATA_PIPED_MTP_WIDE", nullptr);
    set_env_var("STRATA_PIPED_MTP", nullptr);
    set_env_var("STRATA_JETSPEC_BUDGET", nullptr);
    set_env_var("STRATA_SPEC_ROW_BUDGET", nullptr);
    set_env_var("STRATA_PIPED_MTP_ADAPTIVE_EMA", nullptr);
    reset_env_for_tests();
    CHECK(!env().t32_dense_exact_on, "t32_dense_exact_on defaults OFF");
    CHECK(!env().piped_mtp_wide && env().piped_mtp_wide_cap == 0,
          "STRATA_PIPED_MTP_WIDE defaults OFF (cap=0)");
    CHECK(!env().piped_mtp_adaptive_ema && env().piped_mtp_adaptive_ema_mode == 0,
          "STRATA_PIPED_MTP_ADAPTIVE_EMA defaults OFF (mode=0)");

    set_env_var("STRATA_T32_DENSE_2CTA", "1");
    set_env_var("STRATA_PIPED_MTP_ADAPTIVE_EMA", "1");
    reset_env_for_tests();
    CHECK(env().t32_dense_exact_on, "STRATA_T32_DENSE_2CTA=1 activates t32_dense_exact_on");
    CHECK(env().piped_mtp_adaptive_ema && env().piped_mtp_adaptive_ema_mode == 1,
          "STRATA_PIPED_MTP_ADAPTIVE_EMA=1 parses mode==1");

    set_env_var("STRATA_T32_DENSE_2CTA", nullptr);
    set_env_var("STRATA_DENSE_Q6K_NOSPILL", "1");
    set_env_var("STRATA_PIPED_MTP_WIDE", "1");
    set_env_var("STRATA_PIPED_MTP_ADAPTIVE_EMA", "2");
    reset_env_for_tests();
    CHECK(!env().t32_dense_exact_on,
          "STRATA_DENSE_Q6K_NOSPILL=1 alone does NOT force t32_dense_exact_on");
    CHECK(env().piped_mtp_wide && env().piped_mtp_wide_cap == 16,
          "STRATA_DENSE_Q6K_NOSPILL=1 + STRATA_PIPED_MTP_WIDE=1 stays capped at 16");
    CHECK(env().piped_mtp_adaptive_ema && env().piped_mtp_adaptive_ema_mode == 2,
          "STRATA_PIPED_MTP_ADAPTIVE_EMA=2 parses mode==2");

    set_env_var("STRATA_PIPED_MTP_WIDE", "32");
    reset_env_for_tests();
    CHECK(!env().t32_dense_exact_on,
          "STRATA_DENSE_Q6K_NOSPILL=1 + STRATA_PIPED_MTP_WIDE=32 keeps t32_dense_exact_on OFF");
    CHECK(env().piped_mtp_wide && env().piped_mtp_wide_cap == 32,
          "Explicit STRATA_PIPED_MTP_WIDE=32 stays 32 with STRATA_DENSE_Q6K_NOSPILL=1");

    set_env_var("STRATA_DENSE_Q6K_NOSPILL", nullptr);
    reset_env_for_tests();
    CHECK(!env().t32_dense_exact_on,
          "Explicit STRATA_PIPED_MTP_WIDE=32 alone keeps t32_dense_exact_on OFF");
    CHECK(env().piped_mtp_wide && env().piped_mtp_wide_cap == 32,
          "Explicit STRATA_PIPED_MTP_WIDE=32 stays 32 independently");

    set_env_var("STRATA_PIPED_MTP_WIDE", nullptr);
    set_env_var("STRATA_PIPED_MTP_ADAPTIVE_EMA", nullptr);
    reset_env_for_tests();

    // 5b. Legacy allow_wide_high_conc=false stays capped at eff_cap=16 (k=1) even at alpha=0.80
    {
        ps::AdaptiveDepthEmaState st{};
        st.ema_accept_rate = 0.80;
        const auto s = ps::compute_adaptive_piped_schedule_ema(
            /*c_active=*/24, /*g_active=*/6, /*active_groups=*/4,
            /*base_pm_drafts=*/1, /*max_mtp_drafts=*/4, /*max_suf_drafts=*/5,
            /*group_cap=*/18, /*adaptive_depth_on=*/true, /*ragged_suffix_on=*/true,
            &st, /*mtp_chain_wide=*/true, /*t32_dense_exact_on=*/true,
            /*ema_adaptive_on=*/true, /*allow_wide_high_conc=*/false);
        CHECK(s.pm_drafts == 1, "Legacy allow_wide_high_conc=false stays capped at k=1 (T=12)");
    }

    // 5c. Unlocked allow_wide_high_conc=true + t32_dense_exact_on=true: alpha=0.667 -> k=2 (T=18), alpha=0.55 -> k=1 (T=12)
    {
        ps::AdaptiveDepthEmaState st_hi{};
        st_hi.ema_accept_rate = 0.667;
        const auto s_hi = ps::compute_adaptive_piped_schedule_ema(
            24, 6, 4, 1, 4, 5, 18, true, true, &st_hi, true, true, true, true);
        CHECK(s_hi.pm_drafts == 2 && s_hi.max_slot_rows >= 3,
              "EMA=2 unlock promotes 24-slot alpha=0.667 to d=2 (T=18)");

        ps::AdaptiveDepthEmaState st_lo{};
        st_lo.ema_accept_rate = 0.55;
        const auto s_lo = ps::compute_adaptive_piped_schedule_ema(
            24, 6, 4, 1, 4, 5, 18, true, true, &st_lo, true, true, true, true);
        CHECK(s_lo.pm_drafts == 1,
              "EMA=2 unlock holds 24-slot alpha=0.55 at d=1 (T=12, below break-even)");

        // Even at group_cap=24 + alpha=0.95, hc_draft_cap prevents T=24 (d=3) cliff/capture storm.
        ps::AdaptiveDepthEmaState st_cap{};
        st_cap.ema_accept_rate = 0.95;
        const auto s_cap = ps::compute_adaptive_piped_schedule_ema(
            24, 6, 4, 1, 4, 5, 24, true, true, &st_cap, true, true, true, true);
        CHECK(s_cap.pm_drafts == 2,
              "High-concurrency hc_draft_cap holds c=24 EMA at d<=2 (T<=18, blocks T=24 storm)");
    }

    // 5d. Safety gate: allow_wide_high_conc=true WITHOUT t32_dense_exact_on stays at k=1
    {
        ps::AdaptiveDepthEmaState st_no_t32{};
        st_no_t32.ema_accept_rate = 0.85;
        const auto s_no_t32 = ps::compute_adaptive_piped_schedule_ema(
            24, 6, 4, 1, 4, 5, 18, true, true, &st_no_t32, true,
            /*t32_dense_exact_on=*/false, true, /*allow_wide_high_conc=*/true);
        CHECK(s_no_t32.pm_drafts == 1,
              "Without t32_dense_exact_on, allow_wide_high_conc fails closed to k=1");
    }

    std::printf("[PASS] Suite 5: D2 t32_dense_exact_on + EMA=2 d=2 T=18 unlock (0.667->k=2, 0.55->k=1, cap<=2)\n");
}

// =================================================================================================
// Suite 6: `min_bucket_width` Locking & Pad-to-Draft CanonicalPadRegistry Clamping
// =================================================================================================
void test_cycle2_min_bucket_width_and_pad_to_draft() {
    using namespace strata::agx;

    // 6a. `min_bucket_width=3` locks low-draft warmup rounds (all real_rows=2) straight to T=18 (width=3)
    //     so GKC=2 never captures a separate T=12 steady-state graph alongside T=18.
    {
        const int r_low[6] = {2, 2, 2, 2, 2, 2};
        const int r_mix[6] = {2, 3, 2, 3, 2, 3};
        const int safe_ok[6] = {6, 6, 6, 6, 6, 6};
        const auto b_unlifted = plan_canonical_uniform_group_bucket(r_low, safe_ok, 6, 18, 3, /*min_bucket_width=*/0);
        const auto b_locked_low = plan_canonical_uniform_group_bucket(r_low, safe_ok, 6, 18, 3, /*min_bucket_width=*/3);
        const auto b_locked_mix = plan_canonical_uniform_group_bucket(r_mix, safe_ok, 6, 18, 3, /*min_bucket_width=*/3);
        CHECK(b_unlifted.bucket_width == 2 && b_unlifted.total_rows == 12,
              "Without min_bucket_width, low-draft 24-slot round creates separate width=2 (T=12) shape");
        CHECK(b_locked_low.bucket_width == 3 && b_locked_low.total_rows == 18 &&
                  b_locked_low.padded && b_locked_low.pad_rows == 6,
              "min_bucket_width=3 locks low-draft 24-slot round straight to width=3 (T=18)");
        CHECK(b_locked_mix.bucket_width == 3 && b_locked_mix.total_rows == 18 &&
                  b_locked_mix.pad_rows == 3,
              "min_bucket_width=3 merges mixed {2,3} round into the exact same width=3 (T=18) shape");

        // Context-limit fallback: slot 2 near max_context (max_safe=2) falls back cleanly to width=2.
        const int safe_near_ctx[6] = {6, 6, 2, 6, 6, 6};
        const auto b_ctx = plan_canonical_uniform_group_bucket(r_low, safe_near_ctx, 6, 18, 3, /*min_bucket_width=*/3);
        CHECK(b_ctx.bucket_width == 2 && b_ctx.total_rows == 12 && !b_ctx.padded,
              "min_bucket_width safely falls back to width=2 when any slot is near max_context");

        // Group-cap fallback: eff_group_cap=16 blocks 6*3=18 -> falls back cleanly to width=2 (T=12)
        const auto b_cap = plan_canonical_uniform_group_bucket(r_low, safe_ok, 6, 16, 3, /*min_bucket_width=*/3);
        CHECK(b_cap.bucket_width == 2 && b_cap.total_rows == 12,
              "min_bucket_width safely falls back to width=2 when g_active*target > eff_group_cap");
    }

    // 6b. Pad-to-Draft CanonicalPadRegistry invariants:
    //     - Partial promotion (real_rows=2 -> promoted 2, still 1 dead pad row in width=3) clamps keep <= 2.
    //     - Full promotion (real_rows=2 -> promoted 3, zero dead pad rows in width=3) clears registry entry.
    {
        canonical_pad_reset_all_for_tests_agx();
        canonical_pad_record_slot_agx(/*slot_id=*/4, /*anchor_pos=*/100, /*real_rows=*/2, /*padded_rows=*/3);
        CHECK(canonical_pad_query_real_rows_agx(4, 100, 3) == 2,
              "Partial Pad-to-Draft keeps canonical pad clamp at real_rows=2");
        CHECK(canonical_pad_consume_real_rows_agx(4, 100, 3) == 2,
              "Verdict consume clamps keep <= 2 and clears registry entry");
        CHECK(canonical_pad_query_real_rows_agx(4, 100, 3) == 3,
              "Cleared entry returns full observed rows=3");

        // Full promotion clears any prior pad entry so all 3 real tokens can be verified/kept.
        canonical_pad_record_slot_agx(5, 200, 2, 3);
        canonical_pad_clear_slot_agx(5);
        CHECK(canonical_pad_consume_real_rows_agx(5, 200, 3) == 3,
              "Full Pad-to-Draft promotion clears pad entry -> all 3 real tokens eligible at verdict");
    }

    std::printf("[PASS] Suite 6: min_bucket_width locking (T=12->T=18, ctx/cap fallback) & Pad-to-Draft clamp\n");
}

// =================================================================================================
// Suite 7: Per-Slot Geometric MLE Depth-Invariance, Limit-Cycle Immunity & M>=9 floor_p=0.44
// =================================================================================================
void test_geometric_mle_and_floor_p_gate() {
    namespace ps = strata::program::piped_spec;

    // 7a. Depth-invariant geometric MLE: at true p=0.686, expected E[acc]/E[trials] == p for d=1 AND d=2.
    {
        int trials_d1 = 0, acc_d1 = 0, p2_t1 = 0, p2_a1 = 0;
        for (int i = 0; i < 686; ++i) ps::accumulate_slot_geometric_mle(1, 1, trials_d1, acc_d1, p2_t1, p2_a1);
        for (int i = 0; i < 314; ++i) ps::accumulate_slot_geometric_mle(1, 0, trials_d1, acc_d1, p2_t1, p2_a1);
        const double mle_d1 = static_cast<double>(acc_d1) / static_cast<double>(trials_d1);
        CHECK(std::fabs(mle_d1 - 0.686) < 1e-6 && p2_t1 == 0,
              "Geometric MLE at d=1 equals exact p=0.686 with 0 p2 trials");

        // d=2 with geometric p=0.686: P(0)=0.314, P(1)=0.2154, P(2)=0.4706 (out of 10000 slots)
        int trials_d2 = 0, acc_d2 = 0, p2_t2 = 0, p2_a2 = 0;
        for (int i = 0; i < 3140; ++i) ps::accumulate_slot_geometric_mle(2, 0, trials_d2, acc_d2, p2_t2, p2_a2);
        for (int i = 0; i < 2154; ++i) ps::accumulate_slot_geometric_mle(2, 1, trials_d2, acc_d2, p2_t2, p2_a2);
        for (int i = 0; i < 4706; ++i) ps::accumulate_slot_geometric_mle(2, 2, trials_d2, acc_d2, p2_t2, p2_a2);
        const double mle_d2 = static_cast<double>(acc_d2) / static_cast<double>(trials_d2);
        const double p2_hat = static_cast<double>(p2_a2) / static_cast<double>(p2_t2);
        CHECK(std::fabs(mle_d2 - 0.686) < 0.002 && std::fabs(p2_hat - 0.686) < 0.002,
              "Geometric MLE at d=2 stays depth-invariant at 0.686 (no 0.686->0.578 collapse!)");
    }

    // 7b. Limit-cycle immunity: steady prose p1=0.686, p2=0.50 (p1*p2=0.343 <= 0.42) settles at k=1 permanently.
    {
        ps::AdaptiveDepthEmaState st{};
        int switches = 0;
        int prev_k = 1;
        for (int r = 0; r < 60; ++r) {
            const auto sched = ps::compute_adaptive_piped_schedule_ema(
                24, 6, 4, 1, 4, 5, 18, true, true, &st, true, true, true, true);
            const int k = sched.pm_drafts;
            if (r > 0 && k != prev_k) ++switches;
            prev_k = k;
            // Deterministic per-round observation matching p1=0.686, p2=0.50
            if (k == 1) {
                st.observe_verdict_mle(/*trials=*/6, /*acc=*/4, 0, 0);
            } else {
                // 6 slots at d=2: 2 miss d1 (0 acc, 1 trial), 2 hit d1/miss d2 (1 acc, 2 trials), 2 hit both (2 acc, 2 trials)
                st.observe_verdict_mle(/*trials=*/10, /*acc=*/6, /*p2_trials=*/4, /*p2_acc=*/2);
            }
        }
        CHECK(prev_k == 1 && switches <= 2,
              "Weak p2 (p1*p2=0.343<=0.42) converges cleanly to k=1 with ZERO 12<->18 limit-cycle thrashing");
    }

    // 7c. Strong p1=0.75, p2=0.67 (p1*p2=0.50 > 0.42) stays stably at k=2.
    {
        ps::AdaptiveDepthEmaState st{};
        for (int r = 0; r < 20; ++r) {
            st.observe_verdict_mle(/*trials=*/10, /*acc=*/8, /*p2_trials=*/6, /*p2_acc=*/4);
        }
        const auto sched = ps::compute_adaptive_piped_schedule_ema(
            24, 6, 4, 1, 4, 5, 18, true, true, &st, true, true, true, true);
        CHECK(sched.pm_drafts == 2,
              "Strong p2 (p1*p2>0.42) stays stably at k=2 (T=18)");
    }

    // 7d. M>=9-gated Pad-to-Draft floor_p (C1-safe)
    {
        CHECK(std::fabs(ps::compute_pad_to_draft_floor_p(1, 0.0f) - 0.12f) < 1e-6, "C1 M=1 keeps 0.12f");
        CHECK(std::fabs(ps::compute_pad_to_draft_floor_p(8, 0.0f) - 0.12f) < 1e-6, "M=8 keeps 0.12f");
        CHECK(std::fabs(ps::compute_pad_to_draft_floor_p(9, 0.0f) - 0.44f) < 1e-6, "M=9 raises floor_p to 0.44f");
        CHECK(std::fabs(ps::compute_pad_to_draft_floor_p(18, 0.12f) - 0.44f) < 1e-6, "M=18 raises tau=0.12 to 0.44f");
        CHECK(std::fabs(ps::compute_pad_to_draft_floor_p(18, 0.55f) - 0.55f) < 1e-6, "M=18 respects higher tau=0.55f");
    }

    std::printf("[PASS] Suite 7: Per-slot geometric MLE, limit-cycle immunity & M>=9 floor_p=0.44\n");
}

void test_dynamic_pgroup_repartitioner() {
    using namespace strata::agx;

    // 8a) Default env flag OFF
    set_env_var("STRATA_DYNAMIC_PGROUP", nullptr);
    set_env_var("STRATA_INDIRECT_KNAPSACK", nullptr);
    reset_env_for_tests();
    CHECK(!env().dynamic_pgroup, "STRATA_DYNAMIC_PGROUP default=0");
    CHECK(!env().indirect_knapsack, "STRATA_INDIRECT_KNAPSACK default=0");

    // 8b) C=4 active slots all on Pool 0 (dev 0), 4 free PGroups (devs 0,1,2,3), GS=6:
    //     Must split (1, 1, 1, 1) across all 4 GPUs sorted by descending ctx_len.
    std::vector<DynamicPGroupSlotCand> c4 = {
        {0, 1000, 2, 0, true},
        {1, 8000, 3, 0, true},
        {2, 4000, 2, 0, true},
        {3, 4000, 4, 0, true},
    };
    int out[kIndirectMaxRuns]{};
    int k0 = plan_dynamic_pgroup_slots_agx(c4.data(), 4, 4, 6, /*grp_dev=*/0, /*prefer_same=*/true, out);
    CHECK(k0 == 1 && out[0] == 1, "C=4 step 1 picks 1 slot (longest ctx=8000 -> slot 1)");

    // Remove slot 1, next free group G1 is on dev=1 (3 ready slots left, 3 free groups):
    // Must cross-pull slot 3 (ctx=4000, draft_rows=4 > slot 2's draft_rows=2) onto G1.
    std::vector<DynamicPGroupSlotCand> c3 = {c4[0], c4[2], c4[3]};
    int k1 = plan_dynamic_pgroup_slots_agx(c3.data(), 3, 3, 6, /*grp_dev=*/1, /*prefer_same=*/true, out);
    CHECK(k1 == 1 && out[0] == 3, "C=4 step 2 cross-pulls slot 3 (ctx=4000, draft_rows=4) to dev 1");

    // 8c) C=6 active slots across 4 free PGroups -> ceil(6/4)=2, ceil(4/3)=2, ceil(2/2)=1, ceil(1/1)=1
    std::vector<DynamicPGroupSlotCand> c6(6);
    for (int i = 0; i < 6; ++i) c6[i] = {i, 1000 * (i + 1), 2, 0, false};
    int g0 = plan_dynamic_pgroup_slots_agx(c6.data(), 6, 4, 6, 0, false, out);
    CHECK(g0 == 2 && out[0] == 4 && out[1] == 5, "C=6 step 1 picks top 2 ctx slots {4,5} sorted asc");
    int g1 = plan_dynamic_pgroup_slots_agx(c6.data(), 4, 3, 6, 1, false, out);
    CHECK(g1 == 2, "C=6 step 2 picks 2 slots");
    int g2 = plan_dynamic_pgroup_slots_agx(c6.data(), 2, 2, 6, 2, false, out);
    CHECK(g2 == 1, "C=6 step 3 picks 1 slot");
    int g3 = plan_dynamic_pgroup_slots_agx(c6.data(), 1, 1, 6, 3, false, out);
    CHECK(g3 == 1, "C=6 step 4 picks 1 slot");

    // 8d) C=24 on 4-pool MTP (6 slots per dev 0..3): prefer_same_dev keeps 100% same-device local pools.
    std::vector<DynamicPGroupSlotCand> c24(24);
    for (int b = 0; b < 24; ++b) {
        c24[b] = {b, 500 + (b % 6) * 100, 2, b / 6, (b / 6) == 2};
    }
    int g24 = plan_dynamic_pgroup_slots_agx(c24.data(), 24, 4, 6, /*grp_dev=*/2, /*prefer_same=*/true, out);
    CHECK(g24 == 6 && out[0] == 12 && out[5] == 17, "C=24 4-pool preserves 100% same-device local pool [12..17]");

    std::printf("[PASS] Suite 8: S75A Dynamic PGroup Re-Partitioner (C=4/6/24 + multi-pool affinity)\n");
}

}  // namespace

int main() {
    test_env_defaults_and_parsing();
    test_sus24_10k_round_graph_collapse();
    test_canonical_pad_registry_and_fail_closed();
    test_protected_dev_mask_multi_pool();
    test_d2_t18_ema2_unlock_and_caps();
    test_cycle2_min_bucket_width_and_pad_to_draft();
    test_geometric_mle_and_floor_p_gate();
    test_dynamic_pgroup_repartitioner();
    if (g_fails != 0) {
        std::fprintf(stderr, "=== CANONICAL CASCADE UNIT TEST FAILED (%d checks) ===\n", g_fails);
        return 1;
    }
    std::printf("=== ALL 8/8 CANONICAL CASCADE UNIT TEST SUITES PASSED (0 failures) ===\n");
    return 0;
}
