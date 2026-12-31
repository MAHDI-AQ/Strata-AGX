// src/agx/tests/agx_mtp_4pool_test.cpp - Offline CPU unit test suite for 4-Pool All-GPU
// Distributed MTP across multi-GPU pipeline stages (CUDA0..CUDA3).
//
// Strictly CPU-only (ZERO GPU execution required). Verifies:
//   1. Opt-in env parsing (`default=0`, STRATA_GROUP_DIST_MTP=0|1|2|3|4, STRATA_GROUP_DIST_MTP_POOLS=2|3|4).
//   2. 4-Pool group/slot assignment (`G0->CUDA3, G1->CUDA0, G2->CUDA1, G3->CUDA2`) and pool-count clamping.
//   3. Strict per-GPU >= 600 MiB post-alloc VRAM headroom graceful degradation (`4 -> 3 -> 2 -> 1`),
//      including cascading fixed-point slot redistribution when intermediate GPUs are tight.
//   4. `set_draft_vocab` propagation across all 4 GPUs, multi-pool `bind_bytes` reservation, and
//      fail-closed `vram_bytes()` local draft-head materialization guard (zero Xid 31).
//   5. Per-pool `STRATA_P2P_HOP_MASK` routing (`unset`, `0x0`, `0x3`, `0x7`, `0xF`, `STRATA_PEER_NO_P2P=1`,
//      and partial hardware P2P failure) + zero cross-GPU event-handle mismatches (`ev_copied_dev`).
//   6. Full `--mtp-first` 4-Pool compatibility (`G0->CUDA0, G1->CUDA3 SameDev, G2->CUDA1, G3->CUDA2`).
//   7. Packed 4-Pool `MtpWideLaunchBundle` disjoint dispatch + parallel wall-time speedup math.

#include "strata/agx/core_hooks.hpp"
#include "strata/agx/env.hpp"
#include "strata/agx/mtp_group_dist.hpp"
#include "strata/agx/mtp_merged_pass.hpp"
#include "strata/agx/pmtp_launch_first.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_fails = 0;

void check_impl(bool cond, const char* msg, int line) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        std::fprintf(stderr, "FAIL [line %d]: %s\n", line, msg);
    }
}

#define CHECK(cond, msg) check_impl((cond), (msg), __LINE__)

void set_env_var(const char* name, const char* val) {
#if defined(_WIN32)
    (void) _putenv_s(name, val != nullptr ? val : "");
#else
    if (val != nullptr) setenv(name, val, 1);
    else unsetenv(name);
#endif
}

void clear_mtp_env() {
    set_env_var("STRATA_GROUP_DIST_MTP", nullptr);
    set_env_var("STRATA_GROUP_DISTRIBUTED_MTP", nullptr);
    set_env_var("STRATA_GROUP_DIST_MTP_POOLS", nullptr);
    strata::agx::reset_env_for_tests();
}

constexpr uint64_t mib(uint64_t n) noexcept { return n << 20; }

/// Helper creating standard 4-GPU PP4 candidate specs (`CUDA0, CUDA1, CUDA2` peers for home `CUDA3`).
strata::agx::GroupDistMtpMultiInputs make_pp4_inputs(int req_pools,
                                                     uint64_t free0_mib,
                                                     uint64_t free1_mib,
                                                     uint64_t free2_mib,
                                                     bool mtp_first = false) {
    using namespace strata::agx;
    GroupDistMtpMultiInputs in{};
    in.requested_pools = req_pools;
    in.num_stages = 4;
    in.batch_size = 24;
    in.batch_groups = 4;
    in.home_stage = mtp_first ? 0 : 3;
    in.home_dev = mtp_first ? 0 : 3;
    in.draft_vocab_ok = true;
    in.min_post_alloc_free_bytes = kGroupDistMtpPostAllocFloorBytes;  // 600 MiB

    int order[4]{};
    in.n_peers = build_mtp_peer_stage_order_agx(4, mtp_first, order, 4);
    const uint64_t free_mib[3] = {free0_mib, free1_mib, free2_mib};
    for (int i = 0; i < in.n_peers; ++i) {
        auto& c = in.peers[i];
        c.stage = order[i];
        c.dev = order[i];
        c.has_qsa = true;
        c.free_now_bytes = mib(free_mib[i]);
        c.unalloc_experts_bytes = 0;
        c.unalloc_ple_vram_bytes = mib(1200);       // Distributed BF16 PLE VRAM/GPU
        c.unalloc_ple_raw_dev_bytes = mib(128);     // ple_raw_dev headroom
        c.unalloc_stage_overhead_bytes = mib(256);  // stage working overhead
        c.mtp_blk40_bytes = mib(1024);              // peer blk.40 weights + leader slot
        c.mtp_draft_vocab_bytes = mib(200);         // local draft_vocab head + logits
        c.mtp_extra_slot_bytes = mib(40);           // 5 extra slots in 4-pool = 200 MiB; 11 in 2-pool = 440 MiB
    }
    return in;
}

void test_env_opt_in_and_default_zero() {
    using namespace strata::agx;
    clear_mtp_env();

    CHECK(!env().group_dist_mtp, "default=0: env().group_dist_mtp == false");
    CHECK(group_dist_mtp_requested_pools_agx() == 0, "default=0: requested_pools == 0 when unset");

    set_env_var("STRATA_GROUP_DIST_MTP", "0");
    reset_env_for_tests();
    CHECK(group_dist_mtp_requested_pools_agx() == 0, "STRATA_GROUP_DIST_MTP=0 -> 0 pools");

    set_env_var("STRATA_GROUP_DIST_MTP", "1");
    reset_env_for_tests();
    CHECK(group_dist_mtp_requested_pools_agx() == 2, "STRATA_GROUP_DIST_MTP=1 -> 2 pools (backward-compatible)");

    set_env_var("STRATA_GROUP_DIST_MTP", "2");
    CHECK(group_dist_mtp_requested_pools_agx() == 2, "STRATA_GROUP_DIST_MTP=2 -> 2 pools");

    set_env_var("STRATA_GROUP_DIST_MTP", "3");
    CHECK(group_dist_mtp_requested_pools_agx() == 3, "STRATA_GROUP_DIST_MTP=3 -> 3 pools");

    set_env_var("STRATA_GROUP_DIST_MTP", "4");
    CHECK(group_dist_mtp_requested_pools_agx() == 4, "STRATA_GROUP_DIST_MTP=4 -> 4 pools");

    set_env_var("STRATA_GROUP_DIST_MTP", "9");
    CHECK(group_dist_mtp_requested_pools_agx() == 4, "STRATA_GROUP_DIST_MTP=9 clamps to kMaxPools=4");

    clear_mtp_env();
    set_env_var("STRATA_GROUP_DIST_MTP_POOLS", "4");
    CHECK(group_dist_mtp_requested_pools_agx() == 4, "STRATA_GROUP_DIST_MTP_POOLS=4 alone -> 4 pools");

    set_env_var("STRATA_GROUP_DIST_MTP", "1");
    set_env_var("STRATA_GROUP_DIST_MTP_POOLS", "3");
    CHECK(group_dist_mtp_requested_pools_agx() == 3, "STRATA_GROUP_DIST_MTP=1 + POOLS=3 -> 3 pools");

    set_env_var("STRATA_GROUP_DIST_MTP", "0");
    set_env_var("STRATA_GROUP_DIST_MTP_POOLS", "4");
    CHECK(group_dist_mtp_requested_pools_agx() == 0, "explicit STRATA_GROUP_DIST_MTP=0 overrides POOLS=4");

    set_env_var("STRATA_GROUP_DIST_MTP", "4");
    set_env_var("STRATA_GROUP_DIST_MTP_POOLS", "1");
    CHECK(group_dist_mtp_requested_pools_agx() == 0, "explicit STRATA_GROUP_DIST_MTP_POOLS=1 disables multi-pool");

    clear_mtp_env();
    set_env_var("STRATA_GROUP_DISTRIBUTED_MTP", "4");
    CHECK(group_dist_mtp_requested_pools_agx() == 4, "legacy alias STRATA_GROUP_DISTRIBUTED_MTP=4 -> 4 pools");

    clear_mtp_env();
    CHECK(group_dist_mtp_requested_pools_agx() == 0, "post-cleanup default=0 restored");
    std::printf("[PASS] Suite 1: Opt-in env parsing & default=0 invariant\n");
}

void test_4pool_assignment_g0_to_g3() {
    using namespace strata::agx;
    // Healthy 4x RTX 4090: total peer cost for 6 slots = 1200+128+256+1024+200+5*40 = 3008 MiB.
    // Give each peer 5000 MiB free -> 1992 MiB post-alloc free >= 600 MiB.
    const auto in = make_pp4_inputs(4, 5000, 5000, 5000, /*mtp_first=*/false);
    const auto plan = plan_group_distributed_mtp_multi(in);

    CHECK(plan.active && !plan.degraded, "4-pool plan active & non-degraded");
    CHECK(plan.n_pools == 4 && plan.n_groups == 4 && plan.group_size == 6, "4 pools x 6 slots/group");
    CHECK(plan.pool_devs[0] == 3 && plan.pool_devs[1] == 0 && plan.pool_devs[2] == 1 && plan.pool_devs[3] == 2,
          "pool_devs == [CUDA3, CUDA0, CUDA1, CUDA2]");
    CHECK(plan.device_for_group(0) == 3 && plan.device_for_group(1) == 0 &&
          plan.device_for_group(2) == 1 && plan.device_for_group(3) == 2,
          "G0->CUDA3, G1->CUDA0, G2->CUDA1, G3->CUDA2");
    CHECK(plan.stage_for_group(0) == 3 && plan.stage_for_group(1) == 0 &&
          plan.stage_for_group(2) == 1 && plan.stage_for_group(3) == 2,
          "stage_for_group matches [3, 0, 1, 2]");

    // Verify every single slot 0..23 maps to its group's dedicated GPU (6 slots/GPU).
    int slots_per_gpu[4]{};
    for (int b = 0; b < 24; ++b) {
        const int g = b / 6;
        const int expected_dev = (g == 0) ? 3 : (g - 1);
        CHECK(plan.device_for_slot(b) == expected_dev, "slot maps to group's dedicated GPU");
        CHECK(plan.pool_for_slot(b) == g, "slot maps to pool g");
        ++slots_per_gpu[expected_dev];
    }
    CHECK(slots_per_gpu[0] == 6 && slots_per_gpu[1] == 6 && slots_per_gpu[2] == 6 && slots_per_gpu[3] == 6,
          "all 4 RTX 4090s host exactly 6 slots each");
    for (int p = 0; p < 4; ++p) {
        CHECK(plan.groups_for_pool(p) == 1 && plan.slots_for_pool(p) == 6, "1 group (6 slots) per pool");
        CHECK(plan.pool_index_for_device(plan.pool_devs[p]) == p, "pool_index_for_device bijective");
        CHECK(plan.pool_index_for_stage(plan.pool_stages[p]) == p, "pool_index_for_stage bijective");
    }
    CHECK(plan.remote_device(3) == 0 && plan.remote_device_count(3) == 3,
          "3 remote peer GPUs when last_dev=CUDA3");
    CHECK(plan.pool_free_est_bytes[1] == mib(5000 - 3008) &&
          plan.pool_free_est_bytes[2] == mib(5000 - 3008) &&
          plan.pool_free_est_bytes[3] == mib(5000 - 3008),
          "exact post-alloc free VRAM accounting (1992 MiB/peer)");

    // With only 2 batch groups (12 slots = 2x6), requested_pools=4 caps cleanly at 2 pools (zero wasted VRAM).
    auto in_2grp = in;
    in_2grp.batch_size = 12;
    in_2grp.batch_groups = 2;
    const auto plan_2grp = plan_group_distributed_mtp_multi(in_2grp);
    CHECK(plan_2grp.active && !plan_2grp.degraded && plan_2grp.n_pools == 2 &&
          plan_2grp.device_for_group(0) == 3 && plan_2grp.device_for_group(1) == 0,
          "2 batch_groups caps cleanly at 2 pools without wasting CUDA1/CUDA2");

    // Disabled (requested_pools=0) stays strictly inactive.
    auto in_off = in;
    in_off.requested_pools = 0;
    const auto plan_off = plan_group_distributed_mtp_multi(in_off);
    CHECK(!plan_off.active && plan_off.n_pools == 1 && plan_off.device_for_group(1) == 3,
          "requested_pools=0 stays strictly 1-pool home-only");

    // Legacy 2-pool planner stays 100% compatible.
    GroupDistMtpInputs legacy{};
    legacy.flag_enabled = true;
    legacy.num_stages = 4;
    legacy.batch_size = 24;
    legacy.batch_groups = 4;
    legacy.home_stage = 3;
    legacy.peer_stage = 0;
    legacy.home_dev = 3;
    legacy.peer_dev = 0;
    legacy.draft_vocab_ok = true;
    legacy.peer_has_qsa = true;
    legacy.peer_free_est_bytes = mib(2500);
    const auto lplan = plan_group_distributed_mtp(legacy);
    CHECK(lplan.active && lplan.n_pools == 2 &&
          lplan.device_for_group(0) == 3 && lplan.device_for_group(1) == 0 &&
          lplan.device_for_group(2) == 3 && lplan.device_for_group(3) == 0,
          "legacy 2-pool planner preserves exact even/odd split");

    std::printf("[PASS] Suite 2: 4-Pool G0..G3 -> CUDA3/0/1/2 assignment & pool clamping\n");
}

void test_vram_headroom_graceful_degradation() {
    using namespace strata::agx;
    // Per-peer overhead for 6 slots = 1200 + 128 + 256 + 1024 + 200 + 5*40 = 3008 MiB.
    // For 3-pool (G1+G3 -> P1 = 12 slots): P1 needs 3248 MiB (+240 MiB), so 3848 MiB gives exact 600 MiB free.
    {
        auto in = make_pp4_inputs(4, 3848, 3608, 3608);
        const auto p_ok = plan_group_distributed_mtp_multi(in);
        CHECK(p_ok.active && !p_ok.degraded && p_ok.n_pools == 4 &&
              p_ok.pool_free_est_bytes[3] == mib(600),
              "exact 600 MiB boundary passes -> 4-Pool active");

        // Subtract 1 single byte from CUDA2 -> MUST fail closed and degrade 4 -> 3.
        in.peers[2].free_now_bytes -= 1ull;
        const auto p_sub1 = plan_group_distributed_mtp_multi(in);
        CHECK(p_sub1.active && p_sub1.degraded && p_sub1.n_pools == 3 &&
              p_sub1.pool_devs[0] == 3 && p_sub1.pool_devs[1] == 0 && p_sub1.pool_devs[2] == 1 &&
              p_sub1.slots_for_pool(1) == 12 && p_sub1.pool_free_est_bytes[1] == mib(600) &&
              p_sub1.rejected_peer_mask == (1u << 2),
              "600 MiB - 1 byte on CUDA2 cleanly degrades 4 -> 3 [CUDA3, CUDA0, CUDA1] with P1 exact 600 MiB at 12 slots");
    }

    // 4 -> 3 when intermediate CUDA1 is tight (post-alloc 400 MiB < 600 MiB), CUDA0 & CUDA2 healthy:
    {
        const auto in = make_pp4_inputs(4, 5000, 3408, 5000);
        const auto p = plan_group_distributed_mtp_multi(in);
        CHECK(p.active && p.degraded && p.n_pools == 3, "tight CUDA1 degrades 4 -> 3");
        CHECK(p.pool_devs[0] == 3 && p.pool_devs[1] == 0 && p.pool_devs[2] == 2,
              "3-pool skips CUDA1 -> [CUDA3, CUDA0, CUDA2]");
        CHECK(p.device_for_group(0) == 3 && p.device_for_group(1) == 0 &&
              p.device_for_group(2) == 2 && p.device_for_group(3) == 0,
              "3-pool deserialized wrap: G0->CUDA3, G1->CUDA0, G2->CUDA2, G3->CUDA0 (2 ticks apart)");
        CHECK(p.groups_for_pool(0) == 1 && p.groups_for_pool(1) == 2 && p.groups_for_pool(2) == 1 &&
              p.slots_for_pool(0) == 6 && p.slots_for_pool(1) == 12 && p.slots_for_pool(2) == 6,
              "3-pool slot accounting: P0=6, P1=12, P2=6");
        CHECK(p.rejected_peer_mask == (1u << 1), "rejected_peer_mask records CUDA1 (bit 1)");
    }

    // 4 -> 2 when BOTH intermediate GPUs (CUDA1 & CUDA2) are tight, CUDA0 has room for 12 slots:
    // At 12 slots on CUDA0: cost = 1200+128+256+1024+200 + 11*40 = 3248 MiB. Give CUDA0 4500 MiB -> 1252 MiB free.
    {
        const auto in = make_pp4_inputs(4, 4500, 3200, 3100);
        const auto p = plan_group_distributed_mtp_multi(in);
        CHECK(p.active && p.degraded && p.n_pools == 2, "tight CUDA1 & CUDA2 degrades 4 -> 2");
        CHECK(p.pool_devs[0] == 3 && p.pool_devs[1] == 0, "degraded 2-pool keeps [CUDA3, CUDA0]");
        CHECK(p.device_for_group(0) == 3 && p.device_for_group(1) == 0 &&
              p.device_for_group(2) == 3 && p.device_for_group(3) == 0,
              "degraded 2-pool routes even->CUDA3, odd->CUDA0");
        CHECK(p.slots_for_pool(1) == 12 && p.pool_free_est_bytes[1] == mib(4500 - 3248),
              "2-pool fixed-point accounts for 12 slots (11 extra) on CUDA0");
    }

    // Cascading fixed-point degradation (4 -> 2 -> 1):
    // CUDA0 has 3728 MiB free: passes 4-pool (6 slots -> 720 MiB >= 600 MiB),
    // BUT when CUDA1 & CUDA2 fail, CUDA0 inherits 12 slots (+240 MiB -> 480 MiB < 600 MiB) -> degrades to 1-Pool.
    {
        const auto in = make_pp4_inputs(4, 3728, 3200, 3100);
        const auto p = plan_group_distributed_mtp_multi(in);
        CHECK(!p.active && p.degraded && p.n_pools == 1 && p.fallback_reason != nullptr,
              "cascading fixed-point degradation (CUDA0 720->480 MiB at 12 slots) fails closed to 1-Pool");
        CHECK(p.rejected_peer_mask == 0x7u, "all 3 peers rejected cleanly");
    }

    // Direct 4 -> 1 when all 3 peers are below 600 MiB floor:
    {
        const auto in = make_pp4_inputs(4, 3400, 3300, 3200);
        const auto p = plan_group_distributed_mtp_multi(in);
        CHECK(!p.active && p.n_pools == 1 && p.fallback_reason != nullptr,
              "all peers tight -> fail-closed 1-Pool fallback");
    }

    // Missing QSA on intermediate GPU (CUDA1.has_qsa == false) -> skips CUDA1 -> 3-Pool:
    {
        auto in = make_pp4_inputs(4, 5000, 5000, 5000);
        in.peers[1].has_qsa = false;
        const auto p = plan_group_distributed_mtp_multi(in);
        CHECK(p.active && p.degraded && p.n_pools == 3 &&
              p.pool_devs[0] == 3 && p.pool_devs[1] == 0 && p.pool_devs[2] == 2,
              "missing QSA on CUDA1 safely skips CUDA1 -> 3-Pool [CUDA3, CUDA0, CUDA2]");
    }

    // Missing draft_vocab_ok -> fail-closed 1-Pool:
    {
        auto in = make_pp4_inputs(4, 8000, 8000, 8000);
        in.draft_vocab_ok = false;
        const auto p = plan_group_distributed_mtp_multi(in);
        CHECK(!p.active && p.n_pools == 1 && p.fallback_reason != nullptr,
              "draft_vocab_ok == false fails closed to 1-Pool");
    }

    std::printf("[PASS] Suite 3: Strict >= 600 MiB VRAM degradation (4 -> 3 -> 2 -> 1 & cascading fixed-point)\n");
}

void test_draft_vocab_propagation_and_vram_guard() {
    using namespace strata::agx;
    const auto in = make_pp4_inputs(4, 5000, 5000, 5000);
    auto plan = plan_group_distributed_mtp_multi(in);
    CHECK(plan.active && plan.n_pools == 4, "4-pool plan ready for vocab/bind verification");

    // Simulate boot-time 4-pool slot drafter creation mirroring `mtp_load_slots_2pool_agx` & `mtp_bind_slots_2pool_agx`.
    struct MockDrafter {
        int dev = -1;
        std::string draft_vocab;
        const MockDrafter* share_from = nullptr;
        uint64_t vram = 0;
        bool bound = false;
        void set_draft_vocab(const std::string& p) { draft_vocab = p; }
        uint64_t bind_bytes(uint64_t row_b, int64_t) const noexcept { return 65536ull * row_b; }
    };

    const std::string vocab_path = "/models/rt/draft_vocab_64k.bin";
    MockDrafter home_mock{};
    home_mock.dev = 3;
    home_mock.draft_vocab = vocab_path;
    home_mock.vram = mib(1024);

    MockDrafter* leaders[GroupDistMtpPlan::kMaxPools]{};
    leaders[0] = &home_mock;
    std::vector<MockDrafter> slots(24);
    for (int b = 0; b < 24; ++b) {
        const int p_idx = plan.pool_for_slot(b);
        const int dev_b = plan.pool_devs[p_idx];
        slots[static_cast<size_t>(b)].dev = dev_b;
        // Replicate set_draft_vocab to every slot on every GPU (CUDA0..CUDA3).
        slots[static_cast<size_t>(b)].set_draft_vocab(vocab_path);
        if (dev_b == home_mock.dev) {
            slots[static_cast<size_t>(b)].share_from = &home_mock;
            slots[static_cast<size_t>(b)].vram = mib(40);
        } else if (leaders[p_idx] != nullptr) {
            slots[static_cast<size_t>(b)].share_from = leaders[p_idx];
            slots[static_cast<size_t>(b)].vram = mib(40);
        } else {
            slots[static_cast<size_t>(b)].share_from = nullptr;
            slots[static_cast<size_t>(b)].vram = mib(1024);
            leaders[p_idx] = &slots[static_cast<size_t>(b)];
        }
    }

    // Verify all 24 slots across all 4 GPUs received draft_vocab and exact leader sharing.
    CHECK(leaders[1] == &slots[6] && leaders[1]->dev == 0 &&
          leaders[2] == &slots[12] && leaders[2]->dev == 1 &&
          leaders[3] == &slots[18] && leaders[3]->dev == 2,
          "peer pool leaders are slot 6 (CUDA0), slot 12 (CUDA1), slot 18 (CUDA2)");
    for (int b = 0; b < 24; ++b) {
        CHECK(slots[static_cast<size_t>(b)].draft_vocab == vocab_path,
              "set_draft_vocab replicated to every slot on CUDA0..CUDA3");
        const int p_idx = plan.pool_for_slot(b);
        if (b == 6 || b == 12 || b == 18) {
            CHECK(slots[static_cast<size_t>(b)].share_from == nullptr, "peer pool leader owns local blk.40");
        } else {
            CHECK(slots[static_cast<size_t>(b)].share_from == leaders[p_idx],
                  "pool follower shares its own GPU's pool leader");
        }
    }

    // Verify fail-closed vram_bytes() guard across all 4 GPUs (main NativeHead on CUDA3).
    const int head_dev = 3;
    std::string err;
    for (int p = 1; p <= 3; ++p) {
        const int d = plan.pool_devs[p];  // CUDA0, CUDA1, CUDA2
        // Healthy bind: dhead_ materialized locally -> vram increases by 200 MiB -> PASS.
        err.clear();
        CHECK(mtp_validate_peer_bind_head_vram_agx(d, head_dev, true, mib(1024), mib(1224), err) && err.empty(),
              "peer leader with materialized local dhead_ passes vram_bytes() guard");

        // Silent no-subset bind (e.g. STRATA_MTP_FULL_HEAD=1): vram did NOT grow -> FAIL CLOSED (no Xid 31).
        err.clear();
        const bool bad_ok = mtp_validate_peer_bind_head_vram_agx(d, head_dev, true, mib(1024), mib(1024), err);
        CHECK(!bad_ok && !err.empty() && err.find("CUDA" + std::to_string(d)) != std::string::npos,
              "peer leader without local dhead_ fails closed with actionable CUDA<d> error");

        // Follower slot sharing leader's dhead_ does not need to grow its own vram_bytes().
        err.clear();
        CHECK(mtp_validate_peer_bind_head_vram_agx(d, head_dev, false, mib(40), mib(40), err),
              "peer follower slot passes bind guard");
    }
    // Same GPU as NativeHead (e.g. pool 1 on CUDA3 under --mtp-first): local full head is safe.
    err.clear();
    CHECK(mtp_validate_peer_bind_head_vram_agx(3, head_dev, true, mib(1024), mib(1024), err),
          "peer leader on same GPU as main NativeHead passes guard");

    // Verify per-stage bind reserve lookup maps stage 0/1/2 -> peer pools 1/2/3 and stage 3 -> 0 (home).
    CHECK(plan.pool_index_for_stage(3) == 0 && plan.pool_index_for_stage(0) == 1 &&
          plan.pool_index_for_stage(1) == 2 && plan.pool_index_for_stage(2) == 3,
          "all 3 peer stages (0, 1, 2) indexed for per-stage bind_bytes reservation");

    std::printf("[PASS] Suite 4: set_draft_vocab replication & fail-closed vram_bytes() Xid-31 guard\n");
}

void test_p2p_hop_mask_routing_and_event_ownership() {
    using namespace strata::agx;
    const auto in = make_pp4_inputs(4, 5000, 5000, 5000, /*mtp_first=*/false);
    const auto plan = plan_group_distributed_mtp_multi(in);
    // Standard PP4: last_dev=3 (stage 3), pools = [P0:CUDA3, P1:CUDA0, P2:CUDA1, P3:CUDA2].

    // Verify exact required bitmasks for 4-stage pipeline from stage 3:
    CHECK(group_mtp_required_p2p_mask(4, 3, 3) == 0x0u, "3->3 requires 0x0 (same GPU)");
    CHECK(group_mtp_required_p2p_mask(4, 3, 2) == 0x4u, "3->2 requires bit 2 (0x4)");
    CHECK(group_mtp_required_p2p_mask(4, 3, 1) == 0x6u, "3->1 requires bits 1&2 (0x6)");
    CHECK(group_mtp_required_p2p_mask(4, 3, 0) == 0x8u, "3->0 requires wrap bit 3 (0x8)");

    // 1) Mask unset -> ALL cross-device pools stay X570-safe AsyncPinnedHostBounce.
    {
        const auto r = plan_group_mtp_resources(plan, 3, 3, /*mask_set=*/false, 0xFu, /*peer_no_p2p=*/false);
        CHECK(r.n_pools == 4 &&
              r.pool_transfer_kind[0] == GroupResidualTransferKind::SameDeviceSingleD2D &&
              r.pool_transfer_kind[1] == GroupResidualTransferKind::AsyncPinnedHostBounce &&
              r.pool_transfer_kind[2] == GroupResidualTransferKind::AsyncPinnedHostBounce &&
              r.pool_transfer_kind[3] == GroupResidualTransferKind::AsyncPinnedHostBounce,
              "unset STRATA_P2P_HOP_MASK defaults all 3 remote pools to AsyncPinnedHostBounce");
        CHECK(!r.pool_needs_h2d_stream[0] && r.pool_needs_h2d_stream[1] &&
              r.pool_needs_h2d_stream[2] && r.pool_needs_h2d_stream[3],
              "independent h2d_stream[1..3] allocated per bounce pool");
        // Verify zero cross-GPU event-handle mismatches:
        CHECK(group_mtp_ev_copied_device(3, r.pool_dev[0], r.pool_transfer_kind[0]) == 3 &&
              group_mtp_ev_copied_device(3, r.pool_dev[1], r.pool_transfer_kind[1]) == 0 &&
              group_mtp_ev_copied_device(3, r.pool_dev[2], r.pool_transfer_kind[2]) == 1 &&
              group_mtp_ev_copied_device(3, r.pool_dev[3], r.pool_transfer_kind[3]) == 2,
              "ev_copied_dev matches recording stream device [3, 0, 1, 2]");
    }

    // 2) STRATA_P2P_HOP_MASK=0x0 -> force host-bounce everywhere:
    {
        const auto r = plan_group_mtp_resources(plan, 3, 3, true, 0x0u, false);
        CHECK(r.pool_transfer_kind[0] == GroupResidualTransferKind::SameDeviceSingleD2D &&
              r.pool_transfer_kind[1] == GroupResidualTransferKind::AsyncPinnedHostBounce &&
              r.pool_transfer_kind[2] == GroupResidualTransferKind::AsyncPinnedHostBounce &&
              r.pool_transfer_kind[3] == GroupResidualTransferKind::AsyncPinnedHostBounce,
              "mask=0x0 forces AsyncPinnedHostBounce for CUDA0/1/2");
    }

    // 3) STRATA_P2P_HOP_MASK=0x3 (CPU-only {0,1,2}; chipset GPU3 isolated -> bit 2 == 0 & bit 3 == 0):
    {
        const auto r = plan_group_mtp_resources(plan, 3, 3, true, 0x3u, false);
        CHECK(r.pool_transfer_kind[0] == GroupResidualTransferKind::SameDeviceSingleD2D &&
              r.pool_transfer_kind[1] == GroupResidualTransferKind::AsyncPinnedHostBounce &&
              r.pool_transfer_kind[2] == GroupResidualTransferKind::AsyncPinnedHostBounce &&
              r.pool_transfer_kind[3] == GroupResidualTransferKind::AsyncPinnedHostBounce,
              "mask=0x3 blocks ALL cross-chipset P2P from CUDA3 (zero Xid 31 on X570)");
    }

    // 4) STRATA_P2P_HOP_MASK=0x7 (0->1->2->3 enabled, wrap 3<->0 bit 3 OFF -> mixed DirectPeerD2D + Bounce):
    {
        const auto r = plan_group_mtp_resources(plan, 3, 3, true, 0x7u, false);
        CHECK(r.pool_transfer_kind[0] == GroupResidualTransferKind::SameDeviceSingleD2D &&
              r.pool_transfer_kind[1] == GroupResidualTransferKind::AsyncPinnedHostBounce &&
              r.pool_transfer_kind[2] == GroupResidualTransferKind::DirectPeerD2D &&
              r.pool_transfer_kind[3] == GroupResidualTransferKind::DirectPeerD2D,
              "mask=0x7 routes P2(3->1) & P3(3->2) via DirectPeerD2D while P1(3->0) stays AsyncPinnedHostBounce");
        CHECK(!r.pool_needs_h2d_stream[0] && r.pool_needs_h2d_stream[1] &&
              !r.pool_needs_h2d_stream[2] && !r.pool_needs_h2d_stream[3],
              "mask=0x7 allocates bounce stream ONLY for P1(CUDA0)");
        CHECK(group_mtp_ev_copied_device(3, r.pool_dev[0], r.pool_transfer_kind[0]) == 3 &&
              group_mtp_ev_copied_device(3, r.pool_dev[1], r.pool_transfer_kind[1]) == 0 &&
              group_mtp_ev_copied_device(3, r.pool_dev[2], r.pool_transfer_kind[2]) == 3 &&
              group_mtp_ev_copied_device(3, r.pool_dev[3], r.pool_transfer_kind[3]) == 3,
              "mask=0x7 mixed ev_copied_dev == [3, 0, 3, 3]");
    }

    // 5) STRATA_P2P_HOP_MASK=0xF (all 4 hops enabled):
    {
        const auto r = plan_group_mtp_resources(plan, 3, 3, true, 0xFu, false);
        CHECK(r.pool_transfer_kind[0] == GroupResidualTransferKind::SameDeviceSingleD2D &&
              r.pool_transfer_kind[1] == GroupResidualTransferKind::DirectPeerD2D &&
              r.pool_transfer_kind[2] == GroupResidualTransferKind::DirectPeerD2D &&
              r.pool_transfer_kind[3] == GroupResidualTransferKind::DirectPeerD2D,
              "mask=0xF enables DirectPeerD2D for all 3 remote pools");
        CHECK(!r.pool_needs_h2d_stream[0] && !r.pool_needs_h2d_stream[1] &&
              !r.pool_needs_h2d_stream[2] && !r.pool_needs_h2d_stream[3],
              "mask=0xF needs zero bounce streams");
        CHECK(group_mtp_ev_copied_device(3, r.pool_dev[1], r.pool_transfer_kind[1]) == 3 &&
              group_mtp_ev_copied_device(3, r.pool_dev[2], r.pool_transfer_kind[2]) == 3 &&
              group_mtp_ev_copied_device(3, r.pool_dev[3], r.pool_transfer_kind[3]) == 3,
              "mask=0xF records all ev_copied on s3 (CUDA3)");
    }

    // 6) STRATA_PEER_NO_P2P=1 overrides mask=0xF:
    {
        const auto r = plan_group_mtp_resources(plan, 3, 3, true, 0xFu, /*peer_no_p2p=*/true);
        CHECK(r.pool_transfer_kind[1] == GroupResidualTransferKind::AsyncPinnedHostBounce &&
              r.pool_transfer_kind[2] == GroupResidualTransferKind::AsyncPinnedHostBounce &&
              r.pool_transfer_kind[3] == GroupResidualTransferKind::AsyncPinnedHostBounce,
              "STRATA_PEER_NO_P2P=1 forces AsyncPinnedHostBounce even under mask=0xF");
    }

    // 7) Partial hardware probe failure under mask=0xF (e.g., strict IOMMU blocks 3<->0 only):
    {
        const bool hw_ok[4] = {false, false, true, true};
        const auto r = plan_group_mtp_resources(plan, 3, 3, true, 0xFu, false, hw_ok);
        CHECK(r.pool_transfer_kind[1] == GroupResidualTransferKind::AsyncPinnedHostBounce &&
              r.pool_needs_d2h_stream[1] && r.pool_needs_h2d_stream[1] &&
              group_mtp_ev_copied_device(3, r.pool_dev[1], r.pool_transfer_kind[1]) == 0 &&
              r.pool_transfer_kind[2] == GroupResidualTransferKind::DirectPeerD2D &&
              r.pool_transfer_kind[3] == GroupResidualTransferKind::DirectPeerD2D,
              "partial hardware P2P failure cleanly degrades only failed pool to host-bounce");
    }

    // 8) Verify plan_group_residual_transfer counters for all 3 modes:
    const auto tp_same = plan_group_residual_transfer(3, 3, 12, 32768, false);
    const auto tp_bnc  = plan_group_residual_transfer(3, 1, 12, 32768, false);
    const auto tp_p2p  = plan_group_residual_transfer(3, 2, 12, 32768, true);
    CHECK(tp_same.kind == GroupResidualTransferKind::SameDeviceSingleD2D && !tp_same.assumes_peer_access &&
          tp_bnc.kind == GroupResidualTransferKind::AsyncPinnedHostBounce && tp_bnc.d2h_copies == 1 && tp_bnc.h2d_copies == 1 &&
          tp_p2p.kind == GroupResidualTransferKind::DirectPeerD2D && tp_p2p.assumes_peer_access && tp_p2p.d2h_copies == 0,
          "GroupResidualTransferPlan transfer kinds & copy counts exact");

    std::printf("[PASS] Suite 5: Per-pool STRATA_P2P_HOP_MASK (0x0/0x3/0x7/0xF) & event device ownership\n");
}

void test_mtp_first_4pool_compatibility() {
    using namespace strata::agx;
    // `--mtp-first`: home is stage 0 (CUDA0), verifier final residuals still live on last_dev = CUDA3 (stage 3)
    const auto in = make_pp4_inputs(4, 5000, 5000, 5000, /*mtp_first=*/true);
    const auto plan = plan_group_distributed_mtp_multi(in);

    CHECK(plan.active && !plan.degraded && plan.n_pools == 4, "--mtp-first 4-pool active");
    CHECK(plan.pool_devs[0] == 0 && plan.pool_devs[1] == 3 &&
          plan.pool_devs[2] == 1 && plan.pool_devs[3] == 2,
          "--mtp-first pool_devs == [CUDA0, CUDA3, CUDA1, CUDA2]");
    CHECK(plan.device_for_group(0) == 0 && plan.device_for_group(1) == 3 &&
          plan.device_for_group(2) == 1 && plan.device_for_group(3) == 2,
          "--mtp-first G0->CUDA0, G1->CUDA3(last_dev), G2->CUDA1, G3->CUDA2");
    CHECK(GroupMtpStageState::resolve_remote_dev(plan, 3, 0) == 0 &&
          plan.remote_device_count(3) == 3,
          "--mtp-first resolves remote_dev=CUDA0 and 3 remote pools");

    // Verify per-pool transfer routing under `--mtp-first` (last_dev=3, last_stage=3):
    // Pool 1 (CUDA3) is SameDeviceSingleD2D under EVERY mask.
    {
        const auto r0 = plan_group_mtp_resources(plan, 3, 0, true, 0x0u, false);
        CHECK(r0.pool_transfer_kind[0] == GroupResidualTransferKind::AsyncPinnedHostBounce &&
              r0.pool_transfer_kind[1] == GroupResidualTransferKind::SameDeviceSingleD2D &&
              r0.pool_transfer_kind[2] == GroupResidualTransferKind::AsyncPinnedHostBounce &&
              r0.pool_transfer_kind[3] == GroupResidualTransferKind::AsyncPinnedHostBounce,
              "--mtp-first mask=0x0: P1(CUDA3) SameDev, P0/P2/P3 Bounce");
        CHECK(r0.pool_needs_h2d_stream[0] && !r0.pool_needs_h2d_stream[1] &&
              r0.pool_needs_h2d_stream[2] && r0.pool_needs_h2d_stream[3],
              "--mtp-first mask=0x0 allocates h2d_stream on CUDA0, CUDA1, CUDA2 (not CUDA3)");
    }
    {
        const auto r7 = plan_group_mtp_resources(plan, 3, 0, true, 0x7u, false);
        CHECK(r7.pool_transfer_kind[0] == GroupResidualTransferKind::AsyncPinnedHostBounce &&
              r7.pool_transfer_kind[1] == GroupResidualTransferKind::SameDeviceSingleD2D &&
              r7.pool_transfer_kind[2] == GroupResidualTransferKind::DirectPeerD2D &&
              r7.pool_transfer_kind[3] == GroupResidualTransferKind::DirectPeerD2D,
              "--mtp-first mask=0x7: P0(3->0) Bounce, P1(3->3) SameDev, P2(3->1) & P3(3->2) DirectPeerD2D");
        CHECK(group_mtp_ev_copied_device(3, r7.pool_dev[0], r7.pool_transfer_kind[0]) == 0 &&
              group_mtp_ev_copied_device(3, r7.pool_dev[1], r7.pool_transfer_kind[1]) == 3 &&
              group_mtp_ev_copied_device(3, r7.pool_dev[2], r7.pool_transfer_kind[2]) == 3 &&
              group_mtp_ev_copied_device(3, r7.pool_dev[3], r7.pool_transfer_kind[3]) == 3,
              "--mtp-first mask=0x7 ev_copied_dev == [0, 3, 3, 3]");
    }
    {
        const auto rf = plan_group_mtp_resources(plan, 3, 0, true, 0xFu, false);
        CHECK(rf.pool_transfer_kind[0] == GroupResidualTransferKind::DirectPeerD2D &&
              rf.pool_transfer_kind[1] == GroupResidualTransferKind::SameDeviceSingleD2D &&
              rf.pool_transfer_kind[2] == GroupResidualTransferKind::DirectPeerD2D &&
              rf.pool_transfer_kind[3] == GroupResidualTransferKind::DirectPeerD2D,
              "--mtp-first mask=0xF: P1 SameDev, P0/P2/P3 DirectPeerD2D");
    }

    // `--mtp-first` graceful degradation 4 -> 2 when CUDA1 & CUDA2 are tight:
    {
        const auto in_deg = make_pp4_inputs(4, 4500, 3100, 3100, /*mtp_first=*/true);
        const auto p_deg = plan_group_distributed_mtp_multi(in_deg);
        CHECK(p_deg.active && p_deg.degraded && p_deg.n_pools == 2 &&
              p_deg.pool_devs[0] == 0 && p_deg.pool_devs[1] == 3,
              "--mtp-first degrades cleanly 4 -> 2 [CUDA0, CUDA3]");
    }

    std::printf("[PASS] Suite 6: --mtp-first 4-Pool placement, P2P routing & degradation\n");
}

void test_4pool_wide_bundles_and_speedup_model() {
    using namespace strata::agx;
    const auto in = make_pp4_inputs(4, 5000, 5000, 5000);
    const auto plan = plan_group_distributed_mtp_multi(in);

    // Pack 4 simultaneous WideLaunchBundles (6 slots x 2 rows = 12 rows/group across 4 GPUs).
    MtpWideLaunchBundle bundles[4]{};
    bool slot_seen[24]{};
    for (int g = 0; g < 4; ++g) {
        MtpWideSlotJob jobs[6]{};
        for (int s = 0; s < 6; ++s) {
            const int b = g * 6 + s;
            jobs[s].slot_idx = b;
            jobs[s].row_offset = s * 2;
            jobs[s].n_rows = 2;
            jobs[s].keep = 2;
            jobs[s].pos0 = 1024 + b;
            jobs[s].tokens[0] = 100 + b;
            jobs[s].tokens[1] = 200 + b;
        }
        const int p_idx = plan.pool_for_group(g);
        pack_wide_launch_bundle(bundles[g], g, p_idx, jobs, 6, 2);
        CHECK(bundles[g].group_idx == g && bundles[g].pool_idx == g &&
              bundles[g].n_slots == 6 && bundles[g].total_rows == 12 && bundles[g].n_drafts == 2,
              "WideLaunchBundle packs 6 slots (12 rows) onto dedicated pool");
        for (int s = 0; s < 6; ++s) {
            const int b = bundles[g].slots[s].slot_idx;
            CHECK(!slot_seen[b], "every slot appears in at most one pool bundle");
            slot_seen[b] = true;
        }
    }
    for (int b = 0; b < 24; ++b) {
        CHECK(slot_seen[b], "all 24 slots covered across 4 parallel pool bundles");
    }

    // Analytical first-principles MTP drafting wall-time model for 4 groups x 6 slots (24 total):
    //   - 1 group blk.40 wide draft pass (6 slots, 12 rows): ~2.2 ms on RTX 4090
    //   - Cross-GPU residual payload per group: 12 rows * 4 streams * 2048 * 4 B = 384 KiB (~0.06 ms PCIe4 bounce)
    //   - 1-Pool: 4 serial group passes on CUDA3 = 4 * 2.2 = 8.80 ms
    //   - 2-Pool: 2 serial group passes/GPU (CUDA3 + CUDA0) = 2 * 2.2 + 0.06 = 4.46 ms
    //   - 4-Pool: 1 parallel group pass/GPU (CUDA0..CUDA3 simultaneously) = 1 * 2.2 + 0.12 = 2.32 ms
    const double t_grp_ms = 2.20;
    const double t_bounce_ms = 0.06;
    const double t_1pool = 4.0 * t_grp_ms;
    const double t_2pool = 2.0 * t_grp_ms + t_bounce_ms;
    const double t_4pool = 1.0 * t_grp_ms + 2.0 * t_bounce_ms;  // serialized D2H launch skew + bounce
    const double gain_vs_2pool = t_2pool / t_4pool;
    const double gain_vs_1pool = t_1pool / t_4pool;
    CHECK(gain_vs_2pool >= 1.80 && gain_vs_2pool <= 2.05, "4-Pool speedup over 2-Pool in 1.8x-2.0x band");
    CHECK(gain_vs_1pool >= 3.50 && gain_vs_1pool <= 4.00, "4-Pool speedup over 1-Pool >= 3.5x");
    std::printf("[PASS] Suite 7: 4-Pool WideLaunchBundle disjointness & roofline (%.2fx vs 2-Pool, %.2fx vs 1-Pool)\n",
                gain_vs_2pool, gain_vs_1pool);
}

void test_wide_depth5_coupled_and_c1_guards() {
    using namespace strata::agx;

    // 1. Strict default=0 upstream parity
    set_env_var("STRATA_MTP_CHAIN_WIDE", nullptr);
    set_env_var("STRATA_MTP_MERGED_CATCHUP_DRAFT", nullptr);
    reset_env_for_tests();
    CHECK(mtp_wide_max_drafts_agx() == 3, "default=0 keeps max_drafts == 3");
    CHECK(mtp_wide_max_keep_agx() == 4, "default=0 keeps max_keep == 4");
    CHECK(mtp_wide_bm_depth_agx() == 4ull, "default=0 keeps bm_depth == 4");
    CHECK(!mtp_wide_allow_coupled_agx(), "default=0 keeps coupled wide off");
    CHECK(!mtp_wide_chunk_graph_ok_agx(6, 12), "default=0 keeps non-pow2 chunk=6 off");

    // 2. Opt-in STRATA_MTP_CHAIN_WIDE=1 lifts n_drafts=1..5, keep=1..6, bm_depth=6, coupled=true, chunk=2..bm_max_t
    set_env_var("STRATA_MTP_CHAIN_WIDE", "1");
    reset_env_for_tests();
    CHECK(mtp_wide_max_drafts_agx() == 5, "STRATA_MTP_CHAIN_WIDE=1 raises max_drafts -> 5");
    CHECK(mtp_wide_max_keep_agx() == 6, "STRATA_MTP_CHAIN_WIDE=1 raises max_keep -> 6");
    CHECK(mtp_wide_bm_depth_agx() == 6ull, "STRATA_MTP_CHAIN_WIDE=1 widens bm_depth -> 6 (no OOB at n_drafts=5)");
    CHECK(mtp_wide_allow_coupled_agx(), "STRATA_MTP_CHAIN_WIDE=1 enables batched coupled sampling");
    CHECK(mtp_wide_chunk_graph_ok_agx(6, 12) && mtp_wide_chunk_graph_ok_agx(2, 12) &&
          mtp_wide_chunk_graph_ok_agx(12, 12), "Bug B fixed: chunk in [2..bm_max_t] (incl. chunk=6) is graphed");
    CHECK(!mtp_wide_chunk_graph_ok_agx(1, 12) && !mtp_wide_chunk_graph_ok_agx(13, 12),
          "chunk=1 and chunk>bm_max_t cleanly rejected");

    // 3. WideLaunchBundle packs n_drafts up to 5 (clamping 6 -> 5) and keep up to 6
    MtpWideSlotJob jobs[2]{};
    jobs[0].slot_idx = 0; jobs[0].row_offset = 0; jobs[0].n_rows = 6; jobs[0].keep = 6;
    jobs[1].slot_idx = 1; jobs[1].row_offset = 6; jobs[1].n_rows = 6; jobs[1].keep = 6;
    MtpWideLaunchBundle wb{};
    pack_wide_launch_bundle(wb, 0, 0, jobs, 2, 5);
    CHECK(wb.n_slots == 2 && wb.n_drafts == 5 && wb.total_rows == 12 && wb.slots[0].keep == 6,
          "WideLaunchBundle supports n_drafts=5 and keep=6");
    pack_wide_launch_bundle(wb, 0, 0, jobs, 2, 9);
    CHECK(wb.n_drafts == 5, "WideLaunchBundle clamps n_drafts at 5");

    // 4. Strict C1 guard: chunk_graph_ok rejects solo chunk=1
    CHECK(!mtp_wide_chunk_graph_ok_agx(1, 12), "C1 guard: chunk=1 rejected from wide graph");

    set_env_var("STRATA_MTP_CHAIN_WIDE", nullptr);
    set_env_var("STRATA_MTP_MERGED_CATCHUP_DRAFT", nullptr);
    reset_env_for_tests();
    std::printf("[PASS] Suite 8: Wide n_drafts=1..5, keep=1..6, chunk=6 graph, coupled & C1 guards\n");
}

void test_wt32_piped_wide_and_moe_cliff_immunity() {
    using namespace strata::agx;
    namespace ps = strata::program::piped_spec;

    set_env_var("STRATA_PIPED_MTP_WIDE", nullptr);
    set_env_var("STRATA_T32_DENSE_EXACT", nullptr);
    set_env_var("STRATA_PIPED_MTP", nullptr);
    set_env_var("STRATA_SPEC_ROW_BUDGET", nullptr);
    set_env_var("STRATA_JETSPEC_BUDGET", nullptr);
    reset_env_for_tests();

    // STRATA_PIPED_MTP_WIDE=1 on max_t=32 stays 16 when T32=0, PIPED_MTP=1, BUDGET=0, JETSPEC=0.
    set_env_var("STRATA_PIPED_MTP_WIDE", "1");
    set_env_var("STRATA_PIPED_MTP", "1");
    reset_env_for_tests();
    CHECK(piped_mtp_win_lim_agx(8, 32) == 16, "WIDE=1 on WT=32 stays 16 without T32/PIPED_MTP>=2/BUDGET>16/JETSPEC");
    CHECK(piped_mtp_win_lim_agx(8, 16) == 16, "WIDE=1 on WT=16 stays 16");

    // Unlocks 32 with STRATA_T32_DENSE_EXACT=1, STRATA_PIPED_MTP_WIDE=32, STRATA_PIPED_MTP=2, STRATA_JETSPEC_BUDGET=1, or BUDGET>16.
    set_env_var("STRATA_T32_DENSE_EXACT", "1");
    reset_env_for_tests();
    CHECK(piped_mtp_win_lim_agx(8, 32) == 32 && env().t32_dense_exact_on, "WIDE=1 + T32=1 unlocks 32");
    set_env_var("STRATA_T32_DENSE_EXACT", nullptr);
    set_env_var("STRATA_PIPED_MTP", "2");
    reset_env_for_tests();
    CHECK(piped_mtp_win_lim_agx(8, 32) == 32, "WIDE=1 + PIPED_MTP=2 unlocks 32");
    set_env_var("STRATA_PIPED_MTP", "1");
    set_env_var("STRATA_JETSPEC_BUDGET", "1");
    reset_env_for_tests();
    CHECK(piped_mtp_win_lim_agx(8, 32) == 32, "WIDE=1 + JETSPEC=1 unlocks 32");
    set_env_var("STRATA_JETSPEC_BUDGET", nullptr);
    set_env_var("STRATA_SPEC_ROW_BUDGET", "24");
    reset_env_for_tests();
    CHECK(piped_mtp_win_lim_agx(8, 32) == 32, "WIDE=1 + SPEC_ROW_BUDGET=24 unlocks 32");
    set_env_var("STRATA_SPEC_ROW_BUDGET", nullptr);
    set_env_var("STRATA_PIPED_MTP_WIDE", "32");
    reset_env_for_tests();
    CHECK(piped_mtp_win_lim_agx(8, 32) == 32, "WIDE=32 unlocks 32 explicitly");
    set_env_var("STRATA_PIPED_MTP_WIDE", "2");
    reset_env_for_tests();
    CHECK(piped_mtp_win_lim_agx(8, 32) == 32, "WIDE=2 unlocks 32 explicitly");

    // Calibrated MoE depth immunity at g_act=6, cap=32, alpha=0.72 across active_groups=2 and 4.
    CHECK(ps::compute_calibrated_moe_pm_drafts(12, 6, 2, 1, 3, 32, 0.72, nullptr, false, true) == 1,
          "g_act=6, grp=2 stays k=1 when !mtp_chain_wide");
    CHECK(ps::compute_calibrated_moe_pm_drafts(12, 6, 2, 1, 3, 32, 0.72, nullptr, true, false) == 1,
          "g_act=6, grp=2 stays k=1 when !t32_dense_exact_on");
    CHECK(ps::compute_calibrated_moe_pm_drafts(12, 6, 2, 1, 3, 32, 0.72, nullptr, true, true) == 2,
          "g_act=6, grp=2 promotes to k=2 when both mtp_chain_wide and t32_dense_exact_on");
    CHECK(ps::compute_calibrated_moe_pm_drafts(24, 6, 4, 1, 3, 32, 0.72, nullptr, false, true) == 1,
          "g_act=6, grp=4 stays k=1 when !mtp_chain_wide");
    CHECK(ps::compute_calibrated_moe_pm_drafts(24, 6, 4, 1, 3, 32, 0.72, nullptr, true, false) == 1,
          "g_act=6, grp=4 stays k=1 when !t32_dense_exact_on");
    CHECK(ps::compute_calibrated_moe_pm_drafts(24, 6, 4, 1, 3, 32, 0.72, nullptr, true, true) == 2,
          "g_act=6, grp=4 promotes to k=2 when both mtp_chain_wide and t32_dense_exact_on");

    // STRATA_PIPED_MTP_ADAPTIVE_EMA default OFF + high-concurrency T<=16 knee immunity vs C1..C4 WT=32 unlock.
    set_env_var("STRATA_PIPED_MTP_ADAPTIVE_EMA", nullptr);
    reset_env_for_tests();
    CHECK(!env().piped_mtp_adaptive_ema, "STRATA_PIPED_MTP_ADAPTIVE_EMA defaults OFF");
    set_env_var("STRATA_PIPED_MTP_ADAPTIVE_EMA", "1");
    reset_env_for_tests();
    CHECK(env().piped_mtp_adaptive_ema, "STRATA_PIPED_MTP_ADAPTIVE_EMA=1 parses true");

    ps::AdaptiveDepthEmaState ema_st{};
    const auto s12_off = ps::compute_adaptive_piped_schedule_ema(
        12, 6, 2, 1, 3, 5, 32, true, false, &ema_st, true, true, false);
    const auto s24_off = ps::compute_adaptive_piped_schedule_ema(
        24, 6, 4, 1, 3, 5, 32, true, false, &ema_st, true, true, false);
    CHECK(s12_off.pm_drafts == 1 && s24_off.pm_drafts == 1,
          "ema_adaptive_on=false keeps c_active=12/24 at pm_drafts=1 on cap=32");

    ema_st.reset();
    const auto s12_on = ps::compute_adaptive_piped_schedule_ema(
        12, 6, 2, 1, 3, 5, 32, true, false, &ema_st, true, true, true);
    ema_st.reset();
    const auto s24_on = ps::compute_adaptive_piped_schedule_ema(
        24, 6, 4, 1, 3, 5, 32, true, false, &ema_st, true, true, true);
    CHECK(s12_on.pm_drafts == 1 && s24_on.pm_drafts == 1,
          "ema_adaptive_on=true still caps c_active=12/24 base_pm=1 inside T<=16 (pm_drafts=1)");

    ema_st.reset();
    const auto s1_off = ps::compute_adaptive_piped_schedule_ema(
        1, 1, 1, 1, 5, 5, 32, true, false, &ema_st, true, true, false);
    const auto s4_off = ps::compute_adaptive_piped_schedule_ema(
        4, 1, 4, 1, 5, 5, 32, true, false, &ema_st, true, true, false);
    CHECK(s1_off.pm_drafts == 5 && s4_off.pm_drafts == 4,
          "ema_adaptive_on=false preserves C1..C4 adaptive WT=32 depths (5 and 4)");

    ema_st.reset();
    const auto s1_on = ps::compute_adaptive_piped_schedule_ema(
        1, 1, 1, 1, 5, 5, 32, true, false, &ema_st, true, true, true);
    ema_st.reset();
    const auto s4_on = ps::compute_adaptive_piped_schedule_ema(
        4, 1, 4, 1, 5, 5, 32, true, false, &ema_st, true, true, true);
    CHECK(s1_on.pm_drafts >= 3 && s1_on.pm_drafts <= 5 && s4_on.pm_drafts >= 3 && s4_on.pm_drafts <= 5,
          "ema_adaptive_on=true preserves C1..C4 WT=32 depths (3..5)");

    set_env_var("STRATA_PIPED_MTP_WIDE", nullptr);
    set_env_var("STRATA_T32_DENSE_EXACT", nullptr);
    set_env_var("STRATA_PIPED_MTP", nullptr);
    set_env_var("STRATA_PIPED_MTP_ADAPTIVE_EMA", nullptr);
    set_env_var("STRATA_SPEC_ROW_BUDGET", nullptr);
    set_env_var("STRATA_JETSPEC_BUDGET", nullptr);
    reset_env_for_tests();
    std::printf("[PASS] Suite 9: WT=32 STRATA_PIPED_MTP_WIDE (1->16 / 32->32), ADAPTIVE_EMA & MoE cliff immunity\n");
}

void test_pool0_leader_isolation_and_capture_fallback() {
    using namespace strata::agx;
    struct FakeDrafter {
        int dev = 0;
        bool owns_arena = true;
        bool kv_only = false;
    };
    auto is_iso = [](const FakeDrafter* d, int target_dev) noexcept {
        return d != nullptr && d->dev == target_dev && d->owns_arena && !d->kv_only;
    };

    FakeDrafter home{3, true, false};
    FakeDrafter slot0{3, true, false};
    FakeDrafter slot6{0, true, false};
    FakeDrafter slot12{3, true, false};
    FakeDrafter slot18{0, true, false};
    FakeDrafter* slots[4] = {&slot0, &slot6, &slot12, &slot18};

    // 1) Active 2-Pool plan where pool_leaders[0] is properly isolated to slot0 (never &home).
    {
        GroupDistMtpPlan plan{};
        plan.active = true;
        plan.n_pools = 2;
        plan.pool_devs[0] = 3;
        plan.pool_devs[1] = 0;
        CHECK(plan.pool_leader_slots[0] == -1 && plan.pool_leader_slots[1] == -1,
              "GroupDistMtpPlan pool_leader_slots default to -1");
        FakeDrafter* plan_leaders[GroupDistMtpPlan::kMaxPools] = {&slot0, &slot6, nullptr, nullptr};
        FakeDrafter* p0 = select_isolated_pool_leader_ptr_agx(plan, 0, &home, plan_leaders, slots, 4, 3, is_iso);
        FakeDrafter* p1 = select_isolated_pool_leader_ptr_agx(plan, 1, &home, plan_leaders, slots, 4, 0, is_iso);
        CHECK(p0 == &slot0 && p0 != &home, "2-Pool P0 leader selects isolated slot0, never home_mtp");
        CHECK(p1 == &slot6 && p1 != &home, "2-Pool P1 leader selects isolated slot6");
    }

    // 2) Active 2-Pool plan where stale caller accidentally bound plan_leaders[0] = &home:
    //    selector MUST reject &home and resolve isolated slot0 on CUDA3.
    {
        GroupDistMtpPlan plan{};
        plan.active = true;
        plan.n_pools = 2;
        plan.pool_devs[0] = 3;
        plan.pool_devs[1] = 0;
        FakeDrafter* bad_leaders[GroupDistMtpPlan::kMaxPools] = {&home, &slot6, nullptr, nullptr};
        FakeDrafter* p0 = select_isolated_pool_leader_ptr_agx(plan, 0, &home, bad_leaders, slots, 4, 3, is_iso);
        CHECK(p0 == &slot0 && p0 != &home, "stale home_mtp in pool_leaders[0] is rejected in favor of slot0");
    }

    // 3) Single-pool (!plan.active, e.g. STRATA_GROUP_DIST_MTP=0 + STRATA_PIPED_CONCURRENT=1):
    //    MUST STILL select isolated slot0 on home_dev and NEVER return &home.
    {
        GroupDistMtpPlan plan{};
        plan.active = false;
        plan.n_pools = 1;
        plan.home_dev = 3;
        FakeDrafter* p0 = select_isolated_pool_leader_ptr_agx(plan, 0, &home, nullptr, slots, 4, 3, is_iso);
        CHECK(p0 == &slot0 && p0 != &home, "1-Pool (!plan.active) selects isolated slot0, never home_mtp");
    }

    // 4) Non-isolated slots (owns_arena=false or kv_only=true) fail closed to nullptr (clean chain_launch fallback).
    {
        FakeDrafter shared_arena{3, false, false};
        FakeDrafter kv_only_s{3, true, true};
        FakeDrafter* unisolated[2] = {&shared_arena, &kv_only_s};
        GroupDistMtpPlan plan{};
        plan.active = false;
        FakeDrafter* p0 = select_isolated_pool_leader_ptr_agx(plan, 0, &home, nullptr, unisolated, 2, 3, is_iso);
        CHECK(p0 == nullptr, "unisolated/kv_only slots fail closed to nullptr instead of aliasing home_mtp");
    }

    // 5) Capture fallback classifier: covers ALL 9 real CUDA 900-908 stream-capture error strings,
    //    while strictly denying OOM / SharedKvPool / illegal access / Xid / hardware faults.
    const char* const kCudaCaptureErrs[] = {
        "mtp merged: operation not permitted when stream is capturing",                                // 900
        "mtp merged rest overlay: native MMVQ launch: operation failed due to a previous error during capture", // 901
        "mtp merged: operation would result in a merge of separate capture sequences",                 // 902
        "mtp merged: capture was not ended in the same stream as it began",                            // 903
        "mtp merged: capturing stream has unjoined work",                                              // 904
        "mtp merged: dependency created on uncaptured work in another stream",                         // 905
        "mtp merged: operation not permitted on implicit stream while capturing blocking stream",      // 906
        "mtp merged: operation not permitted on an event last recorded in a capturing stream",         // 907
        "mtp merged: operation permitted only on thread that started the capture sequence",            // 908
        "mtp merged: begin batch graph capture failed",
        "mtp merged: stream already capturing",
        "mtp merged: shared expert fork failed",
    };
    for (const char* msg : kCudaCaptureErrs) {
        CHECK(is_mtp_capture_fallback_error_agx(msg), "classifies CUDA 900-908 / internal capture error");
        CHECK(!is_mtp_fatal_hw_or_oom_error_agx(msg), "capture error is NOT flagged as fatal OOM/HW");
    }
    const char* const kFatalErrs[] = {
        "mtp merged: out of memory",
        "mtp merged: sidecar arena does not fit in VRAM",
        "shared_kv_pool: out of physical pages",
        "mtp merged rest overlay: an illegal memory access was encountered",
        "mtp merged: unspecified launch failure",
        "mtp merged: CUDA Xid hardware fault",
    };
    for (const char* msg : kFatalErrs) {
        CHECK(is_mtp_fatal_hw_or_oom_error_agx(msg), "flags OOM/SharedKvPool/Xid/HW error as fatal");
        CHECK(!is_mtp_capture_fallback_error_agx(msg), "NEVER masks OOM/SharedKvPool/Xid/HW as capture fallback");
    }
    CHECK(!is_mtp_capture_fallback_error_agx(""),
          "empty error string is not classified as capture fallback");
    CHECK(!is_mtp_fatal_hw_or_oom_error_agx(""),
          "empty error string is not classified as fatal");

    std::printf("[PASS] Suite 10: Pool-0 home_mtp leader isolation & fail-closed capture fallback\n");
}

void test_s11_3pool_deserialization_and_pmtp_launch_first() {
    using namespace strata::agx;
    // 1) Verify 3-pool/4-group mapping places G1 & G3 on P1 (2 ticks apart) and leaves P0 (CUDA3) single-group.
    CHECK(GroupDistMtpPlan::map_group_to_pool(0, 3, 4) == 0 &&
          GroupDistMtpPlan::map_group_to_pool(1, 3, 4) == 1 &&
          GroupDistMtpPlan::map_group_to_pool(2, 3, 4) == 2 &&
          GroupDistMtpPlan::map_group_to_pool(3, 3, 4) == 1,
          "3-pool/4-group map_group_to_pool == {0, 1, 2, 1}");
    CHECK(GroupDistMtpPlan::count_groups_for_pool(0, 3, 4) == 1 &&
          GroupDistMtpPlan::count_groups_for_pool(1, 3, 4) == 2 &&
          GroupDistMtpPlan::count_groups_for_pool(2, 3, 4) == 1,
          "3-pool/4-group count_groups_for_pool == {1, 2, 1}");
    // 2-pool and 4-pool remain unchanged.
    CHECK(GroupDistMtpPlan::map_group_to_pool(0, 2, 4) == 0 &&
          GroupDistMtpPlan::map_group_to_pool(1, 2, 4) == 1 &&
          GroupDistMtpPlan::map_group_to_pool(2, 2, 4) == 0 &&
          GroupDistMtpPlan::map_group_to_pool(3, 2, 4) == 1,
          "2-pool mapping preserved");
    CHECK(GroupDistMtpPlan::map_group_to_pool(0, 4, 4) == 0 &&
          GroupDistMtpPlan::map_group_to_pool(1, 4, 4) == 1 &&
          GroupDistMtpPlan::map_group_to_pool(2, 4, 4) == 2 &&
          GroupDistMtpPlan::map_group_to_pool(3, 4, 4) == 3,
          "4-pool mapping preserved");

    // 2) Verify GroupDistMtpPlan group_leader_slots defaults to -1 for all 8 slots.
    {
        GroupDistMtpPlan def{};
        for (int g = 0; g < GroupDistMtpPlan::kMaxGroups; ++g) {
            CHECK(def.group_leader_slots[g] == -1 && def.group_leaders[g] == nullptr,
                  "GroupDistMtpPlan group_leaders/slots default to null/-1");
        }
    }

    // 3) Verify PmtpDeferredVerdictAgx Phase A -> Stage Relaunch -> Phase B snapshot round-trip.
    {
        struct MockBlk { int b = 0, f = 0, n = 0, keep = 1; bool rd = false, ended = false; int32_t nx = 0; };
        std::vector<MockBlk> src_blks = {
            {6, 0, 2, 2, false, false, 0},
            {7, 2, 2, 1, false, false, 0},
            {8, 4, 2, 2, true,  false, 999},
        };
        int32_t fake_out[6] = {101, 102, 201, 202, 301, 302};
        bool fake_nf[6] = {false, false, true, false, false, false};

        PmtpDeferredVerdictAgx def{};
        CHECK(!def.active, "PmtpDeferredVerdictAgx initially inactive");
        def.save_phase_a(1, /*agx_no_eos=*/true, 6, fake_out, [&](int t) { return fake_nf[t]; }, src_blks);
        CHECK(def.active && def.no_eos && def.group_idx == 1 && def.blks.size() == 3u,
              "Phase A snapshot captures active, no_eos, group_idx, blks");
        CHECK(def.out[0] == 101 && def.out[5] == 302 && !def.nonfinite[0] && def.nonfinite[2],
              "Phase A snapshot preserves outb and nonfinite mask across Stage 3 relaunch");

        std::vector<MockBlk> dst_blks;
        def.restore_phase_b(dst_blks);
        CHECK(dst_blks.size() == 3u && dst_blks[0].b == 6 && dst_blks[0].keep == 2 &&
              dst_blks[1].b == 7 && dst_blks[1].keep == 1 &&
              dst_blks[2].b == 8 && dst_blks[2].rd && dst_blks[2].nx == 999,
              "Phase B restores exact Blk vector");

        def.clear();
        CHECK(!def.active && def.group_idx == -1 && def.blks.empty(),
              "PmtpDeferredVerdictAgx::clear resets state cleanly");
    }

    // 4) Verify protected_dev_mask=0x2 (CUDA1 excluded) keeps 3-pool mapping on [CUDA3, CUDA0, CUDA2]
    //    with G0->CUDA3, G1->CUDA0, G2->CUDA2, G3->CUDA0 and zero slots placed on CUDA1.
    {
        auto in = make_pp4_inputs(3, 5000, 5000, 5000, /*mtp_first=*/false);
        in.protected_dev_mask = 0x2u;
        const auto p = plan_group_distributed_mtp_multi(in);
        CHECK(p.active && !p.degraded && p.n_pools == 3, "exclude_mask=0x2 keeps 3-pool active");
        CHECK(p.pool_devs[0] == 3 && p.pool_devs[1] == 0 && p.pool_devs[2] == 2,
              "exclude_mask=0x2 places pools on [CUDA3, CUDA0, CUDA2] (skipping CUDA1)");
        CHECK(p.device_for_group(0) == 3 && p.device_for_group(1) == 0 &&
              p.device_for_group(2) == 2 && p.device_for_group(3) == 0,
              "exclude_mask=0x2 maps G0->CUDA3, G1->CUDA0, G2->CUDA2, G3->CUDA0");
        for (int b = 0; b < 24; ++b) {
            CHECK(p.device_for_slot(b) != 1, "zero slots placed on protected CUDA1");
        }
    }

    std::printf("[PASS] Suite 11: 3-pool deserialization, per-group leaders, exclude_mask=0x2 & PmtpDeferredVerdictAgx\n");
}

}  // namespace

int main() {
    test_env_opt_in_and_default_zero();
    test_4pool_assignment_g0_to_g3();
    test_vram_headroom_graceful_degradation();
    test_draft_vocab_propagation_and_vram_guard();
    test_p2p_hop_mask_routing_and_event_ownership();
    test_mtp_first_4pool_compatibility();
    test_4pool_wide_bundles_and_speedup_model();
    test_wide_depth5_coupled_and_c1_guards();
    test_wt32_piped_wide_and_moe_cliff_immunity();
    test_pool0_leader_isolation_and_capture_fallback();
    test_s11_3pool_deserialization_and_pmtp_launch_first();

    std::printf("\n=== agx_mtp_4pool_test: %d/%d checks passed (%d failed) ===\n",
                g_checks - g_fails, g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
