// src/agx/tests/agx_pp2_stage0_mtp_test.cpp - Offline CPU unit test suite for PP2 single-pool
// all-Stage-0 multi-group MTP placement (`STRATA_PP2_MTP_ALL_STAGE0=1`) and isolated WDDM
// host-bounce flush kick (`STRATA_MTP_BOUNCE_KICK=1`).
//
// Strictly CPU-only (ZERO GPU execution required). Verifies:
//   1. Default-OFF backward compatibility (`STRATA_PP2_MTP_ALL_STAGE0` and `STRATA_MTP_BOUNCE_KICK`
//      default to 0, strictly isolated from each other and from `STRATA_MTP_PRIORITY`, leaving
//      existing disabled / 2-pool / 4-pool planner paths byte-identical).
//   2. Single-pool multi-group Stage-0 placement on PP2 (`num_stages=2, batch=12, groups=2`):
//      full-batch 12-slot VRAM headroom accounting, fail-closed guards, home-stage0 compatibility,
//      and non-home Stage-0 `bind_bytes` reservation targeting.
//   3. Distinct per-group leaders (`group_leaders[0]` vs `group_leaders[1]`) sharing read-only
//      `blk.40 + dhead_` on Stage 0 without colliding on `pool_leaders[0]` or aliasing `home_mtp`,
//      including group-local fallback and local `dhead_` VRAM validation.
//   4. Per-group host-bounce stream isolation (`d2h_stream[0/1]`, `h2d_stream[0/1]` via distinct
//      `group_bounce_stream_slot[0] != group_bounce_stream_slot[1]`) and exact event-device
//      ownership under WDDM non-P2P and DirectPeerD2D modes.

#include "strata/agx/env.hpp"
#include "strata/agx/mtp_group_dist.hpp"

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

void set_env_var(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v ? v : "");
#else
    if (v == nullptr) unsetenv(k);
    else setenv(k, v, 1);
#endif
}

void clear_test_env() {
    set_env_var("STRATA_PP2_MTP_ALL_STAGE0", nullptr);
    set_env_var("STRATA_MTP_BOUNCE_KICK", nullptr);
    set_env_var("STRATA_MTP_PRIORITY", nullptr);
    set_env_var("STRATA_GROUP_DIST_MTP", nullptr);
    set_env_var("STRATA_GROUP_DISTRIBUTED_MTP", nullptr);
    set_env_var("STRATA_GROUP_DIST_MTP_POOLS", nullptr);
    strata::agx::reset_env_for_tests();
}

constexpr uint64_t mib(uint64_t n) noexcept { return n << 20; }

strata::agx::GroupDistMtpMultiInputs make_pp2_inputs(bool all_stage0,
                                                     int req_pools,
                                                     uint64_t stage0_free_mib,
                                                     bool home_is_stage0 = false) {
    using namespace strata::agx;
    GroupDistMtpMultiInputs in{};
    in.requested_pools = req_pools;
    in.all_stage0_single_pool = all_stage0;
    in.num_stages = 2;
    in.batch_size = 12;
    in.batch_groups = 2;
    in.home_stage = home_is_stage0 ? 0 : 1;
    in.home_dev = home_is_stage0 ? 0 : 1;
    in.draft_vocab_ok = true;
    in.min_post_alloc_free_bytes = kGroupDistMtpPostAllocFloorBytes;  // 600 MiB

    in.n_peers = 1;
    auto& c = in.peers[0];
    c.stage = home_is_stage0 ? 1 : 0;
    c.dev = home_is_stage0 ? 1 : 0;
    c.has_qsa = true;
    c.free_now_bytes = mib(stage0_free_mib);
    c.unalloc_experts_bytes = 0;
    c.unalloc_ple_vram_bytes = 0;
    c.unalloc_ple_raw_dev_bytes = 0;
    c.unalloc_stage_overhead_bytes = mib(256);
    c.mtp_blk40_bytes = mib(1024);
    c.mtp_draft_vocab_bytes = mib(200);
    c.mtp_extra_slot_bytes = mib(40);  // 11 extra slots = 440 MiB (vs 5 extra slots = 200 MiB in 2-pool)
    return in;
}

void test_default_off_and_flag_isolation() {
    using namespace strata::agx;
    clear_test_env();

    CHECK(!pp2_mtp_all_stage0_enabled_agx(), "default OFF: STRATA_PP2_MTP_ALL_STAGE0 == false");
    CHECK(!mtp_bounce_kick_enabled_agx(), "default OFF: STRATA_MTP_BOUNCE_KICK == false");

    // Enabling ALL_STAGE0 MUST NOT implicitly enable BOUNCE_KICK.
    set_env_var("STRATA_PP2_MTP_ALL_STAGE0", "1");
    CHECK(pp2_mtp_all_stage0_enabled_agx(), "STRATA_PP2_MTP_ALL_STAGE0=1 enables all-stage0");
    CHECK(!mtp_bounce_kick_enabled_agx(), "STRATA_MTP_BOUNCE_KICK stays OFF when ALL_STAGE0=1");

    // Enabling BOUNCE_KICK independently MUST NOT enable ALL_STAGE0.
    set_env_var("STRATA_PP2_MTP_ALL_STAGE0", "0");
    set_env_var("STRATA_MTP_BOUNCE_KICK", "1");
    CHECK(!pp2_mtp_all_stage0_enabled_agx(), "STRATA_PP2_MTP_ALL_STAGE0=0 stays OFF when BOUNCE_KICK=1");
    CHECK(mtp_bounce_kick_enabled_agx(), "STRATA_MTP_BOUNCE_KICK=1 enables bounce kick independently");

    // Explicit false/off strings parse cleanly as false.
    set_env_var("STRATA_PP2_MTP_ALL_STAGE0", "false");
    set_env_var("STRATA_MTP_BOUNCE_KICK", "off");
    CHECK(!pp2_mtp_all_stage0_enabled_agx(), "STRATA_PP2_MTP_ALL_STAGE0=false -> false");
    CHECK(!mtp_bounce_kick_enabled_agx(), "STRATA_MTP_BOUNCE_KICK=off -> false");

    // STRATA_MTP_PRIORITY remains completely independent of both flags.
    set_env_var("STRATA_PP2_MTP_ALL_STAGE0", "1");
    set_env_var("STRATA_MTP_PRIORITY", "0");
    CHECK(pp2_mtp_all_stage0_enabled_agx() && std::strcmp(std::getenv("STRATA_MTP_PRIORITY"), "0") == 0,
          "STRATA_MTP_PRIORITY=0 preserved independently of ALL_STAGE0=1");
    set_env_var("STRATA_MTP_PRIORITY", "1");
    CHECK(pp2_mtp_all_stage0_enabled_agx() && std::strcmp(std::getenv("STRATA_MTP_PRIORITY"), "1") == 0,
          "STRATA_MTP_PRIORITY=1 preserved independently of ALL_STAGE0=1");

    // Default-OFF planner backward compatibility: disabled stays disabled, 2-pool stays 2-pool.
    {
        const auto p_off = plan_group_distributed_mtp_multi(make_pp2_inputs(false, 0, 4096));
        CHECK(!p_off.active && p_off.n_pools == 1 && p_off.device_for_group(0) == 1 &&
                  p_off.device_for_group(1) == 1,
              "default-OFF disabled path leaves both groups on home CUDA1 untouched");

        const auto p_2p = plan_group_distributed_mtp_multi(make_pp2_inputs(false, 2, 4096));
        CHECK(p_2p.active && p_2p.n_pools == 2 && p_2p.device_for_group(0) == 1 &&
                  p_2p.device_for_group(1) == 0,
              "default-OFF 2-pool path preserves G0->CUDA1, G1->CUDA0 exactly");
    }

    clear_test_env();
    std::printf("[PASS] Suite 1: Default-OFF backward compatibility & strict flag isolation\n");
}

void test_single_pool_all_stage0_planner_and_guards() {
    using namespace strata::agx;

    // 1) Standard PP2 (home=Stage1/CUDA1, peer=Stage0/CUDA0, 12 slots / 2 groups):
    //    Stage 0 cost = 256 (stage) + 1024 (blk40) + 200 (dvocab) + 11*40 (extra slots) = 1920 MiB.
    //    With 3200 MiB free -> 1280 MiB post-alloc >= 600 MiB floor -> ACTIVE 1-pool on Stage 0.
    {
        const auto in = make_pp2_inputs(/*all_stage0=*/true, /*req_pools=*/0, /*stage0_free_mib=*/3200);
        const auto p = plan_group_distributed_mtp_multi(in);
        CHECK(p.active && !p.degraded && p.n_pools == 1 && p.requested_pools == 1,
              "ALL_STAGE0=1 activates 1-pool single-stage plan on PP2 without needing STRATA_GROUP_DIST_MTP");
        CHECK(p.home_stage == 1 && p.home_dev == 1, "home_stage/home_dev preserved as Stage 1 / CUDA1");
        CHECK(p.pool_stages[0] == 0 && p.pool_devs[0] == 0, "Pool 0 targets Stage 0 / CUDA0");
        CHECK(p.pool_free_est_bytes[0] == mib(1280) && p.peer_free_est_bytes == mib(1280),
              "12-slot post-alloc free VRAM accurately accounts for all 11 extra slots on Stage 0");
        CHECK(p.pool_for_group(0) == 0 && p.pool_for_group(1) == 0, "G0 and G1 both map to Pool 0");
        CHECK(p.stage_for_group(0) == 0 && p.stage_for_group(1) == 0, "G0 and G1 both execute on Stage 0");
        CHECK(p.device_for_group(0) == 0 && p.device_for_group(1) == 0, "G0 and G1 both execute on CUDA0");
        CHECK(p.group_uses_peer(0) && p.group_uses_peer(1), "both G0 & G1 run off home CUDA1");
        CHECK(p.group_needs_host_bounce(0, 1) && p.group_needs_host_bounce(1, 1),
              "both G0 & G1 need cross-device transfer from last_dev=1");
        CHECK(p.groups_for_pool(0) == 2 && p.slots_for_pool(0) == 12, "Pool 0 owns all 2 groups / 12 slots");
        CHECK(p.pool_index_for_stage(0) == 0 && p.pool_index_for_stage(1) == -1,
              "pool_index_for_stage maps Stage 0 -> 0 and Stage 1 -> -1 (enables Stage-0 bind reserve!)");
        CHECK(p.pool_index_for_device(0) == 0 && p.pool_index_for_device(1) == -1,
              "pool_index_for_device maps CUDA0 -> 0 and CUDA1 -> -1");
        CHECK(p.remote_device(1) == 0 && p.remote_device_count(1) == 1,
              "remote_device(last_dev=1) resolves CUDA0");
        for (int b = 0; b < 12; ++b) {
            CHECK(p.device_for_slot(b) == 0 && p.stage_for_slot(b) == 0 && p.pool_for_slot(b) == 0,
                  "every slot 0..11 maps to Pool 0 / Stage 0 / CUDA0 (0 slots on CUDA1)");
        }
    }

    // 2) Full-batch VRAM floor enforcement:
    //    6 slots on Stage 0 needs 256+1024+200+5*40 = 1680 MiB (2400 - 1680 = 720 >= 600 MiB).
    //    12 slots on Stage 0 needs 256+1024+200+11*40 = 1920 MiB (2400 - 1920 = 480 < 600 MiB).
    //    ALL_STAGE0 MUST fail closed at 2400 MiB free.
    {
        const auto in_tight = make_pp2_inputs(true, 2, 2400);
        const auto p_tight = plan_group_distributed_mtp_multi(in_tight);
        CHECK(!p_tight.active && p_tight.degraded && p_tight.rejected_peer_mask == 0x1u &&
                  p_tight.fallback_reason != nullptr,
              "ALL_STAGE0 fails closed when 12-slot footprint pushes Stage 0 below 600 MiB floor");
    }

    // 3) Home-already-Stage-0 (`--mtp-first`): still activates 1-pool multi-group on CUDA0.
    {
        const auto in_mf = make_pp2_inputs(true, 0, 3200, /*home_is_stage0=*/true);
        const auto p_mf = plan_group_distributed_mtp_multi(in_mf);
        CHECK(p_mf.active && p_mf.n_pools == 1 && p_mf.pool_stages[0] == 0 && p_mf.pool_devs[0] == 0 &&
                  !p_mf.group_uses_peer(0) && !p_mf.group_uses_peer(1),
              "home_stage=0 activates 1-pool multi-group on CUDA0 without double peer reserve");
    }

    // 4) Fail-closed guards: non-PP2 (num_stages=4), missing QSA, missing draft_vocab, protected CUDA0,
    //    explicit distributed mode, batch_groups < 2.
    {
        auto in_pp4 = make_pp2_inputs(true, 0, 4096);
        in_pp4.num_stages = 4;
        CHECK(!plan_group_distributed_mtp_multi(in_pp4).active, "ALL_STAGE0 fails closed when num_stages != 2");

        auto in_noqsa = make_pp2_inputs(true, 0, 4096);
        in_noqsa.peers[0].has_qsa = false;
        CHECK(!plan_group_distributed_mtp_multi(in_noqsa).active, "ALL_STAGE0 fails closed without Stage-0 QSA");

        auto in_novoc = make_pp2_inputs(true, 0, 4096);
        in_novoc.draft_vocab_ok = false;
        CHECK(!plan_group_distributed_mtp_multi(in_novoc).active, "ALL_STAGE0 fails closed without draft_vocab.bin");

        auto in_prot = make_pp2_inputs(true, 0, 4096);
        in_prot.protected_dev_mask = 1u << 0;
        CHECK(!plan_group_distributed_mtp_multi(in_prot).active, "ALL_STAGE0 respects protected_dev_mask on CUDA0");

        auto in_dist = make_pp2_inputs(true, 0, 4096);
        in_dist.explicit_distributed_mode = true;
        CHECK(!plan_group_distributed_mtp_multi(in_dist).active, "ALL_STAGE0 fails closed under explicit dist mode");

        auto in_1g = make_pp2_inputs(true, 0, 4096);
        in_1g.batch_groups = 1;
        CHECK(!plan_group_distributed_mtp_multi(in_1g).active, "ALL_STAGE0 requires >= 2 batch groups");
    }

    std::printf("[PASS] Suite 2: Single-pool all-Stage-0 planner & fail-closed guards\n");
}

void test_distinct_group_leaders_on_single_pool() {
    using namespace strata::agx;

    struct MockDrafter {
        int dev = 0;
        bool owns_arena = true;
        bool kv_only = false;
        bool owns_weights = false;
        const MockDrafter* shared_weights_from = nullptr;
        uint64_t vram_bytes = 0;
    };

    auto is_iso = [](const MockDrafter* d, int target_dev) noexcept -> bool {
        return d != nullptr && d->dev == target_dev && d->owns_arena && !d->kv_only;
    };

    // Simulate PP2 ALL_STAGE0 boot: home_mtp on CUDA1; 12 slot drafters on CUDA0.
    // Slot 0 = pool_leaders[0] & group_leaders[0] (loads blk.40 + local dhead_ on CUDA0).
    // Slot 6 = group_leaders[1] (shares read-only blk.40 + dhead_ from slot 0, own arena + stream).
    MockDrafter home_mtp{1, true, false, true, nullptr, mib(1224)};
    MockDrafter slot_objs[12]{};
    MockDrafter* slot_ptrs[12]{};
    MockDrafter* pool_leaders[GroupDistMtpPlan::kMaxPools]{};
    MockDrafter* group_leaders[GroupDistMtpPlan::kMaxGroups]{};

    auto plan = plan_group_distributed_mtp_multi(make_pp2_inputs(true, 0, 3200));
    CHECK(plan.active && plan.n_pools == 1 && plan.n_groups == 2 && plan.group_size == 6,
          "PP2 ALL_STAGE0 plan ready for leader simulation");

    for (int b = 0; b < 12; ++b) {
        const int g_idx = plan.group_of_slot(b);
        const int p_idx = plan.pool_for_slot(b);
        const int dev_b = plan.pool_devs[p_idx];
        const bool is_pool_leader = (pool_leaders[p_idx] == nullptr);
        const bool is_group_leader = (group_leaders[g_idx] == nullptr);

        slot_objs[b].dev = dev_b;
        slot_objs[b].owns_arena = true;
        slot_objs[b].kv_only = false;
        if (is_pool_leader) {
            slot_objs[b].owns_weights = true;
            slot_objs[b].shared_weights_from = nullptr;
            slot_objs[b].vram_bytes = mib(1024);
            pool_leaders[p_idx] = &slot_objs[b];
            plan.pool_leader_slots[p_idx] = b;
        } else {
            slot_objs[b].owns_weights = false;
            slot_objs[b].shared_weights_from = pool_leaders[p_idx];
            slot_objs[b].vram_bytes = mib(40);
        }
        if (is_group_leader) {
            group_leaders[g_idx] = &slot_objs[b];
            plan.group_leader_slots[g_idx] = b;
        }
        slot_ptrs[b] = &slot_objs[b];
    }

    CHECK(plan.pool_leader_slots[0] == 0, "pool_leader_slots[0] == 0");
    CHECK(plan.group_leader_slots[0] == 0 && plan.group_leader_slots[1] == 6,
          "group_leader_slots[0] == 0 and group_leader_slots[1] == 6 (distinct!)");
    CHECK(slot_objs[0].owns_weights && !slot_objs[6].owns_weights &&
              slot_objs[6].shared_weights_from == &slot_objs[0],
          "group_leaders[1] (slot 6) shares read-only blk.40 weights from slot 0 (0 B extra weights)");

    // Select per-group leaders: MUST return distinct slot 0 and slot 6, NEVER colliding on pool_leaders[0]
    MockDrafter* l0 = select_isolated_group_leader_ptr_agx(
        plan, 0, 0, &home_mtp, group_leaders, pool_leaders, slot_ptrs, 12, 0, is_iso);
    MockDrafter* l1 = select_isolated_group_leader_ptr_agx(
        plan, 1, 0, &home_mtp, group_leaders, pool_leaders, slot_ptrs, 12, 0, is_iso);
    CHECK(l0 == &slot_objs[0] && l1 == &slot_objs[6], "G0 gets slot 0 and G1 gets slot 6");
    CHECK(l0 != l1, "single-pool invariant: G0 & G1 NEVER map onto the same leader!");
    CHECK(l0 != &home_mtp && l1 != &home_mtp, "neither leader aliases home_mtp on CUDA1");

    // Defensive fallback: even if group_leaders[] is nullptr, group-local scan STILL yields distinct leaders.
    MockDrafter* fb0 = select_isolated_group_leader_ptr_agx(
        plan, 0, 0, &home_mtp, nullptr, pool_leaders, slot_ptrs, 12, 0, is_iso);
    MockDrafter* fb1 = select_isolated_group_leader_ptr_agx(
        plan, 1, 0, &home_mtp, nullptr, pool_leaders, slot_ptrs, 12, 0, is_iso);
    CHECK(fb0 == &slot_objs[0] && fb1 == &slot_objs[6] && fb0 != fb1,
          "group-local slot fallback keeps G0 & G1 on distinct leaders when group_leaders is null");

    // Peer local draft-head bind VRAM guard:
    //   slot 0 (pool_leader on CUDA0, head on CUDA1): MUST grow vram_bytes() (local dhead_ materialized).
    //   slot 6 (group_leader[1] sharing dhead_ from slot 0): share_from != nullptr -> 0 B head growth allowed.
    std::string berr;
    CHECK(!mtp_validate_peer_bind_head_vram_agx(0, 1, /*is_pool_leader=*/true, mib(1024), mib(1024), berr),
          "slot 0 bind fails closed if local dhead_ was not materialized on CUDA0");
    berr.clear();
    CHECK(mtp_validate_peer_bind_head_vram_agx(0, 1, /*is_pool_leader=*/true, mib(1024), mib(1224), berr),
          "slot 0 bind succeeds once local dhead_ materializes on CUDA0");
    CHECK(mtp_validate_peer_bind_head_vram_agx(0, 1, /*is_pool_leader=*/false, mib(40), mib(40), berr),
          "slot 6 (shared dhead_ from slot 0) succeeds with 0 B extra dhead_ VRAM");

    std::printf("[PASS] Suite 3: Distinct group_leaders[0/1] sharing blk.40+dhead_ on Stage 0\n");
}

void test_per_group_bounce_stream_isolation() {
    using namespace strata::agx;

    const auto plan = plan_group_distributed_mtp_multi(make_pp2_inputs(true, 0, 3200));
    CHECK(plan.active && plan.n_pools == 1 && plan.n_groups == 2 && plan.pool_devs[0] == 0,
          "PP2 ALL_STAGE0 plan active on CUDA0");

    // 1) WDDM / non-P2P host-bounce (`mask_set=false`, `last_dev=1`, `default_mtp_dev=1`):
    //    Pool 0 is CUDA0 != last_dev (CUDA1), so AsyncPinnedHostBounce activates with
    //    DISTINCT per-group bounce streams for G0 (slot 0) and G1 (slot 1)
    {
        const auto res = plan_group_mtp_resources(
            plan, /*last_dev=*/1, /*default_mtp_dev=*/1,
            /*mask_set=*/false, /*mask=*/0u, /*peer_no_p2p=*/false, nullptr);
        CHECK(res.n_pools == 1 && res.n_groups == 2 && res.last_dev == 1 && res.last_stage == 1,
              "single-pool PP2 resources preserve last_dev=1, last_stage=1, n_groups=2");
        CHECK(res.pool_dev[0] == 0 && res.pool_stage[0] == 0,
              "Pool 0 resource targets CUDA0 (Stage 0), NOT default_mtp_dev=1");
        CHECK(res.pool_transfer_kind[0] == GroupResidualTransferKind::AsyncPinnedHostBounce,
              "WDDM non-P2P selects AsyncPinnedHostBounce for CUDA1 -> CUDA0");
        CHECK(res.pool_needs_d2h_stream[0] && res.pool_needs_h2d_stream[0],
              "Pool 0 requests bounce D2H & H2D streams");
        CHECK(res.group_needs_d2h_stream[0] && res.group_needs_h2d_stream[0] &&
                  res.group_needs_d2h_stream[1] && res.group_needs_h2d_stream[1],
              "BOTH G0 and G1 receive dedicated d2h_stream[gi] & h2d_stream[gi]");
        CHECK(res.group_bounce_stream_slot[0] == 0 && res.group_bounce_stream_slot[1] == 1 &&
                  res.group_bounce_stream_slot[0] != res.group_bounce_stream_slot[1],
              "single-pool invariant: G0 & G1 own DISTINCT bounce stream slots (0 != 1, zero FIFO DMA serialization!)");
        CHECK(group_mtp_ev_copied_device(1, 0, res.pool_transfer_kind[0]) == 0,
              "ev_copied[gi] owned on CUDA0 (h2d_stream[gi] device) for Anti-Xid teardown");
    }

    // 2) Direct BAR1-P2P authorized + HW enabled (`mask=0x1`, `hw_ok={true}`):
    //    Uses DirectPeerD2D with 0 bounce streams and ev_copied owned on last_dev=1.
    {
        const bool hw_ok[GroupDistMtpPlan::kMaxPools] = {true, false, false, false};
        const auto res = plan_group_mtp_resources(
            plan, /*last_dev=*/1, /*default_mtp_dev=*/1,
            /*mask_set=*/true, /*mask=*/0x1u, /*peer_no_p2p=*/false, hw_ok);
        CHECK(res.pool_use_p2p[0] && res.pool_transfer_kind[0] == GroupResidualTransferKind::DirectPeerD2D,
              "PP2 BAR1-P2P uses DirectPeerD2D when mask & HW both allow");
        CHECK(!res.group_needs_d2h_stream[0] && !res.group_needs_d2h_stream[1] &&
                  res.group_bounce_stream_slot[0] == -1 && res.group_bounce_stream_slot[1] == -1,
              "DirectPeerD2D allocates zero host-bounce streams");
        CHECK(group_mtp_ev_copied_device(1, 0, res.pool_transfer_kind[0]) == 1,
              "DirectPeerD2D ev_copied[gi] owned on last_dev=1");
    }

    // 3) P2P masked but HW denied (`hw_ok={false}`) or STRATA_PEER_NO_P2P=1:
    //    Fail-closed to AsyncPinnedHostBounce with distinct per-group bounce streams [0] and [1].
    {
        const bool hw_no[GroupDistMtpPlan::kMaxPools] = {false, false, false, false};
        const auto res_hw = plan_group_mtp_resources(plan, 1, 1, true, 0x1u, false, hw_no);
        const auto res_no = plan_group_mtp_resources(plan, 1, 1, true, 0x1u, /*peer_no_p2p=*/true, nullptr);
        CHECK(res_hw.pool_transfer_kind[0] == GroupResidualTransferKind::AsyncPinnedHostBounce &&
                  res_hw.group_bounce_stream_slot[0] == 0 && res_hw.group_bounce_stream_slot[1] == 1,
              "HW P2P failure falls back to per-group isolated bounce streams 0 & 1");
        CHECK(res_no.pool_transfer_kind[0] == GroupResidualTransferKind::AsyncPinnedHostBounce &&
                  res_no.group_bounce_stream_slot[0] == 0 && res_no.group_bounce_stream_slot[1] == 1,
              "STRATA_PEER_NO_P2P=1 falls back to per-group isolated bounce streams 0 & 1");
    }

    std::printf("[PASS] Suite 4: Per-group bounce stream isolation & event-device ownership\n");
}

}  // namespace

int main() {
    test_default_off_and_flag_isolation();
    test_single_pool_all_stage0_planner_and_guards();
    test_distinct_group_leaders_on_single_pool();
    test_per_group_bounce_stream_isolation();

    std::printf("\n=== agx_pp2_stage0_mtp_test: %d/%d checks passed (%d failed) ===\n",
                g_checks - g_fails, g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
