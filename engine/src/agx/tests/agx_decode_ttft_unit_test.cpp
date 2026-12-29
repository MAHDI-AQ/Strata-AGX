// src/agx/tests/agx_decode_ttft_unit_test.cpp - Standalone CPU unit tests (-Werror) for:
//   1. PinnedRing::kSlots == 32 (expanded async D2H ring capacity)
//   2. BADMIT subcohort streaming token gate (> 8192 default) & 3-pool BAR1-P2P async MTP planner
//   3. Layer-major prefill sidecars: strip-tiled batch dense (B <= m.T), FP32 PP4 micro chunks,
//      and non-borrowed persistent LmBufs slab cache (S_persist <= 2048 + VRAM floors)
//   4. Zero-Sync in-graph BM64 sampler helpers & TP4 MASK=0xD topology exclusion of stage 1
//   5. Host CCD0 affinity sysfs parser & intersection filter
//   6. DFlash2 Split-Block 4+4 planner, doom-skip ring clear range, & ctx_exec overlap gate
//   7. EVICT Tree16 static buckets {1,2,4,8,12,16}, coupon-collector prior, & depth calibration

#include "strata/agx/badmit_driver.hpp"
#include "strata/agx/ccd_affinity_agx.hpp"
#include "strata/agx/df2_split_44_agx.hpp"
#include "strata/agx/lm_prefill_agx.hpp"
#include "strata/agx/split_head_bm64_mask.hpp"
#include "strata/agx/split_head_tp_agx.hpp"
#include "strata/agx/ubtree_evict_agx.hpp"
#include "strata/core/pinned_ring.hpp"
#include "strata/core/r9700_q4_draft.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const char* msg, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [line %d]: %s\n", line, msg);
        ++g_fail;
    }
}

#define CHECK(c) check((c), #c, __LINE__)

void test_pinned_ring_capacity() {
    static_assert(strata::core::PinnedRing::kSlots == 32,
                  "PinnedRing::kSlots must be 32 for 24+ concurrent decode slots");
    CHECK(strata::core::PinnedRing::kSlots == 32);
}

void test_badmit_subcohort_and_mtp_async() {
    using namespace strata::agx;
    CHECK(kBadmitSubcohortDefaultMinToks == 8192);

    // Short-prompt burst (24 x 58 = 1392 <= 8192): MUST stay single-wave (no wave shattering).
    {
        const auto waves = badmit_plan_subcohort_waves_agx(24u, /*stream_on=*/true, /*subcohort_size=*/4,
                                                           /*any_shared_kv=*/false, /*total_pf_toks=*/1392);
        CHECK(waves.size() == 1u);
        CHECK(waves[0].first == 0u && waves[0].second == 24u);
    }
    // Boundary: exactly 8192 tokens -> still single wave (strictly > 8192).
    {
        const auto waves = badmit_plan_subcohort_waves_agx(8u, true, 4, false, 8192);
        CHECK(waves.size() == 1u);
    }
    // Heavy long-prompt cohort (16 x 4096 = 65536 > 8192): splits cleanly into 4 waves of 4.
    {
        const auto waves = badmit_plan_subcohort_waves_agx(16u, true, 4, false, 65536);
        CHECK(waves.size() == 4u);
        CHECK(waves[0].first == 0u && waves[0].second == 4u);
        CHECK(waves[3].first == 12u && waves[3].second == 16u);
    }
    // Shared-KV cohort MUST fail closed to single wave regardless of token count.
    {
        const auto waves = badmit_plan_subcohort_waves_agx(16u, true, 4, /*any_shared_kv=*/true, 65536);
        CHECK(waves.size() == 1u);
    }

    // Async MTP bounce planner across same-dev & P2P peer pools vs vision fail-closed.
    {
        const auto p_same = badmit_plan_mtp_chunk_agx(/*vision=*/false, /*sm_dev=*/3, /*last_dev=*/3,
                                                      /*want_async=*/true, /*peer_p2p_ok=*/false);
        CHECK(p_same.allow_mtp_prefill && !p_same.force_sync && !p_same.bind_3d_mrope);

        const auto p_peer_ok = badmit_plan_mtp_chunk_agx(false, /*sm_dev=*/0, /*last_dev=*/3,
                                                         true, /*peer_p2p_ok=*/true);
        CHECK(p_peer_ok.allow_mtp_prefill && !p_peer_ok.force_sync && !p_peer_ok.bind_3d_mrope);

        const auto p_peer_no = badmit_plan_mtp_chunk_agx(false, /*sm_dev=*/0, /*last_dev=*/3,
                                                         true, /*peer_p2p_ok=*/false);
        CHECK(p_peer_no.allow_mtp_prefill && p_peer_no.force_sync);

        const auto p_vis_last = badmit_plan_mtp_chunk_agx(/*vision=*/true, 3, 3, true, true);
        CHECK(p_vis_last.allow_mtp_prefill && p_vis_last.force_sync && p_vis_last.bind_3d_mrope);

        const auto p_vis_peer = badmit_plan_mtp_chunk_agx(/*vision=*/true, 2, 3, true, true);
        CHECK(!p_vis_peer.allow_mtp_prefill && p_vis_peer.force_sync && !p_vis_peer.bind_3d_mrope);
    }
}

void test_lm_prefill_sidecars() {
    using namespace strata::agx;
    // All opt-in flags must default OFF when env vars are unset.
    CHECK(!pf_lm_batch_dense_enabled_agx());
    CHECK(!pf_lm_pp4_micro_enabled_agx());
    CHECK(!pf_lm_persist_enabled_agx());

    // 1. Strip-tiled dense planner (`B <= m.T` OOB guard + `r_dev` + `!lora`).
    {
        const auto off = plan_lm_batch_dense_strips_agx(512, 128, true, false, /*env=*/false);
        CHECK(!off.enabled && off.strips.empty());

        const auto no_rdev = plan_lm_batch_dense_strips_agx(512, 128, /*r_dev=*/false, false, true);
        CHECK(!no_rdev.enabled);

        const auto lora_on = plan_lm_batch_dense_strips_agx(512, 128, true, /*lora=*/true, true);
        CHECK(!lora_on.enabled);

        const auto ok = plan_lm_batch_dense_strips_agx(/*Sn=*/19, /*m_T=*/8, true, false, true);
        CHECK(ok.enabled);
        CHECK(ok.strips.size() == 3u);
        CHECK(ok.strips[0].row0 == 0 && ok.strips[0].rows == 8);
        CHECK(ok.strips[1].row0 == 8 && ok.strips[1].rows == 8);
        CHECK(ok.strips[2].row0 == 16 && ok.strips[2].rows == 3);
        int64_t sum = 0;
        for (const auto& s : ok.strips) {
            CHECK(s.rows > 0 && s.rows <= 8);
            sum += s.rows;
        }
        CHECK(sum == 19);
    }

    // 2. Exact FP32 PP4 micro-chunk planner (2-slot ring alternation).
    {
        const std::vector<int64_t> segs = {512, 512, 512, 512, 512, 512, 512, 512};
        const auto off = plan_lm_pp4_micro_chunks_agx(segs, 4, /*env=*/false);
        CHECK(off.size() == 1u && off[0].tokens == 4096);

        const auto on = plan_lm_pp4_micro_chunks_agx(segs, 4, /*env=*/true);
        CHECK(on.size() == 4u);
        int64_t tok_sum = 0;
        for (size_t i = 0; i < on.size(); ++i) {
            CHECK(on[i].ring_slot == static_cast<int>(i & 1u));
            tok_sum += on[i].tokens;
        }
        CHECK(tok_sum == 4096);
    }

    // 3. Persistent non-borrowed LmBufs slab cache (`S_persist <= 2048` + VRAM floors + OOM release).
    {
        LmPersistSlabCache cache;
        size_t mock_free[kLmMaxDevices] = {
            4096ull << 20, 1250ull << 20, 4096ull << 20, 4096ull << 20, 0, 0, 0, 0
        };
        int alloc_cnt = 0;
        int free_cnt = 0;
        uintptr_t next_ptr = 0x100000u;
        LmPersistMockOps ops{};
        ops.mem_info = [&](int dev, size_t& f, size_t& t) -> bool {
            if (dev < 0 || dev >= kLmMaxDevices) return false;
            f = mock_free[dev];
            t = 24576ull << 20;
            return true;
        };
        ops.alloc_vram = [&](int dev, size_t bytes) -> void* {
            if (mock_free[dev] < bytes) return nullptr;
            mock_free[dev] -= bytes;
            ++alloc_cnt;
            next_ptr += 0x10000u;
            return reinterpret_cast<void*>(next_ptr);
        };
        ops.free_vram = [&](int dev, void* ptr) {
            (void) dev;
            if (ptr != nullptr) ++free_cnt;
        };
        cache.set_mock_ops_for_tests(ops);

        constexpr uint64_t kFloorDev1 = 1200ull << 20;
        constexpr uint64_t kFloorPeer = 600ull << 20;
        constexpr size_t kSlab111Mib = 111ull << 20;

        // Borrowed slab MUST be rejected!
        const auto r_borrow = cache.acquire(2, 1024, kSlab111Mib, /*dev_borrowed=*/true, kFloorPeer, true);
        CHECK(r_borrow.ptr == nullptr && cache.borrowed_rejects() == 1u && alloc_cnt == 0);

        // S > 2048 MUST be rejected!
        const auto r_big = cache.acquire(2, 4096, 222ull << 20, false, kFloorPeer, true);
        CHECK(r_big.ptr == nullptr && cache.cap_rejects() == 1u && alloc_cnt == 0);

        // Protected GPU1 floor check: 1250 MiB free < 111 MiB + 1200 MiB floor -> declined!
        const auto r_floor = cache.acquire(1, 2048, kSlab111Mib, false, kFloorDev1, true);
        CHECK(r_floor.ptr == nullptr && cache.floor_declines() == 1u && alloc_cnt == 0);

        // Valid acquire on dev 2 -> miss + alloc; checkin + re-acquire smaller -> hit (0 extra allocs).
        const auto r1 = cache.acquire(2, 2048, kSlab111Mib, false, kFloorPeer, true);
        CHECK(r1.ptr != nullptr && !r1.from_cache && r1.cached && alloc_cnt == 1);
        cache.checkin(2, r1.ptr, false);

        const auto r2 = cache.acquire(2, 1024, 64ull << 20, false, kFloorPeer, true);
        CHECK(r2.ptr == r1.ptr && r2.from_cache && cache.hits() == 1u && alloc_cnt == 1);
        cache.checkin(2, r2.ptr, false);

        // Explicit release_all frees all slabs with 0 leaks.
        const size_t freed = cache.release_all();
        CHECK(freed == kSlab111Mib && free_cnt == 1);
    }
}

void test_bm64_zero_sync_and_tp4_mask_0xd() {
    using namespace strata::agx;
    CHECK(!bm64_graph_sample_enabled_agx());
    CHECK(bm64_should_fuse_graph_sample(true, false, true));
    CHECK(!bm64_should_fuse_graph_sample(false, false, true));
    CHECK(!bm64_should_fuse_graph_sample(true, /*use_flash=*/true, true));
    CHECK(!bm64_should_fuse_graph_sample(true, false, /*has_sample_bufs=*/false));

    const auto skip = bm64_make_skip_sample_row_params();
    CHECK(skip.greedy == 1u && skip.skip_row == 1u);

    // TP4 MASK=0xD (3-way: stage 0, stage 2, stage 3; stage 1 completely excluded!).
    const int stage_devs[4] = {0, 1, 2, 3};
    const uint64_t stage_free[4] = {4096ull << 20, 1200ull << 20, 4096ull << 20, 4096ull << 20};
    const auto tp = plan_split_head_tp_topology(
        stage_devs, stage_free, 4, /*master_dev=*/3, /*n_out=*/248320,
        /*row_bytes=*/2048u, /*peer_scratch_bytes=*/16ull << 20,
        /*requested_mask=*/0xDu, /*mask_explicit=*/true, "", /*min_free_mib=*/900u);
    CHECK(tp.active);
    CHECK(tp.n_shards == 3);
    int total_rows = 0;
    for (int i = 0; i < tp.n_shards; ++i) {
        CHECK(tp.shards[i].device != 1);  // Stage 1 must be 100% excluded under MASK=0xD!
        CHECK((tp.shards[i].vocab_rows % 64) == 0);
        CHECK(tp.shards[i].vocab_offset == total_rows);
        total_rows += tp.shards[i].vocab_rows;
    }
    CHECK(total_rows == 248320);
    CHECK(tp.shards[tp.n_shards - 1].device == 3);
}

void test_ccd0_affinity_parser() {
    using namespace strata::agx;
    CHECK(!host_ccd0_pin_enabled_agx());
    CHECK(host_cpu_pin_spec_agx().empty());

    std::vector<int> allowed_all;
    for (int i = 0; i < 32; ++i) allowed_all.push_back(i);

    const auto ccd0 = parse_ccd0_sysfs_list_agx("0-7,16-23\n", allowed_all);
    CHECK(ccd0.size() == 16u);
    CHECK(ccd0.front() == 0 && ccd0[7] == 7 && ccd0[8] == 16 && ccd0.back() == 23);

    // Cgroup-restricted allowed mask must strictly intersect.
    const std::vector<int> allowed_sub = {2, 3, 18, 19, 25};
    const auto clipped = parse_ccd0_sysfs_list_agx("0-7,16-23", allowed_sub);
    CHECK(clipped == (std::vector<int>{2, 3, 18, 19}));

    CHECK(parse_ccd0_sysfs_list_agx("", allowed_all).empty());
    CHECK(parse_ccd0_sysfs_list_agx("bad-spec", allowed_all).empty());
}

void test_df2_split_44_and_overlap() {
    using namespace strata::agx;
    CHECK(!df2_split_44_enabled_agx());
    CHECK(!df2_overlap_ctx_enabled_agx());

    // Overlap gate strictly rejects tree_mode / tree16_mode and mismatched devices.
    CHECK(df2_ctx_overlap_eligible_agx(true, true, false, false, true, true));
    CHECK(!df2_ctx_overlap_eligible_agx(true, true, /*tree=*/true, false, true, true));
    CHECK(!df2_ctx_overlap_eligible_agx(true, true, false, /*tree16=*/true, true, true));
    CHECK(!df2_ctx_overlap_eligible_agx(true, true, false, false, true, /*same_dev=*/false));

    // High-confidence 7-draft split into A(4) + B(4).
    const int32_t d[7] = {101, 102, 103, 104, 105, 106, 107};
    const float pr[7] = {0.9f, 0.8f, 0.7f, 0.6f, 0.9f, 0.85f, 0.75f};
    const auto p = plan_df2_split_44_agx(/*anchor=*/100, /*pos0=*/50, d, pr, 7, 4, 0.0f, 1024);
    CHECK(p.A.valid && p.A.T == 4 && p.A.p == 50);
    CHECK(p.A.tok[0] == 100 && p.A.tok[1] == 101 && p.A.tok[2] == 102 && p.A.tok[3] == 103);
    CHECK(p.B.valid && p.B.T == 4 && p.B.p == 54);
    CHECK(p.B.tok[0] == 104 && p.B.tok[1] == 105 && p.B.tok[2] == 106 && p.B.tok[3] == 107);
    const float expect_pon = 0.9f * 0.8f * 0.7f * 0.6f;
    CHECK(std::fabs(p.B.p_on - expect_pon) < 1e-5f);

    // min_p cutoff inside A suppresses B cleanly.
    const float pr_low[7] = {0.9f, 0.05f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f};
    const auto p_cut = plan_df2_split_44_agx(100, 50, d, pr_low, 7, 4, 0.2f, 1024);
    CHECK(p_cut.A.valid && p_cut.A.T == 2);
    CHECK(!p_cut.B.valid);

    // max_context boundary clamps B cleanly.
    const auto p_edge = plan_df2_split_44_agx(100, 1019, d, pr, 7, 4, 0.0f, 1024);
    CHECK(p_edge.A.valid && p_edge.A.T == 4 && p_edge.B.valid && p_edge.B.T == 1 && p_edge.B.p == 1023);

    // Doom-skip range computation.
    const auto clr_on = df2_split_44_doom_clear_range_agx(true, 54, 4);
    CHECK(clr_on.need_clear && clr_on.pos0 == 54 && clr_on.count == 4);
    const auto clr_off = df2_split_44_doom_clear_range_agx(false, 54, 4);
    CHECK(!clr_off.need_clear);
}

void test_ubtree_evict_pruning() {
    using namespace strata::agx;
    CHECK(!ubtree_evict_enabled_agx());

    // Static buckets {1, 2, 4, 8, 12, 16}.
    for (int t = 1; t <= 16; ++t) {
        const bool expected = (t == 1 || t == 2 || t == 4 || t == 8 || t == 12 || t == 16);
        CHECK(ubtree_evict_is_bucket_agx(t, 16) == expected);
    }

    // Coupon-collector U(T) monotonicity and concavity: U(1) == 8.0, diminishing marginal experts.
    const double u1 = ubtree_evict_coupon_unique_experts_agx(1);
    const double u2 = ubtree_evict_coupon_unique_experts_agx(2);
    const double u8 = ubtree_evict_coupon_unique_experts_agx(8);
    const double u16 = ubtree_evict_coupon_unique_experts_agx(16);
    CHECK(std::fabs(u1 - 8.0) < 1e-6);
    CHECK(u1 < u2 && u2 < u8 && u8 < u16 && u16 < 128.0);
    CHECK((u2 - u1) < u1);

    // Build a synthetic 16-node tree plan (depths 1..7, branching at shallow depths).
    strata::spec::TreePlan16 plan{};
    plan.T = 16;
    plan.parent[0] = -1;
    plan.depth[0] = 0;
    plan.reach[0] = 1.0f;
    for (int u = 1; u < 16; ++u) {
        plan.parent[u] = u - 1;
        plan.depth[u] = (u <= 3) ? 1 : (u <= 7 ? 2 : (u <= 11 ? 3 : 4));
        plan.reach[u] = (u <= 3) ? 0.55f : (u <= 7 ? 0.30f : 0.22f);
    }

    double ms[33] = {};
    int obs[33] = {};
    double depth_gamma[33] = {};
    int depth_obs[33] = {};
    for (int i = 0; i <= 32; ++i) {
        ms[i] = ubtree_evict_prior_of_agx(i, 6.20, 32, 0.05);
        depth_gamma[i] = 1.0;
    }

    // Uncalibrated wide code-like acceptance chooses a valid static bucket >= 4.
    const int t_before = ubtree_evict_choose_tree16_agx(plan, 16, 0.0, ms, obs, 6.20, depth_gamma, depth_obs, 32, 0.05);
    CHECK(ubtree_evict_is_bucket_agx(t_before, 16));
    CHECK(t_before >= 4);

    // Simulate repeated prose misses at depth >= 2 (only root + 1 depth-1 node accepted):
    // depth_gamma[2..4] must converge downward into [0.25, 0.5] and prune T*.
    const int32_t short_path[2] = {0, 1};
    for (int r = 0; r < 24; ++r) {
        ubtree_evict_observe_depths_agx(plan, short_path, 2, 16, depth_gamma, depth_obs, 32);
    }
    CHECK(depth_gamma[2] >= 0.25 && depth_gamma[2] <= 0.40);
    CHECK(depth_gamma[3] >= 0.25 && depth_gamma[3] <= 0.40);
    const int t_after = ubtree_evict_choose_tree16_agx(plan, 16, 0.0, ms, obs, 6.20, depth_gamma, depth_obs, 32, 0.05);
    CHECK(ubtree_evict_is_bucket_agx(t_after, 16));
    CHECK(t_after <= t_before);

    // Verify R9700LinearDinkelbach integration compiles and initializes depth_gamma cleanly.
    strata::core::R9700LinearDinkelbach dink;
    CHECK(std::fabs(dink.depth_gamma[1] - 1.0) < 1e-9);
    dink.observe_tree_path_depths(plan, short_path, 2, 16);
    CHECK(dink.depth_obs[1] >= 1);
}

}  // namespace

int main() {
    test_pinned_ring_capacity();
    test_badmit_subcohort_and_mtp_async();
    test_lm_prefill_sidecars();
    test_bm64_zero_sync_and_tp4_mask_0xd();
    test_ccd0_affinity_parser();
    test_df2_split_44_and_overlap();
    test_ubtree_evict_pruning();
    if (g_fail != 0) {
        std::fprintf(stderr, "agx_decode_ttft_unit_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("agx_decode_ttft_unit_test: PASS (all 7 suites)\n");
    return 0;
}
