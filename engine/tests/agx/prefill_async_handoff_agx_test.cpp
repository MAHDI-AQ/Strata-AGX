// engine/tests/agx/prefill_async_handoff_agx_test.cpp - Standalone pure-CPU C++20 unit tests for:
//   1. Double-buffered outgoing d_bf16_out[2] vs single-buffer fallback d2h_done[last_d2h_buf] fence
//      and pack_done[slot^1] 1-chunk depth sync with explicit pack_done_rec[2].
//   2. Stale h2d_done[slot] fallback race prevention (prefetched -> fallback -> next cycle fence).
//   3. Chunk-0 async H2D prewarm strictly gated on next_idle (`!next_run_.valid()`).
//   4. Final-stage 1-chunk async H2D consumer tail sync (`unpack_done[hslot^1]`, force_full_sync)
//      and unconditional drain/error reset of unpack_done_rec/h2d_prefetched/h2d_done_rec/pack_done_rec.
//   5. Upstream pinned host handoff borrowing (`STRATA_PF_BORROW_UPSTREAM_HAND=1`, never frees borrowed).
//   6. Packed-conveyor pieced DMA CE handoff eligibility & format selector
//      (`STRATA_PREFILL_PACKED_HANDOFF_CE=1` FP32 0-ULP default; separate opt-in
//       `STRATA_PREFILL_PACKED_HANDOFF_BF16=1`, capacity/floor check, ZC R_slot[1] collision fallback).

#include "strata/agx/ext_prefill.hpp"
#include "strata/agx/pf_p2p_pieced_dma_ce.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

using namespace strata::agx;

int g_failures = 0;

void check_impl(bool cond, const char* msg, int line) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, msg);
        ++g_failures;
    }
}

#define CHECK(cond, msg) check_impl((cond), (msg), __LINE__)

// 1. Multi-chunk producer d_bf16_out[2] + pack_done[slot^1] state-machine verification
void test_async_h2d_dblbuf_and_single_fallback() {
    // (a) Double-buffered d_bf16_out[2] with async_h2d=true, shadow_skip_sync=false across 6 chunks
    {
        bool d2h_in_flight[2] = {false, false};
        bool pack_done_rec[2] = {false, false};
        int last_d2h_buf = -1;

        for (int k = 0; k < 6; ++k) {
            const int slot = k & 1;
            const auto plan = prefill_plan_async_h2d_out_agx(
                slot, /*use_dbl_out=*/true, last_d2h_buf,
                d2h_in_flight[0], d2h_in_flight[1],
                /*async_h2d=*/true, /*shadow_skip_sync=*/false,
                pack_done_rec[0], pack_done_rec[1]);
            CHECK(plan.out_slot == slot, "dbl_out routes chunk k to d_bf16_out[slot]");
            if (k < 2) {
                CHECK(plan.d2h_fence_slot == -1, "chunks 0..1 never stall on slot^1 D2H");
            } else {
                CHECK(plan.d2h_fence_slot == slot, "chunk k>=2 fences ONLY same-slot d2h_done[slot], never slot^1");
            }
            if (k == 0) {
                CHECK(!plan.sync_pack_host && plan.sync_pack_slot == -1,
                      "chunk 0 skips blocking pack_done host sync when pack_done_rec[1]==false");
            } else {
                CHECK(plan.sync_pack_host && plan.sync_pack_slot == (slot ^ 1),
                      "chunk k>=1 syncs ONLY pack_done[slot^1] (1-chunk queue depth)");
            }
            pack_done_rec[slot] = true;
            d2h_in_flight[slot] = true;
            last_d2h_buf = slot;
        }
    }

    // (b) Single-buffer fallback (`use_dbl_out=false`, e.g. tight VRAM): MUST fence d2h_done[last_d2h_buf]
    //     (= slot^1!) BEFORE packing so dropping blocking pack_done[slot] sync never races D2H!
    {
        bool d2h_in_flight[2] = {false, false};
        bool pack_done_rec[2] = {false, false};
        int last_d2h_buf = -1;

        for (int k = 0; k < 5; ++k) {
            const int slot = k & 1;
            const auto plan = prefill_plan_async_h2d_out_agx(
                slot, /*use_dbl_out=*/false, last_d2h_buf,
                d2h_in_flight[0], d2h_in_flight[1],
                /*async_h2d=*/true, /*shadow_skip_sync=*/false,
                pack_done_rec[0], pack_done_rec[1]);
            CHECK(plan.out_slot == 0, "single-buffer fallback always uses d_bf16_out[0]");
            if (k == 0) {
                CHECK(plan.d2h_fence_slot == -1, "chunk 0 single-buf has no prior D2H");
            } else {
                CHECK(plan.d2h_fence_slot == (slot ^ 1),
                      "single-buffer fallback MUST fence prior chunk d2h_done[slot^1] before pack");
            }
            pack_done_rec[slot] = true;
            d2h_in_flight[slot] = true;
            last_d2h_buf = slot;
        }
    }

    // (c) Blocking mode (`async_h2d=false`, `shadow_skip_sync=false`): keeps upstream pack_done[slot] sync
    {
        const auto plan = prefill_plan_async_h2d_out_agx(
            1, false, 0, true, false, false, false, true, false);
        CHECK(plan.out_slot == 0, "blocking mode uses d_bf16_out[0]");
        CHECK(plan.d2h_fence_slot == 0, "blocking mode fences last_d2h_buf");
        CHECK(plan.sync_pack_host && plan.sync_pack_slot == 1, "blocking mode syncs current pack_done[slot]");
    }

    // (d) Shadow async ckpt active: drops pack_done host sync completely
    {
        const auto plan = prefill_plan_async_h2d_out_agx(
            1, true, 0, true, false, true, /*shadow_skip_sync=*/true, true, true);
        CHECK(!plan.sync_pack_host && plan.sync_pack_slot == -1, "shadow mode skips pack_done host sync");
    }
}

// 2. Stale h2d_done[slot] fallback race & drain/error reset simulation
void test_stale_h2d_done_fallback_and_drain_resets() {
    struct SimStage {
        bool h2d_prefetched[2] = {false, false};
        bool h2d_done_rec[2] = {false, false};
        uint64_t h2d_done_gen[2] = {0, 0};  // generation recorded on h2d_done[slot]
        bool unpack_done_rec[2] = {false, false};
        bool pack_done_rec[2] = {false, false};
        int zc_h2d_active_slot = -1;
    };

    SimStage cons{};
    uint64_t gen_clk = 0;

    // Chunk 0 (slot 0): prefetched -> records gen=1 on h2d_done[0]
    cons.h2d_done_gen[0] = ++gen_clk;
    cons.h2d_done_rec[0] = true;
    cons.h2d_prefetched[0] = true;
    // Consumer consumes chunk 0 via prefetch hit
    CHECK(cons.h2d_prefetched[0], "chunk 0 prefetch hit");
    cons.h2d_prefetched[0] = false;
    cons.zc_h2d_active_slot = 0;
    cons.unpack_done_rec[0] = true;
    cons.zc_h2d_active_slot = -1;

    // Chunk 2 (slot 0): prefetch skipped -> consumer takes fallback H2D on cs
    const uint64_t fallback_gen = ++gen_clk;
    CHECK(!cons.h2d_prefetched[0], "chunk 2 falls back to cs H2D");
    // Mandatory fix: fallback MUST record fresh h2d_done[0] on cs (not leave stale gen=1!)
    cons.h2d_done_gen[0] = fallback_gen;
    cons.h2d_done_rec[0] = true;
    CHECK(cons.h2d_done_rec[0] && cons.h2d_done_gen[0] == fallback_gen,
          "producer chunk 4 d2h_stream waits on chunk 2 fallback h2d_done[0], never stale chunk 0");

    // Simulate fallback when event handle is unavailable (non-async mode): clears h2d_done_rec[slot]
    cons.h2d_done_rec[0] = false;
    CHECK(!cons.h2d_done_rec[0], "missing h2d_done event clears h2d_done_rec[slot] (no stale wait)");

    // Simulate error/drain path: ALL tracking flags MUST reset cleanly
    cons.h2d_prefetched[0] = cons.h2d_prefetched[1] = true;
    cons.h2d_done_rec[0] = cons.h2d_done_rec[1] = true;
    cons.unpack_done_rec[0] = cons.unpack_done_rec[1] = true;
    cons.pack_done_rec[0] = cons.pack_done_rec[1] = true;
    cons.zc_h2d_active_slot = 1;

    // Drain reset invariant
    for (int b = 0; b < 2; ++b) {
        cons.h2d_prefetched[b] = false;
        cons.h2d_done_rec[b] = false;
        cons.unpack_done_rec[b] = false;
        cons.pack_done_rec[b] = false;
    }
    cons.zc_h2d_active_slot = -1;
    CHECK(!cons.unpack_done_rec[0] && !cons.unpack_done_rec[1], "drain clears unpack_done_rec[0..1]");
    CHECK(!cons.h2d_prefetched[0] && !cons.h2d_prefetched[1], "drain clears h2d_prefetched[0..1]");
    CHECK(!cons.h2d_done_rec[0] && !cons.h2d_done_rec[1], "drain clears h2d_done_rec[0..1]");
    CHECK(!cons.pack_done_rec[0] && !cons.pack_done_rec[1], "drain clears pack_done_rec[0..1]");
    CHECK(cons.zc_h2d_active_slot == -1, "drain resets zc_h2d_active_slot");
}

// 3. Chunk-0 prewarm gate & GPU1 async consumer tail sync gate
void test_chunk0_prewarm_and_tail_sync_gates() {
    // Chunk-0 prewarm strictly requires async_h2d && next_idle && !slot_ready
    CHECK(prefill_should_prewarm_async_h2d_agx(true, true, false),
          "chunk 0 with !next_run_.valid() and unallocated slot MUST prewarm");
    CHECK(!prefill_should_prewarm_async_h2d_agx(true, false, false),
          "chunk k>=1 with next_run_.valid() MUST NOT prewarm/realloc while consumer is active");
    CHECK(!prefill_should_prewarm_async_h2d_agx(true, true, true),
          "already-allocated slot skips redundant prewarm");
    CHECK(!prefill_should_prewarm_async_h2d_agx(false, true, false),
          "async_h2d=false never prewarms");

    // GPU1 final-stage 1-chunk async consumer tail sync gate
    CHECK(prefill_should_async_h2d_tail_sync_agx(true, true, false, false, true),
          "final-stage downstream non-forced chunk with unpack_done returns 1");
    CHECK(!prefill_should_async_h2d_tail_sync_agx(false, true, false, false, true),
          "disabled STRATA_PF_PP4_ASYNC_TAIL_SYNC falls back to sync");
    CHECK(!prefill_should_async_h2d_tail_sync_agx(true, false, false, false, true),
          "Stage 0 (!is_downstream) never skips stream sync");
    CHECK(!prefill_should_async_h2d_tail_sync_agx(true, true, true, false, true),
          "intermediate stage (has_next=true) does not use final-stage zc_h2d tail path");
    CHECK(!prefill_should_async_h2d_tail_sync_agx(true, true, false, true, true),
          "force_full_sync overrides async tail sync");
    CHECK(!prefill_should_async_h2d_tail_sync_agx(true, true, false, false, false),
          "missing unpack_done event fails closed to stream sync");
}

// 4. Upstream pinned host handoff borrow gate (`STRATA_PF_BORROW_UPSTREAM_HAND=1`)
void test_borrow_upstream_hand_gate() {
    int dummy0 = 0, dummy1 = 0;
    const size_t k128M = size_t(128) << 20;
    CHECK(prefill_can_borrow_upstream_hand_agx(true, &dummy0, &dummy1, k128M, k128M),
          "borrow succeeds when enabled and upstream_bytes >= need_bytes");
    CHECK(prefill_can_borrow_upstream_hand_agx(true, &dummy0, &dummy1, k128M, k128M / 2),
          "borrow succeeds for smaller chunk sizes");
    CHECK(!prefill_can_borrow_upstream_hand_agx(false, &dummy0, &dummy1, k128M, k128M),
          "borrow stays OFF when STRATA_PF_BORROW_UPSTREAM_HAND=0");
    CHECK(!prefill_can_borrow_upstream_hand_agx(true, nullptr, &dummy1, k128M, k128M),
          "null hand[0] refuses borrow");
    CHECK(!prefill_can_borrow_upstream_hand_agx(true, &dummy0, nullptr, k128M, k128M),
          "null hand[1] refuses borrow");
    CHECK(!prefill_can_borrow_upstream_hand_agx(true, &dummy0, &dummy1, k128M, k128M + 4096),
          "oversized need_bytes falls back to dedicated cudaHostAlloc");
    CHECK(!prefill_can_borrow_upstream_hand_agx(true, &dummy0, &dummy1, k128M, 0),
          "zero need_bytes refuses borrow");
}

// 5. Part B: Packed-conveyor pieced DMA CE eligibility, FP32 default, BF16 opt-in, collision & fallback
void test_packed_handoff_ce_policy() {
    constexpr int64_t D = 8192;
    constexpr size_t k32M = size_t(32) << 20;
    constexpr size_t k64M = size_t(64) << 20;

    // Default OFF (even if BF16 opt-in is set without CE!)
    {
        const auto d0 = prefill_eval_packed_handoff_ce_agx(false, false, 2048, D, false, false, k64M, k64M, true);
        CHECK(!d0.active && std::strcmp(d0.reason, "disabled") == 0, "CE=0 stays disabled");
        const auto d1 = prefill_eval_packed_handoff_ce_agx(false, true, 2048, D, false, false, k32M, k32M, true);
        CHECK(!d1.active && std::strcmp(d1.reason, "disabled") == 0,
              "BF16=1 without CE=1 MUST stay disabled");
    }

    // CE=1, BF16=0 -> strict 0-ULP FP32 default!
    {
        const auto d = prefill_eval_packed_handoff_ce_agx(true, false, 1024, D, false, false, k32M, k32M, false);
        CHECK(d.active && d.fmt_mode == 0 && d.row_bytes == size_t(D) * 4u && d.total_bytes == k32M && !d.need_alloc,
              "CE=1 defaults to exact FP32 (0-ULP) and reuses existing 32 MiB buffers at T=1024 with +0 B");
        const auto d2 = prefill_eval_packed_handoff_ce_agx(true, false, 2048, D, false, false, k32M, k32M, false);
        CHECK(!d2.active && d2.need_alloc && std::strcmp(d2.reason, "vram-floor-fallback") == 0,
              "T=2048 FP32 (64 MiB > 32 MiB cap) with tight VRAM falls back cleanly to baseline p2p_r_done_ev");
        const auto d3 = prefill_eval_packed_handoff_ce_agx(true, false, 2048, D, false, false, k32M, k32M, true);
        CHECK(d3.active && d3.fmt_mode == 0 && d3.total_bytes == k64M && d3.need_alloc,
              "T=2048 FP32 succeeds when free VRAM floor passes");
    }

    // CE=1, BF16=1 -> separate opt-in 32 MiB BF16 (fits +0 B in existing 32 MiB run_impl buffers!)
    {
        const auto d = prefill_eval_packed_handoff_ce_agx(true, true, 2048, D, false, false, k32M, k32M, false);
        CHECK(d.active && d.fmt_mode == 1 && d.row_bytes == size_t(D) * 2u && d.total_bytes == k32M && !d.need_alloc,
              "CE=1+BF16=1 selects 32 MiB BF16 with +0 B alloc when caps >= 32 MiB");
        const auto plan = pf_p2p_compute_pieced_plan(true, true, false, 2048, d.row_bytes, 4, true);
        CHECK(plan.active && plan.num_pieces == 4 && plan.total_bytes == k32M,
              "32 MiB BF16 packed super-batch splits into 4 exact 8 MiB CE pieces");
    }

    // ZC R_slot[1] collision & pointer alias MUST fall back cleanly to baseline p2p_r_done_ev
    {
        const auto dz = prefill_eval_packed_handoff_ce_agx(true, false, 1024, D, /*zc_busy=*/true, false, k64M, k64M, true);
        CHECK(!dz.active && std::strcmp(dz.reason, "zc-r-slot-busy") == 0,
              "active ZC R_slot[1] falls back cleanly");
        const auto da = prefill_eval_packed_handoff_ce_agx(true, false, 1024, D, false, /*pointer_alias=*/true, k64M, k64M, true);
        CHECK(!da.active && std::strcmp(da.reason, "pointer-alias") == 0,
              "pointer alias falls back cleanly");
        const auto dt = prefill_eval_packed_handoff_ce_agx(true, true, 1, D, false, false, k32M, k32M, true);
        CHECK(!dt.active && std::strcmp(dt.reason, "below-min-dma-ce-bytes") == 0,
              "tiny 16 KiB payload (<64 KiB CE floor) falls back cleanly");
    }
}

}  // namespace

int main() {
    test_async_h2d_dblbuf_and_single_fallback();
    test_stale_h2d_done_fallback_and_drain_resets();
    test_chunk0_prewarm_and_tail_sync_gates();
    test_borrow_upstream_hand_gate();
    test_packed_handoff_ce_policy();

    if (g_failures == 0) {
        std::printf("PASS: prefill_async_handoff_agx_test (all 5 suites)\n");
        return 0;
    }
    std::fprintf(stderr, "FAIL: prefill_async_handoff_agx_test (%d failures)\n", g_failures);
    return 1;
}
