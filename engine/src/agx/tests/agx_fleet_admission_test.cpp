// src/agx/tests/agx_fleet_admission_test.cpp - CPU unit tests for streaming sub-cohort admission,
// cold slot-read no-drain gate, binary vision IPC (`BGENIB`/`BGBDI`), MTP snapshot keying, and
// vision-pack fail-closed M-RoPE validation.

#define STRATA_BADMIT_CPU_STANDALONE 1
#define STRATA_CONTIG_SNAPSHOT_CPU_STANDALONE 1
#define STRATA_MROPE_DECOUPLED_CPU_STANDALONE 1
#ifndef STRATA_AGX_EXT
#define STRATA_AGX_EXT 1
#endif

#include "strata/agx/badmit_driver.hpp"
#include "strata/agx/badmit_piggyback_warm.hpp"
#include "strata/agx/contig_snapshot_clone.hpp"
#include "strata/agx/core_hooks.hpp"
#include "strata/agx/env.hpp"
#include "strata/agx/mrope_decoupled.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

#define EXPECT_TRUE(cond)                                                                      \
    do {                                                                                       \
        if (!(cond)) {                                                                         \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);              \
            ++g_failures;                                                                      \
        }                                                                                      \
    } while (0)

#define EXPECT_EQ(a, b)                                                                        \
    do {                                                                                       \
        const auto _a = (a);                                                                   \
        const auto _b = (b);                                                                   \
        if (!(_a == _b)) {                                                                     \
            std::fprintf(stderr, "FAIL %s:%d: %s != %s\n", __FILE__, __LINE__, #a, #b);        \
            ++g_failures;                                                                      \
        }                                                                                      \
    } while (0)

void set_env_var(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v ? v : "");
#else
    if (v == nullptr) unsetenv(k);
    else setenv(k, v, 1);
#endif
}

void clear_all_test_envs() {
    static const char* kVars[] = {
        "STRATA_BADMIT_SUBCOHORT_STREAM",
        "STRATA_BADMIT_SUBCOHORT_SIZE",
        "STRATA_SLOT_READ_COLD",
        "STRATA_SLOT_READ_COLD_NODRAIN",
        "STRATA_BADMIT_PIGGYBACK_WARM",
        "STRATA_BADMIT_MTP_RING_ASYNC",
        "STRATA_CONTIG_SNAPSHOT_MTP",
        "STRATA_BGENI_BINARY_IPC",
        "STRATA_BADMIT_VISION_PACK",
        "STRATA_BADMIT_VISION_PACK_MAX",
        "STRATA_MROPE_DECOUPLED_PREFILL",
        "STRATA_BATCH_ADMIT",
        "STRATA_BADMIT_CONC_GREEN",
        "STRATA_BADMIT_CONC_PREFILL",
        "STRATA_LORA_D2D_SLABS",
    };
    for (const char* k : kVars) set_env_var(k, nullptr);
    strata::agx::reset_env_for_tests();
}

void test_env_defaults_and_clamps() {
    clear_all_test_envs();
    const auto& e0 = strata::agx::env();
    EXPECT_TRUE(!e0.badmit_subcohort_stream);
    EXPECT_EQ(e0.badmit_subcohort_size, 8);
    EXPECT_TRUE(!e0.slot_read_cold_nodrain);
    EXPECT_TRUE(!e0.badmit_mtp_ring_async);
    EXPECT_TRUE(!e0.contig_snapshot_mtp);
    EXPECT_TRUE(!e0.bgeni_binary_ipc);
    EXPECT_TRUE(!e0.badmit_vision_pack);
    EXPECT_EQ(e0.badmit_vision_pack_max, 4);

    // Enable flags and test boundary clamping.
    set_env_var("STRATA_BADMIT_SUBCOHORT_STREAM", "1");
    set_env_var("STRATA_BADMIT_SUBCOHORT_SIZE", "999");
    set_env_var("STRATA_SLOT_READ_COLD_NODRAIN", "1");
    set_env_var("STRATA_BADMIT_MTP_RING_ASYNC", "1");
    set_env_var("STRATA_CONTIG_SNAPSHOT_MTP", "1");
    set_env_var("STRATA_BGENI_BINARY_IPC", "1");
    set_env_var("STRATA_BADMIT_VISION_PACK", "1");
    set_env_var("STRATA_BADMIT_VISION_PACK_MAX", "99");
    strata::agx::reset_env_for_tests();

    const auto& e1 = strata::agx::env();
    EXPECT_TRUE(e1.badmit_subcohort_stream);
    EXPECT_EQ(e1.badmit_subcohort_size, 64);
    EXPECT_TRUE(e1.slot_read_cold_nodrain);
    EXPECT_TRUE(e1.badmit_mtp_ring_async);
    EXPECT_TRUE(e1.contig_snapshot_mtp);
    EXPECT_TRUE(e1.bgeni_binary_ipc);
    EXPECT_TRUE(e1.badmit_vision_pack);
    EXPECT_EQ(e1.badmit_vision_pack_max, 16);

    set_env_var("STRATA_BADMIT_SUBCOHORT_SIZE", "0");
    set_env_var("STRATA_BADMIT_VISION_PACK_MAX", "-5");
    strata::agx::reset_env_for_tests();
    EXPECT_EQ(strata::agx::env().badmit_subcohort_size, 1);
    EXPECT_EQ(strata::agx::env().badmit_vision_pack_max, 1);

    clear_all_test_envs();
}

void test_slot_read_cold_nodrain_invariants() {
    clear_all_test_envs();

    struct MockSlot {
        bool active = false;
        bool partial = false;
        bool commit_pending = false;
        bool shared_kv_release_pending = false;
    };
    struct MockGroup {
        bool inflight = false;
        int S = 0;
        int rows[8]{};
    };
    std::vector<MockSlot> bs(8);
    bs[0].active = true;
    bs[3].commit_pending = true;
    std::vector<MockGroup> pg(2);
    pg[0].inflight = true;
    pg[0].S = 1;
    pg[0].rows[0] = 0;

    auto commit_ready_true = [](int, int) noexcept { return true; };
    auto commit_ready_false = [](int, int) noexcept { return false; };

    const std::string cmd_ok = "BGENB 3 128 slot_read=1 bin=64";
    const std::string cmd_no_opt = "BGENB 3 128 bin=64";
    const std::string cmd_bad_busy = "BGENB 0 128 slot_read=1 bin=64";
    const std::string cmd_bgeni = "BGENIB 3 128 slot_read=1 shm://v0 bin=64";

    // Default=0 -> gate MUST stay closed.
    EXPECT_TRUE(!strata::agx::serve_try_bypass_pipe_drain_warm_agx(
        cmd_ok, true, true, false, false, false, false, 2, bs, pg, commit_ready_true));

    // Only SLOT_READ_COLD_NODRAIN=1 without SLOT_READ_COLD=1 -> MUST stay closed.
    set_env_var("STRATA_SLOT_READ_COLD_NODRAIN", "1");
    strata::agx::reset_env_for_tests();
    EXPECT_TRUE(!strata::agx::serve_try_bypass_pipe_drain_warm_agx(
        cmd_ok, true, true, false, false, false, false, 2, bs, pg, commit_ready_true));

    // Both SLOT_READ_COLD=1 and SLOT_READ_COLD_NODRAIN=1 (with PIGGYBACK_WARM=0) -> PASS when INV-1..INV-6 hold.
    set_env_var("STRATA_SLOT_READ_COLD", "1");
    strata::agx::reset_env_for_tests();
    EXPECT_TRUE(strata::agx::serve_try_bypass_pipe_drain_warm_agx(
        cmd_ok, true, true, false, false, false, false, 2, bs, pg, commit_ready_true));

    // INV-1..INV-6 negative matrix:
    EXPECT_TRUE(!strata::agx::serve_try_bypass_pipe_drain_warm_agx(
        cmd_no_opt, true, true, false, false, false, false, 2, bs, pg, commit_ready_true));    // missing slot_read=1
    EXPECT_TRUE(!strata::agx::serve_try_bypass_pipe_drain_warm_agx(
        cmd_bad_busy, true, true, false, false, false, false, 2, bs, pg, commit_ready_true));  // busy target slot
    EXPECT_TRUE(!strata::agx::serve_try_bypass_pipe_drain_warm_agx(
        cmd_bgeni, true, true, false, false, false, false, 2, bs, pg, commit_ready_true));     // vision rejected
    EXPECT_TRUE(!strata::agx::serve_try_bypass_pipe_drain_warm_agx(
        cmd_ok, true, true, true, false, false, false, 2, bs, pg, commit_ready_true));         // pipe_skv_drain
    EXPECT_TRUE(!strata::agx::serve_try_bypass_pipe_drain_warm_agx(
        cmd_ok, true, true, false, true, false, false, 2, bs, pg, commit_ready_true));         // pipe_skv_uploads
    EXPECT_TRUE(!strata::agx::serve_try_bypass_pipe_drain_warm_agx(
        cmd_ok, true, true, false, false, true, false, 2, bs, pg, commit_ready_true));         // in_prompt_read
    EXPECT_TRUE(!strata::agx::serve_try_bypass_pipe_drain_warm_agx(
        cmd_ok, true, true, false, false, false, true, 2, bs, pg, commit_ready_true));         // nan_flush
    EXPECT_TRUE(!strata::agx::serve_try_bypass_pipe_drain_warm_agx(
        cmd_ok, true, true, false, false, false, false, 2, bs, pg, commit_ready_false));       // commit not ready

    clear_all_test_envs();
}

void test_bgenib_and_bgbdi_framing_and_parsing() {
    clear_all_test_envs();

    // Binary command recognition always includes BGENIB and BGBDI so stdin framing never desyncs.
    EXPECT_TRUE(strata::agx::serve_is_binary_cmd_agx("BGENIB 0 64 shm://img0 bin=128"));
    EXPECT_TRUE(strata::agx::serve_is_binary_cmd_agx("BGBDI 2 64 emb=shm://img1 pfx=0 pfx_hash=00000000 bin=64"));

    // BGENIB dispatch is strictly gated on STRATA_BGENI_BINARY_IPC=1 (default=0).
    size_t pfx_len = 0;
    bool is_img = false;
    EXPECT_TRUE(!strata::agx::serve_is_bgen_cmd_agx("BGENIB 0 64 shm://img0 bin=128", pfx_len, is_img));

    set_env_var("STRATA_BGENI_BINARY_IPC", "1");
    strata::agx::reset_env_for_tests();
    EXPECT_TRUE(strata::agx::serve_is_bgen_cmd_agx("BGENIB 0 64 shm://img0 bin=128", pfx_len, is_img));
    EXPECT_EQ(pfx_len, static_cast<size_t>(7));
    EXPECT_TRUE(is_img);

    // BGBDI parsing: requires emb=<uri>, preserves pfx/bin/img_keys/sampling.
    strata::agx::BgbdParsed parsed{};
    EXPECT_TRUE(strata::agx::serve_parse_bgbd_line_agx(
        "BGBDI 5 256 temperature=0.2 emb=shm://vis_slot_3 img_keys=deadbeef,cafebabe pfx=0 pfx_hash=00000000 bin=512",
        parsed));
    EXPECT_TRUE(parsed.is_vision);
    EXPECT_EQ(parsed.slot, 5);
    EXPECT_EQ(parsed.max_new, 256);
    EXPECT_EQ(parsed.pfx, 0);
    EXPECT_EQ(parsed.emb_uri, std::string("shm://vis_slot_3"));
    EXPECT_EQ(parsed.img_keys.size(), static_cast<size_t>(2));
    EXPECT_EQ(parsed.img_keys[0], 0xdeadbeefULL);
    EXPECT_EQ(parsed.img_keys[1], 0xcafebabeULL);

    // BGBDI without emb= fails closed.
    strata::agx::BgbdParsed bad_vis{};
    EXPECT_TRUE(!strata::agx::serve_parse_bgbd_line_agx(
        "BGBDI 5 256 pfx=0 pfx_hash=00000000 bin=512", bad_vis));

    // Standard text BGBD still parses identically with is_vision == false.
    strata::agx::BgbdParsed text_p{};
    EXPECT_TRUE(strata::agx::serve_parse_bgbd_line_agx(
        "BGBD 1 128 pfx=64 pfx_hash=12345678 bin=32", text_p));
    EXPECT_TRUE(!text_p.is_vision);
    EXPECT_EQ(text_p.slot, 1);
    EXPECT_EQ(text_p.pfx, 64);

    clear_all_test_envs();
}

void test_subcohort_wave_partitioning() {
    // Disabled -> single range [0, 24).
    auto r_off = strata::agx::badmit_plan_subcohort_waves_agx(24u, false, 8);
    EXPECT_EQ(r_off.size(), static_cast<size_t>(1));
    EXPECT_EQ(r_off[0].first, static_cast<size_t>(0));
    EXPECT_EQ(r_off[0].second, static_cast<size_t>(24));

    // Enabled: 24 slots, subcohort_size=8 -> 3 waves [0,8), [8,16), [16,24).
    auto r_24 = strata::agx::badmit_plan_subcohort_waves_agx(24u, true, 8);
    EXPECT_EQ(r_24.size(), static_cast<size_t>(3));
    EXPECT_EQ(r_24[0].first, static_cast<size_t>(0));
    EXPECT_EQ(r_24[0].second, static_cast<size_t>(8));
    EXPECT_EQ(r_24[1].first, static_cast<size_t>(8));
    EXPECT_EQ(r_24[1].second, static_cast<size_t>(16));
    EXPECT_EQ(r_24[2].first, static_cast<size_t>(16));
    EXPECT_EQ(r_24[2].second, static_cast<size_t>(24));

    // Odd tail: 19 slots, subcohort_size=8 -> [0,8), [8,16), [16,19).
    auto r_19 = strata::agx::badmit_plan_subcohort_waves_agx(19u, true, 8);
    EXPECT_EQ(r_19.size(), static_cast<size_t>(3));
    EXPECT_EQ(r_19[2].first, static_cast<size_t>(16));
    EXPECT_EQ(r_19[2].second, static_cast<size_t>(19));

    // Shared-KV fail-closed guard (`any_shared_kv == true`) -> MUST collapse to 1 wave [0, 24)
    // so inter-wave `pump()` cannot invoke `evict_idle_shared_kv` against pending slots.
    auto r_skv = strata::agx::badmit_plan_subcohort_waves_agx(24u, true, 8, /*any_shared_kv=*/true);
    EXPECT_EQ(r_skv.size(), static_cast<size_t>(1));
    EXPECT_EQ(r_skv[0].first, static_cast<size_t>(0));
    EXPECT_EQ(r_skv[0].second, static_cast<size_t>(24));

    // Empty -> empty.
    EXPECT_TRUE(strata::agx::badmit_plan_subcohort_waves_agx(0u, true, 8).empty());
}

void test_contig_snapshot_mtp_key_and_region_cap() {
    strata::agx::ContigSnapshotKey k_main{};
    k_main.prefix_hash_lo = 0x1122334455667788ULL;
    k_main.prefix_hash_hi = 0x99AABBCCDDEEFF00ULL;
    k_main.prefix_len = 512;
    k_main.kv_format = 2;
    k_main.has_mtp_kv = 0;

    strata::agx::ContigSnapshotKey k_mtp = k_main;
    k_mtp.has_mtp_kv = 1;

    EXPECT_TRUE(!(k_main == k_mtp));
    strata::agx::ContigSnapshotKeyHash hasher{};
    EXPECT_TRUE(hasher(k_main) != hasher(k_mtp));

    // Verify sibling MTP pool never collides with single-GPU 62-region main stage pool cap (64).
    EXPECT_TRUE(strata::agx::kContigMtpMaxRegions <= strata::agx::kContigMaxRegions);
    const uint64_t mtp_regs[4] = {131072ULL, 131072ULL, 4096ULL, 4096ULL};
    strata::agx::ContigSlabLayout lay{};
    EXPECT_TRUE(strata::agx::contig_compute_slab_layout(mtp_regs, 4, lay));
    EXPECT_EQ(lay.n_regions, 4);
}

void test_vision_pack_fail_closed_mrope_guards() {
    clear_all_test_envs();
    strata::agx::mrope_decoupled_reset_for_tests_agx();

    struct MockSeg {
        int64_t n = 0;
        int64_t pos0 = 0;
        const float* const* embd_rows = nullptr;
        const int32_t* mrope_table = nullptr;
        int64_t mrope_cells = 0;
    };

    const float dummy_row[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    const float* row_ptrs[4] = {nullptr, dummy_row, dummy_row, nullptr};
    int32_t mrope_host[12] = {0, 0, 0, 1, 1, 1, 1, 1, 2, 3, 3, 3};
    int32_t pf_dev_buf[12] = {};
    std::string err;

    // Pure text cohort passes unconditionally even when vision_pack=0.
    std::vector<MockSeg> text_segs(2);
    text_segs[0].n = 4;
    text_segs[1].n = 4;
    EXPECT_TRUE(strata::agx::prefill_validate_vision_pack_segs_agx(text_segs, err));

    // Vision cohort rejected when STRATA_BADMIT_VISION_PACK=0.
    std::vector<MockSeg> vis_segs(2);
    for (auto& sg : vis_segs) {
        sg.n = 4;
        sg.pos0 = 0;
        sg.embd_rows = row_ptrs;
        sg.mrope_table = mrope_host;
        sg.mrope_cells = 4;
    }
    EXPECT_TRUE(!strata::agx::prefill_validate_vision_pack_segs_agx(vis_segs, err));

    // Enable vision pack WITHOUT decoupled M-RoPE -> MUST still fail closed.
    set_env_var("STRATA_BADMIT_VISION_PACK", "1");
    strata::agx::reset_env_for_tests();
    EXPECT_TRUE(!strata::agx::prefill_validate_vision_pack_segs_agx(vis_segs, err));

    // Enable BOTH vision pack + decoupled M-RoPE -> valid dedicated vision cohort PASSES.
    set_env_var("STRATA_MROPE_DECOUPLED_PREFILL", "1");
    strata::agx::reset_env_for_tests();
    EXPECT_TRUE(strata::agx::prefill_validate_vision_pack_segs_agx(vis_segs, err));

    // Mixed text + vision cohort MUST fail closed.
    auto mixed_segs = vis_segs;
    mixed_segs[1].embd_rows = nullptr;
    mixed_segs[1].mrope_table = nullptr;
    EXPECT_TRUE(!strata::agx::prefill_validate_vision_pack_segs_agx(mixed_segs, err));

    // Missing M-RoPE table on a vision segment MUST fail closed.
    auto no_mrope = vis_segs;
    no_mrope[0].mrope_table = nullptr;
    EXPECT_TRUE(!strata::agx::prefill_validate_vision_pack_segs_agx(no_mrope, err));

    // ScopedLmSegMropeAgx fails closed if d_mrope_pf is unregistered.
    {
        strata::agx::ScopedLmSegMropeAgx g_unreg(mrope_host, 4, nullptr, err, 0);
        EXPECT_TRUE(!g_unreg.ok());
        EXPECT_TRUE(!strata::agx::mrope_decoupled_pf_is_active_agx());
    }

    // Register per-device pf table -> ScopedLmSegMropeAgx uploads table & activates prefill scope.
    strata::agx::mrope_decoupled_register_pf_table_agx(0, pf_dev_buf);
    {
        strata::agx::ScopedLmSegMropeAgx g_ok(mrope_host, 4, nullptr, err, 0);
        EXPECT_TRUE(g_ok.ok());
        EXPECT_TRUE(strata::agx::mrope_decoupled_pf_is_active_agx());
        EXPECT_EQ(std::memcmp(pf_dev_buf, mrope_host, sizeof(mrope_host)), 0);
    }
    EXPECT_TRUE(!strata::agx::mrope_decoupled_pf_is_active_agx());

    // Text segment (`mrope_table == nullptr`) is a zero-cost no-op even when flags are off.
    clear_all_test_envs();
    {
        strata::agx::ScopedLmSegMropeAgx g_text(nullptr, 0, nullptr, err, 0);
        EXPECT_TRUE(g_text.ok());
        EXPECT_TRUE(!strata::agx::mrope_decoupled_pf_is_active_agx());
    }
    strata::agx::mrope_decoupled_reset_for_tests_agx();
}

void test_vision_pack_mtp_contract_and_strip_image_slot_reuse() {
    clear_all_test_envs();
    strata::agx::mrope_decoupled_reset_for_tests_agx();

    // 1. Vision-pack MTP gating contract (`badmit_plan_mtp_chunk_agx`):
    //    - Pure text on last_dev with async enabled -> async allowed, no 3D M-RoPE rebind.
    const auto p_text_same = strata::agx::badmit_plan_mtp_chunk_agx(false, 3, 3, true);
    EXPECT_TRUE(p_text_same.allow_mtp_prefill);
    EXPECT_TRUE(!p_text_same.force_sync);
    EXPECT_TRUE(!p_text_same.bind_3d_mrope);

    //    - Pure text cross-device -> sync forced, no 3D M-RoPE rebind.
    const auto p_text_cross = strata::agx::badmit_plan_mtp_chunk_agx(false, 0, 3, true);
    EXPECT_TRUE(p_text_cross.allow_mtp_prefill);
    EXPECT_TRUE(p_text_cross.force_sync);
    EXPECT_TRUE(!p_text_cross.bind_3d_mrope);

    //    - Vision pack on last_dev -> MUST force sync=true AND bind_3d_mrope=true (even when async=true).
    const auto p_vis_same = strata::agx::badmit_plan_mtp_chunk_agx(true, 3, 3, true);
    EXPECT_TRUE(p_vis_same.allow_mtp_prefill);
    EXPECT_TRUE(p_vis_same.force_sync);
    EXPECT_TRUE(p_vis_same.bind_3d_mrope);

    //    - Vision pack cross-device (sm_device != last_dev) -> MUST fail closed (allow_mtp_prefill=false)
    const auto p_vis_cross = strata::agx::badmit_plan_mtp_chunk_agx(true, 0, 3, true);
    EXPECT_TRUE(!p_vis_cross.allow_mtp_prefill);
    EXPECT_TRUE(p_vis_cross.force_sync);
    EXPECT_TRUE(!p_vis_cross.bind_3d_mrope);

    // 2. Fast-text -> strip-image (`vis_mrope_delta == 0`) slot reuse via `force_register=true`:
    //    MUST bypass the fast-text early return, re-register a newly allocated `idx_pooled` buffer,
    //    and preserve solo global boundary isolation.
    set_env_var("STRATA_MROPE_DECOUPLED_PREFILL", "1");
    strata::agx::reset_env_for_tests();

    struct MockQsa { float* idx_pooled = nullptr; };
    struct MockSession {
        int64_t qsa_ord0 = 0;
        int64_t qsa_alloc = 1;
        std::vector<MockQsa> qsa_states;
    };
    struct MockStage { int dev = 0; };

    float buf_old[4] = {};
    float buf_new[4] = {};
    auto s0 = std::make_unique<MockSession>();
    s0->qsa_states.push_back(MockQsa{buf_old});
    std::vector<std::vector<std::unique_ptr<MockSession>>> bslot_ss(1);
    bslot_ss[0].resize(4);
    bslot_ss[0][2] = std::move(s0);
    std::vector<std::unique_ptr<MockStage>> stages;

    // Initial pure-text bind registers buf_old and marks slot 2 as fast-text.
    strata::agx::serve_mrope_decoupled_bind_slot_agx(bslot_ss, stages, 2, 0, 0, false, false);
    EXPECT_TRUE(strata::agx::mrope_decoupled_slot_is_fast_text_agx(2));
    EXPECT_EQ(strata::agx::mrope_decoupled_pooled_slot_id_agx(buf_old), static_cast<uint8_t>(2));

    // Set a distinct solo boundary to prove vision-pack bind does NOT clobber/inherit solo boundary.
    strata::agx::mrope_decoupled_set_solo_boundary_agx(96, 10, 20, 30);

    // Simulate elastic realloc producing a brand-new `idx_pooled` pointer `buf_new` on slot 2,
    // then admit a 1xN strip image (`vis_mrope_delta == 0`) with `force_register=true`.
    bslot_ss[0][2]->qsa_states[0].idx_pooled = buf_new;
    // Without force_register, fast-text early-return skips registration:
    strata::agx::serve_mrope_decoupled_bind_slot_agx(bslot_ss, stages, 2, 0, 0, false, false);
    EXPECT_EQ(strata::agx::mrope_decoupled_pooled_slot_id_agx(buf_new), static_cast<uint8_t>(0xFF));
    // With force_register=true (vision pack), `buf_new` MUST be registered and slot boundary stays cleared (-1)
    strata::agx::serve_mrope_decoupled_bind_slot_agx(bslot_ss, stages, 2, 0, 0, false, true);
    EXPECT_EQ(strata::agx::mrope_decoupled_pooled_slot_id_agx(buf_new), static_cast<uint8_t>(2));
    int32_t bc = 0, bt = 0, bh = 0, bw = 0;
    strata::agx::mrope_decoupled_slot_boundary_agx(2, bc, bt, bh, bw);
    EXPECT_EQ(bc, -1);

    // Explicit vision-pack boundary override works cleanly after force_register bind.
    strata::agx::mrope_decoupled_set_slot_boundary_agx(2, 64, 5, 6, 7);
    strata::agx::mrope_decoupled_slot_boundary_agx(2, bc, bt, bh, bw);
    EXPECT_EQ(bc, 64);
    EXPECT_EQ(bt, 5);
    EXPECT_EQ(bh, 6);
    EXPECT_EQ(bw, 7);

    // 3. CUDA-IPC-only zero-copy guard (`vision_pack_host_fallback_allowed_agx`):
    //    NEVER fall back to unwritten host SHM bytes when `cuda_ipc_only` or
    //    `STRATA_VISION_ZERO_COPY_OUT=1` + `cuda_ipc_base != nullptr` + `!host_pinned`.
    EXPECT_TRUE(strata::agx::vision_pack_host_fallback_allowed_agx(false, true, true, true, false));
    EXPECT_TRUE(!strata::agx::vision_pack_host_fallback_allowed_agx(true, true, false, true, true));
    EXPECT_TRUE(!strata::agx::vision_pack_host_fallback_allowed_agx(true, false, true, true, false));
    EXPECT_TRUE(strata::agx::vision_pack_host_fallback_allowed_agx(true, false, false, true, false));
    EXPECT_TRUE(strata::agx::vision_pack_host_fallback_allowed_agx(true, false, true, true, true));

    clear_all_test_envs();
    strata::agx::mrope_decoupled_reset_for_tests_agx();
}

void test_badmit_conc_green_gate_fallback_and_cross_gc_guards() {
    clear_all_test_envs();

    // 1. Opt-in env flag strictly defaults OFF (`STRATA_BADMIT_CONC_GREEN` unset/0, zero env.hpp edit).
    EXPECT_TRUE(!strata::agx::badmit_conc_green_env_agx());
    EXPECT_TRUE(!strata::agx::badmit_lora_d2d_slabs_env_agx());
    set_env_var("STRATA_BADMIT_CONC_GREEN", "0");
    EXPECT_TRUE(!strata::agx::badmit_conc_green_env_agx());
    set_env_var("STRATA_BADMIT_CONC_GREEN", "1");
    EXPECT_TRUE(strata::agx::badmit_conc_green_env_agx());
    set_env_var("STRATA_LORA_D2D_SLABS", "1");
    EXPECT_TRUE(strata::agx::badmit_lora_d2d_slabs_env_agx());
    set_env_var("STRATA_LORA_D2D_SLABS", nullptr);

    // 2. Pre-pipe_drain gate: positive happy-path with all admission-guard + conc-green-ctx invariants satisfied.
    auto make_valid_gate = []() {
        strata::agx::BadmitConcGreenGateInput in{};
        in.env_enabled            = true;
        in.batch_admit_enabled    = true;
        in.piped                  = true;
        in.n_pipe                 = 4;
        in.green_pool_active      = true;
        in.green_streams_distinct = true;
        in.piped_concurrent_ok    = true;
        in.shared_kv_pool_on      = false;
        in.lora_d2d_slabs_on      = false;
        in.pf_cuda_graph_on       = false;
        in.gdn_cow_fork_on        = false;
        in.slot_elastic_on        = false;
        in.pipeline_busy_blocker  = false;
        in.any_stream_capturing   = false;
        in.header_valid           = true;
        in.cohort_k               = 2;
        in.all_slots_disjoint     = true;
        return in;
    };

    const auto ok_dec = strata::agx::evaluate_badmit_conc_green_gate_agx(make_valid_gate());
    EXPECT_TRUE(ok_dec.allow_concurrent);
    EXPECT_EQ(std::string(ok_dec.reason), std::string("ok"));

    // 3. Complete fail-closed negative matrix (every disqualifier falls back cleanly to pipe_drain()).
    {
        auto in = make_valid_gate(); in.env_enabled = false;
        auto d = strata::agx::evaluate_badmit_conc_green_gate_agx(in);
        EXPECT_TRUE(!d.allow_concurrent);
        EXPECT_EQ(std::string(d.reason), std::string("disabled"));
    }
    {
        auto in = make_valid_gate(); in.batch_admit_enabled = false;
        auto d = strata::agx::evaluate_badmit_conc_green_gate_agx(in);
        EXPECT_TRUE(!d.allow_concurrent);
        EXPECT_EQ(std::string(d.reason), std::string("batch_admit_off"));
    }
    {
        auto in = make_valid_gate(); in.n_pipe = 1;
        auto d = strata::agx::evaluate_badmit_conc_green_gate_agx(in);
        EXPECT_TRUE(!d.allow_concurrent);
        EXPECT_EQ(std::string(d.reason), std::string("not_piped_multistage"));
    }
    {
        auto in = make_valid_gate(); in.green_pool_active = false;
        auto d = strata::agx::evaluate_badmit_conc_green_gate_agx(in);
        EXPECT_TRUE(!d.allow_concurrent);
        EXPECT_EQ(std::string(d.reason), std::string("green_ctx_inactive"));
    }
    {
        auto in = make_valid_gate(); in.green_streams_distinct = false;
        auto d = strata::agx::evaluate_badmit_conc_green_gate_agx(in);
        EXPECT_TRUE(!d.allow_concurrent);
        EXPECT_EQ(std::string(d.reason), std::string("green_streams_not_distinct"));
    }
    {
        auto in = make_valid_gate(); in.piped_concurrent_ok = false;
        auto d = strata::agx::evaluate_badmit_conc_green_gate_agx(in);
        EXPECT_TRUE(!d.allow_concurrent);
        EXPECT_EQ(std::string(d.reason), std::string("piped_concurrent_off"));
    }
    {
        auto in = make_valid_gate(); in.shared_kv_pool_on = true;
        auto d = strata::agx::evaluate_badmit_conc_green_gate_agx(in);
        EXPECT_TRUE(!d.allow_concurrent);
        EXPECT_EQ(std::string(d.reason), std::string("shared_kv_pool_on"));
    }
    {
        auto in = make_valid_gate(); in.lora_d2d_slabs_on = true;
        auto d = strata::agx::evaluate_badmit_conc_green_gate_agx(in);
        EXPECT_TRUE(!d.allow_concurrent);
        EXPECT_EQ(std::string(d.reason), std::string("lora_d2d_slabs_banned"));
    }
    {
        auto in = make_valid_gate(); in.pf_cuda_graph_on = true;
        auto d = strata::agx::evaluate_badmit_conc_green_gate_agx(in);
        EXPECT_TRUE(!d.allow_concurrent);
        EXPECT_EQ(std::string(d.reason), std::string("pf_cuda_graph_on"));
    }
    {
        auto in = make_valid_gate(); in.gdn_cow_fork_on = true;
        auto d = strata::agx::evaluate_badmit_conc_green_gate_agx(in);
        EXPECT_TRUE(!d.allow_concurrent);
        EXPECT_EQ(std::string(d.reason), std::string("gdn_cow_fork_on"));
    }
    {
        auto in = make_valid_gate(); in.slot_elastic_on = true;
        auto d = strata::agx::evaluate_badmit_conc_green_gate_agx(in);
        EXPECT_TRUE(!d.allow_concurrent);
        EXPECT_EQ(std::string(d.reason), std::string("slot_elastic_vmm_on"));
    }
    {
        auto in = make_valid_gate(); in.pipeline_busy_blocker = true;
        auto d = strata::agx::evaluate_badmit_conc_green_gate_agx(in);
        EXPECT_TRUE(!d.allow_concurrent);
        EXPECT_EQ(std::string(d.reason), std::string("pipeline_busy_blocker"));
    }
    {
        // #385732: active CUDA Graph capture on any prefill/decode stream MUST fail closed.
        auto in = make_valid_gate(); in.any_stream_capturing = true;
        auto d = strata::agx::evaluate_badmit_conc_green_gate_agx(in);
        EXPECT_TRUE(!d.allow_concurrent);
        EXPECT_EQ(std::string(d.reason), std::string("cross_gc_graph_capture_active"));
    }
    {
        auto in = make_valid_gate(); in.all_slots_disjoint = false;
        auto d = strata::agx::evaluate_badmit_conc_green_gate_agx(in);
        EXPECT_TRUE(!d.allow_concurrent);
        EXPECT_EQ(std::string(d.reason), std::string("slot_not_disjoint"));
    }

    // 4. Cohort-level ticket fallback gate (fail closed to pipe_drain on vision/ckpt/warm/park/bias/busy-MTP).
    auto make_valid_cohort = []() {
        strata::agx::BadmitConcGreenCohortInput c{};
        c.n_valid_tickets = 2;
        return c;
    };
    EXPECT_TRUE(strata::agx::evaluate_badmit_conc_green_cohort_agx(make_valid_cohort()).allow_concurrent);
    {
        auto c = make_valid_cohort(); c.n_valid_tickets = 0;
        auto d = strata::agx::evaluate_badmit_conc_green_cohort_agx(c);
        EXPECT_TRUE(!d.allow_concurrent);
        EXPECT_EQ(std::string(d.reason), std::string("no_valid_tickets"));
    }
    {
        auto c = make_valid_cohort(); c.vision_cohort = true;
        auto d = strata::agx::evaluate_badmit_conc_green_cohort_agx(c);
        EXPECT_TRUE(!d.allow_concurrent);
        EXPECT_EQ(std::string(d.reason), std::string("vision_cohort"));
    }
    {
        auto c = make_valid_cohort(); c.any_from_ckpt = true;
        auto d = strata::agx::evaluate_badmit_conc_green_cohort_agx(c);
        EXPECT_TRUE(!d.allow_concurrent);
        EXPECT_EQ(std::string(d.reason), std::string("checkpoint_restore"));
    }
    {
        auto c = make_valid_cohort(); c.any_warm_pfx = true;
        auto d = strata::agx::evaluate_badmit_conc_green_cohort_agx(c);
        EXPECT_TRUE(!d.allow_concurrent);
        EXPECT_EQ(std::string(d.reason), std::string("warm_prefix"));
    }
    {
        auto c = make_valid_cohort(); c.any_needs_park = true; c.park_nonblocking_ok = false;
        auto d = strata::agx::evaluate_badmit_conc_green_cohort_agx(c);
        EXPECT_TRUE(!d.allow_concurrent);
        EXPECT_EQ(std::string(d.reason), std::string("park_slot_sync"));
    }
    {
        // conc-green-ctx: non-blocking park (`park_slot_conc_green`) allows cold concurrent admission.
        auto c = make_valid_cohort(); c.any_needs_park = true; c.park_nonblocking_ok = true;
        auto d = strata::agx::evaluate_badmit_conc_green_cohort_agx(c);
        EXPECT_TRUE(d.allow_concurrent);
        EXPECT_EQ(std::string(d.reason), std::string("ok"));
    }
    {
        // Even with non-blocking park armed, vision/ckpt/warm/bias/mtp_busy remain strictly fail-closed.
        auto c = make_valid_cohort(); c.any_needs_park = true; c.park_nonblocking_ok = true; c.any_warm_pfx = true;
        auto d = strata::agx::evaluate_badmit_conc_green_cohort_agx(c);
        EXPECT_TRUE(!d.allow_concurrent);
        EXPECT_EQ(std::string(d.reason), std::string("warm_prefix"));
    }
    {
        auto c = make_valid_cohort(); c.any_needs_park = true; c.park_nonblocking_ok = true; c.any_from_ckpt = true;
        auto d = strata::agx::evaluate_badmit_conc_green_cohort_agx(c);
        EXPECT_TRUE(!d.allow_concurrent);
        EXPECT_EQ(std::string(d.reason), std::string("checkpoint_restore"));
    }
    {
        auto c = make_valid_cohort(); c.any_needs_park = true; c.park_nonblocking_ok = true; c.vision_cohort = true;
        auto d = strata::agx::evaluate_badmit_conc_green_cohort_agx(c);
        EXPECT_TRUE(!d.allow_concurrent);
        EXPECT_EQ(std::string(d.reason), std::string("vision_cohort"));
    }
    {
        auto c = make_valid_cohort(); c.any_needs_park = true; c.park_nonblocking_ok = true; c.any_has_bias = true;
        auto d = strata::agx::evaluate_badmit_conc_green_cohort_agx(c);
        EXPECT_TRUE(!d.allow_concurrent);
        EXPECT_EQ(std::string(d.reason), std::string("logit_bias_sync"));
    }
    {
        auto c = make_valid_cohort(); c.any_needs_park = true; c.park_nonblocking_ok = true; c.any_mtp_busy = true;
        auto d = strata::agx::evaluate_badmit_conc_green_cohort_agx(c);
        EXPECT_TRUE(!d.allow_concurrent);
        EXPECT_EQ(std::string(d.reason), std::string("mtp_wide_busy"));
    }
    {
        auto c = make_valid_cohort(); c.any_has_bias = true;
        auto d = strata::agx::evaluate_badmit_conc_green_cohort_agx(c);
        EXPECT_TRUE(!d.allow_concurrent);
        EXPECT_EQ(std::string(d.reason), std::string("logit_bias_sync"));
    }
    {
        auto c = make_valid_cohort(); c.any_mtp_busy = true;
        auto d = strata::agx::evaluate_badmit_conc_green_cohort_agx(c);
        EXPECT_TRUE(!d.allow_concurrent);
        EXPECT_EQ(std::string(d.reason), std::string("mtp_wide_busy"));
    }

    // 5. Cross-Green-Context event-fence #385732 guard: disjoint streams + zero active graph capture.
    int dummy_pf = 1, dummy_dec = 2;
    EXPECT_EQ(strata::agx::badmit_green_fence_streams_check_agx(&dummy_pf, &dummy_dec, false, false),
              strata::agx::BadmitGreenFenceStatus::kOk);
    EXPECT_EQ(strata::agx::badmit_green_fence_streams_check_agx(nullptr, &dummy_dec, false, false),
              strata::agx::BadmitGreenFenceStatus::kInvalidArgs);
    EXPECT_EQ(strata::agx::badmit_green_fence_streams_check_agx(&dummy_pf, nullptr, false, false),
              strata::agx::BadmitGreenFenceStatus::kInvalidArgs);
    EXPECT_EQ(strata::agx::badmit_green_fence_streams_check_agx(&dummy_pf, &dummy_pf, false, false),
              strata::agx::BadmitGreenFenceStatus::kSameStreamAlias);
    EXPECT_EQ(strata::agx::badmit_green_fence_streams_check_agx(&dummy_pf, &dummy_dec, true, false),
              strata::agx::BadmitGreenFenceStatus::kCaptureActive);
    EXPECT_EQ(strata::agx::badmit_green_fence_streams_check_agx(&dummy_pf, &dummy_dec, false, true),
              strata::agx::BadmitGreenFenceStatus::kCaptureActive);

    // 6. STRATA_BADMIT_CONC_GREEN=1 unlocks conc_prefill_skip_staged_source_agx when all experts are resident.
    clear_all_test_envs();
    EXPECT_TRUE(!strata::agx::conc_prefill_skip_staged_source_agx(true, {0, 1, 2}));
    set_env_var("STRATA_BADMIT_CONC_GREEN", "1");
    EXPECT_TRUE(strata::agx::conc_prefill_skip_staged_source_agx(true, {0, 1, 2}));
    EXPECT_TRUE(!strata::agx::conc_prefill_skip_staged_source_agx(false, {0, 1, 2}));
    EXPECT_TRUE(!strata::agx::conc_prefill_skip_staged_source_agx(true, {0, -1, 2}));

    clear_all_test_envs();
}

}  // namespace

int main() {
    test_env_defaults_and_clamps();
    test_slot_read_cold_nodrain_invariants();
    test_bgenib_and_bgbdi_framing_and_parsing();
    test_subcohort_wave_partitioning();
    test_contig_snapshot_mtp_key_and_region_cap();
    test_vision_pack_fail_closed_mrope_guards();
    test_vision_pack_mtp_contract_and_strip_image_slot_reuse();
    test_badmit_conc_green_gate_fallback_and_cross_gc_guards();
    if (g_failures == 0) {
        std::printf("PASS: agx_fleet_admission_test (all 8 suites passed)\n");
        return 0;
    }
    std::fprintf(stderr, "FAIL: agx_fleet_admission_test (%d failures)\n", g_failures);
    return 1;
}
