// tests/agx/agx_core_unit_test.cpp - Unit + Multi-GPU CUDA verification for Strata-AGX core sidecar.
//
// Verifies:
//   1. Symmetric stage boundary validation (10,20,30 on 4x4090 & 20/20 on 2x3090).
//   2. Distributed Per-GPU BF16 PLE bijection & per-GPU VRAM budgeting (1.0-1.5 GiB/GPU + ple_raw_dev).
//   3. Live multi-GPU (2x RTX 3090) DistributedPleVramCache + ple_gather_hybrid_vram_uva_agx bitwise KL==0.0.
//   4. 310/310 multi-stage PEFT LoRA coverage + vision/MTP rejection + GDN V-head permutation.
//   5. Live GPU static Q8_0/BF16 LoRA merge + exact lora_scale=0.0 vision bypass vs unmerged base (KL < 1e-5)
//   6. TbwWriteGovernor pre-check & exponential backoff + CONV_DROP / SLOT_DROP IPC commands.
//   7. PartialP2pMatrix + PinnedBounceRing non-P2P staged D2D parity + FP32 KL/checksum math.

#include "strata/agx/async_park_worker.hpp"
#include "strata/agx/badmit_driver.hpp"
#include "strata/agx/core_hooks.hpp"
#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/env_prefill.hpp"
#include "strata/agx/ext_prefill.hpp"
#include "strata/agx/green_ctx_pp4_agx.hpp"
#include "strata/agx/prefill_chunk_plan_agx.hpp"
#include "strata/agx/lora_promote_q8.hpp"
#include "strata/agx/lora_runtime.hpp"
#include "strata/agx/merkle_cursor.hpp"
#include "strata/agx/mtp_group_dist.hpp"
#include "strata/agx/mtp_merged_pass.hpp"
#include "strata/agx/nvme_delta_v2.hpp"
#include "strata/agx/partial_p2p.hpp"
#include "strata/agx/peft_lora_loader.hpp"
#include "strata/agx/pinned_bounce_ring.hpp"
#include "strata/agx/piped_spec_cascade.hpp"
#include "strata/agx/ple_vram_cache.hpp"
#include "strata/agx/session_lease.hpp"
#include "strata/agx/sm86_pf_handoff_wc.hpp"
#include "strata/agx/tbw_governor.hpp"
#include "strata/agx/vision_shm_ipc.hpp"
#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/green_ctx.hpp"
#include "strata/core/weights.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/prefill/prefill.hpp"

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>
#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace {

int g_failures = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, msg); \
        ++g_failures; \
    } \
} while (0)

void test_stage_boundaries() {
    std::vector<strata::agx::StageSplitBoundary> out;
    std::string err;

    // 4x RTX 4090 symmetric 10,20,30 split
    CHECK(strata::agx::validate_stage_boundaries(40, {10, 20, 30}, {0, 1, 2, 3}, out, err),
          "4x4090 10,20,30 split must validate");
    CHECK(out.size() == 4 && out[0].lb == 0 && out[0].le == 10 && out[3].lb == 30 && out[3].le == 40,
          "4x4090 10,20,30 boundaries exact");

    // 2x RTX 3090 symmetric 20/20 split
    CHECK(strata::agx::validate_stage_boundaries(40, {20}, {0, 1}, out, err),
          "2x3090 20/20 split must validate");
    CHECK(out.size() == 2 && out[0].lb == 0 && out[0].le == 20 && out[1].lb == 20 && out[1].le == 40,
          "2x3090 20/20 boundaries exact");

    // Reject broken boundaries
    CHECK(!strata::agx::validate_stage_boundaries(40, {20, 15}, {0, 1, 2}, out, err),
          "non-monotonic split must fail");
    std::printf("[PASS] test_stage_boundaries (10,20,30 & 20/20)\n");
}

void test_ple_distributed_budget_and_bijection() {
    // 4 GiB total distributed across 4 GPUs -> 1.0 GiB/GPU (never 4 GiB on CUDA0)
    const uint64_t per_4 = strata::agx::ple_vram_resolve_per_gpu_mib(4096, 0, 4, true);
    CHECK(per_4 >= 1024 && per_4 <= 1536, "4-GPU distributed PLE must be 1.0-1.5 GiB/GPU");

    // 2x3090 distributed -> 1.0-1.5 GiB/GPU
    const uint64_t per_2 = strata::agx::ple_vram_resolve_per_gpu_mib(2560, 0, 2, true);
    CHECK(per_2 >= 1024 && per_2 <= 1536, "2-GPU distributed PLE must be 1.0-1.5 GiB/GPU");

    // Bijection proof on q4_lite (160,003,584 rows, BF16 head_dim=128 -> 256 B/row)
    const uint32_t k1 = strata::agx::ple_vram_select_log2_sets(1024, strata::agx::PleVramFormat::BF16, 128, 160003584ull);
    CHECK(k1 >= 19, "1 GiB q4_lite BF16 bijection must succeed");
    const uint32_t k2 = strata::agx::ple_vram_select_log2_sets(1024, strata::agx::PleVramFormat::BF16, 128, 80001792ull);
    CHECK(k2 >= 19 && strata::agx::ple_vram_bijective_ok(80001792ull, k2), "2-GPU sharded bijection exact");
    const uint32_t k4 = strata::agx::ple_vram_select_log2_sets(1024, strata::agx::PleVramFormat::BF16, 128, 40000896ull);
    CHECK(k4 >= 19 && strata::agx::ple_vram_bijective_ok(40000896ull, k4), "4-GPU sharded bijection exact");

    // PLE raw device buffer reserve
    const uint64_t raw_res = strata::agx::ple_raw_dev_reserve_bytes(4096, 16, 256);
    CHECK(raw_res == 4096ull * 16ull * 256ull, "ple_raw_dev_reserve_bytes exact (16 MiB at T=4096)");
    std::printf("[PASS] test_ple_distributed_budget_and_bijection (per_4=%llu MiB, per_2=%llu MiB)\n",
                static_cast<unsigned long long>(per_4), static_cast<unsigned long long>(per_2));
}

void test_tbw_governor_and_ipc_drop() {
    strata::agx::TbwWriteGovernor::Config cfg{};
    cfg.soft_bytes_per_day = 1000;
    cfg.hard_bytes_per_day = 2000;
    cfg.leaf_min_tokens_green = 100;
    cfg.leaf_min_hits_green = 1;
    cfg.base_backoff_ms = 50;
    cfg.max_backoff_ms = 500;
    strata::agx::TbwWriteGovernor gov(cfg);
    gov.set_force_ram_only_path("/nonexistent/force_ram_only_test");

    // Green pre-check + commit
    auto d1 = gov.pre_check_and_reserve(false, 500, 1, 900, 100000);
    CHECK(d1.allowed && d1.regime == strata::agx::TbwWriteGovernor::Regime::Green, "green leaf allowed");
    gov.commit_reservation(900, 900, false, 100000);

    // Hard cap pre-check rejection + exponential backoff
    auto d2 = gov.pre_check_and_reserve(false, 500, 1, 1200, 100001);
    CHECK(!d2.allowed && d2.regime == strata::agx::TbwWriteGovernor::Regime::Hard && d2.backoff_ms == 50,
          "hard cap denied with 50ms backoff");
    auto d3 = gov.pre_check_and_reserve(false, 500, 1, 1200, 100002);
    CHECK(!d3.allowed && d3.backoff_ms == 100, "second consecutive denial doubles backoff to 100ms");

    // CONV_DROP / SLOT_DROP IPC parser + P0 #2 targeted key isolation & active-slot busy guard
    struct MockConvEntry { struct Live { std::vector<int32_t> ids; } live; };
    struct MockConvCache {
        std::vector<uint64_t> serials{101, 202};
        std::vector<MockConvEntry> entries{MockConvEntry{{std::vector<int32_t>{1, 2, 3}}},
                                           MockConvEntry{{std::vector<int32_t>{4, 5, 6}}}};
        size_t size() const { return entries.size(); }
        uint64_t serial_at(size_t i) const { return serials[i]; }
        size_t index_of(uint64_t s) const {
            for (size_t i = 0; i < serials.size(); ++i) if (serials[i] == s) return i;
            return SIZE_MAX;
        }
        const MockConvEntry* find(uint64_t s) const {
            size_t i = index_of(s);
            return i == SIZE_MAX ? nullptr : &entries[i];
        }
        MockConvEntry take(size_t i) {
            MockConvEntry e = std::move(entries[i]);
            entries.erase(entries.begin() + static_cast<ptrdiff_t>(i));
            serials.erase(serials.begin() + static_cast<ptrdiff_t>(i));
            return e;
        }
        size_t clear() { size_t n = entries.size(); entries.clear(); serials.clear(); return n; }
    } mock_cache;
    std::string det;
    CHECK(strata::agx::serve_conv_drop_target_agx(mock_cache, "101", det) && det == "cleared=1" && mock_cache.size() == 1,
          "targeted CONV_DROP removes only matching entry (keeps sibling conversations intact)");
    CHECK(strata::agx::serve_conv_drop_target_agx(mock_cache, "999", det) && det == "cleared=0" && mock_cache.size() == 1,
          "unmatched CONV_DROP key never wipes other conversations");
    CHECK(strata::agx::serve_conv_drop_target_agx(mock_cache, "*", det) && det == "cleared=1" && mock_cache.size() == 0,
          "wildcard CONV_DROP * clears all");

    // Multi-stage READ_WIN_MAX_T=0 guard (P1 #5)
    CHECK(strata::agx::prefill_guard_read_win_max_t_agx(4, 16, 4, 16) == 0,
          "multi-stage split with ver_max_t > S must clamp read_win_max_t to 0");
    CHECK(strata::agx::prefill_guard_read_win_max_t_agx(1, 16, 4, 16) == 16,
          "single-GPU preserves requested read_win_max_t");

    std::string got_conv;
    int got_slot = -1;
    bool slot_busy = true;
    strata::agx::ParkDropCallbacks cbs;
    cbs.drop_conversation = [&](const std::string& k, std::string& d) { got_conv = k; d = "cleared=1"; return true; };
    cbs.drop_slot = [&](int s, std::string& d) {
        got_slot = s;
        if (slot_busy) { d = "busy"; return false; }
        d = "dropped";
        return true;
    };
    CHECK(strata::agx::serve_try_handle_drop_cmd_agx("CONV_DROP sess_abc", cbs) && got_conv == "sess_abc",
          "CONV_DROP parsed cleanly");
    CHECK(strata::agx::serve_try_handle_drop_cmd_agx("SLOT_DROP 7", cbs) && got_slot == 7,
          "SLOT_DROP busy handled cleanly");
    slot_busy = false;
    CHECK(strata::agx::serve_try_handle_drop_cmd_agx("SLOT_DROP 7", cbs) && got_slot == 7,
          "SLOT_DROP idle parsed cleanly");
    CHECK(!strata::agx::serve_try_handle_drop_cmd_agx("GEN 16 1,2,3", cbs), "non-drop command untouched");
    bool flush_called = false;
    bool status_called = false;
    cbs.flush_all = [&](std::string& d) { flush_called = true; d = "flushed=3"; return true; };
    cbs.nvme_cache_status = [&](std::string& d) { status_called = true; d = "persist=1 delta_v2=1"; return true; };
    CHECK(strata::agx::serve_try_handle_drop_cmd_agx("NVME_FLUSH_ALL", cbs) && flush_called,
          "NVME_FLUSH_ALL dispatched cleanly");
    CHECK(strata::agx::serve_try_handle_drop_cmd_agx("NVME_CACHE_STATUS", cbs) && status_called,
          "NVME_CACHE_STATUS dispatched cleanly");
    std::printf("[PASS] test_tbw_governor_and_ipc_drop\n");
}

void test_nvme_3tier_persistence_and_guards() {
    // 1. Default OFF invariant (all levers opt-in, TBW pre-check passes through when unset)
    unsetenv("STRATA_NVME_PERSIST");
    unsetenv("STRATA_NVME_DELTA_V2");
    unsetenv("STRATA_NVME_DELTA_V3");
    unsetenv("STRATA_MERKLE_CURSOR");
    unsetenv("STRATA_NVME_TBW_PROFILE");
    unsetenv("STRATA_NVME_TBW_SOFT_GB");
    unsetenv("STRATA_NVME_TBW_HARD_GB");
    strata::agx::reset_env_for_tests();
    CHECK(!strata::agx::conv_nvme_persist_enabled_agx(), "STRATA_NVME_PERSIST default off");
    CHECK(!strata::agx::conv_nvme_delta_v2_enabled_agx(), "STRATA_NVME_DELTA_V2 default off");
    {
        auto& gov0 = strata::agx::global_tbw_governor();
        gov0.reset_for_tests();
        gov0.set_force_ram_only_path("/nonexistent/force_ram_only_default0");
        uint64_t bo0 = 999;
        const char* why0 = nullptr;
        CHECK(strata::agx::conv_delta_v2_precheck_tbw_agx(true, 128, 1, 4096, bo0, &why0),
              "default=0 TBW precheck passes through <2048-tok SSD spills");
        CHECK(bo0 == 0 && why0 != nullptr && std::strcmp(why0, "disabled") == 0 && gov0.reserved_bytes() == 0,
              "default=0 TBW precheck leaves reserved_bytes untouched");
    }

    // 2. StreamingSlabPair 2x4K-aligned ping-pong slabs
    strata::core::delta_v2_detail::StreamingSlabPair slabs;
    CHECK(slabs.init(64u << 10) && slabs.ready() && slabs.data(0) != slabs.data(1),
          "StreamingSlabPair allocates distinct aligned slabs");
    CHECK((reinterpret_cast<uintptr_t>(slabs.data(0)) % 4096u) == 0u &&
          (reinterpret_cast<uintptr_t>(slabs.data(1)) % 4096u) == 0u,
          "StreamingSlabPair 4 KiB aligned");

    // 3. TbwWriteGovernor endurance_93gb 93 GB/day cap + Hard-crossing trickle accounting + non-stalling RAM-only fallback
    const auto end_cfg = strata::agx::TbwWriteGovernor::Config::for_endurance_93gb();
    CHECK(end_cfg.hard_bytes_per_day == 93000000000ULL && end_cfg.soft_bytes_per_day == 75000000000ULL,
          "endurance_93gb TBW cap is 93 GB/day hard / 75 GB/day soft");
    setenv("STRATA_NVME_TBW_PROFILE", "endurance_93gb", 1);
    strata::agx::reset_env_for_tests();
    auto& gov = strata::agx::global_tbw_governor();
    gov.reset_for_tests();
    gov.set_force_ram_only_path("/nonexistent/force_ram_only_a9");
    auto tight = end_cfg;
    tight.soft_bytes_per_day = 512;
    tight.hard_bytes_per_day = 1024;
    tight.hard_base_trickle_per_day = 0;
    gov.set_config(tight);
    uint64_t bo = 0;
    const char* why = nullptr;
    CHECK(!strata::agx::conv_delta_v2_precheck_tbw_agx(false, 4096, 2, 2048, bo, &why),
          "hard cap triggers non-stalling RAM-only fallback when TBW profile enabled");
    CHECK(std::strcmp(why, "tbw_hard_cap") == 0, "TBW fallback reason is tbw_hard_cap");

    // Verify Hard-crossing base write credits hard_base_bytes BEFORE subtracting reserved_bytes_!
    {
        strata::agx::TbwWriteGovernor::Config hcfg{};
        hcfg.soft_bytes_per_day = 1000;
        hcfg.hard_bytes_per_day = 2000;
        hcfg.hard_base_trickle_per_day = 800;
        hcfg.hard_base_min_tokens = 100;
        hcfg.base_min_tokens = 100;
        strata::agx::TbwWriteGovernor hgov(hcfg);
        hgov.set_force_ram_only_path("/nonexistent/force_ram_only_hard_cross");
        CHECK(!hgov.force_ram_only_active(), "force_ram_only_active locked read clean");
        auto g1 = hgov.pre_check_and_reserve(true, 200, 1, 1500, 200000);
        CHECK(g1.allowed, "initial base write within Soft/Hard allowed");
        hgov.commit_reservation(1500, 1500, true, 200000);
        auto g2 = hgov.pre_check_and_reserve(true, 200, 1, 700, 200001);
        CHECK(g2.allowed && g2.regime == strata::agx::TbwWriteGovernor::Regime::Hard,
              "first Hard-crossing base trickle allowed");
        hgov.commit_reservation(700, 700, true, 200001);
        auto g3 = hgov.pre_check_and_reserve(true, 200, 1, 200, 200002);
        CHECK(!g3.allowed && std::strcmp(g3.reason, "tbw_hard_cap") == 0,
              "second Hard base trickle denied because Hard-crossing commit credited hard_base_bytes");
    }
    unsetenv("STRATA_NVME_TBW_PROFILE");
    gov.reset_for_tests();
    gov.set_force_ram_only_path("/nonexistent/force_ram_only_a9");

    // 4. Read-only MerklePrefixRing BGEND lookup (zero observe() mutations)
    setenv("STRATA_MERKLE_CURSOR", "1", 1);
    strata::agx::reset_env_for_tests();
    auto& ring = strata::agx::conv_merkle_ring_agx();
    ring.clear();
    ring.reset_counters_for_tests();
    std::vector<int32_t> base_toks(4096);
    for (size_t i = 0; i < base_toks.size(); ++i) base_toks[i] = static_cast<int32_t>(100 + i);
    ring.observe(base_toks.data(), base_toks.size(), 1);
    CHECK(ring.observe_count() == 1 && ring.size() == 1, "completed commit observes once");
    ring.reset_counters_for_tests();
    auto query_toks = base_toks;
    query_toks[3000] = -999;
    const size_t lcp = strata::agx::conv_bgend_merkle_lookup_lcp_agx(query_toks.data(), query_toks.size());
    CHECK(lcp == 3000, "read-only BGEND lookup finds exact LCP=3000");
    CHECK(ring.observe_count() == 0 && ring.lookup_count() == 1,
          "BGEND lookup never calls observe()");

    // 5. Bounded SharedKvTier0Index + conv_floor_evict_agx + NVME_CACHE_STATUS compat_key/evicted_keys
    auto& t0 = strata::agx::conv_tier0_index_agx();
    t0.clear();
    t0.set_max_bytes(1024);
    t0.set_compat_key(strata::core::delta_v2_detail::compat_key_hex16(0xCAFE, 0xBEEF));
    CHECK(t0.insert("k1", 400, false) && t0.insert("k2", 400, false) && t0.insert("k3", 400, false),
          "tier0 bounded inserts succeed");
    CHECK(t0.used_bytes() <= 1024 && t0.size() == 2, "tier0 auto-evicts oldest over byte budget");
    const size_t freed = strata::agx::conv_floor_evict_agx(400);
    CHECK(freed >= 400 && t0.used_bytes() <= 400, "conv_floor_evict_agx frees requested bytes");
    const std::string st1 = strata::agx::conv_nvme_cache_status_agx();
    CHECK(t0.compat_key() == "a6eeb0f6638fde78" &&
          st1.find("compat_key=a6eeb0f6638fde78") != std::string::npos,
          "NVME_CACHE_STATUS emits exact 16-hex compat_key= matching Python nvme_reaper SHA-256");
    CHECK(st1.find("evicted_keys=k1,k2") != std::string::npos,
          "NVME_CACHE_STATUS emits evicted_keys= for budget + floor evictions");
    const std::string st2 = strata::agx::conv_nvme_cache_status_agx();
    CHECK(st2.find("evicted_keys=none") != std::string::npos,
          "NVME_CACHE_STATUS drains evicted_keys on subsequent poll");

    // 6. AsyncParkWorker hard byte cap + overflow guard + empty-key spec-base reject + fast stop() + flush preserves ready_parks_
    {
        strata::core::AsyncParkWorker w;
        w.set_write_queue_budget(1024, 512);
        w.set_avail_ram_probe([]() -> uint64_t { return 256; });  // below floor.
        CHECK(!w.enqueue_nvme_write("s1", 128, false, [] {}), "RAM below floor drops write non-blockingly");
        w.set_avail_ram_probe([]() -> uint64_t { return 4096; });
        CHECK(!w.enqueue_nvme_write("s1", 2048, false, [] {}), "write > queue byte cap dropped");
        CHECK(!w.enqueue_nvme_write("s1", UINT64_MAX - 16, false, [] {}), "overflow-safe write byte check rejects huge est_bytes");
        CHECK(!w.enqueue_nvme_write("", 128, true, [] {}), "empty key rejected when is_spec_base=true");
        CHECK(w.enqueue_nvme_write("s_cap", 128, true, [] {}), "spec base write 1/2 accepted");
        CHECK(w.enqueue_nvme_write("s_cap", 128, true, [] {}), "spec base write 2/2 accepted");
        CHECK(!w.enqueue_nvme_write("s_cap", 128, true, [] {}), "spec base write 3/2 rejected");
        CHECK(w.spec_base_dropped_count() == 2 && w.queue_dropped_count() == 3, "drop counters exact");
        (void) w.flush_all([](strata::core::AsyncParkWorker::CompletedPark&&) {});
        CHECK(w.queued_write_bytes() == 0 && w.nvme_writes_completed() == 2, "flush_all drains all queued writes");
        w.stop();
    }
    // Verify AsyncParkWorker::stop() exits immediately without draining remaining slow backlog.
    {
        strata::core::AsyncParkWorker w;
        w.set_write_queue_budget(1ULL << 30, 0);
        std::mutex gate_mu;
        std::condition_variable gate_cv;
        bool entered = false;
        bool release = false;
        CHECK(w.enqueue_nvme_write("k0", 64, false, [&]() {
            std::unique_lock<std::mutex> lk(gate_mu);
            entered = true;
            gate_cv.notify_all();
            gate_cv.wait(lk, [&]() { return release; });
        }), "enqueue gated write #0");
        {
            std::unique_lock<std::mutex> lk(gate_mu);
            gate_cv.wait(lk, [&]() { return entered; });
        }
        std::atomic<int> slow_ran{0};
        for (int i = 0; i < 30; ++i) {
            CHECK(w.enqueue_nvme_write("ks_" + std::to_string(i), 64, false, [&]() {
                std::this_thread::sleep_for(std::chrono::milliseconds(150));
                slow_ran.fetch_add(1, std::memory_order_relaxed);
            }), "enqueue queued backlog write");
        }
        const auto t_stop0 = std::chrono::steady_clock::now();
        std::thread releaser([&]() {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            std::lock_guard<std::mutex> lk(gate_mu);
            release = true;
            gate_cv.notify_all();
        });
        w.stop();
        releaser.join();
        const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t_stop0).count();
        CHECK(elapsed_ms < 1500 && slow_ran.load() == 0,
              "AsyncParkWorker::stop() returns immediately without draining queued backlog");
    }
    // Verify conv_nvme_flush_all_agx() flushes write_queue_ WITHOUT discarding ready_parks_!
    {
        auto& pw = strata::agx::conv_park_worker_agx();
        (void) pw.drain_all([](strata::core::AsyncParkWorker::CompletedPark&&) {});
        std::atomic<int> write_done{0};
        (void) pw.submit_park("keep_park_key", {1, 2, 3}, 0, 3, []() {
            return std::make_shared<strata::core::SavedConversation>();
        });
        CHECK(pw.enqueue_nvme_write("flush_w1", 64, false, [&]() {
            write_done.fetch_add(1, std::memory_order_relaxed);
        }), "enqueue NVMe write on global park worker");
        (void) strata::agx::conv_nvme_flush_all_agx();
        CHECK(write_done.load() == 1, "conv_nvme_flush_all_agx completes queued NVMe write");
        size_t drained = 0;
        (void) pw.drain_all([&](strata::core::AsyncParkWorker::CompletedPark&& cp) {
            if (cp.nvme_key == "keep_park_key" && cp.conv) ++drained;
        });
        CHECK(drained == 1, "conv_nvme_flush_all_agx preserves ready_parks_ without discarding");
    }

    // 7. SessionLeaseRegistry 3-tier VRAM -> HostRam -> Nvme lifecycle
    {
        strata::agx::SessionLeaseRegistry reg(10, 20, 30);
        reg.acquire_vram("sid1", "key1", 0, 4096, 100);
        CHECK(reg.get("sid1")->tier == strata::agx::LeaseTier::Vram, "acquired VRAM tier");
        reg.acquire_vram("sid2", "key2", 0, 2048, 101);  // displaces sid1 -> HostRam
        CHECK(reg.get("sid1")->tier == strata::agx::LeaseTier::HostRam, "displaced slot demotes to HostRam");
        CHECK(reg.demote_to_nvme("sid1", 4096, 102) && reg.get("sid1")->tier == strata::agx::LeaseTier::Nvme,
              "demote_to_nvme transitions cleanly");
        const auto active = reg.active_nvme_keys(102);
        CHECK(active.size() == 1 && active[0] == "key2", "active_nvme_keys protects live VRAM/RAM only");
        CHECK(reg.cleanup_expired(115) == 1 && reg.get("sid2")->tier == strata::agx::LeaseTier::HostRam,
              "expired VRAM lease transitions to HostRam");
        CHECK(reg.cleanup_expired(140) == 2 && reg.size() == 1, "expired HostRam->Nvme and old Nvme reaped");
    }

#if !defined(_WIN32)
    // 8. End-to-end NVMe Delta V2 multi-turn save/restore across simulated restart + CRC rollback + mtime bump
    setenv("STRATA_NVME_PERSIST", "1", 1);
    setenv("STRATA_NVME_DELTA_V2", "1", 1);
    strata::agx::reset_env_for_tests();
    // Prefer ext4-backed /var/tmp over tmpfs /tmp so O_DIRECT is exercised when supported.
    const std::filesystem::path root = std::filesystem::exists("/var/tmp")
        ? (std::filesystem::path("/var/tmp") / ("strata_a9_test_" + std::to_string(::getpid())))
        : (std::filesystem::temp_directory_path() / ("strata_a9_test_" + std::to_string(::getpid())));
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root);
    const std::string prefix = (root / "sess1").string();
    const std::string lock_path = (root / "sess1.shard.lock").string();
    uint8_t key[32]{};
    for (int i = 0; i < 32; ++i) key[i] = static_cast<uint8_t>(i + 1);
    const uint64_t chunk_sz = 4096;
    std::vector<uint8_t> c0(chunk_sz, 0x11), c1(chunk_sz, 0x22), c2(chunk_sz, 0x33);
    std::vector<uint8_t> gdn1(256, 0xA1), gdn2(256, 0xB2);
    std::vector<uint8_t> idx1(64, 0xC1), qt1(32, 0xD1);
    std::vector<int32_t> toks1(2048), toks2(2112);
    for (size_t i = 0; i < toks2.size(); ++i) toks2[i] = static_cast<int32_t>(500 + i);
    for (size_t i = 0; i < toks1.size(); ++i) toks1[i] = toks2[i];

    std::string err;
    strata::agx::conv_merkle_ring_agx().clear();
    strata::agx::conv_session_leases_agx().clear();
    strata::agx::conv_tier0_index_agx().clear();
    strata::agx::conv_tier0_index_agx().set_max_bytes(size_t(64) << 20);
    strata::agx::conv_session_leases_agx().acquire_vram("sess1", "hexkey1", 0, toks1.size(), 100);

    // Turn 1 save (commit_seq=1, 2 chunks)
    CHECK(strata::agx::conv_nvme_save_session_agx(
              prefix, "sess1", "hexkey1", key, 1, 0xCAFE, 0xBEEF,
              toks1.data(), toks1.size(), gdn1.data(), gdn1.size(),
              idx1.data(), idx1.size(), qt1.data(), qt1.size(),
              {c0.data(), c1.data()}, 0, chunk_sz, lock_path, err, false, true),
          ("delta v2 turn 1 save ok: " + err).c_str());

    // Turn 2 incremental append (commit_seq=2, +1 chunk)
    CHECK(strata::agx::conv_nvme_save_session_agx(
              prefix, "sess1", "hexkey1", key, 2, 0xCAFE, 0xBEEF,
              toks2.data(), toks2.size(), gdn2.data(), gdn2.size(),
              idx1.data(), idx1.size(), qt1.data(), qt1.size(),
              {c2.data()}, 2, chunk_sz, lock_path, err, false, true),
          ("delta v2 turn 2 append ok: " + err).c_str());

    // Simulate process restart by wiping all in-memory state.
    strata::agx::conv_merkle_ring_agx().clear();
    strata::agx::conv_session_leases_agx().clear();
    strata::agx::conv_tier0_index_agx().clear();

    // Set mtime back by 120s and confirm restore explicitly refreshes mtime under noatime.
    const std::string gdn_path = prefix + ".gdn.slots";
    const struct timespec old_ts[2] = {{1700000000, 0}, {1700000000, 0}};
    (void) ::utimensat(AT_FDCWD, gdn_path.c_str(), old_ts, 0);

    strata::core::DeltaV2RestoreResult rr;
    CHECK(strata::agx::conv_nvme_restore_session_agx(
              prefix, 0xCAFE, 0xBEEF, key, strata::core::nvme_delta_slot_bytes_default(), lock_path, rr, err),
          ("delta v2 restore after restart ok: " + err).c_str());
    CHECK(rr.commit_seq == 2 && rr.token_ids == toks2 && rr.gdn_payload == gdn2 &&
          rr.committed_qsa_chunks == 3 && rr.qsa_chunks_flat.size() == 3 * chunk_sz &&
          rr.qsa_chunks_flat[0] == 0x11 && rr.qsa_chunks_flat[chunk_sz] == 0x22 &&
          rr.qsa_chunks_flat[2 * chunk_sz] == 0x33,
          "delta v2 multi-turn restore bitwise exact across simulated restart");
    struct stat st_after{};
    CHECK(::stat(gdn_path.c_str(), &st_after) == 0 && st_after.st_mtime > 1700000000,
          "restore explicitly bumped mtime on cache hit");

    // Corrupt newest slot (Slot 0 holds commit_seq=2 because 2 & 1 == 0) payload and verify rollback to Slot 1 (commit_seq=1)
    {
        int fd = ::open(gdn_path.c_str(), O_RDWR);
        CHECK(fd >= 0, "open gdn.slots to inject torn write");
        if (fd >= 0) {
            const uint8_t junk = 0xFF;
            CHECK(::pwrite(fd, &junk, 1, strata::core::kDeltaV2SlotHeaderBytes + 8) == 1, "corrupt slot 0 payload");
            ::close(fd);
        }
    }
    strata::core::DeltaV2RestoreResult rb;
    CHECK(strata::agx::conv_nvme_restore_session_agx(
              prefix, 0xCAFE, 0xBEEF, key, strata::core::nvme_delta_slot_bytes_default(), lock_path, rb, err),
          ("delta v2 atomic rollback ok: " + err).c_str());
    CHECK(rb.rolled_back_to_prev_slot && rb.commit_seq == 1 && rb.token_ids == toks1 && rb.gdn_payload == gdn1,
          "delta v2 rolls back cleanly to commit_seq=1 on torn write");

    // 9. P0-13b + P2-5: null payload pointer reject, resize running_qsa_crc recovery, fail-closed, QSA CRC & truncation rollback
    {
        const std::string rprefix = (root / "sess_resize").string();
        std::array<uint8_t, 32> rkey{};
        for (size_t i = 0; i < 32; ++i) rkey[i] = static_cast<uint8_t>(0x40 + i);
        std::vector<uint8_t> rc0(chunk_sz, 0x41), rc1(chunk_sz, 0x42), rc2(chunk_sz, 0x43), rc3(chunk_sz, 0x44);
        std::vector<uint8_t> rg1(512, 0x51), rg2(24576, 0x52), rg3(512, 0x53);
        std::vector<int32_t> rt1(128, 7), rt2(192, 8), rt3(256, 9);

        // Reject null payload section with non-zero byte count upfront.
        strata::core::DeltaV2CommitRequest bad_req{};
        bad_req.base_path_prefix = rprefix;
        bad_req.commit_seq = 1;
        bad_req.qsa_chunk_bytes = chunk_sz;
        bad_req.slot_bytes = 16384;
        bad_req.gdn_payload = nullptr;
        bad_req.gdn_payload_bytes = 64;
        const auto bad_res = strata::core::nvme_delta_v2_commit(bad_req);
        CHECK(!bad_res.ok, "nvme_delta_v2_commit rejects non-zero section with nullptr upfront");

        // Turn 1 (commit_seq=1 -> Slot 1, small 16 KiB slot_bytes, 2 QSA chunks)
        const std::vector<const uint8_t*> ch1 = {rc0.data(), rc1.data()};
        strata::core::DeltaV2CommitRequest req1{};
        req1.base_path_prefix = rprefix;
        req1.shard_lock_path = lock_path;
        req1.commit_seq = 1;
        req1.t_leaf = rt1.size();
        req1.already_committed_chunks = 0;
        req1.qsa_chunk_bytes = chunk_sz;
        req1.slot_bytes = 16384;
        req1.model_fp = 0x1111;
        req1.config_fp = 0x2222;
        req1.session_key = rkey;
        req1.delta_qsa_chunks = &ch1;
        req1.gdn_payload = rg1.data();
        req1.gdn_payload_bytes = rg1.size();
        req1.token_ids = rt1.data();
        req1.token_count = rt1.size();
        const auto cr1 = strata::core::nvme_delta_v2_commit(req1);
        CHECK(cr1.ok && cr1.slot_bytes_used == 16384, "resize test turn 1 ok");

        // Turn 2 (commit_seq=2 -> Slot 0, larger 24 KiB GDN payload triggers atomic resize eff_slot_bytes > req.slot_bytes)
        const std::vector<const uint8_t*> ch2 = {rc2.data()};
        strata::core::DeltaV2CommitRequest req2 = req1;
        req2.commit_seq = 2;
        req2.t_leaf = rt2.size();
        req2.already_committed_chunks = 2;
        req2.slot_bytes = 65536;
        req2.delta_qsa_chunks = &ch2;
        req2.gdn_payload = rg2.data();
        req2.gdn_payload_bytes = rg2.size();
        req2.token_ids = rt2.data();
        req2.token_count = rt2.size();
        const auto cr2 = strata::core::nvme_delta_v2_commit(req2);
        CHECK(cr2.ok && cr2.slot_bytes_used > req2.slot_bytes,
              "resize test turn 2 atomically resized .gdn.slots (eff_slot_bytes > req.slot_bytes)");

        // Turn 3 (commit_seq=3 -> Slot 1, passes small req.slot_bytes != eff_slot_bytes, recovers running_qsa_crc from resized file)
        const std::vector<const uint8_t*> ch3 = {rc3.data()};
        strata::core::DeltaV2CommitRequest req3 = req1;
        req3.commit_seq = 3;
        req3.t_leaf = rt3.size();
        req3.already_committed_chunks = 3;
        req3.slot_bytes = 65536;
        req3.delta_qsa_chunks = &ch3;
        req3.gdn_payload = rg3.data();
        req3.gdn_payload_bytes = rg3.size();
        req3.token_ids = rt3.data();
        req3.token_count = rt3.size();
        const auto cr3 = strata::core::nvme_delta_v2_commit(req3);
        CHECK(cr3.ok && cr3.slot_bytes_used == cr2.slot_bytes_used,
              "resize test turn 3 recovered running_qsa_crc across resized stride");

        const auto rr3 = strata::core::nvme_delta_v2_restore(
            rprefix, 0x1111, 0x2222, &rkey, 65536, nullptr, lock_path);
        CHECK(rr3.ok && rr3.commit_seq == 3 && rr3.committed_qsa_chunks == 4 &&
              rr3.qsa_chunks_flat.size() == 4 * chunk_sz &&
              rr3.qsa_chunks_flat[3 * chunk_sz] == 0x44,
              "resize test turn 3 restores all 4 QSA chunks with valid cumulative CRC32C");

        // Fail closed when already_committed_chunks cannot match any prior slot header.
        strata::core::DeltaV2CommitRequest req_bad_prev = req3;
        req_bad_prev.commit_seq = 4;
        req_bad_prev.already_committed_chunks = 99;
        req_bad_prev.delta_qsa_chunks = nullptr;
        const auto cr_bad_prev = strata::core::nvme_delta_v2_commit(req_bad_prev);
        CHECK(!cr_bad_prev.ok, "nvme_delta_v2_commit fails closed when prior qsa_crc32c is unrecoverable");

        // Corrupt chunk #3 (belonging only to commit_seq=3) -> restore MUST roll back to commit_seq=2.
        const std::string rqsa_path = rprefix + ".qsa.delta";
        {
            int qfd = ::open(rqsa_path.c_str(), O_RDWR);
            CHECK(qfd >= 0, "open resized qsa.delta to corrupt chunk #3");
            if (qfd >= 0) {
                const uint8_t junk = 0xEE;
                const off_t c3_off = static_cast<off_t>(strata::core::kDeltaV2SlotHeaderBytes + 3 * chunk_sz + 16);
                CHECK(::pwrite(qfd, &junk, 1, c3_off) == 1, "corrupt chunk #3 byte");
                ::close(qfd);
            }
        }
        const auto rb_qsa_crc = strata::core::nvme_delta_v2_restore(
            rprefix, 0x1111, 0x2222, &rkey, 65536, nullptr, lock_path);
        CHECK(rb_qsa_crc.ok && rb_qsa_crc.rolled_back_to_prev_slot &&
              rb_qsa_crc.commit_seq == 2 && rb_qsa_crc.committed_qsa_chunks == 3 &&
              rb_qsa_crc.gdn_payload == rg2,
              "restore rolls back cleanly to commit_seq=2 on QSA chunk CRC mismatch");

        // Truncate .qsa.delta to 3 chunks -> restore MUST also roll back cleanly to commit_seq=2.
        CHECK(::truncate(rqsa_path.c_str(), static_cast<off_t>(strata::core::kDeltaV2SlotHeaderBytes + 3 * chunk_sz)) == 0,
              "truncate qsa.delta to 3 chunks");
        const auto rb_qsa_trunc = strata::core::nvme_delta_v2_restore(
            rprefix, 0x1111, 0x2222, &rkey, 65536, nullptr, lock_path);
        CHECK(rb_qsa_trunc.ok && rb_qsa_trunc.rolled_back_to_prev_slot &&
              rb_qsa_trunc.commit_seq == 2 && rb_qsa_trunc.committed_qsa_chunks == 3,
              "restore rolls back cleanly to commit_seq=2 on QSA truncation");
    }

    std::filesystem::remove_all(root);
#endif
    unsetenv("STRATA_NVME_PERSIST");
    unsetenv("STRATA_NVME_DELTA_V2");
    unsetenv("STRATA_MERKLE_CURSOR");
    strata::agx::reset_env_for_tests();
    std::printf("[PASS] test_nvme_3tier_persistence_and_guards (Delta V2, resize CRC rollback, mtime, TBW, Merkle, fast stop)\n");
}

void test_peft_lora_310_parsing_and_vision_reject() {
    int64_t l = -1;
    strata::kernels::LoopTarget tgt = strata::kernels::LoopTarget::kCount;
    bool is_a = false;

    // Vision & MTP MUST be rejected
    CHECK(!strata::agx::peft_lora::parse_peft_module_key(
              "base_model.model.visual.blocks.0.attn.qkv.lora_A.weight", l, tgt, is_a),
          "visual.* rejected");
    CHECK(!strata::agx::peft_lora::parse_peft_module_key(
              "base_model.model.vision_tower.layers.0.self_attn.q_proj.lora_A.weight", l, tgt, is_a),
          "vision_tower.* rejected");
    CHECK(!strata::agx::peft_lora::parse_peft_module_key(
              "base_model.model.mtp.layers.0.self_attn.q_proj.lora_A.weight", l, tgt, is_a),
          "mtp.layers.* rejected");

    // Count exact 310 language-model hooks on Qwen4-35B-A3B (30 GDN x 8 + 10 QSA x 7 = 310)
    const char* gdn_mods[8] = {
        "linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.in_proj_a",
        "linear_attn.in_proj_b", "linear_attn.out_proj",
        "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj"
    };
    const char* qsa_mods[7] = {
        "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
        "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj"
    };
    int count = 0;
    for (int layer = 0; layer < 40; ++layer) {
        const bool is_qsa = ((layer % 4) == 3);
        const int nm = is_qsa ? 7 : 8;
        const char* const* mods = is_qsa ? qsa_mods : gdn_mods;
        for (int m = 0; m < nm; ++m) {
            const std::string key = "base_model.model.model.language_model.layers." +
                                    std::to_string(layer) + "." + mods[m] + ".lora_A.weight";
            CHECK(strata::agx::peft_lora::parse_peft_module_key(key, l, tgt, is_a) && l == layer && is_a,
                  "valid Qwen4 LoRA key parsed");
            ++count;
        }
    }
    CHECK(count == 310, "exact 310/310 Qwen4 language-model LoRA hooks parsed");
    std::printf("[PASS] test_peft_lora_310_parsing_and_vision_reject (310/310 parsed, vision/MTP rejected)\n");
}

void test_live_gpu_ple_and_lora_bypass() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("[SKIP] test_live_gpu_ple_and_lora_bypass (no CUDA GPU visible)\n");
        return;
    }
    std::printf("[INFO] Detected %d CUDA GPU(s) for live AGX verification\n", n_dev);

    // ---- 1. Distributed Per-GPU BF16 PLE Cache + bitwise parity vs host BF16 reference ----
    {
        constexpr uint64_t kRows = 65536;
        constexpr uint32_t kDim = 128;
        std::vector<uint16_t> host_bf16(kRows * kDim);
        std::mt19937 rng(42);
        std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
        for (size_t i = 0; i < host_bf16.size(); ++i) {
            host_bf16[i] = strata::kernels::bf16_from_f32(dist(rng));
        }

        std::vector<int> devs;
        for (int d = 0; d < std::min(n_dev, 2); ++d) devs.push_back(d);

        strata::agx::DistributedPleVramCache cache;
        strata::agx::DistributedPleVramCache::InitOptions opts{};
        opts.stage_devices = devs;
        opts.primary_ple_device = devs[0];
        opts.per_gpu_budget_mib = 32;  // compact 32 MiB/GPU for fast unit test
        opts.ple_raw_dev_bytes = 16ull << 20;
        opts.min_free_headroom_bytes = 128ull << 20;
        opts.head_dim = kDim;
        opts.bigram_end = 4096;
        opts.host_raw_table = reinterpret_cast<const uint8_t*>(host_bf16.data());
        opts.n_rows = kRows;
        opts.fmt = strata::agx::PleVramFormat::BF16;

        std::string err;
        CHECK(cache.init(opts, err), ("DistributedPleVramCache::init failed: " + err).c_str());
        if (cache.active()) {
            // Prewarm a subset of rows across all shards (even & odd row IDs -> GPU0 & GPU1)
            std::vector<uint32_t> test_ids = {0, 1, 2, 3, 17, 18, 1024, 1025, 30000, 30001, 65534, 65535};
            std::vector<uint32_t> prewarm_ids = {0, 1, 17, 18, 30000, 30001};  // half hits, half UVA misses
            (void) cache.prewarm_rows(prewarm_ids.data(), prewarm_ids.size(), nullptr);
            (void) cudaDeviceSynchronize();

            uint32_t* d_ids = nullptr;
            float* d_out = nullptr;
            const size_t nq = test_ids.size();
            CHECK(cudaSetDevice(devs[0]) == cudaSuccess, "set dev 0");
            CHECK(cudaMalloc(reinterpret_cast<void**>(&d_ids), nq * sizeof(uint32_t)) == cudaSuccess, "malloc ids");
            CHECK(cudaMalloc(reinterpret_cast<void**>(&d_out), nq * kDim * sizeof(float)) == cudaSuccess, "malloc out");
            CHECK(cudaMemcpy(d_ids, test_ids.data(), nq * sizeof(uint32_t), cudaMemcpyHostToDevice) == cudaSuccess, "h2d ids");

            strata::agx::cuda::ple_gather_hybrid_vram_uva_agx(d_ids, static_cast<int64_t>(nq), cache.dev_desc(), d_out, nullptr);
            CHECK(cudaDeviceSynchronize() == cudaSuccess, "sync ple gather");

            std::vector<float> got(nq * kDim);
            CHECK(cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "d2h out");
            double max_err = 0.0;
            for (size_t q = 0; q < nq; ++q) {
                for (uint32_t j = 0; j < kDim; ++j) {
                    const float ref = strata::kernels::f32_from_bf16(host_bf16[static_cast<size_t>(test_ids[q]) * kDim + j]);
                    max_err = std::max(max_err, std::fabs(static_cast<double>(got[q * kDim + j]) - static_cast<double>(ref)));
                }
            }
            CHECK(max_err == 0.0, "Distributed BF16 PLE gather must be 0-ULP bitwise identical to host BF16");
            std::printf("[PASS] Distributed BF16 PLE (%d shard(s), %.1f MiB total): max_abs_err=%.3e (0-ULP!)\n",
                        cache.shard_count(), static_cast<double>(cache.total_vram_bytes()) / (1024.0 * 1024.0), max_err);

            (void) cudaFree(d_ids);
            (void) cudaFree(d_out);
            cache.shutdown();
        }
    }

    // ---- 2. Static BF16 LoRA Merge + Exact Vision lora_scale=0.0 Bypass Parity ----
    {
        constexpr int kIn = 256;
        constexpr int kOut = 128;
        constexpr int kRank = 8;
        constexpr int kTok = 4;
        std::mt19937 rng(123);
        std::normal_distribution<float> nd(0.0f, 0.1f);

        std::vector<float> w_base_f32(kOut * kIn);
        std::vector<uint16_t> w_bf16(kOut * kIn);
        for (size_t i = 0; i < w_base_f32.size(); ++i) {
            w_bf16[i] = strata::kernels::bf16_from_f32(nd(rng));
            w_base_f32[i] = strata::kernels::f32_from_bf16(w_bf16[i]);
        }
        std::vector<float> a(kRank * kIn), b_unit(kOut * kRank), b_eff(kOut * kRank), x(kTok * kIn);
        for (float& v : a) v = nd(rng);
        for (size_t i = 0; i < b_unit.size(); ++i) { b_unit[i] = nd(rng); b_eff[i] = b_unit[i] * 0.5f; }
        for (float& v : x) v = nd(rng);

        // Compute exact unmerged base output y_base = x @ W_base^T
        std::vector<float> y_base(kTok * kOut, 0.0f);
        for (int t = 0; t < kTok; ++t)
            for (int o = 0; o < kOut; ++o)
                for (int k = 0; k < kIn; ++k)
                    y_base[t * kOut + o] += x[t * kIn + k] * w_base_f32[o * kIn + k];

        // Static merge W_merged = bf16(W_base + 0.5 * B_unit @ A) on GPU
        uint16_t* d_w = nullptr;
        float *d_a = nullptr, *d_b_eff = nullptr, *d_b_unit = nullptr, *d_x = nullptr, *d_y = nullptr, *d_mid = nullptr;
        CHECK(cudaSetDevice(0) == cudaSuccess, "set dev 0 for lora test");
        CHECK(cudaMalloc(reinterpret_cast<void**>(&d_w), w_bf16.size() * 2) == cudaSuccess, "malloc d_w");
        CHECK(cudaMalloc(reinterpret_cast<void**>(&d_a), a.size() * 4) == cudaSuccess, "malloc d_a");
        CHECK(cudaMalloc(reinterpret_cast<void**>(&d_b_eff), b_eff.size() * 4) == cudaSuccess, "malloc d_b_eff");
        CHECK(cudaMalloc(reinterpret_cast<void**>(&d_b_unit), b_unit.size() * 4) == cudaSuccess, "malloc d_b_unit");
        CHECK(cudaMalloc(reinterpret_cast<void**>(&d_x), x.size() * 4) == cudaSuccess, "malloc d_x");
        CHECK(cudaMalloc(reinterpret_cast<void**>(&d_y), y_base.size() * 4) == cudaSuccess, "malloc d_y");
        CHECK(cudaMalloc(reinterpret_cast<void**>(&d_mid), kTok * kRank * 4) == cudaSuccess, "malloc d_mid");

        (void) cudaMemcpy(d_w, w_bf16.data(), w_bf16.size() * 2, cudaMemcpyHostToDevice);
        (void) cudaMemcpy(d_a, a.data(), a.size() * 4, cudaMemcpyHostToDevice);
        (void) cudaMemcpy(d_b_eff, b_eff.data(), b_eff.size() * 4, cudaMemcpyHostToDevice);
        (void) cudaMemcpy(d_b_unit, b_unit.data(), b_unit.size() * 4, cudaMemcpyHostToDevice);
        (void) cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice);

        CHECK(strata::agx::cuda::lora_static_merge_bf16_agx(d_w, d_a, d_b_eff, kIn, kOut, kRank, nullptr),
              "lora_static_merge_bf16_agx ok");
        (void) cudaDeviceSynchronize();

        // Compute y_merged = x @ W_merged^T on host, upload to d_y, then apply vision bypass delta (-0.5f)
        std::vector<uint16_t> w_merged_bf16(kOut * kIn);
        (void) cudaMemcpy(w_merged_bf16.data(), d_w, w_merged_bf16.size() * 2, cudaMemcpyDeviceToHost);
        std::vector<float> y_merged(kTok * kOut, 0.0f);
        for (int t = 0; t < kTok; ++t)
            for (int o = 0; o < kOut; ++o)
                for (int k = 0; k < kIn; ++k)
                    y_merged[t * kOut + o] += x[t * kIn + k] * strata::kernels::f32_from_bf16(w_merged_bf16[o * kIn + k]);

        // Verify merged text output differs from base (LoRA really applied)
        const auto kl_merged = strata::agx::compute_logit_kl_fp32(y_base.data(), y_merged.data(), y_base.size());
        CHECK(kl_merged.max_abs_diff > 1e-3, "static-merged text output must reflect LoRA");

        // Now apply vision lora_scale=0.0 bypass: delta = (0.0 - 0.5) = -0.5
        (void) cudaMemcpy(d_y, y_merged.data(), y_merged.size() * 4, cudaMemcpyHostToDevice);
        CHECK(strata::agx::cuda::lora_apply_delta_agx(d_x, d_y, d_a, d_b_unit, d_mid, kTok, kIn, kOut, kRank, -0.5f, nullptr),
              "lora_apply_delta_agx vision bypass ok");
        (void) cudaDeviceSynchronize();

        std::vector<float> y_bypass(kTok * kOut);
        (void) cudaMemcpy(y_bypass.data(), d_y, y_bypass.size() * 4, cudaMemcpyDeviceToHost);
        const auto kl_bypass = strata::agx::compute_logit_kl_fp32(y_base.data(), y_bypass.data(), y_base.size());
        CHECK(kl_bypass.finite && kl_bypass.kl_div < 1e-4 && kl_bypass.cosine_sim > 0.9999,
              "vision lora_scale=0.0 bypass must match no-LoRA base (KL < 1e-4)");
        std::printf("[PASS] LoRA Vision Bypass (scale=0.0 vs no-LoRA base): KL=%.3e (merged_diff=%.4f -> bypass_diff=%.4f, cos=%.6f)\n",
                    kl_bypass.kl_div, kl_merged.max_abs_diff, kl_bypass.max_abs_diff, kl_bypass.cosine_sim);

        (void) cudaFree(d_w); (void) cudaFree(d_a); (void) cudaFree(d_b_eff);
        (void) cudaFree(d_b_unit); (void) cudaFree(d_x); (void) cudaFree(d_y); (void) cudaFree(d_mid);
    }

    // ---- 3. Multi-GPU Pipelined PinnedBounceRing staged D2D parity (GPU0 -> GPU1, 128 KiB + 16 MiB) ----
    if (n_dev >= 2) {
        auto run_bounce_case = [&](size_t n_floats, bool use_async_streams, const char* label) {
            std::vector<float> src_h(n_floats), dst_h(n_floats, 0.0f);
            for (size_t i = 0; i < n_floats; ++i) {
                src_h[i] = static_cast<float>(((i * 37u) % 97u) - 48) * 0.125f;
            }
            float *d0 = nullptr, *d1 = nullptr;
            cudaStream_t s0 = nullptr, s1 = nullptr;
            CHECK(cudaSetDevice(0) == cudaSuccess && cudaMalloc(reinterpret_cast<void**>(&d0), n_floats * 4) == cudaSuccess, "alloc d0");
            CHECK(cudaMemcpy(d0, src_h.data(), n_floats * 4, cudaMemcpyHostToDevice) == cudaSuccess, "h2d d0");
            CHECK(cudaSetDevice(1) == cudaSuccess && cudaMalloc(reinterpret_cast<void**>(&d1), n_floats * 4) == cudaSuccess, "alloc d1");
            if (use_async_streams) {
                CHECK(cudaSetDevice(0) == cudaSuccess && cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking) == cudaSuccess, "s0");
                CHECK(cudaSetDevice(1) == cudaSuccess && cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking) == cudaSuccess, "s1");
            }
            std::string rerr;
            CHECK(strata::agx::global_pinned_bounce_ring().copy_d2d_staged(0, d0, 1, d1, n_floats * 4, s0, s1, rerr),
                  ("PinnedBounceRing copy_d2d_staged failed: " + rerr).c_str());
            if (use_async_streams) {
                CHECK(cudaSetDevice(1) == cudaSuccess && cudaStreamSynchronize(s1) == cudaSuccess, "sync s1");
            }
            CHECK(cudaSetDevice(1) == cudaSuccess && cudaMemcpy(dst_h.data(), d1, n_floats * 4, cudaMemcpyDeviceToHost) == cudaSuccess, "d2h d1");
            const auto c0 = strata::agx::compute_fp32_checksum_host(src_h.data(), n_floats);
            const auto c1 = strata::agx::compute_fp32_checksum_host(dst_h.data(), n_floats);
            CHECK(c0.hash64 == c1.hash64 && std::fabs(c0.sum - c1.sum) == 0.0, "2-GPU PinnedBounceRing D2D bitwise exact");
            std::printf("[PASS] 2-GPU PinnedBounceRing D2D (%s, %.2f MiB, %s): hash=%016llx bitwise exact\n",
                        label, static_cast<double>(n_floats * 4) / (1024.0 * 1024.0),
                        use_async_streams ? "async-pipelined" : "sync",
                        static_cast<unsigned long long>(c1.hash64));
            if (s0) { (void) cudaSetDevice(0); (void) cudaStreamDestroy(s0); }
            if (s1) { (void) cudaSetDevice(1); (void) cudaStreamDestroy(s1); }
            (void) cudaSetDevice(0); (void) cudaFree(d0);
            (void) cudaSetDevice(1); (void) cudaFree(d1);
        };
        run_bounce_case(1u << 15, false, "128KiB");     // 128 KiB single-slice decode size
        run_bounce_case(1u << 22, true,  "16MiB-pipe"); // 16 MiB double-buffered 4 MiB pipelined D2H||H2D.
        strata::agx::global_pinned_bounce_ring().shutdown();
    }

    // ---- 4. Page-aligned + ReadOnly UVA registration (reproduces --ple-io ram unaligned PROT_READ EINVAL fix) ----
#if !defined(_WIN32)
    {
        const size_t map_bytes = 2 * 1024 * 1024;  // 2 MiB
        void* raw_map = mmap(nullptr, map_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        CHECK(raw_map != MAP_FAILED, "mmap rw for ple readonly uva test");
        if (raw_map != MAP_FAILED) {
            std::memset(raw_map, 0x3C, map_bytes);
            CHECK(mprotect(raw_map, map_bytes, PROT_READ) == 0, "mprotect PROT_READ for ple uva test");
            // Intentionally misalign by +96 bytes (matches GGUF data_start + tensor offset).
            const uint8_t* unaligned_ptr = static_cast<const uint8_t*>(raw_map) + 96;
            const uint32_t head_dim = 256;  // 512 B/row BF16
            const uint64_t n_rows = (map_bytes - 4096) / (head_dim * 2);
            setenv("STRATA_PLE_VRAM_PER_GPU_MIB", "16", 1);
            strata::agx::reset_env_for_tests();
            std::string summary, err;
            const bool ok = strata::agx::ple_vram_boot_init_agx(
                {0}, 0, unaligned_ptr, n_rows, head_dim, n_rows / 2, 1024, true, summary, err);
            CHECK(ok, ("ple_vram_boot_init_agx on unaligned PROT_READ mmap failed: " + err).c_str());
            if (ok) {
                std::printf("[PASS] PLE VRAM Boot (unaligned PROT_READ mmap): %s\n", summary.c_str());
            }
            strata::agx::ple_vram_shutdown_agx();
            unsetenv("STRATA_PLE_VRAM_PER_GPU_MIB");
            strata::agx::reset_env_for_tests();
            (void) munmap(raw_map, map_bytes);
        }
    }
#endif

    // ---- 5. In-Graph Pow2-Scaled FP16 Decode Handoff Pack / Unpack / Publish Parity ----
    {
        constexpr int T = 12;
        constexpr int64_t N = 2048;
        constexpr int64_t HC = 4;
        const auto lay = strata::agx::cuda::dec_handoff_layout_pow2_fp16(N, HC);
        CHECK(lay.row_bytes > 0, "dec_handoff_layout_pow2_fp16 valid");
        const int64_t hb_floats = HC * N + N + HC;
        CHECK(static_cast<size_t>(lay.row_bytes) * 2u < static_cast<size_t>(hb_floats) * sizeof(float) + 2048u,
              "pow2-fp16 handoff halves stage transfer bytes");

        std::vector<float> h_R(static_cast<size_t>(T) * HC * N);
        std::vector<float> h_bo(static_cast<size_t>(T) * N);
        std::vector<float> h_inj(static_cast<size_t>(T) * HC);
        const float scales[T] = {0.0f, 1e-30f, 1e-6f, 0.25f, 1.0f, 17.5f, 250.0f, 50000.0f, 1e12f, 1e20f, -3.5f, 42.0f};
        for (int t = 0; t < T; ++t) {
            const float sc = scales[t];
            for (int64_t i = 0; i < HC * N; ++i) {
                h_R[static_cast<size_t>(t) * HC * N + i] = sc * (static_cast<float>((i % 31) - 15) / 15.0f);
            }
            for (int64_t i = 0; i < N; ++i) {
                h_bo[static_cast<size_t>(t) * N + i] = sc * (static_cast<float>((i % 19) - 9) / 9.0f);
            }
            for (int64_t i = 0; i < HC; ++i) {
                h_inj[static_cast<size_t>(t) * HC + i] = 0.1234567f * static_cast<float>(t * HC + i + 1);
            }
        }

        CHECK(cudaSetDevice(0) == cudaSuccess, "set dev 0 for handoff test");
        float *d_R_in = nullptr, *d_bo_in = nullptr, *d_inj_in = nullptr;
        float *d_R_out = nullptr, *d_bo_out = nullptr, *d_inj_out = nullptr;
        void* d_wire = nullptr;
        uint32_t *d_cnt = nullptr, *d_flag = nullptr, *d_drop = nullptr;
        CHECK(cudaMalloc(reinterpret_cast<void**>(&d_R_in), h_R.size() * 4) == cudaSuccess, "alloc d_R_in");
        CHECK(cudaMalloc(reinterpret_cast<void**>(&d_bo_in), h_bo.size() * 4) == cudaSuccess, "alloc d_bo_in");
        CHECK(cudaMalloc(reinterpret_cast<void**>(&d_inj_in), h_inj.size() * 4) == cudaSuccess, "alloc d_inj_in");
        CHECK(cudaMalloc(reinterpret_cast<void**>(&d_R_out), h_R.size() * 4) == cudaSuccess, "alloc d_R_out");
        CHECK(cudaMalloc(reinterpret_cast<void**>(&d_bo_out), h_bo.size() * 4) == cudaSuccess, "alloc d_bo_out");
        CHECK(cudaMalloc(reinterpret_cast<void**>(&d_inj_out), h_inj.size() * 4) == cudaSuccess, "alloc d_inj_out");
        CHECK(cudaMalloc(&d_wire, static_cast<size_t>(T) * static_cast<size_t>(hb_floats) * 4) == cudaSuccess, "alloc d_wire");
        CHECK(cudaMalloc(reinterpret_cast<void**>(&d_cnt), 4) == cudaSuccess, "alloc d_cnt");
        CHECK(cudaMalloc(reinterpret_cast<void**>(&d_flag), 4) == cudaSuccess, "alloc d_flag");
        CHECK(cudaMalloc(reinterpret_cast<void**>(&d_drop), 4) == cudaSuccess, "alloc d_drop");

        (void) cudaMemcpy(d_R_in, h_R.data(), h_R.size() * 4, cudaMemcpyHostToDevice);
        (void) cudaMemcpy(d_bo_in, h_bo.data(), h_bo.size() * 4, cudaMemcpyHostToDevice);
        (void) cudaMemcpy(d_inj_in, h_inj.data(), h_inj.size() * 4, cudaMemcpyHostToDevice);
        (void) cudaMemset(d_cnt, 0, 4);
        (void) cudaMemset(d_flag, 0, 4);
        (void) cudaMemset(d_drop, 0, 4);

        CHECK(strata::agx::cuda::try_handoff_publish_pow2_fp16_agx(
                  d_wire, hb_floats, 0, T, N, HC, d_R_in, d_bo_in, d_inj_in, d_cnt, d_flag, d_drop, nullptr),
              "try_handoff_publish_pow2_fp16_agx ok");
        CHECK(strata::agx::cuda::try_handoff_unpack_pow2_fp16_agx(
                  d_wire, hb_floats, 0, T, N, HC, d_R_out, d_bo_out, d_inj_out, nullptr),
              "try_handoff_unpack_pow2_fp16_agx ok");
        CHECK(cudaDeviceSynchronize() == cudaSuccess, "sync pow2-fp16 handoff");

        uint32_t h_flag = 0;
        std::vector<float> got_R(h_R.size()), got_bo(h_bo.size()), got_inj(h_inj.size());
        (void) cudaMemcpy(&h_flag, d_flag, 4, cudaMemcpyDeviceToHost);
        (void) cudaMemcpy(got_R.data(), d_R_out, got_R.size() * 4, cudaMemcpyDeviceToHost);
        (void) cudaMemcpy(got_bo.data(), d_bo_out, got_bo.size() * 4, cudaMemcpyDeviceToHost);
        (void) cudaMemcpy(got_inj.data(), d_inj_out, got_inj.size() * 4, cudaMemcpyDeviceToHost);

        CHECK(h_flag == 1u, "pow2-fp16 publish sets handoff flag == 1");
        double max_rel = 0.0;
        int nonfinite = 0;
        for (int t = 0; t < T; ++t) {
            const double row_scale = std::max(1e-35, std::fabs(static_cast<double>(scales[t])));
            for (int64_t i = 0; i < HC * N; ++i) {
                const float v = got_R[static_cast<size_t>(t) * HC * N + i];
                const float r = h_R[static_cast<size_t>(t) * HC * N + i];
                if (!std::isfinite(v)) { ++nonfinite; continue; }
                max_rel = std::max(max_rel, std::fabs(static_cast<double>(v) - static_cast<double>(r)) / row_scale);
            }
            for (int64_t i = 0; i < N; ++i) {
                const float v = got_bo[static_cast<size_t>(t) * N + i];
                const float r = h_bo[static_cast<size_t>(t) * N + i];
                if (!std::isfinite(v)) { ++nonfinite; continue; }
                max_rel = std::max(max_rel, std::fabs(static_cast<double>(v) - static_cast<double>(r)) / row_scale);
            }
            for (int64_t i = 0; i < HC; ++i) {
                CHECK(got_inj[static_cast<size_t>(t) * HC + i] == h_inj[static_cast<size_t>(t) * HC + i],
                      "pow2-fp16 preserves inj2 bitwise exact FP32");
            }
        }
        CHECK(nonfinite == 0 && max_rel < 1e-3, "pow2-fp16 handoff finite & max_rel < 1e-3 across 1e-30..1e20");
        std::printf("[PASS] Pow2-FP16 Decode Handoff (T=%d, N=%lld, HC=%lld, %zu B/row vs %lld B FP32): max_rel=%.3e, flag=%u\n",
                    T, static_cast<long long>(N), static_cast<long long>(HC), lay.row_bytes,
                    static_cast<long long>(hb_floats * 4), max_rel, h_flag);

        (void) cudaFree(d_R_in); (void) cudaFree(d_bo_in); (void) cudaFree(d_inj_in);
        (void) cudaFree(d_R_out); (void) cudaFree(d_bo_out); (void) cudaFree(d_inj_out);
        (void) cudaFree(d_wire); (void) cudaFree(d_cnt); (void) cudaFree(d_flag); (void) cudaFree(d_drop);
    }
}

void test_deferred_commit_and_graph_collapse() {
    // 1. Per-stage deferred_commit sizing reclaims ~312 MiB on 4x4090 (40 layers, split 10/20/30)
    const strata::core::ModelGeometry g = strata::core::kCompiledGeometry;
    uint64_t sum_gdn = 0, sum_qsa = 0;
    const int64_t bounds[5] = {0, 10, 20, 30, g.n_layers};
    for (int s = 0; s < 4; ++s) {
        uint64_t ng = 0, nq = 0, nh = 0;
        strata::agx::verifier_dc_stage_counts_agx(g, bounds[s], bounds[s + 1], s == 0, 48, ng, nq, nh);
        CHECK(ng < static_cast<uint64_t>(g.n_gdn_layers()), "stage GDN count strictly smaller than global");
        CHECK(nq < static_cast<uint64_t>(g.n_qsa_layers()), "stage QSA count strictly smaller than global");
        if (s == 0) CHECK(nh > 1, "stage 0 PLE owns dc_hist");
        else CHECK(nh == 1, "non-PLE stage allocates minimal 1-float dc_hist");
        sum_gdn += ng;
        sum_qsa += nq;
    }
    CHECK(sum_gdn == static_cast<uint64_t>(g.n_gdn_layers()), "stage GDN counts partition global GDN layers");
    CHECK(sum_qsa == static_cast<uint64_t>(g.n_qsa_layers()), "stage QSA counts partition global QSA layers");

    // 2. Opt-in Zero-DRAM Split-Head BM=64 Top-64 defaults OFF (returns false cleanly)
    strata::agx::ExtPtr<strata::agx::VerifierExt> null_ext;
    unsetenv("STRATA_SPLIT_HEAD_BM64_TOPK64");
    strata::agx::reset_env_for_tests();
    CHECK(!strata::agx::native_head_try_split_bm64_agx(nullptr, 0, 1, 14, nullptr, nullptr,
                                                       2048, 248320, 124160, 124160, 16,
                                                       nullptr, nullptr, 0, 1, nullptr, nullptr, nullptr, nullptr,
                                                       nullptr, nullptr, nullptr, nullptr),
          "split-head BM=64 Top-64 stays strictly opt-in (default OFF)");

    // 3. GraphCollapse LRU cap & safe bkey hbase collapse
    unsetenv("STRATA_GRAPH_KEY_COLLAPSE");
    unsetenv("STRATA_INDIRECT_KNAPSACK");
    unsetenv("STRATA_BATCH_GRAPH_CAP");
    strata::agx::reset_env_for_tests();
    CHECK(strata::agx::verifier_batch_graph_cap_agx(64) == 64, "default batch graph cap unchanged");

    setenv("STRATA_GRAPH_KEY_COLLAPSE", "1", 1);
    strata::agx::reset_env_for_tests();
    CHECK(strata::agx::verifier_batch_graph_cap_agx(64) == 96, "collapse raises batch graph cap to 96 (VRAM headroom guard)");

    setenv("STRATA_INDIRECT_KNAPSACK", "1", 1);
    strata::agx::reset_env_for_tests();
    CHECK(strata::agx::verifier_batch_graph_cap_agx(64) == 256, "indirect knapsack raises batch graph cap to 256");

    std::vector<int> k_single = {16, 1, 0, 1};       // single-stage non-deferred hbase=16
    strata::agx::verifier_collapse_bkey_agx(null_ext, k_single, 2, false, false, false);
    CHECK(k_single[0] == 0, "single-stage non-deferred collapses hbase -> 0");

    std::vector<int> k_multi = {16, 1, 0, 1};        // multi-stage (has_handoff=true) MUST preserve hbase.
    strata::agx::verifier_collapse_bkey_agx(null_ext, k_multi, 2, true, false, false);
    CHECK(k_multi[0] == 16, "multi-stage preserves hbase for handoff offset correctness");

    std::vector<int> k_def = {16, 1, 0, 1};          // deferred commit MUST preserve hbase.
    strata::agx::verifier_collapse_bkey_agx(null_ext, k_def, 2, false, true, false);
    CHECK(k_def[0] == 16, "deferred commit preserves hbase for dc arena offset correctness");

    setenv("STRATA_BATCH_GRAPH_CAP", "512", 1);
    strata::agx::reset_env_for_tests();
    CHECK(strata::agx::verifier_batch_graph_cap_agx(64) == 512, "explicit STRATA_BATCH_GRAPH_CAP=512 honored");
    unsetenv("STRATA_GRAPH_KEY_COLLAPSE");
    unsetenv("STRATA_INDIRECT_KNAPSACK");
    unsetenv("STRATA_BATCH_GRAPH_CAP");
    strata::agx::reset_env_for_tests();
    std::printf("[PASS] Per-stage deferred_commit sizing (%llu GDN + %llu QSA partitioned), retired top64, & GraphCollapse\n",
                static_cast<unsigned long long>(sum_gdn), static_cast<unsigned long long>(sum_qsa));
}

void test_badmit_binary_ipc_and_2pool_mtp() {
    // 1. Binary framing & CRC32 matching Python zlib.crc32
    CHECK(strata::agx::serve_is_binary_cmd_agx("GENB 128 bin=4"), "GENB recognized");
    CHECK(strata::agx::serve_is_binary_cmd_agx("BGENB 3 64 bin=10"), "BGENB recognized");
    CHECK(strata::agx::serve_is_binary_cmd_agx("BGEND 3 64 pfx=10 pfx_hash=deadbeef bin=2"), "BGEND recognized");
    CHECK(strata::agx::serve_is_binary_cmd_agx("BGBD 0 64 pfx=0 pfx_hash=00000000 bin=8"), "BGBD recognized");
    CHECK(!strata::agx::serve_is_binary_cmd_agx("BGEN 0 64 1,2,3"), "plain BGEN not binary");

    size_t bin_n = 0;
    CHECK(strata::agx::serve_parse_bin_count_agx("BGBD 0 64 pfx=10 pfx_hash=12345678 bin=42", bin_n) && bin_n == 42,
          "parse bin=42");
    CHECK(strata::agx::serve_parse_bin_count_agx("BGENB 1 64 99", bin_n) && bin_n == 99,
          "parse legacy trailing count");

    // Verify CRC32 of [1, 2, 3] little-endian int32 bytes == Python zlib.crc32(array('i',[1,2,3]).tobytes()) == 0xb0e02293
    const int32_t sample_ids[3] = {1, 2, 3};
    const uint32_t crc = strata::agx::serve_crc32_prefix_agx(sample_ids, 3);
    CHECK(crc == 0xb0e02293u, "CRC32 matches Python zlib.crc32 over little-endian int32 tokens");

    strata::agx::BadmitHeader hdr;
    const char* why = nullptr;
    CHECK(strata::agx::serve_parse_badmit_header_agx("BADMIT 4 0 1 2 3", 8, 24, hdr, &why) && hdr.k == 4 && hdr.slots[3] == 3,
          "parse valid BADMIT header");
    CHECK(!strata::agx::serve_parse_badmit_header_agx("BADMIT 2 5 5", 8, 24, hdr, &why), "reject duplicate slot");
    CHECK(!strata::agx::serve_parse_badmit_header_agx("BADMIT 9 0 1 2 3 4 5 6 7 8", 8, 24, hdr, &why), "reject > max_k");

    strata::agx::BgbdParsed bp;
    CHECK(strata::agx::serve_parse_bgbd_line_agx(
              "BGBD 7 256 temperature=0.7 top_p=0.8 hold=128:151668 pfx=1024 pfx_hash=b0e02293 bin=16", bp),
          "parse BGBD options");
    CHECK(bp.slot == 7 && bp.max_new == 256 && bp.pfx == 1024 && bp.has_hash && bp.pfx_hash == 0xb0e02293u &&
          bp.hold_n == 128 && bp.hold_id == 151668 && std::fabs(bp.temperature - 0.7f) < 1e-5f,
          "BGBD fields match");
    CHECK(!strata::agx::serve_badmit_needs_serial_lora_agx(true, 0.5f, true, 0.5f),
          "BADMIT admits default-scale text turns (lora_scale == default_scale)");
    CHECK(strata::agx::serve_badmit_needs_serial_lora_agx(true, 0.0f, true, 0.5f),
          "BADMIT falls back to serial only on non-default lora_scale override (e.g. vision 0.0)");
    CHECK(!strata::agx::serve_badmit_needs_serial_lora_agx(true, 0.0f, false, 1.0f),
          "BADMIT admits when no LoRA is loaded");

    // 2. 2-Pool Group-Dist MTP & WideLaunchBundle + Piped-Spec Cascade (W=16 & W=32)
    strata::agx::GroupDistMtpInputs gdin{};
    gdin.flag_enabled = true;
    gdin.num_stages = 4;
    gdin.batch_size = 24;
    gdin.batch_groups = 4;
    gdin.home_stage = 3;
    gdin.peer_stage = 0;
    gdin.home_dev = 3;
    gdin.peer_dev = 0;
    gdin.draft_vocab_ok = true;
    gdin.peer_has_qsa = true;
    gdin.peer_free_est_bytes = 3000ull << 20;
    const auto plan = strata::agx::plan_group_distributed_mtp(gdin);
    CHECK(plan.active && plan.n_groups == 4 && plan.group_size == 6, "2-pool 4x6 plan active");
    CHECK(plan.device_for_group(0) == 3 && plan.device_for_group(1) == 0 &&
          plan.device_for_group(2) == 3 && plan.device_for_group(3) == 0,
          "even groups -> CUDA3, odd groups -> CUDA0");
    CHECK(plan.remote_device(3) == 0 &&
          strata::agx::GroupMtpStageState::resolve_remote_dev(plan, 3, 3) == 0,
          "standard 2-pool MTP resolves remote_dev=0 when last_dev=3");

    // P0-7: --mtp-first placement (home_dev=0 != last_dev=3, peer_dev=3 == last_dev=3) MUST resolve remote_dev=0.
    auto gdin_first = gdin;
    gdin_first.home_stage = 0;
    gdin_first.peer_stage = 3;
    gdin_first.home_dev = 0;
    gdin_first.peer_dev = 3;
    const auto plan_first = strata::agx::plan_group_distributed_mtp(gdin_first);
    CHECK(plan_first.active && plan_first.device_for_group(0) == 0 && plan_first.device_for_group(1) == 3,
          "--mtp-first 2-pool plan places even groups on CUDA0, odd groups on CUDA3");
    CHECK(plan_first.remote_device(3) == 0 &&
          strata::agx::GroupMtpStageState::resolve_remote_dev(plan_first, 3, 0) == 0,
          "--mtp-first resolves remote_dev=home_dev(0), NOT peer_dev(3)==last_dev");
    strata::agx::GroupDistMtpPlan inactive_plan{};
    CHECK(strata::agx::GroupMtpStageState::resolve_remote_dev(inactive_plan, 3, 0) == 0 &&
          strata::agx::GroupMtpStageState::resolve_remote_dev(inactive_plan, 3, 3) == -1,
          "single-pool resolve_remote_dev handles both --mtp-first (0) and standard (-1)");

    // P0-9: wide_slot_read_cap strictly clamps wide group_cap by pm_drafter_rows()
    CHECK(strata::program::piped_spec::wide_slot_read_cap(16, 8) == 8 &&
          strata::program::piped_spec::wide_slot_read_cap(32, 6) == 6 &&
          strata::program::piped_spec::wide_slot_read_cap(8, 8) == 8,
          "wide_slot_read_cap clamps STRATA_SLOT_READ_WIDE rows <= pm_drafter_rows()");
    // Fail-closed guards: missing draft_vocab or disabled opt-in flag MUST fall back to single-GPU.
    auto gdin_no_vocab = gdin;
    gdin_no_vocab.draft_vocab_ok = false;
    const auto plan_no_vocab = strata::agx::plan_group_distributed_mtp(gdin_no_vocab);
    CHECK(!plan_no_vocab.active && plan_no_vocab.fallback_reason != nullptr,
          "2-pool MTP fails closed when draft_vocab_ok == false");
    auto gdin_off = gdin;
    gdin_off.flag_enabled = false;
    CHECK(!strata::agx::plan_group_distributed_mtp(gdin_off).active,
          "2-pool MTP stays strictly opt-in (default off)");
    unsetenv("STRATA_GROUP_DIST_MTP");
    strata::agx::reset_env_for_tests();
    CHECK(!strata::agx::env().group_dist_mtp, "STRATA_GROUP_DIST_MTP default == false");
    const auto tp_same = strata::agx::plan_group_residual_transfer(3, 3, 12, 32768);
    const auto tp_peer = strata::agx::plan_group_residual_transfer(3, 0, 12, 32768);
    CHECK(tp_same.kind == strata::agx::GroupResidualTransferKind::SameDeviceSingleD2D &&
          tp_peer.kind == strata::agx::GroupResidualTransferKind::AsyncPinnedHostBounce &&
          !tp_peer.assumes_peer_access,
          "X570-safe async host bounce for peer groups");

    strata::agx::MtpWideSlotJob jobs[2]{};
    jobs[0].slot_idx = 0; jobs[0].row_offset = 0; jobs[0].n_rows = 2; jobs[0].keep = 2;
    jobs[1].slot_idx = 1; jobs[1].row_offset = 2; jobs[1].n_rows = 3; jobs[1].keep = 2;
    strata::agx::MtpWideLaunchBundle wb{};
    strata::agx::pack_wide_launch_bundle(wb, 0, 0, jobs, 2, 2);
    CHECK(wb.n_slots == 2 && wb.total_rows == 5 && wb.wf_src_row[4] == 4 && wb.row_slot[2] == 1,
          "MtpWideLaunchBundle packs contiguous group rows");

    namespace ps = strata::program::piped_spec;
    const auto s_low = ps::compute_adaptive_piped_schedule(2, 1, 1, 3, 5, 16, true, true);
    const auto s_mid = ps::compute_adaptive_piped_schedule(6, 2, 1, 3, 5, 16, true, true);
    const auto s_hi  = ps::compute_adaptive_piped_schedule(24, 6, 1, 3, 5, 16, true, true);
    CHECK(s_low.pm_drafts == 3 && s_mid.pm_drafts == 2 && s_hi.pm_drafts == 1,
          "adaptive piped MTP schedule: c<=4->3, c=5..8->2, c>=9->1");

    ps::RaggedSlotInput rin[2]{};
    rin[0].slot_id = 0; rin[0].active = true; rin[0].room = 5; rin[0].mtp_ready = true; rin[0].mtp_n = 1;
    rin[0].sam_hit = true; rin[0].sam_n = 5; rin[0].sam_lcs = 12;
    rin[1].slot_id = 1; rin[1].active = true; rin[1].room = 5; rin[1].mtp_ready = true; rin[1].mtp_n = 1;
    rin[1].sam_hit = false;
    const auto rplan = ps::pack_ragged_piped_group(rin, 2, 1, 5, 16, 6, true);
    CHECK(rplan.slots[0].use_sam && rplan.slots[0].total_rows == 6 &&
          !rplan.slots[1].use_sam && rplan.slots[1].total_rows == 2 && rplan.total_rows == 8,
          "ragged packing widens SAM hit without rectangular-padding non-matching slot");
    std::printf("[PASS] BADMIT/BGBD binary IPC + CRC32 + 2-Pool MTP WideLaunchBundle + Piped-Spec Cascade\n");
}

void test_piped_mtp_wide_and_conc_prefill() {
    // Default OFF: piped_win_lim stays at kVerifyNarrowT (8) even when max_t=16 or 32.
    unsetenv("STRATA_PIPED_MTP_WIDE");
    unsetenv("STRATA_T32_DENSE_EXACT");
    unsetenv("STRATA_PIPED_MTP");
    unsetenv("STRATA_SPEC_ROW_BUDGET");
    unsetenv("STRATA_JETSPEC_BUDGET");
    unsetenv("STRATA_BADMIT_CONC_PREFILL");
    strata::agx::reset_env_for_tests();
    CHECK(strata::agx::piped_mtp_win_lim_agx(8, 16) == 8, "piped_mtp_wide default off -> 8");
    CHECK(strata::agx::piped_mtp_win_lim_agx(8, 32) == 8, "piped_mtp_wide default off (W=32) -> 8");
    CHECK(!strata::agx::conc_prefill_skip_staged_source_agx(true, {0, 1, 2}), "conc_prefill default off -> false");

    // Opt-in ON (=1): raises 8 -> 16 on W=16 AND stays 16 on W=32 when T32/PIPED_MTP>=2/BUDGET>16/JETSPEC off.
    setenv("STRATA_PIPED_MTP_WIDE", "1", 1);
    setenv("STRATA_PIPED_MTP", "1", 1);
    setenv("STRATA_BADMIT_CONC_PREFILL", "1", 1);
    strata::agx::reset_env_for_tests();
    CHECK(strata::agx::piped_mtp_win_lim_agx(8, 16) == 16, "piped_mtp_wide on (W=16) -> 16");
    CHECK(strata::agx::piped_mtp_win_lim_agx(8, 32) == 16, "piped_mtp_wide=1 (W=32, T32=0, PIPED_MTP=1) stays 16");
    CHECK(strata::agx::piped_mtp_win_lim_agx(8, 8) == 8, "piped_mtp_wide on (W=8) -> 8");

    // Unlocks 32 when paired with STRATA_T32_DENSE_EXACT=1, STRATA_PIPED_MTP=2, STRATA_JETSPEC_BUDGET=1, or explicit =32.
    setenv("STRATA_T32_DENSE_EXACT", "1", 1);
    strata::agx::reset_env_for_tests();
    CHECK(strata::agx::piped_mtp_win_lim_agx(8, 32) == 32, "piped_mtp_wide=1 + T32=1 -> 32");
    unsetenv("STRATA_T32_DENSE_EXACT");
    setenv("STRATA_PIPED_MTP", "2", 1);
    strata::agx::reset_env_for_tests();
    CHECK(strata::agx::piped_mtp_win_lim_agx(8, 32) == 32, "piped_mtp_wide=1 + PIPED_MTP=2 -> 32");
    setenv("STRATA_PIPED_MTP", "1", 1);
    setenv("STRATA_JETSPEC_BUDGET", "1", 1);
    strata::agx::reset_env_for_tests();
    CHECK(strata::agx::piped_mtp_win_lim_agx(8, 32) == 32, "piped_mtp_wide=1 + JETSPEC=1 -> 32");
    unsetenv("STRATA_JETSPEC_BUDGET");
    setenv("STRATA_PIPED_MTP_WIDE", "32", 1);
    strata::agx::reset_env_for_tests();
    CHECK(strata::agx::piped_mtp_win_lim_agx(8, 32) == 32, "piped_mtp_wide=32 -> 32");
    setenv("STRATA_PIPED_MTP_WIDE", "24", 1);
    strata::agx::reset_env_for_tests();
    CHECK(strata::agx::piped_mtp_win_lim_agx(8, 32) == 24, "piped_mtp_wide=24 -> 24");

    // Calibrated MoE pm_drafts WT=32 cliff immunity: stays k=1 when !mtp_chain_wide || !t32_dense_exact_on, promotes to k=2 when both on.
    namespace ps = strata::program::piped_spec;
    CHECK(ps::compute_calibrated_moe_pm_drafts(12, 6, 2, 1, 3, 32, 0.72, nullptr, false, true) == 1,
          "g_act=6 stays k=1 when mtp_chain_wide=false");
    CHECK(ps::compute_calibrated_moe_pm_drafts(12, 6, 2, 1, 3, 32, 0.72, nullptr, true, false) == 1,
          "g_act=6 stays k=1 when t32_dense_exact_on=false");
    CHECK(ps::compute_calibrated_moe_pm_drafts(12, 6, 2, 1, 3, 32, 0.72, nullptr, true, true) == 2,
          "g_act=6 promotes to k=2 when both mtp_chain_wide and t32_dense_exact_on are true");

    // STRATA_PIPED_MTP_ADAPTIVE_EMA opt-in + high-concurrency T<=16 knee immunity vs C1..C4 WT=32 unlock.
    unsetenv("STRATA_PIPED_MTP_ADAPTIVE_EMA");
    strata::agx::reset_env_for_tests();
    CHECK(!strata::agx::env().piped_mtp_adaptive_ema, "STRATA_PIPED_MTP_ADAPTIVE_EMA defaults OFF");
    ps::AdaptiveDepthEmaState ema_st{};
    CHECK(ps::compute_adaptive_piped_schedule_ema(12, 6, 2, 1, 3, 5, 32, true, false, &ema_st, true, true, false).pm_drafts == 1,
          "ema_adaptive_on=false keeps c_active=12 at pm_drafts=1");
    CHECK(ps::compute_adaptive_piped_schedule_ema(24, 6, 4, 1, 3, 5, 32, true, false, &ema_st, true, true, false).pm_drafts == 1,
          "ema_adaptive_on=false keeps c_active=24 at pm_drafts=1");
    ema_st.reset();
    CHECK(ps::compute_adaptive_piped_schedule_ema(12, 6, 2, 1, 3, 5, 32, true, false, &ema_st, true, true, true).pm_drafts == 1,
          "ema_adaptive_on=true caps c_active=12 base_pm=1 inside T<=16 (pm_drafts=1)");
    ema_st.reset();
    CHECK(ps::compute_adaptive_piped_schedule_ema(24, 6, 4, 1, 3, 5, 32, true, false, &ema_st, true, true, true).pm_drafts == 1,
          "ema_adaptive_on=true caps c_active=24 base_pm=1 inside T<=16 (pm_drafts=1)");
    ema_st.reset();
    const int c1_d = ps::compute_adaptive_piped_schedule_ema(1, 1, 1, 1, 5, 5, 32, true, false, &ema_st, true, true, true).pm_drafts;
    ema_st.reset();
    const int c4_d = ps::compute_adaptive_piped_schedule_ema(4, 1, 4, 1, 5, 5, 32, true, false, &ema_st, true, true, true).pm_drafts;
    CHECK(c1_d >= 3 && c1_d <= 5 && c4_d >= 3 && c4_d <= 5,
          "C1..C4 preserves WT=32 adaptive drafts 3..5");

    CHECK(strata::agx::conc_prefill_skip_staged_source_agx(true, {0, 1, 2}), "conc_prefill all resident + no borrow -> true");
    CHECK(!strata::agx::conc_prefill_skip_staged_source_agx(false, {0, 1, 2}), "conc_prefill with borrow -> false");
    CHECK(!strata::agx::conc_prefill_skip_staged_source_agx(true, {0, -1, 2}), "conc_prefill partial resident -> false");
    CHECK(!strata::agx::conc_prefill_skip_staged_source_agx(true, {}), "conc_prefill empty host_res -> false");
    unsetenv("STRATA_PIPED_MTP_WIDE");
    unsetenv("STRATA_T32_DENSE_EXACT");
    unsetenv("STRATA_PIPED_MTP");
    unsetenv("STRATA_SPEC_ROW_BUDGET");
    unsetenv("STRATA_JETSPEC_BUDGET");
    unsetenv("STRATA_BADMIT_CONC_PREFILL");
    strata::agx::reset_env_for_tests();
    std::printf("[PASS] STRATA_PIPED_MTP_WIDE (WT=32-safe 1->16 / wide->32) & STRATA_BADMIT_CONC_PREFILL gates\n");
}

void test_decode_wt32_knee_and_bm64() {
    namespace ps = strata::program::piped_spec;

    // 1. Bole/TreeWY Knee-Law Ragged Batch Budget (STRATA_SPEC_ROW_BUDGET)
    CHECK(ps::compute_knee_group_row_budget(0, 4, 6, 32) == 32, "budget=0 keeps group_cap untouched");
    CHECK(ps::compute_knee_group_row_budget(96, 4, 6, 32) == 24, "Ada 96-row knee across 4 groups -> 24 rows/group");
    CHECK(ps::compute_knee_group_row_budget(72, 4, 6, 32) == 18, "Ada 72-row knee across 4 groups -> 18 rows/group");
    CHECK(ps::compute_knee_group_row_budget(48, 2, 6, 32) == 24, "Ampere 48-row knee across 2 groups -> 24 rows/group");
    CHECK(ps::compute_knee_group_row_budget(160, 4, 6, 32) == 32, "budget > active_groups*cap clamps to cap");
    CHECK(ps::compute_knee_group_row_budget(16, 4, 6, 32) == 6, "budget never starves active base tokens (floor = g_active)");

    // 2. WT=32 pm_drafts=2 preservation at c_active=24 (6 slots/group x 3 = 18 rows/group <= 32)
    const auto s_wt32 = ps::compute_adaptive_piped_schedule(24, 6, 2, 3, 5, 32, true, false);
    CHECK(s_wt32.pm_drafts == 2 && s_wt32.max_slot_rows == 3,
          "WT=32 preserves base_pm_drafts=2 at 24 slots (6x3=18 rows/group)");
    const auto s_wt32_sam = ps::compute_adaptive_piped_schedule(24, 6, 2, 3, 5, 32, true, true);
    CHECK(s_wt32_sam.pm_drafts == 2 && s_wt32_sam.sam_k_suf == 3 && s_wt32_sam.max_slot_rows == 4,
          "WT=32 preserves pm_drafts=2 + SAM suffix=3 (max_slot_rows=4)");
    const auto s_wt16 = ps::compute_adaptive_piped_schedule(24, 6, 2, 3, 5, 16, true, false);
    CHECK(s_wt16.pm_drafts == 1 && s_wt16.max_slot_rows == 2,
          "WT=16 clamps base_pm_drafts=2 -> 1 at 6 slots/group (cap/6 - 1 = 1)");

    // 3. WT=32 wide rows_ok attention limit (opt-in: default OFF -> 16, WIDE=1 stays 16 without T32/wide cap, WIDE=1+T32/BUDGET -> 32)
    unsetenv("STRATA_SPEC_ROW_BUDGET");
    unsetenv("STRATA_PIPED_MTP_WIDE");
    unsetenv("STRATA_T32_DENSE_EXACT");
    unsetenv("STRATA_PIPED_MTP");
    unsetenv("STRATA_JETSPEC_BUDGET");
    strata::agx::reset_env_for_tests();
    CHECK(strata::agx::verifier_wide_attn_rows_limit_agx(16, 32) == 16, "default OFF keeps rows_ok limit at 16");
    setenv("STRATA_PIPED_MTP_WIDE", "1", 1);
    setenv("STRATA_PIPED_MTP", "1", 1);
    strata::agx::reset_env_for_tests();
    CHECK(strata::agx::verifier_wide_attn_rows_limit_agx(16, 32) == 16, "WIDE=1 without T32 keeps rows_ok limit at 16 on WT=32");
    setenv("STRATA_T32_DENSE_EXACT", "1", 1);
    strata::agx::reset_env_for_tests();
    CHECK(strata::agx::verifier_wide_attn_rows_limit_agx(16, 32) == 32, "WIDE=1 + T32=1 raises rows_ok limit to 32");
    unsetenv("STRATA_T32_DENSE_EXACT");
    setenv("STRATA_PIPED_MTP_WIDE", "24", 1);
    strata::agx::reset_env_for_tests();
    CHECK(strata::agx::verifier_wide_attn_rows_limit_agx(16, 32) == 24, "WIDE=24 sets rows_ok limit to 24");
    unsetenv("STRATA_PIPED_MTP_WIDE");
    unsetenv("STRATA_PIPED_MTP");
    setenv("STRATA_SPEC_ROW_BUDGET", "96", 1);
    strata::agx::reset_env_for_tests();
    CHECK(strata::agx::verifier_wide_attn_rows_limit_agx(16, 32) == 32, "WT=32 + opt-in raises rows_ok limit to 32");
    CHECK(strata::agx::verifier_wide_attn_rows_limit_agx(16, 16) == 16, "WT=16 keeps rows_ok limit at 16");
    unsetenv("STRATA_SPEC_ROW_BUDGET");
    strata::agx::reset_env_for_tests();

    // 4. Split-head BM=64 penalty row packing (dedup, count accumulation, OOB skip, neutral no-op)
    strata::agx::cuda::Topk64PenaltyRow prow{};
    const int32_t hist[6] = {10, 20, 10, -1, 300000, 10};
    CHECK(!strata::agx::cuda::pack_topk64_penalty_row(hist, 6, 64, 1.0f, 0.0f, 0.0f, 248320, prow),
          "neutral penalties stay inactive");
    CHECK(strata::agx::cuda::pack_topk64_penalty_row(hist, 6, 64, 1.15f, 0.2f, 0.5f, 248320, prow),
          "active penalties pack cleanly");
    CHECK(prow.n_entries == 2 && prow.tok_id[0] == 10 && prow.count[0] == 3 &&
          prow.tok_id[1] == 20 && prow.count[1] == 1,
          "penalty packer deduplicates, counts, and filters invalid vocab IDs");

    // 5. All decode levers strictly opt-in (default=0) + Ampere PLE fast-path off
    unsetenv("STRATA_SPEC_ROW_BUDGET");
    unsetenv("STRATA_DEC_SHORT_BATCH_MMA");
    unsetenv("STRATA_DEC_SHORT_BATCH_MMA_EXT");
    unsetenv("STRATA_DEC_SHORT_BATCH_MMA_MIN");
    unsetenv("STRATA_SPLIT_HEAD_BM64_TOPK64");
    unsetenv("STRATA_QSA_SMEM_CARVEOUT");
    unsetenv("STRATA_QWEN4_PLE_POSTOPS_FAST");
    strata::agx::reset_env_for_tests();
    const auto& e0 = strata::agx::env();
    CHECK(e0.spec_row_budget == 0 && !e0.dec_short_batch_mma && !e0.dec_short_batch_mma_ext &&
          e0.dec_short_batch_mma_min == 2 && !e0.split_head_bm64_topk64 &&
          !e0.qsa_smem_carveout && !e0.ple_postops_fast,
          "all decode opt-in levers default OFF (byte-identical to upstream)");

    // 5b. Short-Batch MMA 40/40 flag gating (master=1 enables ext; ext=0 isolates 35/40; master=0 kill-switch wins)
    setenv("STRATA_DEC_SHORT_BATCH_MMA", "1", 1);
    unsetenv("STRATA_DEC_SHORT_BATCH_MMA_EXT");
    strata::agx::reset_env_for_tests();
    CHECK(strata::agx::env().dec_short_batch_mma && strata::agx::env().dec_short_batch_mma_ext,
          "STRATA_DEC_SHORT_BATCH_MMA=1 enables 40/40 Q4_K_S + IQ3_S/IQ3_XXS by default");

    setenv("STRATA_DEC_SHORT_BATCH_MMA_EXT", "0", 1);
    strata::agx::reset_env_for_tests();
    CHECK(strata::agx::env().dec_short_batch_mma && !strata::agx::env().dec_short_batch_mma_ext,
          "STRATA_DEC_SHORT_BATCH_MMA_EXT=0 isolates base IQ4_XS/Q4_K (35/40) for A/B");

    unsetenv("STRATA_DEC_SHORT_BATCH_MMA");
    setenv("STRATA_DEC_SHORT_BATCH_MMA_EXT", "1", 1);
    strata::agx::reset_env_for_tests();
    CHECK(strata::agx::env().dec_short_batch_mma && strata::agx::env().dec_short_batch_mma_ext,
          "STRATA_DEC_SHORT_BATCH_MMA_EXT=1 enables 40/40 standalone");

    setenv("STRATA_DEC_SHORT_BATCH_MMA", "0", 1);
    strata::agx::reset_env_for_tests();
    CHECK(!strata::agx::env().dec_short_batch_mma && !strata::agx::env().dec_short_batch_mma_ext,
          "explicit STRATA_DEC_SHORT_BATCH_MMA=0 kill-switch overrides _EXT=1");
    unsetenv("STRATA_DEC_SHORT_BATCH_MMA");
    unsetenv("STRATA_DEC_SHORT_BATCH_MMA_EXT");
    strata::agx::reset_env_for_tests();

    // 5c. 40/40 Q4_K_S + IQ3_S/IQ3_XXS type coverage and cold-DP4A safety contract
    CHECK(strata::agx::cuda::moe_decode_short_mma_type_supported(10, true) &&   // Q2_K (L00)
          strata::agx::cuda::moe_decode_short_mma_type_supported(11, true) &&   // Q3_K (L01/02/12/13)
          strata::agx::cuda::moe_decode_short_mma_type_supported(12, false) &&  // Q4_K (base)
          strata::agx::cuda::moe_decode_short_mma_type_supported(23, false) &&  // IQ4_XS (base)
          strata::agx::cuda::moe_decode_short_mma_type_supported(18, true) &&   // IQ3_XXS
          strata::agx::cuda::moe_decode_short_mma_type_supported(21, true) &&   // IQ3_S
          !strata::agx::cuda::moe_decode_short_mma_type_supported(10, false) &&
          !strata::agx::cuda::moe_decode_short_mma_type_supported(11, false) &&
          !strata::agx::cuda::moe_decode_short_mma_type_supported(18, false) &&
          !strata::agx::cuda::moe_decode_short_mma_type_supported(21, false),
          "40/40 Q4_K_S + IQ3_S/IQ3_XXS type support and ext gating match spec");
    CHECK(strata::agx::cuda::moe_decode_short_mma_cold_dp4a_supported(10) &&
          strata::agx::cuda::moe_decode_short_mma_cold_dp4a_supported(11) &&
          strata::agx::cuda::moe_decode_short_mma_cold_dp4a_supported(12) &&
          strata::agx::cuda::moe_decode_short_mma_cold_dp4a_supported(23) &&
          !strata::agx::cuda::moe_decode_short_mma_cold_dp4a_supported(18) &&
          !strata::agx::cuda::moe_decode_short_mma_cold_dp4a_supported(21),
          "IQ3_S/IQ3_XXS require All-TC degradation so iq_kernels.cu never drops cold experts");

    setenv("STRATA_PLE_POSTOPS_FAST", "1", 1);
    setenv("STRATA_QWEN4_PLE_POSTOPS_FAST", "0", 1);
    strata::agx::reset_env_for_tests();
    CHECK(!strata::agx::env().ple_postops_fast,
          "explicit STRATA_QWEN4_PLE_POSTOPS_FAST=0 overrides STRATA_PLE_POSTOPS_FAST=1 on Ampere");
    unsetenv("STRATA_PLE_POSTOPS_FAST");
    unsetenv("STRATA_QWEN4_PLE_POSTOPS_FAST");
    strata::agx::reset_env_for_tests();

    // 6. 2-GPU Ampere --layer-split 19 vs 20 vs 21 boundary validation
    std::vector<strata::agx::StageSplitBoundary> b19, b20, b21;
    std::string err;
    CHECK(strata::agx::validate_stage_boundaries(40, {19}, {0, 1}, b19, err) &&
          b19[0].le == 19 && b19[1].lb == 19, "--layer-split 19 valid (4 QSA / 6 QSA)");
    CHECK(strata::agx::validate_stage_boundaries(40, {20}, {0, 1}, b20, err) &&
          b20[0].le == 20 && b20[1].lb == 20, "--layer-split 20 valid (5 QSA / 5 QSA)");
    CHECK(strata::agx::validate_stage_boundaries(40, {21}, {0, 1}, b21, err) &&
          b21[0].le == 21 && b21[1].lb == 21, "--layer-split 21 valid (5 QSA+16 GDN / 5 QSA+14 GDN+Head)");

    std::printf("[PASS] test_decode_wt32_knee_and_bm64 (WT=32 knee, BM=64 penalty, opt-in defaults, split 19/20/21)\n");
}

void test_group_mtp_xdev_non_p2p_2gpu() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 2) {
        std::printf("[SKIP] 2-GPU non-P2P GroupMtpStageState bounce test (only %d GPU)\n", ndev);
        return;
    }
    const int last_dev = 1;
    const int peer_dev = 0;
    int can_peer_01 = 0, can_peer_10 = 0;
    (void) cudaDeviceCanAccessPeer(&can_peer_01, peer_dev, last_dev);
    (void) cudaDeviceCanAccessPeer(&can_peer_10, last_dev, peer_dev);

    // 1. Verify GroupMtpStageState async pinned host-bounce (copy_group_residuals) +
    //    sync bounce (stage_rows_for_device) across non-P2P GPU1 -> GPU0 with non-blocking stream.
    const int n_groups = 2;
    const int max_rows = 4;
    const int n_slots = 4;
    const size_t row_floats = 1024;
    const size_t row_bytes = row_floats * sizeof(float);

    strata::agx::GroupDistMtpPlan plan{};
    plan.active = true;
    plan.home_stage = 1;
    plan.peer_stage = 0;
    plan.home_dev = last_dev;
    plan.peer_dev = peer_dev;
    plan.n_groups = n_groups;
    plan.group_size = 2;

    strata::agx::GroupMtpStageState st;
    std::string err;
    CHECK(st.init(n_groups, max_rows, n_slots, last_dev, plan, row_bytes, /*want_wide=*/false, err),
          "GroupMtpStageState 2-GPU init succeeded");
    CHECK(st.active(), "GroupMtpStageState active");

    std::vector<float> h_src(static_cast<size_t>(max_rows) * row_floats);
    for (size_t i = 0; i < h_src.size(); ++i) {
        h_src[i] = static_cast<float>((i * 1315423911u) & 0xFFFFu) * 0.000125f - 4.0f;
    }

    float* d_src_last = nullptr;
    cudaStream_t last_nb = nullptr;
    {
        const strata::core::OnDevice on_last(last_dev);
        CHECK(cudaMalloc(&d_src_last, h_src.size() * sizeof(float)) == cudaSuccess, "alloc d_src_last on GPU1");
        CHECK(cudaStreamCreateWithFlags(&last_nb, cudaStreamNonBlocking) == cudaSuccess, "create non-blocking stream on GPU1");
        CHECK(cudaMemcpyAsync(d_src_last, h_src.data(), h_src.size() * sizeof(float),
                              cudaMemcpyHostToDevice, last_nb) == cudaSuccess, "stage h_src onto GPU1");
    }

    // Odd group (gi=1) targets peer_dev (GPU0) -> async pinned host-bounce path
    CHECK(st.copy_group_residuals(1, peer_dev, d_src_last, max_rows, static_cast<void*>(last_nb), err),
          "copy_group_residuals GPU1 -> GPU0 async host-bounce");
    {
        const strata::core::OnDevice on_peer(peer_dev);
        cudaEvent_t ev = static_cast<cudaEvent_t>(st.group_event(1));
        CHECK(ev != nullptr && cudaEventSynchronize(ev) == cudaSuccess, "sync GPU0 peer ev_copied");
        std::vector<float> h_got(h_src.size(), 0.0f);
        CHECK(cudaMemcpy(h_got.data(), st.group_R(1), h_got.size() * sizeof(float),
                         cudaMemcpyDeviceToHost) == cudaSuccess, "read back GPU0 grp_R[1]");
        bool exact = (std::memcmp(h_got.data(), h_src.data(), h_src.size() * sizeof(float)) == 0);
        CHECK(exact, "async pinned host-bounce GPU1 -> GPU0 bitwise exact");
    }

    // Synchronous cross-device staging (used by draft_first & BADMIT on_multi_chunk)
    const float* staged = st.stage_rows_for_device(peer_dev, last_dev, d_src_last, 2, err);
    CHECK(staged != nullptr, "stage_rows_for_device GPU1 -> GPU0 succeeded");
    if (staged != nullptr) {
        const strata::core::OnDevice on_peer(peer_dev);
        std::vector<float> h_s(2 * row_floats, 0.0f);
        CHECK(cudaMemcpy(h_s.data(), staged, h_s.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
              "read back sync-staged rows on GPU0");
        CHECK(std::memcmp(h_s.data(), h_src.data(), h_s.size() * sizeof(float)) == 0,
              "stage_rows_for_device GPU1 -> GPU0 bitwise exact");
    }

    // 2. Verify UVA cross-device cudaMemcpy(dst_gpu0, src_gpu1, ..., cudaMemcpyDeviceToDevice)
    //    used by MtpDrafter::bind() when gathering dhead_ rows from head_dev -> peer_dev.
    {
        const strata::core::OnDevice on_peer(peer_dev);
        float* d_dhead_peer = nullptr;
        CHECK(cudaMalloc(&d_dhead_peer, row_bytes) == cudaSuccess, "alloc d_dhead_peer on GPU0");
        CHECK(cudaMemcpy(d_dhead_peer, d_src_last, row_bytes, cudaMemcpyDeviceToDevice) == cudaSuccess,
              "UVA cudaMemcpyDeviceToDevice GPU1 -> GPU0 (MtpDrafter::bind dhead_ copy)");
        std::vector<float> h_dh(row_floats, 0.0f);
        CHECK(cudaMemcpy(h_dh.data(), d_dhead_peer, row_bytes, cudaMemcpyDeviceToHost) == cudaSuccess,
              "read back d_dhead_peer on GPU0");
        CHECK(std::memcmp(h_dh.data(), h_src.data(), row_bytes) == 0,
              "UVA dhead_ cross-device copy bitwise exact");
        (void) cudaFree(d_dhead_peer);
    }

    // Anti-Xid teardown
    st.destroy();
    {
        const strata::core::OnDevice on_last(last_dev);
        (void) cudaStreamSynchronize(last_nb);
        (void) cudaStreamDestroy(last_nb);
        (void) cudaFree(d_src_last);
        CHECK(cudaDeviceSynchronize() == cudaSuccess, "GPU1 clean sync");
    }
    {
        const strata::core::OnDevice on_peer(peer_dev);
        CHECK(cudaDeviceSynchronize() == cudaSuccess, "GPU0 clean sync");
    }
    std::printf("[PASS] 2-GPU GroupMtpStageState non-P2P bounce + UVA dhead_ copy (canAccessPeer=%d/%d, bitwise exact)\n",
                can_peer_01, can_peer_10);
}

void test_p2p_hop_mask_and_bounce_ring_policy() {
    // 1. Default unset STRATA_P2P_HOP_MASK stays upstream-safe.
    unsetenv("STRATA_P2P_HOP_MASK");
    unsetenv("STRATA_PEER_NO_P2P");
    unsetenv("STRATA_PARTIAL_P2P");
    strata::agx::reset_env_for_tests();
    bool explicit_mask = true;
    CHECK(!strata::agx::env().p2p_hop_mask_set && strata::agx::env().p2p_hop_mask == 0u,
          "STRATA_P2P_HOP_MASK unset by default");
    CHECK(!strata::agx::p2p_hop_policy_allows(0, false, &explicit_mask) && !explicit_mask,
          "unset mask with legacy=false blocks P2P");
    CHECK(strata::agx::p2p_hop_policy_allows(0, true, &explicit_mask) && !explicit_mask,
          "unset mask honors legacy=true");

    // 2. Explicit STRATA_P2P_HOP_MASK=0x0 forces ALL hops off (even when legacy=true).
    setenv("STRATA_P2P_HOP_MASK", "0x0", 1);
    strata::agx::reset_env_for_tests();
    CHECK(strata::agx::env().p2p_hop_mask_set && strata::agx::env().p2p_hop_mask == 0u, "mask 0x0 parsed");
    for (int h = 0; h < 4; ++h) {
        CHECK(!strata::agx::p2p_hop_policy_allows(h, true, &explicit_mask) && explicit_mask,
              "mask=0x0 forces hop to host-bounce");
    }

    // 3. CPU-only 2-hop mask 0x3 enables hops 0->1 & 1->2 while keeping X570 hops 2->3 & GroupMtp off.
    setenv("STRATA_P2P_HOP_MASK", "0x3", 1);
    strata::agx::reset_env_for_tests();
    CHECK(strata::agx::p2p_hop_policy_allows(strata::agx::kP2pHopStage01, false, &explicit_mask) && explicit_mask,
          "mask=0x3 enables hop 0 (0->1)");
    CHECK(strata::agx::p2p_hop_policy_allows(strata::agx::kP2pHopStage12, false, &explicit_mask) && explicit_mask,
          "mask=0x3 enables hop 1 (1->2)");
    CHECK(!strata::agx::p2p_hop_policy_allows(strata::agx::kP2pHopStage23, true, &explicit_mask),
          "mask=0x3 blocks hop 2 (2->3 across X570)");
    CHECK(!strata::agx::p2p_hop_policy_allows(strata::agx::kP2pHopGroupMtp, true, &explicit_mask),
          "mask=0x3 blocks hop 3 (GroupMtp 3<->0 across X570)");

    // 4. Full mask 0xF enables all 4 hops; STRATA_PEER_NO_P2P=1 still overrides fail-closed.
    setenv("STRATA_P2P_HOP_MASK", "0xF", 1);
    strata::agx::reset_env_for_tests();
    for (int h = 0; h < 4; ++h) {
        CHECK(strata::agx::p2p_hop_policy_allows(h, false, &explicit_mask) && explicit_mask,
              "mask=0xF enables all 4 hops");
    }
    setenv("STRATA_PEER_NO_P2P", "1", 1);
    CHECK(!strata::agx::p2p_hop_policy_allows(0, true, &explicit_mask),
          "STRATA_PEER_NO_P2P=1 overrides STRATA_P2P_HOP_MASK fail-closed");

    // 5. StageHopRegistry maps 4-stage pipeline cleanly (including PLE interior CPU pairs vs X570 GPU3).
    auto& reg = strata::agx::global_stage_hop_registry();
    reg.reset();
    reg.register_stage(0, 0);
    reg.register_stage(10, 1);
    reg.register_stage(20, 2);
    reg.register_stage(32, 3);
    CHECK(reg.hop_for_pair(0, 1) == 0 && reg.hop_for_pair(1, 2) == 1 &&
          reg.hop_for_pair(2, 3) == 2 && reg.hop_for_pair(3, 0) == 3,
          "StageHopRegistry maps all 4 hops accurately");
    CHECK(reg.pair_allowed_by_mask(0, 1, 0x3u) && reg.pair_allowed_by_mask(0, 2, 0x3u) &&
          !reg.pair_allowed_by_mask(0, 3, 0x3u) && !reg.pair_allowed_by_mask(2, 3, 0x3u),
          "mask=0x3 allows CPU-direct {0,1,2} and blocks chipset GPU3");
    CHECK(reg.pair_allowed_by_mask(0, 3, 0xFu) && reg.pair_allowed_by_mask(2, 3, 0x7u) &&
          !reg.pair_allowed_by_mask(0, 3, 0x7u),
          "mask=0x7 vs 0xF distinguishes Stage 2->3 from GroupMtp 3<->0");
    // P1-4: unregistered device MUST fail CLOSED even when bit 0 or all bits are set.
    CHECK(!reg.pair_allowed_by_mask(0, 9, 0x3u) && !reg.pair_allowed_by_mask(9, 10, 0xFu),
          "StageHopRegistry fails closed on unregistered device");
    reg.reset();
    CHECK(!reg.pair_allowed_by_mask(0, 1, 0xFu),
          "empty StageHopRegistry fails closed on any device pair");

    // 6. GroupResidualTransferPlan DirectPeerD2D vs AsyncPinnedHostBounce
    const auto tp_bounce = strata::agx::plan_group_residual_transfer(3, 0, 12, 32768, false);
    const auto tp_p2p    = strata::agx::plan_group_residual_transfer(3, 0, 12, 32768, true);
    CHECK(tp_bounce.kind == strata::agx::GroupResidualTransferKind::AsyncPinnedHostBounce &&
          !tp_bounce.assumes_peer_access && tp_bounce.d2h_copies == 1 && tp_bounce.h2d_copies == 1,
          "GroupMtp cross-dev defaults to async pinned host-bounce");
    CHECK(tp_p2p.kind == strata::agx::GroupResidualTransferKind::DirectPeerD2D &&
          tp_p2p.assumes_peer_access && tp_p2p.d2h_copies == 0 && tp_p2p.h2d_copies == 0,
          "GroupMtp direct BAR1-P2P plan avoids host copies when bit 3 enabled");

    // 7. PinnedBounceRing slice policy (unthrottled 4 MiB double-buffered pipelining by default)
    strata::agx::PinnedBounceRingConfig bcfg{};
    CHECK(bcfg.chipset_gpu_mask == 0u, "PinnedBounceRing defaults to unthrottled (no false GPU0 serialization on 2x3090)");
    CHECK(strata::agx::bounce_ring_select_slice_bytes(128u << 10, bcfg, false) == (128u << 10),
          "128 KiB uses single-slice transfer");
    CHECK(strata::agx::bounce_ring_select_slice_bytes(32u << 20, bcfg, false) == (4u << 20),
          "32 MiB selects 4 MiB double-buffered D2H||H2D pipeline slices");
    CHECK(strata::agx::bounce_ring_select_slice_bytes(32u << 20, bcfg, true) == (8u << 20),
          "chipset-paced mode enforces <= 8 MiB slices");

    unsetenv("STRATA_P2P_HOP_MASK");
    unsetenv("STRATA_PEER_NO_P2P");
    strata::agx::reset_env_for_tests();
    std::printf("[PASS] STRATA_P2P_HOP_MASK (0x0/0x3/0x7/0xF + StageHopRegistry + GroupMtp P2P) & PinnedBounceRing policy\n");
}

void test_dynamic_chunk_and_epoch() {
    strata::agx::ExtPtr<strata::agx::PrefillExt> null_ext;
    // Always returns exact min(base, n - c0) on downstream stages and single-GPU runs.
    CHECK(strata::agx::prefill_dynamic_chunk_t_agx(null_ext, 131072, 0, 131072, 2048, 4, true, 512) == 2048,
          "downstream stage must keep exact base_chunk");
    CHECK(strata::agx::prefill_dynamic_chunk_t_agx(null_ext, 131072, 0, 131072, 2048, 1, false, 512) == 2048,
          "single-GPU run must keep exact base_chunk");
    CHECK(strata::agx::prefill_dynamic_chunk_t_agx(null_ext, 0, 0, 777, 2048, 4, false, 512) == 777,
          "short tail capped at n - c0");

    if (strata::agx::prefill_env().pp4_dynamic_shrink) {
        // Determinism + monotonic shrinking across 0K -> 131K -> 262K while preserving >= min_floor & 64-alignment.
        const int64_t t0 = strata::agx::prefill_dynamic_chunk_t_agx(null_ext, 0, 0, 262144, 2048, 4, false, 1024);
        const int64_t t131 = strata::agx::prefill_dynamic_chunk_t_agx(null_ext, 0, 131072, 262144, 2048, 4, false, 1024);
        const int64_t t131_b = strata::agx::prefill_dynamic_chunk_t_agx(null_ext, 131072, 0, 131072, 2048, 4, false, 1024);
        const int64_t t262 = strata::agx::prefill_dynamic_chunk_t_agx(null_ext, 0, 262144, 300000, 2048, 4, false, 1024);
        CHECK(t0 == 2048, "dynamic chunk at pos=0 stays full base_chunk");
        CHECK(t131 == t131_b, "dynamic chunk is a pure function of pos0 + c0 (PLE lookahead determinism invariant)");
        CHECK(t131 < t0 && t131 >= 1024 && (t131 & 63) == 0, "131K dynamic chunk shrinks aligned to 64");
        CHECK(t262 == 1024, "262K dynamic chunk reaches min_floor=1024");
    } else {
        // Opt-in default=0 must remain 100% upstream-identical.
        CHECK(strata::agx::prefill_dynamic_chunk_t_agx(null_ext, 0, 131072, 262144, 2048, 4, false, 512) == 2048,
              "default=0 dynamic chunk disabled");
    }

    // Weight mutation epoch counter (LoRA/vision W8I8 K_GRP=32 cache invalidation) must increment monotonically.
    const uint64_t ep0 = strata::agx::w8i8_kgrp_weight_epoch();
    strata::agx::bump_w8i8_kgrp_weight_epoch();
    const uint64_t ep1 = strata::agx::w8i8_kgrp_weight_epoch();
    CHECK(ep1 == ep0 + 1, "w8i8_kgrp_weight_epoch monotonic increment");
    std::printf("[PASS] test_dynamic_chunk_and_epoch (dyn=%d, epoch=%llu->%llu)\n",
                strata::agx::prefill_env().pp4_dynamic_shrink ? 1 : 0,
                static_cast<unsigned long long>(ep0), static_cast<unsigned long long>(ep1));
}

void test_vision_shm_ipc_and_cuda_ipc_guard() {
    using namespace strata::agx;
    // 1. Default OFF invariant (unset -> disabled, legacy path untouched)
    unsetenv("STRATA_VISION_SHM_IPC");
    unsetenv("STRATA_VISION_CUDA_IPC");
    unsetenv("STRATA_VISION_SHM_FULL_CRC");
    reset_env_for_tests();
    CHECK(!vision_shm_ipc_enabled() && !env().vision_shm_ipc, "STRATA_VISION_SHM_IPC defaults OFF");
    CHECK(!vision_cuda_ipc_enabled() && !env().vision_cuda_ipc, "STRATA_VISION_CUDA_IPC defaults OFF");
    {
        VisionShmRequestLease lease;
        std::vector<int64_t> ids{1, 2, 3};
        std::vector<int32_t> mrope(12, 0);
        std::vector<const float*> rptr;
        std::vector<strata::core::ConversationImageKey> rimgs;
        std::string ve;
        CHECK(!vision_shm_load_request_agx(lease, "shm://sv_dummy:0:1", 2048, ids, 248056, 4, {}, mrope, rptr, rimgs, ve),
              "default OFF leaves shm:// unhandled (opt-in)");
        std::vector<float> dummy_rows(16, 1.0f);
        std::string werr;
        CHECK(!vision_shm_try_write_out("plain_file.sve", "", dummy_rows, 4, 2, 2, 4, werr, nullptr),
              "plain .sve output bypasses SHM writer");
    }

    // 2. Same-GPU CUDA IPC topology guard (fail-closed under WSL2 /dev/dxg & cross-GPU)
    CHECK(!vision_cuda_ipc_same_gpu_allowed(false, false, "0000:01:00.0", "0000:01:00.0"),
          "CUDA IPC disabled when opt-in is false");
    CHECK(!vision_cuda_ipc_same_gpu_allowed(true, true, "0000:01:00.0", "0000:01:00.0"),
          "CUDA IPC fails closed under WSL2 /dev/dxg");
    CHECK(!vision_cuda_ipc_same_gpu_allowed(true, false, "0000:01:00.0", "0000:03:00.0"),
          "CUDA IPC fails closed across distinct physical GPUs");
    CHECK(vision_cuda_ipc_same_gpu_allowed(true, false, "0000:01:00.0", "0000:01:00.0"),
          "CUDA IPC allowed on verified identical physical GPU without /dev/dxg");
    CHECK(vision_cuda_ipc_same_gpu_allowed(true, false, "0000:ab:00.0", "0000:AB:00.0"),
          "CUDA IPC PCI Bus ID match is case-insensitive");

#if !defined(_WIN32)
    // 3. Bit-exact 29.5 MiB (3600 x 2048 FP32) round-trip in POSIX /dev/shm ring
    setenv("STRATA_VISION_SHM_IPC", "1", 1);
    reset_env_for_tests();
    std::string err;
    constexpr int32_t kNx = 80, kNy = 45, kToks = kNx * kNy, kEmbd = 2048;
    constexpr size_t kFloats = static_cast<size_t>(kToks) * static_cast<size_t>(kEmbd);
    constexpr size_t kBytes = kFloats * sizeof(float);  // 29,491,200 bytes (~29.5 MB)
    auto ring = VisionShmRing::create(4u, 32ull << 20, err, false);
    CHECK(ring != nullptr && ring->valid(), ("create 4x32MiB POSIX shm ring failed: " + err).c_str());
    const std::string backing_shm = ring ? ring->posix_shm_name() : std::string();

    std::vector<float> src(kFloats);
    for (size_t i = 0; i < kFloats; ++i) {
        const int32_t v = static_cast<int32_t>((i * 2654435761u) ^ (i >> 7));
        src[i] = static_cast<float>(v & 0xFFFF) * 1.25e-4f - 4.0f;
    }

    // Warm all 4 ring slots once so tmpfs physical RAM pages are faulted (steady-state ring), then measure.
    {
        std::vector<VisionShmAllocResult> warms;
        for (int w = 0; w < 4; ++w) {
            auto wa = ring->allocate_slot();
            CHECK(wa.ok && is_vision_shm_uri(wa.uri), "allocate warm slot");
            CHECK(ring->write_slot(wa.slot_idx, wa.generation, src.data(), kToks, kNx, kNy, kEmbd, err),
                  ("warm write_slot failed: " + err).c_str());
            warms.push_back(std::move(wa));
        }
        for (const auto& wa : warms) {
            CHECK(ring->release_slot(wa.slot_idx, wa.generation), "release warm slot");
        }
    }

    auto alloc1 = ring->allocate_slot();
    CHECK(alloc1.ok && alloc1.uri.size() <= 64u, "allocated shm:// URI <= 64 bytes");
    const auto t_w0 = std::chrono::steady_clock::now();
    CHECK(ring->write_slot(alloc1.slot_idx, alloc1.generation, src.data(), kToks, kNx, kNy, kEmbd, err),
          ("29.5 MiB write_slot failed: " + err).c_str());
    const auto t_w1 = std::chrono::steady_clock::now();

    // Consumer GENI/BGENI zero-copy load (build prompt: 4 prefix tokens + 3600 image pads + 4 suffix tokens)
    constexpr int64_t kPad = 248056;
    std::vector<int64_t> ids(static_cast<size_t>(kToks) + 8u, 100);
    for (int j = 0; j < kToks; ++j) ids[4u + static_cast<size_t>(j)] = kPad;
    std::vector<int32_t> mrope((ids.size() + 16u) * 3u, 0);
    std::vector<const float*> rptr;
    std::vector<strata::core::ConversationImageKey> rimgs;
    std::string ve;
    VisionShmRequestLease lease;

    // Warm ring cache attachment once, then time hot-path zero-copy request load.
    CHECK(vision_shm_load_request_agx(lease, alloc1.uri, kEmbd, ids, kPad, static_cast<int64_t>(ids.size() + 16u),
                                      {0x123456789abcdef0ull}, mrope, rptr, rimgs, ve) && ve.empty(),
          ("first vision_shm_load_request_agx failed: " + ve).c_str());
    lease.release();
    rimgs.clear();

    const auto t_r0 = std::chrono::steady_clock::now();
    CHECK(vision_shm_load_request_agx(lease, alloc1.uri, kEmbd, ids, kPad, static_cast<int64_t>(ids.size() + 16u),
                                      {0x123456789abcdef0ull}, mrope, rptr, rimgs, ve) && ve.empty(),
          ("hot vision_shm_load_request_agx failed: " + ve).c_str());
    const auto t_r1 = std::chrono::steady_clock::now();

    const double write_ms = std::chrono::duration<double, std::milli>(t_w1 - t_w0).count();
    const double load_ms  = std::chrono::duration<double, std::milli>(t_r1 - t_r0).count();
    CHECK(lease.image_count() == 1u && rimgs.size() == 1u && rimgs[0].start == 4, "single 1440p image parsed");
    CHECK(rptr[4] != nullptr && rptr[4 + kToks - 1] == rptr[4] + static_cast<size_t>(kToks - 1) * kEmbd,
          "zero-copy row_ptr points contiguously into mmap slot");
    CHECK(std::memcmp(rptr[4], src.data(), kBytes) == 0,
          "29.5 MiB (3600x2048 FP32) SHM transfer MUST be bit-exact");
    CHECK(mrope[4 * 3 + 0] == 4 && mrope[4 * 3 + 1] == 4 && mrope[4 * 3 + 2] == 4, "first image token mrope exact");
    CHECK(mrope[(4 + kNx + 5) * 3 + 1] == 5 && mrope[(4 + kNx + 5) * 3 + 2] == 9, "2D mrope (y=1,x=5) exact");
    CHECK(mrope[(4 + kToks) * 3 + 0] == 4 + kNx, "post-image text continues at p + max(nx, ny)");
    CHECK(load_ms < 2.0, "zero-copy SHM consumer handoff latency < 2 ms");
    CHECK(vision_shm_atomic_load_u32(&ring->slot(alloc1.slot_idx)->readers_active) == 1u, "readers_active == 1 while leased");
    lease.release();
    CHECK(vision_shm_atomic_load_u32(&ring->slot(alloc1.slot_idx)->readers_active) == 0u, "readers_active == 0 after release");

    // 4. Corruption & generation-mismatch defense
    {
        VisionShmReadView bad_view{};
        std::string berr;
        CHECK(!ring->acquire_read(alloc1.slot_idx, alloc1.generation + 1ull, kEmbd, bad_view, berr),
              "wrong generation MUST be rejected");
        uint8_t* tail_byte = ring->raw_base() + ring->slot(alloc1.slot_idx)->payload_offset +
                             kVisionShmPayloadFloatOff + kBytes - 1u;
        const uint8_t orig = *tail_byte;
        *tail_byte = static_cast<uint8_t>(orig ^ 0xFFu);
        CHECK(!ring->acquire_read(alloc1.slot_idx, alloc1.generation, kEmbd, bad_view, berr),
              "corrupted payload tail MUST fail CRC32 check");
        CHECK(vision_shm_atomic_load_u32(&ring->slot(alloc1.slot_idx)->readers_active) == 0u,
              "failed CRC read MUST NOT leak readers_active");
        *tail_byte = orig;
    }
    CHECK(ring->release_slot(alloc1.slot_idx, alloc1.generation), "release slot 1");

    // 5. Stale-slot dead-PID GC & recovery
    {
        auto st_alloc = ring->allocate_slot();
        CHECK(st_alloc.ok, "allocate slot for stale-GC test");
        auto* sd = ring->slot_mut(st_alloc.slot_idx);
        vision_shm_atomic_store_u32(&sd->writer_pid, 4194300u);  // guaranteed non-existent PID
        const uint32_t reclaimed = ring->gc_stale_slots();
        CHECK(reclaimed >= 1u && vision_shm_atomic_load_u32(&sd->state) == kVisionSlotFree,
              "dead-writer WRITING slot reclaimed by gc_stale_slots()");
    }

    // 6. Concurrent 12-worker ring allocation/write/read/release without leaks
    {
        auto cring = VisionShmRing::create(16u, 1ull << 20, err, false);
        CHECK(cring != nullptr && cring->valid(), "create 16x1MiB concurrency ring");
        std::atomic<int> errs{0};
        std::vector<std::thread> workers;
        for (int w = 0; w < 12; ++w) {
            workers.emplace_back([&, w]() {
                std::vector<float> buf(4096u, static_cast<float>(w) + 0.125f);
                for (int iter = 0; iter < 20; ++iter) {
                    buf[0] = static_cast<float>(w * 100 + iter);
                    buf[4095] = -buf[0];
                    auto a = cring->allocate_slot();
                    if (!a.ok) { ++errs; continue; }
                    std::string le;
                    if (!cring->write_slot(a.slot_idx, a.generation, buf.data(), 64, 8, 8, 64, le)) {
                        ++errs;
                        cring->release_slot(a.slot_idx, a.generation);
                        continue;
                    }
                    VisionShmReadView rv{};
                    if (!cring->acquire_read(a.slot_idx, a.generation, 64, rv, le) ||
                        std::memcmp(rv.floats, buf.data(), buf.size() * sizeof(float)) != 0) {
                        ++errs;
                    }
                    if (rv.floats != nullptr) cring->release_read(a.slot_idx);
                    if (!cring->release_slot(a.slot_idx, a.generation)) ++errs;
                }
            });
        }
        for (auto& th : workers) th.join();
        CHECK(errs.load() == 0, "12-worker x 20-iter concurrent ring stress had 0 errors");
        for (uint32_t i = 0; i < cring->header()->num_slots; ++i) {
            CHECK(vision_shm_atomic_load_u32(&cring->slot(i)->state) == kVisionSlotFree &&
                  vision_shm_atomic_load_u32(&cring->slot(i)->readers_active) == 0u,
                  "all concurrency slots cleanly FREE with 0 leaked readers");
        }
        const std::string cname = cring->posix_shm_name();
        cring->close();
        if (!cname.empty()) {
            const std::string p = "/dev/shm" + cname;
            CHECK(::access(p.c_str(), F_OK) != 0, "concurrency ring unlinked from /dev/shm on close");
        }
    }

    // 7. Linux memfd fallback ring round-trip
    {
        auto mring = VisionShmRing::create(4u, 256u << 10, err, true);
        CHECK(mring != nullptr && mring->valid() && (mring->header()->flags & kVisionRingFlagMemfd) != 0u,
              ("memfd fallback ring creation failed: " + err).c_str());
        auto ma = mring->allocate_slot();
        std::vector<float> mbuf(1024u, 3.1415926f);
        CHECK(ma.ok && mring->write_slot(ma.slot_idx, ma.generation, mbuf.data(), 16, 4, 4, 64, err),
              "memfd write_slot ok");
        auto attached = VisionShmRing::attach(mring->ring_spec(), err);
        CHECK(attached != nullptr && attached->valid(), ("memfd attach via /proc failed: " + err).c_str());
        VisionShmReadView mv{};
        CHECK(attached && attached->acquire_read(ma.slot_idx, ma.generation, 64, mv, err) &&
              std::memcmp(mv.floats, mbuf.data(), mbuf.size() * sizeof(float)) == 0,
              "memfd attached zero-copy read bit-exact");
        if (attached) attached->release_read(ma.slot_idx);
        mring->close();
    }

    vision_shm_clear_consumer_cache_agx();
    ring->close();
    if (!backing_shm.empty()) {
        const std::string p = "/dev/shm" + backing_shm;
        CHECK(::access(p.c_str(), F_OK) != 0, "primary ring unlinked from /dev/shm on drop");
    }
    unsetenv("STRATA_VISION_SHM_IPC");
    reset_env_for_tests();
    std::printf("[PASS] test_vision_shm_ipc_and_cuda_ipc_guard (29.5 MiB write=%.3f ms, zero-copy load=%.3f ms, 12-worker + memfd + GC + CUDA-IPC guard)\n",
                write_ms, load_ms);
#else
    std::printf("[PASS] test_vision_shm_ipc_and_cuda_ipc_guard (Windows/guard checks)\n");
#endif
}

void test_pp4_micro_chunk_and_w8a8_telemetry() {
    using namespace strata::agx;
    ExtPtr<PrefillExt> null_ext;

    // 1. Default OFF (0) stays untouched
    unsetenv("STRATA_PP4_MICRO_CHUNK");
    unsetenv("STRATA_PF_CUDA_GRAPH");
    reset_env_for_tests();
    reset_prefill_env_for_tests();
    CHECK(prefill_resolve_pp4_micro_chunk_agx(null_ext, 34263, 4096, 4) == 4096,
          "STRATA_PP4_MICRO_CHUNK unset returns default_chunk");

    // 2. Auto PP4 mode (=1): 4+ stages & n > 2048 & chunk >= 4096 -> 2048; short prompts n <= 2048 untouched.
    setenv("STRATA_PP4_MICRO_CHUNK", "1", 1);
    reset_env_for_tests();
    reset_prefill_env_for_tests();
    CHECK(prefill_resolve_pp4_micro_chunk_agx(null_ext, 34263, 4096, 4) == 2048,
          "PP4 auto mode caps 34,263-tok 4096 chunk at 2048 BEFORE pipeline_chunk");
    CHECK(prefill_resolve_pp4_micro_chunk_agx(null_ext, 2049, 4096, 4) == 2048,
          "PP4 auto mode caps n=2049 at 2048 (no ceil(n/4) shatter below 2048)");
    CHECK(prefill_resolve_pp4_micro_chunk_agx(null_ext, 2048, 4096, 4) == 4096,
          "PP4 auto mode leaves short prompt n=2048 untouched");
    CHECK(prefill_resolve_pp4_micro_chunk_agx(null_ext, 1024, 4096, 4) == 4096,
          "PP4 auto mode leaves short prompt n=1024 untouched");
    CHECK(prefill_resolve_pp4_micro_chunk_agx(null_ext, 34263, 4096, 2) == 4096,
          "PP4 auto mode requires >= 4 stages");
    CHECK(prefill_resolve_pp4_micro_chunk_agx(null_ext, 34263, 2048, 4) == 2048,
          "PP4 auto mode requires default_chunk >= 4096");
    // Verify pipeline_chunk(34263, 2048, 4, 0.0) stays at 2048 (fixes live PF_32K 3840 bypass)
    const int64_t pc = strata::prefill::Prefill::pipeline_chunk(34263, 2048, 4, 0.0);
    CHECK(pc == 2048, "pipeline_chunk(34263, cap=2048, 4, 0.0) produces 2048-token micro-chunks");

    // 3. Explicit mode (>= 512): n > cfg -> align64(cfg), n <= cfg -> default_chunk; invalid <512 -> default_chunk
    setenv("STRATA_PP4_MICRO_CHUNK", "1000", 1);
    reset_env_for_tests();
    reset_prefill_env_for_tests();
    CHECK(prefill_resolve_pp4_micro_chunk_agx(null_ext, 4096, 4096, 2) == 1024,
          "explicit mode 1000 aligns to 1024 on 2 stages");
    CHECK(prefill_resolve_pp4_micro_chunk_agx(null_ext, 1000, 4096, 4) == 4096,
          "explicit mode leaves n <= cfg untouched");

    setenv("STRATA_PP4_MICRO_CHUNK", "1500", 1);
    setenv("STRATA_PF_CUDA_GRAPH", "1", 1);
    reset_env_for_tests();
    reset_prefill_env_for_tests();
    const int64_t snapped = prefill_resolve_pp4_micro_chunk_agx(null_ext, 8192, 4096, 4);
    CHECK(snapped == prefill_graph_snap_chunk_t(1536),
          "explicit mode snaps via prefill_graph_snap_chunk_t when pf_cuda_graph > 0");

    setenv("STRATA_PP4_MICRO_CHUNK", "256", 1);
    unsetenv("STRATA_PF_CUDA_GRAPH");
    reset_env_for_tests();
    reset_prefill_env_for_tests();
    CHECK(prefill_resolve_pp4_micro_chunk_agx(null_ext, 8192, 4096, 4) == 4096,
          "invalid cfg in (1, 512) fails closed to default_chunk");

    unsetenv("STRATA_PP4_MICRO_CHUNK");
    unsetenv("STRATA_PF_CUDA_GRAPH");
    reset_env_for_tests();
    reset_prefill_env_for_tests();

    // 4. Item 3: W8A8 per-device partial-miss telemetry & one-time warning latch
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        dev = 0;
    }
    pf_w8a8_reset_cache_telemetry_agx();
    pf_w8a8_note_cache_attempt_agx(true, false, true, 32ull << 20, 4096ull << 20, 1024ll << 20, 1, 32ll << 20);
    auto t0 = pf_w8a8_get_cache_telemetry_agx(dev);
    CHECK(t0.cached_entries == 1u && t0.cached_bytes == (32ull << 20) &&
          t0.reserve_skipped == 0u && !t0.warned && !pf_w8a8_reserve_warned_agx(dev),
          "W8A8 cached entry recorded cleanly without false warning");

    // Verify cap_active firing first does NOT silence the dedicated reserve_floor warning.
    pf_w8a8_note_cache_attempt_agx(false, true, true, 32ull << 20, 4096ull << 20, 1024ll << 20, 1, 32ll << 20);
    auto t_cap = pf_w8a8_get_cache_telemetry_agx(dev);
    CHECK(t_cap.capture_skipped == 1u && t_cap.warned && !pf_w8a8_reserve_warned_agx(dev),
          "W8A8 cap_active sets general warned but keeps reserve_warned distinct");

    pf_w8a8_note_cache_attempt_agx(false, false, true, 64ull << 20, 900ull << 20, 1024ll << 20, 1, 32ll << 20);
    pf_w8a8_note_cache_attempt_agx(false, false, true, 64ull << 20, 880ull << 20, 1024ll << 20, 1, 32ll << 20);
    auto t1 = pf_w8a8_get_cache_telemetry_agx(dev);
    CHECK(t1.reserve_skipped == 2u && t1.reserve_skipped_bytes == (128ull << 20) &&
          t1.warned && pf_w8a8_reserve_warned_agx(dev),
          "W8A8 reserve-floor partial miss fires dedicated reserve_warned even after cap_active");

    pf_w8a8_note_cache_attempt_agx(false, false, false, 32ull << 20, 4096ull << 20, 1024ll << 20, 1, 32ll << 20);
    auto t2 = pf_w8a8_get_cache_telemetry_agx(dev);
    CHECK(t2.capture_skipped == 1u && t2.budget_skipped == 1u && t2.budget_skipped_bytes == (32ull << 20),
          "W8A8 capture-skip and budget-skip counters accurate");

    pf_w8a8_reset_cache_telemetry_agx();
    auto t3 = pf_w8a8_get_cache_telemetry_agx(dev);
    CHECK(t3.cached_entries == 0u && t3.reserve_skipped == 0u && !t3.warned && !pf_w8a8_reserve_warned_agx(dev),
          "W8A8 telemetry reset clears counters and all warning latches");
    std::printf("[PASS] PP4 micro-chunk + pipeline_chunk resolution & W8A8 partial-miss telemetry\n");
}

void test_prefill_chunk_plan_and_unread_l39() {
    using namespace strata::agx;
    unsetenv("STRATA_PREFILL_TAIL_BALANCE");
    unsetenv("STRATA_PP4_RAMP_CHUNKS");
    unsetenv("STRATA_PF_SKIP_UNREAD_L39");
    unsetenv("STRATA_PF_CUDA_GRAPH");
    reset_prefill_env_for_tests();

    // 1. Tail balance vectors (runt rule + 3072 knee clause + bit-exact non-runt).
    CHECK(resolve_tail_balanced_chunk_agx(4584, 4096, 1024) == 4096, "tail-balance 4584 knee guard");
    CHECK(resolve_tail_balanced_chunk_agx(8981, 4096, 1024) == 3072, "tail-balance 8981 -> 3072");
    CHECK(resolve_tail_balanced_chunk_agx(8995, 4096, 1024) == 3072, "tail-balance 8995 -> 3072");
    CHECK(resolve_tail_balanced_chunk_agx(32531, 4096, 1024) == 4096, "tail-balance 32531 bit-exact");
    CHECK(resolve_tail_balanced_chunk_agx(45500, 4096, 1024) == 3840, "tail-balance 45500 -> 3840");

    // 2. PP4 symmetric & tail-only ramp plans (sum == n, zero <1024 runts, O(1) parity).
    const auto p32 = plan_prefill_chunks_agx(32768, 4096, 4, 1024, false, 1);
    CHECK(p32.size() == 11 && p32[0] == 1024 && p32[1] == 2048 && p32.back() == 1024, "32K ramp exact");
    int64_t c0 = 0;
    for (int64_t t : p32) {
        CHECK(prefill_chunk_step_t_pure_agx(c0, 32768, 4096, 4, false, 1024, false, 1) == t,
              "32K O(1) ramp step parity");
        c0 += t;
    }
    CHECK(c0 == 32768, "32K ramp sum exact");

    // 3. Cross-thread unread layer-39 skip gate (default OFF -> ON with 131K/32K MTP window).
    int dummy_s3 = 0;
    const void* pf_s3 = &dummy_s3;
    {
        ScopedPrefillUnreadL39 sc(pf_s3, INT64_MAX, true);
        CHECK(!prefill_skip_unread_l39_agx(pf_s3, 0, 2048, 40, 40, false, true, true, false, false, false, false, false),
              "unread L39 default OFF");
    }
    setenv("STRATA_PF_SKIP_UNREAD_L39", "1", 1);
    reset_prefill_env_for_tests();
    {
        constexpr int64_t kFirst = 131072 - 32768 - 64;
        ScopedPrefillUnreadL39 sc(pf_s3, kFirst, true);
        CHECK(prefill_skip_unread_l39_agx(pf_s3, 0, 2048, 40, 40, false, true, true, false, false, false, false, false),
              "unread L39 skips chunk 0 before MTP window");
        CHECK(!prefill_skip_unread_l39_agx(pf_s3, 96256, 2048, 40, 40, false, true, true, false, false, false, false, false),
              "unread L39 preserves straddling chunk");
        CHECK(!prefill_skip_unread_l39_agx(pf_s3, 0, 2048, 40, 32, true, true, true, false, false, false, false, false),
              "unread L39 fails closed on non-final stage");
    }
    unsetenv("STRATA_PF_SKIP_UNREAD_L39");
    reset_prefill_env_for_tests();
    std::printf("[PASS] test_prefill_chunk_plan_and_unread_l39\n");
}

void test_stage_arena_and_fused_dc_save_gpu() {
    using namespace strata::agx;
    const strata::core::ModelGeometry g = strata::core::kCompiledGeometry;
    const uint64_t gG = static_cast<uint64_t>(g.n_gdn_layers());
    const uint64_t gQ = static_cast<uint64_t>(g.n_qsa_layers());

    // 1. Verify exact contiguous stage-local partitioning across all candidate splits
    const int64_t splits[4][5] = {
        {0, 10, 20, 30, g.n_layers},
        {0, 11, 21, 30, g.n_layers},
        {0, 9,  21, 33, g.n_layers},
        {0, 10, 21, 32, g.n_layers},
    };
    for (int sp = 0; sp < 4; ++sp) {
        uint64_t sum_g = 0, sum_q = 0;
        for (int s = 0; s < 4; ++s) {
            const auto plan = verifier_compute_stage_arena_agx(g, splits[sp][s], splits[sp][s + 1], gG, gQ, false);
            CHECK(static_cast<uint64_t>(plan.g0) == sum_g, "stage arena g0 equals cumulative prior GDN layers");
            CHECK(static_cast<uint64_t>(plan.q0) == sum_q, "stage arena q0 equals cumulative prior QSA layers");
            CHECK(plan.nG_alloc < gG && plan.nQ_alloc < gQ, "stage arena strictly shrinks global GDN & QSA slots");
            sum_g += plan.nG_alloc;
            sum_q += plan.nQ_alloc;
        }
        CHECK(sum_g == gG && sum_q == gQ, "stage arena partitions 100% of GDN & QSA layers");
    }

    // Single-stage & looped adapter MUST preserve global layout (g0=0, q0=0)
    const auto full_plan = verifier_compute_stage_arena_agx(g, 0, g.n_layers, gG, gQ, false);
    CHECK(full_plan.g0 == 0 && full_plan.q0 == 0 && full_plan.nG_alloc == gG && full_plan.nQ_alloc == gQ,
          "single-stage preserves global layout");
    const auto loop_plan = verifier_compute_stage_arena_agx(g, 10, 20, gG + 12, gQ + 4, true);
    CHECK(loop_plan.g0 == 0 && loop_plan.q0 == 0 && loop_plan.nG_alloc == gG + 12 && loop_plan.nQ_alloc == gQ + 4,
          "looped adapter preserves global layout with extra slots");

    // 2. Real GPU test of stage-local verifier_try_fused_dc_save_agx for Stage 2 [20, 30) at WT=16 AND WT=32.
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) {
        (void) cudaGetLastError();
        std::printf("[PASS] Stage-local verify arena partition (no CUDA device)\n");
        return;
    }
    CHECK(cudaSetDevice(0) == cudaSuccess, "set dev 0 for stage-local dc_save GPU test");
    setenv("STRATA_DEC_ASYNC_BARRIER_OPT", "1", 1);
    reset_env_for_tests();

    const int64_t lb = 20, le = 30;
    const auto plan2 = verifier_compute_stage_arena_agx(g, lb, le, gG, gQ, false);
    CHECK(plan2.g0 > 0 && plan2.q0 > 0, "Stage 2 [20,30) has non-zero g0 & q0");
    const int64_t C = g.ssm_conv_channels, HV = g.ssm_v_heads, ID = g.idx_key_dim;

    for (const int mt : {16, 32}) {
        const int dc_rows = mt * 2;
        const int hbase = mt / 2;
        const int S = mt - 3;  // odd tail row count.

        const size_t n_qkv = static_cast<size_t>(plan2.nG_alloc) * static_cast<size_t>(mt) * static_cast<size_t>(C);
        const size_t n_gb  = static_cast<size_t>(plan2.nG_alloc) * static_cast<size_t>(mt) * static_cast<size_t>(HV);
        const size_t n_idx = static_cast<size_t>(plan2.nQ_alloc) * static_cast<size_t>(mt) * static_cast<size_t>(ID);
        const size_t d_qkv = static_cast<size_t>(plan2.nG_alloc) * static_cast<size_t>(dc_rows) * static_cast<size_t>(C);
        const size_t d_gb  = static_cast<size_t>(plan2.nG_alloc) * static_cast<size_t>(dc_rows) * static_cast<size_t>(HV);
        const size_t d_idx = static_cast<size_t>(plan2.nQ_alloc) * static_cast<size_t>(dc_rows) * static_cast<size_t>(ID);

        std::vector<float> h_qkv(n_qkv), h_h(n_qkv), h_gate(n_gb), h_beta(n_gb), h_idx(n_idx);
        for (size_t i = 0; i < n_qkv; ++i) { h_qkv[i] = static_cast<float>((i % 251) + 1) * 0.125f; h_h[i] = -h_qkv[i] * 0.5f; }
        for (size_t i = 0; i < n_gb; ++i)  { h_gate[i] = static_cast<float>((i % 97) + 1) * 0.25f; h_beta[i] = static_cast<float>((i % 89) + 1) * 0.0625f; }
        for (size_t i = 0; i < n_idx; ++i) { h_idx[i] = static_cast<float>((i % 131) + 1) * 0.5f; }

        float *dev_qkv = nullptr, *dev_h = nullptr, *dev_gate = nullptr, *dev_beta = nullptr, *dev_idx = nullptr;
        float *dev_dqkv = nullptr, *dev_dh = nullptr, *dev_dgate = nullptr, *dev_dbeta = nullptr, *dev_didx = nullptr;
        CHECK(cudaMalloc(&dev_qkv, n_qkv * 4) == cudaSuccess && cudaMalloc(&dev_h, n_qkv * 4) == cudaSuccess &&
              cudaMalloc(&dev_gate, n_gb * 4) == cudaSuccess && cudaMalloc(&dev_beta, n_gb * 4) == cudaSuccess &&
              cudaMalloc(&dev_idx, n_idx * 4) == cudaSuccess, "alloc stage-local source buffers");
        CHECK(cudaMalloc(&dev_dqkv, d_qkv * 4) == cudaSuccess && cudaMalloc(&dev_dh, d_qkv * 4) == cudaSuccess &&
              cudaMalloc(&dev_dgate, d_gb * 4) == cudaSuccess && cudaMalloc(&dev_dbeta, d_gb * 4) == cudaSuccess &&
              cudaMalloc(&dev_didx, d_idx * 4) == cudaSuccess, "alloc stage-local dc buffers");
        (void) cudaMemcpy(dev_qkv, h_qkv.data(), n_qkv * 4, cudaMemcpyHostToDevice);
        (void) cudaMemcpy(dev_h, h_h.data(), n_qkv * 4, cudaMemcpyHostToDevice);
        (void) cudaMemcpy(dev_gate, h_gate.data(), n_gb * 4, cudaMemcpyHostToDevice);
        (void) cudaMemcpy(dev_beta, h_beta.data(), n_gb * 4, cudaMemcpyHostToDevice);
        (void) cudaMemcpy(dev_idx, h_idx.data(), n_idx * 4, cudaMemcpyHostToDevice);
        (void) cudaMemset(dev_dqkv, 0, d_qkv * 4);
        (void) cudaMemset(dev_dh, 0, d_qkv * 4);
        (void) cudaMemset(dev_dgate, 0, d_gb * 4);
        (void) cudaMemset(dev_dbeta, 0, d_gb * 4);
        (void) cudaMemset(dev_didx, 0, d_idx * 4);

        ExtPtr<VerifierExt> vext;
        const bool ok_save = verifier_try_fused_dc_save_agx(
            vext, g, lb, le, dc_rows, mt, hbase, S, false,
            dev_dqkv, dev_qkv, dev_dh, dev_h, dev_dgate, dev_gate, dev_dbeta, dev_beta,
            dev_didx, dev_idx, nullptr, nullptr, nullptr);
        CHECK(ok_save && cudaDeviceSynchronize() == cudaSuccess, "fused stage-local dc_save GPU launch clean");

        std::vector<float> got_qkv(d_qkv), got_h(d_qkv), got_gate(d_gb), got_beta(d_gb), got_idx(d_idx);
        (void) cudaMemcpy(got_qkv.data(), dev_dqkv, d_qkv * 4, cudaMemcpyDeviceToHost);
        (void) cudaMemcpy(got_h.data(), dev_dh, d_qkv * 4, cudaMemcpyDeviceToHost);
        (void) cudaMemcpy(got_gate.data(), dev_dgate, d_gb * 4, cudaMemcpyDeviceToHost);
        (void) cudaMemcpy(got_beta.data(), dev_dbeta, d_gb * 4, cudaMemcpyDeviceToHost);
        (void) cudaMemcpy(got_idx.data(), dev_didx, d_idx * 4, cudaMemcpyDeviceToHost);

        for (uint64_t l = 0; l < plan2.nG_alloc; ++l) {
            CHECK(std::memcmp(got_qkv.data() + (l * dc_rows + hbase) * C,
                              h_qkv.data() + l * mt * C, static_cast<size_t>(S * C) * 4) == 0,
                  "stage-local dc_qkv memcmp==0");
            CHECK(std::memcmp(got_h.data() + (l * dc_rows + hbase) * C,
                              h_h.data() + l * mt * C, static_cast<size_t>(S * C) * 4) == 0,
                  "stage-local dc_h memcmp==0");
            CHECK(std::memcmp(got_gate.data() + (l * dc_rows + hbase) * HV,
                              h_gate.data() + l * mt * HV, static_cast<size_t>(S * HV) * 4) == 0,
                  "stage-local dc_gate memcmp==0");
            CHECK(std::memcmp(got_beta.data() + (l * dc_rows + hbase) * HV,
                              h_beta.data() + l * mt * HV, static_cast<size_t>(S * HV) * 4) == 0,
                  "stage-local dc_beta memcmp==0");
        }
        for (uint64_t l = 0; l < plan2.nQ_alloc; ++l) {
            CHECK(std::memcmp(got_idx.data() + (l * dc_rows + hbase) * ID,
                              h_idx.data() + l * mt * ID, static_cast<size_t>(S * ID) * 4) == 0,
                  "stage-local dc_idx memcmp==0");
        }
        (void) cudaFree(dev_qkv); (void) cudaFree(dev_h); (void) cudaFree(dev_gate); (void) cudaFree(dev_beta); (void) cudaFree(dev_idx);
        (void) cudaFree(dev_dqkv); (void) cudaFree(dev_dh); (void) cudaFree(dev_dgate); (void) cudaFree(dev_dbeta); (void) cudaFree(dev_didx);
    }

    unsetenv("STRATA_DEC_ASYNC_BARRIER_OPT");
    reset_env_for_tests();
    std::printf("[PASS] Stage-local verify arena & Stage-2 [20,30) fused dc_save memcmp==0 (WT=16 & WT=32)\n");
}

void test_async_ckpt_and_pinned_ring_gpu() {
    using namespace strata::agx;
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) {
        (void) cudaGetLastError();
        std::printf("[PASS] Async stage checkpoint pinned-ring GPU test (skipped, no CUDA device)\n");
        return;
    }
    CHECK(cudaSetDevice(0) == cudaSuccess, "set dev 0 for async ckpt GPU test");

    const strata::core::ModelGeometry g = strata::core::kCompiledGeometry;
    const strata::core::WeightTable dummy_wt{};
    strata::core::SessionState real_ss{};
    real_ss.layer_lo = 10;
    real_ss.layer_hi = 20;
    real_ss.gdn_ord0 = 7;
    real_ss.gdn_alloc = 7;   // ~14.7 MiB GDN -> exercises >3 ping-pong 4 MiB ring flips.
    real_ss.qsa_ord0 = 2;
    real_ss.qsa_alloc = 3;
    real_ss.max_cells = 4096;

    strata::core::ConversationStateSizes z{};
    std::string err;
    CHECK(strata::core::conversation_session_sizes(g, real_ss, z, err), "conversation_session_sizes ok");
    CHECK(z.gdn > (size_t(12) << 20), "stage GDN payload > 12 MiB so 2x4 MiB ring flips multiple times");

    std::vector<strata::core::QsaState> qsa_vec(static_cast<size_t>(g.n_qsa_layers()));
    real_ss.qsa_states = qsa_vec.data();

    // Allocate & populate device running state buffers
    std::vector<uint8_t> h_gdn(z.gdn), h_ple(z.ple);
    for (size_t i = 0; i < z.gdn; ++i) h_gdn[i] = static_cast<uint8_t>((i * 31u + 17u) & 0xFFu);
    for (size_t i = 0; i < z.ple; ++i) h_ple[i] = static_cast<uint8_t>((i * 13u + 7u) & 0xFFu);
    CHECK(cudaMalloc(reinterpret_cast<void**>(&real_ss.gdn_state), z.gdn) == cudaSuccess, "alloc real gdn_state");
    CHECK(cudaMalloc(reinterpret_cast<void**>(&real_ss.ple_hist), z.ple) == cudaSuccess, "alloc real ple_hist");
    CHECK(cudaMemcpy(real_ss.gdn_state, h_gdn.data(), z.gdn, cudaMemcpyHostToDevice) == cudaSuccess, "h2d gdn");
    CHECK(cudaMemcpy(real_ss.ple_hist, h_ple.data(), z.ple, cudaMemcpyHostToDevice) == cudaSuccess, "h2d ple");

    std::vector<void*> qsa_allocs;
    const int64_t idx_blk = std::max<int64_t>(1, strata::kernels::qsa_real_shapes().idx_block);
    const int64_t pooled_rows = (4096 / idx_blk) + 4;
    const size_t pooled_bytes = static_cast<size_t>(pooled_rows) * static_cast<size_t>(g.idx_key_dim) * sizeof(float);
    for (int64_t j = 0; j < real_ss.qsa_alloc; ++j) {
        auto& q = qsa_vec[static_cast<size_t>(real_ss.qsa_ord0 + j)];
        q.max_cells = 4096;
        q.idx_pooled_rows = pooled_rows;
        CHECK(cudaMalloc(reinterpret_cast<void**>(&q.idx_tail), z.tail) == cudaSuccess &&
              cudaMalloc(reinterpret_cast<void**>(&q.idx_dead), z.dead) == cudaSuccess &&
              cudaMalloc(reinterpret_cast<void**>(&q.idx_block_pos), z.block_pos) == cudaSuccess &&
              cudaMalloc(reinterpret_cast<void**>(&q.idx_pooled), pooled_bytes) == cudaSuccess,
              "alloc qsa indexer state");
        qsa_allocs.push_back(q.idx_tail);
        qsa_allocs.push_back(q.idx_dead);
        qsa_allocs.push_back(q.idx_block_pos);
        qsa_allocs.push_back(q.idx_pooled);
        std::vector<uint8_t> ht(z.tail), hd(z.dead), hb(z.block_pos);
        for (size_t k = 0; k < z.tail; ++k) ht[k] = static_cast<uint8_t>((k + j * 19u + 3u) & 0xFFu);
        for (size_t k = 0; k < z.dead; ++k) hd[k] = static_cast<uint8_t>((k + j * 29u + 5u) & 0xFFu);
        for (size_t k = 0; k < z.block_pos; ++k) hb[k] = static_cast<uint8_t>((k + j * 7u + 1u) & 0xFFu);
        (void) cudaMemcpy(q.idx_tail, ht.data(), z.tail, cudaMemcpyHostToDevice);
        (void) cudaMemcpy(q.idx_dead, hd.data(), z.dead, cudaMemcpyHostToDevice);
        (void) cudaMemcpy(q.idx_block_pos, hb.data(), z.block_pos, cudaMemcpyHostToDevice);
        (void) cudaMemset(q.idx_pooled, 0, pooled_bytes);
    }
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "sync initial stage state");

    cudaStream_t cs = nullptr;
    CHECK(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking) == cudaSuccess, "create test compute stream");

    // 1. Direct REAL-UPSTREAM memcmp==0 parity: prefill_save_stage_ckpt_pinned_agx vs conversation_checkpoint_save
    setenv("STRATA_PF_ASYNC_CKPT", "1", 1);
    reset_env_for_tests();
    reset_prefill_env_for_tests();

    ExtPtr<PrefillExt> ext;
    prefill_on_init_agx(ext, 0, 10, 20, dummy_wt, 2048, err);
    CHECK(err.empty() && ext != nullptr, "prefill_on_init_agx ok");

    strata::core::ConversationCheckpoint ref_ckpt, pinned_ckpt;
    ref_ckpt.ids.assign(1024, 42);
    pinned_ckpt.ids.assign(1024, 42);
    CHECK(strata::core::conversation_checkpoint_save(ref_ckpt, real_ss, g, err),
          ("upstream conversation_checkpoint_save failed: " + err).c_str());
    CHECK(strata::core::conversation_checkpoint_join(nullptr), "join upstream ckpt");
    const int prc = prefill_save_stage_ckpt_pinned_agx(ext, pinned_ckpt, real_ss, g, 10, 20, 1024, err);
    CHECK(prc == 1 && err.empty(), ("prefill_save_stage_ckpt_pinned_agx failed: " + err).c_str());
    CHECK(pinned_ckpt.gdn.size() == ref_ckpt.gdn.size() &&
          std::memcmp(pinned_ckpt.gdn.data(), ref_ckpt.gdn.data(), ref_ckpt.gdn.size()) == 0,
          "pinned ring GDN bytes memcmp==0 vs real upstream conversation_checkpoint_save");
    CHECK(pinned_ckpt.ple.size() == ref_ckpt.ple.size() &&
          std::memcmp(pinned_ckpt.ple.data(), ref_ckpt.ple.data(), ref_ckpt.ple.size()) == 0,
          "pinned ring PLE bytes memcmp==0 vs real upstream");
    CHECK(pinned_ckpt.tails.size() == ref_ckpt.tails.size() &&
          std::memcmp(pinned_ckpt.tails.data(), ref_ckpt.tails.data(), ref_ckpt.tails.size()) == 0,
          "pinned ring QSA tails memcmp==0 vs real upstream");
    CHECK(pinned_ckpt.dead.size() == ref_ckpt.dead.size() &&
          std::memcmp(pinned_ckpt.dead.data(), ref_ckpt.dead.data(), ref_ckpt.dead.size()) == 0,
          "pinned ring QSA dead memcmp==0 vs real upstream");
    CHECK(pinned_ckpt.block_pos.size() == ref_ckpt.block_pos.size() &&
          std::memcmp(pinned_ckpt.block_pos.data(), ref_ckpt.block_pos.data(), ref_ckpt.block_pos.size()) == 0,
          "pinned ring QSA block_pos memcmp==0 vs real upstream");

    // 2. Fail-closed guards (600 MiB VRAM floor, is_cyclic, gdn_cow_fork, gdn_defer)
    constexpr size_t kNeedShadow = size_t(20) << 20;
    CHECK(!prefill_shadow_vram_floor_ok_agx(kNeedShadow + (size_t(599) << 20), kNeedShadow),
          "shadow VRAM floor rejects need + 599 MiB (< 600 MiB hard floor)");
    CHECK(prefill_shadow_vram_floor_ok_agx(kNeedShadow + (size_t(600) << 20), kNeedShadow),
          "shadow VRAM floor accepts need + 600 MiB");
    CHECK(!prefill_shadow_vram_floor_ok_agx(size_t(599) << 20, kNeedShadow),
          "shadow VRAM floor rejects free < 600 MiB without underflow");
    CHECK(&prefill_working_session_agx(ext, real_ss, g, cs, true, true, true) == &real_ss,
          "is_cyclic=true fails closed to sync real_ss");
    setenv("STRATA_GDN_COW_FORK", "1", 1);
    reset_env_for_tests();
    CHECK(&prefill_working_session_agx(ext, real_ss, g, cs, true, true, false) == &real_ss,
          "STRATA_GDN_COW_FORK=1 fails closed to sync real_ss");
    unsetenv("STRATA_GDN_COW_FORK");
    reset_env_for_tests();
    int dummy_defer = 1;
    real_ss.gdn_defer = &dummy_defer;
    CHECK(&prefill_working_session_agx(ext, real_ss, g, cs, true, true, false) == &real_ss,
          "gdn_defer != nullptr fails closed to sync real_ss");
    real_ss.gdn_defer = nullptr;

    // 3. Shadow activation + boundary gate (0 invocations on 7/8 chunks) + async submit + mutation isolation + cancel-safe drain
    strata::core::SessionState& work_ss = prefill_working_session_agx(ext, real_ss, g, cs, true, true, false);
    CHECK(&work_ss != &real_ss && work_ss.gdn_state != real_ss.gdn_state,
          "working shadow session allocated with disjoint VRAM");

    // Link a downstream Stage 3 to test barrier_up_to boundary gate
    ExtPtr<PrefillExt> ext_last;
    prefill_on_init_agx(ext_last, 0, 30, 40, dummy_wt, 2048, err);
    CHECK(err.empty(), "init last stage ext");
    // Link via handoff_begin with all flags 0 (verifies linking works even when handoff flags are OFF)
    CHECK(prefill_bf16_handoff_begin_agx(ext, ext_last, 0, 0, nullptr, 0, 0, cs, err) == 0, "stage link ok");

    int cb_calls = 0;
    int64_t next_due = 1024;
    std::mutex due_mu;
    std::atomic<bool> hold_worker{true};
    strata::core::ConversationCheckpoint async_ckpt;
    auto ckpt_due = [&](int64_t done) -> int64_t {
        std::lock_guard<std::mutex> lk(due_mu);
        return done >= next_due ? (done + 1024) : 0;
    };
    auto on_stage = [&](int64_t done, std::string& e) -> bool {
        // Deliberately delay before advancing next_due to prove chunk c+1 (< next_due) NEVER stalls on join_ckpt_locked.
        while (hold_worker.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        {
            std::lock_guard<std::mutex> lk(due_mu);
            if (done < next_due) return true;
            next_due = done + 1024;
        }
        ++cb_calls;
        async_ckpt.ids.assign(static_cast<size_t>(done), 42);
        return prefill_save_stage_ckpt_pinned_agx(ext, async_ckpt, real_ss, g, 10, 20, done, e) == 1;
    };

    // Non-checkpoint chunks (128..896) MUST return immediately with 0 callbacks.
    for (int64_t d = 128; d < 1024; d += 128) {
        CHECK(prefill_async_ckpt_submit_agx(ext, d, cs, on_stage, err, ckpt_due), "non-ckpt submit fast-returns");
        CHECK(prefill_async_ckpt_barrier_up_to_agx(ext_last, d, err, ckpt_due, cs), "non-ckpt barrier fast-returns");
    }
    CHECK(cb_calls == 0, "boundary gate skips 100% of non-checkpoint chunks");

    // Checkpoint chunk at done=1024: submit asynchronously, then IMMEDIATELY overwrite work_ss.
    CHECK(prefill_async_ckpt_submit_agx(ext, 1024, cs, on_stage, err, ckpt_due), "ckpt submit at 1024 ok");
    CHECK(cudaMemsetAsync(work_ss.gdn_state, 0x5A, z.gdn, cs) == cudaSuccess, "overwrite work_ss immediately after submit");
    work_ss.ple_prev[0] = 777;
    work_ss.ple_prev[1] = 888;

    // Submit chunk c+1 (done=1536 < 2048) while worker is STILL blocked before updating next_due -> MUST NOT stall.
    const auto t_c1 = std::chrono::steady_clock::now();
    CHECK(prefill_async_ckpt_submit_agx(ext, 1536, cs, on_stage, err, ckpt_due),
          "chunk c+1 (< pending next_due) returns immediately without stalling on stale part_next");
    const auto c1_ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t_c1).count();
    CHECK(c1_ms < 50, "chunk c+1 zero-stall check (< 50 ms while worker held)");
    hold_worker.store(false, std::memory_order_release);

    // Wait for barrier_up_to on a due boundary (use unconditional due predicate for Stage 3 barrier test)
    CHECK(prefill_async_ckpt_barrier_up_to_agx(ext_last, 1024, err, [](int64_t) -> int64_t { return 1; }, cs),
          "Stage 3 barrier_up_to joins predecessor async ckpt cleanly");
    CHECK(cb_calls == 1, "checkpoint callback executed exactly once");
    CHECK(async_ckpt.gdn.size() == ref_ckpt.gdn.size() &&
          std::memcmp(async_ckpt.gdn.data(), ref_ckpt.gdn.data(), ref_ckpt.gdn.size()) == 0,
          "async checkpoint bytes match pre-overwrite state memcmp==0 despite immediate work_ss mutation");

    // Stage-3 (shadow_active == false) pinned-ring save right after barrier_up_to MUST also match upstream memcmp==0.
    strata::core::ConversationCheckpoint stage3_ckpt;
    stage3_ckpt.ids.assign(1024, 42);
    stage3_ckpt.dev_tag = 99;
    CHECK(prefill_save_stage_ckpt_pinned_agx(ext_last, stage3_ckpt, real_ss, g, 30, 40, 1024, err) == 1 && err.empty(),
          ("Stage-3 (shadow_active==false) pinned-ring save failed: " + err).c_str());
    CHECK(stage3_ckpt.dev_tag == 0 && !stage3_ckpt.shared_payload,
          "Stage-3 pinned-ring save clears dev_tag & shared_payload");
    CHECK(stage3_ckpt.gdn.size() == ref_ckpt.gdn.size() &&
          std::memcmp(stage3_ckpt.gdn.data(), ref_ckpt.gdn.data(), ref_ckpt.gdn.size()) == 0 &&
          stage3_ckpt.ple.size() == ref_ckpt.ple.size() &&
          std::memcmp(stage3_ckpt.ple.data(), ref_ckpt.ple.data(), ref_ckpt.ple.size()) == 0 &&
          stage3_ckpt.tails.size() == ref_ckpt.tails.size() &&
          std::memcmp(stage3_ckpt.tails.data(), ref_ckpt.tails.data(), ref_ckpt.tails.size()) == 0 &&
          stage3_ckpt.dead.size() == ref_ckpt.dead.size() &&
          std::memcmp(stage3_ckpt.dead.data(), ref_ckpt.dead.data(), ref_ckpt.dead.size()) == 0 &&
          stage3_ckpt.block_pos.size() == ref_ckpt.block_pos.size() &&
          std::memcmp(stage3_ckpt.block_pos.data(), ref_ckpt.block_pos.data(), ref_ckpt.block_pos.size()) == 0,
          "Stage-3 (shadow_active==false) pinned-ring save memcmp==0 vs real upstream across all 5 vectors");

    // Cancel/error drain (`commit_shadow=false`) MUST NOT flush 0x5A-corrupted work_ss into real_ss.
    prefill_set_drain_commit_agx(ext, false);
    CHECK(prefill_on_drain_agx(ext, &real_ss, &g, cs, err, false), "cancel drain ok");
    CHECK(prefill_on_drain_agx(ext_last, nullptr, &g, cs, err, false), "last stage cancel drain ok");
    std::vector<uint8_t> after_cancel_gdn(z.gdn);
    CHECK(cudaMemcpy(after_cancel_gdn.data(), real_ss.gdn_state, z.gdn, cudaMemcpyDeviceToHost) == cudaSuccess, "d2h after cancel");
    CHECK(std::memcmp(after_cancel_gdn.data(), h_gdn.data(), z.gdn) == 0 &&
          real_ss.ple_prev[0] != 777 && real_ss.ple_prev[1] != 888,
          "cancel drain (commit_shadow=false) preserves real_ss untouched");

    // Clean run drain (`commit_shadow=true`) MUST flush final work_ss + ple_prev into real_ss.
    strata::core::SessionState& work_ss2 = prefill_working_session_agx(ext, real_ss, g, cs, true, true, false);
    CHECK(&work_ss2 != &real_ss, "re-arm shadow for clean commit test");
    CHECK(cudaMemsetAsync(work_ss2.gdn_state, 0x3C, z.gdn, cs) == cudaSuccess, "write new work_ss state");
    work_ss2.ple_prev[0] = 1234;
    work_ss2.ple_prev[1] = 5678;
    prefill_set_drain_commit_agx(ext, true);
    CHECK(prefill_on_drain_agx(ext, &real_ss, &g, cs, err, true), "clean commit drain ok");
    std::vector<uint8_t> after_commit_gdn(z.gdn);
    CHECK(cudaMemcpy(after_commit_gdn.data(), real_ss.gdn_state, z.gdn, cudaMemcpyDeviceToHost) == cudaSuccess, "d2h after commit");
    CHECK(after_commit_gdn[0] == 0x3Cu && after_commit_gdn.back() == 0x3Cu &&
          real_ss.ple_prev[0] == 1234 && real_ss.ple_prev[1] == 5678,
          "clean drain (commit_shadow=true) flushes final work_ss and ple_prev into real_ss");

    // 4. STRATA_PF_SPLIT_MTP_BATCH=1 safe batch-row cap (`prefill_cap_draft_kv_batch_agx`)
    unsetenv("STRATA_PF_SPLIT_MTP_BATCH");
    unsetenv("STRATA_PF_GEMM_W8A8");
    reset_prefill_env_for_tests();
    CHECK(prefill_cap_draft_kv_batch_agx(2048, 2048, 4) == 2048,
          "prefill_cap_draft_kv_batch_agx default OFF leaves B untouched");
    setenv("STRATA_PF_SPLIT_MTP_BATCH", "1", 1);
    reset_prefill_env_for_tests();
    CHECK(prefill_cap_draft_kv_batch_agx(2048, 2048, 4) == 512,
          "prefill_cap_draft_kv_batch_agx(2048, 2048, 4) == 512");
    CHECK(prefill_cap_draft_kv_batch_agx(2048, 2048, 4, /*q8=*/false) == 2048,
          "prefill_cap_draft_kv_batch_agx skips m_T/hc cap when f16_only (!q8) & W8A8=0 -> B=2048 1-pass");
    setenv("STRATA_PF_GEMM_W8A8", "1", 1);
    reset_prefill_env_for_tests();
    CHECK(prefill_cap_draft_kv_batch_agx(2048, 2048, 4, /*q8=*/false) == 512,
          "prefill_cap_draft_kv_batch_agx retains m_T/hc cap when STRATA_PF_GEMM_W8A8=1");
    unsetenv("STRATA_PF_GEMM_W8A8");
    reset_prefill_env_for_tests();
    CHECK(prefill_cap_draft_kv_batch_agx(2048, 4096, 4) == 1024,
          "prefill_cap_draft_kv_batch_agx(2048, 4096, 4) == 1024");
    CHECK(prefill_cap_draft_kv_batch_agx(256, 2048, 4) == 256,
          "prefill_cap_draft_kv_batch_agx keeps B when B <= safe_b");
    CHECK(prefill_cap_draft_kv_batch_agx(2048, 1024, 4) == 256,
          "prefill_cap_draft_kv_batch_agx caps to min(m.T, n)/hc on 1024 ramp chunk");
    unsetenv("STRATA_PF_SPLIT_MTP_BATCH");

    // 4b. shadow-KV conditional shadow activation (ckpt_can_fire=false), Stage-3 sync-skip, ZC RAII guard & ScopedAsyncSfxBuild
    {
        setenv("STRATA_PF_ASYNC_CKPT", "2", 1);
        reset_prefill_env_for_tests();
        strata::core::SessionState& no_shadow =
            prefill_working_session_agx(ext_last, real_ss, g, cs, true, /*is_intermediate=*/false, false, /*ckpt_can_fire=*/false);
        CHECK(&no_shadow == &real_ss,
              "prefill_working_session_agx skips shadow alloc/D2D when ckpt_can_fire==false");
        CHECK(prefill_can_skip_final_sync_agx(ext_last, 2048, [](int64_t) -> int64_t { return 0; }),
              "Stage-3 skips blocking stream sync on non-checkpoint chunk when ASYNC_CKPT=2");
        CHECK(!prefill_can_skip_final_sync_agx(ext_last, 16384, [](int64_t) -> int64_t { return 32768; }),
              "Stage-3 refuses sync-skip when shadow_active==false and checkpoint is due");
        CHECK(!prefill_can_skip_final_sync_agx(ext, 2048, [](int64_t) -> int64_t { return 0; }),
              "Intermediate stage never triggers Stage-3 final sync-skip");

        // Zero-copy R_slot registration + RAII restore guard + MTP cross-stream event ordering
        float dummy_r0[4] = {};
        float dummy_r1[4] = {};
        float* cur_r = dummy_r0;
        prefill_register_r_base_agx(ext_last, dummy_r0, 2048, 8192, true);
        prefill_zc_begin_run_agx(ext_last, nullptr, dummy_r0, 2048, 2048, 8192, cs, true, true);
        cur_r = dummy_r1;
        prefill_zc_leave_run_agx(ext_last, cur_r, dummy_r0, cs);
        CHECK(cur_r == dummy_r0, "prefill_zc_leave_run_agx unconditionally restores m.R = r_orig");
        cudaStream_t mtp_s = nullptr;
        CHECK(cudaStreamCreateWithFlags(&mtp_s, cudaStreamNonBlocking) == cudaSuccess, "create mtp test stream");
        CHECK(prefill_order_mtp_prefill_agx(ext_last, cs, mtp_s, 0, 2048, 98304, err),
              "prefill_order_mtp_prefill_agx fast-paths p0+T <= first_needed");
        CHECK(prefill_order_mtp_prefill_agx(ext_last, cs, mtp_s, 98304, 2048, 98304, err),
              "prefill_order_mtp_prefill_agx GPU-event orders p0+T > first_needed");
        (void) cudaStreamDestroy(mtp_s);

        // ScopedAsyncSfxBuild mock overlap test
        struct MockSfx {
            bool reset_called = false;
            size_t prompt_len = 0;
            std::vector<int32_t> vals;
            void reset() { reset_called = true; vals.clear(); }
            bool sam_mode() const { return true; }
            void append(const int32_t* p, size_t n) { vals.assign(p, p + n); }
            void append(int32_t v) { vals.push_back(v); }
            void set_prompt_len(size_t n) { prompt_len = n; }
        } mock_sfx;
        std::vector<int64_t> mock_ids = {11, 22, 33, 44};
        ScopedAsyncSfxBuild sfx_async;
        sfx_async.start(mock_sfx, mock_ids);
        CHECK(sfx_async.join() && !sfx_async.join(), "ScopedAsyncSfxBuild::join returns true once then false");
        CHECK(mock_sfx.reset_called && mock_sfx.prompt_len == 4u &&
              mock_sfx.vals.size() == 4u && mock_sfx.vals[3] == 44,
              "ScopedAsyncSfxBuild populated mock sfx cleanly");

        // S3-B: Solo C1 In-Graph Adaptive Verify MoE Masking (batch_rec==false unblocked + exact host/GPU mirror)
        {
            unsetenv("STRATA_VERIFY_MOE_TRUNC_TAU");
            unsetenv("STRATA_GRAPH_KEY_COLLAPSE");
            reset_env_for_tests();
            const float p_test[7] = {0.90f, 0.80f, 0.50f, 0.25f, 0.50f, 0.50f, 0.50f};
            CHECK(solo_moe_trunc_active_len_agx(8, p_test, true) == 8,
                  "S3-B solo_moe_trunc_active_len_agx tau=0 default is no-op");
            setenv("STRATA_VERIFY_MOE_TRUNC_TAU", "0.12", 1);
            reset_env_for_tests();
            // cum probs: j=1: 0.90, j=2: 0.72, j=3: 0.36, j=4: 0.09 < 0.12 -> active_len == 4.
            CHECK(solo_moe_trunc_active_len_agx(8, p_test, true) == 4,
                  "S3-B solo_moe_trunc_active_len_agx cuts at exact first p_cum < 0.12 (active_len=4)");
            CHECK(solo_moe_trunc_active_len_agx(8, p_test, false) == 8,
                  "S3-B ineligible window (sfx/first/merged) leaves active_len untouched");
            CHECK(solo_moe_trunc_active_len_agx(2, p_test, true) == 2,
                  "S3-B T<=2 always keeps all rows");
            const float p_zero[4] = {0.0f, 0.50f, 0.10f, 0.10f};
            // Matches verifier_stage_moe_trunc_agx normalization: raw<=0 -> 1.0f, so j=1: 1.0, j=2: 0.5, j=3: 0.05 < 0.12 -> active_len=3
            CHECK(solo_moe_trunc_active_len_agx(5, p_zero, true) == 3,
                  "S3-B zero-prob normalization matches GPU verifier_stage_moe_trunc_agx bit-for-bit");

            ExtPtr<VerifierExt> vext;
            std::string verr;
            strata::core::WeightTable vwt;
            verifier_on_init_agx(vext, 0, 0, 10, vwt, verr);
            CHECK(verr.empty() && vext, "S3-B verifier_on_init_agx allocates mapped h_moe_trunc");
            CHECK(verifier_moe_trunc_desc_agx(vext, /*batch_rec=*/false, 8) != nullptr,
                  "S3-B verifier_moe_trunc_desc_agx unblocks solo C1 (batch_rec=false, T>1) when tau>0");
            CHECK(verifier_need_moe_trunc_agx(vext, /*batch_rec=*/false, 8),
                  "S3-B verifier_need_moe_trunc_agx allows solo C1 capture (T>2) when tau>0");
            CHECK(!verifier_need_moe_trunc_agx(vext, /*batch_rec=*/false, 2),
                  "S3-B verifier_need_moe_trunc_agx skips T<=2");
            solo_stage_moe_trunc_agx(vext, 8, p_test, true);
            solo_stage_moe_trunc_agx(vext, 8, p_test, false);  // disarms cleanly
            verifier_on_destroy_agx(vext);
            unsetenv("STRATA_VERIFY_MOE_TRUNC_TAU");
            reset_env_for_tests();
        }
    }

    // 5. STRATA_PF_ASYNC_CKPT=2 Stage-3 shadow + async final-stage assembly (part_mu unlocked before save)
    setenv("STRATA_PF_ASYNC_CKPT", "2", 1);
    reset_prefill_env_for_tests();
    CHECK(prefill_env().pf_async_ckpt_mode == 2 && prefill_env().pf_async_ckpt,
          "STRATA_PF_ASYNC_CKPT=2 parses mode=2");
    {
        strata::core::SessionState& work_s3 =
            prefill_working_session_agx(ext_last, real_ss, g, cs, true, /*is_intermediate=*/false, false);
        CHECK(&work_s3 != &real_ss && work_s3.gdn_state != real_ss.gdn_state,
              "STRATA_PF_ASYNC_CKPT=2 enables disjoint shadow state on final stage (is_intermediate=false)");

        std::mutex part_mu;
        std::map<int64_t, std::vector<strata::core::ConversationCheckpoint>> part_at;
        int64_t pp_next_check = 1024;
        std::string ckpt_why;
        bool mu_unlocked_in_cb = false;
        int assemble_calls = 0;
        {
            std::lock_guard<std::mutex> lk(part_mu);
            part_at[1024].resize(2);
            part_at[1024][0].ids.assign(1024, 7);
            part_at[1024][0].gdn.assign(64, 0x11u);
            part_at[512].resize(2);  // stale entry <= done must be erased
        }
        auto s3_cb = [&](int64_t done, std::string& e) -> bool {
            strata::core::ConversationCheckpoint part;
            part.ids.assign(static_cast<size_t>(done), 7);
            if (prefill_save_stage_ckpt_pinned_agx(ext_last, part, real_ss, g, 30, 40, done, e) != 1) return false;
            {
                std::unique_lock<std::mutex> lk(part_mu);
                part_at[done].resize(2);
                part_at[done][1] = std::move(part);
                lk.unlock();
                return prefill_assemble_final_stage_ckpt_agx(
                    part_mu, part_at, done, 2u,
                    [&](int64_t l_d, std::vector<strata::core::ConversationCheckpoint>* p_d) -> bool {
                        // Prove part_mu was released before checkpoint_at_fn.
                        std::unique_lock<std::mutex> try_lk(part_mu, std::try_to_lock);
                        mu_unlocked_in_cb = try_lk.owns_lock();
                        ++assemble_calls;
                        return l_d == 1024 && p_d != nullptr && p_d->size() == 2u && !(*p_d)[1].gdn.empty();
                    },
                    []() { return true; }, ckpt_why, pp_next_check, 2048, e);
            }
        };
        CHECK(prefill_final_stage_ckpt_agx(ext_last, 1024, cs, s3_cb, err,
                                           [](int64_t d) -> int64_t { return d == 1024 ? 2048 : 0; }),
              "prefill_final_stage_ckpt_agx mode=2 async submit ok");
        CHECK(prefill_on_drain_agx(ext_last, &real_ss, &g, cs, err, false),
              "Stage-3 mode=2 drain joins async final-stage worker cleanly");
        CHECK(assemble_calls == 1 && mu_unlocked_in_cb && pp_next_check == 2048 && part_at.empty(),
              "STRATA_PF_ASYNC_CKPT=2 assembled checkpoint off-thread with part_mu unlocked & pruned part_at");
    }

    // 6. Sm86PfHandoffWcChannel borrowed pinned slots (`ext_payload[0..1]`, +0 MiB extra cudaHostAlloc)
    {
        constexpr int64_t kMaxR = 64, kDim = 8192, kT = 37;
        const size_t slot_b = static_cast<size_t>(kMaxR) * static_cast<size_t>(kDim) * sizeof(float);
        void* hand[2] = {nullptr, nullptr};
        CHECK(cudaHostAlloc(&hand[0], slot_b, cudaHostAllocPortable) == cudaSuccess &&
              cudaHostAlloc(&hand[1], slot_b, cudaHostAllocPortable) == cudaSuccess,
              "alloc borrowed upstream m.hand[0..1] pinned slots");
        std::memset(hand[0], 0x5Au, 64);
        std::memset(hand[1], 0xA5u, 64);

        Sm86PfHandoffConfig wcfg{};
        wcfg.mode = Sm86PfHandoffWcMode::kExactFp32;
        wcfg.transport = Sm86PfHandoffTransport::kPipelinedDma;
        wcfg.max_rows = kMaxR;
        wcfg.dim = kDim;
        wcfg.n_slices = 4;
        wcfg.use_wc_host = false;
        wcfg.prod_dev = 0;
        wcfg.cons_dev = 0;
        wcfg.ext_payload[0] = hand[0];
        wcfg.ext_payload[1] = hand[1];
        wcfg.ext_payload_bytes = slot_b;

        Sm86PfHandoffWcChannel chan;
        CHECK(chan.init(wcfg), "Sm86PfHandoffWcChannel init with borrowed ext_payload[0..1] ok");
        const size_t xfer_elems = static_cast<size_t>(kT) * static_cast<size_t>(kDim);
        std::vector<float> h_src(xfer_elems), h_dst(xfer_elems, 0.0f);
        for (size_t i = 0; i < xfer_elems; ++i) h_src[i] = static_cast<float>((static_cast<int>(i % 251) - 125) * 0.03125f);
        float *d_src = nullptr, *d_dst = nullptr;
        CHECK(cudaMalloc(&d_src, xfer_elems * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&d_dst, xfer_elems * sizeof(float)) == cudaSuccess,
              "alloc borrowed handoff GPU test buffers");
        CHECK(cudaMemcpy(d_src, h_src.data(), xfer_elems * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
              "h2d borrowed handoff src");
        cudaStream_t cons_cs = nullptr;
        CHECK(cudaStreamCreateWithFlags(&cons_cs, cudaStreamNonBlocking) == cudaSuccess, "create cons_cs");
        int slot = -1;
        uint32_t gen = 0;
        CHECK(chan.enqueue_send(d_src, kT, cs, slot, gen), "borrowed handoff enqueue_send ok");
        CHECK(chan.enqueue_recv(d_dst, kT, slot, gen, cons_cs, true), "borrowed handoff enqueue_recv ok");
        CHECK(cudaStreamSynchronize(cs) == cudaSuccess && cudaStreamSynchronize(cons_cs) == cudaSuccess,
              "sync borrowed handoff streams");
        CHECK(chan.fault_flag() == 0u, "borrowed handoff fault_flag == 0");
        CHECK(cudaMemcpy(h_dst.data(), d_dst, xfer_elems * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
              "d2h borrowed handoff dst");
        CHECK(std::memcmp(h_src.data(), h_dst.data(), xfer_elems * sizeof(float)) == 0,
              "borrowed handoff 0-ULP memcmp==0 round-trip");
        chan.destroy();
        // Verify borrowed pointers were NOT freed by chan.destroy(): still writable & cleanly freed by owner.
        reinterpret_cast<uint8_t*>(hand[0])[0] = 0x33u;
        reinterpret_cast<uint8_t*>(hand[1])[0] = 0x44u;
        CHECK(reinterpret_cast<uint8_t*>(hand[0])[0] == 0x33u &&
              reinterpret_cast<uint8_t*>(hand[1])[0] == 0x44u,
              "borrowed ext_payload[0..1] remain valid after Sm86PfHandoffWcChannel::destroy()");
        (void) cudaStreamDestroy(cons_cs);
        (void) cudaFree(d_src);
        (void) cudaFree(d_dst);
        CHECK(cudaFreeHost(hand[0]) == cudaSuccess && cudaFreeHost(hand[1]) == cudaSuccess,
              "owner cudaFreeHost on borrowed slots succeeds cleanly without double-free");
    }

    prefill_on_destroy_agx(ext_last);
    prefill_on_destroy_agx(ext);
    (void) cudaStreamDestroy(cs);
    (void) cudaFree(real_ss.gdn_state);
    (void) cudaFree(real_ss.ple_hist);
    for (void* p : qsa_allocs) (void) cudaFree(p);
    unsetenv("STRATA_PF_ASYNC_CKPT");
    reset_env_for_tests();
    reset_prefill_env_for_tests();
    std::printf("[PASS] Async stage checkpoint GPU test (2x4 MiB pinned ring memcmp==0 vs upstream, boundary gate, cancel/commit drain, clean teardown)\n");
}

void test_graph_collapse_dc_direct_and_moe_depth() {
    using namespace strata::agx;
    namespace ps = strata::program::piped_spec;

    // 1. STRATA_GRAPH_KEY_COLLAPSE=1: save_bm_ {hbase, S, 'SAVE'} key collapse & commit_bm_ hbase->0
    unsetenv("STRATA_GRAPH_KEY_COLLAPSE");
    unsetenv("STRATA_DC_DIRECT_WRITE");
    unsetenv("STRATA_DEC_ASYNC_BARRIER_OPT");
    reset_env_for_tests();
    const std::vector<int> dkey_a = {32, 0, 0, 1, 1};
    const std::vector<int> dkey_b = {32, 4, 4, 5, 5};
    CHECK(verifier_save_bkey_agx(dkey_a, 32, 4) == dkey_a, "save_bkey unchanged when graph_collapse=0");
    CHECK(!env().dc_direct_write, "STRATA_DC_DIRECT_WRITE defaults to OFF (0)");

    setenv("STRATA_GRAPH_KEY_COLLAPSE", "1", 1);
    reset_env_for_tests();
    const auto skey_a = verifier_save_bkey_agx(dkey_a, 32, 4);
    const auto skey_b = verifier_save_bkey_agx(dkey_b, 32, 4);
    CHECK(skey_a == skey_b && skey_a.size() == 3u && skey_a[0] == 32 && skey_a[1] == 4 && skey_a[2] == 0x53415645,
          "save_bkey collapses distinct slot permutations sharing (hbase, S) into disjoint 'SAVE' key");
    CHECK(skey_a != dkey_a && skey_a != dkey_b, "collapsed save_bkey never collides with dcommit_bm_ dkey");

    // 2. STRATA_DC_DIRECT_WRITE=1: bkey isolation (even with graph_collapse=0), stage-local ptrs, & fused-save short-circuit
    unsetenv("STRATA_GRAPH_KEY_COLLAPSE");
    setenv("STRATA_DC_DIRECT_WRITE", "1", 1);
    setenv("STRATA_DEC_ASYNC_BARRIER_OPT", "1", 1);
    reset_env_for_tests();
    ExtPtr<VerifierExt> null_ext;
    std::vector<int> k_def_dw = {32, 1, 0, 1};
    std::vector<int> k_non_dw = {32, 1, 0, 1};
    verifier_collapse_bkey_agx(null_ext, k_def_dw, 2, true, true, false);
    verifier_collapse_bkey_agx(null_ext, k_non_dw, 2, true, false, false);
    CHECK(k_def_dw.size() == 5u && k_def_dw.back() == 0x44434457 && k_def_dw[0] == 32,
          "dc_direct_write tags deferred exec bkey with 'DCDW' while preserving hbase=32");
    CHECK(k_non_dw.size() == 4u && k_def_dw != k_non_dw,
          "dc_direct_write deferred exec bkey is disjoint from non-deferred exec bkey");

    strata::core::ModelGeometry g{};
    g.n_layers = 40;
    g.qsa_interval = 4;  // layers 3,7,11,15,19,... are QSA -> [0,10): 2 QSA (3,7), 8 GDN.
    auto* const dummy_qkv  = reinterpret_cast<float*>(static_cast<uintptr_t>(0x10000000u));
    auto* const dummy_h    = reinterpret_cast<float*>(static_cast<uintptr_t>(0x20000000u));
    auto* const dummy_gate = reinterpret_cast<float*>(static_cast<uintptr_t>(0x30000000u));
    auto* const dummy_beta = reinterpret_cast<float*>(static_cast<uintptr_t>(0x40000000u));
    auto* const dummy_idx  = reinterpret_cast<float*>(static_cast<uintptr_t>(0x50000000u));
    auto* const dummy_hist = reinterpret_cast<float*>(static_cast<uintptr_t>(0x60000000u));
    const auto ctx_ok = verifier_make_dc_direct_ctx_agx(
        g, 10, 20, /*batch_rec=*/true, /*staging_deferred=*/true, /*dc_rows=*/128, /*row_base=*/32, /*T=*/18,
        dummy_qkv, dummy_h, dummy_gate, dummy_beta, dummy_idx, dummy_hist);
    CHECK(ctx_ok.active && ctx_ok.g0 == 8 && ctx_ok.q0 == 2 && ctx_ok.row_base == 32,
          "dc_direct ctx computes exact stage-local g0=8, q0=2 for stage [10, 20)");
    float *pq = nullptr, *ph = nullptr, *pg = nullptr, *pb = nullptr, *pi = nullptr;
    verifier_dc_direct_gdn_ptrs_agx(ctx_ok, /*gi=*/10, /*C=*/16, /*HV=*/4, pq, ph, pg, pb);
    CHECK(pq == dummy_qkv + ((10 - 8) * 128 + 32) * 16 && pg == dummy_gate + ((10 - 8) * 128 + 32) * 4,
          "dc_direct GDN ptrs land at exact stage-local (gi - g0)*dc_rows + row_base offset");
    verifier_dc_direct_qsa_ptr_agx(ctx_ok, /*qi=*/4, /*ID=*/8, pi);
    CHECK(pi == dummy_idx + ((4 - 2) * 128 + 32) * 8,
          "dc_direct QSA ptr lands at exact stage-local (qi - q0)*dc_rows + row_base offset");
    auto* const fallback_hist = reinterpret_cast<float*>(static_cast<uintptr_t>(0x70000000u));
    CHECK(verifier_dc_direct_hist_ptr_agx(ctx_ok, true, 64, fallback_hist) == dummy_hist + 32 * 64 &&
          verifier_dc_direct_hist_ptr_agx(ctx_ok, false, 64, fallback_hist) == fallback_hist,
          "dc_direct PLE hist_snap routes only on PLE stage");
    // Bounds guard fail-closed when row_base + T > dc_rows or !staging_deferred
    const auto ctx_oob = verifier_make_dc_direct_ctx_agx(
        g, 10, 20, true, true, 48, 32, 18, dummy_qkv, dummy_h, dummy_gate, dummy_beta, dummy_idx, dummy_hist);
    const auto ctx_nodef = verifier_make_dc_direct_ctx_agx(
        g, 10, 20, true, false, 128, 32, 18, dummy_qkv, dummy_h, dummy_gate, dummy_beta, dummy_idx, dummy_hist);
    CHECK(!ctx_oob.active && !ctx_nodef.active, "dc_direct fails closed on OOB or non-deferred");
    // Short-circuit: returns true immediately with nullptr pointers (0 kernel launches, never clobbers dc_*)
    CHECK(verifier_try_fused_dc_save_agx(null_ext, g, 10, 20, 128, 32, 32, 18, false,
                                         nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                         nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr),
          "verifier_try_fused_dc_save_agx returns true with 0 launches under STRATA_DC_DIRECT_WRITE=1");

    // 3. Calibrated MoE Marginal-Utility + EMA + Hysteresis Depth Scheduler & Graph-Key Bucket Quantization
    CHECK(ps::kAdaptiveMaxMtpDrafts == 5, "kAdaptiveMaxMtpDrafts raised to 5");
    CHECK(ps::piped_grace_stall_threshold_ms(1, 5, true) == 0.0, "solo C1 grace threshold == 0.0 (never cancels)");
    CHECK(std::fabs(ps::piped_grace_stall_threshold_ms(6, 3, true) - 1.5) < 1e-6, "multi-slot adaptive grace scales 0.5*pm_drafts");
    const auto s_c1_wt32 = ps::compute_adaptive_piped_schedule(1, 1, 1, 5, 5, 32, true, true);
    CHECK(s_c1_wt32.pm_drafts == 5, "WT=32 solo C1 reaches adaptive pm_drafts=5 (T=6)");
    const auto s_c4_wt32 = ps::compute_adaptive_piped_schedule(4, 1, 1, 5, 5, 32, true, true);
    CHECK(s_c4_wt32.pm_drafts == 4, "WT=32 c=4 reaches adaptive pm_drafts=4 (T=5)");

    ps::AdaptiveDepthEmaState ema{};
    // Ratio-of-sums proof: one 0/1 tail round after a 20/24 batch must NOT collapse ema_accept_rate.
    ema.observe_verdict(24, 20);
    const double after_batch = ema.ema_accept_rate;
    ema.observe_verdict(1, 0);
    CHECK(after_batch > 0.78 && ema.ema_accept_rate > 0.74,
          "AdaptiveDepthEmaState uses decaying ratio-of-sums (1-draft tail miss cannot slam EMA by 25%)");
    ema.reset();
    const int k_c1_hi = ps::compute_calibrated_moe_pm_drafts(1, 1, 1, 1, 5, 32, 0.85, &ema);
    CHECK(k_c1_hi >= 4, "high-acceptance C1 selects deep drafting (>=4)");
    // Single low round during <think> must NOT collapse C1 below floor=3 (hysteresis + C1 floor)
    const int k_c1_dip1 = ps::compute_calibrated_moe_pm_drafts(1, 1, 1, 1, 5, 32, 0.45, &ema);
    CHECK(k_c1_dip1 == k_c1_hi, "single dip round held steady by hysteresis (no graph thrash)");
    const int k_c1_dip2 = ps::compute_calibrated_moe_pm_drafts(1, 1, 1, 1, 5, 32, 0.45, &ema);
    CHECK(k_c1_dip2 >= 3, "C1 <think> protection maintains >= 3 drafts when alpha >= 0.40");

    // Canonical SAM bucket quantization: snaps 4 -> 3, preserves 5 -> 5, never exceeds available sam_n
    CHECK(ps::quantize_sam_bucket_drafts(4, 1, 5) == 3 &&
          ps::quantize_sam_bucket_drafts(5, 1, 5) == 5 &&
          ps::quantize_sam_bucket_drafts(2, 1, 5) == 1 &&
          ps::quantize_sam_bucket_drafts(4, 2, 5) == 3,
          "quantize_sam_bucket_drafts snaps ragged SAM widths into discrete {base, 3, 5} buckets");

    ps::RaggedSlotInput qin[2]{};
    qin[0].slot_id = 0; qin[0].active = true; qin[0].room = 5; qin[0].mtp_ready = true; qin[0].mtp_n = 1;
    qin[0].sam_hit = true; qin[0].sam_n = 4; qin[0].sam_lcs = 10;
    qin[1].slot_id = 1; qin[1].active = true; qin[1].room = 5; qin[1].mtp_ready = true; qin[1].mtp_n = 1;
    const auto qplan = ps::pack_ragged_piped_group(qin, 2, 1, 5, 32, 6, true, /*graph_key_collapse=*/true);
    CHECK(qplan.slots[0].use_sam && qplan.slots[0].draft_count == 3 && qplan.slots[1].draft_count == 1,
          "pack_ragged_piped_group(graph_key_collapse=true) snaps SAM=4 -> bucket 3 without padding non-SAM slot");

    // 4. Strict C1 guard on wide/merged sidecar & GroupMtpStageState::submit_wide_group
    setenv("STRATA_MTP_CHAIN_WIDE", "1", 1);
    setenv("STRATA_MTP_MERGED_CATCHUP_DRAFT", "1", 1);
    reset_env_for_tests();
    strata::core::MtpDrafter::BatchSlotDraft solo_item{};
    CHECK(!mtp_merged_or_wide_slots_needed_agx(&solo_item, 1),
          "C1 guard: n_items=1 never hijacked by wide/merged sidecar");
    MtpWideSlotJob solo_job{};
    GroupMtpStageState uninit_grp{};
    std::string werr;
    CHECK(!uninit_grp.submit_wide_group(0, 0, nullptr, &solo_job, 1, 3, werr),
          "C1 guard: submit_wide_group rejects n_jobs=1");

    unsetenv("STRATA_MTP_CHAIN_WIDE");
    unsetenv("STRATA_MTP_MERGED_CATCHUP_DRAFT");
    unsetenv("STRATA_DC_DIRECT_WRITE");
    unsetenv("STRATA_DEC_ASYNC_BARRIER_OPT");
    unsetenv("STRATA_GRAPH_KEY_COLLAPSE");
    reset_env_for_tests();
    std::printf("[PASS] Cascade Unit Suite: GraphCollapse CAP=96/save_bkey, DC_DIRECT_WRITE, MoE EMA depth & SAM bucketing\n");
}

void test_green_ctx_pp4_separate_graph_gpu(bool quick_mode) {
    using namespace strata::agx;
    using namespace strata::core;

    // 1. Pure SM partition planning checks (both 128-SM Ada and 82-SM Ampere non-multiple-of-8)
    {
        const auto p128 = plan_disjoint_split(128, 32, 8);
        CHECK(p128.valid && p128.prefill_sms == 32 && p128.decode_sms == 96,
              "plan_disjoint_split(128, 32, 8) -> 32 PF + 96 DEC");
        const auto p82 = plan_disjoint_split(82, 12, 8);
        CHECK(p82.valid && p82.prefill_sms == 16 && p82.decode_sms == 66,
              "plan_disjoint_split(82, 12, 8) -> 16 PF + 66 rem (driver aligns decode to 64)");
    }

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) {
        (void) cudaGetLastError();
        std::printf("[PASS] Multi-stage CUDA Green Context test (CPU planning only, no CUDA device)\n");
        return;
    }
    CHECK(cudaSetDevice(0) == cudaSuccess, "set dev 0 for Green Context GPU test");
    cudaDeviceProp prop{};
    CHECK(cudaGetDeviceProperties(&prop, 0) == cudaSuccess, "query device props for Green Context test");
    const int req_pf_sms = (prop.multiProcessorCount >= 100) ? 32 : 16;

    // 2. Duplicate-device guard on GreenPartitionPoolAgx fails closed cleanly & default-off pool stays inactive
    {
        GreenPartitionPoolAgx default_pool;
        CHECK(!default_pool.active() && default_pool.size() == 0u &&
              default_pool.stage_partition(0) == nullptr &&
              default_pool.partition_for_device(0) == nullptr &&
              default_pool.prefill_cs(0) == nullptr &&
              default_pool.prefill_side(0) == nullptr,
              "default GreenPartitionPoolAgx is inactive (safe default-off no-op)");
        GreenPartitionPoolAgx dup_pool;
        std::string dup_err;
        CHECK(!dup_pool.init({0, 0}, req_pf_sms, 512, dup_err) && !dup_pool.active(),
              "GreenPartitionPoolAgx rejects duplicate device split cleanly");
    }

    // 3. Real GPU GreenPartitionPoolAgx init + read back actual SM counts + test CUDA 12.4 fallback
    GreenPartitionPoolAgx pool;
    std::string gerr;
    if (!pool.init({0}, req_pf_sms, 512, gerr)) {
        std::printf("[SKIP] Green Context hardware partition unavailable on GPU 0 (%s)\n", gerr.c_str());
        return;
    }
    CHECK(pool.active() && pool.size() == 1u, "GreenPartitionPoolAgx active with 1 stage");
    const GreenPartition* gp = pool.stage_partition(0);
    CHECK(gp != nullptr && gp->active() && gp->prefill_sms() > 0 && gp->decode_sms() > 0 &&
          gp->prefill_sms() + gp->decode_sms() <= gp->total_sms(),
          "GreenPartition readback reports valid disjoint prefill+decode SM counts");
    CHECK(pool.partition_for_device(0) == gp && pool.partition_for_device(99) == nullptr,
          "partition_for_device lookup accurate");

    cudaStream_t pf_s = static_cast<cudaStream_t>(pool.prefill_cs(0));
    cudaStream_t pf_side = static_cast<cudaStream_t>(pool.prefill_side(0));
    cudaStream_t dec_s = static_cast<cudaStream_t>(pool.ensure_decode_stream(0));
    CHECK(pf_s != nullptr && pf_side != nullptr && dec_s != nullptr,
          "GreenPartitionPoolAgx created non-null prefill & decode Green Context streams");

    // Verify CUDA 12.4 cuCtxFromGreenCtx + RAII Push/Pop fallback symbols & real round-trip execution
    CHECK(green_ctx_has_124_fallback_agx(), "CUDA 12.4 Green Context fallback API loaded");
    {
        std::string err124;
        CHECK(green_ctx_test_124_stream_roundtrip_agx(0, req_pf_sms, err124),
              ("CUDA 12.4 cuCtxFromGreenCtx stream fallback roundtrip failed: " + err124).c_str());
        cudaStream_t dec_s2 = nullptr;
        CHECK(gp->create_decode_stream(&dec_s2, 0) && dec_s2 != nullptr,
              "GreenPartition::create_decode_stream succeeds");
        (void) cudaStreamDestroy(dec_s2);
    }

    // 4. Separate-Graph CUDA Green Context Silicon Proof:
    //    Capture & replay a Decode GEMM CUDA Graph on the Decode Green Context concurrently while
    //    heavy Prefill GEMM saturates the Prefill Green Context (0 hangs, memcmp==0)
    //    `--quick` uses 512^3 x 6 for bounded compute-sanitizer racecheck/synccheck/initcheck runs.
    const int kDecM = 16, kDecN = quick_mode ? 512 : 2048, kDecK = quick_mode ? 512 : 2048;
    const int kPfM = quick_mode ? 512 : 2048, kPfN = quick_mode ? 512 : 2048, kPfK = quick_mode ? 512 : 2048;
    const int kIters = quick_mode ? 6 : 60;

    float *d_da = nullptr, *d_db = nullptr, *d_dc_ref = nullptr, *d_dc_out = nullptr;
    float *d_pa = nullptr, *d_pb = nullptr, *d_pc = nullptr;
    CHECK(cudaMalloc(&d_da, size_t(kDecM) * kDecK * sizeof(float)) == cudaSuccess &&
          cudaMalloc(&d_db, size_t(kDecK) * kDecN * sizeof(float)) == cudaSuccess &&
          cudaMalloc(&d_dc_ref, size_t(kDecM) * kDecN * sizeof(float)) == cudaSuccess &&
          cudaMalloc(&d_dc_out, size_t(kDecM) * kDecN * sizeof(float)) == cudaSuccess &&
          cudaMalloc(&d_pa, size_t(kPfM) * kPfK * sizeof(float)) == cudaSuccess &&
          cudaMalloc(&d_pb, size_t(kPfK) * kPfN * sizeof(float)) == cudaSuccess &&
          cudaMalloc(&d_pc, size_t(kPfM) * kPfN * sizeof(float)) == cudaSuccess,
          "alloc Green Context GEMM buffers");

    std::vector<float> h_da(size_t(kDecM) * kDecK), h_db(size_t(kDecK) * kDecN);
    for (size_t i = 0; i < h_da.size(); ++i) h_da[i] = static_cast<float>((i % 37) - 18) * 0.01f;
    for (size_t i = 0; i < h_db.size(); ++i) h_db[i] = static_cast<float>((i % 29) - 14) * 0.01f;
    CHECK(cudaMemcpy(d_da, h_da.data(), h_da.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
          cudaMemcpy(d_db, h_db.data(), h_db.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
          cudaMemset(d_dc_ref, 0, size_t(kDecM) * kDecN * sizeof(float)) == cudaSuccess &&
          cudaMemset(d_dc_out, 0, size_t(kDecM) * kDecN * sizeof(float)) == cudaSuccess &&
          cudaMemset(d_pa, 0x3C, size_t(kPfM) * kPfK * sizeof(float)) == cudaSuccess &&
          cudaMemset(d_pb, 0x3C, size_t(kPfK) * kPfN * sizeof(float)) == cudaSuccess &&
          cudaMemset(d_pc, 0, size_t(kPfM) * kPfN * sizeof(float)) == cudaSuccess,
          "init Green Context GEMM buffers");

    cudaStream_t pri_dec = nullptr, pri_pf = nullptr;
    CHECK(cudaStreamCreateWithFlags(&pri_dec, cudaStreamNonBlocking) == cudaSuccess &&
          cudaStreamCreateWithFlags(&pri_pf, cudaStreamNonBlocking) == cudaSuccess,
          "create primary-ctx comparison streams");

    // Separate cuBLAS handles per context/stream (strictly zero cross-context handle sharing)
    cublasHandle_t h_pri_dec = nullptr, h_pri_pf = nullptr, h_g_dec = nullptr, h_g_pf = nullptr;
    CHECK(cublasCreate(&h_pri_dec) == CUBLAS_STATUS_SUCCESS &&
          cublasCreate(&h_pri_pf) == CUBLAS_STATUS_SUCCESS &&
          cublasCreate(&h_g_dec) == CUBLAS_STATUS_SUCCESS &&
          cublasCreate(&h_g_pf) == CUBLAS_STATUS_SUCCESS,
          "create dedicated cuBLAS handles");
    CHECK(cublasSetStream(h_pri_dec, pri_dec) == CUBLAS_STATUS_SUCCESS &&
          cublasSetStream(h_pri_pf, pri_pf) == CUBLAS_STATUS_SUCCESS &&
          cublasSetStream(h_g_dec, dec_s) == CUBLAS_STATUS_SUCCESS &&
          cublasSetStream(h_g_pf, pf_s) == CUBLAS_STATUS_SUCCESS,
          "bind cuBLAS handles to streams");

    const float alpha = 1.0f, beta = 0.0f;
    // Warm up cuBLAS handles outside graph capture
    CHECK(cublasSgemm(h_pri_dec, CUBLAS_OP_N, CUBLAS_OP_N, kDecN, kDecM, kDecK,
                      &alpha, d_db, kDecN, d_da, kDecK, &beta, d_dc_ref, kDecN) == CUBLAS_STATUS_SUCCESS &&
          cudaStreamSynchronize(pri_dec) == cudaSuccess,
          "solo reference Decode GEMM ok");
    CHECK(cublasSgemm(h_g_dec, CUBLAS_OP_N, CUBLAS_OP_N, kDecN, kDecM, kDecK,
                      &alpha, d_db, kDecN, d_da, kDecK, &beta, d_dc_out, kDecN) == CUBLAS_STATUS_SUCCESS &&
          cudaStreamSynchronize(dec_s) == cudaSuccess,
          "GreenCtx Decode GEMM warmup ok");
    CHECK(cublasSgemm(h_pri_pf, CUBLAS_OP_N, CUBLAS_OP_N, kPfN, kPfM, kPfK,
                      &alpha, d_pb, kPfN, d_pa, kPfK, &beta, d_pc, kPfN) == CUBLAS_STATUS_SUCCESS &&
          cublasSgemm(h_g_pf, CUBLAS_OP_N, CUBLAS_OP_N, kPfN, kPfM, kPfK,
                      &alpha, d_pb, kPfN, d_pa, kPfK, &beta, d_pc, kPfN) == CUBLAS_STATUS_SUCCESS &&
          cudaDeviceSynchronize() == cudaSuccess,
          "Prefill GEMM warmup ok");

    std::vector<float> ref_out(size_t(kDecM) * kDecN), got_out(size_t(kDecM) * kDecN);
    CHECK(cudaMemcpy(ref_out.data(), d_dc_ref, ref_out.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
          "copy solo reference output");

    // Capture separate CUDA Graphs on Primary Decode stream and Green Decode stream
    auto capture_dec_graph = [&](cublasHandle_t h, cudaStream_t s, cudaGraphExec_t& exec_out) -> bool {
        cudaGraph_t gr = nullptr;
        if (cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return false;
        const cublasStatus_t st = cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, kDecN, kDecM, kDecK,
                                              &alpha, d_db, kDecN, d_da, kDecK, &beta, d_dc_out, kDecN);
        const cudaError_t ce = cudaStreamEndCapture(s, &gr);
        if (st != CUBLAS_STATUS_SUCCESS || ce != cudaSuccess || gr == nullptr) {
            if (gr) (void) cudaGraphDestroy(gr);
            return false;
        }
        const cudaError_t ie = cudaGraphInstantiate(&exec_out, gr, nullptr, nullptr, 0);
        (void) cudaGraphDestroy(gr);
        return ie == cudaSuccess && exec_out != nullptr;
    };

    cudaGraphExec_t pri_exec = nullptr, green_exec = nullptr;
    CHECK(capture_dec_graph(h_pri_dec, pri_dec, pri_exec), "capture primary-ctx Decode CUDA Graph");
    CHECK(capture_dec_graph(h_g_dec, dec_s, green_exec), "capture GreenCtx Decode CUDA Graph (0 cross-ctx edges)");

    auto measure_latencies = [&](cudaGraphExec_t exec, cudaStream_t dec_stream,
                                 cublasHandle_t pf_h, cudaStream_t pf_stream,
                                 bool contend, bool verify_every_iter) -> std::pair<double, double> {
        std::vector<double> us;
        us.reserve(kIters);
        for (int it = 0; it < kIters; ++it) {
            if (contend) {
                // Keep competing heavy prefill GEMM active on the prefill stream
                (void) cublasSgemm(pf_h, CUBLAS_OP_N, CUBLAS_OP_N, kPfN, kPfM, kPfK,
                                   &alpha, d_pb, kPfN, d_pa, kPfK, &beta, d_pc, kPfN);
            }
            if (verify_every_iter) {
                CHECK(cudaMemsetAsync(d_dc_out, 0, got_out.size() * sizeof(float), dec_stream) == cudaSuccess,
                      "zero output before GreenCtx Decode graph replay");
            }
            const auto t0 = std::chrono::steady_clock::now();
            CHECK(cudaGraphLaunch(exec, dec_stream) == cudaSuccess &&
                  cudaStreamSynchronize(dec_stream) == cudaSuccess,
                  "Decode graph replay clean");
            const double dt_us = std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - t0).count();
            us.push_back(dt_us);
            if (verify_every_iter) {
                CHECK(cudaMemcpy(got_out.data(), d_dc_out, got_out.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                      "read back GreenCtx Decode graph output");
                CHECK(std::memcmp(got_out.data(), ref_out.data(), ref_out.size() * sizeof(float)) == 0,
                      "GreenCtx Decode graph replay memcmp==0 (0-ULP) under heavy concurrent prefill");
            }
        }
        if (contend) (void) cudaStreamSynchronize(pf_stream);
        std::sort(us.begin(), us.end());
        return {us[us.size() / 2], us[(us.size() * 99) / 100]};
    };

    const auto solo_lat = measure_latencies(pri_exec, pri_dec, h_pri_pf, pri_pf, false, false);
    const auto pri_cont_lat = measure_latencies(pri_exec, pri_dec, h_pri_pf, pri_pf, true, false);
    const auto green_cont_lat = measure_latencies(green_exec, dec_s, h_g_pf, pf_s, true, true);

    // 5. Verify Prefill G3 + active-decode gate & green stream enter/leave guard on PrefillExt
    {
        const strata::core::WeightTable dummy_wt{};
        ExtPtr<PrefillExt> pf_ext;
        std::string pe;
        prefill_on_init_agx(pf_ext, 0, 0, 10, dummy_wt, 2048, pe);
        CHECK(pe.empty() && pf_ext != nullptr, "init PrefillExt for G3 gate check");
        prefill_bind_green_streams_agx(pf_ext, static_cast<void*>(pf_s), static_cast<void*>(pf_side), 512);
        void* out_cs = nullptr;
        void* out_side = nullptr;
        CHECK(!prefill_enter_green_run_agx(pf_ext, 4096, /*decode_active=*/false, static_cast<void*>(pri_pf), out_cs, out_side),
              "solo prefill (decode_active=false, n=4096) stays on 100% full-GPU default stream");
        CHECK(!prefill_enter_green_run_agx(pf_ext, 256, /*decode_active=*/true, static_cast<void*>(pri_pf), out_cs, out_side),
              "G3 gate keeps small prompt (decode_active=true, 256 < 512) on default full-GPU stream");
        CHECK(prefill_enter_green_run_agx(pf_ext, 1024, /*decode_active=*/true, static_cast<void*>(pri_pf), out_cs, out_side) &&
              out_cs == static_cast<void*>(pf_s) && out_side == static_cast<void*>(pf_side),
              "G3 gate routes large concurrent prompt (decode_active=true, 1024 >= 512) onto Green Context prefill streams");
        CHECK(prefill_leave_green_run_agx(pf_ext, out_cs) == static_cast<void*>(pri_pf),
              "green run exit restores default stream cleanly");

        // 6. admission-guard 3-Leak Isolation Verification:
        //    (a) MtpDrafter::set_green_ctx default-null + binding
        //    (b) Prefill::set_green_ctx + create_aux_prefill_stream (prefill green ctx + fallback + destroy)
        //    (c) Dynamic per-chunk share_blocked + prefill_sync_green_chunk_agx transitions (no stale lock)
        {
            strata::core::MtpDrafter dummy_mtp;
            CHECK(dummy_mtp.green_ctx() == nullptr, "MtpDrafter green_ctx defaults to nullptr (default OFF)");
            dummy_mtp.set_green_ctx(gp);
            CHECK(dummy_mtp.green_ctx() == gp, "MtpDrafter::set_green_ctx binds active GreenPartition");
            dummy_mtp.set_green_ctx(nullptr);
            CHECK(dummy_mtp.green_ctx() == nullptr, "MtpDrafter::set_green_ctx clears cleanly");
        }
        {
            strata::prefill::Prefill dummy_pf;
            CHECK(dummy_pf.green_ctx() == nullptr, "Prefill green_ctx defaults to nullptr (default OFF)");
            dummy_pf.set_green_ctx(gp);
            CHECK(dummy_pf.green_ctx() == gp, "Prefill::set_green_ctx binds active GreenPartition");
            prefill_bind_green_partition_agx(pf_ext, gp);

            void* aux_green = nullptr;
            bool used_green = false;
            CHECK(strata::prefill::Prefill::create_aux_prefill_stream(gp, 0, &aux_green, &used_green) &&
                  aux_green != nullptr && used_green,
                  "create_aux_prefill_stream binds ex_stream/aux stream to prefill Green Context");
            uint8_t* d_aux = nullptr;
            uint8_t h_aux[64] = {};
            cudaStream_t s_aux = reinterpret_cast<cudaStream_t>(aux_green);
            CHECK(cudaMalloc(&d_aux, sizeof(h_aux)) == cudaSuccess &&
                  cudaMemsetAsync(d_aux, 0x5A, sizeof(h_aux), s_aux) == cudaSuccess &&
                  cudaMemcpyAsync(h_aux, d_aux, sizeof(h_aux), cudaMemcpyDeviceToHost, s_aux) == cudaSuccess &&
                  cudaStreamSynchronize(s_aux) == cudaSuccess &&
                  h_aux[0] == 0x5Au && h_aux[63] == 0x5Au,
                  "aux prefill Green Context stream executes async work bit-exact");
            if (d_aux != nullptr) (void) cudaFree(d_aux);
            CHECK(cudaStreamDestroy(s_aux) == cudaSuccess, "aux prefill Green Context stream destroys cleanly");

            // Inactive / null partition falls back cleanly to primary-context stream
            GreenPartition inactive_gp;
            void* aux_pri = nullptr;
            bool used_green_pri = true;
            CHECK(strata::prefill::Prefill::create_aux_prefill_stream(&inactive_gp, 0, &aux_pri, &used_green_pri) &&
                  aux_pri != nullptr && !used_green_pri,
                  "create_aux_prefill_stream falls back cleanly to primary ctx when GreenPartition inactive");
            CHECK(cudaStreamDestroy(reinterpret_cast<cudaStream_t>(aux_pri)) == cudaSuccess,
                  "fallback primary-ctx aux stream destroys cleanly");

            void* aux_null = nullptr;
            bool used_green_null = true;
            CHECK(strata::prefill::Prefill::create_aux_prefill_stream(nullptr, 0, &aux_null, &used_green_null) &&
                  aux_null != nullptr && !used_green_null,
                  "create_aux_prefill_stream falls back cleanly when GreenPartition is nullptr");
            CHECK(cudaStreamDestroy(reinterpret_cast<cudaStream_t>(aux_null)) == cudaSuccess,
                  "null-partition fallback aux stream destroys cleanly");
        }
        {
            const bool prev_blocked = strata::prefill::Prefill::share_blocked();
            strata::prefill::Prefill::set_share_blocked(false);
            CHECK(!strata::prefill::Prefill::share_blocked(), "share_blocked cleared to false");
            strata::prefill::Prefill::set_share_blocked(true);
            CHECK(strata::prefill::Prefill::share_blocked(), "share_blocked transitions false -> true");

            void* dyn_cs = nullptr;
            void* dyn_side = nullptr;
            CHECK(prefill_sync_green_chunk_agx(pf_ext, 2048, /*decode_active=*/false, static_cast<void*>(pri_pf), dyn_cs, dyn_side) == 0,
                  "sync_green_chunk stays on primary ctx when decode_active=false");
            CHECK(prefill_sync_green_chunk_agx(pf_ext, 256, /*decode_active=*/true, static_cast<void*>(pri_pf), dyn_cs, dyn_side) == 0,
                  "sync_green_chunk respects G3 min_tokens gate before entering green");
            CHECK(prefill_sync_green_chunk_agx(pf_ext, 2048, /*decode_active=*/true, static_cast<void*>(pri_pf), dyn_cs, dyn_side) == 1 &&
                  dyn_cs == static_cast<void*>(pf_s) && dyn_side == static_cast<void*>(pf_side),
                  "sync_green_chunk enters Green Context dynamically when decode becomes active");
            CHECK(prefill_sync_green_chunk_agx(pf_ext, 128, /*decode_active=*/true, dyn_cs, dyn_cs, dyn_side) == 0,
                  "sync_green_chunk keeps tail chunk (<min_tokens) on Green Context while decode stays active");
            strata::prefill::Prefill::set_share_blocked(false);
            CHECK(!strata::prefill::Prefill::share_blocked(), "share_blocked transitions true -> false dynamically");
            CHECK(prefill_sync_green_chunk_agx(pf_ext, 2048, /*decode_active=*/false, static_cast<void*>(pf_s), dyn_cs, dyn_side) == -1 &&
                  dyn_cs == static_cast<void*>(pri_pf) && dyn_side == nullptr,
                  "sync_green_chunk leaves Green Context and restores full-GPU stream when decode finishes");
            CHECK(prefill_sync_green_chunk_agx(pf_ext, 2048, /*decode_active=*/false, static_cast<void*>(pri_pf), dyn_cs, dyn_side) == 0,
                  "sync_green_chunk steady-state primary returns 0 (zero redundant sync)");
            // 7. conc-green-ctx: externally-pinned green_pf_cs stays pinned + cross-GC event fence + #385732 capture reject
            CHECK(!prefill_enter_green_run_agx(pf_ext, 2048, /*decode_active=*/true, static_cast<void*>(pf_s), dyn_cs, dyn_side),
                  "prefill_enter_green_run_agx leaves externally-pinned green_pf_cs untouched");
            CHECK(prefill_sync_green_chunk_agx(pf_ext, 2048, /*decode_active=*/true, static_cast<void*>(pf_s), dyn_cs, dyn_side) == 0,
                  "prefill_sync_green_chunk_agx leaves externally-pinned green_pf_cs untouched");
            {
                const int f_devs[2] = {0, 0};
                void* const f_streams[2] = {static_cast<void*>(pf_s), static_cast<void*>(dec_s)};
                CHECK(!green_any_stream_capturing_agx(f_devs, f_streams, 2),
                      "conc-green-ctx: idle prefill_cs & dec_s report not capturing");
                CHECK(green_fence_streams_outside_capture_agx(0, 0, static_cast<void*>(pf_s), static_cast<void*>(pf_s)) ==
                          GreenCrossCtxFenceStatus::kSameStreamAlias,
                      "conc-green-ctx: cross-GC fence rejects same-stream alias");
                CHECK(green_fence_streams_outside_capture_agx(0, 0, nullptr, static_cast<void*>(dec_s)) ==
                          GreenCrossCtxFenceStatus::kInvalidArgs,
                      "conc-green-ctx: cross-GC fence rejects null stream");

                // Real GPU 0-ULP visibility across prefill_cs -> decode_stream event fence
                uint8_t* d_fence = nullptr;
                uint8_t h_fence[64] = {};
                CHECK(cudaMalloc(&d_fence, sizeof(h_fence)) == cudaSuccess &&
                      cudaMemsetAsync(d_fence, 0x5B, sizeof(h_fence), pf_s) == cudaSuccess &&
                      green_fence_streams_outside_capture_agx(8, 0, static_cast<void*>(pf_s), static_cast<void*>(dec_s)) ==
                          GreenCrossCtxFenceStatus::kOk &&
                      cudaMemcpyAsync(h_fence, d_fence, sizeof(h_fence), cudaMemcpyDeviceToHost, dec_s) == cudaSuccess &&
                      cudaStreamSynchronize(dec_s) == cudaSuccess &&
                      cudaStreamSynchronize(pf_s) == cudaSuccess &&
                      h_fence[0] == 0x5Bu && h_fence[63] == 0x5Bu,
                      "conc-green-ctx: cross-GC prefill_cs -> decode_stream event fence guarantees 0-ULP visibility");
                if (d_fence != nullptr) (void) cudaFree(d_fence);

                // #385732 hard guard: active CUDA Graph capture on dec_s MUST be rejected with ZERO cross-GC edge.
                cudaGraph_t cap_gr = nullptr;
                CHECK(cudaStreamBeginCapture(dec_s, cudaStreamCaptureModeThreadLocal) == cudaSuccess,
                      "conc-green-ctx: begin temporary capture on dec_s");
                CHECK(green_any_stream_capturing_agx(f_devs, f_streams, 2),
                      "conc-green-ctx: green_any_stream_capturing_agx detects active dec_s capture");
                CHECK(green_fence_streams_outside_capture_agx(0, 0, static_cast<void*>(pf_s), static_cast<void*>(dec_s)) ==
                          GreenCrossCtxFenceStatus::kCaptureActive,
                      "conc-green-ctx: cross-GC fence rejects active CUDA Graph capture (#385732 zero cross-GC edge)");
                CHECK(cudaStreamEndCapture(dec_s, &cap_gr) == cudaSuccess,
                      "conc-green-ctx: end temporary capture on dec_s cleanly");
                if (cap_gr != nullptr) (void) cudaGraphDestroy(cap_gr);
            }
            strata::prefill::Prefill::set_share_blocked(prev_blocked);
        }
        prefill_on_destroy_agx(pf_ext);
    }

    // Strict teardown order: graphs -> cuBLAS handles -> primary streams -> buffers -> GreenPartitionPoolAgx
    (void) cudaGraphExecDestroy(green_exec);
    (void) cudaGraphExecDestroy(pri_exec);
    (void) cublasDestroy(h_g_pf);
    (void) cublasDestroy(h_g_dec);
    (void) cublasDestroy(h_pri_pf);
    (void) cublasDestroy(h_pri_dec);
    (void) cudaStreamDestroy(pri_pf);
    (void) cudaStreamDestroy(pri_dec);
    (void) cudaFree(d_pc); (void) cudaFree(d_pb); (void) cudaFree(d_pa);
    (void) cudaFree(d_dc_out); (void) cudaFree(d_dc_ref); (void) cudaFree(d_db); (void) cudaFree(d_da);
    const int pf_sms_got = gp->prefill_sms(), dec_sms_got = gp->decode_sms(), tot_sms_got = gp->total_sms();
    pool.destroy();
    CHECK(!pool.active(), "GreenPartitionPoolAgx destroyed cleanly after all streams & handles");

    std::printf("[PASS] Multi-stage CUDA Green Context Separate-Graph GPU test (%dPF+%dDEC/%d SMs, %d/%d memcmp==0%s): "
                "solo p50=%.1f/p99=%.1f us | primary-ctx contention p50=%.1f/p99=%.1f us | "
                "GreenCtx(%d+%d) contention p50=%.1f/p99=%.1f us\n",
                pf_sms_got, dec_sms_got, tot_sms_got, kIters, kIters, quick_mode ? ", quick" : "",
                solo_lat.first, solo_lat.second,
                pri_cont_lat.first, pri_cont_lat.second,
                dec_sms_got, pf_sms_got,
                green_cont_lat.first, green_cont_lat.second);
}

void test_jetspec_ema_and_moe_trunc() {
    using namespace strata::agx;
    namespace ps = strata::program::piped_spec;

    // 1. All 6 opt-in piped cascade / Arctic SAM flags strictly default OFF / 0.0f
    unsetenv("STRATA_GPU_SAM_ARCTIC_SHARED");
    unsetenv("STRATA_MTP_SAM_DIRECT_HANDOFF");
    unsetenv("STRATA_JETSPEC_BUDGET");
    unsetenv("STRATA_VERIFY_MOE_TRUNC_TAU");
    unsetenv("STRATA_MTP_REUSE_QSA_INDEX");
    unsetenv("STRATA_DEFERRED_GPU_EOS");
    reset_env_for_tests();
    CHECK(!env().gpu_sam_arctic_shared && !env().mtp_sam_direct_handoff &&
          !env().jetspec_budget && env().verify_moe_trunc_tau == 0.0f &&
          !env().mtp_reuse_qsa_index && !env().deferred_gpu_eos,
          "all 6 opt-in piped cascade / Arctic SAM flags strictly default OFF / 0.0");

    // 2. STRATA_JETSPEC_BUDGET=1: mixed SAM + novel MTP group inside WT=32 gives SAM 3..6 drafts
    //    and caps novel MTP siblings at <= 2 drafts so expert fanout stays bounded.
    setenv("STRATA_JETSPEC_BUDGET", "1", 1);
    reset_env_for_tests();
    CHECK(env().jetspec_budget, "STRATA_JETSPEC_BUDGET=1 parsed");
    CHECK(piped_adaptive_drafter_rows_agx(4, 5, 32) == 7,
          "JetSpec raises drafter row cap to 1+6=7 for 6-token SAM hits");

    ps::RaggedSlotInput jin[6]{};
    for (int i = 0; i < 6; ++i) {
        jin[i].slot_id = i;
        jin[i].active = true;
        jin[i].room = 6;
        jin[i].mtp_ready = true;
        jin[i].mtp_n = 3;
    }
    jin[0].sam_hit = true; jin[0].sam_n = 6; jin[0].sam_lcs = 12;
    jin[1].sam_hit = true; jin[1].sam_n = 5; jin[1].sam_lcs = 10;
    const auto jplan = ps::pack_ragged_piped_group(
        jin, 6, /*pm_drafts=*/3, /*sam_k_suf=*/6, /*group_row_cap=*/32, /*max_slot_rows=*/7,
        /*suffix_enabled=*/true, /*graph_key_collapse=*/false, /*jetspec_budget=*/true);
    CHECK(jplan.total_rows <= 32, "JetSpec group stays within WT=32");
    CHECK(jplan.slots[0].use_sam && jplan.slots[0].draft_count == 6 &&
          jplan.slots[1].use_sam && jplan.slots[1].draft_count == 5,
          "JetSpec grants 3..6 zero-cost drafts to confident SAM hits");
    for (int i = 2; i < 6; ++i) {
        CHECK(!jplan.slots[i].use_sam && jplan.slots[i].draft_count >= 1 && jplan.slots[i].draft_count <= 2,
              "JetSpec caps novel MTP siblings at 1..2 drafts inside mixed group");
    }

    // 3. 15/16 Ratio-of-Sums Acceptance + Latency/Throughput EMA + >4x Outlier Rejection
    CHECK(std::fabs(ps::AdaptiveDepthEmaState::kDecay - (15.0 / 16.0)) < 1e-12,
          "Strict 15/16 (0.9375) decay constant");
    ps::AdaptiveDepthEmaState ema{};
    for (int r = 0; r < 20; ++r) {
        ema.observe_verdict(/*drafted=*/16, /*accepted=*/12, /*step_ms=*/10.0, /*produced=*/13);
    }
    const double base_acc = ema.ema_accept_rate;
    const double base_ms_tok = ema.ema_ms_per_tok;
    const double base_tps = ema.ema_tok_per_s();
    CHECK(std::fabs(base_acc - 0.75) < 0.02, "Ratio-of-sums acceptance converges accurately to 0.75");
    CHECK(std::fabs(base_ms_tok - (10.0 / 13.0)) < 0.05 && base_tps > 1200.0,
          "Ratio-of-sums latency/throughput EMA tracks steady-state ms/tok & tok/s");
    // Inject a 150ms CUDA-graph-capture stall (>4x steady-state ms/tok) + 1-draft tail miss:
    // latency outlier MUST be rejected, and 1-draft miss MUST NOT slam ratio-of-sums acceptance.
    ema.observe_verdict(/*drafted=*/1, /*accepted=*/0, /*step_ms=*/150.0, /*produced=*/1);
    CHECK(std::fabs(ema.ema_ms_per_tok - base_ms_tok) < 1e-9,
          "4x+ latency stall outlier strictly rejected from ms/tok ratio-of-sums EMA");
    CHECK(ema.ema_accept_rate > 0.73,
          "1-draft tail miss cannot skew 15/16 ratio-of-sums acceptance EMA");

    // 4. In-Graph MoE Verify Truncation (`compute_moe_trunc_active_len`) edge guards
    const float p_low[5] = {1.0f, 0.05f, 0.05f, 0.05f, 0.05f};
    const float p_mid[5] = {1.0f, 0.80f, 0.50f, 0.25f, 0.20f};
    const float p_nan[4] = {1.0f, std::numeric_limits<float>::quiet_NaN(), 0.90f, 0.90f};
    CHECK(ps::compute_moe_trunc_active_len(p_low, 5, 0.0f) == 5, "tau=0 disables truncation");
    CHECK(ps::compute_moe_trunc_active_len(p_low, 1, 0.12f) == 1, "slot_len=1 safely preserved");
    CHECK(ps::compute_moe_trunc_active_len(p_low, 2, 0.12f) == 2, "slot_len=2 safely preserved");
    CHECK(ps::compute_moe_trunc_active_len(p_low, 5, 0.12f) == 2,
          "even when p1 < tau, active_len clamps >= 2 (anchor + draft 1 kept)");
    CHECK(ps::compute_moe_trunc_active_len(p_mid, 5, 0.12f) == 3,
          "p_cum=0.80*0.50*0.25=0.10 < 0.12 cuts at j=3 -> active_len=3");
    CHECK(ps::compute_moe_trunc_active_len(p_nan, 4, 0.12f) == 4,
          "NaN draft_prob treated safely as 1.0f (fail-closed, never cuts)");

    unsetenv("STRATA_JETSPEC_BUDGET");
    reset_env_for_tests();
    std::printf("[PASS] JetSpec/EMA/MoE-Trunc Unit Suite: 6 default=0 flags, JetSpec budget, 15/16 Ratio-of-Sums EMA, MoE trunc\n");
}

void test_c1_drafter_rows_and_shared_swarm_env() {
    using namespace strata::agx;
    namespace ps = strata::program::piped_spec;

    auto set_ev = [](const char* k, const char* v) {
#if defined(_WIN32)
        _putenv_s(k, v ? v : "");
#else
        if (v) setenv(k, v, 1);
        else unsetenv(k);
#endif
    };

    // Clear all relevant flags -> upstream-identical default behavior
    set_ev("STRATA_PIPED_MTP_ADAPTIVE_DEPTH", nullptr);
    set_ev("STRATA_PIPED_SUFFIX", nullptr);
    set_ev("STRATA_GPU_SAM_TRIE", nullptr);
    set_ev("STRATA_GPU_SAM_ARCTIC_SHARED", nullptr);
    set_ev("STRATA_ENTROPY_DRAFT_BUDGET", nullptr);
    set_ev("STRATA_JETSPEC_BUDGET", nullptr);
    set_ev("STRATA_INDIRECT_KNAPSACK", nullptr);
    set_ev("STRATA_INDIRECT_KNAPSACK_MAX_D", nullptr);
    set_ev("STRATA_SHARED_SWARM_SAM", nullptr);
    reset_env_for_tests();
    indirect_knapsack_max_d_reset_for_tests_agx();
    shared_swarm_sam_reset_for_tests_agx();

    CHECK(ps::kAdaptiveMaxMtpDrafts == 5, "kAdaptiveMaxMtpDrafts MUST remain 5 (not 4)");
    CHECK(!shared_swarm_sam_enabled_agx(), "STRATA_SHARED_SWARM_SAM defaults OFF (0)");
    CHECK(piped_adaptive_drafter_rows_agx(4, 4, 16) == 4, "Default OFF preserves stock drafter rows");

    // Solo C1 preservation under STRATA_INDIRECT_KNAPSACK=1 + STRATA_INDIRECT_KNAPSACK_MAX_D=1:
    // Must keep solo C1 drafter rows >= 4 (3 drafts), NEVER shrinking globally to 1 + MAX_D (=2)
    set_ev("STRATA_INDIRECT_KNAPSACK", "1");
    set_ev("STRATA_INDIRECT_KNAPSACK_MAX_D", "1");
    reset_env_for_tests();
    indirect_knapsack_max_d_reset_for_tests_agx();
    CHECK(indirect_knapsack_max_d_agx() == 1, "STRATA_INDIRECT_KNAPSACK_MAX_D=1 parsed via std::getenv");
    CHECK(piped_adaptive_drafter_rows_agx(2, 4, 16) == 4,
          "Solo C1 drafter rows stay >= 4 even when STRATA_INDIRECT_KNAPSACK_MAX_D=1");

    // With adaptive MTP depth also ON, solo C1 keeps 1 + kAdaptiveMaxMtpDrafts == 6 rows.
    set_ev("STRATA_PIPED_MTP_ADAPTIVE_DEPTH", "1");
    reset_env_for_tests();
    CHECK(piped_adaptive_drafter_rows_agx(2, 6, 32) == 6,
          "Adaptive MTP + INDIRECT_KNAPSACK MAX_D=1 preserves 1+kAdaptiveMaxMtpDrafts=6 rows");

    // Entropy draft budget ON (with JetSpec OFF) widens drafter rows to 1+6=7 for D=6 SAM spans
    set_ev("STRATA_PIPED_MTP_ADAPTIVE_DEPTH", nullptr);
    set_ev("STRATA_INDIRECT_KNAPSACK", nullptr);
    set_ev("STRATA_INDIRECT_KNAPSACK_MAX_D", nullptr);
    set_ev("STRATA_ENTROPY_DRAFT_BUDGET", "1");
    reset_env_for_tests();
    indirect_knapsack_max_d_reset_for_tests_agx();
    CHECK(piped_adaptive_drafter_rows_agx(4, 5, 32) == 7,
          "STRATA_ENTROPY_DRAFT_BUDGET=1 raises drafter rows to 1+6=7 for D=6 SAM spans");

    // Shared swarm SAM ON standalone widens group & drafter rows without touching env.hpp
    set_ev("STRATA_ENTROPY_DRAFT_BUDGET", nullptr);
    set_ev("STRATA_SHARED_SWARM_SAM", "1");
    reset_env_for_tests();
    shared_swarm_sam_reset_for_tests_agx();
    CHECK(shared_swarm_sam_enabled_agx(), "STRATA_SHARED_SWARM_SAM=1 enabled via std::getenv");
    CHECK(piped_adaptive_drafter_rows_agx(4, 5, 32) == 7,
          "STRATA_SHARED_SWARM_SAM=1 raises drafter rows to 1+6=7 for D=6 shared SAM spans");
    CHECK(piped_adaptive_group_rows_agx(4, 32) == 32,
          "STRATA_SHARED_SWARM_SAM=1 unlocks ragged piped group row ceiling");

    set_ev("STRATA_SHARED_SWARM_SAM", nullptr);
    reset_env_for_tests();
    shared_swarm_sam_reset_for_tests_agx();
    indirect_knapsack_max_d_reset_for_tests_agx();
    std::printf("[PASS] C1 Drafter Rows & Shared Swarm SAM Env Suite: MAX_D=1>=4, kAdaptiveMaxMtpDrafts=5, D=6 rows=7\n");
}

void test_lazy_capture_policy_agx() {
    using namespace strata::agx;
    auto set_ev = [](const char* k, const char* v) {
#if defined(_WIN32)
        _putenv_s(k, v ? v : "");
#else
        if (v) setenv(k, v, 1);
        else unsetenv(k);
#endif
    };

    // 1. Default=0 & clamping + Prong C verifier_skip_upload_sync_agx()
    set_ev("STRATA_GRAPH_LAZY_CAPTURE_HITS", nullptr);
    set_ev("STRATA_GRAPH_KEY_COLLAPSE", nullptr);
    set_ev("STRATA_DC_DIRECT_WRITE", nullptr);
    set_ev("STRATA_FUSE_COMMIT_MEGA", nullptr);
    set_ev("STRATA_DEC_ASYNC_BARRIER_OPT", nullptr);
    reset_env_for_tests();
    CHECK(env().graph_lazy_capture_hits == 0, "STRATA_GRAPH_LAZY_CAPTURE_HITS defaults to 0");
    CHECK(!verifier_skip_upload_sync_agx(), "verifier_skip_upload_sync_agx defaults false");

    set_ev("STRATA_GRAPH_KEY_COLLAPSE", "2");
    reset_env_for_tests();
    CHECK(verifier_skip_upload_sync_agx(), "GKC=2 enables skip_upload_sync");

    set_ev("STRATA_GRAPH_KEY_COLLAPSE", "0");
    set_ev("STRATA_GRAPH_LAZY_CAPTURE_HITS", "5000");
    reset_env_for_tests();
    CHECK(env().graph_lazy_capture_hits == 1024, "LAZY_CAPTURE_HITS clamps upper bound to 1024");
    CHECK(verifier_skip_upload_sync_agx(), "LAZY_CAPTURE_HITS>0 enables skip_upload_sync");

    set_ev("STRATA_GRAPH_LAZY_CAPTURE_HITS", "12");
    set_ev("STRATA_DC_DIRECT_WRITE", "1");
    set_ev("STRATA_FUSE_COMMIT_MEGA", "1");
    reset_env_for_tests();

    // 2. Geometry derivation & contiguous slot counting
    CHECK(verifier_lazy_derive_full_gs_agx(24, 72, 32, 40, 0, 10, 4) == 6,
          "4-stage 24-slot derives full_gs=6");
    CHECK(verifier_lazy_derive_full_gs_agx(12, 36, 32, 40, 0, 20, 2) == 6,
          "2-stage 12-slot derives full_gs=6");
    CHECK(verifier_lazy_derive_full_gs_agx(12, 12, 16, 40, 0, 40, 1) == 12,
          "Single-GPU 12-slot derives full_gs=12");

    const int contig_3[6] = {0, 0, 1, 1, 2, 2};
    const int non_contig[3] = {0, 1, 0};
    const int oob_slot[1] = {24};
    CHECK(verifier_lazy_count_contiguous_slots_agx(contig_3, 6, 24) == 3,
          "Contiguous 3-slot layout counts 3 unique slots");
    CHECK(verifier_lazy_count_contiguous_slots_agx(non_contig, 3, 24) == 0,
          "Non-contiguous duplicate slot fails closed (0)");
    CHECK(verifier_lazy_count_contiguous_slots_agx(oob_slot, 1, 24) == 0,
          "Out-of-bounds slot ID fails closed (0)");

    // 3. Full 24-slot (4x6) + 52 transient drain-tail simulation -> 60 shapes collapse to 4 captures.
    std::map<std::vector<int>, uint32_t> hits;
    int captured_shapes = 0;
    for (int g = 0; g < 4; ++g) {
        std::vector<int> rows(18);
        for (int s = 0; s < 6; ++s) {
            rows[static_cast<size_t>(s * 3 + 0)] = g * 6 + s;
            rows[static_cast<size_t>(s * 3 + 1)] = g * 6 + s;
            rows[static_cast<size_t>(s * 3 + 2)] = g * 6 + s;
        }
        std::vector<int> key = rows;
        const auto d = verifier_lazy_decide_agx(
            hits, key, rows.data(), 18, 24, 72, 32, 40, 0, 10,
            /*staging_deferred=*/true, /*ar_on=*/true, /*prof_on=*/false,
            /*already_captured=*/false, /*registered_stages=*/4);
        CHECK(d.eligible && !d.run_eager && d.threshold == 1 && d.full_gs == 6,
              "Full 6-slot group captures immediately on Hit #1");
        if (!d.run_eager) ++captured_shapes;
    }
    int drain_eager = 0;
    for (int sh = 0; sh < 52; ++sh) {
        const int n_sl = 2 + (sh % 4);  // 2..5 slots (< full_gs=6)
        std::vector<int> rows(static_cast<size_t>(n_sl * 3));
        for (int s = 0; s < n_sl; ++s) {
            const int sid = (sh + s) % 24;
            rows[static_cast<size_t>(s * 3 + 0)] = sid;
            rows[static_cast<size_t>(s * 3 + 1)] = sid;
            rows[static_cast<size_t>(s * 3 + 2)] = sid;
        }
        std::vector<int> key = {sh + 1000, n_sl};
        // Seen up to 5 times (< N=12) during drain/ramp -> MUST stay eager (0 captures)
        bool any_cap = false;
        for (int rep = 0; rep < 5; ++rep) {
            const auto d = verifier_lazy_decide_agx(
                hits, key, rows.data(), static_cast<int>(rows.size()), 24, 72, 32, 40, 0, 10,
                true, true, false, false, 4);
            if (!d.run_eager) any_cap = true;
            else ++drain_eager;
        }
        if (any_cap) ++captured_shapes;
    }
    CHECK(captured_shapes == 4 && drain_eager == 52 * 5,
          "24-slot + 52 transient drain tails collapse 56->4 captured shapes (0 drain captures)");

    // 4. Hit-threshold promotion: solo promotes at Hit #4 (min(12,4)); partial(3) promotes at Hit #12
    {
        std::map<std::vector<int>, uint32_t> h2;
        const int solo[3] = {7, 7, 7};
        for (int rep = 1; rep <= 4; ++rep) {
            const auto d = verifier_lazy_decide_agx(
                h2, {7, 3}, solo, 3, 24, 72, 32, 40, 0, 10, true, true, false, false, 4);
            if (rep < 4) CHECK(d.run_eager && d.threshold == 4, "Solo runs eager on hits 1..3");
            else CHECK(!d.run_eager && d.promote_now && d.threshold == 4, "Solo promotes at Hit #4");
        }
        const int part[6] = {1, 1, 2, 2, 3, 3};
        for (int rep = 1; rep <= 12; ++rep) {
            const auto d = verifier_lazy_decide_agx(
                h2, {1, 2, 3}, part, 6, 24, 72, 32, 40, 0, 10, true, true, false, false, 4);
            if (rep < 12) CHECK(d.run_eager && d.threshold == 12, "Partial runs eager on hits 1..11");
            else CHECK(!d.run_eager && d.promote_now && d.threshold == 12, "Partial promotes at Hit #12");
        }
        // Fail-closed checks
        const auto d_nodef = verifier_lazy_decide_agx(
            h2, {9}, part, 6, 24, 72, 32, 40, 0, 10, /*staging_deferred=*/false, true, false, false, 4);
        const auto d_noar = verifier_lazy_decide_agx(
            h2, {9}, part, 6, 24, 72, 32, 40, 0, 10, true, /*ar_on=*/false, false, false, 4);
        const auto d_prof = verifier_lazy_decide_agx(
            h2, {9}, part, 6, 24, 72, 32, 40, 0, 10, true, true, /*prof_on=*/true, false, 4);
        const auto d_nc = verifier_lazy_decide_agx(
            h2, {9}, non_contig, 3, 24, 72, 32, 40, 0, 10, true, true, false, false, 4);
        CHECK(!d_nodef.eligible && !d_noar.eligible && !d_prof.eligible && !d_nc.eligible,
              "Lazy capture fails closed on !deferred, !ar_on, prof_on, and non-contiguous duplicates");

        // Standalone check: works even when DC_DIRECT_WRITE=0, FUSE_COMMIT_MEGA=0, DEC_ASYNC_BARRIER_OPT=0
        set_ev("STRATA_DC_DIRECT_WRITE", "0");
        set_ev("STRATA_FUSE_COMMIT_MEGA", "0");
        set_ev("STRATA_DEC_ASYNC_BARRIER_OPT", "0");
        reset_env_for_tests();
        std::map<std::vector<int>, uint32_t> h_solo_stand;
        const auto d_stand = verifier_lazy_decide_agx(
            h_solo_stand, {42, 3}, part, 6, 24, 72, 32, 40, 0, 10, true, true, false, false, 4);
        CHECK(d_stand.eligible && d_stand.run_eager && d_stand.threshold == 12,
              "STRATA_GRAPH_LAZY_CAPTURE_HITS works standalone without DC_DIRECT_WRITE/FUSE_COMMIT_MEGA");
    }

    set_ev("STRATA_GRAPH_LAZY_CAPTURE_HITS", nullptr);
    set_ev("STRATA_DC_DIRECT_WRITE", nullptr);
    set_ev("STRATA_FUSE_COMMIT_MEGA", nullptr);
    reset_env_for_tests();
    std::printf("[PASS] Lazy Capture Policy Suite: 56->4 shapes, solo@4, partial@12, fail-closed, skip_upload_sync\n");
}

}  // namespace

int main(int argc, char** argv) {
    bool quick_mode = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--quick") == 0) quick_mode = true;
    }
    test_stage_boundaries();
    test_ple_distributed_budget_and_bijection();
    test_tbw_governor_and_ipc_drop();
    test_nvme_3tier_persistence_and_guards();
    test_peft_lora_310_parsing_and_vision_reject();
    test_piped_mtp_wide_and_conc_prefill();
    test_p2p_hop_mask_and_bounce_ring_policy();
    test_decode_wt32_knee_and_bm64();
    test_deferred_commit_and_graph_collapse();
    test_graph_collapse_dc_direct_and_moe_depth();
    test_jetspec_ema_and_moe_trunc();
    test_c1_drafter_rows_and_shared_swarm_env();
    test_lazy_capture_policy_agx();
    test_badmit_binary_ipc_and_2pool_mtp();
    test_dynamic_chunk_and_epoch();
    test_vision_shm_ipc_and_cuda_ipc_guard();
    test_pp4_micro_chunk_and_w8a8_telemetry();
    test_prefill_chunk_plan_and_unread_l39();
    test_stage_arena_and_fused_dc_save_gpu();
    test_async_ckpt_and_pinned_ring_gpu();
    test_green_ctx_pp4_separate_graph_gpu(quick_mode);
    test_live_gpu_ple_and_lora_bypass();
    test_group_mtp_xdev_non_p2p_2gpu();
    if (g_failures > 0) {
        std::fprintf(stderr, "[SUMMARY] FAILED (%d failures)\n", g_failures);
        return 1;
    }
    std::printf("[SUMMARY] ALL AGX CORE UNIT & GPU TESTS PASSED\n");
    return 0;
}
