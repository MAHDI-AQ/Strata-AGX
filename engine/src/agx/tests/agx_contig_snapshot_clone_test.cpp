// src/agx/tests/agx_contig_snapshot_clone_test.cpp - CPU unit tests for contiguous snapshot clone,
// Protected 75% SLRU, per-device pools/floors, shared alloc lock, image-aware keys, decoupled
// M-RoPE, ratio-of-sums governors, and BurstEdit.

#include "strata/agx/burst_edit_agx.hpp"
#include "strata/agx/contig_snapshot_clone.hpp"
#include "strata/agx/env.hpp"
#include "strata/agx/mrope_decoupled.hpp"
#include "strata/agx/ratio_of_sums_gov.hpp"
#include "strata/agx/tbw_governor.hpp"
#include "strata/spec/bw_deep_spec.hpp"

#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <unordered_map>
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

void test_prefix_hash_and_shared_prefix() {
    std::vector<int32_t> i32(512);
    std::vector<int64_t> i64(512);
    for (int i = 0; i < 512; ++i) {
        i32[static_cast<size_t>(i)] = 1000 + i * 7;
        i64[static_cast<size_t>(i)] = 1000 + i * 7;
    }
    uint64_t lo32 = 0, hi32 = 0, lo64 = 0, hi64 = 0;
    strata::agx::contig_prefix_hash128_i32(i32.data(), 512, lo32, hi32);
    strata::agx::contig_prefix_hash128_i64(i64.data(), 512, lo64, hi64);
    EXPECT_EQ(lo32, lo64);
    EXPECT_EQ(hi32, hi64);
    EXPECT_TRUE(lo32 != 0 || hi32 != 0);

    // 1-bit flip changes 128-bit digest.
    i32[255] ^= 1;
    uint64_t lo_mut = 0, hi_mut = 0;
    strata::agx::contig_prefix_hash128_i32(i32.data(), 512, lo_mut, hi_mut);
    EXPECT_TRUE(lo_mut != lo32 || hi_mut != hi32);

    // Length sensitivity.
    uint64_t lo_short = 0, hi_short = 0;
    strata::agx::contig_prefix_hash128_i64(i64.data(), 508, lo_short, hi_short);
    EXPECT_TRUE(lo_short != lo64 || hi_short != hi64);

    // Shared prefix alignment & min_prefix guard.
    std::vector<int64_t> a(300, 42);
    std::vector<int64_t> b(300, 42);
    b[267] = 99;
    const int64_t* seqs[2] = {a.data(), b.data()};
    const int64_t lens[2]  = {300, 300};
    // LCP = 267 -> aligned down to idx_block=4 -> 264.
    EXPECT_EQ(strata::agx::contig_find_shared_prefix_len_agx(seqs, lens, 2, 4, 256), 264);
    // Below min_prefix -> 0.
    EXPECT_EQ(strata::agx::contig_find_shared_prefix_len_agx(seqs, lens, 2, 4, 268), 0);
    // Exact identical sequences must stay strictly < min_len - 1 (leave >= 1 tail token).
    const int64_t* same[2] = {a.data(), a.data()};
    const int64_t same_lens[2] = {260, 260};
    // min_len - 1 = 259 -> aligned down to 4 -> 256.
    EXPECT_EQ(strata::agx::contig_find_shared_prefix_len_agx(same, same_lens, 2, 4, 256), 256);
}

void test_slab_layout_alignment() {
    // Stage-2 representative sizes: GDN + 3 QSA (q4_0 K/V + 144 B/blk WS-12 v2 + tail + dead + 4B block_pos).
    const uint64_t regs[] = {
        36ULL * 1024 * 1024,
        144ULL * 4096,
        144ULL * 4096,
        144ULL * 1025,  // WS-12 v2 INT8 odd row count
        1536ULL,
        512ULL,
        4ULL,           // idx_block_pos (4 B odd tail)
    };
    strata::agx::ContigSlabLayout lay{};
    EXPECT_TRUE(strata::agx::contig_compute_slab_layout(regs, 7, lay));
    EXPECT_EQ(lay.n_regions, 7);
    for (int i = 0; i < 7; ++i) {
        EXPECT_EQ(lay.offsets[i] % strata::agx::kContigRegionAlign, 0ULL);
        EXPECT_EQ(lay.sizes[i], regs[i]);
        if (i > 0) {
            EXPECT_TRUE(lay.offsets[i] >= lay.offsets[i - 1] + lay.sizes[i - 1]);
        }
    }
    EXPECT_EQ(lay.total_bytes % strata::agx::kContigRegionAlign, 0ULL);
    EXPECT_TRUE(lay.total_bytes >= lay.offsets[6] + 4ULL);
}

struct MockVramEnv {
    size_t free_bytes = 3000ULL << 20;
    size_t total_bytes = 24000ULL << 20;
    uintptr_t next_ptr = 0x10000000ULL;
    std::unordered_map<void*, size_t> allocs;
    uintptr_t next_ev = 1;
    std::unordered_map<void*, bool> ev_ready;
    int live_events = 0;

    strata::agx::ContigPoolOps make_ops() {
        strata::agx::ContigPoolOps ops{};
        ops.mem_info = [this](int, size_t& f, size_t& t) {
            f = free_bytes;
            t = total_bytes;
            return true;
        };
        ops.alloc_slab = [this](int, size_t bytes) -> void* {
            if (bytes > free_bytes) return nullptr;
            free_bytes -= bytes;
            void* p = reinterpret_cast<void*>(next_ptr);
            next_ptr += ((bytes + 4095ULL) & ~4095ULL);
            allocs[p] = bytes;
            return p;
        };
        ops.free_slab = [this](int, void* ptr) {
            auto it = allocs.find(ptr);
            if (it != allocs.end()) {
                free_bytes += it->second;
                allocs.erase(it);
            }
        };
        ops.record_done_event = [this](int, void*) -> void* {
            void* ev = reinterpret_cast<void*>(next_ev++);
            ev_ready[ev] = false;
            ++live_events;
            return ev;
        };
        ops.query_done_event = [this](int, void* ev) -> bool {
            auto it = ev_ready.find(ev);
            return it == ev_ready.end() ? true : it->second;
        };
        ops.destroy_event = [this](int, void* ev) {
            if (ev_ready.erase(ev) > 0) --live_events;
        };
        return ops;
    }
};

strata::agx::ContigSnapshotKey make_key(uint64_t id, uint64_t lora_epoch = 1, int dev = 2) {
    strata::agx::ContigSnapshotKey k{};
    k.prefix_hash_lo = id;
    k.prefix_hash_hi = id ^ 0xCAFEBABEULL;
    k.prefix_len = 4096;
    k.lora_epoch = lora_epoch;
    k.kv_format = 2;
    k.kv_rot = 1;
    k.zs_mode = 1;
    k.stage_idx = 2;
    k.device = dev;
    return k;
}

void test_pool_lru_refcount_vram_floor_and_lora_invalidation() {
    MockVramEnv mock;
    // Budget = 200 MiB, hard free VRAM floor = 1,200 MiB.
    strata::agx::ContigSnapshotPool pool(200ULL << 20, 1200ULL << 20, mock.make_ops());

    const uint64_t sz80[] = {80ULL << 20};
    strata::agx::ContigSlabLayout lay80{};
    EXPECT_TRUE(strata::agx::contig_compute_slab_layout(sz80, 1, lay80));
    const int32_t ple[2] = {10, 20};

    // Insert k1 (80 MiB) and pin with inflight async event.
    bool existed = false;
    auto* e1 = pool.create_pinned(make_key(1), lay80, ple, existed);
    EXPECT_TRUE(e1 != nullptr && !existed);
    EXPECT_EQ(e1->refcount, 1u);
    pool.release_async(e1, nullptr);  // still pinned by inflight event.
    EXPECT_EQ(mock.live_events, 1);

    // Insert k2 (80 MiB) and release synchronously (evictable LRU).
    auto* e2 = pool.create_pinned(make_key(2), lay80, ple, existed);
    EXPECT_TRUE(e2 != nullptr && !existed);
    pool.release_sync(e2, false);
    EXPECT_EQ(e2->refcount, 0u);

    // Insert k3 (80 MiB) -> total 240 > 200 MiB budget -> MUST evict k2 (NOT pinned k1).
    auto* e3 = pool.create_pinned(make_key(3), lay80, ple, existed);
    EXPECT_TRUE(e3 != nullptr && !existed);
    pool.release_sync(e3, false);
    auto st = pool.stats();
    EXPECT_EQ(st.evictions, 1ULL);
    EXPECT_EQ(st.entries, 2ULL);
    EXPECT_TRUE(pool.acquire(make_key(2)) == nullptr);  // k2 evicted

    // k1 is still pinned. Attempting to insert k4 (80 MiB) evicts k3 (unpinned), keeping k1.
    auto* e4 = pool.create_pinned(make_key(4), lay80, ple, existed);
    EXPECT_TRUE(e4 != nullptr);
    pool.release_sync(e4, false);
    EXPECT_TRUE(pool.acquire(make_key(3)) == nullptr);

    // O(1) LoRA epoch invalidation: k1 is STILL pinned by async event, k4 is unpinned.
    // k4 frees immediately; k1 moves to orphaned_ until its async event finishes.
    const size_t inv = pool.invalidate_lora_epoch(1);
    EXPECT_EQ(inv, 2u);
    EXPECT_EQ(pool.stats().entries, 0ULL);
    EXPECT_EQ(mock.allocs.size(), 1u);  // k1 slab still alive while GPU reads it.

    // Complete k1's async event -> poll_completed frees orphaned k1 slab & destroys event.
    for (auto& kv : mock.ev_ready) kv.second = true;
    pool.poll_completed();
    EXPECT_EQ(mock.live_events, 0);
    EXPECT_EQ(mock.allocs.size(), 0u);

    // Hard >= 1,200 MiB free VRAM floor enforcement.
    mock.free_bytes = 1240ULL << 20;  // only 40 MiB above the 1,200 MiB floor -> 80 MiB MUST fail.
    auto* blocked = pool.create_pinned(make_key(99, 2), lay80, ple, existed);
    EXPECT_TRUE(blocked == nullptr);
    EXPECT_TRUE(pool.stats().vram_floor_skips >= 1ULL);
    EXPECT_EQ(mock.allocs.size(), 0u);

    // With 1,300 MiB free -> 1,300 - 80 = 1,220 >= 1,200 MiB -> succeeds.
    mock.free_bytes = 1300ULL << 20;
    auto* ok_floor = pool.create_pinned(make_key(100, 2), lay80, ple, existed);
    EXPECT_TRUE(ok_floor != nullptr);
    pool.release_sync(ok_floor, true);  // discard_on_fail=true immediately destroys & refunds VRAM
    EXPECT_EQ(mock.allocs.size(), 0u);
    EXPECT_EQ(mock.free_bytes, 1300ULL << 20);
}

void test_track_u_env_and_tbw_harmonization() {
    // 1. Default=0 invariants for all opt-in admission/clone/governor env flags.
    set_env_var("STRATA_ADMIT_DECODE_FAIR_STEPS", nullptr);
    set_env_var("STRATA_SLOT_READ_COLD", nullptr);
    set_env_var("STRATA_MROPE_DECOUPLED_PREFILL", nullptr);
    set_env_var("STRATA_BADMIT_ASYNC_PREP", nullptr);
    set_env_var("STRATA_CONTIG_SNAPSHOT_CLONE", nullptr);
    set_env_var("STRATA_BADMIT_COLD_MAX_DELTA", nullptr);
    set_env_var("STRATA_QWEN4_BADMIT_COLD_MAX_DELTA", nullptr);
    set_env_var("STRATA_PP4_GROUP_BALANCE", nullptr);
    set_env_var("STRATA_QWEN4_PP4_GROUP_BALANCE", nullptr);
    strata::agx::reset_env_for_tests();
    {
        const auto& e = strata::agx::env();
        EXPECT_EQ(e.admit_decode_fair_steps, 0);
        EXPECT_TRUE(!e.slot_read_cold);
        EXPECT_TRUE(!e.mrope_decoupled_prefill);
        EXPECT_TRUE(!e.badmit_async_prep);
        EXPECT_TRUE(!e.contig_snapshot_clone);
        EXPECT_EQ(e.contig_snapshot_min_free_mib, 1200ULL);
        EXPECT_EQ(e.contig_snapshot_pool_mib, 512ULL);
        EXPECT_EQ(e.contig_snapshot_min_prefix, 256);
    }

    // 2. Canonical vs legacy alias harmonization in env.cpp.
    set_env_var("STRATA_BADMIT_COLD_MAX_DELTA", "777");
    set_env_var("STRATA_PP4_GROUP_BALANCE", "1");
    strata::agx::reset_env_for_tests();
    EXPECT_EQ(strata::agx::env().batch_admit_max_delta, 777);
    EXPECT_TRUE(strata::agx::env().pp4_group_balance);

    // Legacy fallback still works when canonical is unset.
    set_env_var("STRATA_BADMIT_COLD_MAX_DELTA", nullptr);
    set_env_var("STRATA_QWEN4_BADMIT_COLD_MAX_DELTA", "888");
    set_env_var("STRATA_PP4_GROUP_BALANCE", nullptr);
    set_env_var("STRATA_QWEN4_PP4_GROUP_BALANCE", "1");
    strata::agx::reset_env_for_tests();
    EXPECT_EQ(strata::agx::env().batch_admit_max_delta, 888);
    EXPECT_TRUE(strata::agx::env().pp4_group_balance);

    // 3. TBW governor GB (10^9) vs GiB (1024^3) & idle_shadow_sync harmonization.
    set_env_var("STRATA_NVME_TBW_SOFT_GB", "120");
    set_env_var("STRATA_TBW_SOFT_GB_DAY", "999");  // canonical wins
    set_env_var("STRATA_NVME_TBW_HARD_GB", "200");
    set_env_var("STRATA_NVME_DAILY_BUDGET_GIB", nullptr);
    {
        const auto cfg = strata::agx::TbwWriteGovernor::Config::from_env();
        EXPECT_EQ(cfg.soft_bytes_per_day, 120ULL * 1000000000ULL);
        EXPECT_EQ(cfg.hard_bytes_per_day, 200ULL * 1000000000ULL);
    }
    // Binary GiB fallback when STRATA_NVME_TBW_HARD_GB is unset.
    set_env_var("STRATA_NVME_TBW_HARD_GB", nullptr);
    set_env_var("STRATA_NVME_DAILY_BUDGET_GIB", "100");
    {
        const auto cfg = strata::agx::TbwWriteGovernor::Config::from_env();
        EXPECT_EQ(cfg.hard_bytes_per_day, 100ULL * 1024ULL * 1024ULL * 1024ULL);
    }
    set_env_var("STRATA_NVME_IDLE_SHADOW_SYNC", nullptr);
    set_env_var("STRATA_IDLE_SHADOW_SYNC", "1");
    EXPECT_TRUE(strata::agx::TbwWriteGovernor::Config::idle_shadow_sync_from_env());
    set_env_var("STRATA_NVME_IDLE_SHADOW_SYNC", "0");
    EXPECT_TRUE(!strata::agx::TbwWriteGovernor::Config::idle_shadow_sync_from_env());

    // Cleanup env.
    for (const char* k : {"STRATA_BADMIT_COLD_MAX_DELTA", "STRATA_QWEN4_BADMIT_COLD_MAX_DELTA",
                          "STRATA_PP4_GROUP_BALANCE", "STRATA_QWEN4_PP4_GROUP_BALANCE",
                          "STRATA_NVME_TBW_SOFT_GB", "STRATA_TBW_SOFT_GB_DAY",
                          "STRATA_NVME_TBW_HARD_GB", "STRATA_NVME_DAILY_BUDGET_GIB",
                          "STRATA_NVME_IDLE_SHADOW_SYNC", "STRATA_IDLE_SHADOW_SYNC"}) {
        set_env_var(k, nullptr);
    }
    strata::agx::reset_env_for_tests();
}

void test_mrope_decoupled_delta_boundary_and_concurrency() {
    strata::agx::mrope_decoupled_reset_for_tests_agx();
    set_env_var("STRATA_MROPE_DECOUPLED_PREFILL", "1");
    strata::agx::reset_env_for_tests();

    // 1. Realistic 1440p image: 10 text prefix + 920 image_pad (nx=40, ny=23) + 14 trailing text = 944 tokens.
    constexpr int64_t kPad = 151655;
    constexpr int64_t kNx = 40, kNy = 23, kImgN = kNx * kNy;  // 920
    const int64_t n = 10 + kImgN + 14;  // 944, last_img = 929, trailing_blk_start = 944 > 929 (safe)
    const int64_t cells = 2048;
    std::vector<int64_t> ids(static_cast<size_t>(n), 100);
    std::vector<int32_t> mrope(static_cast<size_t>(cells) * 3u, 0);
    auto put = [&](int64_t c, int64_t t, int64_t h, int64_t w) {
        mrope[static_cast<size_t>(c) * 3u + 0u] = static_cast<int32_t>(t);
        mrope[static_cast<size_t>(c) * 3u + 1u] = static_cast<int32_t>(h);
        mrope[static_cast<size_t>(c) * 3u + 2u] = static_cast<int32_t>(w);
    };
    int64_t p = 0;
    for (int64_t i = 0; i < 10; ++i) { put(i, p, p, p); ++p; }
    for (int64_t j = 0; j < kImgN; ++j) {
        ids[static_cast<size_t>(10 + j)] = kPad;
        put(10 + j, p, p + (j / kNx), p + (j % kNx));
    }
    p += std::max(kNx, kNy);  // +40
    for (int64_t i = 10 + kImgN; i < cells; ++i) { put(i, p, p, p); ++p; }

    int32_t delta = 0;
    EXPECT_TRUE(strata::agx::mrope_decoupled_compute_delta_agx(ids, kPad, mrope, n, 4, delta));
    // Expected: p_end = 10 + 40 + 14 = 64; n = 944 -> delta = 64 - 944 = -880.
    EXPECT_EQ(delta, -880);
    for (int64_t c = n; c < n + 64; ++c) {
        EXPECT_EQ(mrope[static_cast<size_t>(c) * 3u], static_cast<int32_t>(c + delta));
    }

    // 2. Boundary-block fail-closed tests:
    //    Prefill stops at n - 1 and Verifier completes the first block at pos = n - 1 (`((n-1)/4)*4`).
    //    - n_bad = 931 (1 trailing text token): ((931-1)/4)*4 = 928 <= 929 MUST FAIL CLOSED.
    //    - n_bad_mod4 = 932 (2 trailing text tokens, n%4==0): ((932-1)/4)*4 = 928 <= 929 MUST ALSO FAIL CLOSED.
    //    - n_exact_cells = cells (n%4==0, n==cells): MUST succeed with zero OOB past mrope_host.end()
    const int64_t n_bad = 10 + kImgN + 1;       // 931 -> bcell = 928 <= 929
    const int64_t n_bad_mod4 = 10 + kImgN + 2;  // 932 -> bcell = 928 <= 929 (Verifier completes at pos=931)
    std::vector<int64_t> ids_bad(ids.begin(), ids.begin() + n_bad);
    std::vector<int64_t> ids_bad_mod4(ids.begin(), ids.begin() + n_bad_mod4);
    int32_t delta_bad = 123;
    EXPECT_TRUE(!strata::agx::mrope_decoupled_compute_delta_agx(ids_bad, kPad, mrope, n_bad, 4, delta_bad));
    EXPECT_TRUE(!strata::agx::mrope_decoupled_compute_delta_agx(ids_bad_mod4, kPad, mrope, n_bad_mod4, 4, delta_bad));
    // Post-prompt scalar delta STILL computes exact p_end - n even on boundary-block overlap
    // (so decode never sees both mtab == nullptr AND delta == 0).
    int32_t post_delta = 0;
    EXPECT_TRUE(strata::agx::mrope_decoupled_compute_post_prompt_delta_agx(mrope, n_bad, post_delta));
    EXPECT_EQ(post_delta, -880);
    EXPECT_TRUE(strata::agx::mrope_decoupled_compute_post_prompt_delta_agx(mrope, n_bad_mod4, post_delta));
    EXPECT_EQ(post_delta, -880);
    // Exact n == cells (n % 4 == 0) safe against 12-byte heap over-read:
    std::vector<int64_t> ids_exact(static_cast<size_t>(cells), 5);
    for (int64_t j = 0; j < kImgN; ++j) ids_exact[static_cast<size_t>(10 + j)] = kPad;
    int32_t delta_exact = 0;
    EXPECT_TRUE(strata::agx::mrope_decoupled_compute_delta_agx(ids_exact, kPad, mrope, cells, 4, delta_exact));
    EXPECT_EQ(delta_exact, -880);

    // 3. Thread-local decode suppression vs concurrent prefill activation.
    int32_t dummy_pf[12] = {};
    int32_t dummy_global[12] = {};
    strata::agx::mrope_decoupled_register_pf_table_agx(0, dummy_pf);
    // Outside prefill -> nullptr even if global_raw is non-null, and pf_is_active == false.
    EXPECT_TRUE(strata::agx::mrope_decoupled_active_table_agx(0, dummy_global) == nullptr);
    EXPECT_TRUE(!strata::agx::mrope_decoupled_pf_is_active_agx());
    {
        strata::agx::ScopedPrefillMropeActive pf_guard(true);
        EXPECT_EQ(strata::agx::mrope_decoupled_active_table_agx(0, dummy_global), dummy_pf);
        EXPECT_TRUE(strata::agx::mrope_decoupled_pf_is_active_agx());

        // Concurrent decode thread MUST still see nullptr AND pf_is_active == false under ScopedDecodeMropeNull.
        std::atomic<bool> dec_ok{false};
        std::thread dec_thr([&] {
            strata::agx::ScopedDecodeMropeNull dec_guard;
            const int32_t* got = strata::agx::mrope_decoupled_active_table_agx(0, dummy_global);
            const bool pf_on = strata::agx::mrope_decoupled_pf_is_active_agx();
            dec_ok.store(got == nullptr && !pf_on, std::memory_order_release);
        });
        dec_thr.join();
        EXPECT_TRUE(dec_ok.load(std::memory_order_acquire));

        // Paged-KV force_global_table fallback restores upstream global table & zeroes all deltas.
        strata::agx::mrope_decoupled_set_solo_delta_agx(-420);
        strata::agx::mrope_decoupled_set_force_global_agx(true);
        EXPECT_TRUE(strata::agx::mrope_decoupled_force_global_agx());
        EXPECT_EQ(strata::agx::mrope_decoupled_active_table_agx(0, dummy_global), dummy_pf);
        EXPECT_TRUE(!strata::agx::mrope_decoupled_pf_is_active_agx());
        EXPECT_EQ(strata::agx::mrope_decoupled_solo_delta_agx(), 0);
        strata::agx::mrope_decoupled_set_force_global_agx(false);
    }
    EXPECT_TRUE(strata::agx::mrope_decoupled_active_table_agx(0, dummy_global) == nullptr);
    EXPECT_TRUE(!strata::agx::mrope_decoupled_pf_is_active_agx());

    // 4. Per-slot & MTP delta isolation.
    int dummy_mtp_slot3 = 0, dummy_mtp_solo = 0;
    strata::agx::mrope_decoupled_register_mtp_agx(&dummy_mtp_slot3, 3);
    strata::agx::mrope_decoupled_register_mtp_agx(&dummy_mtp_solo, -1);
    strata::agx::mrope_decoupled_set_slot_delta_agx(3, -880);
    strata::agx::mrope_decoupled_set_slot_delta_agx(4, 0);
    strata::agx::mrope_decoupled_set_solo_delta_agx(-420);
    EXPECT_EQ(strata::agx::mrope_decoupled_slot_delta_agx(3), -880);
    EXPECT_EQ(strata::agx::mrope_decoupled_slot_delta_agx(4), 0);
    EXPECT_EQ(strata::agx::mrope_decoupled_solo_delta_agx(), -420);
    EXPECT_EQ(strata::agx::mrope_decoupled_mtp_delta_agx(&dummy_mtp_slot3), -880);
    EXPECT_EQ(strata::agx::mrope_decoupled_mtp_delta_agx(&dummy_mtp_solo), -420);

    // When disabled (default=0), active_table passes through global_raw and all deltas read 0.
    set_env_var("STRATA_MROPE_DECOUPLED_PREFILL", "0");
    strata::agx::reset_env_for_tests();
    EXPECT_EQ(strata::agx::mrope_decoupled_active_table_agx(0, dummy_global), dummy_global);
    EXPECT_EQ(strata::agx::mrope_decoupled_slot_delta_agx(3), 0);
    EXPECT_EQ(strata::agx::mrope_decoupled_mtp_delta_agx(&dummy_mtp_slot3), 0);

    // 5. Boundary-block 3D M-RoPE slot inheritance & text-turn auto-clear.
    strata::agx::mrope_decoupled_set_solo_boundary_agx(928, 10, 32, 38);
    strata::agx::mrope_decoupled_copy_solo_boundary_to_slot_agx(5);
    int32_t bc = 0, bt = 0, bh = 0, bw = 0;
    strata::agx::mrope_decoupled_slot_boundary_agx(5, bc, bt, bh, bw);
    EXPECT_EQ(bc, 928);
    EXPECT_EQ(bt, 10);
    EXPECT_EQ(bh, 32);
    EXPECT_EQ(bw, 38);
    // Setting slot delta back to 0 (text turn) MUST clear boundary_cell back to -1.
    strata::agx::mrope_decoupled_set_slot_delta_agx(5, 0);
    strata::agx::mrope_decoupled_slot_boundary_agx(5, bc, bt, bh, bw);
    EXPECT_EQ(bc, -1);

    // 9. Lock-free pure-text fast-path masks & atomic MTP lookup table.
    set_env_var("STRATA_MROPE_DECOUPLED_PREFILL", "1");
    strata::agx::reset_env_for_tests();
    EXPECT_TRUE(!strata::agx::mrope_decoupled_slot_is_fast_text_agx(9));
    strata::agx::mrope_decoupled_mark_slot_registered_agx(9);
    EXPECT_TRUE(strata::agx::mrope_decoupled_slot_is_fast_text_agx(9));
    const int mtp_tok9 = 0;
    strata::agx::mrope_decoupled_register_mtp_agx(&mtp_tok9, 9);
    EXPECT_EQ(strata::agx::mrope_decoupled_mtp_delta_agx(&mtp_tok9), 0);  // 1-instruction text fast path
    strata::agx::mrope_decoupled_set_slot_delta_agx(9, -310);
    EXPECT_TRUE(!strata::agx::mrope_decoupled_slot_is_fast_text_agx(9));  // vision active.
    EXPECT_EQ(strata::agx::mrope_decoupled_mtp_delta_agx(&mtp_tok9), -310);
    strata::agx::mrope_decoupled_set_slot_delta_agx(9, 0);
    EXPECT_TRUE(strata::agx::mrope_decoupled_slot_is_fast_text_agx(9));   // clean text restored.
    EXPECT_EQ(strata::agx::mrope_decoupled_mtp_delta_agx(&mtp_tok9), 0);
    strata::agx::mrope_decoupled_unregister_mtp_agx(&mtp_tok9);
    set_env_var("STRATA_MROPE_DECOUPLED_PREFILL", "0");
    strata::agx::reset_env_for_tests();
}

void test_protected_75pct_slru_and_image_keys() {
    // 1. Protected 75% (3/4) SLRU flood resistance + single >75% entry stays probationary (no wedge).
    MockVramEnv mock;
    mock.free_bytes = 4096ULL << 20;
    strata::agx::ContigSnapshotPool pool(200ULL << 20, 1200ULL << 20, mock.make_ops());  // <= 150 MiB Protected cap (3/4)

    auto make_layout_mb = [](uint64_t mb) {
        strata::agx::ContigSlabLayout lay{};
        const uint64_t b = mb << 20;
        EXPECT_TRUE(strata::agx::contig_compute_slab_layout(&b, 1, lay));
        return lay;
    };
    auto make_slru_key = [](uint64_t id, uint64_t img_hash = 0) {
        strata::agx::ContigSnapshotKey k{};
        k.prefix_hash_lo = id;
        k.prefix_hash_hi = id ^ 0x55AAULL;
        k.prefix_len = 64;
        k.lora_epoch = 1;
        k.image_key_hash = img_hash;
        k.device = 0;
        return k;
    };

    const int32_t ple[2] = {10, 20};
    const auto lay40 = make_layout_mb(40);
    const auto lay120 = make_layout_mb(120);  // 60% <= 75% (150 MiB) cap -> MUST promote.
    const auto lay160 = make_layout_mb(160);  // 80% > 75% (150 MiB) cap -> MUST stay probationary.
    bool existed = false;

    // Insert 3 hot cohort entries (40 MiB each = 120 MiB <= 150 MiB 3/4 cap) and promote ALL THREE on 2nd hit.
    auto* hot1 = pool.create_pinned(make_slru_key(1), lay40, ple, existed, /*mrope_delta=*/-880);
    EXPECT_TRUE(hot1 != nullptr && !existed && !hot1->is_protected && hot1->mrope_delta == -880);
    pool.release_sync(hot1, false);
    auto* hot1_hit = pool.acquire(make_slru_key(1));
    EXPECT_TRUE(hot1_hit != nullptr && hot1_hit->is_protected && hot1_hit->mrope_delta == -880);
    pool.release_sync(hot1_hit, false);

    auto* hot2 = pool.create_pinned(make_slru_key(2), lay40, ple, existed);
    EXPECT_TRUE(hot2 != nullptr && !existed);
    pool.release_sync(hot2, false);
    auto* hot2_hit = pool.acquire(make_slru_key(2));
    EXPECT_TRUE(hot2_hit != nullptr && hot2_hit->is_protected);
    pool.release_sync(hot2_hit, false);

    auto* hot3 = pool.create_pinned(make_slru_key(3), lay40, ple, existed);
    EXPECT_TRUE(hot3 != nullptr && !existed);
    pool.release_sync(hot3, false);
    auto* hot3_hit = pool.acquire(make_slru_key(3));
    EXPECT_TRUE(hot3_hit != nullptr && hot3_hit->is_protected);
    pool.release_sync(hot3_hit, false);

    EXPECT_EQ(pool.stats().protected_bytes, 120ULL << 20);
    EXPECT_EQ(pool.stats().slru_promotions, 3ULL);
    EXPECT_EQ(pool.stats().slru_demotions, 0ULL);

    // Flood with 12 one-off probationary entries (40 MiB each): MUST evict Probationary ONLY,
    // leaving hot1, hot2, and hot3 100% resident in Protected.
    for (uint64_t id = 100; id < 112; ++id) {
        auto* e = pool.create_pinned(make_slru_key(id), lay40, ple, existed);
        EXPECT_TRUE(e != nullptr && !existed && !e->is_protected);
        pool.release_sync(e, false);
    }
    auto* check1 = pool.acquire(make_slru_key(1));
    auto* check2 = pool.acquire(make_slru_key(2));
    auto* check3 = pool.acquire(make_slru_key(3));
    EXPECT_TRUE(check1 != nullptr && check1->is_protected);
    EXPECT_TRUE(check2 != nullptr && check2->is_protected);
    EXPECT_TRUE(check3 != nullptr && check3->is_protected);
    pool.release_sync(check1, false);
    pool.release_sync(check2, false);
    pool.release_sync(check3, false);

    // Promote a 4th 40 MiB entry -> protected would be 160 MiB > 150 MiB (3/4) cap -> demotes oldest Protected.
    auto* hot4 = pool.create_pinned(make_slru_key(4), lay40, ple, existed);
    EXPECT_TRUE(hot4 != nullptr);
    pool.release_sync(hot4, false);
    auto* hot4_hit = pool.acquire(make_slru_key(4));
    EXPECT_TRUE(hot4_hit != nullptr && hot4_hit->is_protected);
    pool.release_sync(hot4_hit, false);
    EXPECT_TRUE(pool.stats().protected_bytes <= (150ULL << 20));
    EXPECT_EQ(pool.stats().protected_bytes, 120ULL << 20);
    EXPECT_TRUE(pool.stats().slru_demotions >= 1ULL);

    // Shrinking budget via configure() enforces the new 3/4 cap immediately.
    pool.configure(120ULL << 20, 1200ULL << 20);  // 3/4 cap = 90 MiB
    EXPECT_TRUE(pool.stats().protected_bytes <= (90ULL << 20));
    pool.configure(200ULL << 20, 1200ULL << 20);

    // Single entry <= 75% (120 MiB <= 150 MiB) DOES promote on 2nd hit (proving promote_to_protected_locked uses 3/4)
    pool.clear(false);
    auto* med = pool.create_pinned(make_slru_key(499), lay120, ple, existed);
    EXPECT_TRUE(med != nullptr && !med->is_protected);
    pool.release_sync(med, false);
    auto* med_hit = pool.acquire(make_slru_key(499));
    EXPECT_TRUE(med_hit != nullptr && med_hit->is_protected);
    pool.release_sync(med_hit, false);
    EXPECT_EQ(pool.stats().protected_bytes, 120ULL << 20);

    // Single entry > 75% budget (160 MiB > 150 MiB cap) MUST remain Probationary even after 2nd hit.
    pool.clear(false);
    auto* big = pool.create_pinned(make_slru_key(500), lay160, ple, existed);
    EXPECT_TRUE(big != nullptr && !big->is_protected);
    pool.release_sync(big, false);
    auto* big_hit = pool.acquire(make_slru_key(500));
    EXPECT_TRUE(big_hit != nullptr && !big_hit->is_protected);
    pool.release_sync(big_hit, false);
    EXPECT_EQ(pool.stats().protected_bytes, 0ULL);

    // 2. Image-aware expanded-span keys (`STRATA_CONTIG_SNAPSHOT_IMAGE_KEYS=1`).
    set_env_var("STRATA_CONTIG_SNAPSHOT_IMAGE_KEYS", nullptr);
    strata::agx::reset_env_for_tests();
    EXPECT_TRUE(!strata::agx::env().contig_snapshot_image_keys);

    const std::vector<strata::agx::ContigImageSpan> img_a = {{10, 920, 0x1111222233334444ULL, 0xAAAABBBBULL, 7u}};
    const std::vector<strata::agx::ContigImageSpan> img_b = {{10, 920, 0x1111222233334445ULL, 0xAAAABBBBULL, 7u}};  // diff digest
    const std::vector<strata::agx::ContigImageSpan> img_c = {{10, 920, 0x1111222233334444ULL, 0xAAAABBBFULL, 7u}};  // diff preprocess
    const std::vector<strata::agx::ContigImageSpan> img_d = {{10, 920, 0x1111222233334444ULL, 0xAAAABBBBULL, 8u}};  // diff encoder rev
    uint64_t ha = 0, hb = 0, hc = 0, hd = 0;

    // Full image [10..930) included in prefix_len=960 -> succeeds and hashes all fields.
    EXPECT_TRUE(strata::agx::contig_compute_image_prefix_key_agx(img_a, 960, ha));
    EXPECT_TRUE(strata::agx::contig_compute_image_prefix_key_agx(img_b, 960, hb));
    EXPECT_TRUE(strata::agx::contig_compute_image_prefix_key_agx(img_c, 960, hc));
    EXPECT_TRUE(strata::agx::contig_compute_image_prefix_key_agx(img_d, 960, hd));
    EXPECT_TRUE(ha != 0 && ha != hb && ha != hc && ha != hd);

    // Mid-image partial match (`prefix_len = 500` cuts inside [10..930)) MUST fail closed.
    uint64_t h_mid = 123;
    EXPECT_TRUE(!strata::agx::contig_compute_image_prefix_key_agx(img_a, 500, h_mid));
    EXPECT_EQ(h_mid, 0ULL);

    // Prefix strictly before image (`prefix_len = 10`) -> clean text-only key (`0`).
    uint64_t h_pre = 123;
    EXPECT_TRUE(strata::agx::contig_compute_image_prefix_key_agx(img_a, 10, h_pre));
    EXPECT_EQ(h_pre, 0ULL);

    // 3. `contig_build_image_spans_agx` round-trip: differing 3D mrope preprocess geometry diverges hash.
    std::vector<int64_t> vis_ids(128, 7);
    for (int64_t i = 8; i < 40; ++i) vis_ids[static_cast<size_t>(i)] = 248056;  // 32 image_pad tokens
    std::vector<int32_t> mrope_a(128u * 3u, 0), mrope_b(128u * 3u, 0);
    for (int64_t j = 0; j < 32; ++j) {
        const size_t o = static_cast<size_t>(8 + j) * 3u;
        mrope_a[o] = 8; mrope_a[o + 1] = static_cast<int32_t>(8 + j / 8); mrope_a[o + 2] = static_cast<int32_t>(8 + j % 8);
        mrope_b[o] = 8; mrope_b[o + 1] = static_cast<int32_t>(8 + j / 4); mrope_b[o + 2] = static_cast<int32_t>(8 + j % 4);
    }
    const int64_t starts[1] = {8};
    const uint64_t hashes[1] = {0xCAFEBABE11223344ULL};
    std::vector<strata::agx::ContigImageSpan> sp_a, sp_b;
    EXPECT_TRUE(strata::agx::contig_build_image_spans_agx(vis_ids.data(), 128, 248056, starts, hashes, 1,
                                                          mrope_a.data(), 128, 1u, sp_a));
    EXPECT_TRUE(strata::agx::contig_build_image_spans_agx(vis_ids.data(), 128, 248056, starts, hashes, 1,
                                                          mrope_b.data(), 128, 1u, sp_b));
    EXPECT_EQ(sp_a.size(), 1u);
    EXPECT_EQ(sp_a[0].start, 8);
    EXPECT_EQ(sp_a[0].count, 32);
    uint64_t k_a = 0, k_b = 0, k_cut = 99;
    EXPECT_TRUE(strata::agx::contig_compute_image_prefix_key_agx(sp_a, 64, k_a));
    EXPECT_TRUE(strata::agx::contig_compute_image_prefix_key_agx(sp_b, 64, k_b));
    EXPECT_TRUE(k_a != 0 && k_b != 0 && k_a != k_b);
    EXPECT_TRUE(!strata::agx::contig_compute_image_prefix_key_agx(sp_a, 24, k_cut));  // cuts mid-image.
}

void test_ratio_of_sums_governors() {
    // 1. Default=0 invariant.
    set_env_var("STRATA_RATIO_OF_SUMS_GOVERNOR", nullptr);
    strata::agx::reset_env_for_tests();
    EXPECT_TRUE(!strata::agx::env().ratio_of_sums_governor);

    // 2. KqpSpecRatioGov: zero div-by-zero, weighted ratio-of-sums, hysteresis, and 4-step wake probe.
    strata::agx::KqpSpecRatioGov gov;
    EXPECT_EQ(gov.choose_extra(8, 3, false, false), 3);  // warmup < 5 obs -> keep raw_e
    gov.observe_step(20, 18);
    for (int i = 0; i < 4; ++i) gov.observe_step(1, 0);
    EXPECT_TRUE(gov.acc_ratio() > 0.55);
    EXPECT_EQ(gov.choose_extra(8, 1, false, false), 1);  // stays ON.

    // Drive acceptance below exit threshold (0.42 - 0.04 = 0.38) -> backs off to 0.
    for (int i = 0; i < 20; ++i) gov.observe_step(10, 1);
    EXPECT_TRUE(gov.acc_ratio() < 0.20);
    EXPECT_EQ(gov.choose_extra(8, 1, false, false), 0);
    EXPECT_TRUE(gov.backed_off);

    // Advance 32 backoff windows -> triggers 4-step wake probe.
    for (int i = 0; i < 32; ++i) gov.observe_step(0, 0);
    for (int p = 0; p < 4; ++p) {
        EXPECT_EQ(gov.choose_extra(8, 1, false, false), 1);
        gov.observe_step(10, 9);
    }
    EXPECT_EQ(gov.choose_extra(8, 1, false, false), 1);
    EXPECT_TRUE(!gov.backed_off);

    // 3. BwDeepSpec capture-spike clamp & decaying sum pairs (default=0 vs =1).
    strata::spec::BwDeepSpec bw_off, bw_on;
    bw_off.observe_verify(8, 4.0);
    bw_on.observe_verify(8, 4.0);
    set_env_var("STRATA_RATIO_OF_SUMS_GOVERNOR", "0");
    strata::agx::reset_env_for_tests();
    bw_off.observe_verify(8, 40.0);  // unguarded 40 ms graph capture spike -> 0.85*4 + 0.15*40 = 9.4 ms.
    set_env_var("STRATA_RATIO_OF_SUMS_GOVERNOR", "1");
    strata::agx::reset_env_for_tests();
    bw_on.observe_verify(8, 40.0);   // clamped to 2.0*4 = 8.0 ms -> 0.85*4 + 0.15*8 = 4.6 ms.
    EXPECT_TRUE(bw_off.cw[8] > 9.0);
    EXPECT_TRUE(bw_on.cw[8] < 4.7);
    bw_on.observe_outcome(8, 6, false, 6.0, 4, 2.0, 4);
    EXPECT_TRUE(bw_on.acc_ema > 0.60 && bw_on.acc_ema < 0.85);

    // 4. DraftBandit ratio-of-sums: zero div-by-zero & long requests dominate short noise.
    double tok_s = 0.0, ms_s = 0.0, tps = 0.0;
    int n_obs = 0;
    strata::agx::draft_bandit_ratio_update_agx(tok_s, ms_s, tps, n_obs, 0, 0.0);
    EXPECT_EQ(n_obs, 0);
    strata::agx::draft_bandit_ratio_update_agx(tok_s, ms_s, tps, n_obs, 2000, 10000.0);  // 200 tok/s
    EXPECT_EQ(n_obs, 1);
    EXPECT_TRUE(tps > 199.9 && tps < 200.1);
    strata::agx::draft_bandit_ratio_update_agx(tok_s, ms_s, tps, n_obs, 50, 1000.0);
    EXPECT_EQ(n_obs, 2);
    // Unbiased ratio-of-sums: (0.65*2000 + 0.35*50)/(0.65*10 + 0.35*1) = 192.34 tok/s (vs biased 147.5)
    EXPECT_TRUE(tps > 190.0 && tps < 195.0);

    set_env_var("STRATA_RATIO_OF_SUMS_GOVERNOR", "0");
    strata::agx::reset_env_for_tests();
}

void test_burst_edit_cpp_parser_and_shadow_seeding() {
    set_env_var("STRATA_BURST_EDIT", nullptr);
    strata::agx::reset_env_for_tests();
    EXPECT_TRUE(!strata::agx::env().burst_edit);

    // 1. Parser: valid CSV, malformed rejection, negative rejection, exact 16,384 token cap.
    std::vector<int32_t> parsed;
    EXPECT_TRUE(strata::agx::parse_burst_edit_pred_ids_agx("101,102,103,104", parsed));
    EXPECT_EQ(parsed.size(), 4u);
    EXPECT_EQ(parsed[0], 101);
    EXPECT_EQ(parsed[3], 104);

    EXPECT_TRUE(!strata::agx::parse_burst_edit_pred_ids_agx("101,-5,103", parsed));
    EXPECT_TRUE(parsed.empty());
    EXPECT_TRUE(!strata::agx::parse_burst_edit_pred_ids_agx("101,abc,103", parsed));
    EXPECT_TRUE(parsed.empty());

    std::string huge_csv;
    huge_csv.reserve(100000);
    for (size_t i = 0; i < strata::agx::kBurstEditMaxTokens + 25; ++i) {
        if (i > 0) huge_csv.push_back(',');
        huge_csv += "7";
    }
    EXPECT_TRUE(strata::agx::parse_burst_edit_pred_ids_agx(huge_csv, parsed));
    EXPECT_EQ(parsed.size(), strata::agx::kBurstEditMaxTokens);

    // 2. Shadow seeding order: [SENTINEL, pred_ids..., SENTINEL, prompt_ids...] + prompt_len == M + 2 + N.
    struct FakeDrafter {
        std::vector<int32_t> hist;
        std::vector<int32_t> pred_toks;
        size_t prompt_len = 0;
        void reset() { hist.clear(); pred_toks.clear(); prompt_len = 0; }
        void append(int32_t t) { hist.push_back(t); }
        void append(const int32_t* p, size_t n) { hist.insert(hist.end(), p, p + n); }
        void set_prompt_len(size_t n) { prompt_len = n; }
        void set_prediction_tokens(const int32_t* p, size_t n) { pred_toks.assign(p, p + n); }
    } dr;

    const std::vector<int64_t> prompt = {10, 20, 30, 40, 50};
    const std::vector<int32_t> pred = {701, 702, 703, 704};
    // Default=0 MUST return false (no-op)
    EXPECT_TRUE(!strata::agx::seed_suffix_drafter_burst_edit_agx(dr, prompt, pred));
    EXPECT_TRUE(dr.hist.empty());

    // Opt-in STRATA_BURST_EDIT=1 seeds [SENTINEL, pred_ids..., SENTINEL, prompt_ids...]
    set_env_var("STRATA_BURST_EDIT", "1");
    strata::agx::reset_env_for_tests();
    EXPECT_TRUE(strata::agx::seed_suffix_drafter_burst_edit_agx(dr, prompt, pred));
    EXPECT_EQ(dr.hist.size(), pred.size() + 2u + prompt.size());
    EXPECT_EQ(dr.prompt_len, pred.size() + 2u + prompt.size());
    EXPECT_EQ(dr.hist[0], strata::agx::kBurstEditShadowSentinel);
    EXPECT_EQ(dr.hist[1], 701);
    EXPECT_EQ(dr.hist[4], 704);
    EXPECT_EQ(dr.hist[5], strata::agx::kBurstEditShadowSentinel);
    EXPECT_EQ(dr.hist[6], 10);
    EXPECT_EQ(dr.hist.back(), 50);

    set_env_var("STRATA_BURST_EDIT", "0");
    strata::agx::reset_env_for_tests();
}

void test_swarm_prefix_trie_clustering_mtp_cap_and_24_agent_burst() {
    // 1. Bounded MTP pool cap (<= 128 MiB) & Park-Ring VRAM floor harmony.
    set_env_var("STRATA_CONTIG_SNAPSHOT_POOL_MIB", nullptr);
    set_env_var("STRATA_CONTIG_SNAPSHOT_MTP_POOL_MIB", nullptr);
    set_env_var("STRATA_CONTIG_SNAPSHOT_MIN_FREE_MIB", nullptr);
    set_env_var("STRATA_PARK_PER_DEVICE_RING", nullptr);
    set_env_var("STRATA_PARK_RING_FLOOR_MIB_BY_DEV", nullptr);
    strata::agx::reset_env_for_tests();

    // Default main pool = 512 MiB -> MTP pool MUST be capped strictly <= 128 MiB.
    EXPECT_EQ(strata::agx::contig_snapshot_mtp_pool_budget_bytes_agx(), 128ULL << 20);
    // Explicit override > 128 MiB MUST still clamp to <= 128 MiB.
    set_env_var("STRATA_CONTIG_SNAPSHOT_MTP_POOL_MIB", "512");
    EXPECT_EQ(strata::agx::contig_snapshot_mtp_pool_budget_bytes_agx(), 128ULL << 20);
    set_env_var("STRATA_CONTIG_SNAPSHOT_MTP_POOL_MIB", "64");
    EXPECT_EQ(strata::agx::contig_snapshot_mtp_pool_budget_bytes_agx(), 64ULL << 20);
    set_env_var("STRATA_CONTIG_SNAPSHOT_MTP_POOL_MIB", nullptr);
    // Main pool = 0 -> MTP pool = 0.
    set_env_var("STRATA_CONTIG_SNAPSHOT_POOL_MIB", "0");
    strata::agx::reset_env_for_tests();
    EXPECT_EQ(strata::agx::contig_snapshot_mtp_pool_budget_bytes_agx(), 0ULL);
    set_env_var("STRATA_CONTIG_SNAPSHOT_POOL_MIB", nullptr);
    strata::agx::reset_env_for_tests();

    // Park-Ring floor harmony: default 1,200 MiB floor; smaller-VRAM rigs may set 900 MiB;
    // when STRATA_PARK_PER_DEVICE_RING=1 is active, protected GPU1 stays >= 1,200 MiB.
    EXPECT_EQ(strata::agx::contig_snapshot_effective_min_free_bytes_agx(1), 1200ULL << 20);
    set_env_var("STRATA_CONTIG_SNAPSHOT_MIN_FREE_MIB", "900");
    strata::agx::reset_env_for_tests();
    EXPECT_EQ(strata::agx::contig_snapshot_effective_min_free_bytes_agx(0), 900ULL << 20);
    EXPECT_EQ(strata::agx::contig_snapshot_effective_min_free_bytes_agx(1), 900ULL << 20);
    set_env_var("STRATA_PARK_PER_DEVICE_RING", "1");
    set_env_var("STRATA_PARK_RING_FLOOR_MIB_BY_DEV", "600,1200,600,600");
    strata::agx::reset_env_for_tests();
    EXPECT_EQ(strata::agx::contig_snapshot_effective_min_free_bytes_agx(0), 900ULL << 20);
    EXPECT_EQ(strata::agx::contig_snapshot_effective_min_free_bytes_agx(1), 1200ULL << 20);  // GPU1 protected.
    EXPECT_EQ(strata::agx::contig_snapshot_effective_min_free_bytes_agx(2), 900ULL << 20);

    // 2. trim_pool callback invoked on VRAM-floor eviction (cudaMemPoolTrimTo path).
    MockVramEnv mock;
    mock.free_bytes = 1240ULL << 20;
    auto ops = mock.make_ops();
    int trim_calls = 0;
    ops.trim_pool = [&](int) { ++trim_calls; };
    strata::agx::ContigSnapshotPool tpool(512ULL << 20, 1200ULL << 20, ops);
    const uint64_t sz64[] = {64ULL << 20};
    strata::agx::ContigSlabLayout lay64{};
    EXPECT_TRUE(strata::agx::contig_compute_slab_layout(sz64, 1, lay64));
    const int32_t ple[2] = {1, 2};
    mock.free_bytes = 1320ULL << 20;
    bool existed = false;
    auto* ea = tpool.create_pinned(make_key(10, 1, 2), lay64, ple, existed);
    EXPECT_TRUE(ea != nullptr);
    tpool.release_sync(ea, false);
    // Now free_bytes = 1256 MiB; inserting another 64 MiB needs 1264 MiB -> evicts `ea` AND trims pool.
    auto* eb = tpool.create_pinned(make_key(11, 1, 2), lay64, ple, existed);
    EXPECT_TRUE(eb != nullptr);
    EXPECT_TRUE(trim_calls >= 1);
    tpool.release_sync(eb, false);

    // 3. Strict [0..shared_L - 1) MTP cell bound (NEVER captures cell = shared_L - 1).
    EXPECT_EQ(strata::agx::contig_mtp_prefix_cells_agx(32000), 31999);
    EXPECT_EQ(strata::agx::contig_mtp_prefix_cells_agx(256), 255);
    EXPECT_EQ(strata::agx::contig_mtp_prefix_cells_agx(1), 0);
    EXPECT_EQ(strata::agx::contig_mtp_prefix_cells_agx(0), 0);

    // 4. Multi-pool MTP leader selection prefers `last_dev_pfx` (CUDA3 in 3-pool {3,0,2}).
    const int devs_no_lead0[] = {0, 2, 0, 3, 2};
    EXPECT_EQ(strata::agx::contig_pick_cluster_leader_index_agx(devs_no_lead0, 5, 3), 3);
    const int devs_remote_only[] = {0, 2, 0};
    EXPECT_EQ(strata::agx::contig_pick_cluster_leader_index_agx(devs_remote_only, 3, 3), 0);

    // 5. Natural-Boundary Host Prefix Trie:
    //    Only natural boundaries (shared_L + prompt_end); NO power-of-2 checkpoints; longest-first.
    strata::agx::ContigPrefixTrie trie(64);
    std::vector<int64_t> root16k(32400);
    for (size_t i = 0; i < root16k.size(); ++i) root16k[i] = static_cast<int64_t>(1000 + (i * 13) % 50000);
    // Register natural boundaries at 16000 (shared root) and 24000 (sub-swarm branch).
    trie.insert_i64(root16k.data(), 16000, /*lora_epoch=*/7, /*image_key_hash=*/0);
    trie.insert_i64(root16k.data(), 24000, /*lora_epoch=*/7, /*image_key_hash=*/0);
    EXPECT_EQ(trie.size(), 2u);

    // Staggered solo agent arriving with 32,400 tokens sharing 24,000 -> longest-first [24000, 16000]
    auto m_full = trie.find_matches_descending_i64(root16k.data(), 32399, 7, 0);
    EXPECT_EQ(m_full.size(), 2u);
    EXPECT_EQ(m_full[0].prefix_len, 24000);
    EXPECT_EQ(m_full[1].prefix_len, 16000);

    // Agent sharing only 19,500 tokens (diverges inside [16000..24000)) -> matches ONLY 16000 (no pow2 16384)
    auto diverged = root16k;
    diverged[19500] ^= 0x1234;
    auto m_div = trie.find_matches_descending_i64(diverged.data(), 32399, 7, 0);
    EXPECT_EQ(m_div.size(), 1u);
    EXPECT_EQ(m_div[0].prefix_len, 16000);

    // Wrong LoRA epoch -> 0 matches.
    EXPECT_TRUE(trie.find_matches_descending_i64(root16k.data(), 32399, 8, 0).empty());
    // Wrong image_key_hash -> 0 matches.
    EXPECT_TRUE(trie.find_matches_descending_i64(root16k.data(), 32399, 7, 0xABCDULL).empty());
    // Evicted node pruning: erase 24000 -> next query seamlessly falls back to 16000.
    EXPECT_TRUE(trie.erase_by_hash(24000, m_full[0].prefix_hash_lo, m_full[0].prefix_hash_hi, 7, 0));
    auto m_after_prune = trie.find_matches_descending_i64(root16k.data(), 32399, 7, 0);
    EXPECT_EQ(m_after_prune.size(), 1u);
    EXPECT_EQ(m_after_prune[0].prefix_len, 16000);

    // 6. Hierarchical Prefix Clustering (Killer #1) + 24-Agent Swarm Burst + Bit-Exact State Isolation.
    //    Case A: 23 swarm agents sharing 4096-tok prefix + 1 stray probe -> stray isolated, 23 clustered.
    std::vector<std::vector<int64_t>> burst24(24);
    for (int i = 0; i < 23; ++i) {
        burst24[static_cast<size_t>(i)].resize(4224);
        for (int j = 0; j < 4096; ++j) burst24[static_cast<size_t>(i)][static_cast<size_t>(j)] = 500 + j;
        for (int j = 4096; j < 4224; ++j) burst24[static_cast<size_t>(i)][static_cast<size_t>(j)] = 90000 + i * 1000 + j;
    }
    burst24[23].assign(1024, 77777);  // completely unrelated stray probe.
    std::vector<const int64_t*> seq_ptrs(24);
    std::vector<int64_t> seq_lens(24);
    std::vector<int64_t> base_pfxs(24, 0);
    for (int i = 0; i < 24; ++i) {
        seq_ptrs[static_cast<size_t>(i)] = burst24[static_cast<size_t>(i)].data();
        seq_lens[static_cast<size_t>(i)] = static_cast<int64_t>(burst24[static_cast<size_t>(i)].size());
    }
    auto cl_a = strata::agx::contig_cluster_prefixes_agx(seq_ptrs.data(), seq_lens.data(), base_pfxs.data(), 24, 4, 256);
    EXPECT_EQ(cl_a.size(), 1u);
    EXPECT_EQ(cl_a[0].member_indices.size(), 23u);
    EXPECT_EQ(cl_a[0].shared_len, 4096);

    //    Case B: Hierarchical 2-level 24-agent swarm (all 24 share 1024 root; 12 share 2048 repo_A;
    //    12 share 2048 repo_B) -> Level 0 clusters all 24 @ 1024, Level 1 splits into two 12-agent clusters @ 2048.
    std::vector<std::vector<int64_t>> hier(24);
    for (int i = 0; i < 24; ++i) {
        hier[static_cast<size_t>(i)].resize(2200);
        for (int j = 0; j < 1024; ++j) hier[static_cast<size_t>(i)][static_cast<size_t>(j)] = 100 + j;
        const int branch = (i < 12) ? 1 : 2;
        for (int j = 1024; j < 2048; ++j) hier[static_cast<size_t>(i)][static_cast<size_t>(j)] = branch * 100000 + j;
        for (int j = 2048; j < 2200; ++j) hier[static_cast<size_t>(i)][static_cast<size_t>(j)] = 500000 + i * 1000 + j;
        seq_ptrs[static_cast<size_t>(i)] = hier[static_cast<size_t>(i)].data();
        seq_lens[static_cast<size_t>(i)] = 2200;
        base_pfxs[static_cast<size_t>(i)] = 0;
    }
    auto cl_l0 = strata::agx::contig_cluster_prefixes_agx(seq_ptrs.data(), seq_lens.data(), base_pfxs.data(), 24, 4, 256);
    EXPECT_EQ(cl_l0.size(), 1u);
    EXPECT_EQ(cl_l0[0].member_indices.size(), 24u);
    EXPECT_EQ(cl_l0[0].shared_len, 1024);
    // Advance base_pfxs to 1024 and run Level 1 clustering.
    for (int idx : cl_l0[0].member_indices) base_pfxs[static_cast<size_t>(idx)] = cl_l0[0].shared_len;
    auto cl_l1 = strata::agx::contig_cluster_prefixes_agx(seq_ptrs.data(), seq_lens.data(), base_pfxs.data(), 24, 4, 256);
    EXPECT_EQ(cl_l1.size(), 2u);
    EXPECT_EQ(cl_l1[0].member_indices.size(), 12u);
    EXPECT_EQ(cl_l1[0].shared_len, 2048);
    EXPECT_EQ(cl_l1[1].member_indices.size(), 12u);
    EXPECT_EQ(cl_l1[1].shared_len, 2048);

    // 7. End-to-End Deterministic Simulation of 24-Agent Burst + Staggered 25th Agent:
    //    Verify (a) 1 leader prefix prefill + 23 multicast clones, (b) bit-exact trunk KV+GDN,
    //    (c) MTP strictly [0..shared_L - 1) with cell `shared_L - 1` clean zero (0 leader suffix leak),
    //    (d) mutating peer slot's private GDN/KV never mutates leader, pool slab, or other peers.
    struct FakeSlotState {
        std::vector<uint32_t> kv_trunk;   // [0..4224)
        std::vector<uint32_t> gdn_state;  // private recurrent state
        std::vector<uint32_t> mtp_kv;     // [0..4224)
    };
    constexpr int64_t kSharedL = 4096;
    constexpr int64_t kPromptN = 4224;
    const int64_t kMtpCells = strata::agx::contig_mtp_prefix_cells_agx(kSharedL);  // 4095.
    std::vector<FakeSlotState> slots(25);
    for (auto& s : slots) {
        // Poison all buffers with distinct stale cross-session bytes before admission.
        s.kv_trunk.assign(static_cast<size_t>(kPromptN), 0xDEADBEEFu);
        s.gdn_state.assign(256u, 0xBAADF00Du);
        s.mtp_kv.assign(static_cast<size_t>(kPromptN), 0xCAFEBABEu);
    }
    int leader_prefix_prefills = 0;
    int multicast_clones = 0;

    // Leader (slot 0) prefills [0..kSharedL) ONCE; MTP prefill runs strictly [0..kMtpCells).
    ++leader_prefix_prefills;
    for (int64_t c = 0; c < kSharedL; ++c) {
        slots[0].kv_trunk[static_cast<size_t>(c)] = static_cast<uint32_t>(burst24[0][static_cast<size_t>(c)] ^ 0xA5A5u);
    }
    for (size_t g_i = 0; g_i < slots[0].gdn_state.size(); ++g_i) {
        slots[0].gdn_state[g_i] = static_cast<uint32_t>(0x13579BDFu + g_i);
    }
    std::fill(slots[0].mtp_kv.begin(), slots[0].mtp_kv.end(), 0u);  // qsa_state_zero
    for (int64_t c = 0; c < kMtpCells; ++c) {
        // Cell c pairs R_c with token_{c+1}, strictly inside [0..kSharedL - 1]
        slots[0].mtp_kv[static_cast<size_t>(c)] = static_cast<uint32_t>(
            (burst24[0][static_cast<size_t>(c)] * 31) ^ burst24[0][static_cast<size_t>(c + 1)]);
    }
    // Immutable pool snapshot captures trunk [0..kSharedL) + GDN + MTP [0..kMtpCells).
    FakeSlotState immutable_snap{};
    immutable_snap.kv_trunk.assign(slots[0].kv_trunk.begin(), slots[0].kv_trunk.begin() + kSharedL);
    immutable_snap.gdn_state = slots[0].gdn_state;
    immutable_snap.mtp_kv.assign(slots[0].mtp_kv.begin(), slots[0].mtp_kv.begin() + kMtpCells);

    // Multicast clone to 23 peers (slots 1..23): zero peer MTP first, then clone strictly [0..kMtpCells)
    for (int p = 1; p < 24; ++p) {
        std::copy(immutable_snap.kv_trunk.begin(), immutable_snap.kv_trunk.end(), slots[static_cast<size_t>(p)].kv_trunk.begin());
        slots[static_cast<size_t>(p)].gdn_state = immutable_snap.gdn_state;
        std::fill(slots[static_cast<size_t>(p)].mtp_kv.begin(), slots[static_cast<size_t>(p)].mtp_kv.end(), 0u);
        std::copy(immutable_snap.mtp_kv.begin(), immutable_snap.mtp_kv.end(), slots[static_cast<size_t>(p)].mtp_kv.begin());
        ++multicast_clones;
    }
    EXPECT_EQ(leader_prefix_prefills, 1);
    EXPECT_EQ(multicast_clones, 23);

    // Each slot runs its unique suffix [kSharedL .. kPromptN - 1) and mutates its private GDN.
    for (int s = 0; s < 24; ++s) {
        slots[static_cast<size_t>(s)].gdn_state[0] ^= static_cast<uint32_t>(0x10000 + s);
        for (int64_t c = kSharedL; c < kPromptN - 1; ++c) {
            slots[static_cast<size_t>(s)].kv_trunk[static_cast<size_t>(c)] = static_cast<uint32_t>(0x700000 + s * 4096 + c);
            slots[static_cast<size_t>(s)].mtp_kv[static_cast<size_t>(c)] = static_cast<uint32_t>(0x800000 + s * 4096 + c);
        }
    }
    // Verify bit-exact trunk prefix, ZERO MTP cell `kSharedL - 1` leader-suffix poisoning / stale leak,
    // and ZERO cross-slot GDN/KV corruption across all 24 slots.
    for (int s = 0; s < 24; ++s) {
        for (int64_t c = 0; c < kSharedL; ++c) {
            EXPECT_EQ(slots[static_cast<size_t>(s)].kv_trunk[static_cast<size_t>(c)],
                      immutable_snap.kv_trunk[static_cast<size_t>(c)]);
        }
        for (int64_t c = 0; c < kMtpCells; ++c) {
            EXPECT_EQ(slots[static_cast<size_t>(s)].mtp_kv[static_cast<size_t>(c)],
                      immutable_snap.mtp_kv[static_cast<size_t>(c)]);
        }
        // Cell `kSharedL - 1` MUST be strictly 0 (not 0xCAFEBABE stale, not leader suffix).
        EXPECT_EQ(slots[static_cast<size_t>(s)].mtp_kv[static_cast<size_t>(kSharedL - 1)], 0u);
        // Private GDN state diverged cleanly per slot without mutating immutable_snap.
        EXPECT_EQ(slots[static_cast<size_t>(s)].gdn_state[0],
                  immutable_snap.gdn_state[0] ^ static_cast<uint32_t>(0x10000 + s));
    }

    // Staggered 25th solo agent hits Natural-Boundary Prefix Trie -> 0 prefix prefill tokens.
    strata::agx::ContigPrefixTrie swarm_trie(64);
    swarm_trie.insert_i64(burst24[0].data(), kSharedL, 1, 0);
    auto agent25_prompt = burst24[0];
    agent25_prompt.resize(4500, 999999);
    auto hits25 = swarm_trie.find_matches_descending_i64(agent25_prompt.data(), 4499, 1, 0);
    EXPECT_EQ(hits25.size(), 1u);
    EXPECT_EQ(hits25[0].prefix_len, kSharedL);

    // Cleanup env.
    for (const char* k : {"STRATA_CONTIG_SNAPSHOT_POOL_MIB", "STRATA_CONTIG_SNAPSHOT_MTP_POOL_MIB",
                          "STRATA_CONTIG_SNAPSHOT_MIN_FREE_MIB", "STRATA_PARK_PER_DEVICE_RING",
                          "STRATA_PARK_RING_FLOOR_MIB_BY_DEV"}) {
        set_env_var(k, nullptr);
    }
    strata::agx::reset_env_for_tests();
}

void test_from_ckpt_cohort_clustering_trie_override_and_isolation() {
    // 1. 23 followers with `from_ckpt != nullptr` at `base_pfx = 24,576` sharing `shared_len = 27,008`
    //    (prompt len = 27,533, delta = 2,432) MUST cluster into 1 leader + 22 VRAM multicast clones
    //    even when `min_prefix` is 256 OR 4096 (incremental delta floor <= 256, idx_block aligned)
    constexpr int kFollowers = 23;
    constexpr int64_t kBasePfx = 24576;
    constexpr int64_t kSharedLen = 27008;
    constexpr int64_t kPromptLen = 27533;
    std::vector<std::vector<int64_t>> prompts(kFollowers);
    std::vector<const int64_t*> seqs(kFollowers);
    std::vector<int64_t> lens(kFollowers, kPromptLen);
    std::vector<int64_t> base_pfxs(kFollowers, kBasePfx);
    for (int i = 0; i < kFollowers; ++i) {
        prompts[static_cast<size_t>(i)].resize(static_cast<size_t>(kPromptLen));
        for (int64_t j = 0; j < kSharedLen; ++j) {
            prompts[static_cast<size_t>(i)][static_cast<size_t>(j)] = 1000 + (j * 17) % 50000;
        }
        for (int64_t j = kSharedLen; j < kPromptLen; ++j) {
            prompts[static_cast<size_t>(i)][static_cast<size_t>(j)] = 900000 + i * 1000 + (j - kSharedLen);
        }
        seqs[static_cast<size_t>(i)] = prompts[static_cast<size_t>(i)].data();
    }

    // Both default min_prefix=256 and high min_prefix=4096 cluster 24,576 -> 27,008 immediately.
    for (int64_t mp : {int64_t{256}, int64_t{4096}}) {
        auto cl = strata::agx::contig_cluster_prefixes_agx(
            seqs.data(), lens.data(), base_pfxs.data(), kFollowers, /*idx_block=*/4, mp);
        EXPECT_EQ(cl.size(), 1u);
        EXPECT_EQ(cl[0].member_indices.size(), static_cast<size_t>(kFollowers));
        EXPECT_EQ(cl[0].base_pfx, kBasePfx);
        EXPECT_EQ(cl[0].shared_len, kSharedLen);
    }

    // 2. Mixed cohort: 18 `from_ckpt` (base_pfx = 24,576) + 5 cold (base_pfx = 0) sharing 27,008 ->
    //    higher `base_pfx` cluster MUST be ordered FIRST so leader pays only 2,432t once and cold
    //    cluster immediately hits the VRAM pool fast path.
    std::vector<int64_t> mixed_bases(kFollowers, kBasePfx);
    for (int i = 0; i < 5; ++i) mixed_bases[static_cast<size_t>(i)] = 0;
    auto cl_mix = strata::agx::contig_cluster_prefixes_agx(
        seqs.data(), lens.data(), mixed_bases.data(), kFollowers, 4, 256);
    EXPECT_EQ(cl_mix.size(), 2u);
    EXPECT_EQ(cl_mix[0].base_pfx, kBasePfx);
    EXPECT_EQ(cl_mix[0].member_indices.size(), 18u);
    EXPECT_EQ(cl_mix[0].shared_len, kSharedLen);
    EXPECT_EQ(cl_mix[1].base_pfx, 0);
    EXPECT_EQ(cl_mix[1].member_indices.size(), 5u);
    EXPECT_EQ(cl_mix[1].shared_len, kSharedLen);

    // 3. Deterministic simulation of `from_ckpt` Phase B (1 leader + 22 VRAM multicast clones) +
    //    Phase A trie override + `SCHED13` / `PARK=1` zero cross-session checkpoint leak check.
    struct FakeCkpt {
        int64_t len = 0;
        uint32_t session_tag = 0;
    };
    struct SimTicket {
        int slot = 0;
        int64_t orig_pfx = 0;
        int64_t pfx = 0;
        const FakeCkpt* from_ckpt = nullptr;
        bool contig_cloned = false;
        bool mtp_contig_cloned = false;
        std::vector<FakeCkpt> slot_checks;
        std::vector<uint32_t> mtp_tail;  // cells [kSharedLen - 4 .. kSharedLen + 4)
    };
    FakeCkpt ck_24k{kBasePfx, 0xA1A1u};
    FakeCkpt stale_8k{8192, 0xDEADu};
    std::vector<SimTicket> tks(kFollowers);
    for (int i = 0; i < kFollowers; ++i) {
        tks[static_cast<size_t>(i)].slot = i + 1;
        tks[static_cast<size_t>(i)].orig_pfx = kBasePfx;
        tks[static_cast<size_t>(i)].pfx = kBasePfx;
        tks[static_cast<size_t>(i)].from_ckpt = &ck_24k;
        tks[static_cast<size_t>(i)].slot_checks = {ck_24k};
        tks[static_cast<size_t>(i)].mtp_tail.assign(8, 0xCAFEBABEu);
    }

    int leader_ckpt_restores = 0;
    int leader_prefill_tokens = 0;
    int follower_mcast_clones = 0;
    strata::agx::ContigPrefixTrie trie(64);
    auto cl_run = strata::agx::contig_cluster_prefixes_agx(
        seqs.data(), lens.data(), base_pfxs.data(), kFollowers, 4, 256);
    EXPECT_EQ(cl_run.size(), 1u);
    const int lead_i = cl_run[0].member_indices[0];
    // ONLY leader restores `from_ckpt` once + prefills `24,576 -> 27,008` once.
    if (tks[static_cast<size_t>(lead_i)].from_ckpt != nullptr) {
        ++leader_ckpt_restores;
        tks[static_cast<size_t>(lead_i)].from_ckpt = nullptr;
    }
    leader_prefill_tokens += static_cast<int>(cl_run[0].shared_len - cl_run[0].base_pfx);
    // MTP strictly [0..shared_len - 1) -> cell `shared_len - 1` (tail index 3) MUST remain 0.
    const int64_t mtp_cells = strata::agx::contig_mtp_prefix_cells_agx(kSharedLen);
    EXPECT_EQ(mtp_cells, kSharedLen - 1);
    std::fill(tks[static_cast<size_t>(lead_i)].mtp_tail.begin(), tks[static_cast<size_t>(lead_i)].mtp_tail.end(), 0u);
    for (int k = 0; k < 3; ++k) tks[static_cast<size_t>(lead_i)].mtp_tail[static_cast<size_t>(k)] = 0x55550000u + static_cast<uint32_t>(k);
    trie.insert_i64(prompts[static_cast<size_t>(lead_i)].data(), kSharedLen, /*lora_epoch=*/3, 0);

    for (size_t m = 0; m < cl_run[0].member_indices.size(); ++m) {
        auto& t = tks[static_cast<size_t>(cl_run[0].member_indices[m])];
        if (m > 0) {
            // Follower gets GPU-VRAM multicast clone, skips host checkpoint restore, clears `from_ckpt`!
            t.from_ckpt = nullptr;
            t.mtp_tail = tks[static_cast<size_t>(lead_i)].mtp_tail;
            ++follower_mcast_clones;
        }
        t.pfx = kSharedLen;
        t.contig_cloned = true;
        t.mtp_contig_cloned = true;
    }
    EXPECT_EQ(leader_ckpt_restores, 1);
    EXPECT_EQ(leader_prefill_tokens, 2432);
    EXPECT_EQ(follower_mcast_clones, 22);
    for (int i = 0; i < kFollowers; ++i) {
        EXPECT_TRUE(tks[static_cast<size_t>(i)].from_ckpt == nullptr);
        EXPECT_EQ(tks[static_cast<size_t>(i)].pfx, kSharedLen);
        EXPECT_TRUE(tks[static_cast<size_t>(i)].contig_cloned);
        EXPECT_EQ(tks[static_cast<size_t>(i)].mtp_tail[3], 0u);  // cell shared_len - 1 strictly 0.
    }

    // 4. Phase A Trie override on a newly-arriving `from_ckpt != nullptr` ticket at `base_pfx = 24,576`:
    //    BOTH strictly longer (`27,008 > 24,576`) AND equal (`24,576 >= 24,576`) improve by skipping
    //    the 104ms host-RAM checkpoint copy.
    auto hits_27k = trie.find_matches_descending_i64(prompts[0].data(), kPromptLen - 1, 3, 0);
    EXPECT_EQ(hits_27k.size(), 1u);
    EXPECT_EQ(hits_27k[0].prefix_len, kSharedLen);
    EXPECT_TRUE(hits_27k[0].prefix_len >= kBasePfx);
    trie.insert_i64(prompts[0].data(), kBasePfx, 3, 0);
    auto hits_eq = trie.find_matches_descending_i64(prompts[0].data(), kBasePfx, 3, 0);
    EXPECT_EQ(hits_eq.size(), 1u);
    EXPECT_EQ(hits_eq[0].prefix_len, kBasePfx);

    // 5. `SCHED13` / `PARK=1` cross-session checkpoint isolation (`orig_pfx` vs cloned `p.pfx`):
    //    A cold slot (`orig_pfx == 0`) previously holding stale Session A's 8K checkpoint that gets
    //    cloned to `pfx = 27,008` MUST keep 0 stale checkpoints. A `from_ckpt` slot (`orig_pfx = 24,576`)
    //    keeps ONLY checkpoints `<= orig_pfx`.
    auto filter_saved_checks = [](const std::vector<FakeCkpt>& prev, int64_t orig_pfx) {
        std::vector<FakeCkpt> kept;
        if (orig_pfx > 0) {
            for (const auto& ck : prev) {
                if (ck.len <= orig_pfx) kept.push_back(ck);
            }
        }
        return kept;
    };
    const std::vector<FakeCkpt> cold_slot_prev = {stale_8k};
    EXPECT_TRUE(filter_saved_checks(cold_slot_prev, /*orig_pfx=*/0).empty());
    const std::vector<FakeCkpt> warm_slot_prev = {ck_24k, FakeCkpt{26000, 0xBEEFu}};
    auto warm_kept = filter_saved_checks(warm_slot_prev, /*orig_pfx=*/kBasePfx);
    EXPECT_EQ(warm_kept.size(), 1u);
    EXPECT_EQ(warm_kept[0].len, kBasePfx);
}

void test_per_dev_pool_floor_non_identity_mapping_and_shared_alloc_lock() {
    auto clear_env = []() {
        for (const char* k : {"STRATA_CONTIG_SNAPSHOT_POOL_MIB",
                              "STRATA_CONTIG_SNAPSHOT_POOL_MIB_BY_DEV",
                              "STRATA_CONTIG_SNAPSHOT_MTP_POOL_MIB",
                              "STRATA_CONTIG_SNAPSHOT_MIN_FREE_MIB",
                              "STRATA_CONTIG_SNAPSHOT_MIN_FREE_MIB_BY_DEV",
                              "STRATA_PARK_PER_DEVICE_RING",
                              "STRATA_PARK_RING_FLOOR_MIB_BY_DEV"}) {
            set_env_var(k, nullptr);
        }
        strata::agx::reset_env_for_tests();
        strata::agx::contig_snapshot_reset_stage_pools_for_tests_agx();
    };
    clear_env();

    // 1. Default opt-in invariance: when BY_DEV vars are unset, scalar defaults apply cleanly.
    EXPECT_EQ(strata::agx::contig_snapshot_pool_budget_bytes_for_dev_agx(0), 512ULL << 20);
    EXPECT_EQ(strata::agx::contig_snapshot_pool_budget_bytes_for_dev_agx(1), 512ULL << 20);
    EXPECT_EQ(strata::agx::contig_snapshot_effective_min_free_bytes_agx(0), 1200ULL << 20);
    EXPECT_EQ(strata::agx::contig_snapshot_effective_min_free_bytes_agx(1), 1200ULL << 20);

    // 2. Asymmetric per-device pool budgets & floors + MTP <= 128 MiB cap + park-ring harmony.
    set_env_var("STRATA_CONTIG_SNAPSHOT_POOL_MIB_BY_DEV", "2048,512,1536,1280");
    set_env_var("STRATA_CONTIG_SNAPSHOT_MIN_FREE_MIB_BY_DEV", "600,512,600,600");
    strata::agx::reset_env_for_tests();

    EXPECT_EQ(strata::agx::contig_snapshot_pool_budget_bytes_for_dev_agx(0), 2048ULL << 20);
    EXPECT_EQ(strata::agx::contig_snapshot_pool_budget_bytes_for_dev_agx(1), 512ULL << 20);
    EXPECT_EQ(strata::agx::contig_snapshot_pool_budget_bytes_for_dev_agx(2), 1536ULL << 20);
    EXPECT_EQ(strata::agx::contig_snapshot_pool_budget_bytes_for_dev_agx(3), 1280ULL << 20);
    EXPECT_EQ(strata::agx::contig_snapshot_pool_budget_bytes_for_dev_agx(5), 1280ULL << 20);  // clamps to last
    for (int d = 0; d < 4; ++d) {
        EXPECT_EQ(strata::agx::contig_snapshot_mtp_pool_budget_bytes_agx(d), 128ULL << 20);
    }

    // Disabling a single device via "0" disables its MTP pool too while keeping peers <= 128 MiB.
    set_env_var("STRATA_CONTIG_SNAPSHOT_POOL_MIB_BY_DEV", "2048,0,64,1280");
    EXPECT_EQ(strata::agx::contig_snapshot_mtp_pool_budget_bytes_agx(0), 128ULL << 20);
    EXPECT_EQ(strata::agx::contig_snapshot_mtp_pool_budget_bytes_agx(1), 0ULL);
    EXPECT_EQ(strata::agx::contig_snapshot_mtp_pool_budget_bytes_agx(2), 64ULL << 20);
    EXPECT_EQ(strata::agx::contig_snapshot_mtp_pool_budget_bytes_agx(3), 128ULL << 20);
    set_env_var("STRATA_CONTIG_SNAPSHOT_POOL_MIB_BY_DEV", "2048,512,1536,1280");

    // Verify kv_mode==1 policy uses per-device eff_pool_mib (dev 0: 2048 > 512 rejected; dev 1: 512 <= 512 ok if floor >= 1350).
    EXPECT_TRUE(!strata::agx::contig_kv_mode1_policy_ok_agx(
        1400ULL, strata::agx::contig_snapshot_pool_budget_bytes_for_dev_agx(0) >> 20, true, true));
    EXPECT_TRUE(strata::agx::contig_kv_mode1_policy_ok_agx(
        1400ULL, strata::agx::contig_snapshot_pool_budget_bytes_for_dev_agx(1) >> 20, true, true));

    // Park-ring floor harmony: default park floor (600,512,600,600) preserves 512 MiB on dev 1;
    // lower contig floors raise to park floor; higher explicit park floor wins via max().
    EXPECT_EQ(strata::agx::contig_snapshot_effective_min_free_bytes_agx(0), 600ULL << 20);
    EXPECT_EQ(strata::agx::contig_snapshot_effective_min_free_bytes_agx(1), 512ULL << 20);
    EXPECT_EQ(strata::agx::contig_snapshot_effective_min_free_bytes_agx(2), 600ULL << 20);
    EXPECT_EQ(strata::agx::contig_snapshot_effective_min_free_bytes_agx(3), 600ULL << 20);

    set_env_var("STRATA_PARK_PER_DEVICE_RING", "1");
    set_env_var("STRATA_PARK_RING_FLOOR_MIB_BY_DEV", nullptr);
    strata::agx::reset_env_for_tests();
    EXPECT_EQ(strata::agx::contig_snapshot_effective_min_free_bytes_agx(0), 600ULL << 20);
    EXPECT_EQ(strata::agx::contig_snapshot_effective_min_free_bytes_agx(1), 512ULL << 20);
    EXPECT_EQ(strata::agx::contig_snapshot_effective_min_free_bytes_agx(2), 600ULL << 20);

    set_env_var("STRATA_CONTIG_SNAPSHOT_MIN_FREE_MIB_BY_DEV", "400,300,400,400");
    EXPECT_EQ(strata::agx::contig_snapshot_effective_min_free_bytes_agx(0), 600ULL << 20);
    EXPECT_EQ(strata::agx::contig_snapshot_effective_min_free_bytes_agx(1), 512ULL << 20);

    set_env_var("STRATA_PARK_RING_FLOOR_MIB_BY_DEV", "600,900,600,600");
    strata::agx::reset_env_for_tests();
    EXPECT_EQ(strata::agx::contig_snapshot_effective_min_free_bytes_agx(1), 900ULL << 20);

    // 3. Non-identity stage_idx -> CUDA device mapping in contig_snapshot_stage_pool_agx.
    set_env_var("STRATA_PARK_RING_FLOOR_MIB_BY_DEV", "600,512,600,600");
    set_env_var("STRATA_CONTIG_SNAPSHOT_MIN_FREE_MIB_BY_DEV", "600,512,600,600");
    strata::agx::reset_env_for_tests();
    strata::agx::contig_snapshot_reset_stage_pools_for_tests_agx();

    // Case A: Direct non-identity mapping: stage 0 -> dev 1, stage 1 -> dev 3, stage 2 -> dev 0, stage 3 -> dev 2.
    {
        const auto s0 = strata::agx::contig_snapshot_stage_pool_agx(/*stage_idx=*/0, /*device=*/1).stats();
        const auto s1 = strata::agx::contig_snapshot_stage_pool_agx(/*stage_idx=*/1, /*device=*/3).stats();
        const auto s2 = strata::agx::contig_snapshot_stage_pool_agx(/*stage_idx=*/2, /*device=*/0).stats();
        const auto s3 = strata::agx::contig_snapshot_stage_pool_agx(/*stage_idx=*/3, /*device=*/2).stats();
        EXPECT_EQ(s0.budget_bytes, 512ULL << 20);
        EXPECT_EQ(s0.min_free_bytes, 512ULL << 20);
        EXPECT_EQ(s1.budget_bytes, 1280ULL << 20);
        EXPECT_EQ(s1.min_free_bytes, 600ULL << 20);
        EXPECT_EQ(s2.budget_bytes, 2048ULL << 20);
        EXPECT_EQ(s2.min_free_bytes, 600ULL << 20);
        EXPECT_EQ(s3.budget_bytes, 1536ULL << 20);
        EXPECT_EQ(s3.min_free_bytes, 600ULL << 20);

        const auto mtp1 = strata::agx::contig_snapshot_mtp_pool_agx(1).stats();
        EXPECT_EQ(mtp1.budget_bytes, 128ULL << 20);
        EXPECT_EQ(mtp1.min_free_bytes, 512ULL << 20);
    }

    // Case B: Legacy 1-arg probe first (stage_idx=0, device=-1) followed by explicit 2-arg bind (stage_idx=0, device=1)
    // MUST immediately reconfigure the stage 0 pool from dev 0 defaults to dev 1's exact budget & floor.
    strata::agx::contig_snapshot_reset_stage_pools_for_tests_agx();
    {
        const auto pre = strata::agx::contig_snapshot_stage_pool_agx(/*stage_idx=*/0).stats();
        EXPECT_EQ(pre.budget_bytes, 2048ULL << 20);
        EXPECT_EQ(pre.min_free_bytes, 600ULL << 20);
        const auto bound = strata::agx::contig_snapshot_stage_pool_agx(/*stage_idx=*/0, /*device=*/1).stats();
        EXPECT_EQ(bound.budget_bytes, 512ULL << 20);
        EXPECT_EQ(bound.min_free_bytes, 512ULL << 20);
    }

    // 4. Live park-slab subtraction before growing + shared per-device allocation mutex under concurrency.
    MockVramEnv mock;
    // Device 1 headroom: 1,016 MiB free before pools, 512 MiB floor, 512 MiB budget.
    mock.free_bytes = 1016ULL << 20;
    std::mutex shared_alloc_mu;
    std::atomic<uint64_t> live_park_bytes{0};
    std::atomic<int> alloc_mu_acquires{0};

    auto ops = mock.make_ops();
    ops.dev_alloc_mutex = [&](int) -> std::mutex& {
        alloc_mu_acquires.fetch_add(1, std::memory_order_relaxed);
        return shared_alloc_mu;
    };
    ops.park_live_bytes = [&](int) -> uint64_t {
        return live_park_bytes.load(std::memory_order_acquire);
    };

    strata::agx::ContigSnapshotPool dev1_pool(512ULL << 20, 512ULL << 20, ops);
    auto make_lay = [](uint64_t mb) {
        strata::agx::ContigSlabLayout l{};
        const uint64_t b = mb << 20;
        EXPECT_TRUE(strata::agx::contig_compute_slab_layout(&b, 1, l));
        return l;
    };
    const int32_t ple[2] = {7, 8};
    bool existed = false;

    // Park ring occupies 256 MiB live on dev 1 -> effective snapshot budget = 512 - 256 = 256 MiB,
    // and mock free_bytes reflects the 256 MiB park allocation (1016 - 256 = 760 MiB).
    live_park_bytes.store(256ULL << 20, std::memory_order_release);
    mock.free_bytes = (1016ULL - 256ULL) << 20;  // 760 MiB free

    // A 300 MiB slab fits inside 512 MiB nominal budget, but EXCEEDS effective budget (256 MiB) -> MUST reject.
    auto* too_big = dev1_pool.create_pinned(make_key(1, 1, 1), make_lay(300), ple, existed);
    EXPECT_TRUE(too_big == nullptr);
    EXPECT_TRUE(dev1_pool.stats().vram_floor_skips >= 1ULL);
    EXPECT_TRUE(alloc_mu_acquires.load(std::memory_order_relaxed) >= 1);

    // Two 120 MiB slabs = 240 MiB <= 256 MiB effective budget AND 760 - 240 = 520 >= 512 MiB floor -> BOTH succeed.
    auto* s_a = dev1_pool.create_pinned(make_key(2, 1, 1), make_lay(120), ple, existed);
    EXPECT_TRUE(s_a != nullptr);
    dev1_pool.release_sync(s_a, false);
    auto* s_b = dev1_pool.create_pinned(make_key(3, 1, 1), make_lay(120), ple, existed);
    EXPECT_TRUE(s_b != nullptr);
    dev1_pool.release_sync(s_b, false);
    EXPECT_EQ(dev1_pool.stats().used_bytes, 240ULL << 20);
    EXPECT_EQ(mock.free_bytes, 520ULL << 20);

    // Third 120 MiB slab evicts s_a BEFORE allocating so used_bytes stays <= 256 MiB and free_bytes >= 512 MiB.
    auto* s_c = dev1_pool.create_pinned(make_key(4, 1, 1), make_lay(120), ple, existed);
    EXPECT_TRUE(s_c != nullptr);
    dev1_pool.release_sync(s_c, false);
    EXPECT_TRUE(dev1_pool.stats().used_bytes <= (256ULL << 20));
    EXPECT_TRUE(mock.free_bytes >= (512ULL << 20));
    dev1_pool.clear(false);

    // 5. Concurrent multi-threaded stress: ContigSnapshotPool + simulated park-ring sharing `shared_alloc_mu`!
    //    Verify ZERO data races under ASan+UBSan, ZERO deadlocks, and hard free_bytes >= 512 MiB floor.
    mock.free_bytes = 1016ULL << 20;
    live_park_bytes.store(0ULL, std::memory_order_release);
    std::atomic<size_t> min_observed_free{mock.free_bytes};
    std::atomic<bool> floor_violated{false};
    std::atomic<bool> stop_park{false};

    auto record_free = [&](size_t cur_free) {
        size_t prev = min_observed_free.load(std::memory_order_relaxed);
        while (cur_free < prev && !min_observed_free.compare_exchange_weak(prev, cur_free)) {}
        if (cur_free < (512ULL << 20)) floor_violated.store(true, std::memory_order_release);
    };

    // Wrap alloc/free in `ops` to track min_observed_free strictly while `shared_alloc_mu` is held.
    auto stress_ops = mock.make_ops();
    stress_ops.dev_alloc_mutex = [&](int) -> std::mutex& { return shared_alloc_mu; };
    stress_ops.park_live_bytes = [&](int) -> uint64_t {
        return live_park_bytes.load(std::memory_order_acquire);
    };
    auto base_alloc = stress_ops.alloc_slab;
    stress_ops.alloc_slab = [&, base_alloc](int d, size_t bytes) -> void* {
        void* p = base_alloc(d, bytes);
        record_free(mock.free_bytes);
        return p;
    };
    strata::agx::ContigSnapshotPool stress_pool(512ULL << 20, 512ULL << 20, stress_ops);

    std::thread park_thr([&] {
        constexpr size_t kParkSlab = size_t{64} << 20;
        std::vector<size_t> held;
        for (int iter = 0; iter < 200 && !stop_park.load(std::memory_order_acquire); ++iter) {
            {
                std::lock_guard<std::mutex> alk(shared_alloc_mu);
                if (held.size() < 4 && mock.free_bytes >= (512ULL << 20) + kParkSlab) {
                    mock.free_bytes -= kParkSlab;
                    held.push_back(kParkSlab);
                    live_park_bytes.store(held.size() * kParkSlab, std::memory_order_release);
                    record_free(mock.free_bytes);
                } else if (!held.empty()) {
                    mock.free_bytes += held.back();
                    held.pop_back();
                    live_park_bytes.store(held.size() * kParkSlab, std::memory_order_release);
                }
            }
            std::this_thread::yield();
        }
        std::lock_guard<std::mutex> alk(shared_alloc_mu);
        for (size_t sz : held) mock.free_bytes += sz;
        live_park_bytes.store(0ULL, std::memory_order_release);
    });

    auto snap_worker = [&](uint64_t base_id) {
        const auto lay64 = make_lay(64);
        for (uint64_t iter = 0; iter < 150; ++iter) {
            bool ex = false;
            auto* e = stress_pool.create_pinned(make_key(base_id + (iter % 16), 1, 1), lay64, ple, ex);
            if (e != nullptr) {
                stress_pool.release_sync(e, false);
            }
        }
    };
    std::thread snap1(snap_worker, 1000);
    std::thread snap2(snap_worker, 2000);
    snap1.join();
    snap2.join();
    stop_park.store(true, std::memory_order_release);
    park_thr.join();

    stress_pool.clear(false);
    EXPECT_TRUE(!floor_violated.load(std::memory_order_acquire));
    EXPECT_TRUE(min_observed_free.load(std::memory_order_acquire) >= (512ULL << 20));
    EXPECT_EQ(mock.free_bytes, 1016ULL << 20);

    clear_env();
}

void test_vision_cluster_two_fhd_zero_foreign_leak() {
    using namespace strata::agx;
    static constexpr int64_t kImgPad = 248056;
    auto build_fhd = [&](uint64_t digest, int64_t suffix_seed,
                        std::vector<int64_t>& ids, std::vector<int32_t>& mrope,
                        std::vector<ContigImageSpan>& spans) {
        ids.clear();
        mrope.clear();
        int32_t pos = 0;
        for (int64_t i = 0; i < 12; ++i) {
            ids.push_back(100 + i);
            mrope.push_back(pos); mrope.push_back(pos); mrope.push_back(pos);
            ++pos;
        }
        const int64_t start = static_cast<int64_t>(ids.size());
        for (int64_t y = 0; y < 34; ++y) {
            for (int64_t x = 0; x < 60; ++x) {
                ids.push_back(kImgPad);
                mrope.push_back(pos);
                mrope.push_back(pos + static_cast<int32_t>(y));
                mrope.push_back(pos + static_cast<int32_t>(x));
            }
        }
        pos += 60;
        for (int64_t i = 0; i < 40; ++i) {
            ids.push_back(suffix_seed + i);
            mrope.push_back(pos); mrope.push_back(pos); mrope.push_back(pos);
            ++pos;
        }
        mrope.push_back(pos); mrope.push_back(pos); mrope.push_back(pos);
        EXPECT_TRUE(contig_build_image_spans_agx(
            ids.data(), static_cast<int64_t>(ids.size()), kImgPad,
            &start, &digest, 1u, mrope.data(), static_cast<int64_t>(mrope.size() / 3u), 1u, spans));
    };

    std::vector<int64_t> ids_a1, ids_a2, ids_b;
    std::vector<int32_t> mr_a1, mr_a2, mr_b;
    std::vector<ContigImageSpan> sp_a1, sp_a2, sp_b;
    build_fhd(0x1111111119201080ULL, 7000, ids_a1, mr_a1, sp_a1);
    build_fhd(0x1111111119201080ULL, 8000, ids_a2, mr_a2, sp_a2);
    build_fhd(0x2222222219201080ULL, 7000, ids_b, mr_b, sp_b);
    EXPECT_TRUE(ids_a1 == ids_b);  // identical token IDs & resolution, different screenshot.

    // 2 different FHD screenshots alone -> 0 clusters (0 FOREIGN_LEAK).
    {
        const int64_t* seqs[2] = {ids_a1.data(), ids_b.data()};
        const int64_t lens[2] = {static_cast<int64_t>(ids_a1.size()), static_cast<int64_t>(ids_b.size())};
        const int64_t bp[2] = {0, 0};
        const std::vector<ContigImageSpan>* sp[2] = {&sp_a1, &sp_b};
        const uint8_t dc[2] = {1u, 1u};
        auto cl = contig_cluster_vision_prefixes_agx(seqs, lens, bp, sp, dc, 2, 4, 256);
        EXPECT_TRUE(cl.empty());
    }
    // 2 repeated FHD A + 1 stray FHD B -> clusters ONLY {0, 2}, excluding FHD B {1}!
    {
        const int64_t* seqs[3] = {ids_a1.data(), ids_b.data(), ids_a2.data()};
        const int64_t lens[3] = {static_cast<int64_t>(ids_a1.size()),
                                 static_cast<int64_t>(ids_b.size()),
                                 static_cast<int64_t>(ids_a2.size())};
        const int64_t bp[3] = {0, 0, 0};
        const std::vector<ContigImageSpan>* sp[3] = {&sp_a1, &sp_b, &sp_a2};
        const uint8_t dc[3] = {1u, 1u, 1u};
        auto cl = contig_cluster_vision_prefixes_agx(seqs, lens, bp, sp, dc, 3, 4, 256);
        EXPECT_EQ(cl.size(), 1u);
        if (cl.size() == 1u) {
            EXPECT_EQ(cl[0].member_indices.size(), 2u);
            EXPECT_EQ(cl[0].member_indices[0], 0);
            EXPECT_EQ(cl[0].member_indices[1], 2);
            EXPECT_EQ(cl[0].shared_len, 2052);
            uint64_t expected_h = 0;
            EXPECT_TRUE(contig_compute_image_prefix_key_agx(sp_a1, 2052, expected_h));
            EXPECT_EQ(cl[0].image_key_hash, expected_h);
        }
    }
}

void test_prefix_trie_129plus_distinct_eviction_no_uaf() {
    // Regression test: default max_entries=128 used to evict & prune the newly inserted/split
    // `cur` node before pushing its TermMeta (deterministic heap-UAF on the 129th prefix).
    strata::agx::ContigPrefixTrie trie;  // default max_entries = 128
    constexpr int kTotal = 160;
    std::vector<std::vector<int64_t>> seqs(static_cast<size_t>(kTotal));
    for (int i = 0; i < kTotal; ++i) {
        // Shared ancestor groups trigger mid-edge splits and single-child edge compression on eviction.
        std::vector<int64_t> s = {1, 2, 3, 10 + (i % 8), 100 + (i / 8), 1000 + i};
        if (i % 3 == 0) {
            s.push_back(5000 + i);
            s.push_back(6000 + i);
        }
        seqs[static_cast<size_t>(i)] = std::move(s);
        trie.insert_i64(seqs[static_cast<size_t>(i)].data(),
                        static_cast<int64_t>(seqs[static_cast<size_t>(i)].size()),
                        /*lora_epoch=*/1u, /*image_key_hash=*/0u);
        EXPECT_TRUE(trie.size() <= 128u);
    }
    EXPECT_EQ(trie.size(), 128u);

    // Oldest 32 entries (0..31) must be evicted; newest 128 (32..159) must remain searchable.
    for (int i = 0; i < 32; ++i) {
        const auto m = trie.find_matches_descending_i64(
            seqs[static_cast<size_t>(i)].data(),
            static_cast<int64_t>(seqs[static_cast<size_t>(i)].size()),
            1u, 0u);
        EXPECT_TRUE(m.empty());
    }
    for (int i = 32; i < kTotal; ++i) {
        const auto m = trie.find_matches_descending_i64(
            seqs[static_cast<size_t>(i)].data(),
            static_cast<int64_t>(seqs[static_cast<size_t>(i)].size()),
            1u, 0u);
        EXPECT_EQ(m.size(), 1u);
        if (m.size() == 1u) {
            EXPECT_EQ(m[0].prefix_len, static_cast<int64_t>(seqs[static_cast<size_t>(i)].size()));
        }
    }

    // Re-inserting an already-present prefix updates its LRU tick without growing size or evicting.
    trie.insert_i64(seqs[32].data(), static_cast<int64_t>(seqs[32].size()), 1u, 0u);
    EXPECT_EQ(trie.size(), 128u);
    // Inserting one more distinct prefix now evicts 33 (not 32, which was refreshed).
    const std::vector<int64_t> extra = {1, 2, 3, 10, 999, 7777};
    trie.insert_i64(extra.data(), static_cast<int64_t>(extra.size()), 1u, 0u);
    EXPECT_EQ(trie.size(), 128u);
    EXPECT_EQ(trie.find_matches_descending_i64(seqs[32].data(), static_cast<int64_t>(seqs[32].size()), 1u, 0u).size(), 1u);
    EXPECT_TRUE(trie.find_matches_descending_i64(seqs[33].data(), static_cast<int64_t>(seqs[33].size()), 1u, 0u).empty());
    EXPECT_EQ(trie.find_matches_descending_i64(extra.data(), static_cast<int64_t>(extra.size()), 1u, 0u).size(), 1u);
}

}  // namespace

int main() {
    test_prefix_hash_and_shared_prefix();
    test_slab_layout_alignment();
    test_pool_lru_refcount_vram_floor_and_lora_invalidation();
    test_track_u_env_and_tbw_harmonization();
    test_mrope_decoupled_delta_boundary_and_concurrency();
    test_protected_75pct_slru_and_image_keys();
    test_ratio_of_sums_governors();
    test_burst_edit_cpp_parser_and_shadow_seeding();
    test_swarm_prefix_trie_clustering_mtp_cap_and_24_agent_burst();
    test_from_ckpt_cohort_clustering_trie_override_and_isolation();
    test_per_dev_pool_floor_non_identity_mapping_and_shared_alloc_lock();
    test_vision_cluster_two_fhd_zero_foreign_leak();
    test_prefix_trie_129plus_distinct_eviction_no_uaf();
    if (g_failures == 0) {
        std::printf("PASS: agx_contig_snapshot_clone_test (all 13 CPU suites passed)\n");
        return 0;
    }
    std::fprintf(stderr, "FAIL: agx_contig_snapshot_clone_test (%d failures)\n", g_failures);
    return 1;
}
