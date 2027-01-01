// src/agx/tests/agx_async_park_pipeline_test.cpp - Hostile CPU unit tests (ASan + UBSan + TSan)
// for the decoupled async park / evict / L3 NVMe KV offload pipeline (`STRATA_PARK_ASYNC_PIPELINE=1`).
//
// Covers:
//   1. Default=0 invariant & canonical STRATA_PARK_* env parsing / clamping.
//   2. Atomic 8-state lifecycle machine: all transitions, mid-flight 0/10/50ms resume, concurrent
//      single-flight wait_and_drain_key, and fail-closed stop() (never returns true on dropped job).
//   3. 3-park per-slot WAR write-fence (zero 2-slot event aliasing) & capture-mode hard rejection.
//   4. Depth-4 non-blocking L2->L3 NVMe KV offload backpressure, byte cap, RAM read-through (queued cancel &
//      mid-flight resume with 0 disk read), off-thread free_queue_ destruction, and cold-spill defer.
//   5. Sliding-24h 200 GB/day NVMe TBW guard enforcement & 24h bucket rollover.
//   6. Cgroup-v2 + /proc/meminfo effective available RAM & soft-watermark guard.
//   7. Runtime-CPUID-gated AVX2 NT copy 0-ULP parity, AsyncHostCopyPool stress, & SegmentPool slab.
//   8. AsyncParkWorker P0 TOCTOU & stop() fail-closed regression.

#include "strata/agx/async_park_pipeline.hpp"
#include "strata/agx/async_park_worker.hpp"
#include "strata/agx/env.hpp"
#include "strata/agx/park_per_device_ring.hpp"
#ifdef STRATA_ASYNC_PARK_PIPELINE_CPU_STANDALONE
#define STRATA_PIPELINE_WINDOWS_CPU_STANDALONE 1
#endif
#include "strata/agx/pipeline_windows_agx.hpp"
#include "strata/core/ckpt_cow.hpp"
#include "strata/core/conversation_cache.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

int g_failures = 0;

#define EXPECT_TRUE(cond)                                                                           \
    do {                                                                                            \
        if (!(cond)) {                                                                              \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);                  \
            ++g_failures;                                                                           \
        }                                                                                           \
    } while (0)

#define EXPECT_EQ(a, b)                                                                             \
    do {                                                                                            \
        const auto _va = (a);                                                                       \
        const auto _vb = (b);                                                                       \
        if (!(_va == _vb)) {                                                                        \
            std::fprintf(stderr, "FAIL [%s:%d]: %s != %s (%lld vs %lld)\n", __FILE__, __LINE__,     \
                         #a, #b, static_cast<long long>(_va), static_cast<long long>(_vb));         \
            ++g_failures;                                                                           \
        }                                                                                           \
    } while (0)

void set_env_var(const char* name, const char* val) {
#if defined(_WIN32)
    _putenv_s(name, val ? val : "");
#else
    if (val && val[0] != '\0') setenv(name, val, 1);
    else unsetenv(name);
#endif
}

// =================================================================================================
// Suite 1: Default=0 Invariant & Canonical Env Parsing
// =================================================================================================
void test_suite1_defaults_and_env() {
    set_env_var("STRATA_PARK_ASYNC_PIPELINE", nullptr);
    set_env_var("STRATA_PARK_SPILL_QUEUE_DEPTH", nullptr);
    set_env_var("STRATA_PARK_HOST_SLAB_MIB", nullptr);
    set_env_var("STRATA_PARK_HOST_NT_COPY", nullptr);
    set_env_var("STRATA_PARK_COLD_SPILL_DEFER", nullptr);
    set_env_var("STRATA_PARK_RING_PIECE_MIB", nullptr);
    strata::agx::reset_env_for_tests();

    EXPECT_TRUE(!strata::agx::env().park_async_pipeline);
    EXPECT_EQ(strata::agx::env().park_spill_queue_depth, 4);
    EXPECT_EQ(strata::agx::env().park_host_slab_mib, 0ULL);
    EXPECT_TRUE(!strata::agx::env().park_host_nt_copy);
    EXPECT_TRUE(!strata::agx::env().park_cold_spill_defer);
    EXPECT_EQ(strata::agx::park_ring_piece_bytes_agx(), size_t{4} << 20);

    set_env_var("STRATA_PARK_ASYNC_PIPELINE", "1");
    set_env_var("STRATA_PARK_SPILL_QUEUE_DEPTH", "99");
    set_env_var("STRATA_PARK_HOST_SLAB_MIB", "2048");
    set_env_var("STRATA_PARK_HOST_NT_COPY", "1");
    set_env_var("STRATA_PARK_COLD_SPILL_DEFER", "1");
    strata::agx::reset_env_for_tests();

    EXPECT_TRUE(strata::agx::env().park_async_pipeline);
    EXPECT_EQ(strata::agx::env().park_spill_queue_depth, 16);
    EXPECT_EQ(strata::agx::env().park_host_slab_mib, 2048ULL);
    EXPECT_TRUE(strata::agx::env().park_host_nt_copy);
    EXPECT_TRUE(strata::agx::env().park_cold_spill_defer);
    // Default ring bounce piece stays 4 MiB even when async pipeline is enabled; explicit env=8 overrides.
    EXPECT_EQ(strata::agx::park_ring_piece_bytes_agx(), size_t{4} << 20);
    set_env_var("STRATA_PARK_RING_PIECE_MIB", "8");
    EXPECT_EQ(strata::agx::park_ring_piece_bytes_agx(), size_t{8} << 20);
    set_env_var("STRATA_PARK_RING_PIECE_MIB", nullptr);

    set_env_var("STRATA_PARK_SPILL_QUEUE_DEPTH", "0");
    strata::agx::reset_env_for_tests();
    EXPECT_EQ(strata::agx::env().park_spill_queue_depth, 1);

    set_env_var("STRATA_PARK_ASYNC_PIPELINE", nullptr);
    set_env_var("STRATA_PARK_SPILL_QUEUE_DEPTH", nullptr);
    set_env_var("STRATA_PARK_HOST_SLAB_MIB", nullptr);
    set_env_var("STRATA_PARK_HOST_NT_COPY", nullptr);
    set_env_var("STRATA_PARK_COLD_SPILL_DEFER", nullptr);
    strata::agx::reset_env_for_tests();
    std::printf("  [OK] Suite 1: Default=0 invariant & canonical STRATA_PARK_* env parsing\n");
}

// =================================================================================================
// Suite 2: Atomic 8-State Machine, Mid-Flight 0/10/50ms Resume, Single-Flight & Fail-Closed Stop
// =================================================================================================
void test_suite2_eight_state_machine() {
    using S = strata::agx::ParkKeyState;
    strata::agx::AsyncParkStateRegistry reg;

    // 2a. Full 8-state linear progression & illegal transition rejection.
    const uint64_t g1 = reg.register_key(101, S::Hot);
    EXPECT_TRUE(g1 > 0);
    EXPECT_TRUE(!reg.transition(101, S::Hot, S::Hot, g1));        // self-loop invalid
    EXPECT_TRUE(!reg.transition(101, S::Hot, S::L3Ready, g1));    // skipping stages invalid
    EXPECT_TRUE(!reg.pin_reader(101, g1));                        // Hot cannot pin L2 reader
    EXPECT_TRUE(reg.transition(101, S::Hot, S::ParkingD2D, g1));
    EXPECT_TRUE(reg.transition(101, S::ParkingD2D, S::ParkingD2H, g1));
    EXPECT_TRUE(reg.transition(101, S::ParkingD2H, S::L2Ready, g1));
    EXPECT_TRUE(reg.pin_reader(101, g1));
    EXPECT_EQ(reg.snapshot(101).l2_readers, 1u);
    EXPECT_TRUE(reg.transition(101, S::L2Ready, S::SpillingL3, g1));
    EXPECT_TRUE(reg.transition(101, S::SpillingL3, S::L3Ready, g1));
    reg.unpin_reader(101, g1);
    EXPECT_TRUE(reg.wait_readers_zero(101, g1));
    EXPECT_TRUE(reg.transition(101, S::L3Ready, S::Evicting, g1));
    EXPECT_TRUE(reg.transition(101, S::Evicting, S::Dropped, g1));
    EXPECT_TRUE(!reg.transition(101, S::Dropped, S::Hot, g1));    // terminal Dropped
    EXPECT_TRUE(!reg.pin_reader(101, g1));

    // Re-registration bumps generation cleanly (ABA-proof).
    const uint64_t g2 = reg.register_key(101, S::Hot);
    EXPECT_TRUE(g2 > g1);
    EXPECT_TRUE(!reg.transition(101, S::Hot, S::ParkingD2D, g1));  // stale gen rejected
    EXPECT_TRUE(reg.transition(101, S::Hot, S::ParkingD2D, g2));

    // 2b. Mid-flight resume across 0ms / 10ms / 50ms delays + concurrent single-flight commit.
    for (int delay_ms : {0, 10, 50}) {
        const uint64_t key = 200u + static_cast<uint64_t>(delay_ms);
        const uint64_t gen = reg.register_key(key, S::Hot);
        std::atomic<int> commit_calls{0};
        std::atomic<int> ok_waiters{0};

        std::thread producer([&]() {
            if (delay_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms / 2));
            EXPECT_TRUE(reg.transition(key, S::Hot, S::ParkingD2D, gen));
            EXPECT_TRUE(reg.transition(key, S::ParkingD2D, S::ParkingD2H, gen));
            if (delay_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms - delay_ms / 2));
            EXPECT_TRUE(reg.transition(key, S::ParkingD2H, S::L2Ready, gen));
        });

        std::vector<std::thread> waiters;
        for (int w = 0; w < 4; ++w) {
            waiters.emplace_back([&]() {
                const bool ok = reg.wait_and_drain_key(
                    key, S::L2Ready,
                    [&](uint64_t, uint64_t) { commit_calls.fetch_add(1, std::memory_order_acq_rel); },
                    gen);
                if (ok) ok_waiters.fetch_add(1, std::memory_order_acq_rel);
            });
        }
        producer.join();
        for (auto& th : waiters) th.join();

        EXPECT_EQ(ok_waiters.load(), 4);
        EXPECT_EQ(commit_calls.load(), 1);  // strictly single-flight commit.
        EXPECT_EQ(static_cast<int>(reg.snapshot(key).state), static_cast<int>(S::L2Ready));
    }

    // 2c. Fail-closed stop(): waiter on uncompleted ParkingD2H MUST receive false (never silently true).
    {
        strata::agx::AsyncParkStateRegistry stop_reg;
        const uint64_t g = stop_reg.register_key(777, S::Hot);
        EXPECT_TRUE(stop_reg.transition(777, S::Hot, S::ParkingD2H, g));
        std::atomic<int> committed{0};
        std::future<bool> wf = std::async(std::launch::async, [&]() {
            return stop_reg.wait_and_drain_key(
                777, S::L2Ready,
                [&](uint64_t, uint64_t) { committed.fetch_add(1); },
                g);
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        stop_reg.stop();
        EXPECT_TRUE(!wf.get());
        EXPECT_EQ(committed.load(), 0);
    }

    std::printf("  [OK] Suite 2: Atomic 8-state machine, 0/10/50ms mid-flight resume & fail-closed stop()\n");
}

// =================================================================================================
// Suite 3: 3-Park Per-Slot WAR Write-Fence (Zero 2-Slot Alias) & Capture-Mode Hard Rejection
// =================================================================================================
struct MockRingMem {
    std::mutex mu;
    size_t free_bytes = size_t{2048} << 20;
    size_t total_bytes = size_t{24576} << 20;
    std::unordered_map<void*, size_t> allocs;
    std::atomic<bool> capturing{false};
    std::atomic<bool> hold_d2h{false};
    std::mutex fence_mu;
    struct FenceRec {
        int dev = 0;
        uint64_t tag = 0;
        uint64_t gen_id = 0;
        bool capturing = false;
    };
    std::vector<FenceRec> fences;

    strata::agx::ParkRingMockOps ops() {
        strata::agx::ParkRingMockOps o{};
        o.mem_info = [this](int, size_t& f, size_t& t) -> bool {
            std::lock_guard<std::mutex> lk(mu);
            f = free_bytes;
            t = total_bytes;
            return true;
        };
        o.alloc_vram = [this](int, size_t bytes) -> void* {
            std::lock_guard<std::mutex> lk(mu);
            if (free_bytes < bytes) return nullptr;
            void* p = std::malloc(bytes);
            if (!p) return nullptr;
            free_bytes -= bytes;
            allocs[p] = bytes;
            return p;
        };
        o.free_vram = [this](int, void* ptr) {
            if (!ptr) return;
            std::lock_guard<std::mutex> lk(mu);
            auto it = allocs.find(ptr);
            if (it != allocs.end()) {
                free_bytes += it->second;
                allocs.erase(it);
            }
            std::free(ptr);
        };
        o.copy_d2d = [](int, void* dst, const void* src, size_t n) {
            if (n > 0) std::memcpy(dst, src, n);
        };
        o.copy_d2h = [this](int, void* dst, const void* src, size_t n) {
            while (hold_d2h.load(std::memory_order_acquire)) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            if (n > 0) std::memcpy(dst, src, n);
        };
        o.is_capturing = [this](int, void*) -> bool {
            return capturing.load(std::memory_order_acquire);
        };
        o.on_war_fence = [this](int dev, uint64_t tag, uint64_t gen_id, void*, bool cap) {
            std::lock_guard<std::mutex> lk(fence_mu);
            fences.push_back({dev, tag, gen_id, cap});
        };
        return o;
    }
};

void test_suite3_per_slot_war_fence_and_capture_guard() {
    set_env_var("STRATA_PARK_PER_DEVICE_RING", "1");
    set_env_var("STRATA_PARK_ASYNC_PIPELINE", "1");
    set_env_var("STRATA_PARK_RING_MIB_BY_DEV", "256,256,256,256");
    set_env_var("STRATA_PARK_RING_FLOOR_MIB_BY_DEV", "512,512,512,512");
    strata::agx::reset_env_for_tests();

    MockRingMem mem;
    strata::agx::park_ring_set_mock_ops_for_tests_agx(mem.ops());

    constexpr size_t kPartBytes = size_t{16} << 20;  // 16 MiB per park -> 3 distinct slots in 256 MiB ring
    std::array<std::vector<uint8_t>, 3> srcs;
    std::array<std::vector<uint8_t>, 3> dsts;
    std::array<uint64_t, 3> slot_tags{};
    std::string err;

    for (size_t i = 0; i < 3; ++i) {
        srcs[i].assign(kPartBytes, static_cast<uint8_t>(0x30 + i));
        dsts[i].assign(kPartBytes, 0u);
        EXPECT_TRUE(strata::agx::park_ring_kv_begin_agx(0, kPartBytes, nullptr));
        slot_tags[i] = strata::agx::park_ring_kv_slot_tag_agx(0);
        EXPECT_TRUE(slot_tags[i] != 0ULL);
        const uint64_t img_tag = strata::agx::park_ring_kv_next_img_tag_cur_dev_agx();
        std::vector<strata::agx::ParkD2hSpan> spans = {{dsts[i].data(), 0u, kPartBytes}};
        EXPECT_EQ(strata::agx::park_ring_kv_stage_part_agx(0, img_tag, 0, srcs[i].data(), kPartBytes, 0, spans, err), 1);
        EXPECT_TRUE(strata::agx::park_ring_kv_launch_agx(0, err, nullptr));
    }
    EXPECT_TRUE(slot_tags[0] != slot_tags[1] && slot_tags[1] != slot_tags[2] && slot_tags[0] != slot_tags[2]);
    // Wait for D2H to land, leaving all 3 per-slot WAR fences pending until writer fences them.
    EXPECT_TRUE(strata::agx::park_ring_kv_join_agx(0));

    // Capture-mode hard ban: while per-slot WAR fences are still pending, capture MUST refuse reuse.
    mem.capturing.store(true, std::memory_order_release);
    EXPECT_TRUE(!strata::agx::park_ring_slot_is_reusable_during_capture_agx(0, slot_tags[0]));
    EXPECT_TRUE(!strata::agx::park_ring_kv_fence_slot_agx(0, slot_tags[1], reinterpret_cast<void*>(0x1)));
    EXPECT_TRUE(!strata::agx::park_ring_kv_fence_stream_agx(0, reinterpret_cast<void*>(0x1)));

    // Exit capture and fence all 3 slots: MUST fence ALL 3 distinct (slot_tag, slot_gen_id) — zero 2-slot alias.
    mem.capturing.store(false, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(mem.fence_mu);
        mem.fences.clear();
    }
    EXPECT_TRUE(strata::agx::park_ring_kv_fence_stream_agx(0, reinterpret_cast<void*>(0x2)));
    {
        std::lock_guard<std::mutex> lk(mem.fence_mu);
        std::set<uint64_t> fenced_tags;
        std::set<uint64_t> fenced_gens;
        for (const auto& f : mem.fences) {
            EXPECT_TRUE(!f.capturing);
            fenced_tags.insert(f.tag);
            fenced_gens.insert(f.gen_id);
        }
        EXPECT_EQ(fenced_tags.size(), 3u);
        EXPECT_EQ(fenced_gens.size(), 3u);
    }

    // Now that all 3 slots are fenced & quiescent, capture-mode reuse check succeeds.
    mem.capturing.store(true, std::memory_order_release);
    for (size_t i = 0; i < 3; ++i) {
        EXPECT_TRUE(strata::agx::park_ring_slot_is_reusable_during_capture_agx(0, slot_tags[i]));
        EXPECT_EQ(std::memcmp(dsts[i].data(), srcs[i].data(), kPartBytes), 0);
    }
    EXPECT_TRUE(strata::agx::park_ring_kv_fence_stream_agx(0, reinterpret_cast<void*>(0x3)));
    mem.capturing.store(false, std::memory_order_release);

    (void) strata::agx::park_per_device_ring_release_all_agx();
    strata::agx::park_ring_set_mock_ops_for_tests_agx({});
    EXPECT_EQ(mem.allocs.size(), 0u);
    set_env_var("STRATA_PARK_PER_DEVICE_RING", nullptr);
    set_env_var("STRATA_PARK_ASYNC_PIPELINE", nullptr);
    strata::agx::reset_env_for_tests();
    std::printf("  [OK] Suite 3: 3-park per-slot WAR fence (zero 2-slot alias) & capture-mode guard\n");
}

// =================================================================================================
// Suite 4: Depth-4 Non-Blocking L2->L3 NVMe KV Offload, RAM Read-Through, Off-Thread free_queue_ & Cold Defer
// =================================================================================================
struct TrackedSpillItem {
    uint64_t id = 0;
    int64_t tokens = 0;
    std::vector<uint8_t> data;
    std::thread::id caller_tid{};
    std::atomic<int>* destroyed_off_caller = nullptr;
    std::atomic<int>* destroyed_on_caller = nullptr;

    TrackedSpillItem() = default;
    TrackedSpillItem(uint64_t i, int64_t tok, size_t sz, std::thread::id ctid,
                     std::atomic<int>* off_c, std::atomic<int>* on_c)
        : id(i), tokens(tok), data(sz, static_cast<uint8_t>(i & 0xFFu)),
          caller_tid(ctid), destroyed_off_caller(off_c), destroyed_on_caller(on_c) {}
    TrackedSpillItem(TrackedSpillItem&& o) noexcept
        : id(o.id), tokens(o.tokens), data(std::move(o.data)), caller_tid(o.caller_tid),
          destroyed_off_caller(std::exchange(o.destroyed_off_caller, nullptr)),
          destroyed_on_caller(std::exchange(o.destroyed_on_caller, nullptr)) {}
    TrackedSpillItem& operator=(TrackedSpillItem&& o) noexcept {
        if (this != &o) {
            record_destroy();
            id = o.id;
            tokens = o.tokens;
            data = std::move(o.data);
            caller_tid = o.caller_tid;
            destroyed_off_caller = std::exchange(o.destroyed_off_caller, nullptr);
            destroyed_on_caller = std::exchange(o.destroyed_on_caller, nullptr);
        }
        return *this;
    }
    ~TrackedSpillItem() { record_destroy(); }

private:
    void record_destroy() noexcept {
        if (destroyed_off_caller == nullptr && destroyed_on_caller == nullptr) return;
        if (std::this_thread::get_id() == caller_tid) {
            if (destroyed_on_caller) destroyed_on_caller->fetch_add(1, std::memory_order_acq_rel);
        } else {
            if (destroyed_off_caller) destroyed_off_caller->fetch_add(1, std::memory_order_acq_rel);
        }
        destroyed_off_caller = nullptr;
        destroyed_on_caller = nullptr;
    }
};

void test_suite4_depth4_spill_read_through_and_offthread_free() {
    using R = strata::agx::SpillPushResult;
    const std::thread::id main_tid = std::this_thread::get_id();
    std::atomic<int> destroyed_off_caller{0};
    std::atomic<int> destroyed_on_caller{0};

    strata::agx::ParkTbwGuard tbw(strata::agx::ParkTbwGuard::kDefaultDailyCapBytes);
    strata::agx::AsyncSpillPipelineConfig cfg{};
    cfg.max_depth = 4;
    cfg.max_queue_bytes = uint64_t{64} << 20;
    cfg.ram_floor_bytes = 0;  // isolate depth backpressure from container cgroup memory limit
    cfg.lower_worker_priority = false;

    strata::agx::AsyncSpillPipeline<TrackedSpillItem> pipe(cfg, &tbw);
    pipe.start();

    std::promise<void> first_started;
    std::shared_future<void> first_started_f = first_started.get_future().share();
    std::promise<void> release_first;
    std::shared_future<void> release_first_f = release_first.get_future().share();
    std::atomic<uint64_t> next_serial{100};

    auto make_writer = [&](bool block_on_gate) {
        return [block_on_gate, &first_started, release_first_f, &next_serial](
                   TrackedSpillItem& it, uint64_t& actual_written) -> uint64_t {
            if (block_on_gate) {
                first_started.set_value();
                release_first_f.wait();
            }
            actual_written = static_cast<uint64_t>(it.data.size());
            return next_serial.fetch_add(1, std::memory_order_acq_rel);
        };
    };

    // Item 0 starts executing on worker and blocks on gate; then items 1..4 fill depth-4 queue.
    EXPECT_EQ(pipe.try_push(10, TrackedSpillItem(10, 10000, 4096, main_tid, &destroyed_off_caller, &destroyed_on_caller),
                            4096, false, make_writer(true)),
              R::Queued);
    first_started_f.wait();

    for (uint64_t k = 11; k <= 14; ++k) {
        EXPECT_EQ(pipe.try_push(k, TrackedSpillItem(k, static_cast<int64_t>(k * 1000), 4096, main_tid,
                                                    &destroyed_off_caller, &destroyed_on_caller),
                                4096, false, make_writer(false)),
                  R::Queued);
    }

    // Duplicate key rejected cleanly.
    EXPECT_EQ(pipe.try_push(12, TrackedSpillItem(12, 12000, 4096, main_tid, nullptr, nullptr),
                            4096, false, make_writer(false)),
              R::DuplicateInflight);

    // Queue is at depth 4 (items 11..14) -> item 15 MUST return BackpressureFull non-blockingly.
    EXPECT_EQ(pipe.try_push(15, TrackedSpillItem(15, 15000, 4096, main_tid, &destroyed_off_caller, &destroyed_on_caller),
                            4096, false, make_writer(false)),
              R::BackpressureFull);

    // RAM Read-Through pin on BOTH active-writing item 10 AND queued item 12 (0 disk read).
    {
        auto lease10 = pipe.pin_read_through(10);
        auto lease12 = pipe.pin_read_through(12);
        EXPECT_TRUE(static_cast<bool>(lease10));
        EXPECT_TRUE(static_cast<bool>(lease12));
        EXPECT_EQ(lease10->id, 10ULL);
        EXPECT_EQ(lease12->id, 12ULL);
        EXPECT_EQ(lease10->data[0], 10u);
        EXPECT_EQ(lease12->data[0], 12u);
    }

    // Fast-path RAM read-through take on queued item 14 (highest tokens=14000): cancelled BEFORE NVMe write.
    {
        TrackedSpillItem taken;
        int64_t score = 0;
        uint64_t serial = 999;
        EXPECT_TRUE(pipe.take_best_read_through(
            [](const TrackedSpillItem& it) { return it.tokens; }, 5000, taken, score, serial));
        EXPECT_EQ(taken.id, 14ULL);
        EXPECT_EQ(score, 14000);
        EXPECT_EQ(serial, 0ULL);  // cancelled before write -> 0 disk I/O.
        EXPECT_EQ(taken.data[0], 14u);
        taken.destroyed_off_caller = nullptr;
        taken.destroyed_on_caller = nullptr;
    }

    // Unblock item 10 and wait for all remaining writes + background free_queue_ drops.
    release_first.set_value();
    pipe.wait_idle();

    const auto st = pipe.stats();
    EXPECT_EQ(st.queued, 5ULL);
    EXPECT_EQ(st.completed, 4ULL);              // items 10, 11, 12, 13 written; item 14 cancelled
    EXPECT_EQ(st.backpressure_drops, 1ULL);     // item 15
    EXPECT_EQ(st.cancelled_before_write, 1ULL); // item 14
    EXPECT_TRUE(st.read_through_hits >= 3ULL);
    // Items 10, 11, 12, 13, 15 (5 items) MUST ALL have been destroyed off the caller thread.
    EXPECT_EQ(destroyed_on_caller.load(), 0);
    EXPECT_EQ(destroyed_off_caller.load(), 5);
    const auto recs = pipe.take_completed_records();
    EXPECT_EQ(recs.size(), 4u);

    // Cold-spill defer policy checks.
    EXPECT_TRUE(strata::agx::park_should_defer_cold_spill_agx(0, 1, true));
    EXPECT_TRUE(strata::agx::park_should_defer_cold_spill_agx(0, 0, true));
    EXPECT_TRUE(!strata::agx::park_should_defer_cold_spill_agx(1, 1, true));
    EXPECT_TRUE(!strata::agx::park_should_defer_cold_spill_agx(0, 16, true));
    EXPECT_TRUE(!strata::agx::park_should_defer_cold_spill_agx(0, 1, false));

    pipe.stop();
    std::printf("  [OK] Suite 4: Depth-4 spill backpressure, RAM read-through, off-thread free & cold defer\n");
}

// =================================================================================================
// Suite 5: Sliding-24h 200 GB/day NVMe TBW Cap Enforcement
// =================================================================================================
void test_suite5_tbw_200gb_guard() {
    constexpr uint64_t k200GB = 200ULL * 1000ULL * 1000ULL * 1000ULL;
    strata::agx::ParkTbwGuard guard;
    EXPECT_EQ(guard.daily_cap_bytes(), k200GB);

    const uint64_t t0 = 1000000ULL;
    constexpr uint64_t k60GB = 60ULL * 1000ULL * 1000ULL * 1000ULL;
    EXPECT_TRUE(guard.try_reserve(k60GB, false, t0));
    guard.commit(k60GB, k60GB, t0);
    EXPECT_TRUE(guard.try_reserve(k60GB, false, t0 + 60));
    guard.commit(k60GB, k60GB, t0 + 60);
    EXPECT_TRUE(guard.try_reserve(k60GB, false, t0 + 120));
    guard.commit(k60GB, k60GB, t0 + 120);
    EXPECT_EQ(guard.rolling_24h_bytes(t0 + 120), 3ULL * k60GB);

    // 180 GB used + 30 GB > 200 GB cap -> MUST deny cleanly (RAM-only fallback, zero stall)
    constexpr uint64_t k30GB = 30ULL * 1000ULL * 1000ULL * 1000ULL;
    EXPECT_TRUE(!guard.try_reserve(k30GB, false, t0 + 180));
    EXPECT_EQ(guard.denied_count(), 1ULL);

    // Reservation + release on failed write restores budget.
    constexpr uint64_t k15GB = 15ULL * 1000ULL * 1000ULL * 1000ULL;
    EXPECT_TRUE(guard.try_reserve(k15GB, false, t0 + 180));
    EXPECT_EQ(guard.reserved_bytes(), k15GB);
    guard.release(k15GB);
    EXPECT_EQ(guard.reserved_bytes(), 0ULL);

    // Integration with AsyncSpillPipeline: TBW cap returns TbwCapExceeded.
    strata::agx::AsyncSpillPipelineConfig cfg{};
    cfg.max_depth = 4;
    cfg.max_queue_bytes = 0;  // disable byte cap so TBW cap is exercised
    cfg.ram_floor_bytes = 0;  // isolate TBW cap from container cgroup memory limit
    cfg.lower_worker_priority = false;
    strata::agx::AsyncSpillPipeline<int> pipe(cfg, &guard);
    EXPECT_EQ(pipe.try_push(1, 42, k30GB, false, [](int&, uint64_t& w) { w = 0; return uint64_t{1}; }, t0 + 200),
              strata::agx::SpillPushResult::TbwCapExceeded);
    EXPECT_EQ(pipe.stats().tbw_cap_drops, 1ULL);

    // 25 hours later: sliding-24h window rolls over -> writes permitted again.
    const uint64_t t_next_day = t0 + 25ULL * 3600ULL;
    EXPECT_EQ(guard.rolling_24h_bytes(t_next_day), 0ULL);
    EXPECT_TRUE(guard.try_reserve(k30GB, false, t_next_day));
    guard.release(k30GB);
    pipe.stop();
    std::printf("  [OK] Suite 5: Sliding-24h 200 GB/day NVMe TBW cap & rollover enforcement\n");
}

// =================================================================================================
// Suite 6: Cgroup-v2 + /proc/meminfo RAM Headroom & Soft-Watermark Guard
// =================================================================================================
void test_suite6_cgroup_v2_ram_guard() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / ("strata_agx_cgroup_test_" + std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(dir);

    auto write_text = [](const fs::path& p, const std::string& s) {
        std::ofstream f(p);
        f << s;
    };

    const fs::path meminfo = dir / "meminfo";
    const fs::path cg_max = dir / "memory.max";
    const fs::path cg_cur = dir / "memory.current";

    // Host MemAvailable = 64 GiB; cgroup max = 84 GiB, current = 79 GiB -> cgroup avail = 5 GiB.
    write_text(meminfo, "MemTotal:       131072000 kB\nMemFree:        10000000 kB\nMemAvailable:   67108864 kB\n");
    write_text(cg_max, std::to_string(uint64_t{84} << 30) + "\n");
    write_text(cg_cur, std::to_string(uint64_t{79} << 30) + "\n");

    strata::agx::RamHeadroomPaths paths{meminfo.string(), cg_max.string(), cg_cur.string()};
    const auto s1 = strata::agx::park_read_effective_avail_ram_agx(paths);
    EXPECT_TRUE(s1.valid);
    EXPECT_EQ(s1.mem_available_bytes, uint64_t{64} << 30);
    EXPECT_EQ(s1.cgroup_avail_bytes, uint64_t{5} << 30);
    EXPECT_EQ(s1.effective_avail_bytes, uint64_t{5} << 30);

    // Soft watermark check (floor 4 GiB + 2 GiB margin = 6 GiB -> 5 GiB breaches, 7 GiB does not).
    EXPECT_TRUE(strata::agx::park_ram_soft_watermark_breached_agx(s1.effective_avail_bytes, uint64_t{4} << 30));
    EXPECT_TRUE(!strata::agx::park_ram_soft_watermark_breached_agx(uint64_t{7} << 30, uint64_t{4} << 30));

    // When cgroup memory.max == "max", effective_avail falls back to host MemAvailable (64 GiB).
    write_text(cg_max, "max\n");
    const auto s2 = strata::agx::park_read_effective_avail_ram_agx(paths);
    EXPECT_TRUE(s2.valid);
    EXPECT_EQ(s2.effective_avail_bytes, uint64_t{64} << 30);

    // AsyncSpillPipeline RAM headroom guard rejects enqueue when effective RAM < floor.
    strata::agx::AsyncSpillPipelineConfig cfg{};
    cfg.max_depth = 4;
    cfg.ram_floor_bytes = uint64_t{8} << 30;
    cfg.lower_worker_priority = false;
    strata::agx::AsyncSpillPipeline<int> pipe(cfg, nullptr, [&]() { return s1.effective_avail_bytes; });
    EXPECT_EQ(pipe.try_push(1, 7, 4096, false, [](int&, uint64_t&) { return uint64_t{1}; }),
              strata::agx::SpillPushResult::RamHeadroomLow);
    EXPECT_EQ(pipe.stats().ram_headroom_drops, 1ULL);
    pipe.stop();

    std::error_code ec;
    fs::remove_all(dir, ec);
    std::printf("  [OK] Suite 6: Cgroup-v2 + /proc/meminfo RAM headroom & soft-watermark guard\n");
}

// =================================================================================================
// Suite 7: Runtime-Gated AVX2 NT Copy 0-ULP Parity, AsyncHostCopyPool & SegmentPool Slab
// =================================================================================================
class MockSegmentPoolOs final : public strata::core::SegmentPoolOs {
public:
    void* reserve(size_t bytes) override {
        ++reserves;
        void* p = std::calloc(1, bytes);
        if (p) allocs[p] = bytes;
        return p;
    }
    void unreserve(void* base, size_t) override {
        ++unreserves;
        allocs.erase(base);
        std::free(base);
    }
    bool commit(void*, size_t) override { ++commits; return true; }
    bool populate(void*, size_t) override { ++populates; return true; }
    void release(void*, size_t) override { ++releases; }

    int reserves = 0, unreserves = 0, commits = 0, populates = 0, releases = 0;
    std::unordered_map<void*, size_t> allocs;
};

void test_suite7_nt_copy_async_host_pool_and_segpool() {
    // 7a. AVX2 NT copy 0-ULP parity across aligned & unaligned sizes (< 256 KiB and >= 256 KiB).
    const std::vector<size_t> sizes = {
        0u, 17u, 4095u, strata::agx::kParkHostNtMinBytes - 1u,
        strata::agx::kParkHostNtMinBytes,
        strata::agx::kParkHostNtMinBytes + 37u,
        (size_t{1} << 20) + 13u
    };
    const std::vector<size_t> offsets = {0u, 1u, 7u, 15u, 31u};
    for (size_t sz : sizes) {
        std::vector<uint8_t> src(sz + 64u);
        for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
        for (size_t off : offsets) {
            for (bool nt : {false, true}) {
                std::vector<uint8_t> dst(sz + 64u, 0xCCu);
                strata::agx::park_host_copy_bytes_agx(dst.data() + off, src.data() + off, sz, nt);
                if (sz > 0) {
                    EXPECT_EQ(std::memcmp(dst.data() + off, src.data() + off, sz), 0);
                }
                for (size_t k = 0; k < off; ++k) EXPECT_EQ(dst[k], 0xCCu);
                for (size_t k = off + sz; k < dst.size(); ++k) EXPECT_EQ(dst[k], 0xCCu);
            }
        }
    }

    // 7b. AsyncHostCopyPool concurrent multi-job submit + join parity (use_nt=false & true).
    {
        strata::agx::AsyncHostCopyPool pool(4);
        constexpr size_t kSpanSz = size_t{512} << 10;  // 512 KiB (>= 256 KiB NT threshold)
        std::vector<std::vector<uint8_t>> srcs(8), dsts(8);
        std::vector<uint64_t> jobs;
        for (size_t j = 0; j < 8; ++j) {
            srcs[j].resize(kSpanSz);
            dsts[j].assign(kSpanSz, 0xEEu);
            for (size_t i = 0; i < kSpanSz; ++i) srcs[j][i] = static_cast<uint8_t>((i + j * 29u) & 0xFFu);
            std::vector<strata::agx::AsyncHostCopySpan> spans = {
                {dsts[j].data(), srcs[j].data(), kSpanSz / 2},
                {dsts[j].data() + kSpanSz / 2, srcs[j].data() + kSpanSz / 2, kSpanSz - kSpanSz / 2},
            };
            jobs.push_back(pool.submit(std::move(spans), (j & 1u) != 0u));
        }
        pool.join(jobs[0]);
        EXPECT_EQ(std::memcmp(dsts[0].data(), srcs[0].data(), kSpanSz), 0);
        pool.join_all();
        for (size_t j = 0; j < 8; ++j) {
            EXPECT_EQ(std::memcmp(dsts[j].data(), srcs[j].data(), kSpanSz), 0);
        }
        EXPECT_EQ(pool.completed_count(), 8ULL);
        pool.stop();
    }

    // 7c. SegmentPool pre-touched slab allocation, warm reuse & shrink lifecycle.
    {
        MockSegmentPoolOs os;
        {
            strata::core::SegmentPool pool(os, size_t{8} << 20);
            EXPECT_TRUE(pool.active());
            EXPECT_EQ(os.reserves, 1);
            EXPECT_TRUE(pool.populate_step(size_t{4} << 20) > 0);
            EXPECT_EQ(os.populates, 1);
            void* p1 = pool.allocate(size_t{1} << 20);
            EXPECT_TRUE(p1 != nullptr);
            EXPECT_TRUE(pool.deallocate(p1, size_t{1} << 20));
            void* p2 = pool.allocate(size_t{1} << 20);
            EXPECT_TRUE(p2 == p1);  // best-fit warm reuse
            EXPECT_TRUE(pool.deallocate(p2, size_t{1} << 20));
            EXPECT_TRUE(pool.shrink(size_t{2} << 20) >= (size_t{2} << 20));
            EXPECT_TRUE(os.releases >= 1);
        }
        EXPECT_EQ(os.unreserves, 1);
        EXPECT_EQ(os.allocs.size(), 0u);
    }

    std::printf("  [OK] Suite 7: AVX2 NT copy 0-ULP parity (avx2=%d), AsyncHostCopyPool & SegmentPool\n",
                strata::agx::park_cpu_supports_avx2_agx() ? 1 : 0);
}

// =================================================================================================
// Suite 8: AsyncParkWorker P0 Regression (Single-Flight Commit & Fail-Closed stop())
// =================================================================================================
void test_suite8_async_park_worker_p0_regression() {
    // 8a. Concurrent wait_and_drain_key commits exactly once (single-flight).
    {
        strata::core::AsyncParkWorker w;
        w.start();
        std::atomic<int> commits{0};
        w.submit_park("sess_alpha", {1, 2, 3, 4}, 4, 0, []() {
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
            auto sc = std::make_shared<strata::core::SavedConversation>();
            sc->live.ids = {1, 2, 3, 4};
            return sc;
        });
        std::atomic<int> matched_calls{0};
        std::vector<std::thread> ts;
        for (int i = 0; i < 4; ++i) {
            ts.emplace_back([&]() {
                if (w.wait_and_drain_key("sess_alpha", [&](strata::core::AsyncParkWorker::CompletedPark&& cp) {
                        if (cp.conv) commits.fetch_add(1, std::memory_order_acq_rel);
                    })) {
                    matched_calls.fetch_add(1, std::memory_order_acq_rel);
                }
            });
        }
        for (auto& t : ts) t.join();
        EXPECT_EQ(commits.load(), 1);
        EXPECT_TRUE(matched_calls.load() >= 1);
        w.stop();
    }

    // 8b. stop() while job is still pending MUST make wait_and_drain_key return false (never silently true).
    {
        strata::core::AsyncParkWorker w;
        w.start();
        std::promise<void> started;
        std::promise<void> unblock;
        auto unblock_f = unblock.get_future().share();
        // Job 1 blocks the single worker thread.
        w.submit_park("blocker", {1}, 1, 0, [&]() {
            started.set_value();
            unblock_f.wait();
            return std::make_shared<strata::core::SavedConversation>();
        });
        started.get_future().wait();
        // Job 2 is queued behind Job 1 and will NEVER run once stop() is called.
        w.submit_park("awaited_key", {9, 9}, 2, 0, []() {
            return std::make_shared<strata::core::SavedConversation>();
        });
        std::future<bool> wait_res = std::async(std::launch::async, [&]() {
            return w.wait_and_drain_key("awaited_key", [](strata::core::AsyncParkWorker::CompletedPark&&) {});
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        std::thread stopper([&]() {
            unblock.set_value();
            w.stop();
        });
        EXPECT_TRUE(!wait_res.get());
        stopper.join();
    }
    std::printf("  [OK] Suite 8: AsyncParkWorker single-flight commit & fail-closed stop() regression\n");
}

// =================================================================================================
// Suite 9: MultiStagePartitionDroppedPreservesMergeBack
// =================================================================================================
void test_suite9_multistage_partition_dropped_preserves_merge_back() {
    auto make_ckpt = [](std::vector<int32_t> ids, uint8_t tag, size_t n_stages) {
        strata::core::ConversationCheckpoint c;
        c.ids = std::move(ids);
        c.gdn.assign(64, tag);
        c.ple.assign(16, static_cast<uint8_t>(tag + 1u));
        for (size_t k = 0; k < n_stages; ++k) {
            strata::core::ConversationCheckpoint p;
            p.gdn.assign(64, static_cast<uint8_t>(tag + 0x10u * (k + 1u)));
            c.stage_parts.push_back(std::move(p));
        }
        return c;
    };

    constexpr size_t kStages = 3;
    // Mix of dropped whole (len 300, 500), kept whole (len 100, 200), and incomplete `rest` entries.
    std::vector<strata::core::ConversationCheckpoint> checks;
    checks.push_back(make_ckpt({1, 2, 3}, 0x11, kStages));        // whole 0: KEEP (ids.size()==3)
    checks.push_back(make_ckpt({9}, 0x99, 1));                    // rest 0: incomplete (1 != 3)
    checks.push_back(make_ckpt({1, 2, 3, 4, 5}, 0x22, kStages));  // whole 1: DROP (ids.size()==5)
    checks.push_back(make_ckpt({1, 2}, 0x33, kStages));           // whole 2: KEEP (ids.size()==2)
    checks.push_back(make_ckpt({1, 2, 3, 4, 5, 6}, 0x44, kStages)); // whole 3: DROP (ids.size()==6)
    checks.push_back(make_ckpt({8, 8}, 0x88, 0));                 // rest 1: incomplete (0 != 3)

    auto cs = strata::core::conversation_checkpoints_split(std::move(checks), kStages);
    EXPECT_EQ(cs.stage0.size(), 4u);
    EXPECT_EQ(cs.rest.size(), 2u);
    EXPECT_EQ(cs.complete.size(), 6u);

    // Record raw data pointers of the dropped checkpoints to prove ZERO-COPY move.
    const uint8_t* ptr_drop1_s0 = cs.stage0[1].gdn.data();
    const uint8_t* ptr_drop1_p2 = cs.parts[2][1].gdn.data();
    const uint8_t* ptr_drop3_s0 = cs.stage0[3].gdn.data();
    const uint8_t* ptr_drop3_p0 = cs.parts[0][3].gdn.data();

    std::vector<strata::core::ConversationCheckpoint> moved_s0;
    std::vector<std::vector<strata::core::ConversationCheckpoint>> moved_parts;
    auto drop_pred = [](const strata::core::ConversationCheckpoint& c) { return c.ids.size() > 3u; };
    strata::core::conversation_checkpoints_partition_dropped(cs, drop_pred, moved_s0, moved_parts);

    EXPECT_EQ(moved_s0.size(), 2u);
    EXPECT_EQ(moved_parts.size(), kStages);
    for (size_t k = 0; k < kStages; ++k) EXPECT_EQ(moved_parts[k].size(), 2u);
    // Strict zero-copy pointer identity on stage 0 and all later stages.
    EXPECT_TRUE(moved_s0[0].gdn.data() == ptr_drop1_s0);
    EXPECT_TRUE(moved_parts[2][0].gdn.data() == ptr_drop1_p2);
    EXPECT_TRUE(moved_s0[1].gdn.data() == ptr_drop3_s0);
    EXPECT_TRUE(moved_parts[0][1].gdn.data() == ptr_drop3_p0);

    // Verify cs.complete updated in lockstep and merge-back preserves exact order of kept + rest.
    EXPECT_EQ(cs.stage0.size(), 2u);
    EXPECT_EQ(cs.complete.size(), 4u);
    std::vector<strata::core::ConversationCheckpoint> merged;
    EXPECT_TRUE(strata::core::conversation_checkpoints_merge(std::move(cs), merged));
    EXPECT_EQ(merged.size(), 4u);
    EXPECT_EQ(merged[0].ids.size(), 3u);
    EXPECT_EQ(merged[0].stage_parts.size(), kStages);
    EXPECT_EQ(merged[0].stage_parts[1].gdn[0], 0x31u);
    EXPECT_EQ(merged[1].ids.size(), 1u);   // rest 0 preserved at index 1
    EXPECT_EQ(merged[1].gdn[0], 0x99u);
    EXPECT_EQ(merged[2].ids.size(), 2u);
    EXPECT_EQ(merged[2].stage_parts.size(), kStages);
    EXPECT_EQ(merged[2].gdn[0], 0x33u);
    EXPECT_EQ(merged[3].ids.size(), 2u);   // rest 1 preserved at index 3
    EXPECT_EQ(merged[3].gdn[0], 0x88u);

    // Negative control: malformed split (`parts[0].size() != stage0.size()`) must fail safe with no mutation.
    strata::core::ConversationCheckpointSplit bad;
    bad.stage0.push_back(make_ckpt({1, 2, 3, 4}, 0x55, 0));
    bad.parts.resize(2);  // empty parts[0] != stage0.size()
    std::vector<strata::core::ConversationCheckpoint> bad_m0;
    std::vector<std::vector<strata::core::ConversationCheckpoint>> bad_mp;
    strata::core::conversation_checkpoints_partition_dropped(bad, drop_pred, bad_m0, bad_mp);
    EXPECT_EQ(bad_m0.size(), 0u);
    EXPECT_EQ(bad.stage0.size(), 1u);
    std::printf("  [OK] Suite 9: MultiStagePartitionDroppedPreservesMergeBack\n");
}

// =================================================================================================
// Suite 10: MultiStageKeptCheckpointsCowFreezeZeroCopy & StageCheckpointPoolsAgx
// =================================================================================================
void test_suite10_multistage_kept_cow_freeze_and_stage_pools() {
    constexpr size_t kStages = 3;
    std::vector<strata::core::ConversationCheckpoint> checks;
    for (int idx = 0; idx < 2; ++idx) {
        strata::core::ConversationCheckpoint c;
        c.ids = {10 + idx, 20 + idx};
        c.gdn.assign(1024, static_cast<uint8_t>(0x40 + idx));
        for (size_t k = 0; k < kStages; ++k) {
            strata::core::ConversationCheckpoint p;
            p.gdn.assign(1024, static_cast<uint8_t>(0x50 + k * 8 + idx));
            c.stage_parts.push_back(std::move(p));
        }
        checks.push_back(std::move(c));
    }
    auto cs = strata::core::conversation_checkpoints_split(std::move(checks), kStages);
    const uint8_t* orig_s0_ptr = cs.stage0[0].gdn.data();
    const uint8_t* orig_p2_ptr = cs.parts[2][1].gdn.data();

    std::vector<const void*> joined_ptrs;
    strata::agx::park_freeze_kept_multistage_ckpts_agx(
        cs,
        [&](const void* p) { joined_ptrs.push_back(p); },
        [](strata::core::ConversationCheckpoint& c) { strata::core::ckpt_freeze_shared(c); });

    // Every stage0 + stage part MUST have been joined BEFORE moving into `shared_payload`!
    EXPECT_EQ(joined_ptrs.size(), 2u * (1u + kStages));
    EXPECT_TRUE(cs.stage0[0].shared_payload != nullptr);
    EXPECT_TRUE(cs.stage0[0].gdn.empty());
    EXPECT_TRUE(strata::core::ckpt_gdn(cs.stage0[0]).data() == orig_s0_ptr);
    EXPECT_TRUE(cs.parts[2][1].shared_payload != nullptr);
    EXPECT_TRUE(strata::core::ckpt_gdn(cs.parts[2][1]).data() == orig_p2_ptr);

    // Copying a frozen checkpoint shares `shared_payload` in O(1) (0 bytes copied, refcount == 2).
    const strata::core::ConversationCheckpoint copy_s0 = cs.stage0[0];
    EXPECT_EQ(cs.stage0[0].shared_payload.use_count(), 2L);
    EXPECT_TRUE(strata::core::ckpt_gdn(copy_s0).data() == orig_s0_ptr);

    // StageCheckpointPoolsAgx: warm per-stage `live` pool (`cap=2, ready=2`), `topup_async`, `idle_bytes`, `shrink`.
    struct DummyStage0Pool {
        bool on() const noexcept { return true; }
        size_t held() const { std::lock_guard<std::mutex> lk(mu); return v.size(); }
        void give(strata::core::ConversationCheckpoint&& c) {
            std::lock_guard<std::mutex> lk(mu);
            if (v.size() < 2u) v.push_back(std::move(c));
        }
        mutable std::mutex mu;
        std::vector<strata::core::ConversationCheckpoint> v;
    } s0_pool;

    strata::agx::StageCheckpointPoolsAgx stage_pools;
    strata::agx::StageCheckpointSpecAgx spec{4096, 512, 256, 128, 64, 2, true};
    stage_pools.configure_specs({spec, spec, spec}, /*cap=*/2, /*ready=*/2);
    EXPECT_TRUE(stage_pools.on());
    EXPECT_EQ(stage_pools.stage_count(), 3u);

    stage_pools.topup_async(
        s0_pool, spec,
        /*cache_budget_bytes=*/size_t{64} << 20, /*resident_bytes=*/0,
        /*ram_keep_bytes=*/size_t{1} << 20, /*allow_unknown_mem=*/true,
        []() { return false; },
        []() -> std::optional<uint64_t> { return uint64_t{64} << 20; },
        []() {});
    stage_pools.wait_topup();  // joins background refill cleanly without aborting it.

    EXPECT_EQ(s0_pool.held(), 2u);
    for (size_t k = 0; k < 3u; ++k) EXPECT_EQ(stage_pools.held(k), 2u);
    const size_t idle_before = stage_pools.idle_bytes();
    EXPECT_TRUE(idle_before >= 6u * spec.checkpoint_bytes());

    auto taken_live = stage_pools.take(1);
    EXPECT_EQ(taken_live.gdn.size(), spec.gdn);
    EXPECT_EQ(stage_pools.held(1), 1u);
    stage_pools.give(1, std::move(taken_live));
    EXPECT_EQ(stage_pools.held(1), 2u);

    const size_t shrunk = stage_pools.shrink(idle_before);
    EXPECT_EQ(shrunk, idle_before);
    EXPECT_EQ(stage_pools.idle_bytes(), 0u);
    std::printf("  [OK] Suite 10: MultiStageKeptCheckpointsCowFreezeZeroCopy & StageCheckpointPoolsAgx\n");
}

// =================================================================================================
// Suite 11: TrimPoolPreservesIncomingWarmGranules
// =================================================================================================
void test_suite11_trim_pool_preserves_incoming_warm_granules() {
    class MockPoolBudget final : public strata::core::SegmentPoolBudget {
    public:
        explicit MockPoolBudget(size_t idle_b) : idle_(idle_b) {}
        size_t idle_bytes() const override { return idle_; }
        size_t shrink(size_t want) override {
            ++shrink_calls;
            const size_t take = std::min(want, idle_);
            idle_ -= take;
            shrunk_total += take;
            return take;
        }
        size_t idle_ = 0;
        size_t shrink_calls = 0;
        size_t shrunk_total = 0;
    };

    auto make_conv = [](size_t bytes, std::vector<int32_t> ids) {
        strata::core::SavedConversation sc;
        sc.live.ids = std::move(ids);
        sc.live.gdn.resize(bytes, 0x5Au);
        return sc;
    };

    constexpr size_t kUnit = size_t{1} << 10;  // 1 KiB scale (exact same 8:6:2:1.77 ratio, <8 MiB RAM under ASan/TSan)
    constexpr size_t kBudget = 8192u * kUnit;
    strata::core::ConversationCache cache(kBudget, /*slots=*/8);
    MockPoolBudget pool_budget(2048u * kUnit);
    cache.set_pool(&pool_budget);

    // Park a 6144-unit conversation -> bytes() ~= 6144, idle == 2048 -> bytes + idle <= 8192 (0 double-count trim).
    EXPECT_TRUE(cache.put(make_conv(6144u * kUnit, {1, 2, 3})));
    const size_t idle_after_put1 = pool_budget.idle_;
    EXPECT_TRUE(idle_after_put1 >= 2000u * kUnit);

    // Critical bug reproduction: `make_room(incoming = 1812, held = 0)` when `bytes = 6144, idle = 2000`.
    // Old buggy `trim_pool(held + incoming)` computed `6144 + 2000 + 1812 > 8192` and called
    // `MADV_DONTNEED` on 1812 units of warm slabs 1 ms before allocation.
    // Fixed `peak = bytes + held + max(idle, incoming)` = `6144 + 2000 = 8144 <= 8192` -> ZERO shrink.
    pool_budget.shrink_calls = 0;
    pool_budget.shrunk_total = 0;
    pool_budget.idle_ = 2000u * kUnit;
    EXPECT_TRUE(cache.make_room(1812u * kUnit, 0));
    EXPECT_EQ(pool_budget.shrink_calls, 0u);
    EXPECT_EQ(pool_budget.shrunk_total, 0u);
    EXPECT_EQ(pool_budget.idle_, 2000u * kUnit);

    // Overflow test: `bytes = 6144, held = 512, idle = 2000, incoming = 1000`:
    // True peak before eviction = 6144 + 512 + max(2000, 1000) = 8656 -> shrinks ONLY ~464 (NOT 1464).
    EXPECT_TRUE(cache.make_room(1000u * kUnit, 512u * kUnit));
    EXPECT_TRUE(pool_budget.shrunk_total < 600u * kUnit);

    // Post-put `trim_pool(held, 0)` bounds `bytes() + idle <= budget` cleanly.
    pool_budget.idle_ = 3000u * kUnit;
    EXPECT_TRUE(cache.put(make_conv(6000u * kUnit, {4, 5, 6})));
    EXPECT_TRUE(cache.bytes() + pool_budget.idle_ <= kBudget);
    std::printf("  [OK] Suite 11: TrimPoolPreservesIncomingWarmGranules\n");
}

// =================================================================================================
// Suite 12: EvictedRamOnlySettledVictimFastReturnsSegpool (+ Negative Controls)
// =================================================================================================
void test_suite12_evicted_ram_only_settled_victim_fast_returns_segpool() {
    MockSegmentPoolOs os;
    strata::core::SegmentPool segpool(os, size_t{16} << 20);
    EXPECT_TRUE(segpool.active());
    EXPECT_TRUE(segpool.populate_step(size_t{8} << 20) > 0);
    EXPECT_TRUE(strata::core::segment_pool_install(&segpool));
    struct PoolUninstall {
        ~PoolUninstall() { strata::core::segment_pool_uninstall_for_test(); }
    } uninstall_guard{};

    auto make_victim_with_kv = []() {
        strata::core::SavedConversation v;
        v.live.ids = {1, 2, 3, 4};
        strata::core::ConversationKv kv;
        kv.k.resize(size_t{1} << 20);  // >= 512 KiB -> allocated directly from `segpool`!
        v.kv.push_back(std::move(kv));
        strata::core::SavedConversation st1;
        strata::core::ConversationKv kv1;
        kv1.k.resize(size_t{1} << 20);
        st1.kv.push_back(std::move(kv1));
        v.stage_images.push_back(std::move(st1));
        return v;
    };

    // 1. Positive control: settled victim (`!pending && !live_pending && host_copy_job_id == 0 && no k.pending`)
    //    IMMEDIATELY returns ALL stage KV slabs to `segpool`!
    {
        auto v = make_victim_with_kv();
        const size_t idle_before = segpool.idle_bytes();
        const size_t cleared = strata::agx::park_try_fast_return_settled_kv_agx(v);
        EXPECT_EQ(cleared, 2u);
        EXPECT_TRUE(v.kv.empty());
        EXPECT_TRUE(v.stage_images[0].kv.empty());
        EXPECT_TRUE(segpool.idle_bytes() >= idle_before + (size_t{2} << 20));
    }

    // 2. Negative control A: active `victim.pending != nullptr` -> MUST NOT clear `victim.kv`!
    {
        auto v = make_victim_with_kv();
        v.pending = std::make_shared<int>(1);
        const size_t cleared = strata::agx::park_try_fast_return_settled_kv_agx(v);
        EXPECT_EQ(cleared, 1u);       // stage 1 settled, stage 0 protected.
        EXPECT_EQ(v.kv.size(), 1u);   // stage 0 KV untouched.
        EXPECT_TRUE(v.stage_images[0].kv.empty());
    }

    // 3. Negative control B: active `victim.live_pending != nullptr` -> MUST NOT clear `victim.kv`!
    {
        auto v = make_victim_with_kv();
        v.live_pending = std::make_shared<int>(2);
        const size_t cleared = strata::agx::park_try_fast_return_settled_kv_agx(v);
        EXPECT_EQ(cleared, 1u);
        EXPECT_EQ(v.kv.size(), 1u);
    }

    // 4. Negative control C: active per-layer `k.pending != nullptr` -> MUST NOT clear `victim.kv`!
    {
        auto v = make_victim_with_kv();
        v.kv[0].pending = std::make_shared<int>(3);
        const size_t cleared = strata::agx::park_try_fast_return_settled_kv_agx(v);
        EXPECT_EQ(cleared, 1u);
        EXPECT_EQ(v.kv.size(), 1u);
    }

#ifdef STRATA_AGX_EXT
    // 5. Negative control D: active `victim.host_copy_job_id != 0` -> MUST NOT clear `victim.kv`!
    {
        auto v = make_victim_with_kv();
        v.host_copy_job_id = 42ULL;
        const size_t cleared = strata::agx::park_try_fast_return_settled_kv_agx(v);
        EXPECT_EQ(cleared, 1u);
        EXPECT_EQ(v.kv.size(), 1u);
    }
#endif

    std::printf("  [OK] Suite 12: EvictedRamOnlySettledVictimFastReturnsSegpool (+ 4 negative controls)\n");
}

// =================================================================================================
// Suite 13: AutoBudgetExpandsStatic256To512RespectingFloor & Platform Spill Config Defaults
// =================================================================================================
void test_suite13_auto_budget_expands_256_to_512_and_spill_defaults() {
    // 1. Default auto-budget ON when `park_async_pipeline && park_per_device_ring`, OFF on explicit "0".
    set_env_var("STRATA_PARK_PER_DEVICE_RING", "1");
    set_env_var("STRATA_PARK_ASYNC_PIPELINE", "1");
    set_env_var("STRATA_PARK_RING_AUTO_BUDGET", nullptr);
    set_env_var("STRATA_PARK_RING_MIB_BY_DEV", "512,256,512,512");
    set_env_var("STRATA_PARK_RING_FLOOR_MIB_BY_DEV", "400,400,400,400");
    strata::agx::reset_env_for_tests();
    EXPECT_TRUE(strata::agx::park_ring_auto_budget_enabled_agx());

    // 2. CUDA1 has legacy static 256 MiB, 1410 MiB free, 400 MiB floor -> expands to 512 MiB.
    //    CUDA2 has tight 640 MiB free, 400 MiB floor -> expands only to 240 MiB (floor strictly >= 400 MiB).
    {
        MockRingMem mem;
        std::array<size_t, 4> dev_free = {size_t{2048} << 20, size_t{1410} << 20, size_t{640} << 20, size_t{2048} << 20};
        std::array<size_t, 4> dev_min_free = dev_free;
        std::mutex dm;
        std::unordered_map<void*, std::pair<int, size_t>> allocs;

        strata::agx::ParkRingMockOps ops{};
        ops.mem_info = [&](int d, size_t& f, size_t& t) -> bool {
            std::lock_guard<std::mutex> lk(dm);
            f = dev_free[static_cast<size_t>(d)];
            t = size_t{24576} << 20;
            return true;
        };
        ops.alloc_vram = [&](int d, size_t b) -> void* {
            std::lock_guard<std::mutex> lk(dm);
            if (dev_free[static_cast<size_t>(d)] < b) return nullptr;
            // Suite 13 only exercises budget & floor accounting (no copies into slot): allocate 64B token.
            void* p = std::malloc(64);
            if (!p) return nullptr;
            dev_free[static_cast<size_t>(d)] -= b;
            if (dev_free[static_cast<size_t>(d)] < dev_min_free[static_cast<size_t>(d)]) {
                dev_min_free[static_cast<size_t>(d)] = dev_free[static_cast<size_t>(d)];
            }
            allocs[p] = {d, b};
            return p;
        };
        ops.free_vram = [&](int, void* p) {
            if (!p) return;
            std::lock_guard<std::mutex> lk(dm);
            auto it = allocs.find(p);
            if (it != allocs.end()) {
                dev_free[static_cast<size_t>(it->second.first)] += it->second.second;
                allocs.erase(it);
            }
            std::free(p);
        };
        ops.copy_d2d = [](int, void* d, const void* s, size_t n) { if (n) std::memcpy(d, s, n); };
        ops.copy_d2h = [](int, void* d, const void* s, size_t n) { if (n) std::memcpy(d, s, n); };
        strata::agx::park_ring_set_mock_ops_for_tests_agx(ops);

        // 272 MiB request on CUDA1 (> legacy 256 MiB) MUST succeed in a single full slot (non-chunked)
        constexpr size_t k272MiB = size_t{272} << 20;
        EXPECT_TRUE(strata::agx::park_ring_kv_begin_agx(1, k272MiB));
        const auto st1 = strata::agx::park_ring_stats_for_dev_agx(1);
        EXPECT_EQ(st1.budget_bytes, uint64_t{512} << 20);
        EXPECT_TRUE(dev_min_free[1] >= (size_t{400} << 20));
        strata::agx::park_ring_kv_abandon_agx(1);

        // Tight CUDA2 (640 MiB free - 400 MiB floor = 240 MiB budget): 224 MiB fits while keeping >= 400 MiB free.
        constexpr size_t k224MiB = size_t{224} << 20;
        EXPECT_TRUE(strata::agx::park_ring_kv_begin_agx(2, k224MiB));
        const auto st2 = strata::agx::park_ring_stats_for_dev_agx(2);
        EXPECT_EQ(st2.budget_bytes, uint64_t{240} << 20);
        EXPECT_TRUE(dev_min_free[2] >= (size_t{400} << 20));
        strata::agx::park_ring_kv_abandon_agx(2);

        (void) strata::agx::park_per_device_ring_release_all_agx();
        strata::agx::park_ring_set_mock_ops_for_tests_agx({});
        EXPECT_EQ(allocs.size(), 0u);
    }

    // Explicit opt-out respected.
    set_env_var("STRATA_PARK_RING_AUTO_BUDGET", "0");
    EXPECT_TRUE(!strata::agx::park_ring_auto_budget_enabled_agx());
    set_env_var("STRATA_PARK_RING_AUTO_BUDGET", nullptr);

    // 3. Platform NVMe KV offload pipeline defaults: non-zero `ram_floor_bytes` + explicit `max_queue_bytes`.
    set_env_var("STRATA_NVME_WRITE_QUEUE_MIB", nullptr);
    set_env_var("STRATA_NVME_HOST_RAM_FLOOR_MIB", nullptr);
    const auto linux_cfg = strata::agx::park_default_spill_pipeline_config_agx(/*is_wsl2_or_win=*/false);
    EXPECT_EQ(linux_cfg.ram_floor_bytes, uint64_t{8192} << 20);
    EXPECT_EQ(linux_cfg.max_queue_bytes, uint64_t{4096} << 20);
    const auto wsl_cfg = strata::agx::park_default_spill_pipeline_config_agx(/*is_wsl2_or_win=*/true);
    EXPECT_EQ(wsl_cfg.ram_floor_bytes, uint64_t{4096} << 20);
    EXPECT_EQ(wsl_cfg.max_queue_bytes, uint64_t{2048} << 20);

    // Clamp default Linux ram_floor_bytes strictly below min_free_bytes when env override is unset.
    const auto clamped_6g = strata::agx::park_default_spill_pipeline_config_agx(
        /*is_wsl2_or_win=*/false, uint64_t{6144} << 20);
    EXPECT_EQ(clamped_6g.ram_floor_bytes, uint64_t{5120} << 20);
    const auto clamped_min = strata::agx::park_default_spill_pipeline_config_agx(
        /*is_wsl2_or_win=*/false, uint64_t{2560} << 20);
    EXPECT_EQ(clamped_min.ram_floor_bytes, uint64_t{2048} << 20);
    const auto clamped_low = strata::agx::park_default_spill_pipeline_config_agx(
        /*is_wsl2_or_win=*/false, uint64_t{1536} << 20);
    EXPECT_EQ(clamped_low.ram_floor_bytes, uint64_t{2048} << 20);
    // Explicit STRATA_NVME_HOST_RAM_FLOOR_MIB override remains authoritative.
    set_env_var("STRATA_NVME_HOST_RAM_FLOOR_MIB", "8192");
    const auto explicit_override = strata::agx::park_default_spill_pipeline_config_agx(
        /*is_wsl2_or_win=*/false, uint64_t{6144} << 20);
    EXPECT_EQ(explicit_override.ram_floor_bytes, uint64_t{8192} << 20);
    set_env_var("STRATA_NVME_HOST_RAM_FLOOR_MIB", nullptr);

    set_env_var("STRATA_PARK_PER_DEVICE_RING", nullptr);
    set_env_var("STRATA_PARK_ASYNC_PIPELINE", nullptr);
    set_env_var("STRATA_PARK_RING_MIB_BY_DEV", nullptr);
    set_env_var("STRATA_PARK_RING_FLOOR_MIB_BY_DEV", nullptr);
    strata::agx::reset_env_for_tests();
    std::printf("  [OK] Suite 13: AutoBudgetExpandsStatic256To512RespectingFloor & platform spill defaults\n");
}

// =================================================================================================
// Suite 14: P0-1 Race Test — RingSlot `fence_pins` Protects `ft.ev` Against Concurrent Evict/Release
// =================================================================================================
void test_suite14_p0_ring_slot_fence_pin_race() {
    set_env_var("STRATA_PARK_PER_DEVICE_RING", "1");
    set_env_var("STRATA_PARK_ASYNC_PIPELINE", "1");
    set_env_var("STRATA_PARK_RING_AUTO_BUDGET", "0");
    set_env_var("STRATA_PARK_RING_MIB_BY_DEV", "32,32,32,32");
    set_env_var("STRATA_PARK_RING_FLOOR_MIB_BY_DEV", "512,512,512,512");
    strata::agx::reset_env_for_tests();

    MockRingMem mem;
    std::atomic<bool> in_fence{false};
    std::atomic<bool> allow_fence_exit{false};
    std::atomic<int> freed_while_fencing{0};
    std::atomic<int> war_fence_calls{0};

    auto ops = mem.ops();
    auto orig_free = ops.free_vram;
    ops.free_vram = [&](int d, void* p) {
        if (in_fence.load(std::memory_order_acquire)) {
            freed_while_fencing.fetch_add(1, std::memory_order_acq_rel);
        }
        orig_free(d, p);
    };
    ops.on_war_fence = [&](int, uint64_t, uint64_t, void*, bool cap) {
        if (!cap) {
            war_fence_calls.fetch_add(1, std::memory_order_acq_rel);
            in_fence.store(true, std::memory_order_release);
            while (!allow_fence_exit.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            in_fence.store(false, std::memory_order_release);
        }
    };
    strata::agx::park_ring_set_mock_ops_for_tests_agx(ops);

    constexpr size_t kSlotBytes = size_t{16} << 20;
    std::vector<uint8_t> src(kSlotBytes, 0x77u), dst(kSlotBytes, 0u);
    std::string err;

    // Park 1 slot filling half of 32 MiB budget, join D2H so slot would be evictable EXCEPT for `fence_pins`!
    EXPECT_TRUE(strata::agx::park_ring_kv_begin_agx(0, kSlotBytes));
    const uint64_t stag = strata::agx::park_ring_kv_slot_tag_agx(0);
    const uint64_t itag = strata::agx::park_ring_kv_next_img_tag_cur_dev_agx();
    EXPECT_EQ(strata::agx::park_ring_kv_stage_part_agx(0, itag, 0, src.data(), kSlotBytes, 0, {{dst.data(), 0, kSlotBytes}}, err), 1);
    EXPECT_TRUE(strata::agx::park_ring_kv_launch_agx(0, err));
    EXPECT_TRUE(strata::agx::park_ring_kv_join_agx(0));

    // Thread A enters `park_ring_kv_fence_slot_agx` and pauses inside `on_war_fence` with `r->mu` unlocked.
    std::thread fencer([&]() {
        EXPECT_TRUE(strata::agx::park_ring_kv_fence_slot_agx(0, stag, reinterpret_cast<void*>(0x10)));
    });
    while (!in_fence.load(std::memory_order_acquire)) std::this_thread::yield();

    // Thread B concurrently tries to evict by requesting 32 MiB (entire budget) -> MUST NOT evict/free pinned slot.
    EXPECT_TRUE(!strata::agx::park_ring_kv_begin_agx(0, size_t{32} << 20));
    EXPECT_EQ(freed_while_fencing.load(std::memory_order_acquire), 0);

    // Thread C concurrently calls `park_per_device_ring_release_all_agx()` -> MUST block until `FencePinGuard` exits.
    std::atomic<bool> release_done{false};
    std::thread releaser([&]() {
        (void) strata::agx::park_per_device_ring_release_all_agx();
        release_done.store(true, std::memory_order_release);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    EXPECT_TRUE(!release_done.load(std::memory_order_acquire));
    EXPECT_EQ(freed_while_fencing.load(std::memory_order_acquire), 0);

    // Release fencer -> `FencePinGuard` unpins -> `release_all` finishes cleanly with 0 leaked allocations.
    allow_fence_exit.store(true, std::memory_order_release);
    fencer.join();
    releaser.join();
    EXPECT_TRUE(release_done.load(std::memory_order_acquire));
    EXPECT_EQ(freed_while_fencing.load(std::memory_order_acquire), 0);
    EXPECT_EQ(mem.allocs.size(), 0u);

    // Idle fast-path: calling `park_ring_kv_fence_stream_agx` on idle ring invokes 0 WAR fences.
    const int calls_before_idle = war_fence_calls.load(std::memory_order_acquire);
    EXPECT_TRUE(strata::agx::park_ring_kv_fence_stream_agx(0, reinterpret_cast<void*>(0x20)));
    EXPECT_EQ(war_fence_calls.load(std::memory_order_acquire), calls_before_idle);

    strata::agx::park_ring_set_mock_ops_for_tests_agx({});
    set_env_var("STRATA_PARK_PER_DEVICE_RING", nullptr);
    set_env_var("STRATA_PARK_ASYNC_PIPELINE", nullptr);
    set_env_var("STRATA_PARK_RING_AUTO_BUDGET", nullptr);
    set_env_var("STRATA_PARK_RING_MIB_BY_DEV", nullptr);
    set_env_var("STRATA_PARK_RING_FLOOR_MIB_BY_DEV", nullptr);
    strata::agx::reset_env_for_tests();
    std::printf("  [OK] Suite 14: P0-1 RingSlot fence_pins protects ft.ev against concurrent evict & release\n");
}

// =================================================================================================
// Suite 15: P0-2 Race Test — SavedConversation `host_copy_job_id` Join-Before-Drop (0 UAF / 0 Races)
// =================================================================================================
void test_suite15_p0_host_copy_job_id_join_before_drop() {
    set_env_var("STRATA_PARK_ASYNC_PIPELINE", "1");
    set_env_var("STRATA_PARK_HOST_NT_COPY", "1");
    strata::agx::reset_env_for_tests();

    struct RawSpan { uint8_t* dst; const uint8_t* src; size_t n; };
    constexpr size_t kBytes = size_t{2} << 20;  // 2 MiB (>= 256 KiB AVX2 NT threshold)
    std::vector<uint8_t> src(kBytes);
    for (size_t i = 0; i < kBytes; ++i) src[i] = static_cast<uint8_t>((i * 17u + 3u) & 0xFFu);

    strata::agx::AsyncSpillPipelineConfig cfg{};
    cfg.max_depth = 4;
    cfg.ram_floor_bytes = 0;
    cfg.lower_worker_priority = false;
    strata::agx::AsyncSpillPipeline<strata::core::SavedConversation> pipe(cfg);
    pipe.start();

    // Repeat 12 iterations alternating direct drop AND off-thread `enqueue_drop` while AVX2 NT copy is in flight.
    // Under ASan + TSan, freeing `dst` before worker completes would immediately trigger heap-use-after-free.
    for (int iter = 0; iter < 12; ++iter) {
        strata::core::SavedConversation sc;
        sc.live.ids = {1, 2, iter};
        strata::core::ConversationKv kv;
        kv.k.resize(kBytes);
        std::vector<RawSpan> spans;
        EXPECT_TRUE(kv.k.visit(0, kBytes, [&](uint8_t* p, size_t n, size_t at) {
            spans.push_back({p, src.data() + at, n});
            return true;
        }));
        uint64_t jid = 0;
        {
            strata::agx::ScopedParkHostCopyCollectorAgx collector;
            jid = strata::agx::park_async_host_copy_submit_kv_agx(kv, spans);
            EXPECT_TRUE(jid != 0ULL);
            const uint64_t collected = collector.take_max_job_id();
            EXPECT_EQ(collected, jid);
#ifdef STRATA_AGX_EXT
            sc.host_copy_job_id = collected;
#endif
        }
        sc.kv.push_back(std::move(kv));
        // Negative check: while `host_copy_job_id` / `k.pending` is active, fast-return MUST refuse to clear `sc.kv`!
        EXPECT_EQ(strata::agx::park_try_fast_return_settled_kv_agx(sc), 0u);
        EXPECT_EQ(sc.kv.size(), 1u);

        if ((iter & 1) == 0) {
            // Drop immediately via `AsyncSpillPipeline::enqueue_drop` while background copy writes `dst`!
            pipe.enqueue_drop(std::move(sc));
        } else {
            // Drop directly on caller thread: `~ConversationKv()` MUST join `jid` before freeing `kv.k`!
            strata::core::SavedConversation local = std::move(sc);
            (void) local;
        }
    }
    pipe.wait_idle();
    pipe.stop();
    strata::agx::park_async_host_copy_join_all_agx();

    set_env_var("STRATA_PARK_ASYNC_PIPELINE", nullptr);
    set_env_var("STRATA_PARK_HOST_NT_COPY", nullptr);
    strata::agx::reset_env_for_tests();
    std::printf("  [OK] Suite 15: P0-2 SavedConversation host_copy_job_id join-before-drop (0 UAF / 0 TSan races)\n");
}

}  // namespace

int main() {
    std::printf("[agx_async_park_pipeline_test] running 15 suites...\n");
    test_suite1_defaults_and_env();
    test_suite2_eight_state_machine();
    test_suite3_per_slot_war_fence_and_capture_guard();
    test_suite4_depth4_spill_read_through_and_offthread_free();
    test_suite5_tbw_200gb_guard();
    test_suite6_cgroup_v2_ram_guard();
    test_suite7_nt_copy_async_host_pool_and_segpool();
    test_suite8_async_park_worker_p0_regression();
    test_suite9_multistage_partition_dropped_preserves_merge_back();
    test_suite10_multistage_kept_cow_freeze_and_stage_pools();
    test_suite11_trim_pool_preserves_incoming_warm_granules();
    test_suite12_evicted_ram_only_settled_victim_fast_returns_segpool();
    test_suite13_auto_budget_expands_256_to_512_and_spill_defaults();
    test_suite14_p0_ring_slot_fence_pin_race();
    test_suite15_p0_host_copy_job_id_join_before_drop();
    if (g_failures != 0) {
        std::fprintf(stderr, "[agx_async_park_pipeline_test] FAILED (%d failures)\n", g_failures);
        return 1;
    }
    std::printf("[agx_async_park_pipeline_test] ALL 15 SUITES PASSED (0 failures)\n");
    return 0;
}
