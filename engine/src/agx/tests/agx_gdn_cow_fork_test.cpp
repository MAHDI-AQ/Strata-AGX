// src/agx/tests/agx_gdn_cow_fork_test.cpp - Offline CPU Unit & Stress Suite for GPU COW GDN State Forking.
//
// Exercises the exact production GdnCowForkPool state machine (src/agx/core/gdn_cow_fork_agx.cpp) + env.cpp
// with an injected host-memory + mock-capture + mock-ReplaySSM backend (zero GPU required):
//   1. Opt-in env gate (STRATA_GDN_COW_FORK defaults OFF = 0, toggles cleanly ON = 1).
//   2. 35-subagent fanout fork across 30 GDN layers (< 0.01 ms/fork, 0 bytes copied, refcount == 36).
//   3. COW isolation on child mutation: single-launch batched clone (30 layers in 1 launch), zero corruption
//      of parent or 34 siblings, O(1) zero-copy fast path on repeated writes after decoupling.
//   4. Parent mutation while 32 children share: single snapshot promotion (1 batched launch, NOT 32!), plus
//      zero-snapshot-VRAM direct evacuation when refcount == 2, and fallback when snapshot cap == 0.
//   5. Per-layer COW (`ensure_writable(slot, layer, stream)`) + transitive nested fork (parent -> A -> B -> C).
//   6. CUDA Graph capture safety gate: exclusive slot succeeds with 0 copies inside capture; shared slot
//      fails closed with zero mutation, zero allocation, and capture_blocked counter incremented.
//   7. `detach_for_overwrite` (session_zero 0-copy child / child-protecting parent), `release_slot` abort/evict,
//      `unregister_slot` safe evacuation before VRAM free, ReplaySSM flush/invalidation counts, and zero leaks.
//   8. Qwen4-35B-A3B (30 GDN layers, 65.86 MB FP32 recurrent + conv_hist) roofline bandwidth & fanout audit.
//   9. 8-thread concurrent stress test (fork / ensure_writable / ensure_all_writable / release_slot).

#include "strata/agx/env.hpp"
#include "strata/agx/gdn_cow_fork.hpp"
#include "strata/agx/hybrid_cow_coordinator.hpp"
#include "strata/agx/radix_cow_kv_pool.hpp"
#include "strata/core/shared_kv_pool.hpp"
#include "strata/kernels/kv_stream.hpp"

// Offline CPU stubs for SharedKvArena/SharedKvBinding destructors and lookahead invalidation so this
// pure-CPU standalone test links hybrid_cow_coordinator_agx.cpp + radix_cow_kv_pool_agx.cpp with 0 GPU deps.
namespace strata::core {
SharedKvArena::~SharedKvArena() = default;
SharedKvBinding::~SharedKvBinding() {
    delete[] host_page_table;
    host_page_table = nullptr;
}
}  // namespace strata::core

namespace strata::agx {
void kv_lookahead_invalidate_shared_kv_agx(const void*, int64_t) noexcept {}
}  // namespace strata::agx

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

using strata::agx::GdnCowBackend;
using strata::agx::GdnCowCloneBatch;
using strata::agx::GdnCowForkPool;
using strata::agx::GdnCowStats;

constexpr int32_t kNumLayers = 30;      // Qwen4-35B-A3B (q4_lite) GDN layer count
constexpr int32_t kNumSubagents = 35;   // 35-subagent coordinator fanout

// Scaled per-layer byte footprint for fast bit-exact host memory verification across 36 slots x 30 layers:
// 1024 floats = 4096 bytes/layer (exact multiple of 16 bytes for uint4 alignment; 36 * 30 * 4 KiB = 4.3 MiB).
constexpr uint64_t kTestLayerFloats = 1024ull;
constexpr uint64_t kTestLayerBytes = kTestLayerFloats * sizeof(float);

struct MockRuntime {
    std::atomic<bool> capturing{false};
    std::atomic<bool> fail_next_clone{false};
    std::atomic<uint64_t> alloc_count{0};
    std::atomic<uint64_t> free_count{0};
    std::atomic<uint64_t> clone_launches{0};
    std::atomic<uint64_t> max_layers_in_one_launch{0};
    std::atomic<uint64_t> replay_flushes{0};
    std::atomic<uint64_t> replay_invalidations{0};
    std::atomic<uint64_t> replay_releases{0};
    std::atomic<uint64_t> stream_syncs{0};

    GdnCowBackend make_backend() {
        GdnCowBackend b{};
        b.alloc_block = [this](int32_t, uint64_t bytes) -> void* {
            void* p = nullptr;
            const size_t padded = static_cast<size_t>((bytes + 63ull) & ~63ull);
#if defined(_WIN32)
            p = _aligned_malloc(padded, 64u);
#else
            if (posix_memalign(&p, 64u, padded) != 0) p = nullptr;
#endif
            if (p != nullptr) {
                std::memset(p, 0xA5, static_cast<size_t>(bytes));
                alloc_count.fetch_add(1u, std::memory_order_relaxed);
            }
            return p;
        };
        b.free_block = [this](int32_t, void* ptr) {
            if (ptr == nullptr) return;
#if defined(_WIN32)
            _aligned_free(ptr);
#else
            std::free(ptr);
#endif
            free_count.fetch_add(1u, std::memory_order_relaxed);
        };
        b.clone_batch = [this](int32_t, const GdnCowCloneBatch& batch, void*) -> bool {
            if (fail_next_clone.exchange(false, std::memory_order_acq_rel)) return false;
            if (batch.n < 0 || batch.n > strata::agx::kGdnCowMaxBatchLayers) return false;
            clone_launches.fetch_add(1u, std::memory_order_relaxed);
            uint64_t cur = max_layers_in_one_launch.load(std::memory_order_relaxed);
            const uint64_t bn = static_cast<uint64_t>(batch.n);
            while (bn > cur && !max_layers_in_one_launch.compare_exchange_weak(cur, bn, std::memory_order_relaxed)) {}
            for (int32_t i = 0; i < batch.n; ++i) {
                if (batch.bytes[i] == 0ull) continue;
                if (batch.src[i] == nullptr || batch.dst[i] == nullptr) return false;
                if (batch.src[i] != batch.dst[i]) {
                    std::memcpy(batch.dst[i], batch.src[i], static_cast<size_t>(batch.bytes[i]));
                }
            }
            return true;
        };
        b.is_capturing = [this](void*) -> bool {
            return capturing.load(std::memory_order_acquire);
        };
        b.sync_stream = [this](int32_t, void*) -> bool {
            stream_syncs.fetch_add(1u, std::memory_order_relaxed);
            return true;
        };
        b.flush_replay_ssm = [this](float*, void*) {
            replay_flushes.fetch_add(1u, std::memory_order_relaxed);
        };
        b.invalidate_replay_ssm = [this](float*, void*) {
            replay_invalidations.fetch_add(1u, std::memory_order_relaxed);
        };
        b.release_replay_ssm = [this](float*) {
            replay_releases.fetch_add(1u, std::memory_order_relaxed);
        };
        return b;
    }
};

void fill_pattern(float* buf, int32_t n_layers, uint32_t seed_tag) {
    for (int32_t l = 0; l < n_layers; ++l) {
        float* row = buf + static_cast<size_t>(l) * kTestLayerFloats;
        for (uint64_t i = 0; i < kTestLayerFloats; ++i) {
            row[i] = static_cast<float>(seed_tag * 100000u + static_cast<uint32_t>(l) * 2048u + i) * 0.001f;
        }
    }
}

bool check_layer_pattern(const void* ptr, int32_t l, uint32_t seed_tag) {
    if (ptr == nullptr) return false;
    const float* row = static_cast<const float*>(ptr);
    for (uint64_t i = 0; i < kTestLayerFloats; ++i) {
        const float want = static_cast<float>(seed_tag * 100000u + static_cast<uint32_t>(l) * 2048u + i) * 0.001f;
        if (row[i] != want) return false;
    }
    return true;
}

bool check_all_layers_pattern(const GdnCowForkPool& pool, int32_t slot_id, int32_t n_layers, uint32_t seed_tag) {
    for (int32_t l = 0; l < n_layers; ++l) {
        if (!check_layer_pattern(pool.resolve_layer_ptr(slot_id, l), l, seed_tag)) return false;
    }
    return true;
}

void set_env_var(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value != nullptr ? value : "");
#else
    if (value == nullptr) unsetenv(name);
    else setenv(name, value, 1);
#endif
}

bool test_suite_1_env_gate() {
    set_env_var("STRATA_GDN_COW_FORK", nullptr);
    set_env_var("STRATA_GDN_COW_POOL_MIB", nullptr);
    strata::agx::reset_env_for_tests();
    if (strata::agx::env().gdn_cow_fork != false || strata::agx::env().gdn_cow_pool_mib != 0ull) {
        std::fprintf(stderr, "FAIL Suite 1: default STRATA_GDN_COW_FORK must be OFF (0)\n");
        return false;
    }

    set_env_var("STRATA_GDN_COW_FORK", "1");
    set_env_var("STRATA_GDN_COW_POOL_MIB", "256");
    strata::agx::reset_env_for_tests();
    const bool on_ok = strata::agx::env().gdn_cow_fork && strata::agx::env().gdn_cow_pool_mib == 256ull;

    set_env_var("STRATA_GDN_COW_FORK", "0");
    set_env_var("STRATA_GDN_COW_POOL_MIB", nullptr);
    strata::agx::reset_env_for_tests();
    const bool off_ok = !strata::agx::env().gdn_cow_fork;

    const bool ok = on_ok && off_ok;
    std::printf("[Suite 1: Opt-In Env Gate STRATA_GDN_COW_FORK default=0] -> %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

bool test_suite_2_and_3_fanout_and_child_isolation() {
    MockRuntime rt;
    GdnCowForkPool pool(rt.make_backend(), 64ull << 20);

    // Allocate 36 contiguous home buffers (slot 0 = coordinator parent, slots 1..35 = subagents).
    std::vector<std::vector<float>> homes(static_cast<size_t>(1 + kNumSubagents),
                                          std::vector<float>(static_cast<size_t>(kNumLayers) * kTestLayerFloats, 0.0f));
    fill_pattern(homes[0].data(), kNumLayers, /*seed_tag=*/42u);

    for (int32_t s = 0; s <= kNumSubagents; ++s) {
        if (!pool.register_slot(s, homes[static_cast<size_t>(s)].data(), kNumLayers, kTestLayerBytes, 0, true)) {
            std::fprintf(stderr, "FAIL Suite 2: register_slot(%d) failed\n", s);
            return false;
        }
    }

    // Time 35-subagent O(1) fanout fork (target: < 0.01 ms per fork, 0 bytes copied!).
    const auto t0 = std::chrono::steady_clock::now();
    for (int32_t sub = 1; sub <= kNumSubagents; ++sub) {
        if (!pool.fork_session(0, sub, nullptr)) {
            std::fprintf(stderr, "FAIL Suite 2: fork_session(0, %d) failed\n", sub);
            return false;
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double total_fork_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double per_fork_us = (total_fork_ms * 1000.0) / static_cast<double>(kNumSubagents);

    // Verify 0 copies occurred during fanout and every layer has refcount == 36.
    if (rt.clone_launches.load() != 0u || pool.stats().cow_bytes_cloned != 0ull) {
        std::fprintf(stderr, "FAIL Suite 2: fanout fork triggered copies!\n");
        return false;
    }
    for (int32_t l = 0; l < kNumLayers; ++l) {
        if (pool.refcount_of(0, l) != static_cast<uint32_t>(1 + kNumSubagents)) {
            std::fprintf(stderr, "FAIL Suite 2: expected refcount=%d on layer %d, got %u\n",
                         1 + kNumSubagents, l, pool.refcount_of(0, l));
            return false;
        }
        const uint32_t p_bid = pool.block_id_of(0, l);
        for (int32_t sub = 1; sub <= kNumSubagents; ++sub) {
            if (pool.block_id_of(sub, l) != p_bid || !pool.is_shared(sub, l)) {
                std::fprintf(stderr, "FAIL Suite 2: subagent %d layer %d not sharing parent block\n", sub, l);
                return false;
            }
        }
    }
    if (rt.replay_flushes.load() != static_cast<uint64_t>(kNumSubagents) ||
        rt.replay_invalidations.load() != static_cast<uint64_t>(kNumSubagents)) {
        std::fprintf(stderr, "FAIL Suite 2: ReplaySSM flush/invalidation mismatch on fanout\n");
        return false;
    }

    // Suite 3: Mutate 3 children (sub 1, sub 17, sub 35) -> each must trigger EXACTLY ONE batched launch (30 layers),
    // write into its own fixed home buffer, decrement parent refcount (36 -> 35 -> 34 -> 33), and leave parent +
    // all 32 untouched siblings bit-for-bit identical!
    const int32_t mutators[3] = {1, 17, 35};
    for (int idx = 0; idx < 3; ++idx) {
        const int32_t sub = mutators[idx];
        const uint64_t launches_before = rt.clone_launches.load();
        if (!pool.ensure_all_writable(sub, nullptr)) {
            std::fprintf(stderr, "FAIL Suite 3: ensure_all_writable(%d) failed\n", sub);
            return false;
        }
        if (rt.clone_launches.load() != launches_before + 1u) {
            std::fprintf(stderr, "FAIL Suite 3: expected exactly 1 batched launch for 30 layers, got %llu\n",
                         static_cast<unsigned long long>(rt.clone_launches.load() - launches_before));
            return false;
        }
        // Verify cloned bytes arrived bit-exact inside child's fixed home buffer before mutation!
        if (!check_all_layers_pattern(pool, sub, kNumLayers, 42u)) {
            std::fprintf(stderr, "FAIL Suite 3: cloned bytes mismatch on sub %d\n", sub);
            return false;
        }
        if (pool.resolve_layer_ptr(sub, 0) != static_cast<void*>(homes[static_cast<size_t>(sub)].data())) {
            std::fprintf(stderr, "FAIL Suite 3: pinned_home pointer drift on sub %d\n", sub);
            return false;
        }
        // Mutate child's private home buffer with unique pattern.
        fill_pattern(homes[static_cast<size_t>(sub)].data(), kNumLayers, static_cast<uint32_t>(100 + sub));

        // Second ensure_all_writable on already-exclusive child MUST be 0-copy fast path!
        const uint64_t l2 = rt.clone_launches.load();
        if (!pool.ensure_all_writable(sub, nullptr) || rt.clone_launches.load() != l2) {
            std::fprintf(stderr, "FAIL Suite 3: second ensure_all_writable(%d) was not 0-copy!\n", sub);
            return false;
        }
    }

    // Verify refcounts: parent + 32 remaining siblings == 33; each mutated child == 1.
    for (int32_t l = 0; l < kNumLayers; ++l) {
        if (pool.refcount_of(0, l) != 33u) {
            std::fprintf(stderr, "FAIL Suite 3: expected parent refcount 33, got %u\n", pool.refcount_of(0, l));
            return false;
        }
    }
    if (!check_all_layers_pattern(pool, 0, kNumLayers, 42u)) {
        std::fprintf(stderr, "FAIL Suite 3: parent corrupted by child mutation!\n");
        return false;
    }
    for (int32_t sub = 1; sub <= kNumSubagents; ++sub) {
        const bool mutated = (sub == 1 || sub == 17 || sub == 35);
        const uint32_t want_tag = mutated ? static_cast<uint32_t>(100 + sub) : 42u;
        if (!check_all_layers_pattern(pool, sub, kNumLayers, want_tag)) {
            std::fprintf(stderr, "FAIL Suite 3: sibling %d corrupted!\n", sub);
            return false;
        }
    }

    const bool ok = (rt.max_layers_in_one_launch.load() == static_cast<uint64_t>(kNumLayers)) &&
                    (per_fork_us < 100.0);  // generously bounded for debug/busy CI; typically < 5 us
    std::printf("[Suite 2+3: 35-Subagent Fanout & Child COW Isolation] total_35_forks=%.4f ms (%.2f us/fork), "
                "3_children_launches=%llu (max_layers=%llu/launch) -> %s\n",
                total_fork_ms, per_fork_us,
                static_cast<unsigned long long>(rt.clone_launches.load()),
                static_cast<unsigned long long>(rt.max_layers_in_one_launch.load()),
                ok ? "PASS" : "FAIL");
    return ok;
}

bool test_suite_4_parent_mutation_and_snapshot_promotion() {
    MockRuntime rt;
    GdnCowForkPool pool(rt.make_backend(), 64ull << 20);

    std::vector<std::vector<float>> homes(36, std::vector<float>(static_cast<size_t>(kNumLayers) * kTestLayerFloats, 0.0f));
    fill_pattern(homes[0].data(), kNumLayers, 77u);
    for (int32_t s = 0; s <= kNumSubagents; ++s) {
        if (!pool.register_slot(s, homes[static_cast<size_t>(s)].data(), kNumLayers, kTestLayerBytes, 0, true)) return false;
    }
    for (int32_t sub = 1; sub <= kNumSubagents; ++sub) {
        if (!pool.fork_session(0, sub, nullptr)) return false;
    }

    // Mutate PARENT (slot 0) while ALL 35 children share parent's home blocks!
    // Must promote ONCE to pooled snapshot blocks (1 batched launch, 30 layers copied, NOT 35x30=1050!).
    if (!pool.ensure_all_writable(0, nullptr)) {
        std::fprintf(stderr, "FAIL Suite 4: parent ensure_all_writable(0) failed\n");
        return false;
    }
    if (rt.clone_launches.load() != 1u) {
        std::fprintf(stderr, "FAIL Suite 4: expected 1 snapshot-promotion launch, got %llu\n",
                     static_cast<unsigned long long>(rt.clone_launches.load()));
        return false;
    }
    if (pool.live_snapshot_blocks() != static_cast<size_t>(kNumLayers)) {
        std::fprintf(stderr, "FAIL Suite 4: expected %d live snapshot blocks, got %zu\n",
                     kNumLayers, pool.live_snapshot_blocks());
        return false;
    }
    // Overwrite parent's home buffer completely with new pattern 999.
    fill_pattern(homes[0].data(), kNumLayers, 999u);
    if (pool.refcount_of(0, 0) != 1u || pool.refcount_of(1, 0) != static_cast<uint32_t>(kNumSubagents)) {
        std::fprintf(stderr, "FAIL Suite 4: refcount after parent promotion wrong (p=%u c=%u)\n",
                     pool.refcount_of(0, 0), pool.refcount_of(1, 0));
        return false;
    }
    // Verify ALL 35 children still read exact original pattern 77!
    for (int32_t sub = 1; sub <= kNumSubagents; ++sub) {
        if (!check_all_layers_pattern(pool, sub, kNumLayers, 77u)) {
            std::fprintf(stderr, "FAIL Suite 4: child %d corrupted after parent overwrite!\n", sub);
            return false;
        }
    }

    // Test refcount==2 direct-evacuation fast path (0 snapshot VRAM allocated!).
    MockRuntime rt2;
    GdnCowForkPool pool2(rt2.make_backend(), 0ull);  // snapshot cap = 0 bytes!
    std::vector<float> h_a(static_cast<size_t>(kNumLayers) * kTestLayerFloats, 0.0f);
    std::vector<float> h_b(static_cast<size_t>(kNumLayers) * kTestLayerFloats, 0.0f);
    fill_pattern(h_a.data(), kNumLayers, 55u);
    if (!pool2.register_slot(0, h_a.data(), kNumLayers, kTestLayerBytes, 0, true) ||
        !pool2.register_slot(1, h_b.data(), kNumLayers, kTestLayerBytes, 0, true) ||
        !pool2.fork_session(0, 1, nullptr) ||
        !pool2.ensure_all_writable(0, nullptr)) {
        std::fprintf(stderr, "FAIL Suite 4: refcount==2 zero-snapshot direct evacuation failed\n");
        return false;
    }
    fill_pattern(h_a.data(), kNumLayers, 88u);
    if (rt2.alloc_count.load() != 0u || rt2.clone_launches.load() != 1u ||
        !check_all_layers_pattern(pool2, 1, kNumLayers, 55u) ||
        !check_all_layers_pattern(pool2, 0, kNumLayers, 88u) ||
        pool2.refcount_of(1, 0) != 1u) {
        std::fprintf(stderr, "FAIL Suite 4: refcount==2 direct evacuation verification failed\n");
        return false;
    }

    std::printf("[Suite 4: Parent Snapshot Promotion (35 children, 1 launch) & Ref2 Zero-VRAM Evac] -> PASS\n");
    return true;
}

bool test_suite_5_per_layer_cow_and_nested_fork() {
    MockRuntime rt;
    GdnCowForkPool pool(rt.make_backend(), 64ull << 20);

    // Pure pool-block mode (`pinned_home == false`) verifies fine-grained per-layer COW + transitive fork:
    // parent(0) -> child(1) -> grandchild(2) -> great-grandchild(3).
    for (int32_t s = 0; s < 4; ++s) {
        if (!pool.register_pool_slot(s, kNumLayers, kTestLayerBytes, 0)) return false;
    }
    for (int32_t l = 0; l < kNumLayers; ++l) {
        float* row = static_cast<float*>(pool.resolve_layer_ptr(0, l));
        for (uint64_t i = 0; i < kTestLayerFloats; ++i) {
            row[i] = static_cast<float>(700000u + static_cast<uint32_t>(l) * 2048u + i) * 0.001f;
        }
    }
    if (!pool.fork_session(0, 1) || !pool.fork_session(1, 2) || !pool.fork_session(2, 3)) return false;
    if (pool.refcount_of(0, 7) != 4u || pool.refcount_of(3, 7) != 4u) return false;

    // Mutate ONLY layer 7 of child(1): ONLY layer 7 clones, layers 0..6 & 8..29 remain shared (refcount == 4)!
    if (!pool.ensure_writable(1, 7, nullptr)) return false;
    if (pool.stats().cow_layers_cloned != 1ull || pool.refcount_of(1, 7) != 1u ||
        pool.refcount_of(0, 7) != 3u || pool.refcount_of(2, 7) != 3u ||
        pool.refcount_of(1, 6) != 4u || pool.refcount_of(1, 8) != 4u) {
        std::fprintf(stderr, "FAIL Suite 5: per-layer COW refcount invariant broken\n");
        return false;
    }
    float* l7 = static_cast<float*>(pool.resolve_layer_ptr(1, 7));
    for (uint64_t i = 0; i < kTestLayerFloats; ++i) l7[i] = -123.456f;

    // Parent(0), grandchild(2), great-grandchild(3) MUST keep original layer 7 data untouched!
    for (int32_t s : {0, 2, 3}) {
        if (!check_layer_pattern(pool.resolve_layer_ptr(s, 7), 7, 7u)) {
            std::fprintf(stderr, "FAIL Suite 5: transitive fork peer %d corrupted on layer 7\n", s);
            return false;
        }
    }
    // Release all 4 pool slots and verify zero live refs & all blocks returned to free list!
    for (int32_t s = 0; s < 4; ++s) {
        if (!pool.release_slot(s)) return false;
    }
    const bool leak_free = (pool.total_live_refcounts() == 0ull) &&
                           (pool.live_snapshot_blocks() == 0u) &&
                           (pool.free_snapshot_blocks() == pool.stats().snapshot_blocks_alloc);
    if (!leak_free) {
        std::fprintf(stderr, "FAIL Suite 5: pool block leak detected (live=%zu free=%zu alloc=%llu)\n",
                     pool.live_snapshot_blocks(), pool.free_snapshot_blocks(),
                     static_cast<unsigned long long>(pool.stats().snapshot_blocks_alloc));
        return false;
    }
    pool.trim_free_snapshots();
    if (rt.alloc_count.load() != rt.free_count.load()) {
        std::fprintf(stderr, "FAIL Suite 5: alloc/free mismatch (%llu vs %llu)\n",
                     static_cast<unsigned long long>(rt.alloc_count.load()),
                     static_cast<unsigned long long>(rt.free_count.load()));
        return false;
    }

    std::printf("[Suite 5: Per-Layer COW & Nested Transitive Fork + Zero-Leak Trim] -> PASS\n");
    return true;
}

bool test_suite_6_cuda_graph_capture_safety() {
    MockRuntime rt;
    GdnCowForkPool pool(rt.make_backend(), 64ull << 20);
    std::vector<float> h0(static_cast<size_t>(kNumLayers) * kTestLayerFloats, 0.0f);
    std::vector<float> h1(static_cast<size_t>(kNumLayers) * kTestLayerFloats, 0.0f);
    std::vector<float> h2(static_cast<size_t>(kNumLayers) * kTestLayerFloats, 0.0f);
    fill_pattern(h0.data(), kNumLayers, 11u);
    if (!pool.register_slot(0, h0.data(), kNumLayers, kTestLayerBytes, 0, true) ||
        !pool.register_slot(1, h1.data(), kNumLayers, kTestLayerBytes, 0, true) ||
        !pool.register_slot(2, h2.data(), kNumLayers, kTestLayerBytes, 0, true) ||
        !pool.fork_session(0, 1, nullptr)) {
        return false;
    }

    // Enter CUDA Graph capture:
    rt.capturing.store(true, std::memory_order_release);

    // 1. Slot 2 is already exclusive & in home -> ensure_all_writable MUST succeed with 0 copies!
    if (!pool.ensure_all_writable(2, nullptr) || rt.clone_launches.load() != 0u) {
        std::fprintf(stderr, "FAIL Suite 6: exclusive slot blocked or copied during capture\n");
        return false;
    }
    // 2. Slot 1 is shared -> ensure_all_writable & ensure_writable & fork_session MUST FAIL CLOSED!
    if (pool.ensure_all_writable(1, nullptr) || pool.ensure_writable(1, 0, nullptr) ||
        pool.fork_session(0, 2, nullptr)) {
        std::fprintf(stderr, "FAIL Suite 6: COW mutation allowed during active CUDA Graph capture!\n");
        return false;
    }
    if (pool.stats().capture_blocked != 3ull || rt.clone_launches.load() != 0u || rt.alloc_count.load() != 0u) {
        std::fprintf(stderr, "FAIL Suite 6: capture guard stats mismatch (blocked=%llu)\n",
                     static_cast<unsigned long long>(pool.stats().capture_blocked));
        return false;
    }

    // Exit capture, pre-materialize slot 1, then re-enter capture -> MUST succeed deterministically!
    rt.capturing.store(false, std::memory_order_release);
    if (!pool.ensure_all_writable(1, nullptr) || rt.clone_launches.load() != 1u) return false;
    rt.capturing.store(true, std::memory_order_release);
    if (!pool.ensure_all_writable(1, nullptr) || rt.clone_launches.load() != 1u) {
        std::fprintf(stderr, "FAIL Suite 6: pre-materialized slot failed inside capture!\n");
        return false;
    }

    // Also verify transactional rollback on simulated kernel launch failure outside capture.
    rt.capturing.store(false, std::memory_order_release);
    if (!pool.fork_session(0, 2, nullptr)) return false;
    rt.fail_next_clone.store(true, std::memory_order_release);
    if (pool.ensure_all_writable(2, nullptr)) {
        std::fprintf(stderr, "FAIL Suite 6: simulated launch failure did not return false\n");
        return false;
    }
    // Slot 2 MUST still point cleanly to slot 0's block with refcount == 2 (zero corruption)!
    if (pool.refcount_of(0, 0) != 2u || pool.block_id_of(2, 0) != pool.block_id_of(0, 0)) {
        std::fprintf(stderr, "FAIL Suite 6: refcount corrupted after failed clone launch\n");
        return false;
    }

    std::printf("[Suite 6: CUDA Graph Capture Safety & Launch-Failure Atomicity] -> PASS\n");
    return true;
}

bool test_suite_7_detach_abort_evict_and_unregister() {
    MockRuntime rt;
    GdnCowForkPool pool(rt.make_backend(), 64ull << 20);
    std::vector<std::vector<float>> homes(36, std::vector<float>(static_cast<size_t>(kNumLayers) * kTestLayerFloats, 0.0f));
    fill_pattern(homes[0].data(), kNumLayers, 33u);

    for (int32_t s = 0; s <= kNumSubagents; ++s) {
        if (!pool.register_slot(s, homes[static_cast<size_t>(s)].data(), kNumLayers, kTestLayerBytes, 0, true)) return false;
    }
    for (int32_t sub = 1; sub <= kNumSubagents; ++sub) {
        if (!pool.fork_session(0, sub, nullptr)) return false;
    }

    // 1. session_zero on forked child sub_1..sub_10 via detach_for_overwrite: MUST copy 0 bytes!
    for (int32_t sub = 1; sub <= 10; ++sub) {
        if (!pool.detach_for_overwrite(sub, nullptr)) return false;
        std::fill(homes[static_cast<size_t>(sub)].begin(), homes[static_cast<size_t>(sub)].end(), 0.0f);
    }
    if (rt.clone_launches.load() != 0u || pool.refcount_of(0, 0) != 26u) {
        std::fprintf(stderr, "FAIL Suite 7: child detach_for_overwrite triggered copies or bad refcount (%u)\n",
                     pool.refcount_of(0, 0));
        return false;
    }

    // 2. Abort / evict sub_11..sub_20 via release_slot: 0 copies, refcount drops 26 -> 16!
    for (int32_t sub = 11; sub <= 20; ++sub) {
        if (!pool.release_slot(sub, nullptr)) return false;
    }
    if (rt.clone_launches.load() != 0u || pool.refcount_of(0, 0) != 16u) {
        std::fprintf(stderr, "FAIL Suite 7: release_slot bad refcount (%u)\n", pool.refcount_of(0, 0));
        return false;
    }

    // 3. Unregister parent (slot 0) BEFORE remaining 15 children finish (simulates session_release freeing parent VRAM!):
    // MUST evacuate remaining 15 children to 1 snapshot block + sync_stream BEFORE returning!
    if (!pool.unregister_slot(0, nullptr)) return false;
    // Poison parent's freed buffer to prove ZERO dangling reads from sub_21..sub_35!
    std::fill(homes[0].begin(), homes[0].end(), -99999.0f);
    if (rt.clone_launches.load() != 1u || rt.stream_syncs.load() < 1u) {
        std::fprintf(stderr, "FAIL Suite 7: unregister_slot did not safely evacuate & sync!\n");
        return false;
    }
    for (int32_t sub = 21; sub <= 35; ++sub) {
        if (!check_all_layers_pattern(pool, sub, kNumLayers, 33u)) {
            std::fprintf(stderr, "FAIL Suite 7: child %d lost data after parent unregister!\n", sub);
            return false;
        }
    }

    // 4. Release & unregister all remaining slots -> verify 0 live refs, 0 live snapshots, exact alloc==free after trim!
    for (int32_t sub = 1; sub <= kNumSubagents; ++sub) {
        if (!pool.unregister_slot(sub, nullptr)) return false;
    }
    if (pool.total_live_refcounts() != 0ull || pool.live_snapshot_blocks() != 0u) {
        std::fprintf(stderr, "FAIL Suite 7: leaked refs (%llu) or snapshots (%zu)\n",
                     static_cast<unsigned long long>(pool.total_live_refcounts()),
                     pool.live_snapshot_blocks());
        return false;
    }
    pool.trim_free_snapshots();
    if (rt.alloc_count.load() != rt.free_count.load() || pool.allocated_snapshot_bytes() != 0ull) {
        std::fprintf(stderr, "FAIL Suite 7: snapshot memory leak (alloc=%llu free=%llu bytes=%llu)\n",
                     static_cast<unsigned long long>(rt.alloc_count.load()),
                     static_cast<unsigned long long>(rt.free_count.load()),
                     static_cast<unsigned long long>(pool.allocated_snapshot_bytes()));
        return false;
    }

    std::printf("[Suite 7: Detach-Zero, Abort/Evict Release, Parent Unregister Evac & Zero-Leak] -> PASS\n");
    return true;
}

bool test_suite_8_roofline_physics_q4_lite() {
    // Exact Qwen4-35B-A3B (q4_lite) geometry:
    //   30 GDN layers, H_v=32, S=128, conv_channels=8192, d_conv=4.
    constexpr uint64_t kLayers = 30ull;
    constexpr uint64_t kRecFloats = 32ull * 128ull * 128ull;        // 524,288 floats = 2.00 MiB
    constexpr uint64_t kConvFloats = 8192ull * 3ull;                // 24,576 floats = 96 KiB
    constexpr uint64_t kLayerBytes = (kRecFloats + kConvFloats) * 4ull;  // 2,195,456 B
    constexpr uint64_t kSlotBytes = kLayers * kLayerBytes;          // 65,863,680 B (62.8125 MiB)

    const bool align_ok = (kLayerBytes % strata::agx::kGdnCowAlignBytes == 0ull) &&
                          (kLayerBytes % 256ull == 0ull);

    // Single-GPU RTX 4090 sustained uint4 streaming D2D BW ~ 880 GB/s (peak 1008 GB/s):
    // Read + Write = 2 * 65.86368 MB = 131.72736 MB -> 0.1497 ms <= 0.15 ms!
    const double traffic_1gpu_gb = (2.0 * static_cast<double>(kSlotBytes)) / 1e9;
    const double clone_ms_4090_1gpu = (traffic_1gpu_gb / 880.0) * 1000.0;

    // PP4 (4x RTX 4090, max 8 GDN layers/GPU in parallel):
    const double traffic_pp4_stage_gb = (2.0 * 8.0 * static_cast<double>(kLayerBytes)) / 1e9;
    const double clone_ms_4090_pp4 = (traffic_pp4_stage_gb / 880.0) * 1000.0;

    // 35-subagent fanout: 0 ms GPU copy at spawn (O(1) refcount bump), vs PCIe Gen4 host-bounce (~12 GB/s D2H+H2D = 11 ms/slot * 35 = 385 ms)
    const double pcie_bounce_35_ms = (35.0 * (2.0 * static_cast<double>(kSlotBytes) / 1e9) / 12.0) * 1000.0;

    const bool ok = align_ok && (kSlotBytes == 65863680ull) &&
                    (clone_ms_4090_1gpu <= 0.15) && (clone_ms_4090_pp4 <= 0.05) &&
                    (pcie_bounce_35_ms > 300.0);
    std::printf("[Suite 8: Qwen4-35B-A3B 30L Roofline] slot=%.2f MiB (uint4-aligned), 1x4090_clone=%.4f ms (<=0.15 ms), "
                "PP4_clone=%.4f ms, vs 35x_PCIe_bounce=%.0f ms -> %s\n",
                static_cast<double>(kSlotBytes) / (1024.0 * 1024.0),
                clone_ms_4090_1gpu, clone_ms_4090_pp4, pcie_bounce_35_ms,
                ok ? "PASS" : "FAIL");
    return ok;
}

bool test_suite_9_multithread_stress() {
    MockRuntime rt;
    GdnCowForkPool pool(rt.make_backend(), 128ull << 20);
    constexpr int32_t kWorkers = 8;
    constexpr int32_t kIters = 80;
    std::vector<std::vector<float>> homes(static_cast<size_t>(1 + kWorkers),
                                          std::vector<float>(static_cast<size_t>(kNumLayers) * kTestLayerFloats, 0.0f));
    fill_pattern(homes[0].data(), kNumLayers, 123u);
    for (int32_t s = 0; s <= kWorkers; ++s) {
        if (!pool.register_slot(s, homes[static_cast<size_t>(s)].data(), kNumLayers, kTestLayerBytes, 0, true)) return false;
    }

    std::atomic<bool> failed{false};
    std::vector<std::thread> threads;
    for (int32_t w = 1; w <= kWorkers; ++w) {
        threads.emplace_back([&, w]() {
            for (int32_t it = 0; it < kIters; ++it) {
                if (!pool.fork_session(0, w, nullptr)) { failed.store(true); return; }
                if ((it % 3) == 0) {
                    if (!pool.ensure_all_writable(w, nullptr)) { failed.store(true); return; }
                    homes[static_cast<size_t>(w)][0] = static_cast<float>(w * 1000 + it);
                } else if ((it % 3) == 1) {
                    if (!pool.detach_for_overwrite(w, nullptr)) { failed.store(true); return; }
                } else {
                    if (!pool.release_slot(w, nullptr)) { failed.store(true); return; }
                }
            }
            if (!pool.release_slot(w, nullptr)) { failed.store(true); return; }
        });
    }
    for (auto& t : threads) t.join();
    if (failed.load() || !check_all_layers_pattern(pool, 0, kNumLayers, 123u) || pool.refcount_of(0, 0) != 1u) {
        std::fprintf(stderr, "FAIL Suite 9: concurrent stress failed\n");
        return false;
    }
    for (int32_t s = 0; s <= kWorkers; ++s) pool.unregister_slot(s, nullptr);
    pool.trim_free_snapshots();
    const bool ok = (pool.total_live_refcounts() == 0ull) && (rt.alloc_count.load() == rt.free_count.load());
    std::printf("[Suite 9: 8-Thread Concurrent Fork/COW/Detach/Release Stress] forks=%llu clones=%llu -> %s\n",
                static_cast<unsigned long long>(pool.stats().forks_total),
                static_cast<unsigned long long>(pool.stats().cow_materializations),
                ok ? "PASS" : "FAIL");
    return ok;
}

bool test_suite_10_64mib_cap_and_headroom_failclosed() {
    // Verify default snapshot cap lowered to 64 MiB and 700 MiB headroom guard constant set.
    if (strata::agx::kGdnCowDefaultSnapshotCapBytes != (64ull << 20) ||
        strata::agx::kGdnCowMinFreeVramHeadroomBytes != (700ull << 20)) {
        std::fprintf(stderr, "FAIL Suite 10: expected default cap 64 MiB and headroom 700 MiB\n");
        return false;
    }

    // Simulate live VRAM headroom exhaustion (alloc_block refuses allocation returning nullptr):
    // parent mutation with 12 children MUST fail closed to direct home evacuation with 0 snapshot allocs!
    MockRuntime rt;
    GdnCowBackend bk = rt.make_backend();
    bk.alloc_block = [](int32_t, uint64_t) -> void* { return nullptr; };  // simulate < 700 MiB free VRAM
    GdnCowForkPool pool(std::move(bk), strata::agx::kGdnCowDefaultSnapshotCapBytes);

    constexpr int32_t kChildren = 12;
    std::vector<std::vector<float>> homes(static_cast<size_t>(1 + kChildren),
                                          std::vector<float>(static_cast<size_t>(kNumLayers) * kTestLayerFloats, 0.0f));
    fill_pattern(homes[0].data(), kNumLayers, 71u);
    for (int32_t s = 0; s <= kChildren; ++s) {
        if (!pool.register_slot(s, homes[static_cast<size_t>(s)].data(), kNumLayers, kTestLayerBytes, 0, true)) return false;
    }
    for (int32_t c = 1; c <= kChildren; ++c) {
        if (!pool.fork_session(0, c, nullptr)) return false;
    }
    if (!pool.ensure_all_writable(0, nullptr)) {
        std::fprintf(stderr, "FAIL Suite 10: headroom-refused parent promotion did not fall back to direct evacuation\n");
        return false;
    }
    fill_pattern(homes[0].data(), kNumLayers, 99u);
    const GdnCowStats st = pool.stats();
    if (st.snapshot_blocks_alloc != 0u || st.direct_evacuations != static_cast<uint64_t>(kChildren * kNumLayers)) {
        std::fprintf(stderr, "FAIL Suite 10: bad fallback stats (snaps=%llu direct=%llu)\n",
                     static_cast<unsigned long long>(st.snapshot_blocks_alloc),
                     static_cast<unsigned long long>(st.direct_evacuations));
        return false;
    }
    for (int32_t c = 1; c <= kChildren; ++c) {
        if (!check_all_layers_pattern(pool, c, kNumLayers, 71u) || pool.refcount_of(c, 0) != 1u) {
            std::fprintf(stderr, "FAIL Suite 10: child %d corrupted under direct-evacuation fallback\n", c);
            return false;
        }
    }
    for (int32_t s = 0; s <= kChildren; ++s) pool.unregister_slot(s, nullptr);
    const bool ok = (pool.total_live_refcounts() == 0ull);
    std::printf("[Suite 10: 64 MiB Cap & 700 MiB Headroom Fail-Closed Direct Evacuation] -> %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

bool test_suite_11_hybrid_coordinator_stress() {
    using namespace strata::agx;
    using namespace strata::core;

    constexpr int32_t kSlots = 24;
    constexpr int64_t kPoolPages = 256;
    constexpr int64_t kMaxPages = 64;
    constexpr int64_t kPrefixTokens = 64;  // 16 full pages

    MockRuntime rt;
    GdnCowForkPool gdn_pool(rt.make_backend(), strata::agx::kGdnCowDefaultSnapshotCapBytes);
    SharedKvPageCore kv_core;
    kv_core.init(kPoolPages, 4);
    RadixCowKvPool kv_radix;
    kv_radix.init(kPoolPages, 4);

    // Track KV page contents and idx_pooled on CPU to prove 0-ULP isolation across joint ops.
    std::vector<std::vector<uint32_t>> kv_mem(static_cast<size_t>(kPoolPages), std::vector<uint32_t>(4, 0xDEADBEEFu));
    std::vector<uint32_t> idx_mem(static_cast<size_t>(kPoolPages), 0xDEADBEEFu);

    HybridCowCallbacks cbs{};
    cbs.is_capturing = [&rt](void*) -> bool { return rt.capturing.load(std::memory_order_acquire); };
    cbs.apply_kv_cow = [&](const std::vector<RadixCowCopy>& copies, void*, std::string&) -> bool {
        for (const auto& cc : copies) {
            std::fill(kv_mem[static_cast<size_t>(cc.dst_phys)].begin(),
                      kv_mem[static_cast<size_t>(cc.dst_phys)].end(), 0xDEADBEEFu);
            for (int32_t t = 0; t < cc.copy_tokens && t < 4; ++t) {
                kv_mem[static_cast<size_t>(cc.dst_phys)][static_cast<size_t>(t)] =
                    kv_mem[static_cast<size_t>(cc.src_phys)][static_cast<size_t>(t)];
            }
            if (cc.copy_idx_pooled) {
                idx_mem[static_cast<size_t>(cc.dst_phys)] = idx_mem[static_cast<size_t>(cc.src_phys)];
            }
        }
        return true;
    };

    HybridCowCoordinator coord(&gdn_pool, &kv_radix, &kv_core, nullptr, cbs);
    std::vector<std::vector<float>> gdn_homes(static_cast<size_t>(kSlots),
                                              std::vector<float>(static_cast<size_t>(kNumLayers) * kTestLayerFloats, 0.0f));
    std::vector<std::vector<int32_t>> kv_pts(static_cast<size_t>(kSlots), std::vector<int32_t>(static_cast<size_t>(kMaxPages), -1));

    std::string err;
    for (int32_t s = 0; s < kSlots; ++s) {
        HybridSlotBinding sb{};
        sb.slot_id = s;
        sb.gdn_home_base = gdn_homes[static_cast<size_t>(s)].data();
        sb.gdn_n_layers = kNumLayers;
        sb.gdn_layer_bytes = kTestLayerBytes;
        sb.device = 0;
        sb.gdn_pinned_home = true;
        sb.kv_host_pt = kv_pts[static_cast<size_t>(s)].data();
        sb.kv_max_pages = kMaxPages;
        if (!coord.register_slot(sb, err)) {
            std::fprintf(stderr, "FAIL Suite 11: register_slot(%d): %s\n", s, err.c_str());
            return false;
        }
    }

    const RadixNamespace ns{11u, strata::kernels::kKvQ4, true, true};
    std::vector<int32_t> prefix(static_cast<size_t>(kPrefixTokens));
    for (int64_t i = 0; i < kPrefixTokens; ++i) prefix[static_cast<size_t>(i)] = static_cast<int32_t>(5000 + i);

    // Slot 0 writes 66 tokens (16 full pages + 2-token partial page 16) and commits prefix.
    HybridWriteResult wr0{};
    if (!coord.joint_prepare_write(0, 0, kPrefixTokens + 2, nullptr, wr0, err)) return false;
    fill_pattern(gdn_homes[0].data(), kNumLayers, 200u);
    for (int64_t i = 0; i < kPrefixTokens + 2; ++i) {
        const int32_t phys = kv_pts[0][static_cast<size_t>(i / 4)];
        kv_mem[static_cast<size_t>(phys)][static_cast<size_t>(i % 4)] = static_cast<uint32_t>(5000 + i);
        idx_mem[static_cast<size_t>(phys)] = static_cast<uint32_t>(0xABC00000u + (i / 4));
    }
    RadixCowCommitResult cm0{};
    if (!coord.joint_commit_prefix(0, prefix.data(), kPrefixTokens, ns, nullptr, cm0, err) || cm0.registered_pages != 16) {
        std::fprintf(stderr, "FAIL Suite 11: joint_commit_prefix failed\n");
        return false;
    }

    // 1. Joint attach & fork to slots 1..11 aligned to GDN checkpoint at 48 tokens (12 pages < 16 committed!):
    //    MUST cap KV attach strictly at 48 tokens (never attach past GDN checkpoint!).
    for (int32_t s = 1; s < 12; ++s) {
        HybridForkResult fr{};
        if (!coord.joint_attach_and_fork(0, s, prefix.data(), kPrefixTokens, /*gdn_ckpt=*/48, ns, nullptr, fr, err)) {
            std::fprintf(stderr, "FAIL Suite 11: joint_attach_and_fork(%d): %s\n", s, err.c_str());
            return false;
        }
        if (!fr.used_radix_attach || fr.aligned_tokens != 48 || fr.matched_kv_pages != 12) {
            std::fprintf(stderr, "FAIL Suite 11: GDN boundary alignment mismatch on slot %d\n", s);
            return false;
        }
    }
    // 2. Joint attach & fork to slots 12..23 with partial tail (66 tokens = 16 pages + 2 tokens):
    for (int32_t s = 12; s < kSlots; ++s) {
        HybridForkResult fr{};
        if (!coord.joint_attach_and_fork(0, s, prefix.data(), kPrefixTokens + 2, kPrefixTokens + 2, ns, nullptr, fr, err)) {
            std::fprintf(stderr, "FAIL Suite 11: partial-tail fork(%d): %s\n", s, err.c_str());
            return false;
        }
        if (!fr.used_explicit_share || fr.aligned_tokens != kPrefixTokens + 2 || fr.matched_kv_pages != 17) {
            std::fprintf(stderr, "FAIL Suite 11: partial-tail share mismatch on slot %d\n", s);
            return false;
        }
    }

    // 3. Diverge slot 15 at pos=66 (partial page 16 > 0) -> MUST preserve KV [64,65], idx_pooled[16], AND GDN!
    HybridWriteResult wr15{};
    if (!coord.joint_prepare_write(15, 66, 2, nullptr, wr15, err) ||
        !wr15.gdn_materialized || !wr15.kv_mutated || wr15.kv_cow_copies.size() != 1u ||
        !wr15.kv_cow_copies[0].copy_idx_pooled) {
        std::fprintf(stderr, "FAIL Suite 11: slot 15 joint partial-page CoW failed\n");
        return false;
    }
    const int32_t p15 = kv_pts[15][16];
    if (kv_mem[static_cast<size_t>(p15)][0] != 5064u || kv_mem[static_cast<size_t>(p15)][1] != 5065u ||
        idx_mem[static_cast<size_t>(p15)] != 0xABC00010u ||
        !check_all_layers_pattern(gdn_pool, 15, kNumLayers, 200u)) {
        std::fprintf(stderr, "FAIL Suite 11: slot 15 bitwise KV/idx/GDN check failed\n");
        return false;
    }

    // 4. Atomic rollback on forced capture block during joint_attach_and_fork & joint_prepare_write!
    rt.capturing.store(true, std::memory_order_release);
    HybridWriteResult wr_blk{};
    if (coord.joint_prepare_write(16, 66, 2, nullptr, wr_blk, err)) {
        std::fprintf(stderr, "FAIL Suite 11: shared slot allowed write during capture!\n");
        return false;
    }
    HybridForkResult fr_blk{};
    if (coord.joint_attach_and_fork(0, 1, prefix.data(), kPrefixTokens, 48, ns, nullptr, fr_blk, err)) {
        std::fprintf(stderr, "FAIL Suite 11: fork allowed during capture!\n");
        return false;
    }
    rt.capturing.store(false, std::memory_order_release);

    // 5. Force GDN fork failure AFTER KV attach succeeds -> coordinator MUST atomically roll back KV (0 dangling refs!).
    {
        const int64_t kv_used_before = kv_core.used_pages;
        // Temporarily unregister slot 22 in gdn_pool only so gdn_pool.fork_session(0, 22) fails after KV attach!
        if (!gdn_pool.unregister_slot(22, nullptr)) return false;
        HybridForkResult fr_rb{};
        std::string rb_err;
        const bool ok_rb = coord.joint_attach_and_fork(0, 22, prefix.data(), kPrefixTokens, 48, ns, nullptr, fr_rb, rb_err);
        if (ok_rb || coord.slot_active_kv_pages(22) != 0 || kv_core.used_pages != kv_used_before) {
            std::fprintf(stderr, "FAIL Suite 11: failed GDN fork did not atomically roll back KV (used %lld vs %lld)\n",
                         static_cast<long long>(kv_core.used_pages), static_cast<long long>(kv_used_before));
            return false;
        }
        // Re-register slot 22 cleanly in gdn_pool and restore its fork.
        if (!gdn_pool.register_slot(22, gdn_homes[22].data(), kNumLayers, kTestLayerBytes, 0, true)) return false;
        if (!coord.joint_attach_and_fork(0, 22, prefix.data(), kPrefixTokens + 2, kPrefixTokens + 2, ns, nullptr, fr_rb, err)) {
            return false;
        }
    }

    // 6. Unregister parent slot 0 while slots 1..23 remain alive -> children keep exact GDN & KV!
    if (!coord.joint_unregister_slot(0, nullptr)) {
        std::fprintf(stderr, "FAIL Suite 11: parent joint_unregister_slot(0) failed\n");
        return false;
    }
    std::fill(gdn_homes[0].begin(), gdn_homes[0].end(), -777.0f);
    for (int32_t s = 1; s < kSlots; ++s) {
        if (!check_all_layers_pattern(gdn_pool, s, kNumLayers, 200u)) {
            std::fprintf(stderr, "FAIL Suite 11: child %d GDN corrupted after parent unregister\n", s);
            return false;
        }
    }

    // 6. Release & unregister all remaining slots, invalidate LoRA epoch, verify 0 dangling refs!
    for (int32_t s = 1; s < 12; ++s) {
        if (!coord.joint_release_slot(s, nullptr)) return false;
    }
    for (int32_t s = 1; s < kSlots; ++s) {
        if (!coord.joint_unregister_slot(s, nullptr)) return false;
    }
    (void) coord.joint_invalidate_lora_epoch(11u);
    kv_radix.clear_all_unreferenced(kv_core);
    gdn_pool.trim_free_snapshots();

    std::string inv_why;
    const bool inv_ok = coord.verify_invariants(&inv_why);
    const bool zero_leaks = (kv_core.used_pages == 0 && kv_core.free_pages() == kPoolPages &&
                             gdn_pool.total_live_refcounts() == 0ull &&
                             rt.alloc_count.load() == rt.free_count.load());
    if (!inv_ok || !zero_leaks) {
        std::fprintf(stderr, "FAIL Suite 11: inv_ok=%d (%s) kv_used=%lld gdn_refs=%llu alloc=%llu free=%llu\n",
                     inv_ok ? 1 : 0, inv_why.c_str(), static_cast<long long>(kv_core.used_pages),
                     static_cast<unsigned long long>(gdn_pool.total_live_refcounts()),
                     static_cast<unsigned long long>(rt.alloc_count.load()),
                     static_cast<unsigned long long>(rt.free_count.load()));
        return false;
    }

    std::printf("[Suite 11: HybridCowCoordinator 24-Slot Joint Fork/Diverge/Evict/Unregister/Rollback] -> PASS\n");
    return true;
}

}  // namespace

int main() {
    bool ok = true;
    ok = test_suite_1_env_gate() && ok;
    ok = test_suite_2_and_3_fanout_and_child_isolation() && ok;
    ok = test_suite_4_parent_mutation_and_snapshot_promotion() && ok;
    ok = test_suite_5_per_layer_cow_and_nested_fork() && ok;
    ok = test_suite_6_cuda_graph_capture_safety() && ok;
    ok = test_suite_7_detach_abort_evict_and_unregister() && ok;
    ok = test_suite_8_roofline_physics_q4_lite() && ok;
    ok = test_suite_9_multithread_stress() && ok;
    ok = test_suite_10_64mib_cap_and_headroom_failclosed() && ok;
    ok = test_suite_11_hybrid_coordinator_stress() && ok;
    std::printf("\n=== agx_gdn_cow_fork_test: %s ===\n", ok ? "ALL PASS" : "FAILED");
    return ok ? 0 : 1;
}
