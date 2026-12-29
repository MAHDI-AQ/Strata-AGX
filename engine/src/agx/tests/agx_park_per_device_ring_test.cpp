// src/agx/tests/agx_park_per_device_ring_test.cpp - Hostile CPU mock-ops + live CUDA GPU tests
// for STRATA_PARK_PER_DEVICE_RING=1 (per-device async park & checkpoint VRAM ring).
//
// Verifies:
//   1. Per-device budget & floor parsing (default floor "600,1200,600,600", repeat-last, custom specs).
//   2. Eviction-before-alloc/copy & strict free-VRAM floor enforcement (never dips below floor!).
//   3. 4-device concurrent thread stress: independent per-device locks, 0 bounce churn (bounce_allocs==1),
//      monotonic (tag, slot_gen_id) ABA safety, coalesced <= 4 MiB D2H runs, bounded KV reset.
//   4. Live CUDA GPU (single GPU, <= 160 MiB peak VRAM): producer-stream event fence -> fused uint4
//      D2D pack -> non-blocking ring-hit restore (memcmp == 0 WITHOUT joining D2H!) -> concurrent
//      ping-pong D2H landing (memcmp == 0) -> GDN ckpt save/restore -> bounded GPU KV zero with
//      trailing canary -> explicit Anti-Xid teardown (0 CUDA calls in static destructors).

#include "strata/agx/env.hpp"
#include "strata/agx/park_per_device_ring.hpp"
#include "strata/agx/vision_serve_accel.hpp"

#ifndef STRATA_PARK_RING_CPU_STANDALONE
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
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

#ifndef STRATA_PARK_RING_CPU_STANDALONE
#define CUDA_CHECK(expr)                                                                            \
    do {                                                                                            \
        const cudaError_t _e = (expr);                                                              \
        if (_e != cudaSuccess) {                                                                    \
            std::fprintf(stderr, "FAIL CUDA [%s:%d]: %s -> %s\n", __FILE__, __LINE__, #expr,        \
                         cudaGetErrorString(_e));                                                   \
            ++g_failures;                                                                           \
            return;                                                                                 \
        }                                                                                           \
    } while (0)
#endif

void set_env_var(const char* name, const char* val) {
#if defined(_WIN32)
    _putenv_s(name, val ? val : "");
#else
    if (val && val[0] != '\0') setenv(name, val, 1);
    else unsetenv(name);
#endif
}

struct MockDeviceMem {
    std::mutex mu;
    size_t total_bytes = 0;
    size_t free_bytes = 0;
    size_t min_free_observed = 0;
    std::unordered_map<void*, size_t> allocs;
};

struct MockCluster {
    std::array<MockDeviceMem, 4> devs;

    void init(const std::array<size_t, 4>& free_mib) {
        for (size_t d = 0; d < 4; ++d) {
            std::lock_guard<std::mutex> lk(devs[d].mu);
            devs[d].total_bytes = size_t{24576} << 20;
            devs[d].free_bytes = free_mib[d] << 20;
            devs[d].min_free_observed = devs[d].free_bytes;
            devs[d].allocs.clear();
        }
    }

    strata::agx::ParkRingMockOps make_ops() {
        strata::agx::ParkRingMockOps ops{};
        ops.mem_info = [this](int dev, size_t& free_b, size_t& total_b) -> bool {
            if (dev < 0 || dev >= 4) return false;
            std::lock_guard<std::mutex> lk(devs[static_cast<size_t>(dev)].mu);
            free_b = devs[static_cast<size_t>(dev)].free_bytes;
            total_b = devs[static_cast<size_t>(dev)].total_bytes;
            return true;
        };
        ops.alloc_vram = [this](int dev, size_t bytes) -> void* {
            if (dev < 0 || dev >= 4) return nullptr;
            auto& dm = devs[static_cast<size_t>(dev)];
            std::lock_guard<std::mutex> lk(dm.mu);
            if (dm.free_bytes < bytes) return nullptr;
            void* p = std::malloc(bytes);
            if (p == nullptr) return nullptr;
            dm.free_bytes -= bytes;
            if (dm.free_bytes < dm.min_free_observed) dm.min_free_observed = dm.free_bytes;
            dm.allocs[p] = bytes;
            return p;
        };
        ops.free_vram = [this](int dev, void* ptr) {
            if (dev < 0 || dev >= 4 || ptr == nullptr) return;
            auto& dm = devs[static_cast<size_t>(dev)];
            std::lock_guard<std::mutex> lk(dm.mu);
            auto it = dm.allocs.find(ptr);
            if (it != dm.allocs.end()) {
                dm.free_bytes += it->second;
                dm.allocs.erase(it);
            }
            std::free(ptr);
        };
        ops.copy_d2d = [](int, void* dst, const void* src, size_t n) {
            if (n > 0) std::memcpy(dst, src, n);
        };
        ops.copy_d2h = [](int, void* host_dst, const void* dev_src, size_t n) {
            if (n > 0) std::memcpy(host_dst, dev_src, n);
        };
        return ops;
    }
};

// =================================================================================================
// Suite 1: Default=0 Invariant & Per-Device Budget/Floor Parsing
// =================================================================================================
void test_budget_floor_parsing_and_default_off() {
    set_env_var("STRATA_PARK_PER_DEVICE_RING", nullptr);
    set_env_var("STRATA_PARK_RING_MIB_BY_DEV", nullptr);
    set_env_var("STRATA_PARK_RING_FLOOR_MIB_BY_DEV", nullptr);
    strata::agx::reset_env_for_tests();

    EXPECT_TRUE(!strata::agx::env().park_per_device_ring);
    EXPECT_EQ(strata::agx::park_ring_budget_bytes_for_dev_agx(0), 256ULL << 20);
    EXPECT_EQ(strata::agx::park_ring_budget_bytes_for_dev_agx(3), 256ULL << 20);
    // Default per-device free VRAM floors: 600, 1200 (protected device 1), 600, 600 MiB.
    EXPECT_EQ(strata::agx::park_ring_floor_bytes_for_dev_agx(0), 600ULL << 20);
    EXPECT_EQ(strata::agx::park_ring_floor_bytes_for_dev_agx(1), 1200ULL << 20);
    EXPECT_EQ(strata::agx::park_ring_floor_bytes_for_dev_agx(2), 600ULL << 20);
    EXPECT_EQ(strata::agx::park_ring_floor_bytes_for_dev_agx(3), 600ULL << 20);
    EXPECT_EQ(strata::agx::park_ring_floor_bytes_for_dev_agx(5), 600ULL << 20);  // repeat-last

    // When disabled (default=0), begin/save/restore are clean no-ops.
    EXPECT_TRUE(!strata::agx::park_ring_kv_begin_agx(0, 1024));
    uint64_t tag = 77;
    std::string err;
    uint8_t dummy[64]{};
    EXPECT_TRUE(!strata::agx::park_ring_ckpt_save_gdn_agx(0, dummy, dummy, sizeof(dummy), tag, err));
    EXPECT_EQ(tag, 0ULL);

    // Custom per-device budgets and floors.
    set_env_var("STRATA_PARK_RING_MIB_BY_DEV", "512,256,128,384");
    set_env_var("STRATA_PARK_RING_FLOOR_MIB_BY_DEV", "500,1400,650");
    strata::agx::reset_env_for_tests();
    EXPECT_EQ(strata::agx::park_ring_budget_bytes_for_dev_agx(0), 512ULL << 20);
    EXPECT_EQ(strata::agx::park_ring_budget_bytes_for_dev_agx(1), 256ULL << 20);
    EXPECT_EQ(strata::agx::park_ring_budget_bytes_for_dev_agx(2), 128ULL << 20);
    EXPECT_EQ(strata::agx::park_ring_budget_bytes_for_dev_agx(3), 384ULL << 20);
    EXPECT_EQ(strata::agx::park_ring_floor_bytes_for_dev_agx(0), 500ULL << 20);
    EXPECT_EQ(strata::agx::park_ring_floor_bytes_for_dev_agx(1), 1400ULL << 20);
    EXPECT_EQ(strata::agx::park_ring_floor_bytes_for_dev_agx(2), 650ULL << 20);
    EXPECT_EQ(strata::agx::park_ring_floor_bytes_for_dev_agx(3), 650ULL << 20);  // repeat-last

    set_env_var("STRATA_PARK_RING_MIB_BY_DEV", nullptr);
    set_env_var("STRATA_PARK_RING_FLOOR_MIB_BY_DEV", nullptr);
    strata::agx::reset_env_for_tests();
    std::printf("  [OK] Suite 1: Per-device budget/floor parsing & default=0 invariant\n");
}

// =================================================================================================
// Suite 2: Eviction-Before-Alloc/Copy & Per-Device Floor Enforcement
// =================================================================================================
void test_eviction_before_alloc_and_floor_guard() {
    set_env_var("STRATA_PARK_PER_DEVICE_RING", "1");
    set_env_var("STRATA_PARK_RING_MIB_BY_DEV", "256,256,256,256");
    set_env_var("STRATA_PARK_RING_FLOOR_MIB_BY_DEV", "600,1200,600,600");
    strata::agx::reset_env_for_tests();

    MockCluster cluster;
    // Device 1 has 1,350 MiB free (floor 1,200 MiB -> only 150 MiB usable headroom!).
    // Device 2 has 900 MiB free (floor 600 MiB -> 300 MiB usable, well above 600 MiB!).
    cluster.init({2000, 1350, 900, 2000});
    strata::agx::park_ring_set_mock_ops_for_tests_agx(cluster.make_ops());

    constexpr size_t kChunk = size_t{64} << 20;  // 64 MiB
    std::vector<uint8_t> src1(kChunk, 0x11), src2(kChunk, 0x22), src3(kChunk, 0x33);
    std::vector<uint8_t> dst1(kChunk, 0), dst2(kChunk, 0), dst3(kChunk, 0);
    uint64_t t1 = 0, t2 = 0, t3 = 0;
    std::string err;

    // 2 x 64 MiB = 128 MiB fits inside 150 MiB headroom on dev 1 -> free stays >= 1,222 MiB!
    EXPECT_TRUE(strata::agx::park_ring_ckpt_save_gdn_agx(1, dst1.data(), src1.data(), kChunk, t1, err));
    EXPECT_TRUE(t1 != 0);
    EXPECT_TRUE(strata::agx::park_ring_ckpt_save_gdn_agx(1, dst2.data(), src2.data(), kChunk, t2, err));
    EXPECT_TRUE(t2 != 0 && t2 != t1);

    // Join so victims are unpinned/not D2H-busy, then save a 3rd 64 MiB slot:
    // MUST evict t1 BEFORE allocating/copying so free VRAM NEVER dips below 1,200 MiB!
    EXPECT_TRUE(strata::agx::park_ring_ckpt_join_agx(nullptr));
    EXPECT_TRUE(strata::agx::park_ring_ckpt_save_gdn_agx(1, dst3.data(), src3.data(), kChunk, t3, err));
    EXPECT_TRUE(t3 != 0 && t3 != t1 && t3 != t2);
    EXPECT_TRUE(strata::agx::park_ring_ckpt_join_agx(nullptr));

    EXPECT_TRUE(cluster.devs[1].min_free_observed >= (size_t{1200} << 20));
    const auto st1 = strata::agx::park_ring_stats_for_dev_agx(1);
    EXPECT_TRUE(st1.evictions >= 1);
    EXPECT_EQ(st1.bounce_allocs, 1ULL);

    // Evicted tag t1 MUST return ring miss (0) — monotonic (tag, slot_gen_id) prevents ABA!
    std::vector<uint8_t> restore_buf(kChunk, 0);
    EXPECT_EQ(strata::agx::park_ring_ckpt_restore_gdn_agx(1, t1, restore_buf.data(), kChunk, err), 0);
    // Live tag t3 MUST return ring hit (1) with exact payload!
    EXPECT_EQ(strata::agx::park_ring_ckpt_restore_gdn_agx(1, t3, restore_buf.data(), kChunk, err), 1);
    EXPECT_EQ(std::memcmp(restore_buf.data(), src3.data(), kChunk), 0);
    // Landed host copies all match!
    EXPECT_EQ(std::memcmp(dst1.data(), src1.data(), kChunk), 0);
    EXPECT_EQ(std::memcmp(dst2.data(), src2.data(), kChunk), 0);
    EXPECT_EQ(std::memcmp(dst3.data(), src3.data(), kChunk), 0);

    // Oversized 160 MiB request on dev 1 (> 150 MiB available above 1,200 MiB floor) MUST decline cleanly!
    constexpr size_t kTooBig = size_t{160} << 20;
    std::vector<uint8_t> big_src(kTooBig, 0x44), big_dst(kTooBig, 0);
    uint64_t t_big = 99;
    EXPECT_TRUE(!strata::agx::park_ring_ckpt_save_gdn_agx(1, big_dst.data(), big_src.data(), kTooBig, t_big, err));
    EXPECT_EQ(t_big, 0ULL);
    EXPECT_TRUE(cluster.devs[1].min_free_observed >= (size_t{1200} << 20));
    EXPECT_TRUE(strata::agx::park_ring_stats_for_dev_agx(1).floor_skips >= 1);

    // Meanwhile dev 2 (900 MiB free, 600 MiB floor) cleanly accepts 160 MiB (unlike upstream 1,536 MiB lockout)!
    EXPECT_TRUE(strata::agx::park_ring_ckpt_save_gdn_agx(2, big_dst.data(), big_src.data(), kTooBig, t_big, err));
    EXPECT_TRUE(t_big != 0);
    EXPECT_TRUE(strata::agx::park_ring_ckpt_join_agx(nullptr));
    EXPECT_TRUE(cluster.devs[2].min_free_observed >= (size_t{600} << 20));

    (void) strata::agx::park_per_device_ring_release_all_agx();
    strata::agx::park_ring_set_mock_ops_for_tests_agx({});
    EXPECT_EQ(cluster.devs[1].allocs.size(), 0u);
    EXPECT_EQ(cluster.devs[2].allocs.size(), 0u);
    std::printf("  [OK] Suite 2: Eviction-before-alloc, per-device VRAM floor guard & ABA-safe tags\n");
}

// =================================================================================================
// Suite 3: 4-Device Concurrent Thread Stress, Coalescing & Bounded KV Zero
// =================================================================================================
void test_four_device_concurrency_coalesce_and_bounded_zero() {
    set_env_var("STRATA_PARK_PER_DEVICE_RING", "1");
    set_env_var("STRATA_PARK_RING_MIB_BY_DEV", "64,64,64,64");
    set_env_var("STRATA_PARK_RING_FLOOR_MIB_BY_DEV", "600,1200,600,600");
    strata::agx::reset_env_for_tests();

    // 1. Coalescing check: adjacent spans merge up to 4 MiB; gaps start a new run; > 4 MiB splits.
    {
        std::vector<uint8_t> h0(3u << 20), h1(2u << 20), h2(1u << 20);
        std::vector<strata::agx::ParkD2hSpan> spans = {
            {h0.data(), 0u, 3u << 20},
            {h1.data(), 3u << 20, 2u << 20},        // contiguous -> 1 MiB merges into run 0 (4 MiB), 1 MiB into run 1
            {h2.data(), (6u << 20) + 256u, 1u << 20} // non-contiguous gap -> run 2
        };
        const auto runs = strata::agx::park_ring_coalesce_d2h_runs_agx(spans, strata::agx::kParkRingPieceBytes);
        EXPECT_EQ(runs.size(), 3u);
        EXPECT_EQ(runs[0].total_bytes, 4u << 20);
        EXPECT_EQ(runs[0].pieces.size(), 2u);
        EXPECT_EQ(runs[1].src_offset, 4u << 20);
        EXPECT_EQ(runs[1].total_bytes, 1u << 20);
        EXPECT_EQ(runs[2].src_offset, (6u << 20) + 256u);
        EXPECT_EQ(runs[2].total_bytes, 1u << 20);
    }

    // 2. Bounded KV zero check: only [0, written_pos) zeroed; trailing guard canary untouched!
    {
        constexpr int64_t kMaxCells = 1024;
        constexpr int64_t kWritten = 193;
        constexpr size_t kBytesPerCell = 64;
        std::vector<uint8_t> buf(static_cast<size_t>(kMaxCells) * kBytesPerCell, 0xA5);
        MockCluster mc;
        mc.init({2000, 2000, 2000, 2000});
        strata::agx::park_ring_set_mock_ops_for_tests_agx(mc.make_ops());
        EXPECT_TRUE(strata::agx::park_ring_bounded_kv_zero_agx(0, buf.data(), kWritten, kMaxCells, kBytesPerCell, nullptr));
        for (size_t i = 0; i < static_cast<size_t>(kWritten) * kBytesPerCell; ++i) EXPECT_EQ(buf[i], 0u);
        for (size_t i = static_cast<size_t>(kWritten) * kBytesPerCell; i < buf.size(); ++i) EXPECT_EQ(buf[i], 0xA5u);
    }

    // 3. 4-device parallel thread stress: 32 cycles/device with simultaneous KV + ckpt parks!
    MockCluster cluster;
    cluster.init({4000, 4000, 4000, 4000});
    strata::agx::park_ring_set_mock_ops_for_tests_agx(cluster.make_ops());

    std::atomic<int> thread_errs{0};
    std::vector<std::thread> workers;
    for (int d = 0; d < 4; ++d) {
        workers.emplace_back([d, &thread_errs]() {
            constexpr size_t kPartBytes = 256u * 1024u;  // 256 KiB x 5 = 1.25 MiB per KV image
            std::vector<uint8_t> src_parts[5];
            std::vector<uint8_t> host_parts[5];
            std::vector<uint8_t> rest_parts[5];
            for (int p = 0; p < 5; ++p) {
                src_parts[p].resize(kPartBytes);
                host_parts[p].resize(kPartBytes);
                rest_parts[p].resize(kPartBytes);
            }
            for (int iter = 0; iter < 32; ++iter) {
                const uint8_t pat = static_cast<uint8_t>((d * 41 + iter * 7 + 13) & 0xFF);
                for (int p = 0; p < 5; ++p) {
                    for (size_t i = 0; i < kPartBytes; ++i) {
                        src_parts[p][i] = static_cast<uint8_t>((pat + p * 17 + i) & 0xFF);
                    }
                    std::memset(host_parts[p].data(), 0, kPartBytes);
                    std::memset(rest_parts[p].data(), 0, kPartBytes);
                }
                std::string err;
                if (!strata::agx::park_ring_kv_begin_agx(d, 5 * kPartBytes)) {
                    ++thread_errs;
                    return;
                }
                const uint64_t slot_tag = strata::agx::park_ring_kv_slot_tag_agx(d);
                const uint64_t img_tag = slot_tag ^ (uint64_t{0x100000} + static_cast<uint64_t>(iter));
                for (size_t p = 0; p < 5; ++p) {
                    const std::vector<strata::agx::ParkD2hSpan> targets = {{host_parts[p].data(), 0u, kPartBytes}};
                    if (strata::agx::park_ring_kv_stage_part_agx(d, img_tag, p, src_parts[p].data(),
                                                                 kPartBytes, 0u, targets, err) != 1) {
                        ++thread_errs;
                        return;
                    }
                }
                if (!strata::agx::park_ring_kv_launch_agx(d, err)) {
                    ++thread_errs;
                    return;
                }
                // Non-blocking ring-hit restore WITHOUT joining D2H!
                std::array<void*, 5> rdst{};
                std::array<size_t, 5> rsz{};
                for (size_t p = 0; p < 5; ++p) { rdst[p] = rest_parts[p].data(); rsz[p] = kPartBytes; }
                if (strata::agx::park_ring_kv_restore_agx(d, img_tag, rdst, rsz, err) != 1) {
                    ++thread_errs;
                    return;
                }
                for (size_t p = 0; p < 5; ++p) {
                    if (std::memcmp(rest_parts[p].data(), src_parts[p].data(), kPartBytes) != 0) {
                        ++thread_errs;
                        return;
                    }
                }
                if (!strata::agx::park_ring_kv_join_agx(d)) {
                    ++thread_errs;
                    return;
                }
                for (size_t p = 0; p < 5; ++p) {
                    if (std::memcmp(host_parts[p].data(), src_parts[p].data(), kPartBytes) != 0) {
                        ++thread_errs;
                        return;
                    }
                }
                strata::agx::park_ring_kv_release_tag_agx(slot_tag);
            }
        });
    }
    for (auto& th : workers) th.join();
    EXPECT_EQ(thread_errs.load(), 0);

    for (int d = 0; d < 4; ++d) {
        const auto st = strata::agx::park_ring_stats_for_dev_agx(d);
        EXPECT_EQ(st.ring_hits, 32ULL);
        EXPECT_EQ(st.bounce_allocs, 1ULL);  // ZERO per-park pinned bounce churn!
        EXPECT_EQ(st.d2h_launches, 32ULL);
    }

    (void) strata::agx::park_per_device_ring_release_all_agx();
    strata::agx::park_ring_set_mock_ops_for_tests_agx({});
    for (int d = 0; d < 4; ++d) EXPECT_EQ(cluster.devs[static_cast<size_t>(d)].allocs.size(), 0u);
    std::printf("  [OK] Suite 3: 4-device concurrent stress (32x4 parks, 0 bounce churn, 0 races)\n");
}

// =================================================================================================
// Suite 4: Live CUDA GPU Pack, Non-Blocking Ring-Hit Restore, Concurrent D2H & Bounded KV Zero
// =================================================================================================
void test_live_cuda_gpu_park_ring() {
#ifdef STRATA_PARK_RING_CPU_STANDALONE
    std::printf("  [SKIP] Suite 4: CPU standalone build\n");
    return;
#else
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        (void) cudaGetLastError();
        std::printf("  [SKIP] Suite 4: no CUDA GPU available\n");
        return;
    }
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    std::printf("  [INFO] Suite 4: running live CUDA GPU verification on device %d (%s, sm_%d%d)\n",
                dev, prop.name, prop.major, prop.minor);

    set_env_var("STRATA_PARK_PER_DEVICE_RING", "1");
    set_env_var("STRATA_PARK_RING_MIB_BY_DEV", "128");
    set_env_var("STRATA_PARK_RING_FLOOR_MIB_BY_DEV", "256");
    strata::agx::reset_env_for_tests();
    strata::agx::park_ring_set_mock_ops_for_tests_agx({});

    cudaStream_t prod_stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&prod_stream, cudaStreamNonBlocking));

    // 1. 5-part KV image with odd-tail byte lengths (proves fused uint4 kernel + tail handling!).
    const std::array<size_t, 5> part_sizes = {
        (size_t{4} << 20) + 19u,   // K (> 4 MiB + odd tail!)
        (size_t{4} << 20) + 37u,   // V
        (size_t{128} << 10) + 13u, // K_scale
        (size_t{128} << 10) + 7u,  // V_scale
        (size_t{256} << 10) + 5u,  // idx_pooled
    };
    size_t total_kv_bytes = 0;
    for (size_t s : part_sizes) total_kv_bytes += s;

    std::array<std::vector<uint8_t>, 5> h_src, h_d2h, h_rest_check;
    std::array<void*, 5> d_src{}, d_rest{};
    for (size_t p = 0; p < 5; ++p) {
        h_src[p].resize(part_sizes[p]);
        h_d2h[p].assign(part_sizes[p], 0xEE);
        h_rest_check[p].assign(part_sizes[p], 0xDD);
        for (size_t i = 0; i < part_sizes[p]; ++i) {
            h_src[p][i] = static_cast<uint8_t>(((p + 1u) * 31u + i * 17u + (i >> 8)) & 0xFFu);
        }
        CUDA_CHECK(cudaMalloc(&d_src[p], part_sizes[p]));
        CUDA_CHECK(cudaMalloc(&d_rest[p], part_sizes[p]));
        CUDA_CHECK(cudaMemsetAsync(d_rest[p], 0xCC, part_sizes[p], prod_stream));
        // Write source tensors asynchronously on `prod_stream` — launch MUST fence via `src_ready_ev`!
        CUDA_CHECK(cudaMemcpyAsync(d_src[p], h_src[p].data(), part_sizes[p], cudaMemcpyHostToDevice, prod_stream));
    }

    EXPECT_TRUE(strata::agx::park_ring_kv_begin_agx(dev, total_kv_bytes));
    const uint64_t kv_slot_tag = strata::agx::park_ring_kv_slot_tag_agx(dev);
    EXPECT_TRUE(kv_slot_tag != 0);
    const uint64_t kv_img_tag = strata::agx::park_ring_kv_next_img_tag_cur_dev_agx();
    EXPECT_TRUE(kv_img_tag != 0 && kv_img_tag != kv_slot_tag);

    std::string err;
    for (size_t p = 0; p < 5; ++p) {
        const std::vector<strata::agx::ParkD2hSpan> targets = {{h_d2h[p].data(), 0u, part_sizes[p]}};
        EXPECT_EQ(strata::agx::park_ring_kv_stage_part_agx(dev, kv_img_tag, p, d_src[p],
                                                           part_sizes[p], 0u, targets, err),
                  1);
    }
    // Launch with `prod_stream` event fence (no cudaDeviceSynchronize needed!).
    EXPECT_TRUE(strata::agx::park_ring_kv_launch_agx(dev, err, prod_stream));
    EXPECT_TRUE(strata::agx::park_ring_kv_has_tag_agx(dev, kv_img_tag));

    // IMMEDIATELY execute unified fused `uint4` ring-hit restore WITHOUT joining background D2H!
    EXPECT_EQ(strata::agx::park_ring_kv_restore_agx(dev, kv_img_tag, d_rest, part_sizes, err), 1);
    for (size_t p = 0; p < 5; ++p) {
        CUDA_CHECK(cudaMemcpy(h_rest_check[p].data(), d_rest[p], part_sizes[p], cudaMemcpyDeviceToHost));
        EXPECT_EQ(std::memcmp(h_rest_check[p].data(), h_src[p].data(), part_sizes[p]), 0);
    }

    // Now join background D2H and verify all 5 coalesced host buffers match bit-for-bit!
    EXPECT_TRUE(strata::agx::park_ring_kv_join_agx(dev));
    for (size_t p = 0; p < 5; ++p) {
        EXPECT_EQ(std::memcmp(h_d2h[p].data(), h_src[p].data(), part_sizes[p]), 0);
    }

    // 2. GDN Checkpoint save (12 MiB + odd 29 B tail) + non-blocking ring-hit restore + host landing!
    constexpr size_t kCkptBytes = (size_t{12} << 20) + 29u;
    std::vector<uint8_t> h_gdn_src(kCkptBytes), h_gdn_d2h(kCkptBytes, 0xEE), h_gdn_rest(kCkptBytes, 0xDD);
    for (size_t i = 0; i < kCkptBytes; ++i) h_gdn_src[i] = static_cast<uint8_t>((i * 23u + 7u) & 0xFFu);
    void *d_gdn_src = nullptr, *d_gdn_rest = nullptr;
    CUDA_CHECK(cudaMalloc(&d_gdn_src, kCkptBytes));
    CUDA_CHECK(cudaMalloc(&d_gdn_rest, kCkptBytes));
    CUDA_CHECK(cudaMemsetAsync(d_gdn_rest, 0xBB, kCkptBytes, prod_stream));
    CUDA_CHECK(cudaMemcpyAsync(d_gdn_src, h_gdn_src.data(), kCkptBytes, cudaMemcpyHostToDevice, prod_stream));

    uint64_t ckpt_tag = 0;
    EXPECT_TRUE(strata::agx::park_ring_ckpt_save_gdn_agx(dev, h_gdn_d2h.data(), d_gdn_src, kCkptBytes,
                                                         ckpt_tag, err, prod_stream));
    EXPECT_TRUE(ckpt_tag != 0);
    EXPECT_EQ(strata::agx::park_ring_ckpt_restore_gdn_agx(dev, ckpt_tag, d_gdn_rest, kCkptBytes, err), 1);
    CUDA_CHECK(cudaMemcpy(h_gdn_rest.data(), d_gdn_rest, kCkptBytes, cudaMemcpyDeviceToHost));
    EXPECT_EQ(std::memcmp(h_gdn_rest.data(), h_gdn_src.data(), kCkptBytes), 0);
    EXPECT_TRUE(strata::agx::park_ring_ckpt_join_agx(h_gdn_d2h.data()));
    EXPECT_EQ(std::memcmp(h_gdn_d2h.data(), h_gdn_src.data(), kCkptBytes), 0);

    // 3. GPU Bounded KV zero with trailing guard canary!
    constexpr int64_t kMaxCells = 2048;
    constexpr int64_t kWritten = 317;
    constexpr size_t kCellBytes = 128;
    const size_t kv_buf_bytes = static_cast<size_t>(kMaxCells) * kCellBytes;
    void* d_kv_zero = nullptr;
    CUDA_CHECK(cudaMalloc(&d_kv_zero, kv_buf_bytes));
    CUDA_CHECK(cudaMemsetAsync(d_kv_zero, 0xA5, kv_buf_bytes, prod_stream));
    EXPECT_TRUE(strata::agx::park_ring_bounded_kv_zero_agx(dev, d_kv_zero, kWritten, kMaxCells, kCellBytes, prod_stream));
    CUDA_CHECK(cudaStreamSynchronize(prod_stream));
    std::vector<uint8_t> h_kv_zero(kv_buf_bytes);
    CUDA_CHECK(cudaMemcpy(h_kv_zero.data(), d_kv_zero, kv_buf_bytes, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < static_cast<size_t>(kWritten) * kCellBytes; ++i) EXPECT_EQ(h_kv_zero[i], 0u);
    for (size_t i = static_cast<size_t>(kWritten) * kCellBytes; i < kv_buf_bytes; ++i) EXPECT_EQ(h_kv_zero[i], 0xA5u);

    const auto stats = strata::agx::park_ring_stats_for_dev_agx(dev);
    EXPECT_EQ(stats.bounce_allocs, 1ULL);
    EXPECT_EQ(stats.ring_hits, 2ULL);
    EXPECT_TRUE(stats.d2h_coalesced_runs >= 2ULL);

    // 4. Explicit Anti-Xid cleanup!
    strata::agx::park_ring_kv_release_tag_agx(kv_slot_tag);
    EXPECT_TRUE(!strata::agx::park_ring_kv_has_tag_agx(dev, kv_img_tag));
    const size_t freed = strata::agx::park_per_device_ring_release_all_agx();
    EXPECT_TRUE(freed > 0);
    EXPECT_EQ(strata::agx::park_ring_stats_for_dev_agx(dev).active_slots, 0ULL);

    for (size_t p = 0; p < 5; ++p) {
        (void) cudaFree(d_src[p]);
        (void) cudaFree(d_rest[p]);
    }
    (void) cudaFree(d_gdn_src);
    (void) cudaFree(d_gdn_rest);
    (void) cudaFree(d_kv_zero);
    (void) cudaStreamDestroy(prod_stream);

    set_env_var("STRATA_PARK_PER_DEVICE_RING", "0");
    strata::agx::reset_env_for_tests();
    std::printf("  [OK] Suite 4: Live GPU fused uint4 pack, non-blocking ring-hit restore, D2H & bounded reset\n");
#endif
}

// =================================================================================================
// Suite 5: Hostile UAF & Mid-DMA `d2h_busy` Clobber Regression (Unjoined Ckpt -> KV Reuse -> Join)
// =================================================================================================
void test_uaf_and_mid_dma_reuse_safety() {
    set_env_var("STRATA_PARK_PER_DEVICE_RING", "1");
    set_env_var("STRATA_PARK_RING_MIB_BY_DEV", "16");  // exact 1-slot budget (forces immediate slot reuse!)
    set_env_var("STRATA_PARK_RING_FLOOR_MIB_BY_DEV", "600");
    strata::agx::reset_env_for_tests();

    MockCluster cluster;
    cluster.init({4096, 4096, 4096, 4096});
    std::atomic<int> d2h_call_n{0};
    std::atomic<bool> ckpt_d2h_done{false};
    std::atomic<bool> kv_d2h_entered{false};
    std::atomic<bool> kv_d2h_release{false};
    auto ops = cluster.make_ops();
    auto orig_d2h = ops.copy_d2h;
    ops.copy_d2h = [&](int dev, void* hdst, const void* dsrc, size_t n) {
        const int idx = d2h_call_n.fetch_add(1, std::memory_order_acq_rel);
        if (idx == 0) {
            orig_d2h(dev, hdst, dsrc, n);
            ckpt_d2h_done.store(true, std::memory_order_release);
            return;
        }
        kv_d2h_entered.store(true, std::memory_order_release);
        while (!kv_d2h_release.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        orig_d2h(dev, hdst, dsrc, n);
    };
    strata::agx::park_ring_set_mock_ops_for_tests_agx(ops);
    strata::agx::park_ring_set_mock_cur_dev_for_tests_agx(0);

    constexpr size_t kN = size_t{2} << 20;
    std::vector<uint8_t> ckpt_src(kN, 0x31), ckpt_dst(kN, 0x00);
    std::vector<uint8_t> kv_src(kN, 0x79), kv_dst(kN, 0x00);
    uint64_t ckpt_tag = 0;
    std::string err;

    // 1. Launch ckpt save on dev 0 and let its async D2H complete WITHOUT calling ckpt_join!
    EXPECT_TRUE(strata::agx::park_ring_ckpt_save_gdn_agx(0, ckpt_dst.data(), ckpt_src.data(), kN, ckpt_tag, err));
    while (!ckpt_d2h_done.load(std::memory_order_acquire)) std::this_thread::yield();
    // Wait briefly so the ckpt lambda's BusyGuard releases d2h_busy before KV acquires the 1-slot budget!
    std::this_thread::sleep_for(std::chrono::milliseconds(10));

    // 2. KV park on dev 0 reuses/evicts the exact 16 MiB slot and pauses mid-DMA on `kv_d2h_release`!
    EXPECT_TRUE(strata::agx::park_ring_kv_begin_agx(0, kN));
    const uint64_t kv_img_tag = strata::agx::park_ring_kv_next_img_tag_cur_dev_agx();
    EXPECT_EQ(strata::agx::park_ring_kv_stage_part_agx(0, kv_img_tag, 0, kv_src.data(), kN, 0u,
                                                       {{kv_dst.data(), 0u, kN}}, err), 1);
    EXPECT_TRUE(strata::agx::park_ring_kv_launch_agx(0, err));
    while (!kv_d2h_entered.load(std::memory_order_acquire)) std::this_thread::yield();

    // 3. NOW join the stale ckpt future while KV D2H is mid-flight on the reused slot!
    //    MUST NOT UAF and MUST NOT clobber the active KV slot's `d2h_busy` pin!
    EXPECT_TRUE(strata::agx::park_ring_ckpt_join_cur_dev_agx(nullptr));
    // Verify the active KV slot is STILL pinned (`d2h_busy == true`), so a second ckpt save on the
    // 16 MiB 1-slot budget CANNOT evict/reuse it while KV D2H is running!
    uint64_t blocked_tag = 0;
    EXPECT_TRUE(!strata::agx::park_ring_ckpt_save_gdn_agx(0, ckpt_dst.data(), ckpt_src.data(), kN, blocked_tag, err));

    // 4. Release KV D2H barrier and verify both host outputs landed bit-identically!
    kv_d2h_release.store(true, std::memory_order_release);
    EXPECT_TRUE(strata::agx::park_ring_kv_join_cur_dev_agx());
    EXPECT_EQ(std::memcmp(ckpt_dst.data(), ckpt_src.data(), kN), 0);
    EXPECT_EQ(std::memcmp(kv_dst.data(), kv_src.data(), kN), 0);

    (void) strata::agx::park_per_device_ring_release_all_agx();
    strata::agx::park_ring_set_mock_ops_for_tests_agx({});
    std::printf("  [OK] Suite 5: UAF & mid-DMA d2h_busy clobber regression (1-slot reuse + active pin intact)\n");
}

// =================================================================================================
// Suite 6: Cross-Device `cur_dev` & Tag-Decoded Join Independence Under Stalled Peer GPU
// =================================================================================================
void test_cross_device_cur_dev_and_tag_join_isolation() {
    set_env_var("STRATA_PARK_PER_DEVICE_RING", "1");
    set_env_var("STRATA_PARK_RING_MIB_BY_DEV", "64,64");
    set_env_var("STRATA_PARK_RING_FLOOR_MIB_BY_DEV", "600,600");
    strata::agx::reset_env_for_tests();

    MockCluster cluster;
    cluster.init({4096, 4096, 4096, 4096});
    std::atomic<bool> dev0_stalled{false};
    std::atomic<bool> dev0_release{false};
    auto ops = cluster.make_ops();
    auto orig_d2h = ops.copy_d2h;
    ops.copy_d2h = [&](int dev, void* hdst, const void* dsrc, size_t n) {
        if (dev == 0) {
            dev0_stalled.store(true, std::memory_order_release);
            while (!dev0_release.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
        }
        orig_d2h(dev, hdst, dsrc, n);
    };
    strata::agx::park_ring_set_mock_ops_for_tests_agx(ops);

    constexpr size_t kN = size_t{1} << 20;
    std::vector<uint8_t> d0_src(kN, 0x11), d0_dst(kN, 0x00);
    std::vector<uint8_t> d1_src(kN, 0x22), d1_dst(kN, 0x00);
    std::string err;

    // Stall Dev 0 KV D2H indefinitely on barrier!
    strata::agx::park_ring_set_mock_cur_dev_for_tests_agx(0);
    EXPECT_TRUE(strata::agx::park_ring_kv_begin_cur_dev_agx(kN));
    const uint64_t d0_img = strata::agx::park_ring_kv_next_img_tag_cur_dev_agx();
    EXPECT_EQ(strata::agx::park_ring_kv_stage_part_agx(0, d0_img, 0, d0_src.data(), kN, 0u,
                                                       {{d0_dst.data(), 0u, kN}}, err), 1);
    EXPECT_TRUE(strata::agx::park_ring_kv_launch_cur_dev_agx(err));
    while (!dev0_stalled.load(std::memory_order_acquire)) std::this_thread::yield();

    // Dev 1 thread runs FULL cur_dev save + cur_dev join + tag-decoded join + release while Dev 0 is STALLED!
    std::atomic<bool> dev1_ok{false};
    std::thread dev1_thr([&] {
        strata::agx::park_ring_set_mock_cur_dev_for_tests_agx(1);
        std::string e1;
        if (!strata::agx::park_ring_ckpt_join_cur_dev_agx(nullptr)) return;
        if (!strata::agx::park_ring_kv_join_cur_dev_agx()) return;
        if (!strata::agx::park_ring_kv_begin_cur_dev_agx(kN)) return;
        const uint64_t d1_slot = strata::agx::park_ring_kv_slot_tag_cur_dev_agx();
        const uint64_t d1_img = strata::agx::park_ring_kv_next_img_tag_cur_dev_agx();
        if (strata::agx::park_ring_kv_stage_part_agx(1, d1_img, 0, d1_src.data(), kN, 0u,
                                                     {{d1_dst.data(), 0u, kN}}, e1) != 1) return;
        if (!strata::agx::park_ring_kv_launch_cur_dev_agx(e1)) return;
        if (!strata::agx::park_ring_kv_join_for_tag_agx(d1_slot)) return;
        strata::agx::park_ring_kv_release_tag_agx(d1_slot);
        dev1_ok.store(std::memcmp(d1_dst.data(), d1_src.data(), kN) == 0, std::memory_order_release);
    });
    dev1_thr.join();  // Would DEADLOCK forever if ANY cur_dev or tag-decoded join touched Dev 0!
    EXPECT_TRUE(dev1_ok.load(std::memory_order_acquire));

    // Unblock Dev 0 and verify clean global drain.
    dev0_release.store(true, std::memory_order_release);
    EXPECT_TRUE(strata::agx::park_ring_kv_join_agx(-1));
    EXPECT_EQ(std::memcmp(d0_dst.data(), d0_src.data(), kN), 0);

    (void) strata::agx::park_per_device_ring_release_all_agx();
    strata::agx::park_ring_set_mock_ops_for_tests_agx({});
    set_env_var("STRATA_PARK_PER_DEVICE_RING", "0");
    strata::agx::reset_env_for_tests();
    std::printf("  [OK] Suite 6: Cross-device cur_dev & tag-decoded join independence under stalled peer GPU\n");
}

// =================================================================================================
// Suite 7: K-S59 Eviction Deadlock, Release-While-Busy, Selective Tag-Join & Per-Device Quiesce
// =================================================================================================
void test_eviction_deadlock_release_and_quiesce_regression() {
    set_env_var("STRATA_PARK_PER_DEVICE_RING", "1");
    set_env_var("STRATA_PARK_RING_MIB_BY_DEV", "48,48");
    set_env_var("STRATA_PARK_RING_FLOOR_MIB_BY_DEV", "600,600");
    strata::agx::reset_env_for_tests();

    MockCluster cluster;
    cluster.init({4096, 4096, 4096, 4096});
    std::atomic<int> free_reentry_checks{0};
    std::atomic<int> alloc_reentry_checks{0};
    std::atomic<bool> block_d2h_dev0{false};
    std::atomic<bool> d2h_dev0_entered{false};
    std::atomic<bool> d2h_dev0_release{false};
    std::atomic<uint64_t> active_restore_img_tag{0};
    std::vector<uint8_t> restore_scratch(size_t{2} << 20, 0x00);

    auto ops = cluster.make_ops();
    auto orig_free = ops.free_vram;
    auto orig_alloc = ops.alloc_vram;
    auto orig_d2h = ops.copy_d2h;

    // 1. Re-entrant lock-inversion proof: calling `stats` / `kv_has_tag` / `kv_restore` inside
    //    `free_vram` and `alloc_vram` MUST NOT deadlock (proves `r.mu` is NEVER held across
    //    `cudaFree` / `cudaMalloc`!).
    ops.free_vram = [&](int dev, void* ptr) {
        const auto st = strata::agx::park_ring_stats_for_dev_agx(dev);
        (void) st;
        const uint64_t itag = active_restore_img_tag.load(std::memory_order_acquire);
        if (dev == 0 && itag != 0) {
            std::string rerr;
            std::array<void*, 5> dst = {restore_scratch.data(), nullptr, nullptr, nullptr, nullptr};
            std::array<size_t, 5> sz = {restore_scratch.size(), 0, 0, 0, 0};
            (void) strata::agx::park_ring_kv_restore_agx(0, itag, dst, sz, rerr);
        }
        free_reentry_checks.fetch_add(1, std::memory_order_relaxed);
        orig_free(dev, ptr);
    };
    ops.alloc_vram = [&](int dev, size_t bytes) -> void* {
        const auto st = strata::agx::park_ring_stats_for_dev_agx(dev);
        (void) st;
        alloc_reentry_checks.fetch_add(1, std::memory_order_relaxed);
        return orig_alloc(dev, bytes);
    };
    ops.copy_d2h = [&](int dev, void* hdst, const void* dsrc, size_t n) {
        if (dev == 0 && block_d2h_dev0.load(std::memory_order_acquire)) {
            d2h_dev0_entered.store(true, std::memory_order_release);
            while (!d2h_dev0_release.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
        }
        orig_d2h(dev, hdst, dsrc, n);
    };
    strata::agx::park_ring_set_mock_ops_for_tests_agx(ops);
    strata::agx::park_ring_set_mock_cur_dev_for_tests_agx(0);

    // Fill 48 MiB budget with two 16 MiB slots, then grow to a 32 MiB slot forcing eviction+free_vram!
    constexpr size_t kSmall = size_t{2} << 20;
    constexpr size_t kBig   = size_t{24} << 20;  // rounds to 32 MiB -> forces evict+free of 16 MiB slot
    std::vector<uint8_t> s1(kSmall, 0xA1), d1(kSmall, 0);
    std::vector<uint8_t> s2(kSmall, 0xB2), d2(kSmall, 0);
    std::vector<uint8_t> sb(kBig, 0xC3),   db(kBig, 0);
    std::string err;

    EXPECT_TRUE(strata::agx::park_ring_kv_begin_agx(0, kSmall));
    const uint64_t slot1 = strata::agx::park_ring_kv_slot_tag_agx(0);
    const uint64_t img1 = strata::agx::park_ring_kv_next_img_tag_cur_dev_agx();
    EXPECT_EQ(strata::agx::park_ring_kv_stage_part_agx(0, img1, 0, s1.data(), kSmall, 0, {{d1.data(), 0, kSmall}}, err), 1);
    EXPECT_TRUE(strata::agx::park_ring_kv_launch_agx(0, err));
    EXPECT_TRUE(strata::agx::park_ring_kv_join_for_tag_agx(slot1));

    uint64_t ckpt1 = 0;
    EXPECT_TRUE(strata::agx::park_ring_ckpt_save_gdn_agx(0, d2.data(), s2.data(), kSmall, ckpt1, err));
    EXPECT_TRUE(strata::agx::park_ring_ckpt_join_cur_dev_agx(nullptr));

    // Park a 32 MiB KV image while dev0 D2H will stall -> triggers free_vram eviction (tests re-entrancy!).
    active_restore_img_tag.store(img1, std::memory_order_release);
    block_d2h_dev0.store(true, std::memory_order_release);
    EXPECT_TRUE(strata::agx::park_ring_kv_begin_agx(0, kBig));
    const uint64_t slot_big = strata::agx::park_ring_kv_slot_tag_agx(0);
    const uint64_t img_big = strata::agx::park_ring_kv_next_img_tag_cur_dev_agx();
    EXPECT_EQ(strata::agx::park_ring_kv_stage_part_agx(0, img_big, 0, sb.data(), kBig, 0, {{db.data(), 0, kBig}}, err), 1);
    EXPECT_TRUE(strata::agx::park_ring_kv_launch_agx(0, err));
    while (!d2h_dev0_entered.load(std::memory_order_acquire)) std::this_thread::yield();
    EXPECT_TRUE(free_reentry_checks.load() >= 1);
    EXPECT_TRUE(alloc_reentry_checks.load() >= 3);

    // 2. Selective tag join: evicting `slot1` MUST NOT block on `slot_big`'s stalled D2H!
    EXPECT_TRUE(strata::agx::park_ring_kv_join_for_tag_agx(slot1));

    // 3. Per-device quiesce isolation: quiescing Dev 1 MUST NOT block on stalled Dev 0!
    {
        std::vector<uint8_t> d1_s(kSmall, 0x55), d1_d(kSmall, 0);
        uint64_t c1 = 0;
        EXPECT_TRUE(strata::agx::park_ring_ckpt_save_gdn_agx(1, d1_d.data(), d1_s.data(), kSmall, c1, err));
        strata::agx::park_ring_quiesce_device_agx(1);
        EXPECT_EQ(std::memcmp(d1_d.data(), d1_s.data(), kSmall), 0);
    }

    // 4. Release-while-busy safety: releasing `slot_big` while its D2H is active MUST wait on `cv`
    //    until D2H clears `d2h_busy`, never wiping `sp->tag` / `sp->parts` out from under live DMA!
    std::atomic<bool> rel_done{false};
    std::thread rel_thr([&] {
        strata::agx::park_ring_kv_release_tag_agx(slot_big);
        rel_done.store(true, std::memory_order_release);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    EXPECT_TRUE(!rel_done.load(std::memory_order_acquire));
    EXPECT_TRUE(strata::agx::park_ring_kv_has_tag_agx(0, img_big));

    // Unblock dev0 D2H -> `rel_thr` wakes cleanly, `quiesce(0)` drains, and payload matches bit-for-bit!
    d2h_dev0_release.store(true, std::memory_order_release);
    rel_thr.join();
    EXPECT_TRUE(rel_done.load(std::memory_order_acquire));
    strata::agx::park_ring_quiesce_device_agx(0);
    EXPECT_EQ(std::memcmp(db.data(), sb.data(), kBig), 0);
    EXPECT_TRUE(!strata::agx::park_ring_kv_has_tag_agx(0, img_big));

    active_restore_img_tag.store(0, std::memory_order_release);
    (void) strata::agx::park_per_device_ring_release_all_agx();
    strata::agx::park_ring_set_mock_ops_for_tests_agx({});
    set_env_var("STRATA_PARK_PER_DEVICE_RING", "0");
    strata::agx::reset_env_for_tests();
    std::printf("  [OK] Suite 7: K-S59 eviction lock-inversion, release-while-busy, selective tag-join & quiesce\n");
}

// =================================================================================================
// Suite 8: K-S59 Restore-Path Cross-Device Quiesce (parked 2->1->0 -> slot 21 batch capture) &
//          K-S68 Vision Serve Acceleration Helpers (default=0, skip-oneshot-park, prealloc, ckpt join)
// =================================================================================================
void test_restore_path_cross_device_quiesce_and_vision_accel() {
    set_env_var("STRATA_PARK_PER_DEVICE_RING", "1");
    set_env_var("STRATA_PARK_RING_MIB_BY_DEV", "64,64,64,64");
    set_env_var("STRATA_PARK_RING_FLOOR_MIB_BY_DEV", "600,1200,600,600");
    strata::agx::reset_env_for_tests();

    MockCluster cluster;
    cluster.init({4096, 4096, 4096, 4096});
    std::atomic<bool> block_dev3_d2h{false};
    std::atomic<bool> dev3_d2h_entered{false};
    std::atomic<bool> dev3_d2h_release{false};
    auto ops = cluster.make_ops();
    auto orig_d2h = ops.copy_d2h;
    ops.copy_d2h = [&](int dev, void* hdst, const void* dsrc, size_t n) {
        if (dev == 3 && block_dev3_d2h.load(std::memory_order_acquire)) {
            dev3_d2h_entered.store(true, std::memory_order_release);
            while (!dev3_d2h_release.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
        }
        orig_d2h(dev, hdst, dsrc, n);
    };
    strata::agx::park_ring_set_mock_ops_for_tests_agx(ops);

    constexpr size_t kN = size_t{1} << 20;  // 1 MiB per snapshot part
    std::string err;

    // 1. Park 3 conversations across dev 0..3 (models SCHED13 parked=3 -> restore 2->1->0 -> slot 21).
    struct ParkedSnap {
        std::array<std::vector<uint8_t>, 4> src;
        std::array<std::vector<uint8_t>, 4> host;
        std::array<uint64_t, 4> slot_tags{};
        std::array<uint64_t, 4> img_tags{};
    };
    std::array<ParkedSnap, 3> snaps;
    for (size_t s = 0; s < 3; ++s) {
        for (int d = 0; d < 4; ++d) {
            snaps[s].src[static_cast<size_t>(d)].assign(kN, static_cast<uint8_t>(0x30 + s * 16 + d));
            snaps[s].host[static_cast<size_t>(d)].assign(kN, 0u);
            strata::agx::park_ring_set_mock_cur_dev_for_tests_agx(d);
            EXPECT_TRUE(strata::agx::park_ring_kv_begin_agx(d, kN));
            snaps[s].slot_tags[static_cast<size_t>(d)] = strata::agx::park_ring_kv_slot_tag_agx(d);
            snaps[s].img_tags[static_cast<size_t>(d)] = strata::agx::park_ring_kv_next_img_tag_cur_dev_agx();
            EXPECT_EQ(strata::agx::park_ring_kv_stage_part_agx(
                          d, snaps[s].img_tags[static_cast<size_t>(d)], 0,
                          snaps[s].src[static_cast<size_t>(d)].data(), kN, 0u,
                          {{snaps[s].host[static_cast<size_t>(d)].data(), 0u, kN}}, err),
                      1);
            EXPECT_TRUE(strata::agx::park_ring_kv_launch_agx(d, err));
        }
    }
    EXPECT_TRUE(strata::agx::park_ring_kv_join_agx(-1));
    EXPECT_EQ(strata::agx::park_ring_total_active_d2h_agx(), 0u);

    // 2. Restore parked 2->1->0 across all 4 devices (exact bit-for-bit ring-hit restore) and release!
    std::vector<uint8_t> rbuf(kN, 0u);
    for (size_t s = 0; s < 3; ++s) {
        for (int d = 0; d < 4; ++d) {
            std::array<void*, 5> dst = {rbuf.data(), nullptr, nullptr, nullptr, nullptr};
            std::array<size_t, 5> sz = {kN, 0, 0, 0, 0};
            EXPECT_EQ(strata::agx::park_ring_kv_restore_agx(
                          d, snaps[s].img_tags[static_cast<size_t>(d)], dst, sz, err),
                      1);
            EXPECT_EQ(std::memcmp(rbuf.data(), snaps[s].src[static_cast<size_t>(d)].data(), kN), 0);
            strata::agx::park_ring_kv_release_tag_agx(snaps[s].slot_tags[static_cast<size_t>(d)]);
        }
    }

    // 3. Slot 21 admission saves a multi-stage GDN checkpoint where dev 3 stalls in background D2H;
    //    concurrent Thread A steals dev 3's future via `ckpt_join_agx`, while dev 0 enters batch
    //    capture and calls `park_ring_quiesce_all_devices_agx()`!
    //    MUST NOT return while dev 3's D2H is still active (closes the concurrent-join + cross-dev hole)!
    struct MockStagePart { std::vector<uint8_t> gdn; };
    struct MockCkpt {
        std::vector<uint8_t> gdn;
        std::vector<MockStagePart> stage_parts;
    };
    MockCkpt slot21_ckpt;
    slot21_ckpt.gdn.assign(kN, 0u);
    slot21_ckpt.stage_parts.resize(3);
    for (auto& p : slot21_ckpt.stage_parts) p.gdn.assign(kN, 0u);
    std::vector<uint8_t> gdn_src0(kN, 0xA1), gdn_src1(kN, 0xB2), gdn_src2(kN, 0xC3), gdn_src3(kN, 0xD4);
    uint64_t t0 = 0, t1 = 0, t2 = 0, t3 = 0;

    block_dev3_d2h.store(true, std::memory_order_release);
    EXPECT_TRUE(strata::agx::park_ring_ckpt_save_gdn_agx(0, slot21_ckpt.gdn.data(), gdn_src0.data(), kN, t0, err));
    EXPECT_TRUE(strata::agx::park_ring_ckpt_save_gdn_agx(1, slot21_ckpt.stage_parts[0].gdn.data(), gdn_src1.data(), kN, t1, err));
    EXPECT_TRUE(strata::agx::park_ring_ckpt_save_gdn_agx(2, slot21_ckpt.stage_parts[1].gdn.data(), gdn_src2.data(), kN, t2, err));
    EXPECT_TRUE(strata::agx::park_ring_ckpt_save_gdn_agx(3, slot21_ckpt.stage_parts[2].gdn.data(), gdn_src3.data(), kN, t3, err));
    while (!dev3_d2h_entered.load(std::memory_order_acquire)) std::this_thread::yield();
    EXPECT_TRUE(strata::agx::park_ring_total_active_d2h_agx() >= 1u);

    // Thread A joins all stages via `serve_join_checkpoint_all_stages_agx` (moves dev 3 future out of `r`).
    std::atomic<bool> join_done{false};
    std::thread join_thr([&] {
        strata::agx::serve_join_checkpoint_all_stages_agx(slot21_ckpt);
        join_done.store(true, std::memory_order_release);
    });
    // Give Thread A time to steal `d2h_ckpt_pending` on dev 3 and block on `fut.get()`.
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    EXPECT_TRUE(!join_done.load(std::memory_order_acquire));

    // Thread B (dev 0 entering cold batch capture!) calls `park_ring_quiesce_all_devices_agx()`.
    // Even though Thread A already stole `d2h_ckpt_pending`, Thread B MUST STILL WAIT on `r->cv`
    // until dev 3's D2H finishes (`active_d2h == 0`)!
    std::atomic<bool> quiesce_done{false};
    std::thread quiesce_thr([&] {
        strata::agx::park_ring_quiesce_all_devices_agx();
        quiesce_done.store(true, std::memory_order_release);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    EXPECT_TRUE(!quiesce_done.load(std::memory_order_acquire));

    // Release dev 3 D2H -> BOTH `join_thr` and `quiesce_thr` finish cleanly, all 4 stages match!
    dev3_d2h_release.store(true, std::memory_order_release);
    join_thr.join();
    quiesce_thr.join();
    EXPECT_TRUE(join_done.load(std::memory_order_acquire));
    EXPECT_TRUE(quiesce_done.load(std::memory_order_acquire));
    EXPECT_EQ(strata::agx::park_ring_total_active_d2h_agx(), 0u);
    EXPECT_EQ(std::memcmp(slot21_ckpt.gdn.data(), gdn_src0.data(), kN), 0);
    EXPECT_EQ(std::memcmp(slot21_ckpt.stage_parts[0].gdn.data(), gdn_src1.data(), kN), 0);
    EXPECT_EQ(std::memcmp(slot21_ckpt.stage_parts[1].gdn.data(), gdn_src2.data(), kN), 0);
    EXPECT_EQ(std::memcmp(slot21_ckpt.stage_parts[2].gdn.data(), gdn_src3.data(), kN), 0);

    // Idle O(1) fast-path check after all devices are quiet.
    strata::agx::park_ring_quiesce_all_devices_agx();
    EXPECT_EQ(strata::agx::park_ring_total_active_d2h_agx(), 0u);

    // 4. K-S68 Vision Serve Accel unit checks (all flags default OFF!).
    set_env_var("STRATA_VISION_SKIP_ONESHOT_PARK", nullptr);
    set_env_var("STRATA_VISION_PREALLOC_SLOTS", nullptr);
    set_env_var("STRATA_VISION_PREALLOC_CELLS", nullptr);
    set_env_var("STRATA_VISION_PREWARM_FHD", nullptr);
    EXPECT_EQ(strata::agx::vision_skip_oneshot_park_mode_agx(), 0);
    EXPECT_TRUE(!strata::agx::serve_skip_oneshot_vision_park_agx(true, 1u, 1u, false));
    EXPECT_EQ(strata::agx::vision_prealloc_slots_count_agx(24u), 0u);
    EXPECT_EQ(strata::agx::vision_prealloc_cells_agx(262144), 8192);
    EXPECT_TRUE(!strata::agx::vision_prewarm_fhd_enabled_agx());

    // Mode 1: skips 1-shot vision (n_checks<=1), preserves multi-turn vision (n_checks>1) & text!
    EXPECT_TRUE(strata::agx::serve_skip_oneshot_vision_park_eval_agx(1, true, 1u, 0u, false));
    EXPECT_TRUE(strata::agx::serve_skip_oneshot_vision_park_eval_agx(1, true, 1u, 1u, false));
    EXPECT_TRUE(!strata::agx::serve_skip_oneshot_vision_park_eval_agx(1, true, 1u, 2u, false));
    EXPECT_TRUE(!strata::agx::serve_skip_oneshot_vision_park_eval_agx(1, true, 0u, 1u, false));
    EXPECT_TRUE(!strata::agx::serve_skip_oneshot_vision_park_eval_agx(1, true, 1u, 1u, true));
    EXPECT_TRUE(strata::agx::serve_skip_oneshot_vision_park_eval_agx(2, true, 1u, 4u, false));
    EXPECT_TRUE(!strata::agx::serve_skip_oneshot_vision_park_eval_agx(2, true, 0u, 4u, false));

    // Stage-0 ckpt_pool n_st==0 gate lift when park_ring is active.
    EXPECT_TRUE(strata::agx::serve_park_ckpt_pool_eligible_agx(true, 0u, false));
    EXPECT_TRUE(!strata::agx::serve_park_ckpt_pool_eligible_agx(true, 3u, false));
    EXPECT_TRUE(strata::agx::serve_park_ckpt_pool_eligible_agx(true, 3u, true));
    EXPECT_TRUE(!strata::agx::serve_park_ckpt_pool_eligible_agx(false, 3u, true));

    // Host KV page prefault helper (preserves bytes bit-identically).
    set_env_var("STRATA_VISION_PREALLOC_SLOTS", "2");
    set_env_var("STRATA_VISION_PREALLOC_CELLS", "4096");
    EXPECT_EQ(strata::agx::vision_prealloc_slots_count_agx(24u), 2u);
    EXPECT_EQ(strata::agx::vision_prealloc_cells_agx(262144), 4096);
    std::vector<uint8_t> host_kv(32768u, 0x5Au);
    const size_t pages = strata::agx::vision_prefault_host_bytes_agx(host_kv.data(), host_kv.size());
    EXPECT_EQ(pages, 8u);
    for (uint8_t b : host_kv) EXPECT_EQ(b, 0x5Au);

    set_env_var("STRATA_VISION_PREALLOC_SLOTS", nullptr);
    set_env_var("STRATA_VISION_PREALLOC_CELLS", nullptr);
    (void) strata::agx::park_per_device_ring_release_all_agx();
    strata::agx::park_ring_set_mock_ops_for_tests_agx({});
    set_env_var("STRATA_PARK_PER_DEVICE_RING", "0");
    strata::agx::reset_env_for_tests();
    std::printf("  [OK] Suite 8: K-S59 restore-path cross-device quiesce + K-S68 vision serve accel helpers\n");
}

}  // namespace

int main() {
    test_budget_floor_parsing_and_default_off();
    test_eviction_before_alloc_and_floor_guard();
    test_four_device_concurrency_coalesce_and_bounded_zero();
    test_live_cuda_gpu_park_ring();
    test_uaf_and_mid_dma_reuse_safety();
    test_cross_device_cur_dev_and_tag_join_isolation();
    test_eviction_deadlock_release_and_quiesce_regression();
    test_restore_path_cross_device_quiesce_and_vision_accel();

    if (g_failures == 0) {
        std::printf("PASS: agx_park_per_device_ring_test (all 8 suites passed)\n");
        return 0;
    }
    std::fprintf(stderr, "FAIL: agx_park_per_device_ring_test (%d failures)\n", g_failures);
    return 1;
}
