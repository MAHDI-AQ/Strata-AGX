// src/agx/tests/agx_shm_token_ring_test.cpp - Offline CPU concurrency, throughput, fallback & bridge test
// for the Strata-AGX Lock-Free SPSC Shared-Memory Token Ring (`STRATA_SHM_TOKEN_RING=1`).
//
// Default mode (no args): runs full offline CPU test suite:
//   1. Cacheline isolation & ABI static/runtime layout verification (24 B record, 256 B header, 64 B head/tail).
//   2. 100,000 tokens across 24 interleaved slots with wrap-around backpressure -> 0 drops, bit-exact order,
//      measured throughput > 2M tok/s.
//   3. Linux `memfd_create` fallback verification (24 slots, 20,000 tokens, zero `/dev/shm` files).
//   4. Adaptive wake tests (`eventfd` AND cross-process `futex` wake without eventfd -> 0 lost wakeups).
//   5. Fail-closed validation (default=0 off, bad magic/version/truncated/non-existent shm).
//   6. Zero `/dev/shm` leak audit (explicit `unlink_shm()` + RAII destructor cleanup).
//   7. Process singleton `--serve` hooks (`shm_token_ring_serve_init_agx` / `emit_bt` / `shutdown`).
//
// Cross-language bridge producer mode (used by `terminal/serve/test_agx_zerogil_ipc_sse.py`):
//   agx_shm_token_ring_test --bridge-producer [--shm <name> | --env] --count <N> --slots <S> [--pause-every <K>]

#include "strata/agx/env.hpp"
#include "strata/agx/shm_token_ring.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#include <unistd.h>
#endif

namespace {

using strata::agx::ShmRingBackend;
using strata::agx::ShmTokenRecord;
using strata::agx::ShmTokenRing;
using strata::agx::ShmTokenRingHeader;
using strata::agx::kShmFlagFlushHint;
using strata::agx::kShmFlagHasLogprob;
using strata::agx::kShmFlagToken;

int g_failures = 0;

#define CHECK(cond, msg)                                                                       \
    do {                                                                                       \
        if (!(cond)) {                                                                         \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));             \
            ++g_failures;                                                                      \
        }                                                                                      \
    } while (0)

inline int32_t expected_tok_id(uint64_t idx) noexcept {
    const uint32_t h = static_cast<uint32_t>((idx * 2654435761ull) & 0x3FFFFull);
    return 1000 + static_cast<int32_t>(h);
}

inline uint32_t expected_flags(uint64_t idx, uint64_t total) noexcept {
    uint32_t f = kShmFlagToken;
    if ((idx % 7ull) == 0ull) f |= kShmFlagHasLogprob;
    if (((idx + 1ull) % 4ull) == 0ull || (idx + 1ull) == total) f |= kShmFlagFlushHint;
    return f;
}

inline float expected_logprob(uint64_t idx, uint32_t flags) noexcept {
    if ((flags & kShmFlagHasLogprob) == 0u) return 0.0f;
    return -0.125f * static_cast<float>((idx % 31ull) + 1ull);
}

std::string make_unique_shm_name(const char* tag) {
    static std::atomic<uint64_t> seq{0};
    const uint64_t id = seq.fetch_add(1, std::memory_order_relaxed);
#if !defined(_WIN32)
    const unsigned long pid = static_cast<unsigned long>(::getpid());
#else
    const unsigned long pid = 0ul;
#endif
    char buf[128];
    std::snprintf(buf, sizeof(buf), "/strata_agx_ring_%s_%lu_%llu",
                  tag, pid, static_cast<unsigned long long>(id));
    return std::string(buf);
}

bool dev_shm_exists(const std::string& shm_name) {
#if defined(__linux__)
    if (shm_name.empty() || shm_name[0] != '/') return false;
    const std::string path = std::string("/dev/shm") + shm_name;
    std::error_code ec;
    return std::filesystem::exists(path, ec);
#else
    (void) shm_name;
    return false;
#endif
}

void test_abi_and_cacheline_isolation() {
    CHECK(sizeof(ShmTokenRecord) == 24u, "ShmTokenRecord must be 24 bytes");
    CHECK(sizeof(ShmTokenRingHeader) == 256u, "ShmTokenRingHeader must be 256 bytes");
    CHECK(offsetof(ShmTokenRingHeader, head) == 64u, "head must sit on cacheline 1 (64 B)");
    CHECK(offsetof(ShmTokenRingHeader, tail) == 128u, "tail must sit on cacheline 2 (128 B)");
    CHECK(offsetof(ShmTokenRingHeader, producer_backpressure_waits) == 192u,
          "stats must sit on cacheline 3 (192 B)");
    CHECK(ShmTokenRing::sanitize_capacity(0) == strata::agx::kShmTokenRingDefaultCapacity,
          "sanitize_capacity(0) returns default 65536");
    CHECK(ShmTokenRing::sanitize_capacity(17) == strata::agx::kShmTokenRingMinCapacity,
          "sanitize_capacity clamps to min 64");
    CHECK(ShmTokenRing::sanitize_capacity(1000) == 1024u,
          "sanitize_capacity rounds up to power of two");
    std::printf("[PASS] test_abi_and_cacheline_isolation (record=24B, hdr=256B, head@64, tail@128)\n");
}

void test_100k_tokens_24_slots_throughput() {
    if (!ShmTokenRing::is_supported()) {
        std::printf("[SKIP] test_100k_tokens_24_slots_throughput (platform unsupported)\n");
        return;
    }
    constexpr uint64_t kTotalTokens = 100000ull;
    constexpr int32_t kNumSlots = 24;
    constexpr uint32_t kRingCap = 4096u;  // Forces ~25 full wrap-arounds and active backpressure.

    const std::string shm_name = make_unique_shm_name("100k");
    std::string err;
    ShmTokenRing consumer;
    CHECK(consumer.create_shm(shm_name, kRingCap, /*use_eventfd=*/true,
                              /*allow_memfd_fallback=*/false, err),
          "consumer create_shm must succeed");
    if (!consumer.is_open()) return;

    ShmTokenRing producer;
    CHECK(producer.attach_shm(shm_name, consumer.event_fd(), /*as_producer=*/true, err),
          "producer attach_shm must succeed");
    if (!producer.is_open()) return;

    // Immediately unlink /dev/shm entry while both mmap handles stay valid -> zero leak even on crash.
    CHECK(consumer.unlink_shm(), "unlink_shm after attach must succeed");
    CHECK(!dev_shm_exists(shm_name), "/dev/shm file must be gone immediately after unlink_shm");

    std::atomic<uint64_t> prod_errors{0};
    std::atomic<uint64_t> cons_errors{0};
    std::vector<uint64_t> per_slot_seen(static_cast<size_t>(kNumSlots), 0ull);
    uint64_t consumed = 0ull;

    const auto t0 = std::chrono::steady_clock::now();

    std::thread prod_thr([&]() {
        constexpr size_t kBatch = 32;
        ShmTokenRecord batch[kBatch];
        uint64_t idx = 0ull;
        while (idx < kTotalTokens) {
            const size_t n = static_cast<size_t>(
                std::min<uint64_t>(kBatch, kTotalTokens - idx));
            for (size_t i = 0; i < n; ++i) {
                const uint64_t g = idx + i;
                const uint32_t fl = expected_flags(g, kTotalTokens);
                batch[i].slot_id = static_cast<int32_t>(g % static_cast<uint64_t>(kNumSlots));
                batch[i].tok_id = expected_tok_id(g);
                batch[i].flags = fl;
                batch[i].logprob_f32 = expected_logprob(g, fl);
                batch[i].seq_no = 0ull;  // Let ring stamp monotonic 1..N
            }
            const size_t pushed = producer.push_batch(batch, n, /*backpressure_timeout_ms=*/5000u);
            if (pushed != n) {
                prod_errors.fetch_add(1, std::memory_order_relaxed);
                break;
            }
            idx += n;
        }
        producer.mark_producer_closed();
    });

    std::vector<ShmTokenRecord> rx(256);
    while (consumed < kTotalTokens) {
        const size_t got = consumer.pop_batch_wait(rx.data(), rx.size(),
                                                   /*spin_iters=*/256u, /*wait_timeout_ms=*/20u);
        if (got == 0u) {
            if (consumer.producer_closed() && consumer.available() == 0u) break;
            continue;
        }
        for (size_t i = 0; i < got; ++i) {
            const ShmTokenRecord& r = rx[i];
            const uint64_t g = consumed;
            const int32_t exp_slot = static_cast<int32_t>(g % static_cast<uint64_t>(kNumSlots));
            const int32_t exp_tok = expected_tok_id(g);
            const uint32_t exp_fl = expected_flags(g, kTotalTokens);
            const float exp_lp = expected_logprob(g, exp_fl);
            const uint64_t exp_seq = g + 1ull;

            uint32_t got_lp_bits = 0, exp_lp_bits = 0;
            std::memcpy(&got_lp_bits, &r.logprob_f32, 4);
            std::memcpy(&exp_lp_bits, &exp_lp, 4);

            if (r.slot_id != exp_slot || r.tok_id != exp_tok || r.flags != exp_fl ||
                got_lp_bits != exp_lp_bits || r.seq_no != exp_seq) {
                cons_errors.fetch_add(1, std::memory_order_relaxed);
            }
            if (r.slot_id >= 0 && r.slot_id < kNumSlots) {
                ++per_slot_seen[static_cast<size_t>(r.slot_id)];
            }
            ++consumed;
        }
    }

    prod_thr.join();
    const auto t1 = std::chrono::steady_clock::now();
    const double elapsed_s = std::chrono::duration<double>(t1 - t0).count();
    const double tok_per_s = static_cast<double>(consumed) / std::max(elapsed_s, 1e-9);

    CHECK(prod_errors.load() == 0ull, "producer must report 0 push errors");
    CHECK(cons_errors.load() == 0ull, "consumer must observe 0 bit/order mismatches");
    CHECK(consumed == kTotalTokens, "must consume exact 100,000 tokens with 0 drops");
    for (int32_t s = 0; s < kNumSlots; ++s) {
        const uint64_t exp_s = (kTotalTokens / kNumSlots) + (static_cast<uint64_t>(s) < (kTotalTokens % kNumSlots) ? 1ull : 0ull);
        CHECK(per_slot_seen[static_cast<size_t>(s)] == exp_s, "per-slot token count must be exact");
    }
    CHECK(tok_per_s > 2000000.0, "throughput must exceed 2,000,000 tok/s");
    CHECK(consumer.header()->dropped_or_fallback.load() == 0ull, "dropped_or_fallback must be 0");

    std::printf("[PASS] test_100k_tokens_24_slots_throughput: %llu tokens across %d slots in %.3f ms (%.2f M tok/s, 0 drops, bp_waits=%llu)\n",
                static_cast<unsigned long long>(consumed),
                kNumSlots,
                elapsed_s * 1000.0,
                tok_per_s / 1e6,
                static_cast<unsigned long long>(consumer.header()->producer_backpressure_waits.load()));

    producer.close();
    consumer.close();
    CHECK(!dev_shm_exists(shm_name), "/dev/shm must remain clean after close");
}

void test_memfd_fallback_24_slots() {
#if !defined(__linux__)
    std::printf("[SKIP] test_memfd_fallback_24_slots (Linux only)\n");
    return;
#else
    constexpr uint64_t kTotal = 20000ull;
    constexpr int32_t kSlots = 24;
    std::string err;
    ShmTokenRing consumer;
    CHECK(consumer.create_memfd(2048u, /*use_eventfd=*/true, /*inheritable_fds=*/false, err),
          "create_memfd must succeed on Linux");
    if (!consumer.is_open()) return;
    CHECK(consumer.backend() == ShmRingBackend::Memfd, "backend must report Memfd");
    CHECK(consumer.shm_name().empty(), "memfd must have empty shm_name (zero /dev/shm footprint)");

    ShmTokenRing producer;
    CHECK(producer.attach_fd(consumer.shm_fd(), consumer.event_fd(),
                             /*take_fd_ownership=*/false, /*as_producer=*/true, err),
          "producer attach_fd on memfd must succeed");
    if (!producer.is_open()) return;
    CHECK(producer.backend() == ShmRingBackend::Memfd, "attached producer backend must be Memfd");

    std::thread prod([&]() {
        for (uint64_t i = 0; i < kTotal; ++i) {
            const uint32_t fl = expected_flags(i, kTotal);
            const bool ok = producer.push(static_cast<int32_t>(i % kSlots),
                                          expected_tok_id(i), fl, expected_logprob(i, fl));
            if (!ok) break;
        }
        producer.mark_producer_closed();
    });

    uint64_t seen = 0;
    uint64_t bad = 0;
    std::vector<ShmTokenRecord> rx(128);
    while (seen < kTotal) {
        const size_t n = consumer.pop_batch_wait(rx.data(), rx.size(), 64u, 20u);
        if (n == 0u && consumer.producer_closed() && consumer.available() == 0u) break;
        for (size_t i = 0; i < n; ++i) {
            if (rx[i].seq_no != seen + 1ull ||
                rx[i].slot_id != static_cast<int32_t>(seen % kSlots) ||
                rx[i].tok_id != expected_tok_id(seen)) {
                ++bad;
            }
            ++seen;
        }
    }
    prod.join();
    CHECK(seen == kTotal && bad == 0ull, "memfd ring must deliver all 20,000 tokens bit-exact");
    std::printf("[PASS] test_memfd_fallback_24_slots (%llu tokens, zero /dev/shm footprint)\n",
                static_cast<unsigned long long>(seen));
#endif
}

void test_adaptive_wake_eventfd_and_futex() {
#if !defined(__linux__)
    std::printf("[SKIP] test_adaptive_wake_eventfd_and_futex (Linux only)\n");
    return;
#else
    for (int mode = 0; mode < 2; ++mode) {
        const bool use_efd = (mode == 0);
        const std::string shm_name = make_unique_shm_name(use_efd ? "wake_efd" : "wake_futex");
        std::string err;
        ShmTokenRing consumer;
        const bool c_ok = consumer.create_shm(shm_name, 256u, use_efd, false, err);
        CHECK(c_ok, "create_shm for wake test");
        ShmTokenRing producer;
        const bool p_ok = c_ok && producer.attach_shm(shm_name, use_efd ? consumer.event_fd() : -1, true, err);
        CHECK(p_ok, "attach_shm for wake test");
        if (!c_ok || !p_ok || consumer.header() == nullptr) {
            continue;
        }
        consumer.unlink_shm();

        constexpr int kBursts = 8;
        constexpr int kPerBurst = 5;
        std::atomic<bool> consumer_ready{false};

        std::thread prod([&]() {
            while (!consumer_ready.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            for (int b = 0; b < kBursts; ++b) {
                // Sleep long enough for consumer to exhaust spin_iters and enter kernel sleep.
                std::this_thread::sleep_for(std::chrono::milliseconds(6));
                for (int j = 0; j < kPerBurst; ++j) {
                    const uint64_t g = static_cast<uint64_t>(b * kPerBurst + j);
                    (void) producer.push(b % 24, 500 + static_cast<int32_t>(g),
                                         kShmFlagToken | (j + 1 == kPerBurst ? kShmFlagFlushHint : 0u));
                }
            }
            producer.mark_producer_closed();
        });

        consumer_ready.store(true, std::memory_order_release);
        std::vector<ShmTokenRecord> rx(32);
        int got_total = 0;
        while (got_total < kBursts * kPerBurst) {
            const size_t n = consumer.pop_batch_wait(rx.data(), rx.size(),
                                                     /*spin_iters=*/4u, /*wait_timeout_ms=*/200u);
            if (n == 0u && consumer.producer_closed() && consumer.available() == 0u) break;
            for (size_t i = 0; i < n; ++i) {
                CHECK(rx[i].seq_no == static_cast<uint64_t>(got_total + 1), "wake test seq monotonic");
                CHECK(rx[i].tok_id == 500 + got_total, "wake test tok exact");
                ++got_total;
            }
        }
        prod.join();
        const uint32_t wakes = consumer.header()->producer_wake_count.load();
        CHECK(got_total == kBursts * kPerBurst, "wake test received all tokens with 0 lost wakeups");
        CHECK(wakes > 0u, "producer must have triggered at least one adaptive kernel wake");
        std::printf("[PASS] test_adaptive_wake (%s): %d/%d tokens, wakes=%u\n",
                    use_efd ? "eventfd" : "futex", got_total, kBursts * kPerBurst, wakes);
    }
#endif
}

void test_fail_closed_and_shm_cleanup() {
    // 1. Default OFF (STRATA_SHM_TOKEN_RING unset or 0) must fail closed.
#if !defined(_WIN32)
    ::unsetenv("STRATA_SHM_TOKEN_RING");
    ::unsetenv("STRATA_SHM_TOKEN_RING_NAME");
    ::unsetenv("STRATA_SHM_TOKEN_RING_FD");
    ::unsetenv("STRATA_SHM_TOKEN_RING_EVENTFD");
#endif
    strata::agx::reset_env_for_tests();
    CHECK(!strata::agx::env().shm_token_ring, "STRATA_SHM_TOKEN_RING must default to OFF (0)");
    {
        ShmTokenRing r;
        std::string err;
        CHECK(!r.open_from_env(err), "open_from_env must return false when default=0");
        CHECK(!strata::agx::shm_token_ring_serve_init_agx(),
              "serve_init must return false when default=0");
        CHECK(!strata::agx::shm_token_ring_emit_bt_agx(0, 42),
              "emit_bt must return false when inactive (fallback to printf)");
    }

    if (!ShmTokenRing::is_supported()) return;

    // 2. Invalid shm names and non-existent shm fail closed.
    {
        ShmTokenRing r;
        std::string err;
        CHECK(!r.attach_shm("no_leading_slash", -1, true, err), "reject shm name without leading /");
        CHECK(!r.attach_shm("/bad/nested/path", -1, true, err), "reject nested path traversal shm name");
        CHECK(!r.attach_shm("/strata_agx_definitely_nonexistent_test_ring", -1, true, err),
              "non-existent shm fails closed");
    }

    // 3. RAII destructor unlinks /dev/shm automatically (zero leak).
    const std::string leak_name = make_unique_shm_name("raii_cleanup");
    {
        ShmTokenRing creator;
        std::string err;
        CHECK(creator.create_shm(leak_name, 128u, false, false, err), "create_shm for RAII test");
#if defined(__linux__)
        CHECK(dev_shm_exists(leak_name), "/dev/shm file should exist before close");
#endif
        // Deliberately do NOT call unlink_shm() — rely on ~ShmTokenRing().
    }
    CHECK(!dev_shm_exists(leak_name), "RAII destructor must unlink /dev/shm with zero leak");

    // 4. Process singleton serve hooks end-to-end when STRATA_SHM_TOKEN_RING=1.
#if !defined(_WIN32)
    const std::string serve_name = make_unique_shm_name("serve_hook");
    ShmTokenRing consumer;
    std::string err;
    CHECK(consumer.create_shm(serve_name, 256u, false, false, err), "create_shm for serve hook");
    ::setenv("STRATA_SHM_TOKEN_RING", "1", 1);
    ::setenv("STRATA_SHM_TOKEN_RING_NAME", serve_name.c_str(), 1);
    strata::agx::reset_env_for_tests();

    CHECK(strata::agx::shm_token_ring_serve_init_agx(), "serve_init succeeds when env=1");
    CHECK(strata::agx::shm_token_ring_serve_active_agx(), "serve_active true after init");
    for (int i = 0; i < 12; ++i) {
        CHECK(strata::agx::shm_token_ring_emit_bt_agx(i % 4, 7000 + i, kShmFlagToken | kShmFlagFlushHint),
              "serve emit_bt pushes into SHM ring");
    }
    ShmTokenRecord rx[16];
    const size_t got = consumer.pop_batch(rx, 16);
    CHECK(got == 12u, "consumer drained all 12 serve-emitted tokens");
    for (size_t i = 0; i < got; ++i) {
        CHECK(rx[i].slot_id == static_cast<int32_t>(i % 4) &&
              rx[i].tok_id == 7000 + static_cast<int32_t>(i) &&
              rx[i].seq_no == i + 1ull,
              "serve-emitted token record exact");
    }
    strata::agx::shm_token_ring_serve_shutdown_agx();
    CHECK(!strata::agx::shm_token_ring_serve_active_agx(), "serve_active false after shutdown");
    CHECK(consumer.producer_closed(), "producer_closed marked after shutdown");
    consumer.close();
    CHECK(!dev_shm_exists(serve_name), "serve hook shm cleanly unlinked");

    ::unsetenv("STRATA_SHM_TOKEN_RING");
    ::unsetenv("STRATA_SHM_TOKEN_RING_NAME");
    strata::agx::reset_env_for_tests();
#endif

    std::printf("[PASS] test_fail_closed_and_shm_cleanup (default=0, invalid names, RAII /dev/shm=0 leaks, serve hooks)\n");
}

int run_bridge_producer(int argc, char** argv) {
    std::string shm_name;
    bool use_env = false;
    uint64_t count = 10000ull;
    int32_t slots = 24;
    uint64_t pause_every = 0ull;
    int event_fd = -1;

    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--env") {
            use_env = true;
        } else if (a == "--shm" && i + 1 < argc) {
            shm_name = argv[++i];
        } else if (a == "--count" && i + 1 < argc) {
            count = static_cast<uint64_t>(std::strtoull(argv[++i], nullptr, 10));
        } else if (a == "--slots" && i + 1 < argc) {
            slots = std::max(1, std::atoi(argv[++i]));
        } else if (a == "--pause-every" && i + 1 < argc) {
            pause_every = static_cast<uint64_t>(std::strtoull(argv[++i], nullptr, 10));
        } else if (a == "--eventfd" && i + 1 < argc) {
            event_fd = std::atoi(argv[++i]);
        }
    }

    ShmTokenRing prod;
    std::string err;
    bool ok = false;
    if (use_env) {
        strata::agx::reset_env_for_tests();
        ok = prod.open_from_env(err);
    } else {
        ok = prod.attach_shm(shm_name, event_fd, /*as_producer=*/true, err);
    }
    if (!ok) {
        std::fprintf(stderr, "bridge-producer open failed: %s\n", err.c_str());
        return 2;
    }

    for (uint64_t i = 0; i < count; ++i) {
        if (pause_every > 0ull && i > 0ull && (i % pause_every) == 0ull) {
            std::this_thread::sleep_for(std::chrono::milliseconds(4));
        }
        const uint32_t fl = expected_flags(i, count);
        if (!prod.push(static_cast<int32_t>(i % static_cast<uint64_t>(slots)),
                       expected_tok_id(i),
                       fl,
                       expected_logprob(i, fl),
                       /*backpressure_timeout_ms=*/10000u)) {
            std::fprintf(stderr, "bridge-producer push failed at idx=%llu\n",
                         static_cast<unsigned long long>(i));
            prod.close();
            return 3;
        }
    }
    prod.mark_producer_closed();
    prod.close();
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && std::strcmp(argv[1], "--bridge-producer") == 0) {
        return run_bridge_producer(argc, argv);
    }

    test_abi_and_cacheline_isolation();
    test_100k_tokens_24_slots_throughput();
    test_memfd_fallback_24_slots();
    test_adaptive_wake_eventfd_and_futex();
    test_fail_closed_and_shm_cleanup();

    if (g_failures > 0) {
        std::fprintf(stderr, "[FAILED] agx_shm_token_ring_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("[ALL PASS] agx_shm_token_ring_test (0 failures)\n");
    return 0;
}
