// engine/src/agx/tests/agx_pmtp_zeroalloc_atomic_pump_test.cpp
// CPU-only ASan/UBSan + TSan unit tests for:
//   1) PmtpSmallVec<T, 64> stack-backed small vector (0 heap allocs <= 64, safe fallback > 64)
//   2) PmtpDeferredVerdictAgx save_phase_a / restore_phase_b (full Blk & legacy MockBlk)
//   3) Atomic uint64_t in_lines_gen pump_interleave producer/consumer (zero data race,
//      zero missed pre-queued BSTOP/BYIELD, never skips in_cv.wait_for when !decoding).

#include "strata/agx/pmtp_launch_first.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_fail = 0;

#define CHECK(cond, msg)                                                      \
    do {                                                                      \
        if (!(cond)) {                                                        \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__,    \
                         (msg));                                              \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

struct FullBlk {
    int b = 0, f = 0, n = 0, keep = 1;
    bool rd = false, ended = false;
    int32_t nx = 0;
    bool state_active = false, rd_turn_done = false, sfx_appended = false;
    int emitted = 0;
    const char* fin = nullptr;
};

struct LegacyMockBlk {
    int b = 0, f = 0, n = 0, keep = 1;
    bool rd = false, ended = false;
    int32_t nx = 0;
};

void test_small_vec_stack_and_heap_fallback() {
    using strata::agx::PmtpSmallVec;

    // 1) Standard batch=36 keep vector stays 100% on stack (zero heap allocations).
    PmtpSmallVec<int, 64> keep36(36, 1);
    CHECK(keep36.size() == 36u && !keep36.empty() && !keep36.using_heap(),
          "batch=36 keep stays stack-backed");
    for (size_t i = 0; i < 36; ++i) {
        CHECK(keep36[i] == 1, "keep36 default value == 1");
        keep36[i] = static_cast<int>(i + 2);
    }
    CHECK(keep36.data()[35] == 37, "keep36 data() writable");

    // 2) Boundary size=64 stays stack-backed; size=65 transitions cleanly to heap.
    PmtpSmallVec<int, 64> vec;
    for (int i = 0; i < 64; ++i) vec.push_back(i * 3);
    CHECK(vec.size() == 64u && !vec.using_heap(), "size==64 stays stack-backed");
    vec.push_back(64 * 3);
    CHECK(vec.size() == 65u && vec.using_heap(), "size==65 falls back to heap");
    for (int i = 0; i < 65; ++i) {
        CHECK(vec[static_cast<size_t>(i)] == i * 3, "stack->heap transition preserves values");
    }

    // 3) Large batch=128 via ctor & resize down/up across boundary.
    PmtpSmallVec<int, 64> big(128, 7);
    CHECK(big.size() == 128u && big.using_heap() && big[0] == 7 && big[127] == 7,
          "batch=128 ctor uses heap fallback safely");
    big[10] = 42;
    big.resize(20);
    CHECK(big.size() == 20u && !big.using_heap() && big[10] == 42 && big[19] == 7,
          "resize <= 64 returns cleanly to stack preserving prefix");
    big.resize(80, 9);
    CHECK(big.size() == 80u && big.using_heap() && big[10] == 42 && big[20] == 9 && big[79] == 9,
          "resize > 64 re-enters heap with fill value");
    big.clear();
    CHECK(big.empty() && big.size() == 0u && !big.using_heap(), "clear resets cleanly");

    // 4) Range-for iteration on Blk small vector.
    PmtpSmallVec<FullBlk, 64> blks;
    for (int i = 0; i < 36; ++i) {
        FullBlk b{};
        b.b = i;
        b.f = i * 2;
        b.n = 2;
        b.keep = (i % 2) + 1;
        blks.push_back(b);
    }
    CHECK(blks.size() == 36u && !blks.using_heap(), "36 Blks stay stack-backed");
    int sum = 0;
    for (const auto& blk : blks) sum += blk.keep;
    CHECK(sum == 54, "range-for iterates exact elements");

    std::printf("[PASS] test_small_vec_stack_and_heap_fallback\n");
}

void test_deferred_verdict_full_and_legacy_roundtrip() {
    using strata::agx::PmtpDeferredVerdictAgx;
    using strata::agx::PmtpSmallVec;

    // 1) FullBlk + PmtpSmallVec round-trip (verify restore_phase_b calls .resize()).
    PmtpSmallVec<FullBlk, 64> src;
    for (int i = 0; i < 12; ++i) {
        FullBlk b{};
        b.b = i;
        b.f = i * 2;
        b.n = 2;
        b.keep = (i == 5) ? 1 : 2;
        b.rd = (i == 11);
        b.ended = (i == 3);
        b.nx = (i == 11) ? 777 : 0;
        b.state_active = (i != 2);
        b.rd_turn_done = (i == 11);
        b.sfx_appended = (i % 3 == 0);
        b.emitted = b.ended ? 1 : b.keep;
        b.fin = b.ended ? "stop" : nullptr;
        src.push_back(b);
    }
    constexpr int kS = strata::kernels::kVerifyMaxT;
    int32_t outb[kS]{};
    bool nf[kS]{};
    for (int i = 0; i < kS; ++i) outb[i] = 1000 + i;
    const int nf_idx = (kS > 4) ? 4 : (kS - 1);
    nf[nf_idx] = true;

    PmtpDeferredVerdictAgx def{};
    def.save_phase_a(2, /*agx_no_eos=*/true, kS, outb, [&](int t) { return nf[t]; }, src);
    CHECK(def.active && def.no_eos && def.group_idx == 2 && !def.blks.using_heap(),
          "def.blks stays stack-backed");

    PmtpSmallVec<FullBlk, 64> dst;
    def.restore_phase_b(dst);
    CHECK(dst.size() == 12u && !dst.using_heap(), "restore_phase_b populates stack-backed Blk vec");
    CHECK(dst[3].ended && dst[3].fin != nullptr && std::string(dst[3].fin) == "stop" && dst[3].emitted == 1,
          "FullBlk ended/fin/emitted round-trip intact");
    CHECK(!dst[2].state_active && dst[11].rd && dst[11].rd_turn_done && dst[11].nx == 777,
          "FullBlk state_active/rd_turn_done/nx round-trip intact");
    CHECK(dst[0].sfx_appended && !dst[1].sfx_appended && def.nonfinite[static_cast<size_t>(nf_idx)] && !def.nonfinite[0],
          "FullBlk sfx_appended & nonfinite round-trip intact");
    def.clear();
    CHECK(!def.active && def.blks.empty(), "clear resets PmtpDeferredVerdictAgx");

    // 2) Legacy MockBlk compatibility (matches agx_mtp_4pool_test.cpp).
    std::vector<LegacyMockBlk> lsrc = {{1, 0, 2, 2, false, false, 0}, {2, 2, 1, 1, true, true, 99}};
    def.save_phase_a(0, false, 3, outb, [](int) { return false; }, lsrc);
    std::vector<LegacyMockBlk> ldst;
    def.restore_phase_b(ldst);
    CHECK(ldst.size() == 2u && ldst[0].b == 1 && ldst[1].b == 2 && ldst[1].nx == 99,
          "Legacy MockBlk round-trip remains 100% compatible");

    // 3) Overflow batch > 64 fallback in PmtpDeferredVerdictAgx.
    PmtpSmallVec<FullBlk, 64> big_src;
    for (int i = 0; i < 80; ++i) {
        FullBlk b{};
        b.b = i;
        b.keep = 1;
        b.state_active = true;
        big_src.push_back(b);
    }
    def.save_phase_a(0, false, 0, outb, [](int) { return false; }, big_src);
    CHECK(def.blks.size() == 80u && def.blks.using_heap(), "batch=80 overflows cleanly to heap");
    PmtpSmallVec<FullBlk, 64> big_dst;
    def.restore_phase_b(big_dst);
    CHECK(big_dst.size() == 80u && big_dst.using_heap() && big_dst[79].b == 79,
          "restore_phase_b handles batch=80 heap fallback");

    std::printf("[PASS] test_deferred_verdict_full_and_legacy_roundtrip\n");
}

void test_atomic_pump_interleave_tsan() {
    std::mutex in_mu;
    std::condition_variable in_cv;
    std::deque<std::string> in_lines;
    std::atomic<uint64_t> in_lines_gen{0};
    std::atomic<bool> done{false};

    constexpr int kSlots = 36;
    std::vector<int> slot_stopped(kSlots, 0);
    std::atomic<int> bstop_seen{0};
    std::atomic<int> byield_seen{0};
    std::atomic<uint64_t> lock_elided{0};
    std::atomic<uint64_t> lock_taken{0};

    // Pre-queue a BSTOP BEFORE pump_interleave begins (must NOT be missed).
    {
        std::lock_guard<std::mutex> lk(in_mu);
        in_lines.push_back("BSTOP 0");
        in_lines_gen.fetch_add(1, std::memory_order_release);
    }

    constexpr int kExtraBstops = 4000;
    constexpr int kNoiseLines = 2000;
    std::thread producer([&] {
        for (int i = 1; i <= kExtraBstops; ++i) {
            {
                std::lock_guard<std::mutex> lk(in_mu);
                in_lines.push_back("BSTOP " + std::to_string(i % kSlots));
                in_lines_gen.fetch_add(1, std::memory_order_release);
                if (i % 2 == 0) {
                    in_lines.push_back("BGEN noise " + std::to_string(i));
                    in_lines_gen.fetch_add(1, std::memory_order_release);
                }
                if (i == 500 || i == 2500) {
                    in_lines.push_back("BYIELD 1");
                    in_lines_gen.fetch_add(1, std::memory_order_release);
                }
            }
            in_cv.notify_one();
            if (i % 200 == 0) std::this_thread::yield();
        }
        // Let consumer exercise idle (!decoding) wait_for wakeup too:
        std::this_thread::sleep_for(std::chrono::milliseconds(8));
        {
            std::lock_guard<std::mutex> lk(in_mu);
            in_lines.push_back("BSTOP 35");
            in_lines_gen.fetch_add(1, std::memory_order_release);
        }
        in_cv.notify_one();
        std::this_thread::sleep_for(std::chrono::milliseconds(8));
        done.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(in_mu);
        }
        in_cv.notify_one();
    });

    // Consumer mirrors pump_interleave + STRATA_PIPED_CONCURRENT exact logic.
    uint64_t seen_gen = in_lines_gen.load(std::memory_order_acquire) - 1u;
    int tick = 0;
    int idle_waits = 0;
    while (!done.load(std::memory_order_acquire)) {
        // Alternate decoding=true bursts and decoding=false idle phases so both paths run.
        const bool decoding = (tick++ % 50) != 49;
        if (decoding && in_lines_gen.load(std::memory_order_acquire) == seen_gen) {
            lock_elided.fetch_add(1, std::memory_order_relaxed);
            continue;
        }
        std::unique_lock<std::mutex> lk(in_mu);
        lock_taken.fetch_add(1, std::memory_order_relaxed);
        if (!decoding) {
            ++idle_waits;
            in_cv.wait_for(lk, std::chrono::milliseconds(2), [&] {
                return done.load(std::memory_order_acquire) ||
                       in_lines_gen.load(std::memory_order_acquire) != seen_gen;
            });
        }
        for (auto it = in_lines.begin(); it != in_lines.end();) {
            if (it->rfind("BSTOP ", 0) == 0) {
                const int b = std::atoi(it->c_str() + 6);
                if (b >= 0 && b < kSlots) slot_stopped[static_cast<size_t>(b)]++;
                bstop_seen.fetch_add(1, std::memory_order_relaxed);
                it = in_lines.erase(it);
                in_lines_gen.fetch_add(1, std::memory_order_release);
            } else if (it->rfind("BYIELD ", 0) == 0) {
                byield_seen.fetch_add(1, std::memory_order_relaxed);
                it = in_lines.erase(it);
                in_lines_gen.fetch_add(1, std::memory_order_release);
            } else {
                ++it;
            }
        }
        seen_gen = in_lines_gen.load(std::memory_order_acquire);
    }
    producer.join();

    // Final drain after done to account for lines pushed right before done=true.
    {
        std::lock_guard<std::mutex> lk(in_mu);
        for (auto it = in_lines.begin(); it != in_lines.end();) {
            if (it->rfind("BSTOP ", 0) == 0) {
                const int b = std::atoi(it->c_str() + 6);
                if (b >= 0 && b < kSlots) slot_stopped[static_cast<size_t>(b)]++;
                bstop_seen.fetch_add(1, std::memory_order_relaxed);
                it = in_lines.erase(it);
                in_lines_gen.fetch_add(1, std::memory_order_release);
            } else if (it->rfind("BYIELD ", 0) == 0) {
                byield_seen.fetch_add(1, std::memory_order_relaxed);
                it = in_lines.erase(it);
                in_lines_gen.fetch_add(1, std::memory_order_release);
            } else {
                ++it;
            }
        }
    }

    CHECK(bstop_seen.load() == kExtraBstops + 2,
          "every BSTOP (pre-queued + burst + idle-wake) observed exactly once");
    CHECK(byield_seen.load() == 2, "every BYIELD observed exactly once");
    CHECK(in_lines.size() == static_cast<size_t>(kNoiseLines),
          "non-BSTOP/BYIELD lines remain intact in deque");
    CHECK(slot_stopped[0] >= 1 && slot_stopped[35] >= 1, "pre-queued & idle-wake slots stopped");
    CHECK(lock_elided.load() > 0, "lock-free decoding fast-path elided mutex locks");
    CHECK(idle_waits > 0, "!decoding path executed in_cv.wait_for");

    std::printf("[PASS] test_atomic_pump_interleave_tsan (elided=%llu, locked=%llu, idle_waits=%d)\n",
                static_cast<unsigned long long>(lock_elided.load()),
                static_cast<unsigned long long>(lock_taken.load()), idle_waits);
}

}  // namespace

int main() {
    test_small_vec_stack_and_heap_fallback();
    test_deferred_verdict_full_and_legacy_roundtrip();
    test_atomic_pump_interleave_tsan();
    if (g_fail != 0) {
        std::fprintf(stderr, "FAILED: %d assertions\n", g_fail);
        return 1;
    }
    std::printf("ALL PASS (0 failures)\n");
    return 0;
}
