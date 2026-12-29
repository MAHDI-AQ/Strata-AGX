#pragma once
// include/strata/agx/ple_hugepage_pool.hpp - 2 MiB THP / 1 GiB hugetlb anonymous RAM backing
// and persistent worker pool for in-memory BF16/Q8_0 PLE table gathers.
// Strata-AGX hugepage PLE RAM pool sidecar.

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <fstream>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace strata::agx {

inline constexpr uint64_t ple_align_up_u64(uint64_t v, uint64_t align) noexcept {
    if (align == 0) return v;
    const uint64_t rem = v % align;
    if (rem == 0) return v;
    if (v > (std::numeric_limits<uint64_t>::max)() - (align - rem)) return 0;
    return v + (align - rem);
}

struct PleAnonHugeMapping {
    void* base = nullptr;
    size_t map_len = 0;
    bool is_hugetlb = false;
    uint64_t huge_bytes = 0;
    const char* tier = "none";
};

inline uint64_t ple_measure_smaps_hugepage_bytes(const void* base, size_t len) {
#if defined(__linux__)
    if (base == nullptr || len == 0) return 0;
    const uintptr_t target_lo = reinterpret_cast<uintptr_t>(base);
    const uintptr_t target_hi = target_lo + static_cast<uintptr_t>(len);
    std::ifstream smaps("/proc/self/smaps");
    if (!smaps) return 0;
    std::string line;
    bool in_vma = false;
    uint64_t total_kb = 0;
    while (std::getline(smaps, line)) {
        unsigned long long lo = 0, hi = 0;
        if (std::sscanf(line.c_str(), "%llx-%llx ", &lo, &hi) == 2) {
            in_vma = (static_cast<uintptr_t>(hi) > target_lo && static_cast<uintptr_t>(lo) < target_hi);
            continue;
        }
        if (!in_vma) continue;
        unsigned long long kb = 0;
        if (std::sscanf(line.c_str(), "AnonHugePages: %llu kB", &kb) == 1 ||
            std::sscanf(line.c_str(), "Private_Hugetlb: %llu kB", &kb) == 1 ||
            std::sscanf(line.c_str(), "Shared_Hugetlb: %llu kB", &kb) == 1) {
            total_kb += kb;
        }
    }
    return total_kb * 1024ull;
#else
    (void) base;
    (void) len;
    return 0;
#endif
}

/// Allocate anonymous hugepage-backed RAM for a PLE table.
/// When `allow_hugetlb == false` (required when `cudaHostRegister` UVA mapping will follow,
/// since Linux nvidia.ko rejects VM_HUGETLB with EINVAL), selects 2 MiB-aligned anonymous RAM
/// with `MADV_HUGEPAGE` (2 MiB THP).
inline bool ple_try_alloc_hugepage_anon(uint64_t need, PleAnonHugeMapping& out, bool allow_hugetlb) {
    out = PleAnonHugeMapping{};
    if (need == 0) return false;
#if !defined(_WIN32)
    constexpr uint64_t k2MiB = uint64_t(2) << 20;
    constexpr uint64_t k1GiB = uint64_t(1) << 30;
#if defined(__linux__) && defined(MAP_HUGETLB)
#ifdef MAP_HUGE_1GB
    if (allow_hugetlb && need >= (uint64_t(512) << 20)) {
        const uint64_t len1g = ple_align_up_u64(need, k1GiB);
        if (len1g != 0 && len1g <= static_cast<uint64_t>((std::numeric_limits<size_t>::max)())) {
            void* p = ::mmap(nullptr, static_cast<size_t>(len1g), PROT_READ | PROT_WRITE,
                             MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | MAP_HUGE_1GB, -1, 0);
            if (p != MAP_FAILED) {
                out.base = p;
                out.map_len = static_cast<size_t>(len1g);
                out.is_hugetlb = true;
                out.tier = "1 GiB hugetlb";
                return true;
            }
        }
    }
#endif
#ifdef MAP_HUGE_2MB
    if (allow_hugetlb && need >= k2MiB) {
        const uint64_t len2m = ple_align_up_u64(need, k2MiB);
        if (len2m != 0 && len2m <= static_cast<uint64_t>((std::numeric_limits<size_t>::max)())) {
            void* p = ::mmap(nullptr, static_cast<size_t>(len2m), PROT_READ | PROT_WRITE,
                             MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | MAP_HUGE_2MB, -1, 0);
            if (p != MAP_FAILED) {
                out.base = p;
                out.map_len = static_cast<size_t>(len2m);
                out.is_hugetlb = true;
                out.tier = "2 MiB hugetlb";
                return true;
            }
        }
    }
#endif
#else
    (void) allow_hugetlb;
#endif
    // 2 MiB-aligned anonymous RAM + MADV_HUGEPAGE (UVA cudaHostRegister compatible).
    const uint64_t len2m = ple_align_up_u64(need, k2MiB);
    if (len2m != 0 && len2m <= static_cast<uint64_t>((std::numeric_limits<size_t>::max)()) - k2MiB) {
        const size_t map_len = static_cast<size_t>(len2m);
        const size_t reserve_len = map_len + static_cast<size_t>(k2MiB);
        void* raw = ::mmap(nullptr, reserve_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (raw != MAP_FAILED) {
            const uintptr_t addr = reinterpret_cast<uintptr_t>(raw);
            const uintptr_t aligned = (addr + static_cast<uintptr_t>(k2MiB - 1u)) & ~static_cast<uintptr_t>(k2MiB - 1u);
            const size_t lead = static_cast<size_t>(aligned - addr);
            const size_t tail = reserve_len - lead - map_len;
            if (lead > 0) (void) ::munmap(raw, lead);
            if (tail > 0) (void) ::munmap(reinterpret_cast<void*>(aligned + map_len), tail);
#ifdef MADV_HUGEPAGE
            (void) ::madvise(reinterpret_cast<void*>(aligned), map_len, MADV_HUGEPAGE);
#endif
            out.base = reinterpret_cast<void*>(aligned);
            out.map_len = map_len;
            out.is_hugetlb = false;
            out.tier = "2 MiB THP";
            return true;
        }
    }
#else
    (void) allow_hugetlb;
#endif
    return false;
}

inline void ple_free_hugepage_anon(PleAnonHugeMapping& m, bool was_locked) noexcept {
#if !defined(_WIN32)
    if (m.base != nullptr && m.map_len > 0) {
        if (was_locked && !m.is_hugetlb) {
            (void) ::munlock(m.base, m.map_len);
        }
        (void) ::munmap(m.base, m.map_len);
    }
#else
    (void) was_locked;
#endif
    m = PleAnonHugeMapping{};
}

/// Persistent reusable worker pool for parallel in-memory PLE gathers (STRATA_PLE_GATHER_POOL=1).
class PleGatherPool {
public:
    explicit PleGatherPool(unsigned max_workers) {
        workers_.reserve(max_workers);
        for (unsigned w = 0; w < max_workers; ++w) {
            workers_.emplace_back([this, w] { worker_loop(w); });
        }
    }

    ~PleGatherPool() { shutdown(); }
    PleGatherPool(const PleGatherPool&) = delete;
    PleGatherPool& operator=(const PleGatherPool&) = delete;

    unsigned worker_count() const noexcept { return static_cast<unsigned>(workers_.size()); }
    unsigned total_threads() const noexcept { return 1u + static_cast<unsigned>(workers_.size()); }
    uint64_t dispatches() const noexcept { return dispatches_.load(std::memory_order_relaxed); }

    void run(unsigned n_threads, const std::function<void(unsigned, unsigned)>& fn) {
        const unsigned tot = (n_threads <= 1u || workers_.empty())
                                 ? 1u
                                 : (n_threads > total_threads() ? total_threads() : n_threads);
        if (tot <= 1u) {
            fn(0u, 1u);
            return;
        }
        dispatches_.fetch_add(1u, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(mu_);
            task_ = &fn;
            active_total_ = tot;
            remaining_.store(tot - 1u, std::memory_order_release);
            ++gen_;
        }
        cv_work_.notify_all();
        fn(0u, tot);
        if (remaining_.load(std::memory_order_acquire) != 0u) {
            std::unique_lock<std::mutex> lk(mu_);
            cv_done_.wait(lk, [this] { return remaining_.load(std::memory_order_acquire) == 0u; });
        }
    }

    void shutdown() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stop_) return;
            stop_ = true;
            ++gen_;
        }
        cv_work_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
        workers_.clear();
    }

private:
    void worker_loop(unsigned w) {
        uint64_t seen_gen = 0;
        for (;;) {
            const std::function<void(unsigned, unsigned)>* fn = nullptr;
            unsigned tot = 1u;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_work_.wait(lk, [&] { return stop_ || gen_ != seen_gen; });
                if (stop_) return;
                seen_gen = gen_;
                if (w + 1u >= active_total_) continue;
                fn = task_;
                tot = active_total_;
            }
            if (fn != nullptr) (*fn)(w + 1u, tot);
            if (remaining_.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
                std::lock_guard<std::mutex> lk(mu_);
                cv_done_.notify_one();
            }
        }
    }

    std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    std::vector<std::thread> workers_;
    const std::function<void(unsigned, unsigned)>* task_ = nullptr;
    unsigned active_total_ = 1u;
    uint64_t gen_ = 0;
    std::atomic<unsigned> remaining_{0u};
    std::atomic<uint64_t> dispatches_{0u};
    bool stop_ = false;
};

}  // namespace strata::agx
