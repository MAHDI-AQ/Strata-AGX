#pragma once
// include/strata/agx/ple_hugepage_pool.hpp - 2 MiB THP / 1 GiB hugetlb anonymous RAM backing
// and persistent worker pool for in-memory BF16/Q8_0 PLE table gathers.
// Strata-AGX hugepage PLE RAM pool sidecar.

#include "strata/agx/ple_vram_cache.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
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

// Canonical `ple_align_up_u64`, `PleAnonHugeMapping`, and `ple_try_alloc_hugepage_anon` live in
// `strata/agx/ple_vram_cache.hpp` (single ODR definition across all translation units).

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
        std::exception_ptr first_exc;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_done_.wait(lk, [this] { return !busy_; });
            busy_ = true;
            first_exc_ = nullptr;
            task_ = &fn;
            active_total_ = tot;
            remaining_.store(tot - 1u, std::memory_order_release);
            ++gen_;
        }
        struct RunGuard {
            PleGatherPool* self;
            std::exception_ptr* out_exc;
            bool finished = false;
            ~RunGuard() noexcept {
                if (!finished) finish();
            }
            void finish() noexcept {
                finished = true;
                std::unique_lock<std::mutex> lk(self->mu_);
                self->cv_done_.wait(lk, [this] {
                    return self->remaining_.load(std::memory_order_acquire) == 0u;
                });
                if (*out_exc == nullptr && self->first_exc_ != nullptr) {
                    *out_exc = self->first_exc_;
                }
                self->first_exc_ = nullptr;
                self->task_ = nullptr;
                self->busy_ = false;
                self->cv_done_.notify_all();
            }
        } guard{this, &first_exc};
        cv_work_.notify_all();
        try {
            fn(0u, tot);
        } catch (...) {
            first_exc = std::current_exception();
        }
        guard.finish();
        if (first_exc != nullptr) {
            std::rethrow_exception(first_exc);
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
            if (fn != nullptr) {
                try {
                    (*fn)(w + 1u, tot);
                } catch (...) {
                    std::lock_guard<std::mutex> lk(mu_);
                    if (first_exc_ == nullptr) {
                        first_exc_ = std::current_exception();
                    }
                }
            }
            if (remaining_.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
                std::lock_guard<std::mutex> lk(mu_);
                cv_done_.notify_all();
            }
        }
    }

    std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    std::vector<std::thread> workers_;
    const std::function<void(unsigned, unsigned)>* task_ = nullptr;
    std::exception_ptr first_exc_;
    unsigned active_total_ = 1u;
    uint64_t gen_ = 0;
    std::atomic<unsigned> remaining_{0u};
    std::atomic<uint64_t> dispatches_{0u};
    bool busy_ = false;
    bool stop_ = false;
};

}  // namespace strata::agx
