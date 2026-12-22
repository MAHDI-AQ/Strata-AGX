// include/strata/agx/core/ple_hugepage_pool.hpp - Opt-in 2 MiB THP Hugepage PLE RAM & Persistent GatherPool (A-15).
//
// Pure C++20 header (zero CUDA dependencies) used by engine/src/kernels/ngram.cpp (in strata_kernels)
// and host CPU unit tests. All behavior is opt-in behind STRATA_AGX_EXT + STRATA_PLE_HUGEPAGE_RAM=1 /
// STRATA_PLE_GATHER_POOL=1 / STRATA_PLE_VRAM_CACHE_MIB>0 (default 0).
#pragma once

#include "strata/agx/env_decode.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>
#if defined(__linux__)
#include <linux/mman.h>
#include <pthread.h>
#ifndef MAP_HUGE_SHIFT
#define MAP_HUGE_SHIFT 26
#endif
#ifndef MAP_HUGE_2MB
#define MAP_HUGE_2MB (21 << MAP_HUGE_SHIFT)
#endif
#ifndef MAP_HUGE_1GB
#define MAP_HUGE_1GB (30 << MAP_HUGE_SHIFT)
#endif
#endif
#endif

namespace strata::agx::ple {

/// Persistent reusable worker pool for in-memory PLE gathers (STRATA_PLE_GATHER_POOL=1).
/// Owned by PleTable::Impl so threads join deterministically in PleTable::close() / ~PleTable().
class PleGatherPool {
public:
    explicit PleGatherPool(unsigned max_workers) {
        workers_.reserve(max_workers);
        try {
            for (unsigned w = 0; w < max_workers; ++w) {
                workers_.emplace_back([this, w] { worker_loop(w); });
            }
        } catch (...) {
            shutdown();
            throw;
        }
    }
    ~PleGatherPool() { shutdown(); }
    PleGatherPool(const PleGatherPool&) = delete;
    PleGatherPool& operator=(const PleGatherPool&) = delete;

    unsigned worker_count() const noexcept { return static_cast<unsigned>(workers_.size()); }
    unsigned total_threads() const noexcept { return 1u + static_cast<unsigned>(workers_.size()); }
    uint64_t dispatches() const noexcept { return dispatches_.load(std::memory_order_relaxed); }

    void shutdown() {
        std::lock_guard<std::mutex> dlk(dispatch_mu_);
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stopping_) return;
            stopping_ = true;
        }
        cv_work_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
        workers_.clear();
    }

    template <class Fn>
    void run(unsigned use_thr, Fn&& fn) {
        if (use_thr <= 1u) {
            fn(0u, 1u);
            return;
        }
        std::lock_guard<std::mutex> dlk(dispatch_mu_);
        if (workers_.empty()) {
            fn(0u, 1u);
            return;
        }
        const unsigned max_total = 1u + static_cast<unsigned>(workers_.size());
        if (use_thr > max_total) use_thr = max_total;
        const unsigned active_workers = use_thr - 1u;

        auto trampoline = [](void* ctx, unsigned tid, unsigned total) {
            (*static_cast<std::remove_reference_t<Fn>*>(ctx))(tid, total);
        };
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stopping_) {
                for (unsigned tid = 0; tid < use_thr; ++tid) fn(tid, use_thr);
                return;
            }
            task_fn_ = trampoline;
            task_ctx_ = &fn;
            task_total_ = use_thr;
            task_active_workers_ = active_workers;
            remaining_.store(active_workers, std::memory_order_release);
            ++epoch_;
        }
        dispatches_.fetch_add(1u, std::memory_order_relaxed);
        cv_work_.notify_all();

        struct WaitGuard {
            PleGatherPool* self;
            ~WaitGuard() {
                if (self->remaining_.load(std::memory_order_acquire) != 0) {
                    std::unique_lock<std::mutex> lk(self->mu_);
                    self->cv_done_.wait(lk, [this] {
                        return self->remaining_.load(std::memory_order_acquire) == 0;
                    });
                }
                std::lock_guard<std::mutex> lk(self->mu_);
                self->task_fn_ = nullptr;
                self->task_ctx_ = nullptr;
            }
        } guard{this};

        fn(0u, use_thr);
    }

private:
    void worker_loop(unsigned wid) {
#if defined(__linux__)
        char tname[16];
        std::snprintf(tname, sizeof(tname), "strata-ple-%u", wid);
        (void) pthread_setname_np(pthread_self(), tname);
#endif
        uint64_t seen_epoch = 0;
        for (;;) {
            void (*fn)(void*, unsigned, unsigned) = nullptr;
            void* ctx = nullptr;
            unsigned total = 0;
            bool active = false;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_work_.wait(lk, [this, seen_epoch] {
                    return stopping_ || epoch_ != seen_epoch;
                });
                if (stopping_) return;
                seen_epoch = epoch_;
                if (wid < task_active_workers_) {
                    fn = task_fn_;
                    ctx = task_ctx_;
                    total = task_total_;
                    active = true;
                }
            }
            if (active) {
                fn(ctx, wid + 1u, total);
                if (remaining_.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
                    std::lock_guard<std::mutex> lk(mu_);
                    cv_done_.notify_one();
                }
            }
        }
    }

    std::mutex dispatch_mu_;
    std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    std::vector<std::thread> workers_;
    uint64_t epoch_ = 0;
    bool stopping_ = false;
    void (*task_fn_)(void*, unsigned, unsigned) = nullptr;
    void* task_ctx_ = nullptr;
    unsigned task_total_ = 0;
    unsigned task_active_workers_ = 0;
    std::atomic<unsigned> remaining_{0};
    std::atomic<uint64_t> dispatches_{0};
};

inline void ple_prefetch_row(const uint8_t* src, size_t rb) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(src, 0, 0);
    if (rb > 64) __builtin_prefetch(src + 64, 0, 0);
    if (rb > 128) __builtin_prefetch(src + 128, 0, 0);
    if (rb > 192) __builtin_prefetch(src + 192, 0, 0);
    if (rb > 256) __builtin_prefetch(src + 256, 0, 0);
#else
    (void) src;
    (void) rb;
#endif
}

inline void copy_raw_rows_pooled(PleGatherPool* pool, const uint8_t* data, uint64_t n_rows, size_t rb,
                                 const uint32_t* rows, size_t n, uint8_t* out) {
    constexpr size_t kPrefetchAhead = 16;
    auto copy_range = [&](size_t lo, size_t hi) {
        for (size_t i = lo; i < hi; ++i) {
            if (i + kPrefetchAhead < hi && rows[i + kPrefetchAhead] < n_rows) {
                ple_prefetch_row(data + static_cast<size_t>(rows[i + kPrefetchAhead]) * rb, rb);
            }
            uint8_t* o = out + i * rb;
            if (rows[i] >= n_rows) std::memset(o, 0, rb);
            else std::memcpy(o, data + static_cast<size_t>(rows[i]) * rb, rb);
        }
    };
    if (pool != nullptr && n >= 2048) {
        const unsigned use_thr = std::min<unsigned>(pool->total_threads(), static_cast<unsigned>((n + 255) / 256));
        if (use_thr > 1u) {
            pool->run(use_thr, [&](unsigned tid, unsigned tot) {
                copy_range((n * tid) / tot, (n * (tid + 1u)) / tot);
            });
            return;
        }
    }
    copy_range(0, n);
}

#if !defined(_WIN32)
inline uint64_t ple_align_up_u64(uint64_t v, uint64_t align) noexcept {
    if (align == 0 || v > std::numeric_limits<uint64_t>::max() - (align - 1)) return 0;
    return (v + align - 1) & ~(align - 1);
}

inline uint64_t ple_measure_smaps_hugepage_bytes(const void* base, size_t len) {
#if defined(__linux__)
    if (base == nullptr || len == 0) return 0;
    const uintptr_t target_lo = reinterpret_cast<uintptr_t>(base);
    const uintptr_t target_hi = target_lo + static_cast<uintptr_t>(len);
    std::ifstream f("/proc/self/smaps");
    if (!f) return 0;
    std::string line;
    bool in_vma = false;
    uint64_t total_kb = 0;
    while (std::getline(f, line)) {
        if (!line.empty() && line[0] != ' ' && line[0] != '\t') {
            const size_t dash = line.find('-');
            const size_t sp = line.find(' ');
            if (dash != std::string::npos && sp != std::string::npos && dash < sp) {
                char* end1 = nullptr;
                char* end2 = nullptr;
                const unsigned long long lo = std::strtoull(line.c_str(), &end1, 16);
                const unsigned long long hi = std::strtoull(line.c_str() + dash + 1, &end2, 16);
                if (end1 == line.c_str() + dash && end2 == line.c_str() + sp) {
                    in_vma = (static_cast<uintptr_t>(lo) < target_hi && static_cast<uintptr_t>(hi) > target_lo);
                    continue;
                }
            }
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

inline bool ple_pread_full(int fd, uint8_t* dst, size_t len, uint64_t file_off) {
    size_t done = 0;
    while (done < len) {
        const ssize_t r = ::pread(fd, dst + done, len - done, static_cast<off_t>(file_off + static_cast<uint64_t>(done)));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        done += static_cast<size_t>(r);
    }
    return true;
}

struct PleAnonHugeMapping {
    void* base = nullptr;
    size_t map_len = 0;
    bool is_hugetlb = false;
    uint64_t huge_bytes = 0;
    const char* tier = "none";
};

inline bool ple_try_alloc_hugepage_anon(uint64_t need, PleAnonHugeMapping& out, bool allow_hugetlb) {
    out = PleAnonHugeMapping{};
    if (need == 0) return false;
    constexpr uint64_t k2MiB = uint64_t(2) << 20;
    constexpr uint64_t k1GiB = uint64_t(1) << 30;

#if defined(__linux__) && defined(MAP_HUGETLB)
    if (allow_hugetlb && need >= (uint64_t(512) << 20)) {
        const uint64_t len1g = ple_align_up_u64(need, k1GiB);
        if (len1g != 0 && len1g <= static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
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
    if (allow_hugetlb && need >= k2MiB) {
        const uint64_t len2m = ple_align_up_u64(need, k2MiB);
        if (len2m != 0 && len2m <= static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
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

    const uint64_t len2m = ple_align_up_u64(need, k2MiB);
    if (len2m != 0 && len2m <= static_cast<uint64_t>(std::numeric_limits<size_t>::max()) - k2MiB) {
        const size_t map_len = static_cast<size_t>(len2m);
        const size_t reserve_len = map_len + static_cast<size_t>(k2MiB);
        void* raw = ::mmap(nullptr, reserve_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (raw != MAP_FAILED) {
            const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(raw);
            const uintptr_t aligned = (raw_addr + static_cast<uintptr_t>(k2MiB - 1)) & ~static_cast<uintptr_t>(k2MiB - 1);
            const size_t lead = static_cast<size_t>(aligned - raw_addr);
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

    const uint64_t len4k = ple_align_up_u64(need, 4096ull);
    if (len4k == 0 || len4k > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) return false;
    void* p = ::mmap(nullptr, static_cast<size_t>(len4k), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return false;
#ifdef MADV_HUGEPAGE
    (void) ::madvise(p, static_cast<size_t>(len4k), MADV_HUGEPAGE);
#endif
    out.base = p;
    out.map_len = static_cast<size_t>(len4k);
    out.is_hugetlb = false;
    out.tier = "4 KiB anon fallback";
    return true;
}

inline bool ple_try_load_hugepage_ram(const std::string& gguf_path, uint64_t table_offset, uint64_t need,
                                      PleAnonHugeMapping& out) {
    const bool uva_needed = strata::agx::decode_env::ple_vram_cache_mib() > 0;
    if (!ple_try_alloc_hugepage_anon(need, out, !uva_needed)) return false;
    const int fd = ::open(gguf_path.c_str(), O_RDONLY);
    if (fd < 0) {
        (void) ::munmap(out.base, out.map_len);
        out = PleAnonHugeMapping{};
        return false;
    }
#ifdef POSIX_FADV_SEQUENTIAL
    (void) ::posix_fadvise(fd, static_cast<off_t>(table_offset), static_cast<off_t>(need), POSIX_FADV_SEQUENTIAL);
#endif

    constexpr uint64_t kChunk = uint64_t(64) << 20;
    const uint64_t n_chunks = (need + kChunk - 1) / kChunk;
    const unsigned max_thr = std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
    const unsigned n_thr = static_cast<unsigned>(std::min<uint64_t>(max_thr, n_chunks));
    std::atomic<uint64_t> next_chunk{0};
    std::atomic<bool> ok{true};

    auto reader_worker = [&] {
        for (;;) {
            if (!ok.load(std::memory_order_relaxed)) return;
            const uint64_t c = next_chunk.fetch_add(1, std::memory_order_relaxed);
            if (c >= n_chunks) return;
            const uint64_t off = c * kChunk;
            const size_t chunk_len = static_cast<size_t>(std::min<uint64_t>(kChunk, need - off));
            if (!ple_pread_full(fd, static_cast<uint8_t*>(out.base) + off, chunk_len, table_offset + off)) {
                ok.store(false, std::memory_order_relaxed);
                return;
            }
#ifdef POSIX_FADV_DONTNEED
            (void) ::posix_fadvise(fd, static_cast<off_t>(table_offset + off), static_cast<off_t>(chunk_len), POSIX_FADV_DONTNEED);
#endif
        }
    };

    if (n_thr > 1u) {
        std::vector<std::thread> pool;
        pool.reserve(n_thr - 1u);
        for (unsigned t = 1u; t < n_thr; ++t) pool.emplace_back(reader_worker);
        reader_worker();
        for (auto& t : pool) t.join();
    } else {
        reader_worker();
    }
    ::close(fd);

    if (!ok.load(std::memory_order_acquire)) {
        (void) ::munmap(out.base, out.map_len);
        out = PleAnonHugeMapping{};
        return false;
    }

    if (!uva_needed) {
        (void) ::mprotect(out.base, out.map_len, PROT_READ);
    }
    out.huge_bytes = ple_measure_smaps_hugepage_bytes(out.base, out.map_len);
    if (out.is_hugetlb && out.huge_bytes == 0) out.huge_bytes = static_cast<uint64_t>(out.map_len);
    if (!out.is_hugetlb) out.tier = (out.huge_bytes > 0) ? "2 MiB THP" : "4 KiB anon fallback";
    return true;
}
#endif  // !defined(_WIN32)

/// Per-PleTable AGX state embedded cleanly in PleTable::Impl (1 member under STRATA_AGX_EXT).
struct PleTableAgxState {
    std::unique_ptr<PleGatherPool> gather_pool;
    PleGatherPool* get_gather_pool() {
        if (!gather_pool) {
            const unsigned max_thr = std::thread::hardware_concurrency();
            const unsigned total = (max_thr > 1u) ? std::min(8u, max_thr) : 1u;
            if (total > 1u) gather_pool = std::make_unique<PleGatherPool>(total - 1u);
        }
        return gather_pool.get();
    }
#if !defined(_WIN32)
    void* anon_buf = nullptr;
    size_t anon_map_len = 0;
    bool anon_is_hugetlb = false;
    uint64_t anon_huge_bytes = 0;
    const char* ram_backing = "none";
#endif
    void (*pre_close_fn)(void*) = nullptr;
    void* pre_close_ctx = nullptr;

    void on_close(bool& locked) {
        if (pre_close_fn != nullptr) {
            void (*fn)(void*) = pre_close_fn;
            void* ctx = pre_close_ctx;
            pre_close_fn = nullptr;
            pre_close_ctx = nullptr;
            fn(ctx);
        }
        if (gather_pool) {
            gather_pool->shutdown();
            gather_pool.reset();
        }
#if !defined(_WIN32)
        if (anon_buf != nullptr) {
            if (locked && !anon_is_hugetlb) (void) ::munlock(anon_buf, anon_map_len);
            (void) ::munmap(anon_buf, anon_map_len);
            anon_buf = nullptr;
            anon_map_len = 0;
            anon_is_hugetlb = false;
            anon_huge_bytes = 0;
        }
        ram_backing = "none";
#else
        (void) locked;
#endif
    }

    bool try_open_hugepage_ram(const std::string& gguf_path, uint64_t table_offset, uint64_t need,
                               const uint8_t*& data_out, bool& faulted_out, bool& locked_out) {
#if !defined(_WIN32)
        PleAnonHugeMapping hm;
        if (!ple_try_load_hugepage_ram(gguf_path, table_offset, need, hm)) return false;
        anon_buf = hm.base;
        anon_map_len = hm.map_len;
        anon_is_hugetlb = hm.is_hugetlb;
        data_out = static_cast<const uint8_t*>(hm.base);
        faulted_out = true;
        if (hm.is_hugetlb) {
            locked_out = true;
        } else {
            struct rlimit rl {};
            if (getrlimit(RLIMIT_MEMLOCK, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY &&
                static_cast<uint64_t>(rl.rlim_cur) < static_cast<uint64_t>(hm.map_len) && rl.rlim_max > rl.rlim_cur) {
                const rlim_t room = static_cast<rlim_t>(hm.map_len) + (static_cast<rlim_t>(1) << 30);
                const rlim_t want = rl.rlim_max == RLIM_INFINITY ? room : std::min<rlim_t>(rl.rlim_max, room);
                struct rlimit up = rl;
                up.rlim_cur = want;
                if (setrlimit(RLIMIT_MEMLOCK, &up) == 0) {
                    std::fprintf(stderr, "strata: the memory this program may lock was %llu MiB; raised to %llu MiB for the PLE table\n",
                                 static_cast<unsigned long long>(rl.rlim_cur >> 20),
                                 static_cast<unsigned long long>(want >> 20));
                }
            }
            if (::mlock(hm.base, hm.map_len) == 0) {
                locked_out = true;
            } else {
                const int why = errno;
                std::fprintf(stderr, "strata: PLE hugepage RAM mlock failed (%s; raise `ulimit -l`): anonymous hugepages stay resident but unlocked\n",
                             std::strerror(why));
            }
        }
        const uint64_t post_huge = ple_measure_smaps_hugepage_bytes(hm.base, hm.map_len);
        anon_huge_bytes = (post_huge > 0) ? post_huge : hm.huge_bytes;
        ram_backing = hm.is_hugetlb ? hm.tier : ((anon_huge_bytes > 0) ? "2 MiB THP" : "4 KiB anon fallback");
        const double huge_pct = (hm.map_len > 0) ? (100.0 * static_cast<double>(anon_huge_bytes) / static_cast<double>(hm.map_len)) : 0.0;
        std::fprintf(stderr,
                     "strata: PLE table hugepage RAM backing: tier=%s, table=%.2f MiB, mapped=%.2f MiB, "
                     "AnonHugePages/Hugetlb=%.2f MiB (%.1f%%), locked=%d\n",
                     ram_backing,
                     static_cast<double>(need) / (1024.0 * 1024.0),
                     static_cast<double>(hm.map_len) / (1024.0 * 1024.0),
                     static_cast<double>(anon_huge_bytes) / (1024.0 * 1024.0),
                     huge_pct,
                     locked_out ? 1 : 0);
        return true;
#else
        (void) gguf_path; (void) table_offset; (void) need;
        (void) data_out; (void) faulted_out; (void) locked_out;
        return false;
#endif
    }
};

}  // namespace strata::agx::ple
