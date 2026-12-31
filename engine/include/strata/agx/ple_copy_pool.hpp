#pragma once
// include/strata/agx/ple_copy_pool.hpp - Bounded Persistent CCD-Pinned Non-Temporal AVX2 PLE Copy Pool (<= 8T).
//
// Opt-in via `STRATA_PLE_GATHER_POOL=1` or `STRATA_PLE_COPY_POOL=1` (`default=0`).
// Eliminates per-chunk `std::thread` spawn/join storms in `ngram.cpp::copy_raw_rows()` and bypasses
// L1/L2/L3 write-allocate pollution via 32-byte aligned `_mm256_stream_si256` + `_mm_sfence()`.
// Thread count is strictly bounded to `<= 8` (caller + at most 7 persistent workers). On Linux,
// helper threads best-effort pin to the caller's CCD0/L3 shared CPU domain (strictly intersected
// with `sched_getaffinity`).

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#endif

#if defined(__x86_64__) || defined(_M_X64) || defined(__AVX2__)
#include <immintrin.h>
#endif

namespace strata::agx {

inline bool ple_copy_pool_enabled_agx() noexcept {
    const char* gp = std::getenv("STRATA_PLE_GATHER_POOL");
    if (gp != nullptr && gp[0] == '1' && gp[1] == '\0') return true;
    const char* cp = std::getenv("STRATA_PLE_COPY_POOL");
    return cp != nullptr && cp[0] == '1' && cp[1] == '\0';
}

namespace ple_copy_detail {

inline bool runtime_avx2_available() noexcept {
#if defined(__AVX2__)
    return true;
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDACC__)
    static const bool ok = [] {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2") != 0;
    }();
    return ok;
#else
    return false;
#endif
}

inline void prefetch_row_nta(const uint8_t* p, size_t rb) noexcept {
#if defined(_MSC_VER) && (defined(_M_IX86) || defined(_M_X64))
    _mm_prefetch(reinterpret_cast<const char*>(p), _MM_HINT_NTA);
    if (rb > 64u) _mm_prefetch(reinterpret_cast<const char*>(p + 64u), _MM_HINT_NTA);
    if (rb > 128u) _mm_prefetch(reinterpret_cast<const char*>(p + 128u), _MM_HINT_NTA);
    if (rb > 192u) _mm_prefetch(reinterpret_cast<const char*>(p + 192u), _MM_HINT_NTA);
    if (rb > 256u) _mm_prefetch(reinterpret_cast<const char*>(p + 256u), _MM_HINT_NTA);
#elif defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(p, 0, 0);
    if (rb > 64u) __builtin_prefetch(p + 64u, 0, 0);
    if (rb > 128u) __builtin_prefetch(p + 128u, 0, 0);
    if (rb > 192u) __builtin_prefetch(p + 192u, 0, 0);
    if (rb > 256u) __builtin_prefetch(p + 256u, 0, 0);
#else
    (void) p;
    (void) rb;
#endif
}

#if defined(__AVX2__) || (defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDACC__))
#if !defined(__AVX2__)
__attribute__((target("avx2")))
#endif
inline void nt_copy_bytes_avx2(uint8_t* dst, const uint8_t* src, size_t n) noexcept {
    if (n < 64u) {
        std::memcpy(dst, src, n);
        return;
    }
    const uintptr_t addr = reinterpret_cast<uintptr_t>(dst);
    const size_t lead = (32u - static_cast<size_t>(addr & 31u)) & 31u;
    if (lead > 0u) {
        std::memcpy(dst, src, lead);
        dst += lead;
        src += lead;
        n -= lead;
    }
    size_t i = 0;
    for (; i + 128u <= n; i += 128u) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u));
        const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 64u));
        const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 96u));
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i), v0);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 32u), v1);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 64u), v2);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 96u), v3);
    }
    for (; i + 32u <= n; i += 32u) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i), v);
    }
    if (i < n) {
        std::memcpy(dst + i, src + i, n - i);
    }
}

#if !defined(__AVX2__)
__attribute__((target("avx2")))
#endif
inline void nt_zero_bytes_avx2(uint8_t* dst, size_t n) noexcept {
    if (n < 64u) {
        std::memset(dst, 0, n);
        return;
    }
    const uintptr_t addr = reinterpret_cast<uintptr_t>(dst);
    const size_t lead = (32u - static_cast<size_t>(addr & 31u)) & 31u;
    if (lead > 0u) {
        std::memset(dst, 0, lead);
        dst += lead;
        n -= lead;
    }
    const __m256i z = _mm256_setzero_si256();
    size_t i = 0;
    for (; i + 128u <= n; i += 128u) {
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i), z);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 32u), z);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 64u), z);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 96u), z);
    }
    for (; i + 32u <= n; i += 32u) {
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i), z);
    }
    if (i < n) {
        std::memset(dst + i, 0, n - i);
    }
}

inline void nt_sfence() noexcept { _mm_sfence(); }
#endif

inline void copy_slice_scalar(const uint8_t* data, uint64_t n_rows, size_t rb,
                              const uint32_t* rows, size_t lo, size_t hi, uint8_t* out) noexcept {
    const size_t pf = (hi - lo) >= 64u ? 16u : 4u;
    for (size_t i = lo; i < hi; ++i) {
        if (i + pf < hi && rows[i + pf] < n_rows) {
            prefetch_row_nta(data + static_cast<size_t>(rows[i + pf]) * rb, rb);
        }
        uint8_t* o = out + i * rb;
        if (rows[i] >= n_rows) std::memset(o, 0, rb);
        else std::memcpy(o, data + static_cast<size_t>(rows[i]) * rb, rb);
    }
}

#if defined(__AVX2__) || (defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDACC__))
#if !defined(__AVX2__)
__attribute__((target("avx2")))
#endif
inline void copy_slice_avx2_nt(const uint8_t* data, uint64_t n_rows, size_t rb,
                               const uint32_t* rows, size_t lo, size_t hi, uint8_t* out) noexcept {
    const size_t pf = (hi - lo) >= 64u ? 16u : 4u;
    for (size_t i = lo; i < hi; ++i) {
        if (i + pf < hi && rows[i + pf] < n_rows) {
            prefetch_row_nta(data + static_cast<size_t>(rows[i + pf]) * rb, rb);
        }
        uint8_t* o = out + i * rb;
        if (rows[i] >= n_rows) nt_zero_bytes_avx2(o, rb);
        else nt_copy_bytes_avx2(o, data + static_cast<size_t>(rows[i]) * rb, rb);
    }
    nt_sfence();
}
#endif

#if defined(__linux__)
inline std::vector<int> parse_linux_cpu_list(const std::string& text) {
    std::vector<int> out;
    size_t pos = 0;
    while (pos < text.size()) {
        while (pos < text.size() && (text[pos] == ' ' || text[pos] == ',' || text[pos] == '\n' || text[pos] == '\r')) {
            ++pos;
        }
        if (pos >= text.size()) break;
        char* endp = nullptr;
        const long a = std::strtol(text.c_str() + pos, &endp, 10);
        if (endp == text.c_str() + pos || a < 0 || a >= CPU_SETSIZE) break;
        pos = static_cast<size_t>(endp - text.c_str());
        if (pos < text.size() && text[pos] == '-') {
            ++pos;
            const long b = std::strtol(text.c_str() + pos, &endp, 10);
            if (endp == text.c_str() + pos || b < a || b >= CPU_SETSIZE) break;
            pos = static_cast<size_t>(endp - text.c_str());
            for (long c = a; c <= b; ++c) out.push_back(static_cast<int>(c));
        } else {
            out.push_back(static_cast<int>(a));
        }
    }
    return out;
}

inline std::vector<int> detect_ccd0_cpus() {
    cpu_set_t mask;
    CPU_ZERO(&mask);
    if (::sched_getaffinity(0, sizeof(mask), &mask) != 0) return {};
    std::vector<int> allowed;
    for (int c = 0; c < CPU_SETSIZE; ++c) {
        if (CPU_ISSET(c, &mask)) allowed.push_back(c);
    }
    if (allowed.empty()) return {};
    const std::string path =
        "/sys/devices/system/cpu/cpu" + std::to_string(allowed.front()) + "/cache/index3/shared_cpu_list";
    std::ifstream f(path);
    std::vector<int> target;
    if (f) {
        std::string line;
        std::getline(f, line);
        const auto parsed = parse_linux_cpu_list(line);
        for (int c : parsed) {
            if (std::find(allowed.begin(), allowed.end(), c) != allowed.end()) target.push_back(c);
        }
    }
    if (target.empty()) {
        const size_t half = allowed.size() >= 4u ? (allowed.size() / 2u) : allowed.size();
        target.assign(allowed.begin(), allowed.begin() + static_cast<std::ptrdiff_t>(half));
    }
    std::sort(target.begin(), target.end());
    target.erase(std::unique(target.begin(), target.end()), target.end());
    return target;
}

inline void pin_worker_to_ccd(uint32_t wid, const std::vector<int>& ccd_cpus) noexcept {
    const char* env_pin = std::getenv("STRATA_PLE_COPY_POOL_PIN");
    if (env_pin != nullptr && env_pin[0] == '0' && env_pin[1] == '\0') return;
    if (ccd_cpus.empty()) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    // Pin to the CCD's L3 shared domain (or individual core when >= 8 CPUs exist in the CCD).
    if (ccd_cpus.size() >= 8u) {
        const int cpu = ccd_cpus[(wid + 1u) % ccd_cpus.size()];
        if (cpu >= 0 && cpu < CPU_SETSIZE) CPU_SET(cpu, &set);
    } else {
        for (int cpu : ccd_cpus) {
            if (cpu >= 0 && cpu < CPU_SETSIZE) CPU_SET(cpu, &set);
        }
    }
    (void) ::sched_setaffinity(0, sizeof(set), &set);
}
#endif

}  // namespace ple_copy_detail

/// Bounded persistent CCD-pinned NT AVX2 PLE row gather pool (strictly <= 8 threads total).
class PleCopyPool {
public:
    static constexpr unsigned kMaxThreads = 8u;

    static PleCopyPool& instance() {
        static PleCopyPool pool;
        return pool;
    }

    static unsigned resolved_max_threads(unsigned req_threads = 0u) noexcept {
        unsigned cap = kMaxThreads;
        if (const char* v = std::getenv("STRATA_PLE_COPY_POOL_THREADS"); v != nullptr && v[0] != '\0') {
            const int parsed = std::atoi(v);
            if (parsed > 0) cap = std::min<unsigned>(kMaxThreads, static_cast<unsigned>(parsed));
        }
        const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
        unsigned lim = std::min(cap, hw);
        if (req_threads > 0u) lim = std::min(lim, req_threads);
        return std::max(1u, lim);
    }

    static bool avx2_nt_supported() noexcept {
        return ple_copy_detail::runtime_avx2_available();
    }

    unsigned copy_rows(const uint8_t* data, uint64_t n_rows, size_t rb,
                       const uint32_t* rows, size_t n, uint8_t* out,
                       unsigned req_threads = 0u) {
        if (n == 0u || rb == 0u) return 1u;
        const bool use_nt = ple_copy_detail::runtime_avx2_available() && rb >= 64u;
        const unsigned max_thr = resolved_max_threads(req_threads);
        const unsigned n_thr = (n >= 2048u && max_thr > 1u)
            ? std::min<unsigned>(max_thr, static_cast<unsigned>((n + 255u) / 256u))
            : 1u;

        auto run_slice = [&](size_t lo, size_t hi) noexcept {
#if defined(__AVX2__) || (defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDACC__))
            if (use_nt) {
                ple_copy_detail::copy_slice_avx2_nt(data, n_rows, rb, rows, lo, hi, out);
                return;
            }
#endif
            ple_copy_detail::copy_slice_scalar(data, n_rows, rb, rows, lo, hi, out);
        };

        if (n_thr <= 1u || busy_.exchange(true, std::memory_order_acquire)) {
            run_slice(0u, n);
            dispatches_.fetch_add(1u, std::memory_order_relaxed);
            if (use_nt) nt_dispatches_.fetch_add(1u, std::memory_order_relaxed);
            return 1u;
        }
        struct BusyGuard {
            std::atomic<bool>& flag;
            ~BusyGuard() noexcept { flag.store(false, std::memory_order_release); }
        } busy_guard{busy_};

        const unsigned need_helpers = n_thr - 1u;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (workers_.size() < need_helpers) {
#if defined(__linux__)
                if (ccd_cpus_.empty()) ccd_cpus_ = ple_copy_detail::detect_ccd0_cpus();
#endif
                while (workers_.size() < need_helpers) {
                    const uint32_t wid = static_cast<uint32_t>(workers_.size());
                    workers_.emplace_back([this, wid] { worker_loop(wid); });
                }
                worker_count_.store(static_cast<unsigned>(workers_.size()), std::memory_order_release);
            }
            cur_data_ = data;
            cur_n_rows_ = n_rows;
            cur_rb_ = rb;
            cur_rows_ = rows;
            cur_n_ = n;
            cur_out_ = out;
            cur_use_nt_ = use_nt;
            cur_total_thr_ = n_thr;
            active_helpers_ = need_helpers;
            remaining_helpers_.store(need_helpers, std::memory_order_release);
            ++job_gen_;
        }
        work_cv_.notify_all();

        // Caller executes slice 0 for zero-idle latency.
        run_slice(0u, n / n_thr);

        // Wait for persistent helpers (brief spin then CV wait).
        for (int spin = 0; spin < 128 && remaining_helpers_.load(std::memory_order_acquire) != 0u; ++spin) {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
            _mm_pause();
#else
            std::this_thread::yield();
#endif
        }
        if (remaining_helpers_.load(std::memory_order_acquire) != 0u) {
            std::unique_lock<std::mutex> lk(mu_);
            done_cv_.wait(lk, [this] { return remaining_helpers_.load(std::memory_order_acquire) == 0u; });
        }

        dispatches_.fetch_add(1u, std::memory_order_relaxed);
        if (use_nt) nt_dispatches_.fetch_add(1u, std::memory_order_relaxed);
        busy_.store(false, std::memory_order_release);
        return n_thr;
    }

    unsigned worker_count() const noexcept { return worker_count_.load(std::memory_order_acquire); }
    uint64_t dispatch_count() const noexcept { return dispatches_.load(std::memory_order_relaxed); }
    uint64_t nt_dispatch_count() const noexcept { return nt_dispatches_.load(std::memory_order_relaxed); }

private:
    PleCopyPool() = default;

    ~PleCopyPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++job_gen_;
        }
        work_cv_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
        workers_.clear();
    }

    PleCopyPool(const PleCopyPool&) = delete;
    PleCopyPool& operator=(const PleCopyPool&) = delete;

    void worker_loop(uint32_t wid) {
#if defined(__linux__)
        ple_copy_detail::pin_worker_to_ccd(wid, ccd_cpus_);
#endif
        uint64_t seen_gen = 0;
        for (;;) {
            const uint8_t* data = nullptr;
            uint64_t n_rows = 0;
            size_t rb = 0;
            const uint32_t* rows = nullptr;
            size_t n = 0;
            uint8_t* out = nullptr;
            bool use_nt = false;
            unsigned total_thr = 1u;
            {
                std::unique_lock<std::mutex> lk(mu_);
                work_cv_.wait(lk, [&] {
                    return stop_ || (job_gen_ != seen_gen && wid < active_helpers_);
                });
                if (stop_) return;
                seen_gen = job_gen_;
                data = cur_data_;
                n_rows = cur_n_rows_;
                rb = cur_rb_;
                rows = cur_rows_;
                n = cur_n_;
                out = cur_out_;
                use_nt = cur_use_nt_;
                total_thr = cur_total_thr_;
            }
            const unsigned tid = wid + 1u;
            const size_t lo = (n * tid) / total_thr;
            const size_t hi = (n * (tid + 1u)) / total_thr;
#if defined(__AVX2__) || (defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDACC__))
            if (use_nt) {
                ple_copy_detail::copy_slice_avx2_nt(data, n_rows, rb, rows, lo, hi, out);
            } else {
                ple_copy_detail::copy_slice_scalar(data, n_rows, rb, rows, lo, hi, out);
            }
#else
            (void) use_nt;
            ple_copy_detail::copy_slice_scalar(data, n_rows, rb, rows, lo, hi, out);
#endif
            if (remaining_helpers_.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
                std::lock_guard<std::mutex> lk(mu_);
                done_cv_.notify_one();
            }
        }
    }

    std::atomic<bool> busy_{false};
    std::atomic<unsigned> remaining_helpers_{0u};
    std::atomic<unsigned> worker_count_{0u};
    std::atomic<uint64_t> dispatches_{0u};
    std::atomic<uint64_t> nt_dispatches_{0u};
    std::mutex mu_;
    std::condition_variable work_cv_;
    std::condition_variable done_cv_;
    std::vector<std::thread> workers_;
#if defined(__linux__)
    std::vector<int> ccd_cpus_;
#endif
    const uint8_t* cur_data_ = nullptr;
    uint64_t cur_n_rows_ = 0;
    size_t cur_rb_ = 0;
    const uint32_t* cur_rows_ = nullptr;
    size_t cur_n_ = 0;
    uint8_t* cur_out_ = nullptr;
    bool cur_use_nt_ = false;
    unsigned cur_total_thr_ = 1u;
    unsigned active_helpers_ = 0u;
    uint64_t job_gen_ = 0u;
    bool stop_ = false;
};

}  // namespace strata::agx
