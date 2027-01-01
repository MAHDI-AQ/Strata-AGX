// src/agx/core/async_park_pipeline_agx.cpp - Decoupled Async Park / Evict / L3 NVMe KV Offload Pipeline
// (`STRATA_PARK_ASYNC_PIPELINE=1`, default=0).

#include "strata/agx/async_park_pipeline.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#endif

#if defined(__linux__)
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>
#elif defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace strata::agx {

namespace {

thread_local int g_tl_prior_turns = 0;
thread_local int64_t g_tl_max_tokens = 2;  // default > 1 so defer triggers only when explicitly noted
thread_local bool g_tl_host_copy_collect_active = false;
thread_local uint64_t g_tl_host_copy_collect_max_id = 0;

bool parse_u64_file(const std::string& path, uint64_t& out, bool& is_unlimited) noexcept {
    is_unlimited = false;
    if (path.empty()) return false;
    std::ifstream f(path);
    if (!f.is_open()) return false;
    std::string tok;
    if (!(f >> tok)) return false;
    if (tok == "max") {
        is_unlimited = true;
        return true;
    }
    char* ep = nullptr;
    const unsigned long long v = std::strtoull(tok.c_str(), &ep, 10);
    if (ep == tok.c_str() || *ep != '\0') return false;
    out = static_cast<uint64_t>(v);
    return true;
}

bool parse_meminfo_avail(const std::string& path, uint64_t& out) noexcept {
    if (path.empty()) return false;
    std::FILE* f = std::fopen(path.c_str(), "r");
    if (f == nullptr) return false;
    char line[256];
    unsigned long long kb = 0;
    bool found = false;
    while (std::fgets(line, sizeof(line), f) != nullptr) {
        if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
            out = static_cast<uint64_t>(kb) * 1024ULL;
            found = true;
            break;
        }
    }
    std::fclose(f);
    return found;
}

#if defined(__x86_64__) || defined(_M_X64)
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2")))
#endif
void copy_nt_avx2_impl(uint8_t* dst, const uint8_t* src, size_t n) noexcept {
    // Copy unaligned head up to 32-byte alignment of `dst`.
    const uintptr_t addr = reinterpret_cast<uintptr_t>(dst);
    const size_t misalign = static_cast<size_t>(addr & 31u);
    size_t off = 0;
    if (misalign != 0u) {
        const size_t head = std::min(n, 32u - misalign);
        std::memcpy(dst, src, head);
        off += head;
    }
    // Stream 32-byte aligned interior (128 bytes unrolled per iteration) bypassing write-allocate cache.
    while (off + 128u <= n) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off + 32u));
        const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off + 64u));
        const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off + 96u));
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + off), v0);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + off + 32u), v1);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + off + 64u), v2);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + off + 96u), v3);
        off += 128u;
    }
    while (off + 32u <= n) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off));
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + off), v);
        off += 32u;
    }
    // Copy remaining tail bytes and issue mandatory sfence BEFORE any atomic publish.
    if (off < n) {
        std::memcpy(dst + off, src + off, n - off);
    }
    _mm_sfence();
}
#endif

#if defined(_WIN32)
class WindowsSegmentPoolOs final : public strata::core::SegmentPoolOs {
public:
    void* reserve(size_t bytes) override {
        constexpr size_t kHuge = size_t{2} << 20;
        if (bytes == 0 || bytes % kHuge != 0) return nullptr;
        return ::VirtualAlloc(nullptr, bytes, MEM_RESERVE, PAGE_READWRITE);
    }
    void unreserve(void* base, size_t) override {
        if (base != nullptr) (void) ::VirtualFree(base, 0, MEM_RELEASE);
    }
    bool commit(void* p, size_t n) override {
        if (p == nullptr || n == 0) return false;
        return ::VirtualAlloc(p, n, MEM_COMMIT, PAGE_READWRITE) != nullptr;
    }
    bool populate(void* p, size_t n) override {
        if (p == nullptr || n == 0) return false;
        if (!commit(p, n)) return false;
        // Touch one byte per 4 KiB page via atomic OR 0 so pages become resident without clobbering
        // or reading/writing past [p, p + n) when `n` is not a multiple of 4.
        auto* base = static_cast<uint8_t*>(p);
        const size_t n_pages = (n + 4095u) / 4096u;
        for (size_t i = 0; i < n_pages; ++i) {
            const size_t off = i * 4096u;
            uint8_t* page_b = base + off;
            if ((off + sizeof(LONG) <= n) &&
                ((reinterpret_cast<uintptr_t>(page_b) & (alignof(LONG) - 1u)) == 0u)) {
                (void) ::InterlockedOr(reinterpret_cast<volatile LONG*>(page_b), 0L);
            } else {
                (void) ::InterlockedOr8(reinterpret_cast<volatile char*>(page_b), 0);
            }
        }
        return true;
    }
    void release(void* p, size_t n) override {
        if (p == nullptr || n == 0) return;
        using DiscardFn = DWORD(WINAPI*)(PVOID, SIZE_T);
        static const DiscardFn discard_fn = []() noexcept -> DiscardFn {
            HMODULE k32 = ::GetModuleHandleW(L"kernel32.dll");
            if (!k32) return nullptr;
            return reinterpret_cast<DiscardFn>(::GetProcAddress(k32, "DiscardVirtualMemory"));
        }();
        if (discard_fn != nullptr && discard_fn(p, n) == ERROR_SUCCESS) return;
        (void) ::VirtualFree(p, n, MEM_DECOMMIT);
    }
};
#endif

}  // namespace

// =================================================================================================
// RAM Headroom Probe (cgroup-v2 + /proc/meminfo)
// =================================================================================================

RamHeadroomSample park_read_effective_avail_ram_agx(const RamHeadroomPaths& paths) noexcept {
    RamHeadroomSample out{};
    bool any = false;

    uint64_t mem_avail = UINT64_MAX;
    if (parse_meminfo_avail(paths.meminfo_path, mem_avail)) {
        out.mem_available_bytes = mem_avail;
        any = true;
    }
#if defined(_WIN32)
    else if (paths.meminfo_path == "/proc/meminfo") {
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof(ms);
        if (::GlobalMemoryStatusEx(&ms)) {
            out.mem_available_bytes = static_cast<uint64_t>(ms.ullAvailPhys);
            any = true;
        }
    }
#endif

    uint64_t cg_max = 0;
    uint64_t cg_cur = 0;
    bool cg_unlimited = false;
    bool cur_unlimited = false;
    if (parse_u64_file(paths.cgroup_max_path, cg_max, cg_unlimited)) {
        if (!cg_unlimited && parse_u64_file(paths.cgroup_current_path, cg_cur, cur_unlimited) && !cur_unlimited) {
            out.cgroup_avail_bytes = (cg_max > cg_cur) ? (cg_max - cg_cur) : 0ULL;
            any = true;
        }
    }

    out.valid = any;
    out.effective_avail_bytes = std::min(out.mem_available_bytes, out.cgroup_avail_bytes);
    return out;
}

// =================================================================================================
// Sliding-24h 200 GB/day TBW Guard
// =================================================================================================

uint64_t ParkTbwGuard::daily_cap_bytes_from_env() noexcept {
    const char* v = std::getenv("STRATA_PARK_NVME_TBW_CAP_GB");
    if (v == nullptr || v[0] == '\0') v = std::getenv("STRATA_NVME_TBW_HARD_GB");
    if (v != nullptr && v[0] != '\0') {
        const long long gb = std::atoll(v);
        if (gb > 0) return static_cast<uint64_t>(gb) * 1000000000ULL;
    }
    return kDefaultDailyCapBytes;
}

uint64_t ParkTbwGuard::steady_seconds_now() noexcept {
    using namespace std::chrono;
    return static_cast<uint64_t>(duration_cast<seconds>(steady_clock::now().time_since_epoch()).count());
}

ParkTbwGuard& park_global_tbw_guard_agx() noexcept {
    static ParkTbwGuard g(ParkTbwGuard::daily_cap_bytes_from_env());
    return g;
}

// =================================================================================================
// Cold-Spill Defer Thread Metadata
// =================================================================================================

void park_note_request_turn_meta_agx(int prior_turns, int64_t max_tokens) noexcept {
    g_tl_prior_turns = prior_turns;
    g_tl_max_tokens = max_tokens;
}

bool park_should_defer_current_cold_spill_agx(bool is_disk_only) noexcept {
    if (!is_disk_only) return false;
    return park_should_defer_cold_spill_agx(g_tl_prior_turns, g_tl_max_tokens);
}

// =================================================================================================
// Runtime-CPUID-Gated AVX2 Non-Temporal Copy
// =================================================================================================

bool park_cpu_supports_avx2_agx() noexcept {
    static const bool supported = []() noexcept -> bool {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        return __builtin_cpu_supports("avx2") != 0;
#elif defined(_M_X64) && defined(_MSC_VER)
        int regs[4] = {0, 0, 0, 0};
        __cpuid(regs, 0);
        if (regs[0] < 7) return false;
        __cpuidex(regs, 7, 0);
        return (regs[1] & (1 << 5)) != 0;  // EBX bit 5 = AVX2
#else
        return false;
#endif
    }();
    return supported;
}

void park_host_copy_bytes_agx(void* dst, const void* src, size_t n, bool use_nt) noexcept {
    if (n == 0 || dst == nullptr || src == nullptr) return;
#if defined(__x86_64__) || defined(_M_X64)
    if (use_nt && n >= kParkHostNtMinBytes && park_cpu_supports_avx2_agx()) {
        copy_nt_avx2_impl(static_cast<uint8_t*>(dst), static_cast<const uint8_t*>(src), n);
        return;
    }
#else
    (void) use_nt;
#endif
    std::memcpy(dst, src, n);
}

// =================================================================================================
// Low-Priority Background Thread Scheduling & Cross-Platform SegmentPoolOs
// =================================================================================================

void park_lower_bg_worker_priority_agx() noexcept {
#if defined(__linux__)
    (void) ::setpriority(PRIO_PROCESS, 0, 10);
#if defined(SYS_ioprio_set)
    // IOPRIO_WHO_PROCESS = 1, IOPRIO_CLASS_BE = 2, priority level 7 (lowest best-effort).
    constexpr int kIoprioWhoProcess = 1;
    constexpr int kIoprioClassBe = 2;
    constexpr int kIoprioShift = 13;
    constexpr int kIoprioVal = (kIoprioClassBe << kIoprioShift) | 7;
    (void) ::syscall(SYS_ioprio_set, kIoprioWhoProcess, 0, kIoprioVal);
#endif
#elif defined(_WIN32)
    (void) ::SetThreadPriority(::GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#endif
}

strata::core::SegmentPoolOs& park_segment_pool_os_agx() noexcept {
#if defined(_WIN32)
    static WindowsSegmentPoolOs win_os;
    return win_os;
#else
    return strata::core::segment_pool_os();
#endif
}

// =================================================================================================
// AsyncHostCopyPool (WDDM kv_mode==1 Off-Thread Host Copy Pool)
// =================================================================================================

AsyncHostCopyPool::AsyncHostCopyPool(int worker_threads) {
    const int n = std::clamp(worker_threads, 1, 16);
    workers_.reserve(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        workers_.emplace_back([this] { worker_loop(); });
    }
}

AsyncHostCopyPool::~AsyncHostCopyPool() {
    stop();
}

uint64_t AsyncHostCopyPool::submit(std::vector<AsyncHostCopySpan> spans, bool use_nt) {
    if (spans.empty()) return 0;
    auto job = std::make_shared<Job>();
    job->use_nt = use_nt;
    job->spans = std::move(spans);
    uint64_t id = 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (stop_) {
            // If stopped, execute synchronously to guarantee caller memory visibility.
            for (const auto& sp : job->spans) {
                park_host_copy_bytes_agx(sp.dst, sp.src, sp.bytes, use_nt);
            }
            return 0;
        }
        id = ++next_job_id_;
        job->id = id;
        active_ids_.insert(id);
        queue_.push_back(job);
        submitted_.fetch_add(1, std::memory_order_relaxed);
        in_flight_.fetch_add(1, std::memory_order_acq_rel);
    }
    work_cv_.notify_all();
    return id;
}

void AsyncHostCopyPool::join(uint64_t job_id) noexcept {
    if (job_id == 0) return;
    std::unique_lock<std::mutex> lk(mu_);
    done_cv_.wait(lk, [&]() { return active_ids_.find(job_id) == active_ids_.end(); });
}

void AsyncHostCopyPool::join_up_to(uint64_t job_id) noexcept {
    if (job_id == 0) return;
    std::unique_lock<std::mutex> lk(mu_);
    done_cv_.wait(lk, [&]() {
        for (uint64_t active_id : active_ids_) {
            if (active_id <= job_id) return false;
        }
        return true;
    });
}

bool AsyncHostCopyPool::is_done(uint64_t job_id) const noexcept {
    if (job_id == 0) return true;
    std::lock_guard<std::mutex> lk(mu_);
    return active_ids_.find(job_id) == active_ids_.end();
}

void AsyncHostCopyPool::join_all() noexcept {
    std::unique_lock<std::mutex> lk(mu_);
    done_cv_.wait(lk, [&]() { return active_ids_.empty(); });
}

void AsyncHostCopyPool::stop() noexcept {
    join_all();
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (stop_) return;
        stop_ = true;
    }
    work_cv_.notify_all();
    for (auto& th : workers_) {
        if (th.joinable()) th.join();
    }
    workers_.clear();
}

void AsyncHostCopyPool::worker_loop() {
    for (;;) {
        std::shared_ptr<Job> job;
        {
            std::unique_lock<std::mutex> lk(mu_);
            work_cv_.wait(lk, [&]() { return stop_ || !queue_.empty(); });
            if (queue_.empty()) {
                if (stop_) return;
                continue;
            }
            job = queue_.front();
        }
        const size_t total = job->spans.size();
        for (;;) {
            const size_t idx = job->next_span.fetch_add(1, std::memory_order_relaxed);
            if (idx >= total) break;
            const auto& sp = job->spans[idx];
            park_host_copy_bytes_agx(sp.dst, sp.src, sp.bytes, job->use_nt);
            const size_t finished = job->done_spans.fetch_add(1, std::memory_order_acq_rel) + 1u;
            if (finished == total) {
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    if (!queue_.empty() && queue_.front().get() == job.get()) {
                        queue_.pop_front();
                    } else {
                        for (auto it = queue_.begin(); it != queue_.end(); ++it) {
                            if (it->get() == job.get()) {
                                queue_.erase(it);
                                break;
                            }
                        }
                    }
                    active_ids_.erase(job->id);
                    in_flight_.fetch_sub(1, std::memory_order_release);
                    completed_.fetch_add(1, std::memory_order_relaxed);
                }
                done_cv_.notify_all();
                work_cv_.notify_all();
            }
        }
        // Avoid busy-spinning on a job whose spans are all claimed but whose last span is still finishing.
        if (job->done_spans.load(std::memory_order_acquire) < total) {
            std::unique_lock<std::mutex> lk(mu_);
            if (!queue_.empty() && queue_.front().get() == job.get() &&
                job->next_span.load(std::memory_order_acquire) >= total) {
                done_cv_.wait_for(lk, std::chrono::microseconds(200), [&]() {
                    return stop_ || queue_.empty() || queue_.front().get() != job.get();
                });
            }
        }
    }
}

AsyncHostCopyPool& park_async_host_copy_pool_agx() {
    static AsyncHostCopyPool* pool = []() {
        const char* v = std::getenv("STRATA_PARK_COPY_THREADS");
        const int parsed = (v != nullptr && v[0] != '\0') ? std::atoi(v) : 4;
        return new AsyncHostCopyPool(std::clamp(parsed > 0 ? parsed : 4, 1, 16));
    }();
    return *pool;
}

uint64_t park_async_host_copy_submit_spans_agx(std::vector<AsyncHostCopySpan> spans) noexcept {
    if (spans.empty()) return 0;
    const bool use_nt = env().park_host_nt_copy;
    try {
        return park_async_host_copy_pool_agx().submit(spans, use_nt);
    } catch (...) {
        for (const auto& sp : spans) {
            park_host_copy_bytes_agx(sp.dst, sp.src, sp.bytes, use_nt);
        }
        return 0;
    }
}

void park_async_host_copy_join_agx(uint64_t job_id) noexcept {
    if (job_id == 0ULL) return;
    park_async_host_copy_pool_agx().join(job_id);
}

void park_async_host_copy_join_up_to_agx(uint64_t job_id) noexcept {
    if (job_id == 0ULL) return;
    park_async_host_copy_pool_agx().join_up_to(job_id);
}

bool park_async_host_copy_is_done_agx(uint64_t job_id) noexcept {
    if (job_id == 0ULL) return true;
    return park_async_host_copy_pool_agx().is_done(job_id);
}

void park_async_host_copy_join_all_agx() noexcept {
    park_async_host_copy_pool_agx().join_all();
}

void park_async_host_copy_note_job_agx(uint64_t job_id) noexcept {
    if (job_id == 0ULL || !g_tl_host_copy_collect_active) return;
    if (job_id > g_tl_host_copy_collect_max_id) g_tl_host_copy_collect_max_id = job_id;
}

ScopedParkHostCopyCollectorAgx::ScopedParkHostCopyCollectorAgx() noexcept
    : prev_max_(g_tl_host_copy_collect_max_id),
      prev_active_(g_tl_host_copy_collect_active) {
    g_tl_host_copy_collect_active = true;
    g_tl_host_copy_collect_max_id = 0ULL;
}

ScopedParkHostCopyCollectorAgx::~ScopedParkHostCopyCollectorAgx() noexcept {
    g_tl_host_copy_collect_active = prev_active_;
    g_tl_host_copy_collect_max_id = prev_max_;
}

uint64_t ScopedParkHostCopyCollectorAgx::take_max_job_id() noexcept {
    const uint64_t id = g_tl_host_copy_collect_max_id;
    g_tl_host_copy_collect_max_id = 0ULL;
    return id;
}

bool park_is_wsl2_host_agx() noexcept {
#if defined(_WIN32)
    return true;
#elif defined(__linux__)
    static const bool is_wsl = []() noexcept -> bool {
        std::ifstream f("/proc/sys/kernel/osrelease");
        if (!f.is_open()) return false;
        std::string s;
        std::getline(f, s);
        for (char& c : s) {
            if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        }
        return s.find("microsoft") != std::string::npos || s.find("wsl") != std::string::npos;
    }();
    return is_wsl;
#else
    return false;
#endif
}

namespace {

std::atomic<uint64_t> g_spill_pipeline_min_free_bytes{0};

}  // namespace

void park_set_spill_pipeline_min_free_bytes_agx(uint64_t min_free_bytes) noexcept {
    g_spill_pipeline_min_free_bytes.store(min_free_bytes, std::memory_order_relaxed);
}

AsyncSpillPipelineConfig park_default_spill_pipeline_config_agx(bool is_wsl2_or_win,
                                                                uint64_t min_free_bytes) noexcept {
    AsyncSpillPipelineConfig cfg{};
    cfg.max_depth = static_cast<size_t>(std::clamp(env().park_spill_queue_depth, 1, 16));
    cfg.max_queue_bytes = is_wsl2_or_win ? (uint64_t{2048} << 20) : (uint64_t{4096} << 20);
    cfg.ram_floor_bytes = is_wsl2_or_win ? (uint64_t{4096} << 20) : (uint64_t{8192} << 20);
    auto parse_i64_strict = [](const char* raw, long long& out) noexcept -> bool {
        if (raw == nullptr || raw[0] == '\0') return false;
        while (*raw == ' ' || *raw == '\t') ++raw;
        if (*raw == '\0') return false;
        char* end = nullptr;
        errno = 0;
        const long long val = std::strtoll(raw, &end, 10);
        if (end == raw || errno == ERANGE) return false;
        while (*end == ' ' || *end == '\t') ++end;
        if (*end != '\0') return false;
        out = val;
        return true;
    };
    if (const char* v = std::getenv("STRATA_NVME_WRITE_QUEUE_MIB"); v != nullptr && v[0] != '\0') {
        long long mib = 0;
        if (parse_i64_strict(v, mib) && mib > 0) cfg.max_queue_bytes = static_cast<uint64_t>(mib) << 20;
    }
    bool explicit_ram_floor = false;
    if (const char* vf = std::getenv("STRATA_NVME_HOST_RAM_FLOOR_MIB"); vf != nullptr && vf[0] != '\0') {
        long long mib = 0;
        if (parse_i64_strict(vf, mib) && mib >= 0) {
            cfg.ram_floor_bytes = static_cast<uint64_t>(mib) << 20;
            explicit_ram_floor = true;
        }
    }
    if (!explicit_ram_floor && min_free_bytes > 0 && cfg.ram_floor_bytes >= min_free_bytes) {
        constexpr uint64_t kMinClampFloor = uint64_t{2048} << 20;
        constexpr uint64_t kHeadroomMargin = uint64_t{1024} << 20;
        const uint64_t prev_bytes = cfg.ram_floor_bytes;
        const uint64_t target_bytes = (min_free_bytes > kHeadroomMargin) ? (min_free_bytes - kHeadroomMargin) : 0ULL;
        cfg.ram_floor_bytes = std::max(kMinClampFloor, target_bytes);
        if (cfg.ram_floor_bytes != prev_bytes) {
            std::fprintf(stderr,
                         "[strata-agx] async_spill: ram_floor_mib clamped %llu -> %llu (conversation_cache_min_free_mib=%llu)\n",
                         static_cast<unsigned long long>(prev_bytes >> 20),
                         static_cast<unsigned long long>(cfg.ram_floor_bytes >> 20),
                         static_cast<unsigned long long>(min_free_bytes >> 20));
        }
    }
    return cfg;
}

#ifndef STRATA_ASYNC_PARK_PIPELINE_CPU_STANDALONE
AsyncSpillPipeline<strata::core::SavedConversation>& park_async_spill_pipeline_agx() {
    static AsyncSpillPipeline<strata::core::SavedConversation>* pipe = []() {
        const AsyncSpillPipelineConfig cfg = park_default_spill_pipeline_config_agx(
            park_is_wsl2_host_agx(), g_spill_pipeline_min_free_bytes.load(std::memory_order_relaxed));
        return new AsyncSpillPipeline<strata::core::SavedConversation>(cfg, &park_global_tbw_guard_agx());
    }();
    return *pipe;
}
#endif

}  // namespace strata::agx
