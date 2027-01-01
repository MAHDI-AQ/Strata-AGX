#pragma once
// include/strata/agx/async_park_pipeline.hpp - Decoupled Async Park / Evict / L3 NVMe KV Offload Pipeline
// (`STRATA_PARK_ASYNC_PIPELINE=1`, default=0).
//
// Decouples synchronous host copy, L2->L3 NVMe KV offload eviction, and multi-GiB buffer reclamation
// from the cold prefill critical path with zero extra VRAM:
//   - Atomic 8-state per-key lifecycle state machine with single-flight wait/commit & strict stop().
//   - Bounded non-blocking depth-N (default 4) L2->L3 NVMe KV offload pipeline with RAM read-through map
//     (`inflight_spill_`), low-priority background worker (`nice +10`, `IOPRIO_CLASS_BE/7`), and
//     off-thread `free_queue_` reclamation (zero foreground `munmap` TLB shootdowns).
//   - Process-wide sliding-24h NVMe TBW guard (default 200 GB/day) with clean RAM-only fallback.
//   - Cgroup-v2 + `/proc/meminfo` effective available RAM headroom & soft-watermark monitor.
//   - Runtime-CPUID-gated AVX2 non-temporal host copy (`_mm256_stream_si256` + `_mm_sfence()`,
//     write-only spans >= 256 KiB) and async `HostCopyPool` for WDDM `kv_mode==1`.
//   - Real cross-platform `SegmentPoolOs` (`LinuxSegmentPoolOs` + `WindowsSegmentPoolOs`).

#include "strata/agx/env.hpp"

#ifndef STRATA_ASYNC_PARK_PIPELINE_CPU_STANDALONE
#include "strata/core/conversation_cache.hpp"
#include "strata/core/conversation_segment_pool.hpp"
#include "strata/core/conversation_spill.hpp"
#else
#include "strata/core/conversation_segment_pool.hpp"
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace strata::agx {

// =================================================================================================
// 1. Atomic 8-State Per-Key Lifecycle State Machine & Single-Flight Coordinator
// =================================================================================================

enum class ParkKeyState : uint8_t {
    Hot        = 0,  // Active on GPU slot
    ParkingD2D = 1,  // Copying GPU slot -> VRAM ring / shadow
    ParkingD2H = 2,  // Streaming VRAM ring -> host RAM buffers
    L2Ready    = 3,  // Complete in host RAM (L2)
    SpillingL3 = 4,  // Enqueued / actively writing L2 -> L3 NVMe (RAM read-through active)
    L3Ready    = 5,  // Committed on NVMe; RAM payload queued for off-thread drop
    Evicting   = 6,  // Being reclaimed / destroyed off-thread
    Dropped    = 7,  // Terminal reclaimed/evicted state
};

inline constexpr const char* park_key_state_name_agx(ParkKeyState s) noexcept {
    switch (s) {
        case ParkKeyState::Hot:        return "HOT";
        case ParkKeyState::ParkingD2D: return "PARKING_D2D";
        case ParkKeyState::ParkingD2H: return "PARKING_D2H";
        case ParkKeyState::L2Ready:    return "L2_READY";
        case ParkKeyState::SpillingL3: return "SPILLING_L3";
        case ParkKeyState::L3Ready:    return "L3_READY";
        case ParkKeyState::Evicting:   return "EVICTING";
        case ParkKeyState::Dropped:    return "DROPPED";
    }
    return "UNKNOWN";
}

/// Validates legal lifecycle transitions across the 8-state park/evict/NVMe-offload machine.
/// Supports normal progression, mid-flight cancel/abort to Evicting/Dropped, and RAM read-through
/// promotion (SpillingL3 -> L2Ready or Hot when a queued spill is reclaimed before NVMe commit).
inline constexpr bool park_state_transition_valid_agx(ParkKeyState from, ParkKeyState to) noexcept {
    if (from == to) return false;
    switch (from) {
        case ParkKeyState::Hot:
            return to == ParkKeyState::ParkingD2D || to == ParkKeyState::ParkingD2H ||
                   to == ParkKeyState::L2Ready || to == ParkKeyState::Evicting ||
                   to == ParkKeyState::Dropped;
        case ParkKeyState::ParkingD2D:
            return to == ParkKeyState::ParkingD2H || to == ParkKeyState::L2Ready ||
                   to == ParkKeyState::Evicting || to == ParkKeyState::Dropped;
        case ParkKeyState::ParkingD2H:
            return to == ParkKeyState::L2Ready || to == ParkKeyState::SpillingL3 ||
                   to == ParkKeyState::Evicting || to == ParkKeyState::Dropped;
        case ParkKeyState::L2Ready:
            return to == ParkKeyState::Hot || to == ParkKeyState::SpillingL3 ||
                   to == ParkKeyState::Evicting || to == ParkKeyState::Dropped;
        case ParkKeyState::SpillingL3:
            return to == ParkKeyState::L3Ready || to == ParkKeyState::L2Ready ||
                   to == ParkKeyState::Hot || to == ParkKeyState::Evicting ||
                   to == ParkKeyState::Dropped;
        case ParkKeyState::L3Ready:
            return to == ParkKeyState::Hot || to == ParkKeyState::L2Ready ||
                   to == ParkKeyState::Evicting || to == ParkKeyState::Dropped;
        case ParkKeyState::Evicting:
            return to == ParkKeyState::Dropped;
        case ParkKeyState::Dropped:
            return false;  // Terminal: reuse requires a new monotonic generation via register_key().
    }
    return false;
}

/// Thread-safe per-key 8-state lifecycle registry with monotonic `gen_id`, reader pinning,
/// single-flight `wait_and_drain_key()`, and fail-closed `stop()` semantics.
/// Lock order: `commit_mu_` -> `mu_` (strictly outside any I/O or CUDA call).
class AsyncParkStateRegistry {
public:
    struct KeySnapshot {
        bool         found = false;
        uint64_t     gen_id = 0;
        ParkKeyState state = ParkKeyState::Dropped;
        uint32_t     l2_readers = 0;
        bool         committed = false;
    };

    /// Register or re-register `key` in `initial` state with a fresh monotonic `gen_id`.
    uint64_t register_key(uint64_t key, ParkKeyState initial = ParkKeyState::Hot) {
        std::lock_guard<std::mutex> lk(mu_);
        const uint64_t gen = ++next_gen_;
        auto& rec = records_[key];
        if (!rec) rec = std::make_shared<Record>();
        rec->gen_id = gen;
        rec->state.store(static_cast<uint8_t>(initial), std::memory_order_release);
        rec->l2_readers = 0;
        rec->committed = false;
        rec->aborted = false;
        cv_.notify_all();
        return gen;
    }

    /// Atomic validated state transition for `(key, expected_gen)`.
    /// If `expected_gen == 0`, matches the current generation of `key`.
    bool transition(uint64_t key, ParkKeyState from, ParkKeyState to, uint64_t expected_gen = 0) {
        if (!park_state_transition_valid_agx(from, to)) return false;
        std::lock_guard<std::mutex> lk(mu_);
        auto it = records_.find(key);
        if (it == records_.end() || !it->second) return false;
        auto& rec = *it->second;
        if (expected_gen != 0 && rec.gen_id != expected_gen) return false;
        uint8_t exp = static_cast<uint8_t>(from);
        if (!rec.state.compare_exchange_strong(exp, static_cast<uint8_t>(to), std::memory_order_acq_rel)) {
            return false;
        }
        if (to == ParkKeyState::Dropped && rec.l2_readers == 0) {
            records_.erase(it);
        }
        cv_.notify_all();
        return true;
    }

    /// Pin an L2 RAM reader on `key` (succeeds only while RAM payload is live in L2Ready/SpillingL3/L3Ready).
    bool pin_reader(uint64_t key, uint64_t expected_gen = 0) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = records_.find(key);
        if (it == records_.end() || !it->second) return false;
        auto& rec = *it->second;
        if (expected_gen != 0 && rec.gen_id != expected_gen) return false;
        const auto st = static_cast<ParkKeyState>(rec.state.load(std::memory_order_acquire));
        if (st != ParkKeyState::L2Ready && st != ParkKeyState::SpillingL3 && st != ParkKeyState::L3Ready) {
            return false;
        }
        ++rec.l2_readers;
        return true;
    }

    void unpin_reader(uint64_t key, uint64_t expected_gen = 0) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = records_.find(key);
        if (it == records_.end() || !it->second) return;
        auto& rec = *it->second;
        if (expected_gen != 0 && rec.gen_id != expected_gen) return;
        if (rec.l2_readers > 0) --rec.l2_readers;
        if (rec.l2_readers == 0) {
            if (static_cast<ParkKeyState>(rec.state.load(std::memory_order_acquire)) == ParkKeyState::Dropped) {
                records_.erase(it);
            }
            cv_.notify_all();
        }
    }

    /// Wait until all pinned L2 readers on `key` have released (or `stop()` triggers).
    bool wait_readers_zero(uint64_t key, uint64_t expected_gen = 0) {
        std::unique_lock<std::mutex> lk(mu_);
        auto it = records_.find(key);
        if (it == records_.end() || !it->second) return true;
        auto rec = it->second;
        cv_.wait(lk, [&]() {
            if (stopped_) return true;
            if (expected_gen != 0 && rec->gen_id != expected_gen) return true;
            return rec->l2_readers == 0;
        });
        return rec->l2_readers == 0 || (expected_gen != 0 && rec->gen_id != expected_gen);
    }

    /// Single-flight wait until `key` reaches at least `target_state`, invoking `commit_fn` at most
    /// once across concurrent waiters for that generation.
    /// NEVER silently returns `true` if `stop()` aborted before `target_state` was reached.
    template <class CommitFn>
    bool wait_and_drain_key(uint64_t key, ParkKeyState target_state, CommitFn&& commit_fn,
                            uint64_t expected_gen = 0) {
        std::shared_ptr<Record> rec;
        uint64_t wait_gen = expected_gen;
        {
            std::unique_lock<std::mutex> lk(mu_);
            auto it = records_.find(key);
            if (it == records_.end() || !it->second) return false;
            rec = it->second;
            if (wait_gen == 0) wait_gen = rec->gen_id;
            if (rec->gen_id != wait_gen) return false;

            auto reached = [&]() -> bool {
                const auto cur = static_cast<ParkKeyState>(rec->state.load(std::memory_order_acquire));
                return static_cast<uint8_t>(cur) >= static_cast<uint8_t>(target_state);
            };
            cv_.wait(lk, [&]() {
                return stopped_ || rec->aborted || rec->gen_id != wait_gen || reached();
            });
            if (rec->gen_id != wait_gen) return false;
            if (rec->aborted || (stopped_ && !reached())) return false;
            const auto cur = static_cast<ParkKeyState>(rec->state.load(std::memory_order_acquire));
            if (cur == ParkKeyState::Dropped && target_state != ParkKeyState::Dropped) return false;
            if (cur == ParkKeyState::Evicting &&
                static_cast<uint8_t>(target_state) < static_cast<uint8_t>(ParkKeyState::Evicting)) {
                return false;
            }
        }

        // Single-flight commit: serialize concurrent waiters for the same generation so commit_fn runs once.
        std::lock_guard<std::mutex> clk(commit_mu_);
        bool do_commit = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (rec->gen_id != wait_gen || rec->aborted) return false;
            const auto cur = static_cast<ParkKeyState>(rec->state.load(std::memory_order_acquire));
            if (stopped_ && static_cast<uint8_t>(cur) < static_cast<uint8_t>(target_state)) return false;
            if (cur == ParkKeyState::Dropped && target_state != ParkKeyState::Dropped) return false;
            if (cur == ParkKeyState::Evicting &&
                static_cast<uint8_t>(target_state) < static_cast<uint8_t>(ParkKeyState::Evicting)) {
                return false;
            }
            if (!rec->committed) {
                rec->committed = true;
                do_commit = true;
            }
        }
        if (do_commit) {
            commit_fn(key, wait_gen);
        }
        return true;
    }

    KeySnapshot snapshot(uint64_t key) const {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = records_.find(key);
        if (it == records_.end() || !it->second) return {};
        const auto& rec = *it->second;
        return KeySnapshot{
            true,
            rec.gen_id,
            static_cast<ParkKeyState>(rec.state.load(std::memory_order_acquire)),
            rec.l2_readers,
            rec.committed,
        };
    }

    /// Signal stop: wakes all waiters; any waiter whose target state was NOT reached gets `false`.
    void stop() noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        stopped_ = true;
        cv_.notify_all();
    }

    void reset() noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        stopped_ = false;
        records_.clear();
        cv_.notify_all();
    }

private:
    struct Record {
        uint64_t gen_id = 0;
        std::atomic<uint8_t> state{static_cast<uint8_t>(ParkKeyState::Hot)};
        uint32_t l2_readers = 0;
        bool committed = false;
        bool aborted = false;
    };

    mutable std::mutex commit_mu_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    bool stopped_ = false;
    uint64_t next_gen_ = 0;
    std::unordered_map<uint64_t, std::shared_ptr<Record>> records_;
};

// =================================================================================================
// 2. Cgroup-v2 + /proc/meminfo RAM Headroom & Soft-Watermark Guard
// =================================================================================================

struct RamHeadroomPaths {
    std::string meminfo_path = "/proc/meminfo";
    std::string cgroup_max_path = "/sys/fs/cgroup/memory.max";
    std::string cgroup_current_path = "/sys/fs/cgroup/memory.current";
};

struct RamHeadroomSample {
    bool     valid = false;
    uint64_t mem_available_bytes = UINT64_MAX;
    uint64_t cgroup_avail_bytes = UINT64_MAX;
    uint64_t effective_avail_bytes = UINT64_MAX;  // min(mem_available_bytes, cgroup_avail_bytes)
};

/// Reads `/proc/meminfo` (or Windows `GlobalMemoryStatusEx`) AND cgroup-v2 `memory.{max,current}`,
/// returning `effective_avail = min(MemAvailable, sat_sub(memory.max, memory.current))`.
RamHeadroomSample park_read_effective_avail_ram_agx(const RamHeadroomPaths& paths = {}) noexcept;

/// True when `effective_avail_bytes < floor_bytes + margin_bytes` (default margin = 2 GiB).
inline bool park_ram_soft_watermark_breached_agx(uint64_t effective_avail_bytes,
                                                 uint64_t floor_bytes,
                                                 uint64_t margin_bytes = uint64_t{2} << 30) noexcept {
    const uint64_t threshold = (floor_bytes > UINT64_MAX - margin_bytes)
        ? UINT64_MAX
        : (floor_bytes + margin_bytes);
    return effective_avail_bytes < threshold;
}

// =================================================================================================
// 3. Process-Wide Sliding-24h 200 GB/day NVMe TBW Guard
// =================================================================================================

class ParkTbwGuard {
public:
    static constexpr uint64_t kDefaultDailyCapBytes = 200ULL * 1000ULL * 1000ULL * 1000ULL;  // 200 GB/day

    explicit ParkTbwGuard(uint64_t daily_cap_bytes = kDefaultDailyCapBytes) noexcept
        : daily_cap_bytes_(daily_cap_bytes) {}

    static uint64_t daily_cap_bytes_from_env() noexcept;
    static uint64_t steady_seconds_now() noexcept;

    void set_daily_cap_bytes(uint64_t cap_bytes) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        daily_cap_bytes_ = cap_bytes;
    }

    uint64_t daily_cap_bytes() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return daily_cap_bytes_;
    }

    void reset_for_tests(uint64_t cap_bytes = kDefaultDailyCapBytes) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        daily_cap_bytes_ = cap_bytes;
        buckets_ = {};
        reserved_bytes_ = 0;
        denied_count_.store(0, std::memory_order_relaxed);
    }

    /// Checked BEFORE queuing non-spec L2->L3 NVMe KV offloads. Returns false on cap hit (caller falls back
    /// cleanly to RAM-only LRU eviction, never stalling and never V1 double-writing).
    bool try_reserve(uint64_t est_bytes, bool is_spec_base = false, uint64_t now_s = 0) noexcept {
        (void) is_spec_base;
        std::lock_guard<std::mutex> lk(mu_);
        if (daily_cap_bytes_ == 0ULL) return true;
        if (now_s == 0) now_s = steady_seconds_now();
        const uint64_t used = rolling_24h_bytes_locked(now_s);
        const uint64_t used_plus_res = (reserved_bytes_ > UINT64_MAX - used) ? UINT64_MAX : (used + reserved_bytes_);
        const uint64_t projected = (est_bytes > UINT64_MAX - used_plus_res) ? UINT64_MAX : (used_plus_res + est_bytes);
        if (projected > daily_cap_bytes_) {
            denied_count_.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        reserved_bytes_ += est_bytes;
        return true;
    }

    void commit(uint64_t reserved_est, uint64_t actual_written, uint64_t now_s = 0) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        if (now_s == 0) now_s = steady_seconds_now();
        reserved_bytes_ = (reserved_bytes_ >= reserved_est) ? (reserved_bytes_ - reserved_est) : 0ULL;
        if (actual_written == 0) return;
        const uint64_t cur_hr = (now_s / 3600ULL) + kHourOffset;
        auto& b = buckets_[cur_hr % 24ULL];
        if (b.hour != cur_hr) {
            b.hour = cur_hr;
            b.bytes = 0;
        }
        b.bytes += actual_written;
    }

    void release(uint64_t reserved_est) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        reserved_bytes_ = (reserved_bytes_ >= reserved_est) ? (reserved_bytes_ - reserved_est) : 0ULL;
    }

    uint64_t rolling_24h_bytes(uint64_t now_s = 0) const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return rolling_24h_bytes_locked(now_s);
    }

    uint64_t reserved_bytes() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return reserved_bytes_;
    }

    uint64_t denied_count() const noexcept {
        return denied_count_.load(std::memory_order_relaxed);
    }

private:
    static constexpr uint64_t kHourOffset = 24ULL;
    struct HourBucket {
        uint64_t hour = UINT64_MAX;
        uint64_t bytes = 0;
    };

    uint64_t rolling_24h_bytes_locked(uint64_t now_s) const noexcept {
        if (now_s == 0) now_s = steady_seconds_now();
        const uint64_t cur_hr = (now_s / 3600ULL) + kHourOffset;
        uint64_t sum = 0;
        for (const auto& b : buckets_) {
            if (cur_hr >= b.hour && (cur_hr - b.hour) < 24ULL) sum += b.bytes;
        }
        return sum;
    }

    mutable std::mutex mu_;
    uint64_t daily_cap_bytes_ = kDefaultDailyCapBytes;
    std::array<HourBucket, 24> buckets_{};
    uint64_t reserved_bytes_ = 0;
    std::atomic<uint64_t> denied_count_{0};
};

/// Process-wide sliding-24h NVMe TBW guard shared by the async NVMe KV offload pipeline.
ParkTbwGuard& park_global_tbw_guard_agx() noexcept;

// =================================================================================================
// 4. Cold-Spill Defer Policy (`STRATA_PARK_COLD_SPILL_DEFER=1`)
// =================================================================================================

/// Pure policy: defer eager foreground/disk_only L3 NVMe KV offload for cold 1-token prompts
/// (`prior_turns == 0 && max_tokens <= 1`) when `STRATA_PARK_COLD_SPILL_DEFER=1`.
inline bool park_should_defer_cold_spill_agx(int prior_turns,
                                             int64_t max_tokens,
                                             bool flag_enabled) noexcept {
    return flag_enabled && prior_turns == 0 && max_tokens <= 1;
}

inline bool park_should_defer_cold_spill_agx(int prior_turns, int64_t max_tokens) noexcept {
    return park_should_defer_cold_spill_agx(prior_turns, max_tokens, env().park_cold_spill_defer);
}

void park_note_request_turn_meta_agx(int prior_turns, int64_t max_tokens) noexcept;
bool park_should_defer_current_cold_spill_agx(bool is_disk_only) noexcept;

// =================================================================================================
// 5. Runtime-CPUID-Gated AVX2 Non-Temporal Host Copy & Async HostCopyPool (WDDM kv_mode==1)
// =================================================================================================

inline constexpr size_t kParkHostNtMinBytes = size_t{256} << 10;  // 256 KiB write-only threshold

/// Runtime CPUID check for AVX2 support (cached once).
bool park_cpu_supports_avx2_agx() noexcept;

/// Bitwise 0-ULP host copy: uses AVX2 `_mm256_stream_si256` + mandatory `_mm_sfence()` when
/// `use_nt == true`, `n >= 256 KiB`, and CPU supports AVX2; otherwise falls back to `std::memcpy`.
void park_host_copy_bytes_agx(void* dst, const void* src, size_t n, bool use_nt) noexcept;

struct AsyncHostCopySpan {
    uint8_t*       dst = nullptr;
    const uint8_t* src = nullptr;
    size_t         bytes = 0;
};

/// Off-thread host-to-host copy pool for WDDM `kv_mode==1` streamed K/V parking.
/// Request threads enqueue spans non-blockingly and fence on `join(job_id)` / `join_all()` only
/// before restoring, offloading to L3 NVMe, or overwriting a slot whose host buffers are still copying.
class AsyncHostCopyPool {
public:
    explicit AsyncHostCopyPool(int worker_threads = 4);
    ~AsyncHostCopyPool();

    AsyncHostCopyPool(const AsyncHostCopyPool&) = delete;
    AsyncHostCopyPool& operator=(const AsyncHostCopyPool&) = delete;

    /// Submit `spans` for asynchronous background copy; returns monotonic `job_id` (0 if empty).
    uint64_t submit(std::vector<AsyncHostCopySpan> spans, bool use_nt = false);

    /// Wait strictly until `job_id` completes (no-op if `job_id == 0` or already completed).
    void join(uint64_t job_id) noexcept;

    /// Wait until all submitted jobs with `id <= job_id` complete (no-op if `job_id == 0`).
    void join_up_to(uint64_t job_id) noexcept;

    /// Non-blocking check: true iff `job_id == 0` or `job_id` is no longer active.
    bool is_done(uint64_t job_id) const noexcept;

    /// Wait until all submitted host copy jobs finish.
    void join_all() noexcept;

    /// Stop background workers cleanly (joins all pending jobs first).
    void stop() noexcept;

    uint64_t submitted_count() const noexcept { return submitted_.load(std::memory_order_relaxed); }
    uint64_t completed_count() const noexcept { return completed_.load(std::memory_order_relaxed); }
    uint64_t in_flight_count() const noexcept { return in_flight_.load(std::memory_order_acquire); }

private:
    struct Job {
        uint64_t id = 0;
        bool use_nt = false;
        std::vector<AsyncHostCopySpan> spans;
        std::atomic<size_t> next_span{0};
        std::atomic<size_t> done_spans{0};
    };

    void worker_loop();

    mutable std::mutex mu_;
    std::condition_variable work_cv_;
    std::condition_variable done_cv_;
    bool stop_ = false;
    uint64_t next_job_id_ = 0;
    std::deque<std::shared_ptr<Job>> queue_;
    std::unordered_set<uint64_t> active_ids_;
    std::vector<std::thread> workers_;
    std::atomic<uint64_t> submitted_{0};
    std::atomic<uint64_t> completed_{0};
    std::atomic<uint64_t> in_flight_{0};
};

// =================================================================================================
// 6. Cross-Platform Host Slab Pool OS Backend (Linux + Windows/WDDM)
// =================================================================================================

/// Returns the platform `SegmentPoolOs` backend: `LinuxSegmentPoolOs` on Linux, real
/// `WindowsSegmentPoolOs` (`VirtualAlloc` + `DiscardVirtualMemory`) on Windows, and inert stub elsewhere.
strata::core::SegmentPoolOs& park_segment_pool_os_agx() noexcept;

/// Lowers current background thread CPU & I/O scheduling priority (`nice +10`, `IOPRIO_CLASS_BE/7`
/// on Linux; `THREAD_PRIORITY_BELOW_NORMAL` on Windows).
void park_lower_bg_worker_priority_agx() noexcept;

// =================================================================================================
// 7. Bounded Depth-N Non-Blocking L2->L3 NVMe KV Offload Pipeline + RAM Read-Through + Background free_queue_
// =================================================================================================

enum class SpillPushResult : uint8_t {
    Queued = 0,
    BackpressureFull = 1,
    ByteCapExceeded = 2,
    RamHeadroomLow = 3,
    TbwCapExceeded = 4,
    DuplicateInflight = 5,
    Stopped = 6,
};

struct AsyncSpillPipelineConfig {
    size_t   max_depth = 4;                         // STRATA_PARK_SPILL_QUEUE_DEPTH (1..16)
    uint64_t max_queue_bytes = uint64_t{4} << 30;   // STRATA_NVME_WRITE_QUEUE_MIB (4 GiB Linux / 2 GiB WSL2)
    uint64_t ram_floor_bytes = uint64_t{4} << 30;   // STRATA_NVME_HOST_RAM_FLOOR_MIB (non-zero default)
    uint64_t ram_soft_margin_bytes = uint64_t{2} << 30;
    bool     lower_worker_priority = true;
};

/// True when running under Windows/WDDM or Linux WSL2 (detected via `/proc/sys/kernel/osrelease`).
bool park_is_wsl2_host_agx() noexcept;

/// Build platform-aware default `AsyncSpillPipelineConfig` with non-zero RAM headroom floor
/// (`8192 MiB` native Linux, `4096 MiB` WSL2/Windows) and explicit byte cap (`4096 MiB` native
/// Linux, `2048 MiB` WSL2/Windows), overridable by `STRATA_NVME_WRITE_QUEUE_MIB` and
/// `STRATA_NVME_HOST_RAM_FLOOR_MIB`. When `STRATA_NVME_HOST_RAM_FLOOR_MIB` is unset and
/// `min_free_bytes > 0` with `ram_floor_bytes >= min_free_bytes`, clamps the default floor to
/// `max(2048 MiB, min_free_bytes - 1024 MiB)` so RAM-short diverts are accepted.
AsyncSpillPipelineConfig park_default_spill_pipeline_config_agx(
    bool is_wsl2_or_win = park_is_wsl2_host_agx(),
    uint64_t min_free_bytes = 0) noexcept;

/// Record `--conversation-cache-min-free-mib` (in bytes) for default async spill RAM-floor clamping.
/// Call before the first `park_async_spill_pipeline_agx()` access.
void park_set_spill_pipeline_min_free_bytes_agx(uint64_t min_free_bytes) noexcept;

struct AsyncSpillStats {
    uint64_t queued = 0;
    uint64_t completed = 0;
    uint64_t failed = 0;
    uint64_t backpressure_drops = 0;
    uint64_t byte_cap_drops = 0;
    uint64_t ram_headroom_drops = 0;
    uint64_t tbw_cap_drops = 0;
    uint64_t read_through_hits = 0;
    uint64_t cancelled_before_write = 0;
    uint64_t async_free_drops = 0;
    uint64_t queued_bytes = 0;
    size_t   inflight_entries = 0;
};

/// Bounded non-blocking L2->L3 NVMe KV offload pipeline with:
///   - O(1) `< 10 us` non-blocking `try_push()` (enforces depth cap, byte cap, cgroup RAM headroom,
///     and sliding-24h 200 GB/day TBW guard BEFORE queuing).
///   - `inflight_spill_` RAM read-through map keeping every queued/writing entry readable in RAM
///     (`l2_readers++`) with ZERO disk read on mid-flight resume.
///   - Low-priority background worker executing `write_fn` (`spill_join` -> L2 GDN materialize ->
///     LZ4 Delta V2 `O_DIRECT` write) and moving finished `ItemT` objects to `free_queue_` so
///     multi-GB `munmap` TLB shootdowns never execute on the request thread.
template <typename ItemT>
class AsyncSpillPipeline {
public:
    using WriteFn = std::function<uint64_t(ItemT&, uint64_t& actual_bytes_written)>;
    using AvailRamFn = std::function<uint64_t()>;

    struct CompletedRecord {
        uint64_t key = 0;
        uint64_t serial = 0;
    };

    /// RAII RAM read-through lease pinning `l2_readers++` so the entry stays live in RAM with
    /// zero NVMe read while the caller reads it.
    class ReadThroughLease {
    public:
        ReadThroughLease() = default;
        ReadThroughLease(AsyncSpillPipeline* owner, uint64_t key, uint64_t gen, std::shared_ptr<ItemT> item)
            : owner_(owner), key_(key), gen_(gen), item_(std::move(item)) {}
        ~ReadThroughLease() { release(); }
        ReadThroughLease(ReadThroughLease&& o) noexcept
            : owner_(std::exchange(o.owner_, nullptr)), key_(o.key_), gen_(o.gen_), item_(std::move(o.item_)) {}
        ReadThroughLease& operator=(ReadThroughLease&& o) noexcept {
            if (this != &o) {
                release();
                owner_ = std::exchange(o.owner_, nullptr);
                key_ = o.key_;
                gen_ = o.gen_;
                item_ = std::move(o.item_);
            }
            return *this;
        }
        ReadThroughLease(const ReadThroughLease&) = delete;
        ReadThroughLease& operator=(const ReadThroughLease&) = delete;

        explicit operator bool() const noexcept { return item_ != nullptr; }
        const ItemT* get() const noexcept { return item_.get(); }
        const ItemT* operator->() const noexcept { return item_.get(); }
        const ItemT& operator*() const noexcept { return *item_; }
        uint64_t key() const noexcept { return key_; }
        uint64_t gen_id() const noexcept { return gen_; }

        void release() noexcept {
            if (owner_ != nullptr) {
                owner_->release_read_through(key_, gen_);
                owner_ = nullptr;
            }
            item_.reset();
        }

    private:
        AsyncSpillPipeline* owner_ = nullptr;
        uint64_t key_ = 0;
        uint64_t gen_ = 0;
        std::shared_ptr<ItemT> item_;
    };

    explicit AsyncSpillPipeline(AsyncSpillPipelineConfig cfg = {},
                                ParkTbwGuard* tbw_guard = nullptr,
                                AvailRamFn ram_probe = nullptr)
        : cfg_(cfg),
          tbw_guard_(tbw_guard),
          ram_probe_(std::move(ram_probe)) {
        cfg_.max_depth = std::clamp<size_t>(cfg_.max_depth, 1u, 16u);
    }

    ~AsyncSpillPipeline() { stop(); }

    AsyncSpillPipeline(const AsyncSpillPipeline&) = delete;
    AsyncSpillPipeline& operator=(const AsyncSpillPipeline&) = delete;

    void configure(AsyncSpillPipelineConfig cfg, ParkTbwGuard* tbw_guard = nullptr, AvailRamFn ram_probe = nullptr) {
        std::lock_guard<std::mutex> lk(mu_);
        cfg.max_depth = std::clamp<size_t>(cfg.max_depth, 1u, 16u);
        cfg_ = cfg;
        if (tbw_guard != nullptr) tbw_guard_ = tbw_guard;
        if (ram_probe) ram_probe_ = std::move(ram_probe);
    }

    void start() {
        std::lock_guard<std::mutex> lk(mu_);
        if (running_) return;
        stop_ = false;
        running_ = true;
        worker_ = std::thread([this] { run_loop(); });
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!running_) {
                stop_ = true;
                state_reg_.stop();
                return;
            }
            stop_ = true;
        }
        state_reg_.stop();
        work_cv_.notify_all();
        done_cv_.notify_all();
        if (worker_.joinable()) worker_.join();

        std::deque<std::shared_ptr<ItemT>> drops;
        {
            std::lock_guard<std::mutex> lk(mu_);
            running_ = false;
            for (auto& kv : inflight_spill_) {
                if (kv.second && kv.second->item) drops.push_back(std::move(kv.second->item));
            }
            inflight_spill_.clear();
            for (auto& q : queue_) {
                if (q && q->tbw_reserved && tbw_guard_ != nullptr) {
                    tbw_guard_->release(q->est_bytes);
                    q->tbw_reserved = false;
                }
            }
            queue_.clear();
            queued_bytes_ = 0;
            while (!free_queue_.empty()) {
                drops.push_back(std::move(free_queue_.front()));
                free_queue_.pop_front();
            }
        }
        drops.clear();
    }

    /// Non-blocking `< 10 us` enqueue into the bounded depth-N async L2->L3 NVMe KV offload pipeline.
    SpillPushResult try_push(uint64_t key,
                             ItemT&& item,
                             uint64_t est_bytes,
                             bool is_spec_base,
                             WriteFn write_fn,
                             uint64_t now_s = 0) {
        if (!write_fn) return SpillPushResult::Stopped;
        AvailRamFn ram_probe;
        uint64_t ram_floor = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stop_) return SpillPushResult::Stopped;
            ram_probe = ram_probe_;
            ram_floor = cfg_.ram_floor_bytes;
        }
        if (ram_floor > 0) {
            const uint64_t avail = ram_probe
                ? ram_probe()
                : park_read_effective_avail_ram_agx().effective_avail_bytes;
            if (avail < ram_floor) {
                ram_headroom_drops_.fetch_add(1, std::memory_order_relaxed);
                enqueue_drop_shared(std::make_shared<ItemT>(std::move(item)));
                return SpillPushResult::RamHeadroomLow;
            }
        }

        std::unique_lock<std::mutex> lk(mu_);
        if (stop_) return SpillPushResult::Stopped;
        if (inflight_spill_.find(key) != inflight_spill_.end()) {
            return SpillPushResult::DuplicateInflight;
        }
        if (queue_.size() >= cfg_.max_depth) {
            backpressure_drops_.fetch_add(1, std::memory_order_relaxed);
            lk.unlock();
            enqueue_drop_shared(std::make_shared<ItemT>(std::move(item)));
            return SpillPushResult::BackpressureFull;
        }
        if (cfg_.max_queue_bytes > 0 &&
            (est_bytes > cfg_.max_queue_bytes ||
             queued_bytes_ > cfg_.max_queue_bytes - est_bytes)) {
            byte_cap_drops_.fetch_add(1, std::memory_order_relaxed);
            lk.unlock();
            enqueue_drop_shared(std::make_shared<ItemT>(std::move(item)));
            return SpillPushResult::ByteCapExceeded;
        }

        bool tbw_reserved = false;
        if (tbw_guard_ != nullptr) {
            if (!tbw_guard_->try_reserve(est_bytes, is_spec_base, now_s)) {
                tbw_cap_drops_.fetch_add(1, std::memory_order_relaxed);
                lk.unlock();
                enqueue_drop_shared(std::make_shared<ItemT>(std::move(item)));
                return SpillPushResult::TbwCapExceeded;
            }
            tbw_reserved = true;
        }

        if (!running_) {
            stop_ = false;
            running_ = true;
            worker_ = std::thread([this] { run_loop(); });
        }

        const uint64_t gen = state_reg_.register_key(key, ParkKeyState::L2Ready);
        (void) state_reg_.transition(key, ParkKeyState::L2Ready, ParkKeyState::SpillingL3, gen);

        auto entry = std::make_shared<InflightSpill>();
        entry->key = key;
        entry->gen_id = gen;
        entry->est_bytes = est_bytes;
        entry->is_spec_base = is_spec_base;
        entry->tbw_reserved = tbw_reserved;
        entry->item = std::make_shared<ItemT>(std::move(item));
        entry->write_fn = std::move(write_fn);

        queued_bytes_ += est_bytes;
        inflight_spill_.emplace(key, entry);
        queue_.push_back(entry);
        queued_count_.fetch_add(1, std::memory_order_relaxed);
        lk.unlock();
        work_cv_.notify_one();
        return SpillPushResult::Queued;
    }

    /// Offload multi-GB ItemT destruction to background worker `free_queue_` (0 foreground munmap).
    void enqueue_drop(ItemT&& item) {
        enqueue_drop_shared(std::make_shared<ItemT>(std::move(item)));
    }

    void enqueue_drop_shared(std::shared_ptr<ItemT> item) {
        if (!item) return;
        std::unique_lock<std::mutex> lk(mu_);
        if (stop_) {
            lk.unlock();
            item.reset();
            return;
        }
        if (!running_) {
            stop_ = false;
            running_ = true;
            worker_ = std::thread([this] { run_loop(); });
        }
        free_queue_.push_back(std::move(item));
        async_free_drops_.fetch_add(1, std::memory_order_relaxed);
        lk.unlock();
        work_cv_.notify_one();
    }

    /// Pin an entry currently queued or writing to NVMe directly from RAM (0 disk read).
    ReadThroughLease pin_read_through(uint64_t key) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = inflight_spill_.find(key);
        if (it == inflight_spill_.end() || !it->second || !it->second->item) return {};
        auto& e = *it->second;
        if (!state_reg_.pin_reader(key, e.gen_id)) return {};
        read_through_hits_.fetch_add(1, std::memory_order_relaxed);
        return ReadThroughLease(this, key, e.gen_id, e.item);
    }

    /// Scan `inflight_spill_` via `scorer(const ItemT&) -> int64_t` and take back the best entry
    /// exceeding `min_score` directly from RAM (`0` disk read).
    /// - If the best entry is still queued (not yet started writing): cancels/pops it in `< 5 us`!
    /// - If currently writing on the worker: waits ONLY for that entry, then hands back its RAM payload.
    template <class ScoreFn>
    bool take_best_read_through(ScoreFn&& scorer,
                                int64_t min_score,
                                ItemT& out_item,
                                int64_t& out_score,
                                uint64_t& out_serial) {
        out_score = 0;
        out_serial = 0;
        std::shared_ptr<InflightSpill> best;
        int64_t best_score = min_score;
        {
            std::unique_lock<std::mutex> lk(mu_);
            for (const auto& kv : inflight_spill_) {
                // Skip entries actively executing `write_fn(*item)` so `scorer` never races against
                // concurrent background mutation of `*item`.
                if (!kv.second || !kv.second->item || kv.second->taken || kv.second->writing || kv.second->done) {
                    continue;
                }
                const int64_t sc = scorer(*kv.second->item);
                if (sc > best_score) {
                    best_score = sc;
                    best = kv.second;
                }
            }
            if (!best) return false;
            best->taken = true;

            // Fast path: still queued (worker hasn't started writing yet) -> pop immediately, 0 I/O.
            if (!best->writing && !best->done) {
                for (auto qit = queue_.begin(); qit != queue_.end(); ++qit) {
                    if (qit->get() == best.get()) {
                        queue_.erase(qit);
                        break;
                    }
                }
                queued_bytes_ = (queued_bytes_ >= best->est_bytes) ? (queued_bytes_ - best->est_bytes) : 0ULL;
                if (best->tbw_reserved && tbw_guard_ != nullptr) {
                    tbw_guard_->release(best->est_bytes);
                    best->tbw_reserved = false;
                }
                inflight_spill_.erase(best->key);
                completed_records_.erase(
                    std::remove_if(completed_records_.begin(), completed_records_.end(),
                                   [k = best->key](const CompletedRecord& r) { return r.key == k; }),
                    completed_records_.end());
                (void) state_reg_.transition(best->key, ParkKeyState::SpillingL3, ParkKeyState::L2Ready, best->gen_id);
                read_through_hits_.fetch_add(1, std::memory_order_relaxed);
                cancelled_before_write_.fetch_add(1, std::memory_order_relaxed);
                lk.unlock();
                if (!state_reg_.wait_readers_zero(best->key, best->gen_id)) {
                    return false;
                }
                out_item = std::move(*best->item);
                out_score = best_score;
                out_serial = 0;
                return true;
            }

            // Active write path: wait ONLY until this specific entry finishes its write, then take from RAM.
            done_cv_.wait(lk, [&]() { return stop_ || best->done; });
            if (!best->done || !best->item) return false;
            inflight_spill_.erase(best->key);
            completed_records_.erase(
                std::remove_if(completed_records_.begin(), completed_records_.end(),
                               [k = best->key](const CompletedRecord& r) { return r.key == k; }),
                completed_records_.end());
            read_through_hits_.fetch_add(1, std::memory_order_relaxed);
            out_serial = best->serial;
            lk.unlock();
            if (!state_reg_.wait_readers_zero(best->key, best->gen_id)) {
                return false;
            }
            out_item = std::move(*best->item);
            out_score = best_score;
            return true;
        }
    }

    /// Take all completed `{key, serial}` status notifications on the serve thread (race-free).
    std::vector<CompletedRecord> take_completed_records() {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<CompletedRecord> out;
        out.swap(completed_records_);
        return out;
    }

    /// Clear queued (unwritten) items and wait for any active write + free_queue_ to drain.
    size_t clear_and_drain() {
        size_t dropped = 0;
        std::deque<std::shared_ptr<ItemT>> drops;
        {
            std::unique_lock<std::mutex> lk(mu_);
            while (!queue_.empty()) {
                auto e = queue_.front();
                queue_.pop_front();
                if (e) {
                    queued_bytes_ = (queued_bytes_ >= e->est_bytes) ? (queued_bytes_ - e->est_bytes) : 0ULL;
                    if (e->tbw_reserved && tbw_guard_ != nullptr) {
                        tbw_guard_->release(e->est_bytes);
                        e->tbw_reserved = false;
                    }
                    inflight_spill_.erase(e->key);
                    (void) state_reg_.transition(e->key, ParkKeyState::SpillingL3, ParkKeyState::Evicting, e->gen_id);
                    (void) state_reg_.transition(e->key, ParkKeyState::Evicting, ParkKeyState::Dropped, e->gen_id);
                    if (e->item) drops.push_back(std::move(e->item));
                    ++dropped;
                }
            }
            done_cv_.wait(lk, [&]() {
                return stop_ || (!active_writing_ && !active_dropping_ && free_queue_.empty());
            });
            completed_records_.clear();
        }
        drops.clear();
        return dropped;
    }

    /// Wait until all queued writes AND background `free_queue_` drops finish (for tests/shutdown).
    void wait_idle() noexcept {
        std::unique_lock<std::mutex> lk(mu_);
        done_cv_.wait(lk, [&]() {
            return stop_ || (queue_.empty() && !active_writing_ && !active_dropping_ && free_queue_.empty());
        });
    }

    AsyncParkStateRegistry& state_registry() noexcept { return state_reg_; }
    const AsyncParkStateRegistry& state_registry() const noexcept { return state_reg_; }

    AsyncSpillStats stats() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        AsyncSpillStats s{};
        s.queued = queued_count_.load(std::memory_order_relaxed);
        s.completed = completed_count_.load(std::memory_order_relaxed);
        s.failed = failed_count_.load(std::memory_order_relaxed);
        s.backpressure_drops = backpressure_drops_.load(std::memory_order_relaxed);
        s.byte_cap_drops = byte_cap_drops_.load(std::memory_order_relaxed);
        s.ram_headroom_drops = ram_headroom_drops_.load(std::memory_order_relaxed);
        s.tbw_cap_drops = tbw_cap_drops_.load(std::memory_order_relaxed);
        s.read_through_hits = read_through_hits_.load(std::memory_order_relaxed);
        s.cancelled_before_write = cancelled_before_write_.load(std::memory_order_relaxed);
        s.async_free_drops = async_free_drops_.load(std::memory_order_relaxed);
        s.queued_bytes = queued_bytes_;
        s.inflight_entries = inflight_spill_.size();
        return s;
    }

private:
    struct InflightSpill {
        uint64_t key = 0;
        uint64_t gen_id = 0;
        uint64_t est_bytes = 0;
        uint64_t serial = 0;
        bool     is_spec_base = false;
        bool     tbw_reserved = false;
        bool     writing = false;
        bool     done = false;
        bool     taken = false;
        std::shared_ptr<ItemT> item;
        WriteFn  write_fn;
    };

    void release_read_through(uint64_t key, uint64_t gen_id) noexcept {
        state_reg_.unpin_reader(key, gen_id);
    }

    void run_loop() {
        if (cfg_.lower_worker_priority) {
            park_lower_bg_worker_priority_agx();
        }
        for (;;) {
            std::shared_ptr<InflightSpill> job;
            std::deque<std::shared_ptr<ItemT>> drops;
            {
                std::unique_lock<std::mutex> lk(mu_);
                work_cv_.wait(lk, [&]() {
                    return stop_ || !queue_.empty() || !free_queue_.empty();
                });
                if (stop_) return;
                if (!free_queue_.empty()) {
                    drops.swap(free_queue_);
                    active_dropping_ = true;
                }
                if (!queue_.empty()) {
                    job = queue_.front();
                    queue_.pop_front();
                    if (job) {
                        job->writing = true;
                        active_writing_ = true;
                    }
                }
            }
            // Destroy evicted/completed items strictly outside all locks on this low-prio thread.
            if (!drops.empty()) {
                drops.clear();
                std::lock_guard<std::mutex> lk(mu_);
                active_dropping_ = false;
            }
            if (!job) {
                done_cv_.notify_all();
                continue;
            }

            uint64_t serial = 0;
            uint64_t actual_written = 0;
            try {
                if (job->write_fn && job->item) {
                    serial = job->write_fn(*job->item, actual_written);
                }
            } catch (...) {
                serial = 0;
                actual_written = 0;
            }

            if (job->tbw_reserved && tbw_guard_ != nullptr) {
                if (serial != 0) {
                    const uint64_t committed_b = (actual_written > 0) ? actual_written : job->est_bytes;
                    tbw_guard_->commit(job->est_bytes, committed_b);
                } else {
                    tbw_guard_->release(job->est_bytes);
                }
                job->tbw_reserved = false;
            }

            std::shared_ptr<ItemT> to_drop;
            {
                std::lock_guard<std::mutex> lk(mu_);
                queued_bytes_ = (queued_bytes_ >= job->est_bytes) ? (queued_bytes_ - job->est_bytes) : 0ULL;
                job->serial = serial;
                job->writing = false;
                job->done = true;
                active_writing_ = false;
                if (!job->taken) {
                    completed_records_.push_back(CompletedRecord{job->key, serial});
                }
                if (serial != 0) {
                    completed_count_.fetch_add(1, std::memory_order_relaxed);
                    (void) state_reg_.transition(job->key, ParkKeyState::SpillingL3, ParkKeyState::L3Ready, job->gen_id);
                } else {
                    failed_count_.fetch_add(1, std::memory_order_relaxed);
                }
                if (!job->taken) {
                    inflight_spill_.erase(job->key);
                    const auto cur = state_reg_.snapshot(job->key).state;
                    if (cur == ParkKeyState::L3Ready) {
                        (void) state_reg_.transition(job->key, ParkKeyState::L3Ready, ParkKeyState::Evicting, job->gen_id);
                    } else if (cur == ParkKeyState::SpillingL3) {
                        (void) state_reg_.transition(job->key, ParkKeyState::SpillingL3, ParkKeyState::Evicting, job->gen_id);
                    }
                    to_drop = std::move(job->item);
                    if (to_drop) {
                        free_queue_.push_back(std::move(to_drop));
                        async_free_drops_.fetch_add(1, std::memory_order_relaxed);
                    }
                    (void) state_reg_.transition(job->key, ParkKeyState::Evicting, ParkKeyState::Dropped, job->gen_id);
                }
            }
            done_cv_.notify_all();
        }
    }

    AsyncSpillPipelineConfig cfg_{};
    ParkTbwGuard* tbw_guard_ = nullptr;
    AvailRamFn ram_probe_;
    AsyncParkStateRegistry state_reg_;

    mutable std::mutex mu_;
    std::condition_variable work_cv_;
    std::condition_variable done_cv_;
    std::thread worker_;
    bool running_ = false;
    bool stop_ = false;
    bool active_writing_ = false;
    bool active_dropping_ = false;
    uint64_t queued_bytes_ = 0;

    std::deque<std::shared_ptr<InflightSpill>> queue_;
    std::unordered_map<uint64_t, std::shared_ptr<InflightSpill>> inflight_spill_;
    std::deque<std::shared_ptr<ItemT>> free_queue_;
    std::vector<CompletedRecord> completed_records_;

    std::atomic<uint64_t> queued_count_{0};
    std::atomic<uint64_t> completed_count_{0};
    std::atomic<uint64_t> failed_count_{0};
    std::atomic<uint64_t> backpressure_drops_{0};
    std::atomic<uint64_t> byte_cap_drops_{0};
    std::atomic<uint64_t> ram_headroom_drops_{0};
    std::atomic<uint64_t> tbw_cap_drops_{0};
    std::atomic<uint64_t> read_through_hits_{0};
    std::atomic<uint64_t> cancelled_before_write_{0};
    std::atomic<uint64_t> async_free_drops_{0};
};

// =================================================================================================
// 8. Global Engine Integration Sidecar Hooks (`generate.cpp` & `conversation_snapshot.cpp`)
// =================================================================================================

/// Global async host copy pool for WDDM `kv_mode==1` streamed K/V parking.
AsyncHostCopyPool& park_async_host_copy_pool_agx();

/// Submit host K/V copy spans asynchronously (returns monotonic job_id).
uint64_t park_async_host_copy_submit_spans_agx(std::vector<AsyncHostCopySpan> spans) noexcept;

/// Join a specific async host K/V copy job (`0` = no-op).
void park_async_host_copy_join_agx(uint64_t job_id) noexcept;

/// Join all async host K/V copy jobs with `id <= job_id` (`0` = no-op).
void park_async_host_copy_join_up_to_agx(uint64_t job_id) noexcept;

/// Non-blocking completion query for `job_id` (`0` -> true).
bool park_async_host_copy_is_done_agx(uint64_t job_id) noexcept;

/// Join all in-flight async host K/V copy jobs before restore, L3 NVMe KV offload, or slot overwrite.
void park_async_host_copy_join_all_agx() noexcept;

/// Thread-local collector tracking the highest `AsyncHostCopyPool` job ID submitted during one
/// `conversation_snapshot_save` call so `SavedConversation::host_copy_job_id` binds to it cleanly.
void park_async_host_copy_note_job_agx(uint64_t job_id) noexcept;

class ScopedParkHostCopyCollectorAgx {
public:
    ScopedParkHostCopyCollectorAgx() noexcept;
    ~ScopedParkHostCopyCollectorAgx() noexcept;
    uint64_t take_max_job_id() noexcept;
    ScopedParkHostCopyCollectorAgx(const ScopedParkHostCopyCollectorAgx&) = delete;
    ScopedParkHostCopyCollectorAgx& operator=(const ScopedParkHostCopyCollectorAgx&) = delete;

private:
    uint64_t prev_max_ = 0;
    bool prev_active_ = false;
};

/// Resolve host segment pool size (MiB), preserving full `plan_mib` (2048 MiB) on Linux when
/// `STRATA_PARK_HOST_SLAB_MIB` is unset (`0`) or smaller than `plan_mib`, while honoring explicit
/// `STRATA_PARK_SEGPOOL_MIB` overrides.
inline size_t park_resolve_segpool_mib_agx(long long env_mib, size_t plan_mib) noexcept {
    if (env_mib >= 0) return static_cast<size_t>(env_mib);
    const size_t slab_mib = static_cast<size_t>(env().park_host_slab_mib);
    if (slab_mib == 0u) return plan_mib;
#if defined(__linux__)
    return std::max(plan_mib, slab_mib);
#else
    return slab_mib;
#endif
}

/// Template adapter accepting any span struct with `{dst, src, n}` fields (e.g. `HostCopySpan`).
/// Returns the submitted monotonic `job_id` (`0` if empty).
template <typename SpanVecT>
inline uint64_t park_async_host_copy_submit_agx(const SpanVecT& spans) noexcept {
    if (spans.empty()) return 0ULL;
    constexpr size_t kChunk = size_t{4} << 20;
    std::vector<AsyncHostCopySpan> chunks;
    chunks.reserve(spans.size() * 2u);
    for (const auto& s : spans) {
        if (s.n == 0 || s.dst == nullptr || s.src == nullptr) continue;
        size_t off = 0;
        while (off < s.n) {
            const size_t piece = std::min(kChunk, s.n - off);
            chunks.push_back(AsyncHostCopySpan{s.dst + off, s.src + off, piece});
            off += piece;
        }
    }
    return park_async_host_copy_submit_spans_agx(std::move(chunks));
}

/// Submit host K/V copy spans for one `ConversationKv` layer and attach an RAII join deleter onto
/// `kv_img.pending` so destroying `kv_img` on ANY drop/evict path joins `job_id` BEFORE freeing
/// `dst[i]`, preventing background AVX2 NT/memcpy write-after-free.
template <typename ConvKvT, typename SpanVecT>
inline uint64_t park_async_host_copy_submit_kv_agx(ConvKvT& kv_img, const SpanVecT& spans) {
    const uint64_t job_id = park_async_host_copy_submit_agx(spans);
    if (job_id == 0ULL) return 0ULL;
    park_async_host_copy_note_job_agx(job_id);
    std::shared_ptr<void> prev_pending = std::move(kv_img.pending);
    try {
        kv_img.pending = std::shared_ptr<void>(
            new char,
            [job_id, prev = std::move(prev_pending)](void* p) mutable noexcept {
                park_async_host_copy_join_agx(job_id);
                prev.reset();
                delete static_cast<char*>(p);
            });
    } catch (...) {
        park_async_host_copy_join_agx(job_id);
        kv_img.pending = std::move(prev_pending);
        throw;
    }
    return job_id;
}

/// Join all in-flight `AsyncHostCopyPool` jobs associated with `img` and its `stage_images`.
template <typename SavedConvT>
inline void park_async_host_copy_join_image_agx(const SavedConvT& img) noexcept {
#ifdef STRATA_AGX_EXT
    uint64_t max_id = img.host_copy_job_id;
    for (const auto& s : img.stage_images) {
        if (s.host_copy_job_id > max_id) max_id = s.host_copy_job_id;
    }
    if (max_id != 0ULL) {
        park_async_host_copy_join_up_to_agx(max_id);
        return;
    }
#else
    (void) img;
#endif
    if (park_async_host_copy_pool_agx().in_flight_count() > 0ULL) {
        park_async_host_copy_join_all_agx();
    }
}

/// Immediately return settled KV `SegmentPool` slabs on the serve thread right before offloading
/// the rest of an evicted/unspilled `SavedConversation` to `free_queue_`.
/// SAFETY INVARIANT: NEVER clears `kv` for any stage that still has active `pending`,
/// `live_pending`, `host_copy_job_id != 0`, or any per-layer `k.pending != nullptr`!
template <typename SavedConvT>
inline size_t park_try_fast_return_settled_kv_agx(SavedConvT& victim) noexcept {
    auto clear_stage_if_settled = [](SavedConvT& s) noexcept -> size_t {
        if (s.pending != nullptr || s.live_pending != nullptr) return 0u;
#ifdef STRATA_AGX_EXT
        if (s.host_copy_job_id != 0ULL) return 0u;
#endif
        for (const auto& k : s.kv) {
            if (k.pending != nullptr) return 0u;
        }
        const size_t n = s.kv.size();
        if (n > 0u) {
            decltype(s.kv){}.swap(s.kv);
        }
        return n;
    };
    size_t cleared = clear_stage_if_settled(victim);
    for (auto& st : victim.stage_images) {
        cleared += clear_stage_if_settled(st);
    }
    return cleared;
}

/// Partition dropped checkpoints out of a multi-stage `ConversationCheckpointSplit` in lockstep,
/// moving stage-0 and every stage `0..n_st-1` part with zero byte copies while updating
/// `cs.complete` so `conversation_checkpoints_merge` restores all kept + incomplete checkpoints
/// in exact original order.
template <typename SplitT, typename Pred, typename CkptVecT, typename PartsVecT>
inline void park_partition_dropped_multistage_ckpts_agx(SplitT& cs,
                                                        Pred&& drop_pred,
                                                        CkptVecT& moved_stage0,
                                                        PartsVecT& moved_parts) {
    const size_t n_st = cs.parts.size();
    moved_parts.resize(n_st);
    const size_t n0 = cs.stage0.size();
    for (size_t k = 0; k < n_st; ++k) {
        if (cs.parts[k].size() != n0) return;  // fail safe on malformed split
    }
    std::vector<uint8_t> keep_whole(n0, uint8_t{1});
    size_t w = 0;
    for (size_t i = 0; i < n0; ++i) {
        if (drop_pred(static_cast<const typename CkptVecT::value_type&>(cs.stage0[i]))) {
            keep_whole[i] = uint8_t{0};
            moved_stage0.push_back(std::move(cs.stage0[i]));
            for (size_t k = 0; k < n_st; ++k) {
                moved_parts[k].push_back(std::move(cs.parts[k][i]));
            }
        } else {
            if (w != i) {
                cs.stage0[w] = std::move(cs.stage0[i]);
                for (size_t k = 0; k < n_st; ++k) {
                    cs.parts[k][w] = std::move(cs.parts[k][i]);
                }
            }
            ++w;
        }
    }
    cs.stage0.erase(cs.stage0.begin() + static_cast<std::ptrdiff_t>(w), cs.stage0.end());
    for (size_t k = 0; k < n_st; ++k) {
        cs.parts[k].erase(cs.parts[k].begin() + static_cast<std::ptrdiff_t>(w), cs.parts[k].end());
    }
    if (!cs.complete.empty()) {
        std::vector<bool> next_complete;
        next_complete.reserve(cs.complete.size());
        size_t wi = 0;
        for (bool is_whole : cs.complete) {
            if (!is_whole) {
                next_complete.push_back(false);
            } else {
                if (wi < n0 && keep_whole[wi] != 0u) next_complete.push_back(true);
                ++wi;
            }
        }
        cs.complete = std::move(next_complete);
    }
}

/// Join any pending async D2H and freeze all kept multi-stage checkpoints into immutable
/// ref-counted `CheckpointSharedPayload`s so snapshot capture shares them in O(1) with 0 bytes copied.
template <typename SplitT, typename JoinGdnFn, typename FreezeFn>
inline void park_freeze_kept_multistage_ckpts_agx(SplitT& cs,
                                                  JoinGdnFn&& join_gdn,
                                                  FreezeFn&& freeze_ckpt) {
    for (auto& c : cs.stage0) {
        if (!c.shared_payload) {
            if (!c.gdn.empty()) join_gdn(c.gdn.data());
            freeze_ckpt(c);
        }
    }
    for (auto& stage_vec : cs.parts) {
        for (auto& p : stage_vec) {
            if (!p.shared_payload) {
                if (!p.gdn.empty()) join_gdn(p.gdn.data());
                freeze_ckpt(p);
            }
        }
    }
}

}  // namespace strata::agx

namespace strata::core {

/// Multi-stage lockstep dropped-checkpoint partitioner (moves stage-0 and all stage parts with
/// zero byte copies and updates `cs.complete` so `conversation_checkpoints_merge` stays exact).
template <typename SplitT, typename Pred, typename CkptVecT, typename PartsVecT>
inline void conversation_checkpoints_partition_dropped(SplitT& cs,
                                                       Pred&& drop_pred,
                                                       CkptVecT& moved_stage0,
                                                       PartsVecT& moved_parts) {
    strata::agx::park_partition_dropped_multistage_ckpts_agx(
        cs, std::forward<Pred>(drop_pred), moved_stage0, moved_parts);
}

}  // namespace strata::core

namespace strata::agx {

#ifndef STRATA_ASYNC_PARK_PIPELINE_CPU_STANDALONE

#ifdef STRATA_WITH_LOOP
#define STRATA_AGX_PASS_LOOP_KEY(x) (x)
#else
#define STRATA_AGX_PASS_LOOP_KEY(x) uint64_t{0}
#endif

/// Process-wide `SavedConversation` async NVMe KV offload pipeline used when `STRATA_PARK_ASYNC_PIPELINE=1`.
AsyncSpillPipeline<strata::core::SavedConversation>& park_async_spill_pipeline_agx();

/// Sync completed `{key, serial}` records from the background NVMe offload worker into serve-thread maps.
inline void async_spill_sync_status_agx(std::unordered_map<uint64_t, uint64_t>& spill_done,
                                        std::unordered_set<uint64_t>& spill_failed) {
    auto recs = park_async_spill_pipeline_agx().take_completed_records();
    for (const auto& r : recs) {
        if (r.serial != 0) {
            spill_done[r.key] = r.serial;
            spill_failed.erase(r.key);
        } else {
            spill_failed.insert(r.key);
        }
    }
}

/// Non-blocking `evict_sink_` replacement when `STRATA_PARK_ASYNC_PIPELINE=1`.
template <typename HeldFn, typename ReadyFn, typename JoinFn, typename WriteFn>
inline void async_spill_enqueue_evicted_agx(uint64_t key,
                                            strata::core::SavedConversation&& victim,
                                            HeldFn&& spill_held,
                                            ReadyFn&& spill_ready,
                                            JoinFn&& spill_join,
                                            WriteFn&& spill_write,
                                            std::unordered_map<uint64_t, uint64_t>& spill_done,
                                            std::unordered_set<uint64_t>& spill_failed) {
    auto& pipe = park_async_spill_pipeline_agx();
    async_spill_sync_status_agx(spill_done, spill_failed);
    if (spill_held(victim) || !spill_ready(victim, "evicted from RAM")) {
        (void) park_try_fast_return_settled_kv_agx(victim);
        pipe.enqueue_drop(std::move(victim));
        return;
    }
    const uint64_t est_bytes = static_cast<uint64_t>(victim.bytes());
    auto join_cb = spill_join;
    auto write_cb = spill_write;
    const auto res = pipe.try_push(
        key,
        std::move(victim),
        est_bytes,
        /*is_spec_base=*/false,
        [join_cb = std::move(join_cb), write_cb = std::move(write_cb)](
            strata::core::SavedConversation& img, uint64_t& actual_written) -> uint64_t {
            park_async_host_copy_join_image_agx(img);
            if (!join_cb(img)) {
                std::fprintf(stderr,
                             "strata serve: conversation cache: dropping evicted snapshot after failed async copy\n");
                return 0;
            }
            const uint64_t serial = write_cb(img, "evicted from RAM, written asynchronously");
            actual_written = (serial != 0) ? static_cast<uint64_t>(img.bytes()) : 0ULL;
            return serial;
        });
    if (res != SpillPushResult::Queued) {
        std::fprintf(stderr,
                     "strata serve: conversation cache: async spill fallback to RAM-only drop (reason=%u)\n",
                     static_cast<unsigned>(res));
    }
}

/// Non-blocking `disk_only` spill replacement when `STRATA_PARK_ASYNC_PIPELINE=1`.
template <typename ReadyFn, typename JoinFn, typename WriteFn>
inline bool async_spill_enqueue_direct_agx(uint64_t key,
                                           strata::core::SavedConversation&& image,
                                           ReadyFn&& spill_ready,
                                           JoinFn&& spill_join,
                                           WriteFn&& spill_write,
                                           std::unordered_map<uint64_t, uint64_t>& spill_done,
                                           std::unordered_set<uint64_t>& spill_failed) {
    auto& pipe = park_async_spill_pipeline_agx();
    async_spill_sync_status_agx(spill_done, spill_failed);
    if (!spill_ready(image, "direct")) {
        (void) park_try_fast_return_settled_kv_agx(image);
        pipe.enqueue_drop(std::move(image));
        return false;
    }
    const uint64_t est_bytes = static_cast<uint64_t>(image.bytes());
    auto join_cb = spill_join;
    auto write_cb = spill_write;
    const auto res = pipe.try_push(
        key,
        std::move(image),
        est_bytes,
        /*is_spec_base=*/false,
        [join_cb = std::move(join_cb), write_cb = std::move(write_cb)](
            strata::core::SavedConversation& img, uint64_t& actual_written) -> uint64_t {
            park_async_host_copy_join_image_agx(img);
            if (!join_cb(img)) {
                std::fprintf(stderr,
                             "strata serve: conversation cache: skipping async direct spill after failed async copy\n");
                return 0;
            }
            const uint64_t serial = write_cb(img, "direct async");
            actual_written = (serial != 0) ? static_cast<uint64_t>(img.bytes()) : 0ULL;
            return serial;
        });
    return res == SpillPushResult::Queued;
}

/// Off-thread `spill_reclaim` freeing completed images on background `free_queue_` (zero foreground munmap).
template <typename WriterOptT>
inline size_t async_spill_reclaim_offthread_agx(WriterOptT& spill_writer,
                                                std::unordered_map<uint64_t, uint64_t>& spill_done,
                                                std::unordered_set<uint64_t>& spill_failed) {
    auto& pipe = park_async_spill_pipeline_agx();
    async_spill_sync_status_agx(spill_done, spill_failed);
    size_t n = 0;
    if (spill_writer) {
        for (auto& d : spill_writer->take_done()) {
            n += d.item.bytes();
            pipe.enqueue_drop(std::move(d.item));
        }
    }
    return n;
}

inline size_t async_spill_clear_agx() {
    return park_async_spill_pipeline_agx().clear_and_drain();
}

/// RAM read-through resume for entries currently queued/writing in `AsyncSpillPipeline` (`0` disk read).
template <typename TokenVecT, typename ImgVecT, typename SpillT>
inline bool async_spill_try_take_read_through_agx(const TokenVecT& ids,
                                                  const ImgVecT& req_imgs,
                                                  bool want_cvec,
                                                  uint64_t want_loop_key,
                                                  int64_t floor_tokens,
                                                  std::optional<strata::core::SavedConversation>& incoming,
                                                  strata::core::ConversationCache::Match& taken,
                                                  SpillT& spill) {
    auto& pipe = park_async_spill_pipeline_agx();
    strata::core::SavedConversation found;
    int64_t score = 0;
    uint64_t serial = 0;
    const bool hit = pipe.take_best_read_through(
        [&](const strata::core::SavedConversation& s) -> int64_t {
#ifdef STRATA_WITH_LOOP
            return strata::core::conversation_image_prefix(s, ids, req_imgs, want_cvec, want_loop_key).first;
#else
            (void) want_loop_key;
            return strata::core::conversation_image_prefix(s, ids, req_imgs, want_cvec).first;
#endif
        },
        floor_tokens, found, score, serial);
    if (!hit || score <= floor_tokens) return false;
    park_async_host_copy_join_image_agx(found);

#ifdef STRATA_WITH_LOOP
    const auto mi = strata::core::conversation_image_prefix(found, ids, req_imgs, want_cvec, want_loop_key);
#else
    const auto mi = strata::core::conversation_image_prefix(found, ids, req_imgs, want_cvec);
#endif
    std::string derr;
    if (!strata::core::decompress_l2_gdn_fail_closed(found, derr)) {
        std::fprintf(stderr, "strata serve: conversation cache: skipping async read-through image (%s)\n",
                     derr.c_str());
        pipe.enqueue_drop(std::move(found));
        return false;
    }
    if (serial != 0) spill.drop_serial(serial);
    std::fprintf(stderr,
                 "strata serve: conversation cache: RAM read-through hit for %zu tokens (prefix %lld, 0 disk read)\n",
                 found.live.ids.size(), static_cast<long long>(mi.first));
    incoming.emplace(std::move(found));
    taken = strata::core::ConversationCache::Match{SIZE_MAX, mi.first, mi.second, 0};
    return true;
}

#endif  // !STRATA_ASYNC_PARK_PIPELINE_CPU_STANDALONE

}  // namespace strata::agx
