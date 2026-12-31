#pragma once

#include "strata/core/conversation_cache.hpp"
#include "strata/agx/merkle_cursor.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::core {

/// Pre-allocated pinned host staging ring for async slot parking.
/// Avoids per-park cudaHostAlloc/cudaFreeHost (or mmap/munmap) stalls; slots recycle via RAII custom deleter.
class PinnedParkStagingRing : public std::enable_shared_from_this<PinnedParkStagingRing> {
public:
    using AllocFn = std::function<void*(size_t)>;
    using FreeFn = std::function<void(void*, size_t)>;

    struct Slot {
        void* ptr = nullptr;
        size_t cap = 0;
        size_t used = 0;
    };

    PinnedParkStagingRing(size_t max_slots, size_t slot_bytes,
                          AllocFn alloc_fn = nullptr, FreeFn free_fn = nullptr)
        : max_slots_(max_slots),
          slot_bytes_(slot_bytes),
          alloc_fn_(alloc_fn ? std::move(alloc_fn) : default_alloc),
          free_fn_(free_fn ? std::move(free_fn) : default_free) {}

    ~PinnedParkStagingRing() {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto& s : free_) {
            if (s && s->ptr) free_fn_(s->ptr, s->cap);
        }
        free_.clear();
    }

    PinnedParkStagingRing(const PinnedParkStagingRing&) = delete;
    PinnedParkStagingRing& operator=(const PinnedParkStagingRing&) = delete;

    std::shared_ptr<Slot> acquire(size_t need_bytes) {
        std::unique_ptr<Slot> s;
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (size_t i = free_.size(); i-- > 0;) {
                if (free_[i] && free_[i]->cap >= need_bytes) {
                    s = std::move(free_[i]);
                    free_.erase(free_.begin() + static_cast<std::ptrdiff_t>(i));
                    reuses_.fetch_add(1, std::memory_order_relaxed);
                    break;
                }
            }
        }
        if (!s) {
            const size_t alloc_sz = std::max(need_bytes, slot_bytes_);
            if (alloc_sz == 0) return nullptr;
            void* p = alloc_fn_(alloc_sz);
            if (!p) return nullptr;
            s = std::make_unique<Slot>();
            s->ptr = p;
            s->cap = alloc_sz;
            allocs_.fetch_add(1, std::memory_order_relaxed);
        }
        s->used = need_bytes;
        Slot* raw = s.release();
        std::weak_ptr<PinnedParkStagingRing> wp = weak_from_this();
        FreeFn ffn = free_fn_;
        return std::shared_ptr<Slot>(raw, [wp, ffn](Slot* sp) noexcept {
            if (!sp) return;
            if (auto ring = wp.lock()) {
                ring->release(std::unique_ptr<Slot>(sp));
            } else {
                if (sp->ptr) ffn(sp->ptr, sp->cap);
                delete sp;
            }
        });
    }

    size_t free_count() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return free_.size();
    }
    uint64_t alloc_count() const noexcept { return allocs_.load(std::memory_order_relaxed); }
    uint64_t reuse_count() const noexcept { return reuses_.load(std::memory_order_relaxed); }

private:
    static void* default_alloc(size_t n) {
        return std::malloc(n);
    }
    static void default_free(void* p, size_t) {
        std::free(p);
    }

    void release(std::unique_ptr<Slot> s) noexcept {
        if (!s) return;
        s->used = 0;
        std::unique_ptr<Slot> overflow;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (free_.size() < max_slots_) {
                free_.push_back(std::move(s));
                return;
            }
            overflow = std::move(s);
        }
        if (overflow && overflow->ptr) free_fn_(overflow->ptr, overflow->cap);
    }

    size_t max_slots_;
    size_t slot_bytes_;
    AllocFn alloc_fn_;
    FreeFn free_fn_;
    mutable std::mutex mu_;
    std::vector<std::unique_ptr<Slot>> free_;
    std::atomic<uint64_t> allocs_{0};
    std::atomic<uint64_t> reuses_{0};
};

/// Background park assembly + async eviction worker with inflight_parks_ read-through map.
/// Threading contract:
/// - Main thread stages GPU D2H data (fenced by ev_stage_done before slot reuse) and calls submit_park().
/// - Worker thread runs builder_fn() off the main thread, publishes completed SavedConversation to ready_parks_,
///   and destroys evicted SavedConversation shared_ptrs in free_queue_ (zero munmap stall on main thread).
/// - Main thread calls drain_ready() / wait_and_drain_key() / wait_and_drain_prefix() before ConversationCache
///   lookups so immediate Phase C rehydrates never miss and ConversationCache remains single-writer race-free.
class AsyncParkWorker {
public:
    struct CompletedPark {
        uint64_t job_id = 0;
        std::string nvme_key;
        std::shared_ptr<SavedConversation> conv;
        size_t held = 0;
        int64_t turn_k_pos = 0;
    };

    AsyncParkWorker() = default;

    ~AsyncParkWorker() { stop(); }

    AsyncParkWorker(const AsyncParkWorker&) = delete;
    AsyncParkWorker& operator=(const AsyncParkWorker&) = delete;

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
            if (!running_) return;
            stop_ = true;
        }
        work_cv_.notify_all();
        done_cv_.notify_all();
        if (worker_.joinable()) worker_.join();
        std::deque<CompletedPark> rem_ready;
        std::deque<std::shared_ptr<SavedConversation>> rem_drops;
        std::deque<PendingJob> rem_jobs;
        std::deque<PendingNvmeWrite> rem_writes;
        {
            std::lock_guard<std::mutex> lk(mu_);
            running_ = false;
            inflight_parks_.clear();
            inflight_by_key_.clear();
            rem_jobs.swap(jobs_);
            rem_writes.swap(write_queue_);
            queued_write_bytes_ = 0;
            spec_base_writes_.clear();
            spec_base_order_.clear();
            rem_ready.swap(ready_parks_);
            rem_drops.swap(free_queue_);
        }
        rem_jobs.clear();
        rem_writes.clear();
        rem_ready.clear();
        rem_drops.clear();
    }

    using AvailRamFn = std::function<uint64_t()>;
    static constexpr uint32_t kMaxSpeculativeBaseWritesPerSession = 2u;  // Bounded O(1) cap (<= 2 per session)
    static constexpr size_t   kMaxTrackedSpecBaseSessions         = 4096u;

    void set_write_queue_budget(uint64_t max_bytes, uint64_t host_ram_floor_bytes = 0) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        max_write_queue_bytes_ = max_bytes;
        host_ram_floor_bytes_ = host_ram_floor_bytes;
    }

    void set_avail_ram_probe(AvailRamFn fn) {
        std::lock_guard<std::mutex> lk(mu_);
        avail_ram_fn_ = std::move(fn);
    }

    static uint64_t default_avail_ram_bytes() noexcept {
#if !defined(_WIN32)
        FILE* f = std::fopen("/proc/meminfo", "r");
        if (!f) return UINT64_MAX;
        char line[256];
        unsigned long long avail_kb = 0;
        while (std::fgets(line, sizeof(line), f)) {
            if (std::sscanf(line, "MemAvailable: %llu kB", &avail_kb) == 1) {
                std::fclose(f);
                return static_cast<uint64_t>(avail_kb) * 1024ULL;
            }
        }
        std::fclose(f);
#endif
        return UINT64_MAX;
    }

    /// Enqueue a bounded background NVMe persist write (never called synchronously on active BDONE).
    /// Returns false (non-blocking RAM-only fallback) when write_queue_ exceeds hard byte cap, host
    /// available RAM drops below floor, or speculative base writes for `session_key` exceed 2.
    bool enqueue_nvme_write(std::string session_key,
                            uint64_t est_bytes,
                            bool is_spec_base,
                            std::function<void()> write_fn) {
        if (!write_fn) return false;
        uint64_t avail_ram = UINT64_MAX;
        AvailRamFn probe;
        uint64_t floor_bytes = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stop_) return false;
            probe = avail_ram_fn_;
            floor_bytes = host_ram_floor_bytes_;
        }
        if (floor_bytes > 0) {
            avail_ram = probe ? probe() : default_avail_ram_bytes();
            if (avail_ram < floor_bytes) {
                queue_dropped_.fetch_add(1, std::memory_order_relaxed);
                return false;
            }
        }
        std::unique_lock<std::mutex> lk(mu_);
        if (stop_) return false;
        if (max_write_queue_bytes_ > 0 &&
            (est_bytes > max_write_queue_bytes_ ||
             queued_write_bytes_ > max_write_queue_bytes_ - est_bytes)) {
            queue_dropped_.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        if (is_spec_base) {
            if (session_key.empty()) {
                spec_base_dropped_.fetch_add(1, std::memory_order_relaxed);
                return false;
            }
            auto it = spec_base_writes_.find(session_key);
            if (it != spec_base_writes_.end()) {
                if (it->second >= kMaxSpeculativeBaseWritesPerSession) {
                    spec_base_dropped_.fetch_add(1, std::memory_order_relaxed);
                    return false;
                }
                ++it->second;
            } else {
                while (spec_base_writes_.size() >= kMaxTrackedSpecBaseSessions && !spec_base_order_.empty()) {
                    spec_base_writes_.erase(spec_base_order_.front());
                    spec_base_order_.pop_front();
                }
                spec_base_writes_.emplace(session_key, 1u);
                spec_base_order_.push_back(session_key);
            }
        }
        if (!running_) {
            stop_ = false;
            running_ = true;
            worker_ = std::thread([this] { run_loop(); });
        }
        queued_write_bytes_ += est_bytes;
        write_queue_.push_back(PendingNvmeWrite{std::move(session_key), est_bytes, is_spec_base, std::move(write_fn)});
        nvme_writes_enqueued_.fetch_add(1, std::memory_order_relaxed);
        lk.unlock();
        work_cv_.notify_one();
        return true;
    }

    uint64_t queued_write_bytes() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return queued_write_bytes_;
    }
    size_t write_queue_size() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return write_queue_.size();
    }
    uint64_t queue_dropped_count() const noexcept { return queue_dropped_.load(std::memory_order_relaxed); }
    uint64_t spec_base_dropped_count() const noexcept { return spec_base_dropped_.load(std::memory_order_relaxed); }
    uint64_t nvme_writes_enqueued() const noexcept { return nvme_writes_enqueued_.load(std::memory_order_relaxed); }
    uint64_t nvme_writes_completed() const noexcept { return nvme_writes_completed_.load(std::memory_order_relaxed); }

    /// Wait for all queued and active background NVMe writes WITHOUT discarding `ready_parks_`.
    /// Returns the number of NVMe writes completed while waiting.
    size_t flush_nvme_writes() noexcept {
        std::unique_lock<std::mutex> lk(mu_);
        const uint64_t before = nvme_writes_completed_.load(std::memory_order_relaxed);
        done_cv_.wait(lk, [&]() {
            return stop_ || (write_queue_.empty() && !active_nvme_write_);
        });
        const uint64_t after = nvme_writes_completed_.load(std::memory_order_relaxed);
        return (after >= before) ? static_cast<size_t>(after - before) : 0u;
    }

    /// Wait for ALL in-flight park jobs and queued NVMe writes (strictly for NVME_FLUSH_ALL / idle / shutdown).
    template <class CommitFn>
    size_t flush_all(CommitFn&& commit_fn) {
        {
            std::unique_lock<std::mutex> lk(mu_);
            done_cv_.wait(lk, [&]() {
                if (stop_) return true;
                for (const auto& kv : inflight_parks_) {
                    if (!kv.second.done) return false;
                }
                return jobs_.empty() && write_queue_.empty() && !active_nvme_write_;
            });
        }
        return drain_ready(std::forward<CommitFn>(commit_fn));
    }

    bool running() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return running_;
    }

    /// Submit a staged async park job. Registers immediately in inflight_parks_ before returning.
    uint64_t submit_park(std::string nvme_key,
                         std::vector<int32_t> ids,
                         int64_t turn_k_pos,
                         size_t held,
                         std::function<std::shared_ptr<SavedConversation>()> build_fn) {
        std::unique_lock<std::mutex> lk(mu_);
        if (stop_) return 0;
        if (!running_) {
            stop_ = false;
            running_ = true;
            worker_ = std::thread([this] { run_loop(); });
        }
        const uint64_t id = ++next_job_id_;
        InflightEntry entry;
        entry.job_id = id;
        entry.nvme_key = nvme_key;
        entry.ids = std::move(ids);
        entry.turn_k_pos = turn_k_pos;
        entry.done = false;
        inflight_parks_.emplace(id, std::move(entry));
        if (!nvme_key.empty()) {
            inflight_by_key_[nvme_key].push_back(id);
        }
        PendingJob job;
        job.job_id = id;
        job.nvme_key = std::move(nvme_key);
        job.turn_k_pos = turn_k_pos;
        job.held = held;
        job.build_fn = std::move(build_fn);
        jobs_.push_back(std::move(job));
        submitted_.fetch_add(1, std::memory_order_relaxed);
        lk.unlock();
        work_cv_.notify_one();
        return id;
    }

    /// Offload evicted SavedConversation destruction (munmap TLB shootdowns) to park_worker.
    void enqueue_drop(std::shared_ptr<SavedConversation> victim) {
        if (!victim) return;
        std::unique_lock<std::mutex> lk(mu_);
        if (stop_ || !running_) {
            lk.unlock();
            victim.reset();
            return;
        }
        free_queue_.push_back(std::move(victim));
        async_drops_.fetch_add(1, std::memory_order_relaxed);
        lk.unlock();
        work_cv_.notify_one();
    }

    /// True if any park matching `nvme_key` is currently in flight or awaiting commit.
    bool has_inflight_key(const std::string& nvme_key) const {
        if (nvme_key.empty()) return false;
        std::lock_guard<std::mutex> lk(mu_);
        auto it = inflight_by_key_.find(nvme_key);
        return it != inflight_by_key_.end() && !it->second.empty();
    }

    size_t inflight_count() const {
        std::lock_guard<std::mutex> lk(mu_);
        return inflight_parks_.size();
    }

    uint64_t submitted_count() const noexcept { return submitted_.load(std::memory_order_relaxed); }
    uint64_t completed_count() const noexcept { return completed_.load(std::memory_order_relaxed); }
    uint64_t async_drop_count() const noexcept { return async_drops_.load(std::memory_order_relaxed); }
    uint64_t read_through_hits() const noexcept { return read_through_hits_.load(std::memory_order_relaxed); }

    /// Non-blocking drain of all completed parks into main-thread ConversationCache via `commit_fn`.
    /// Serialized under `commit_mu_` for single-flight commit safety across concurrent waiters.
    template <class CommitFn>
    size_t drain_ready(CommitFn&& commit_fn) {
        std::lock_guard<std::mutex> clk(commit_mu_);
        std::deque<CompletedPark> local;
        {
            std::lock_guard<std::mutex> lk(mu_);
            local.swap(ready_parks_);
            for (const auto& item : local) erase_inflight_locked(item.job_id);
        }
        for (auto& item : local) {
            if (item.conv) commit_fn(std::move(item));
        }
        return local.size();
    }

    /// Read-through fence for nvme_key: if a matching park is in flight, wait ONLY until it finishes
    /// and commit it immediately into ConversationCache so rehydrates never miss.
    /// Single-flight commit: concurrent callers serialize cleanly; returns false if `stop()` aborted
    /// before all awaited jobs finished (never silently reports true while dropping an awaited entry).
    template <class CommitFn>
    bool wait_and_drain_key(const std::string& nvme_key, CommitFn&& commit_fn) {
        if (nvme_key.empty()) return false;
        bool matched = false;
        bool aborted_on_stop = false;
        {
            std::unique_lock<std::mutex> lk(mu_);
            std::vector<uint64_t> wait_ids;
            if (auto it = inflight_by_key_.find(nvme_key); it != inflight_by_key_.end() && !it->second.empty()) {
                matched = true;
                wait_ids = it->second;
            }
            if (!wait_ids.empty()) {
                auto all_done = [&]() -> bool {
                    for (uint64_t jid : wait_ids) {
                        auto eit = inflight_parks_.find(jid);
                        if (eit != inflight_parks_.end() && !eit->second.done) return false;
                    }
                    return true;
                };
                done_cv_.wait(lk, [&]() { return stop_ || all_done(); });
                if (stop_ && !all_done()) {
                    aborted_on_stop = true;
                }
            }
        }
        if (aborted_on_stop) return false;
        if (matched) {
            read_through_hits_.fetch_add(1, std::memory_order_relaxed);
            drain_ready(std::forward<CommitFn>(commit_fn));
        }
        return matched;
    }

    /// Read-through fence for prefix match: waits only if any in-flight park shares a non-trivial
    /// prefix (>= min_match_tokens) with `req_ids`, using AVX2 MerkleCursor exact comparison.
    /// Returns false if `stop()` aborted before awaited jobs completed.
    template <class CommitFn>
    bool wait_and_drain_prefix(const int32_t* req_ids, size_t req_n,
                               size_t min_match_tokens, CommitFn&& commit_fn) {
        if (req_ids == nullptr || req_n == 0) return false;
        std::vector<uint64_t> wait_ids;
        bool aborted_on_stop = false;
        {
            std::unique_lock<std::mutex> lk(mu_);
            for (const auto& kv : inflight_parks_) {
                const auto& e = kv.second;
                if (e.ids.empty()) continue;
                const size_t lim = std::min(e.ids.size(), req_n);
                const size_t lcp = merkle_cursor_mismatch_i32(e.ids.data(), req_ids, lim);
                const bool covers = (lcp >= min_match_tokens) ||
                                    (e.turn_k_pos > 0 && lcp >= static_cast<size_t>(e.turn_k_pos));
                if (covers) wait_ids.push_back(kv.first);
            }
            if (!wait_ids.empty()) {
                auto all_done = [&]() -> bool {
                    for (uint64_t jid : wait_ids) {
                        auto it = inflight_parks_.find(jid);
                        if (it != inflight_parks_.end() && !it->second.done) return false;
                    }
                    return true;
                };
                done_cv_.wait(lk, [&]() { return stop_ || all_done(); });
                if (stop_ && !all_done()) {
                    aborted_on_stop = true;
                }
            }
        }
        if (aborted_on_stop) return false;
        if (!wait_ids.empty()) {
            read_through_hits_.fetch_add(1, std::memory_order_relaxed);
            drain_ready(std::forward<CommitFn>(commit_fn));
            return true;
        }
        return false;
    }

    /// Wait for ALL in-flight park jobs and commit them cleanly.
    template <class CommitFn>
    size_t drain_all(CommitFn&& commit_fn) {
        {
            std::unique_lock<std::mutex> lk(mu_);
            done_cv_.wait(lk, [&]() {
                if (stop_) return true;
                for (const auto& kv : inflight_parks_) {
                    if (!kv.second.done) return false;
                }
                return jobs_.empty();
            });
        }
        return drain_ready(std::forward<CommitFn>(commit_fn));
    }

private:
    struct InflightEntry {
        uint64_t job_id = 0;
        std::string nvme_key;
        std::vector<int32_t> ids;
        int64_t turn_k_pos = 0;
        bool done = false;
    };

    struct PendingJob {
        uint64_t job_id = 0;
        std::string nvme_key;
        int64_t turn_k_pos = 0;
        size_t held = 0;
        std::function<std::shared_ptr<SavedConversation>()> build_fn;
    };

    struct PendingNvmeWrite {
        std::string session_key;
        uint64_t est_bytes = 0;
        bool is_spec_base = false;
        std::function<void()> write_fn;
    };

    void erase_inflight_locked(uint64_t job_id) {
        auto it = inflight_parks_.find(job_id);
        if (it == inflight_parks_.end()) return;
        const std::string key = it->second.nvme_key;
        inflight_parks_.erase(it);
        if (!key.empty()) {
            auto kit = inflight_by_key_.find(key);
            if (kit != inflight_by_key_.end()) {
                auto& vec = kit->second;
                vec.erase(std::remove(vec.begin(), vec.end(), job_id), vec.end());
                if (vec.empty()) inflight_by_key_.erase(kit);
            }
        }
    }

    void run_loop() {
        for (;;) {
            PendingJob job;
            bool has_job = false;
            PendingNvmeWrite nwrite;
            bool has_nwrite = false;
            std::deque<std::shared_ptr<SavedConversation>> drops;
            {
                std::unique_lock<std::mutex> lk(mu_);
                work_cv_.wait(lk, [&]() {
                    return stop_ || !jobs_.empty() || !write_queue_.empty() || !free_queue_.empty();
                });
                // Check stop_ BEFORE dequeuing new jobs_/write_queue_ items so stop() returns
                // immediately without blocking on a multi-GiB backlog.
                if (stop_) return;
                if (!free_queue_.empty()) drops.swap(free_queue_);
                if (!jobs_.empty()) {
                    job = std::move(jobs_.front());
                    jobs_.pop_front();
                    has_job = true;
                } else if (!write_queue_.empty()) {
                    nwrite = std::move(write_queue_.front());
                    write_queue_.pop_front();
                    active_nvme_write_ = true;
                    has_nwrite = true;
                }
            }
            // Destroy evicted victims completely outside the lock (0 main-thread munmap stall).
            drops.clear();
            if (has_nwrite) {
                try {
                    if (nwrite.write_fn) nwrite.write_fn();
                } catch (...) {
                }
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    queued_write_bytes_ = (queued_write_bytes_ >= nwrite.est_bytes)
                        ? (queued_write_bytes_ - nwrite.est_bytes)
                        : 0ULL;
                    active_nvme_write_ = false;
                    nvme_writes_completed_.fetch_add(1, std::memory_order_relaxed);
                }
                done_cv_.notify_all();
                continue;
            }
            if (!has_job) continue;

            std::shared_ptr<SavedConversation> conv;
            try {
                if (job.build_fn) conv = job.build_fn();
            } catch (...) {
                conv.reset();
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (conv) {
                    ready_parks_.push_back(CompletedPark{
                        job.job_id, std::move(job.nvme_key), std::move(conv), job.held, job.turn_k_pos});
                    auto it = inflight_parks_.find(job.job_id);
                    if (it != inflight_parks_.end()) it->second.done = true;
                } else {
                    erase_inflight_locked(job.job_id);
                }
                completed_.fetch_add(1, std::memory_order_relaxed);
            }
            done_cv_.notify_all();
        }
    }

    mutable std::mutex commit_mu_;  // Lock order: commit_mu_ -> mu_ (single-flight commit serialization)
    mutable std::mutex mu_;
    std::condition_variable work_cv_;
    std::condition_variable done_cv_;
    std::thread worker_;
    bool running_ = false;
    bool stop_ = false;
    uint64_t next_job_id_ = 0;
    std::deque<PendingJob> jobs_;
    std::deque<PendingNvmeWrite> write_queue_;
    std::deque<CompletedPark> ready_parks_;
    std::deque<std::shared_ptr<SavedConversation>> free_queue_;
    std::unordered_map<uint64_t, InflightEntry> inflight_parks_;
    std::unordered_map<std::string, std::vector<uint64_t>> inflight_by_key_;
    std::unordered_map<std::string, uint32_t> spec_base_writes_;
    std::deque<std::string> spec_base_order_;
    uint64_t max_write_queue_bytes_ = 2ULL << 30;  // 2 GiB hard write-queue cap
    uint64_t host_ram_floor_bytes_ = 0;            // 0 = disabled unless configured
    uint64_t queued_write_bytes_ = 0;
    bool active_nvme_write_ = false;
    AvailRamFn avail_ram_fn_;
    std::atomic<uint64_t> submitted_{0};
    std::atomic<uint64_t> completed_{0};
    std::atomic<uint64_t> async_drops_{0};
    std::atomic<uint64_t> read_through_hits_{0};
    std::atomic<uint64_t> queue_dropped_{0};
    std::atomic<uint64_t> spec_base_dropped_{0};
    std::atomic<uint64_t> nvme_writes_enqueued_{0};
    std::atomic<uint64_t> nvme_writes_completed_{0};
};

}  // namespace strata::core
