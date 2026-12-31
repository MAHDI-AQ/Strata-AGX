// src/agx/core/park_per_device_ring_agx.cpp - Per-Device Async Park & Checkpoint VRAM Ring
// (`STRATA_PARK_PER_DEVICE_RING=1`, default=0).

#include "strata/agx/park_per_device_ring.hpp"
#include "strata/agx/async_park_pipeline.hpp"
#include "strata/agx/contig_snapshot_clone.hpp"
#include "strata/agx/env.hpp"

#ifndef STRATA_PARK_RING_CPU_STANDALONE
#include "../../core/conversation_copy.hpp"
#include "strata/core/on_device.hpp"
#if defined(__linux__)
#include "strata/platform/aux_cpus.hpp"
#include "strata/platform/home_cpus.hpp"
#endif
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <memory>
#include <mutex>
#include <vector>

namespace strata::agx {
namespace {

constexpr uint64_t kDefaultBudgetMib[4] = {256ULL, 256ULL, 256ULL, 256ULL};
// Default per-device free VRAM floors: equal packing across all 4 GPUs (512 MiB on GPU1 matching
// 350-500 MiB scratch headroom; 600 MiB on peer stages) instead of upstream's 1,536 MiB lockout.
constexpr uint64_t kDefaultFloorMib[4]  = {600ULL, 512ULL, 600ULL, 600ULL};
constexpr size_t   kParkRingStreamTileBytes = size_t{64} << 20;  // Ring-streaming: <= 64 MiB chunked ring-streaming tile
constexpr size_t   kParkRingStreamMinTileBytes = size_t{16} << 20;

std::mutex g_mock_mu;
ParkRingMockOps g_mock_ops{};
std::atomic<bool> g_mock_active{false};
thread_local int g_mock_cur_dev = 0;
thread_local void* g_tl_ckpt_pf_stream = nullptr;
thread_local void* g_tl_ckpt_ver_stream = nullptr;

std::array<std::mutex, kParkRingMaxDevs>& dev_vram_alloc_mu_bank() noexcept {
    static std::array<std::mutex, kParkRingMaxDevs> g_dev_vram_alloc_mu{};
    return g_dev_vram_alloc_mu;
}

inline uint64_t sat_sub_u64(uint64_t a, uint64_t b) noexcept {
    return (a > b) ? (a - b) : 0ULL;
}

inline uint64_t round_down_16m_u64(uint64_t n) noexcept {
    return n & ~(kParkRingAutoBudgetStepBytes - 1ULL);
}

void park_ring_bg_thread_placement() noexcept {
#if !defined(STRATA_PARK_RING_CPU_STANDALONE) && defined(__linux__)
    strata::platform::widen_to_home();
    strata::aux_cpus::pin_current_thread();
#endif
}

ParkRingMockOps snapshot_mock_ops() {
    if (!g_mock_active.load(std::memory_order_acquire)) return {};
    std::lock_guard<std::mutex> lk(g_mock_mu);
    return g_mock_ops;
}

bool mock_enabled(const ParkRingMockOps& m) noexcept {
    return static_cast<bool>(m.alloc_vram);
}

#ifndef STRATA_PARK_RING_CPU_STANDALONE
bool cuda_mem_info(int dev, size_t& free_b, size_t& total_b) noexcept {
    const strata::core::OnDevice on(dev);
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

void* cuda_alloc_vram(int dev, size_t bytes) noexcept {
    const strata::core::OnDevice on(dev);
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    return p;
}

void cuda_free_vram(int dev, void* p) noexcept {
    if (p == nullptr) return;
    const strata::core::OnDevice on(dev);
    (void) cudaFree(p);
    (void) cudaGetLastError();
}

bool single_stream_capturing_cuda(cudaStream_t s) noexcept {
    if (s == nullptr) return false;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    const cudaError_t ce = cudaStreamIsCapturing(s, &cap);
    if (ce != cudaSuccess) {
        (void) cudaGetLastError();
        return true;  // fail closed on capture query error
    }
    return cap != cudaStreamCaptureStatusNone;
}

void* resolve_private_src_stream_cuda(int dev, bool create_if_missing) noexcept {
    const strata::core::OnDevice on(dev);
    if (!create_if_missing && !strata::core::conversation_detail::copy_stream_ready(dev)) {
        return nullptr;
    }
    cudaStream_t s = nullptr;
    if (strata::core::conversation_detail::private_stream(s) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    return static_cast<void*>(s);
}
#endif

inline uint64_t encode_ring_tag(int dev, uint64_t gen_id, bool is_ckpt) noexcept {
    // High bit distinguishes ring-owned tags from upstream VramKv/VramSlots sequential tags
    // (1, 2, 3...) so ring lookups and upstream lookups can NEVER collide.
    const uint64_t kind = is_ckpt ? (uint64_t{1} << 62) : (uint64_t{1} << 63);
    const uint64_t d = static_cast<uint64_t>(dev & 0xF) << 56;
    return kind | d | (gen_id & 0x00FFFFFFFFFFFFFFULL);
}

inline int decode_ring_tag_dev(uint64_t tag) noexcept {
    if ((tag & (uint64_t{3} << 62)) == 0) return -1;
    const int d = static_cast<int>((tag >> 56) & 0xFULL);
    return (d >= 0 && d < kParkRingMaxDevs) ? d : -1;
}

inline size_t align256(size_t n) noexcept {
    return (n + 255u) & ~size_t{255u};
}

inline size_t round_up_16m(size_t n) noexcept {
    constexpr size_t kStep = size_t{16} << 20;
    if (n == 0) return kStep;
    return (n + kStep - 1u) & ~(kStep - 1u);
}

struct RingPartEntry {
    uint64_t img_tag = 0;
    size_t   part_idx = 0;
    size_t   offset = 0;
    size_t   bytes = 0;
};

struct RingSlot {
    void*    ptr = nullptr;
    size_t   cap = 0;
    size_t   used = 0;
    uint64_t tag = 0;          // 0 = free / evicted
    uint64_t slot_gen_id = 0;  // strictly monotonic on every reuse/evict (ABA-proof)
    uint64_t lru_tick = 0;
    uint32_t readers = 0;      // active D2D ring-hit restores pinning this slot
    uint32_t fence_pins = 0;   // active WAR event fences pinning `d2d_copy_done_ev` against eviction/destroy
    bool     writing = false;          // in-flight stage/D2D write pinning this slot before publish
    bool     d2d_busy = false;         // in-flight D2D copy into this slot
    bool     d2d_fence_pending = false;// per-slot WAR fence event pending for writer streams
    bool     d2d_event_recorded = false;// true ONLY after `cudaEventRecord` succeeds for this gen
    bool     has_slot_ev = true;       // false if per-slot `d2d_copy_done_ev` creation failed
    uint64_t war_fence_gen_id = 0;     // generation recorded on d2d_copy_done_ev
    std::array<void*, 8> fenced_streams{};
    uint8_t  n_fenced_streams = 0;
    bool     d2h_busy = false;         // background D2H currently reading this slot
    bool     streaming_pinned = false; // pinned across an active chunked ring-streaming tx
    bool     is_ckpt = false;
#ifndef STRATA_PARK_RING_CPU_STANDALONE
    cudaEvent_t d2d_copy_done_ev = nullptr;  // per-slot WAR write-fence event (no 2-slot alias)
#endif
    std::vector<RingPartEntry> parts;
};

struct PendingD2dCopy {
    const void* src = nullptr;
    void*       dst = nullptr;
    size_t      bytes = 0;
};

struct ActiveKvTx {
    bool      active = false;
    bool      chunked = false;
    size_t    cur_tile = 0;
    std::shared_ptr<RingSlot> slot;
    std::vector<std::shared_ptr<RingSlot>> tile_slots;
    uint64_t  slot_gen_id = 0;
    uint64_t  slot_tag = 0;
    void*     src_stream = nullptr;
    std::vector<PendingD2dCopy> d2d_copies;
    std::vector<ParkD2hSpan>    d2h_spans;
};

struct ParkDevRing {
    std::mutex mu;
    std::condition_variable cv;
    int dev = -1;

    std::vector<std::shared_ptr<RingSlot>> slots;
    uint64_t used_bytes = 0;
    uint64_t auto_budget_bytes = 0;       // Monotone non-shrinking auto-budget high-water mark (bytes)
    bool     auto_budget_initialized = false;
    uint64_t lru_clock = 0;
    uint64_t next_gen = 1;

    // Reusable per-device resources (allocated ONCE per device -> 0 per-park churn).
    void*  host_bounce[2] = {nullptr, nullptr};
    size_t host_bounce_bytes = 0;
    int    last_kv_d2d_ev_idx = -1;
#ifndef STRATA_PARK_RING_CPU_STANDALONE
    cudaStream_t copy_stream = nullptr;
    cudaStream_t d2h_stream = nullptr;
    cudaEvent_t  src_ready_ev = nullptr;
    cudaEvent_t  d2d_done_ev = nullptr;
    cudaEvent_t  kv_d2d_done_ev[2] = {nullptr, nullptr};
    cudaEvent_t  d2h_piece_ev[2] = {nullptr, nullptr};
#endif

    // Active background D2H futures (per-device only — NEVER cross-device).
    // Process-wide `dev_vram_alloc_mu[dev]` (`park_ring_dev_vram_alloc_mu_agx(dev)`) serializes
    // VRAM slot eviction/allocation/auto-budget queries outside `mu` so CUDA calls (`cudaFree`,
    // `cudaMalloc`, `cudaMemGetInfo`) are NEVER invoked while holding `mu` (prevents AB-BA deadlock
    // between `cudaFree`'s device-wide sync and `~BusyGuard()` acquiring `mu`!).
    // `copy_exec_mu` serializes `copy_stream`/`src_ready_ev`/`d2d_done_ev` per device (~60 us D2D).
    // `d2h_exec_mu` serializes concurrent ckpt + kv background jobs sharing this device's 2x4/8/16 MiB
    // pinned bounce buffer while keeping callers non-blocking and zero extra pinned RAM.
    // Lock order DAG (strict, mathematically deadlock-free): `dev_vram_alloc_mu[dev]` -> `mu`;
    // `d2h_mu` is leaf; `copy_exec_mu` & `d2h_exec_mu` never nest with `mu` or `dev_vram_alloc_mu`.
    std::mutex copy_exec_mu;
    std::mutex d2h_mu;
    std::mutex d2h_exec_mu;
    std::future<int> d2h_ckpt_pending;
    const void*      d2h_ckpt_dst = nullptr;

    std::future<int> d2h_kv_pending;
    uint64_t         d2h_kv_slot_tag = 0;
    uint64_t         d2h_kv_tx_tag = 0;
    std::atomic<uint32_t> active_d2h{0};

    ActiveKvTx kv_tx{};

    // Counters
    uint64_t ring_hits = 0;
    uint64_t ring_misses = 0;
    uint64_t evictions = 0;
    uint64_t floor_skips = 0;
    uint64_t d2h_launches = 0;
    uint64_t d2h_coalesced_runs = 0;
    uint64_t bounce_allocs = 0;
    uint64_t slot_gen_bumps = 0;
    uint64_t chunked_tile_flushes = 0;

    // Anti-Xid invariant: NEVER invoke CUDA runtime APIs from static destructor.
    // Quiesce any active background D2H futures BEFORE member mutexes/vectors are destroyed.
    void quiesce_bg_threads_on_exit() noexcept {
        std::future<int> f_ckpt;
        std::future<int> f_kv;
        {
            std::lock_guard<std::mutex> dlk(d2h_mu);
            if (d2h_ckpt_pending.valid()) {
                f_ckpt = std::move(d2h_ckpt_pending);
                d2h_ckpt_dst = nullptr;
            }
            if (d2h_kv_pending.valid()) {
                f_kv = std::move(d2h_kv_pending);
                d2h_kv_slot_tag = 0;
                d2h_kv_tx_tag = 0;
            }
        }
        try {
            if (f_ckpt.valid()) (void) f_ckpt.get();
        } catch (...) {
        }
        try {
            if (f_kv.valid()) (void) f_kv.get();
        } catch (...) {
        }
    }

    ~ParkDevRing() noexcept {
        quiesce_bg_threads_on_exit();
    }
};

struct ParkRingRegistry {
    std::array<ParkDevRing, kParkRingMaxDevs> devs;
    std::atomic<uint32_t> total_active_d2h{0};
    ParkRingRegistry() noexcept {
        for (int i = 0; i < kParkRingMaxDevs; ++i) devs[static_cast<size_t>(i)].dev = i;
    }
    ~ParkRingRegistry() noexcept {
        for (auto& d : devs) d.quiesce_bg_threads_on_exit();
    }
};

ParkRingRegistry& registry() noexcept {
    static ParkRingRegistry g{};
    return g;
}

ParkDevRing* ring_for_dev(int dev) noexcept {
    if (dev < 0 || dev >= kParkRingMaxDevs) return nullptr;
    return &registry().devs[static_cast<size_t>(dev)];
}

bool join_dev_ckpt_d2h(ParkDevRing& r, const void* only) noexcept {
    std::future<int> fut;
    {
        std::lock_guard<std::mutex> dlk(r.d2h_mu);
        if (!r.d2h_ckpt_pending.valid()) return true;
        if (only != nullptr && only != r.d2h_ckpt_dst) return true;
        fut = std::move(r.d2h_ckpt_pending);
        r.d2h_ckpt_dst = nullptr;
    }
    // The async task itself clears `slot->d2h_busy = false` under `r.mu` before returning, so
    // `join` never dereferences a raw `RingSlot*` that could already have been evicted after D2H.
    return fut.get() == 0;
}

bool join_dev_kv_d2h(ParkDevRing& r, uint64_t only_slot_tag = 0) noexcept {
    std::future<int> fut;
    {
        std::lock_guard<std::mutex> dlk(r.d2h_mu);
        if (!r.d2h_kv_pending.valid()) return true;
        if (only_slot_tag != 0 &&
            r.d2h_kv_slot_tag != only_slot_tag &&
            r.d2h_kv_tx_tag != only_slot_tag) {
            return true;
        }
        fut = std::move(r.d2h_kv_pending);
        r.d2h_kv_slot_tag = 0;
        r.d2h_kv_tx_tag = 0;
    }
    return fut.get() == 0;
}

bool is_stream_capturing(ParkDevRing& r, const ParkRingMockOps& mock, void* src_stream) noexcept {
    if (mock_enabled(mock)) {
        return mock.is_capturing ? mock.is_capturing(r.dev, src_stream) : false;
    }
#ifdef STRATA_PARK_RING_CPU_STANDALONE
    (void) r; (void) src_stream;
    return false;
#else
    cudaStream_t cs = nullptr;
    cudaStream_t ds = nullptr;
    {
        std::lock_guard<std::mutex> lk(r.mu);
        cs = r.copy_stream;
        ds = r.d2h_stream;
    }
    const strata::core::OnDevice on(r.dev);
    if (single_stream_capturing_cuda(static_cast<cudaStream_t>(src_stream))) return true;
    if (single_stream_capturing_cuda(cs)) return true;
    if (single_stream_capturing_cuda(ds)) return true;
    void* priv_s = resolve_private_src_stream_cuda(r.dev, /*create_if_missing=*/false);
    if (single_stream_capturing_cuda(static_cast<cudaStream_t>(priv_s))) return true;
    return false;
#endif
}

// Allocate per-device bounce buffers, streams, and events ONCE outside `r.mu`
// (caller holds `dev_vram_alloc_mu[r.dev]`).
bool ensure_dev_resources(ParkDevRing& r, const ParkRingMockOps& mock, bool capturing) noexcept {
    {
        std::lock_guard<std::mutex> lk(r.mu);
        if (mock_enabled(mock)) {
            if (r.host_bounce[0] != nullptr && r.host_bounce[1] != nullptr) return true;
        }
#ifndef STRATA_PARK_RING_CPU_STANDALONE
        else if (r.host_bounce[0] != nullptr && r.host_bounce[1] != nullptr &&
                 r.copy_stream != nullptr && r.d2h_stream != nullptr &&
                 r.src_ready_ev != nullptr && r.d2d_done_ev != nullptr &&
                 r.kv_d2d_done_ev[0] != nullptr && r.kv_d2d_done_ev[1] != nullptr &&
                 r.d2h_piece_ev[0] != nullptr && r.d2h_piece_ev[1] != nullptr) {
            return true;
        }
#endif
    }
    if (capturing) return false;
    const size_t piece_bytes = park_ring_piece_bytes_agx();
    if (mock_enabled(mock)) {
        void* b0 = std::malloc(piece_bytes);
        void* b1 = std::malloc(piece_bytes);
        if (b0 == nullptr || b1 == nullptr) {
            std::free(b0);
            std::free(b1);
            return false;
        }
        std::lock_guard<std::mutex> lk(r.mu);
        r.host_bounce[0] = b0;
        r.host_bounce[1] = b1;
        r.host_bounce_bytes = piece_bytes;
        ++r.bounce_allocs;
        return true;
    }
#ifdef STRATA_PARK_RING_CPU_STANDALONE
    return false;
#else
    const strata::core::OnDevice on(r.dev);
    void* b0 = nullptr;
    void* b1 = nullptr;
    cudaStream_t cs = nullptr;
    cudaStream_t ds = nullptr;
    cudaEvent_t se = nullptr;
    cudaEvent_t de = nullptr;
    cudaEvent_t kde[2] = {nullptr, nullptr};
    cudaEvent_t pe[2] = {nullptr, nullptr};
    {
        std::lock_guard<std::mutex> lk(r.mu);
        b0 = r.host_bounce[0];
        b1 = r.host_bounce[1];
        cs = r.copy_stream;
        ds = r.d2h_stream;
        se = r.src_ready_ev;
        de = r.d2d_done_ev;
        kde[0] = r.kv_d2d_done_ev[0];
        kde[1] = r.kv_d2d_done_ev[1];
        pe[0] = r.d2h_piece_ev[0];
        pe[1] = r.d2h_piece_ev[1];
    }
    bool new_b = false;
    bool new_cs = false;
    bool new_ds = false;
    bool new_se = false;
    bool new_de = false;
    bool new_kde[2] = {false, false};
    bool new_pe[2] = {false, false};
    auto cleanup = [&]() noexcept {
        if (new_pe[1] && pe[1]) (void) cudaEventDestroy(pe[1]);
        if (new_pe[0] && pe[0]) (void) cudaEventDestroy(pe[0]);
        if (new_kde[1] && kde[1]) (void) cudaEventDestroy(kde[1]);
        if (new_kde[0] && kde[0]) (void) cudaEventDestroy(kde[0]);
        if (new_de && de) (void) cudaEventDestroy(de);
        if (new_se && se) (void) cudaEventDestroy(se);
        if (new_ds && ds) (void) cudaStreamDestroy(ds);
        if (new_cs && cs) (void) cudaStreamDestroy(cs);
        if (new_b) {
            if (b1) (void) cudaFreeHost(b1);
            if (b0) (void) cudaFreeHost(b0);
        }
        (void) cudaGetLastError();
    };
    if (b0 == nullptr) {
        if (cudaMallocHost(&b0, piece_bytes) != cudaSuccess ||
            cudaMallocHost(&b1, piece_bytes) != cudaSuccess) {
            new_b = true;
            cleanup();
            return false;
        }
        new_b = true;
    }
    if (cs == nullptr) {
        if (cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking) != cudaSuccess) {
            cleanup();
            return false;
        }
        new_cs = true;
    }
    if (ds == nullptr) {
        if (cudaStreamCreateWithFlags(&ds, cudaStreamNonBlocking) != cudaSuccess) {
            cleanup();
            return false;
        }
        new_ds = true;
    }
    if (se == nullptr) {
        if (cudaEventCreateWithFlags(&se, cudaEventDisableTiming) != cudaSuccess) {
            cleanup();
            return false;
        }
        new_se = true;
    }
    if (de == nullptr) {
        if (cudaEventCreateWithFlags(&de, cudaEventDisableTiming) != cudaSuccess) {
            cleanup();
            return false;
        }
        new_de = true;
    }
    for (int i = 0; i < 2; ++i) {
        if (kde[i] == nullptr) {
            if (cudaEventCreateWithFlags(&kde[i], cudaEventDisableTiming) != cudaSuccess) {
                cleanup();
                return false;
            }
            new_kde[i] = true;
        }
    }
    for (int i = 0; i < 2; ++i) {
        if (pe[i] == nullptr) {
            if (cudaEventCreateWithFlags(&pe[i], cudaEventDisableTiming | cudaEventBlockingSync) != cudaSuccess) {
                cleanup();
                return false;
            }
            new_pe[i] = true;
        }
    }
    {
        std::lock_guard<std::mutex> lk(r.mu);
        r.host_bounce[0] = b0;
        r.host_bounce[1] = b1;
        if (new_b) {
            r.host_bounce_bytes = piece_bytes;
            ++r.bounce_allocs;
        }
        r.copy_stream = cs;
        r.d2h_stream = ds;
        r.src_ready_ev = se;
        r.d2d_done_ev = de;
        r.kv_d2d_done_ev[0] = kde[0];
        r.kv_d2d_done_ev[1] = kde[1];
        r.d2h_piece_ev[0] = pe[0];
        r.d2h_piece_ev[1] = pe[1];
    }
    return true;
#endif
}

bool query_mem_info(int dev, const ParkRingMockOps& mock, size_t& free_b, size_t& total_b) noexcept {
    if (mock_enabled(mock)) {
        return mock.mem_info ? mock.mem_info(dev, free_b, total_b) : false;
    }
#ifdef STRATA_PARK_RING_CPU_STANDALONE
    (void) dev; free_b = 0; total_b = 0;
    return false;
#else
    return cuda_mem_info(dev, free_b, total_b);
#endif
}

void* alloc_slot_vram(int dev, const ParkRingMockOps& mock, size_t bytes) noexcept {
    if (mock_enabled(mock)) {
        return mock.alloc_vram(dev, bytes);
    }
#ifdef STRATA_PARK_RING_CPU_STANDALONE
    (void) dev; (void) bytes;
    return nullptr;
#else
    return cuda_alloc_vram(dev, bytes);
#endif
}

void free_slot_vram(int dev, const ParkRingMockOps& mock, void* ptr) noexcept {
    if (ptr == nullptr) return;
    if (mock_enabled(mock)) {
        if (mock.free_vram) mock.free_vram(dev, ptr);
        return;
    }
#ifndef STRATA_PARK_RING_CPU_STANDALONE
    cuda_free_vram(dev, ptr);
#endif
}

// Detach one unpinned, non-D2H-busy LRU slot on `r` into `to_free` WITHOUT calling `cudaFree`
// under `r.mu` (caller frees `to_free` & destroys `to_destroy_evs` after unlocking `r.mu`!).
bool detach_one_evictable_slot_locked(ParkDevRing& r,
                                      std::vector<void*>& to_free,
#ifndef STRATA_PARK_RING_CPU_STANDALONE
                                      std::vector<cudaEvent_t>& to_destroy_evs,
#endif
                                      RingSlot* skip = nullptr) noexcept {
    size_t best_idx = r.slots.size();
    uint64_t best_tick = UINT64_MAX;
    bool best_free = false;
    for (size_t i = 0; i < r.slots.size(); ++i) {
        auto* s = r.slots[i].get();
        if (s == skip || s->readers > 0 || s->fence_pins > 0 || s->d2h_busy || s->writing || s->d2d_busy || s->d2d_fence_pending || s->streaming_pinned) continue;
        const bool is_free = (s->tag == 0);
        if (best_idx == r.slots.size() ||
            (is_free && !best_free) ||
            (is_free == best_free && s->lru_tick < best_tick)) {
            best_idx = i;
            best_tick = s->lru_tick;
            best_free = is_free;
        }
    }
    if (best_idx == r.slots.size()) return false;
    auto& victim = r.slots[best_idx];
    if (victim->ptr != nullptr) {
        to_free.push_back(victim->ptr);
        victim->ptr = nullptr;
        if (r.used_bytes >= victim->cap) r.used_bytes -= victim->cap;
        else r.used_bytes = 0;
    }
#ifndef STRATA_PARK_RING_CPU_STANDALONE
    if (victim->d2d_copy_done_ev != nullptr) {
        to_destroy_evs.push_back(victim->d2d_copy_done_ev);
        victim->d2d_copy_done_ev = nullptr;
    }
#endif
    ++victim->slot_gen_id;
    ++r.slot_gen_bumps;
    victim->tag = 0;
    victim->d2d_busy = false;
    victim->d2d_fence_pending = false;
    victim->d2d_event_recorded = false;
    r.slots.erase(r.slots.begin() + static_cast<std::ptrdiff_t>(best_idx));
    ++r.evictions;
    return true;
}

// Resolve effective ring budget for `r` while holding `dev_vram_alloc_mu[r.dev]` and NOT `r.mu`.
// When `STRATA_PARK_RING_AUTO_BUDGET=1`, updates `r.auto_budget_bytes` monotonically (never shrinks,
// never drops below `r.used_bytes`) using `min(512 MiB, sat_sub(free_b + used_bytes, floor_b))`
// rounded down to `16 MiB`, and skips `cudaMemGetInfo` whenever stream capture is active.
uint64_t resolve_effective_budget_locked_alloc(ParkDevRing& r,
                                               const ParkRingMockOps& mock,
                                               bool capturing) noexcept {
    const uint64_t static_budget = park_ring_budget_bytes_for_dev_agx(r.dev);
    if (static_budget == 0ULL) return 0ULL;
    if (!park_ring_auto_budget_enabled_agx()) return static_budget;

    uint64_t cur_used = 0ULL;
    uint64_t prev_auto = 0ULL;
    bool prev_auto_init = false;
    {
        std::lock_guard<std::mutex> lk(r.mu);
        cur_used = r.used_bytes;
        prev_auto = r.auto_budget_bytes;
        prev_auto_init = r.auto_budget_initialized;
    }
    if (capturing) {
        const uint64_t fallback = prev_auto_init ? prev_auto : static_budget;
        return std::max<uint64_t>(fallback, cur_used);
    }

    size_t free_b = 0u, total_b = 0u;
    if (!query_mem_info(r.dev, mock, free_b, total_b)) {
        const uint64_t fallback = prev_auto_init ? prev_auto : static_budget;
        return std::max<uint64_t>(fallback, cur_used);
    }
    const uint64_t floor_b = park_ring_floor_bytes_for_dev_agx(r.dev);
    const uint64_t computed = park_ring_compute_auto_budget_bytes_agx(free_b, cur_used, floor_b);
    {
        std::lock_guard<std::mutex> lk(r.mu);
        r.auto_budget_bytes = std::max<uint64_t>(
            r.auto_budget_bytes,
            std::max<uint64_t>(computed, r.used_bytes));
        r.auto_budget_initialized = true;
        return r.auto_budget_bytes;
    }
}

// Acquire (or reuse / evict-then-allocate) a VRAM slot holding at least `need` bytes on `r`,
// strictly respecting `budget` AND per-device `floor_bytes` BEFORE copying a single byte, while
// NEVER invoking `cudaFree` / `cudaMalloc` / `cudaMemGetInfo` while holding `r.mu` OR while
// `cudaStreamIsCapturing != None`!
std::shared_ptr<RingSlot> acquire_slot_for_write(ParkDevRing& r,
                                                 const ParkRingMockOps& mock,
                                                 size_t need,
                                                 bool is_ckpt,
                                                 void* src_stream = nullptr,
                                                 uint64_t* out_budget = nullptr) noexcept {
    if (need == 0) return nullptr;

    std::lock_guard<std::mutex> alk(park_ring_dev_vram_alloc_mu_agx(r.dev));
    const bool capturing = is_stream_capturing(r, mock, src_stream);
    const uint64_t budget = resolve_effective_budget_locked_alloc(r, mock, capturing);
    if (out_budget != nullptr) *out_budget = budget;
    const uint64_t floor_b = park_ring_floor_bytes_for_dev_agx(r.dev);
    if (budget == 0ULL || need > budget) return nullptr;
    if (!ensure_dev_resources(r, mock, capturing)) return nullptr;

    const size_t want = std::min<size_t>(static_cast<size_t>(budget), round_up_16m(need));
    std::vector<void*> to_free;
#ifndef STRATA_PARK_RING_CPU_STANDALONE
    std::vector<cudaEvent_t> to_destroy_evs;
    auto flush_evicted_evs = [&]() noexcept {
        if (to_destroy_evs.empty()) return;
        const strata::core::OnDevice on(r.dev);
        for (cudaEvent_t ev : to_destroy_evs) (void) cudaEventDestroy(ev);
        (void) cudaGetLastError();
        to_destroy_evs.clear();
    };
#endif
#ifndef STRATA_PARK_RING_CPU_STANDALONE
    // Lazily clear `d2d_fence_pending` (and `d2d_busy`) for never-fenced slots whose per-slot
    // `d2d_copy_done_ev` has already completed on GPU so they cannot starve reuse/eviction.
    if (!mock_enabled(mock) && !capturing) {
        struct LazyFenceProbe {
            std::shared_ptr<RingSlot> slot;
            cudaEvent_t ev = nullptr;
            uint64_t gen_id = 0;
            bool done = false;
        };
        std::vector<LazyFenceProbe> probes;
        {
            std::lock_guard<std::mutex> lk(r.mu);
            for (auto& sp : r.slots) {
                if ((sp->d2d_fence_pending || sp->d2d_busy) && !sp->writing &&
                    sp->d2d_event_recorded && sp->d2d_copy_done_ev != nullptr) {
                    ++sp->fence_pins;
                    LazyFenceProbe p{};
                    p.slot = sp;
                    p.ev = sp->d2d_copy_done_ev;
                    p.gen_id = (sp->war_fence_gen_id != 0) ? sp->war_fence_gen_id : sp->slot_gen_id;
                    probes.push_back(std::move(p));
                }
            }
        }
        if (!probes.empty()) {
            {
                const strata::core::OnDevice on(r.dev);
                for (auto& p : probes) {
                    const cudaError_t qe = cudaEventQuery(p.ev);
                    if (qe == cudaSuccess) {
                        p.done = true;
                    } else if (qe != cudaErrorNotReady) {
                        (void) cudaGetLastError();
                    }
                }
            }
            {
                std::lock_guard<std::mutex> lk(r.mu);
                for (auto& p : probes) {
                    if (p.done && !p.slot->writing && p.slot->d2d_event_recorded &&
                        p.slot->war_fence_gen_id == p.gen_id) {
                        p.slot->d2d_busy = false;
                        p.slot->d2d_fence_pending = false;
                        p.slot->n_fenced_streams = 0;
                    }
                    if (p.slot->fence_pins > 0) --p.slot->fence_pins;
                }
            }
            r.cv.notify_all();
        }
    }
#endif
    {
        std::lock_guard<std::mutex> lk(r.mu);

        // 1. Best-fit reuse of an existing unpinned, non-D2H-busy free slot (tag == 0, ZERO cudaMalloc).
        std::shared_ptr<RingSlot> best;
        for (auto& sp : r.slots) {
            if (sp->tag == 0 && sp->readers == 0 && sp->fence_pins == 0 && !sp->d2h_busy && !sp->writing && !sp->d2d_busy && !sp->d2d_fence_pending && !sp->streaming_pinned &&
                sp->cap >= need) {
                if (!best || sp->cap < best->cap) best = sp;
            }
        }
        if (best) {
            best->slot_gen_id = r.next_gen++;
            ++r.slot_gen_bumps;
            best->tag = encode_ring_tag(r.dev, best->slot_gen_id, is_ckpt);
            best->used = 0;
            best->is_ckpt = is_ckpt;
            best->writing = true;
            best->d2d_busy = false;
            best->d2d_fence_pending = false;
            best->d2d_event_recorded = false;
            best->war_fence_gen_id = best->slot_gen_id;
            best->n_fenced_streams = 0;
            best->lru_tick = ++r.lru_clock;
            best->parts.clear();
            return best;
        }

        // 2. Reuse oldest unpinned LRU live slot of matching/larger capacity if budget is full (evict-before-copy).
        if (r.used_bytes + want > budget) {
            std::shared_ptr<RingSlot> lru_reuse;
            for (auto& sp : r.slots) {
                if (sp->readers == 0 && sp->fence_pins == 0 && !sp->d2h_busy && !sp->writing && !sp->d2d_busy && !sp->d2d_fence_pending && !sp->streaming_pinned &&
                    sp->cap >= need && sp->cap <= want + (size_t{16} << 20)) {
                    if (!lru_reuse || sp->lru_tick < lru_reuse->lru_tick) lru_reuse = sp;
                }
            }
            if (lru_reuse) {
                ++r.evictions;
                lru_reuse->slot_gen_id = r.next_gen++;
                ++r.slot_gen_bumps;
                lru_reuse->tag = encode_ring_tag(r.dev, lru_reuse->slot_gen_id, is_ckpt);
                lru_reuse->used = 0;
                lru_reuse->is_ckpt = is_ckpt;
                lru_reuse->writing = true;
                lru_reuse->d2d_busy = false;
                lru_reuse->d2d_fence_pending = false;
                lru_reuse->d2d_event_recorded = false;
                lru_reuse->war_fence_gen_id = lru_reuse->slot_gen_id;
                lru_reuse->n_fenced_streams = 0;
                lru_reuse->lru_tick = ++r.lru_clock;
                lru_reuse->parts.clear();
                return lru_reuse;
            }
        }

        // Forbid `cudaFree`, `cudaMemGetInfo`, and `cudaMalloc` while any stream is capturing.
        if (capturing) {
            ++r.floor_skips;
            return nullptr;
        }

        // 3. Detach budget-excess LRU victims under `r.mu`; free their VRAM AFTER unlocking `r.mu`!
        while (r.used_bytes + want > budget) {
#ifndef STRATA_PARK_RING_CPU_STANDALONE
            if (!detach_one_evictable_slot_locked(r, to_free, to_destroy_evs)) break;
#else
            if (!detach_one_evictable_slot_locked(r, to_free)) break;
#endif
        }
    }
    for (void* p : to_free) free_slot_vram(r.dev, mock, p);
    to_free.clear();
#ifndef STRATA_PARK_RING_CPU_STANDALONE
    flush_evicted_evs();
#endif

    {
        std::lock_guard<std::mutex> lk(r.mu);
        if (r.used_bytes + want > budget) return nullptr;
    }

    size_t free_b = 0, total_b = 0;
    if (!query_mem_info(r.dev, mock, free_b, total_b)) {
        std::lock_guard<std::mutex> lk(r.mu);
        ++r.floor_skips;
        return nullptr;
    }
    while (static_cast<uint64_t>(free_b) < static_cast<uint64_t>(want) + floor_b) {
        {
            std::lock_guard<std::mutex> lk(r.mu);
#ifndef STRATA_PARK_RING_CPU_STANDALONE
            if (!detach_one_evictable_slot_locked(r, to_free, to_destroy_evs)) {
#else
            if (!detach_one_evictable_slot_locked(r, to_free)) {
#endif
                ++r.floor_skips;
                return nullptr;
            }
        }
        for (void* p : to_free) free_slot_vram(r.dev, mock, p);
        to_free.clear();
#ifndef STRATA_PARK_RING_CPU_STANDALONE
        flush_evicted_evs();
#endif
        if (!query_mem_info(r.dev, mock, free_b, total_b)) {
            std::lock_guard<std::mutex> lk(r.mu);
            ++r.floor_skips;
            return nullptr;
        }
    }

    void* ptr = alloc_slot_vram(r.dev, mock, want);
    if (ptr == nullptr) {
        std::lock_guard<std::mutex> lk(r.mu);
        ++r.floor_skips;
        return nullptr;
    }

    auto ns = std::make_shared<RingSlot>();
    ns->ptr = ptr;
    ns->cap = want;
    ns->used = 0;
    ns->is_ckpt = is_ckpt;
    ns->writing = true;
    ns->d2d_event_recorded = false;
    ns->has_slot_ev = !mock.simulate_slot_ev_create_fail;
#ifndef STRATA_PARK_RING_CPU_STANDALONE
    if (!mock_enabled(mock)) {
        const strata::core::OnDevice on(r.dev);
        if (cudaEventCreateWithFlags(&ns->d2d_copy_done_ev, cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            ns->d2d_copy_done_ev = nullptr;
            ns->has_slot_ev = false;
        } else {
            ns->has_slot_ev = true;
        }
    }
#endif
    {
        std::lock_guard<std::mutex> lk(r.mu);
        ns->slot_gen_id = r.next_gen++;
        ++r.slot_gen_bumps;
        ns->tag = encode_ring_tag(r.dev, ns->slot_gen_id, is_ckpt);
        ns->war_fence_gen_id = ns->slot_gen_id;
        ns->lru_tick = ++r.lru_clock;
        r.used_bytes += want;
        r.slots.push_back(ns);
    }
    return ns;
}

// Launch unified fused `uint4` 1-to-1 D2D copy across `copies` (chunks of <= kContigMaxRegions).
bool run_fused_d2d_copies(int dev,
                          const ParkRingMockOps& mock,
                          const std::vector<PendingD2dCopy>& copies,
                          void* stream,
                          std::string& err) noexcept {
    if (copies.empty()) return true;
    if (mock_enabled(mock)) {
        for (const auto& c : copies) {
            if (c.bytes > 0) mock.copy_d2d(dev, c.dst, c.src, c.bytes);
        }
        return true;
    }
#ifdef STRATA_PARK_RING_CPU_STANDALONE
    (void) dev; (void) stream;
    err = "park ring: CUDA unavailable in standalone build";
    return false;
#else
    size_t idx = 0;
    while (idx < copies.size()) {
        ContigCopyRegion regs[kContigMaxRegions];
        int nr = 0;
        while (idx < copies.size() && nr < kContigMaxRegions) {
            if (copies[idx].bytes > 0) {
                regs[nr] = {};
                regs[nr].src = copies[idx].src;
                regs[nr].dsts[0] = copies[idx].dst;
                regs[nr].bytes = static_cast<uint64_t>(copies[idx].bytes);
                ++nr;
            }
            ++idx;
        }
        if (nr > 0) {
            const bool stream_st = env().contig_snapshot_stream_st;
            if (!cuda::contig_snapshot_multicast_copy_cuda(regs, nr, /*fanout=*/1, stream_st, dev, stream)) {
                err = "park ring: fused uint4 D2D copy launch failed";
                return false;
            }
        }
    }
    return true;
#endif
}

}  // namespace

// =================================================================================================
// Public Helpers
// =================================================================================================

std::mutex& park_ring_dev_vram_alloc_mu_agx(int dev) noexcept {
    const int d = std::clamp(dev, 0, kParkRingMaxDevs - 1);
    return dev_vram_alloc_mu_bank()[static_cast<size_t>(d)];
}

bool park_ring_auto_budget_enabled_agx() noexcept {
    const char* v = std::getenv("STRATA_PARK_RING_AUTO_BUDGET");
    if (v != nullptr && v[0] != '\0') return v[0] != '0';
    return env().park_async_pipeline && env().park_per_device_ring;
}

size_t park_ring_piece_bytes_agx() noexcept {
    const char* v = std::getenv("STRATA_PARK_RING_PIECE_MIB");
    if (v == nullptr || v[0] == '\0') return kParkRingPieceBytes;
    const long long mib = std::atoll(v);
    if (mib == 8) return size_t{8} << 20;
    if (mib == 16) return size_t{16} << 20;
    return kParkRingPieceBytes;
}

uint64_t park_ring_compute_auto_budget_bytes_agx(size_t free_b,
                                                 uint64_t used_bytes,
                                                 uint64_t floor_b) noexcept {
    const uint64_t total_avail = static_cast<uint64_t>(free_b) + used_bytes;
    const uint64_t headroom = sat_sub_u64(total_avail, floor_b);
    return round_down_16m_u64(std::min<uint64_t>(kParkRingAutoBudgetMaxBytes, headroom));
}

uint64_t park_ring_parse_dev_mib_agx(const std::string& spec,
                                     int dev,
                                     const uint64_t* defaults,
                                     size_t n_defaults) noexcept {
    const int d = std::max(0, dev);
    if (spec.empty()) {
        if (defaults == nullptr || n_defaults == 0) return 0;
        const size_t idx = std::min<size_t>(static_cast<size_t>(d), n_defaults - 1u);
        return defaults[idx];
    }
    std::vector<uint64_t> vals;
    const char* p = spec.c_str();
    while (*p != '\0') {
        while (*p == ' ' || *p == '\t') ++p;
        if (*p == '\0') break;
        char* ep = nullptr;
        const long long v = std::strtoll(p, &ep, 10);
        if (ep != p) {
            vals.push_back(v > 0 ? static_cast<uint64_t>(v) : 0ULL);
        }
        p = ep;
        while (*p != '\0' && *p != ',') ++p;
        if (*p == ',') ++p;
    }
    if (vals.empty()) {
        if (defaults == nullptr || n_defaults == 0) return 0;
        return defaults[std::min<size_t>(static_cast<size_t>(d), n_defaults - 1u)];
    }
    const size_t idx = std::min<size_t>(static_cast<size_t>(d), vals.size() - 1u);
    return vals[idx];
}

uint64_t park_ring_budget_bytes_for_dev_agx(int dev) noexcept {
    const uint64_t mib = park_ring_parse_dev_mib_agx(env().park_ring_mib_by_dev, dev, kDefaultBudgetMib, 4u);
    return std::min<uint64_t>(mib, 8192ULL) << 20;
}

uint64_t park_ring_floor_bytes_for_dev_agx(int dev) noexcept {
    const uint64_t mib = park_ring_parse_dev_mib_agx(env().park_ring_floor_mib_by_dev, dev, kDefaultFloorMib, 4u);
    return std::min<uint64_t>(mib, 16384ULL) << 20;
}

std::vector<ParkCoalescedRun> park_ring_coalesce_d2h_runs_agx(const std::vector<ParkD2hSpan>& spans,
                                                              size_t max_piece_bytes) {
    std::vector<ParkCoalescedRun> runs;
    if (spans.empty()) return runs;
    const size_t cap = std::max<size_t>(4096u, max_piece_bytes);

    // Split any span > cap first while preserving exact order, then merge contiguous src_offset runs.
    for (const auto& sp : spans) {
        if (sp.dst == nullptr || sp.bytes == 0) continue;
        size_t off = 0;
        while (off < sp.bytes) {
            const size_t src_at = sp.src_offset + off;
            const size_t rem = sp.bytes - off;
            if (!runs.empty()) {
                auto& last = runs.back();
                const size_t last_end = last.src_offset + last.total_bytes;
                if (src_at == last_end && last.total_bytes < cap) {
                    const size_t take = std::min(rem, cap - last.total_bytes);
                    last.pieces.push_back({sp.dst + off, last.total_bytes, take});
                    last.total_bytes += take;
                    off += take;
                    continue;
                }
            }
            const size_t take = std::min(rem, cap);
            ParkCoalescedRun nr{};
            nr.src_offset = src_at;
            nr.total_bytes = take;
            nr.pieces.push_back({sp.dst + off, 0u, take});
            runs.push_back(std::move(nr));
            off += take;
        }
    }
    return runs;
}

void park_ring_set_mock_ops_for_tests_agx(ParkRingMockOps ops) {
    (void) park_per_device_ring_release_all_agx();
    std::lock_guard<std::mutex> lk(g_mock_mu);
    const bool has_mock = static_cast<bool>(ops.alloc_vram);
    g_mock_ops = std::move(ops);
    g_mock_active.store(has_mock, std::memory_order_release);
    g_mock_cur_dev = 0;
}

void park_ring_set_mock_cur_dev_for_tests_agx(int dev) noexcept {
    g_mock_cur_dev = std::clamp(dev, 0, kParkRingMaxDevs - 1);
}

// =================================================================================================
// 1. Per-Device Checkpoint (`conversation_state.cpp`) Ring
// =================================================================================================

bool park_ring_ckpt_join_agx(const void* only) noexcept {
    if (!env().park_per_device_ring) return true;
    bool ok = true;
    auto& reg = registry();
    for (int d = 0; d < kParkRingMaxDevs; ++d) {
        if (!join_dev_ckpt_d2h(reg.devs[static_cast<size_t>(d)], only)) ok = false;
    }
    return ok;
}

bool park_ring_ckpt_join_cur_dev_agx(const void* only) noexcept {
    if (!env().park_per_device_ring) return true;
    const int dev = park_ring_current_device_agx();
    auto* r = ring_for_dev(dev);
    return (r != nullptr) ? join_dev_ckpt_d2h(*r, only) : true;
}

bool park_ring_ckpt_save_gdn_agx(int dev,
                                 uint8_t* host_dst,
                                 const void* dev_src,
                                 size_t n,
                                 uint64_t& out_tag,
                                 std::string& err,
                                 void* src_stream) noexcept {
    out_tag = 0;
    if (!env().park_per_device_ring || host_dst == nullptr || dev_src == nullptr || n == 0) return false;
    auto* r = ring_for_dev(dev);
    if (r == nullptr) return false;
    const auto mock = snapshot_mock_ops();

    // Join ONLY this device's prior ckpt D2H (zero cross-device contention).
    (void) join_dev_ckpt_d2h(*r, nullptr);

    std::shared_ptr<RingSlot> slot = acquire_slot_for_write(*r, mock, n, /*is_ckpt=*/true, src_stream);
    if (!slot) return false;
    {
        static std::atomic<bool> s_logged_park_ring{false};
        if (!s_logged_park_ring.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr, "[strata-agx] park_ring: armed (dev=%d)\n", dev);
        }
    }

    void* copy_stream = nullptr;
    void* d2h_stream = nullptr;
    void* bounce[2] = {nullptr, nullptr};
    size_t bounce_bytes = kParkRingPieceBytes;
#ifndef STRATA_PARK_RING_CPU_STANDALONE
    cudaEvent_t src_ev = nullptr;
    cudaEvent_t d2d_ev = nullptr;
    cudaEvent_t piece_ev[2] = {nullptr, nullptr};
#endif
    uint64_t tag = 0;
    void* slot_ptr = nullptr;
    {
        std::lock_guard<std::mutex> lk(r->mu);
        slot->used = n;
        tag = slot->tag;
        slot_ptr = slot->ptr;
        bounce[0] = r->host_bounce[0];
        bounce[1] = r->host_bounce[1];
        bounce_bytes = (r->host_bounce_bytes > 0u) ? r->host_bounce_bytes : kParkRingPieceBytes;
#ifndef STRATA_PARK_RING_CPU_STANDALONE
        copy_stream = r->copy_stream;
        d2h_stream = r->d2h_stream;
        src_ev = r->src_ready_ev;
        d2d_ev = r->d2d_done_ev;
        piece_ev[0] = r->d2h_piece_ev[0];
        piece_ev[1] = r->d2h_piece_ev[1];
#endif
    }

    bool d2d_ok = true;
    {
        std::lock_guard<std::mutex> clk(r->copy_exec_mu);
#ifndef STRATA_PARK_RING_CPU_STANDALONE
        if (!mock_enabled(mock) && src_stream != nullptr) {
            const strata::core::OnDevice on(dev);
            if (cudaEventRecord(src_ev, static_cast<cudaStream_t>(src_stream)) != cudaSuccess ||
                cudaStreamWaitEvent(static_cast<cudaStream_t>(copy_stream), src_ev, 0) != cudaSuccess) {
                err = std::string("park ring ckpt src fence: ") + cudaGetErrorString(cudaGetLastError());
                d2d_ok = false;
            }
        }
#else
        (void) src_stream;
#endif
        if (d2d_ok) {
            const std::vector<PendingD2dCopy> copies = {{dev_src, slot_ptr, n}};
            d2d_ok = run_fused_d2d_copies(dev, mock, copies, copy_stream, err);
        }
#ifndef STRATA_PARK_RING_CPU_STANDALONE
        if (d2d_ok && !mock_enabled(mock)) {
            const strata::core::OnDevice on(dev);
            // Synchronize `d2d_ev` on `copy_stream` BEFORE spawning async D2H; never mutate
            // `d2h_stream` here without `d2h_exec_mu` (a prior KV D2H job may own `d2h_stream`).
            if (cudaEventRecord(d2d_ev, static_cast<cudaStream_t>(copy_stream)) != cudaSuccess ||
                cudaEventSynchronize(d2d_ev) != cudaSuccess) {
                err = std::string("park ring ckpt d2d sync: ") + cudaGetErrorString(cudaGetLastError());
                d2d_ok = false;
            }
        }
#endif
    }

    if (!d2d_ok) {
        std::lock_guard<std::mutex> lk(r->mu);
        slot->writing = false;
        slot->d2h_busy = false;
        slot->tag = 0;
        r->cv.notify_all();
        return false;
    }

    auto runs = park_ring_coalesce_d2h_runs_agx({{host_dst, 0u, n}}, bounce_bytes);
    {
        // Atomically hand pin from `writing` -> `d2h_busy` so the slot is now readable by D2D
        // ring-hit restores AND remains protected from eviction until the D2H lambda finishes.
        std::lock_guard<std::mutex> lk(r->mu);
        slot->writing = false;
        slot->d2h_busy = true;
        ++r->d2h_launches;
        r->d2h_coalesced_runs += runs.size();
    }

    // Ensure no prior future is destroyed while holding `r->d2h_mu`.
    // Increment `active_d2h` & `total_active_d2h` UNDER `r->d2h_mu` atomically with publishing
    // `r->d2h_ckpt_pending` so `park_ring_quiesce_*` can NEVER observe a half-published async job.
    (void) join_dev_ckpt_d2h(*r, nullptr);
    std::future<int> prev_fut;
    {
        std::lock_guard<std::mutex> dlk(r->d2h_mu);
        if (r->d2h_ckpt_pending.valid()) prev_fut = std::move(r->d2h_ckpt_pending);
        r->active_d2h.fetch_add(1u, std::memory_order_acq_rel);
        registry().total_active_d2h.fetch_add(1u, std::memory_order_acq_rel);
        r->d2h_ckpt_dst = host_dst;
        r->d2h_ckpt_pending = std::async(
            std::launch::async,
            [r, slot, dev, mock, runs = std::move(runs), slot_ptr, bounce0 = bounce[0], bounce1 = bounce[1], d2h_stream
#ifndef STRATA_PARK_RING_CPU_STANDALONE
             , pe0 = piece_ev[0], pe1 = piece_ev[1]
#endif
            ]() -> int {
                park_ring_bg_thread_placement();
                struct BusyGuard {
                    ParkDevRing* ring;
                    std::shared_ptr<RingSlot> sp;
                    ~BusyGuard() noexcept {
                        {
                            std::lock_guard<std::mutex> lk(ring->mu);
                            sp->d2h_busy = false;
                            ring->active_d2h.fetch_sub(1u, std::memory_order_release);
                            registry().total_active_d2h.fetch_sub(1u, std::memory_order_release);
                        }
                        ring->cv.notify_all();
                    }
                } guard{r, slot};
            int rc = 0;
            {
                std::lock_guard<std::mutex> xlk(r->d2h_exec_mu);
                if (mock_enabled(mock)) {
                    for (const auto& run : runs) {
                        mock.copy_d2h(dev, bounce0, static_cast<const uint8_t*>(slot_ptr) + run.src_offset, run.total_bytes);
                        for (const auto& pc : run.pieces) {
                            std::memcpy(pc.dst, static_cast<const uint8_t*>(bounce0) + pc.bounce_offset, pc.bytes);
                        }
                    }
                }
#ifdef STRATA_PARK_RING_CPU_STANDALONE
                else {
                    (void) bounce1; (void) d2h_stream;
                    rc = -1;
                }
#else
                else {
                    const strata::core::OnDevice on(dev);
                    void* bbuf[2] = {bounce0, bounce1};
                    cudaEvent_t evs[2] = {pe0, pe1};
                    const ParkCoalescedRun* held[2] = {nullptr, nullptr};
                    int b = 0;
                    cudaError_t ce = cudaSuccess;
                    auto land = [&](int k) {
                        if (held[k] == nullptr || ce != cudaSuccess) return;
                        ce = cudaEventSynchronize(evs[k]);
                        if (ce == cudaSuccess) {
                            const bool use_nt = env().park_host_nt_copy;
                            for (const auto& pc : held[k]->pieces) {
                                park_host_copy_bytes_agx(pc.dst, static_cast<const uint8_t*>(bbuf[k]) + pc.bounce_offset, pc.bytes, use_nt);
                            }
                        }
                        held[k] = nullptr;
                    };
                    for (const auto& run : runs) {
                        if (ce != cudaSuccess) break;
                        land(b);
                        if (ce == cudaSuccess) {
                            ce = cudaMemcpyAsync(bbuf[b],
                                                 static_cast<const uint8_t*>(slot_ptr) + run.src_offset,
                                                 run.total_bytes,
                                                 cudaMemcpyDeviceToHost,
                                                 static_cast<cudaStream_t>(d2h_stream));
                        }
                        if (ce == cudaSuccess) ce = cudaEventRecord(evs[b], static_cast<cudaStream_t>(d2h_stream));
                        if (ce == cudaSuccess) held[b] = &run;
                        b ^= 1;
                    }
                    land(b);
                    land(b ^ 1);
                    if (ce != cudaSuccess) {
                        (void) cudaGetLastError();
                        rc = -1;
                    }
                }
#endif
            }
            return rc;
        });
    }
    if (prev_fut.valid()) (void) prev_fut.get();

    out_tag = tag;
    return true;
}

int park_ring_ckpt_restore_gdn_agx(int dev,
                                   uint64_t dev_tag,
                                   void* dev_dst,
                                   size_t n,
                                   std::string& err) noexcept {
    if (!env().park_per_device_ring || dev_tag == 0 || dev_dst == nullptr || n == 0) return 0;
    auto* r = ring_for_dev(dev);
    if (r == nullptr) return 0;
    const auto mock = snapshot_mock_ops();

    std::shared_ptr<RingSlot> hit;
    void* slot_ptr = nullptr;
    void* copy_stream = nullptr;
    {
        std::lock_guard<std::mutex> lk(r->mu);
        for (auto& sp : r->slots) {
            if (sp->is_ckpt && !sp->writing && sp->tag == dev_tag && sp->used == n && sp->ptr != nullptr) {
                hit = sp;
                hit->lru_tick = ++r->lru_clock;
                ++hit->readers;  // pins slot across D2D restore WITHOUT joining background D2H.
                slot_ptr = hit->ptr;
#ifndef STRATA_PARK_RING_CPU_STANDALONE
                copy_stream = r->copy_stream;
#endif
                ++r->ring_hits;
                break;
            }
        }
        if (!hit) {
            ++r->ring_misses;
            return 0;
        }
    }

    bool ok = true;
    {
        std::lock_guard<std::mutex> clk(r->copy_exec_mu);
        const std::vector<PendingD2dCopy> copies = {{slot_ptr, dev_dst, n}};
        ok = run_fused_d2d_copies(dev, mock, copies, copy_stream, err);
#ifndef STRATA_PARK_RING_CPU_STANDALONE
        if (ok && !mock_enabled(mock)) {
            const strata::core::OnDevice on(dev);
            if (cudaStreamSynchronize(static_cast<cudaStream_t>(copy_stream)) != cudaSuccess) {
                err = std::string("park ring ckpt restore sync: ") + cudaGetErrorString(cudaGetLastError());
                ok = false;
            }
        }
#endif
    }

    {
        std::lock_guard<std::mutex> lk(r->mu);
        if (hit->readers > 0) --hit->readers;
        r->cv.notify_all();
    }
    return ok ? 1 : -1;
}

// =================================================================================================
// 2. Per-Device KV Snapshot (`conversation_snapshot.cpp`) Ring
// =================================================================================================

namespace {

// Flush one packed KV slot/tile onto `copy_stream` (fused `uint4` D2D) and hand its coalesced
// `<= bounce_bytes` (`4`/`8`/`16 MiB`) ping-pong D2H to the async background worker.
// ZERO foreground `cudaEventSynchronize(kv_d2d_ev)`! The async D2H worker fences `d2h_stream` on
// `kv_d2d_ev` under `d2h_exec_mu` before issuing `cudaMemcpyAsync`, and `~BusyGuard()` clears
// `d2h_busy` strictly AFTER `land(b); land(b ^ 1)` finishes.
bool launch_kv_slot_d2d_and_async_d2h(ParkDevRing& r,
                                      int dev,
                                      const ParkRingMockOps& mock,
                                      std::shared_ptr<RingSlot> slot,
                                      uint64_t slot_tag,
                                      uint64_t tx_tag,
                                      std::vector<PendingD2dCopy>&& copies,
                                      std::vector<ParkD2hSpan>&& spans,
                                      void* src_stream,
                                      int ev_idx,
                                      bool is_chunked,
                                      bool release_streaming_on_done,
                                      std::string& err) noexcept {
    void* slot_ptr = nullptr;
    void* copy_stream = nullptr;
    void* d2h_stream = nullptr;
    void* bounce[2] = {nullptr, nullptr};
    size_t bounce_bytes = kParkRingPieceBytes;
#ifndef STRATA_PARK_RING_CPU_STANDALONE
    cudaEvent_t src_ev = nullptr;
    cudaEvent_t kv_d2d_ev = nullptr;
    cudaEvent_t piece_ev[2] = {nullptr, nullptr};
#endif
    {
        std::lock_guard<std::mutex> lk(r.mu);
        slot_ptr = slot ? slot->ptr : nullptr;
        bounce[0] = r.host_bounce[0];
        bounce[1] = r.host_bounce[1];
        bounce_bytes = (r.host_bounce_bytes > 0u) ? r.host_bounce_bytes : kParkRingPieceBytes;
#ifndef STRATA_PARK_RING_CPU_STANDALONE
        copy_stream = r.copy_stream;
        d2h_stream = r.d2h_stream;
        src_ev = r.src_ready_ev;
        // Prefer per-slot WAR event (`slot->d2d_copy_done_ev`) to eliminate 2-slot event aliasing.
        kv_d2d_ev = (slot && slot->d2d_copy_done_ev != nullptr)
            ? slot->d2d_copy_done_ev
            : r.kv_d2d_done_ev[ev_idx & 1];
        piece_ev[0] = r.d2h_piece_ev[0];
        piece_ev[1] = r.d2h_piece_ev[1];
#endif
    }
    (void) ev_idx;

    if (mock_enabled(mock) && mock.on_kv_launch) {
        mock.on_kv_launch(dev, src_stream, slot_tag);
    }

    bool d2d_ok = true;
    bool d2d_ev_recorded = false;
    {
        std::lock_guard<std::mutex> clk(r.copy_exec_mu);
#ifndef STRATA_PARK_RING_CPU_STANDALONE
        if (!mock_enabled(mock) && src_stream != nullptr) {
            const strata::core::OnDevice on(dev);
            cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
            const bool can_fence_src =
                (cudaStreamIsCapturing(static_cast<cudaStream_t>(src_stream), &cap) == cudaSuccess) &&
                (cap == cudaStreamCaptureStatusNone);
            if (!can_fence_src) {
                (void) cudaGetLastError();
            } else if (cudaEventRecord(src_ev, static_cast<cudaStream_t>(src_stream)) != cudaSuccess ||
                       cudaStreamWaitEvent(static_cast<cudaStream_t>(copy_stream), src_ev, 0) != cudaSuccess) {
                err = std::string("park ring kv src fence: ") + cudaGetErrorString(cudaGetLastError());
                d2d_ok = false;
            }
        }
#else
        (void) src_stream;
#endif
        if (d2d_ok) {
            // Unified fused `uint4` single-launch D2D pack of ALL staged regions into `slot_ptr`!
            d2d_ok = run_fused_d2d_copies(dev, mock, copies, copy_stream, err);
        }
#ifndef STRATA_PARK_RING_CPU_STANDALONE
        if (d2d_ok && !mock_enabled(mock)) {
            const strata::core::OnDevice on(dev);
            // Record `kv_d2d_ev` on `copy_stream` WITHOUT blocking the foreground thread.
            // Both `d2h_stream` (in the async worker) and subsequent writer streams fence on `kv_d2d_ev`.
            if (cudaEventRecord(kv_d2d_ev, static_cast<cudaStream_t>(copy_stream)) != cudaSuccess) {
                err = std::string("park ring kv d2d event record: ") + cudaGetErrorString(cudaGetLastError());
                d2d_ok = false;
            } else {
                d2d_ev_recorded = true;
                r.last_kv_d2d_ev_idx = ev_idx & 1;
                if (src_stream != nullptr) {
                    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
                    if (cudaStreamIsCapturing(static_cast<cudaStream_t>(src_stream), &cap) == cudaSuccess &&
                        cap == cudaStreamCaptureStatusNone) {
                        if (cudaStreamWaitEvent(static_cast<cudaStream_t>(src_stream), kv_d2d_ev, 0) != cudaSuccess) {
                            err = std::string("park ring kv d2d wait event: ") +
                                  cudaGetErrorString(cudaGetLastError());
                            d2d_ok = false;
                        }
                    } else {
                        (void) cudaGetLastError();
                    }
                }
            }
        } else if (d2d_ok) {
            d2d_ev_recorded = true;
            r.last_kv_d2d_ev_idx = ev_idx & 1;
        }
#else
        if (d2d_ok) {
            d2d_ev_recorded = true;
            r.last_kv_d2d_ev_idx = ev_idx & 1;
        }
#endif
    }

    if (!d2d_ok) {
        std::lock_guard<std::mutex> lk(r.mu);
        slot->writing = false;
        slot->d2d_busy = false;
        slot->d2d_fence_pending = false;
        slot->d2d_event_recorded = false;
        slot->d2h_busy = false;
        if (release_streaming_on_done) slot->streaming_pinned = false;
        slot->tag = 0;
        slot->used = 0;
        slot->parts.clear();
        r.cv.notify_all();
        return false;
    }

    if (spans.empty()) {
        std::lock_guard<std::mutex> lk(r.mu);
        slot->writing = false;
        slot->d2d_busy = false;
        slot->d2d_fence_pending = true;
        slot->d2d_event_recorded = d2d_ev_recorded;
        slot->war_fence_gen_id = slot->slot_gen_id;
        slot->n_fenced_streams = 0;
        if (release_streaming_on_done) {
            slot->streaming_pinned = false;
            if (is_chunked) {
                slot->tag = 0;
                slot->used = 0;
            }
        }
        r.cv.notify_all();
        return true;
    }

    auto runs = park_ring_coalesce_d2h_runs_agx(spans, bounce_bytes);
    // Join any prior in-flight KV D2H on THIS device before reusing the 2x(4/8/16 MiB) pinned bounce buffers.
    // Note: the new tile's D2D pack on `copy_stream` was ALREADY enqueued above, overlapping with the
    // tail of the prior tile's D2H.
    if (!join_dev_kv_d2h(r, 0)) {
        std::lock_guard<std::mutex> lk(r.mu);
        slot->writing = false;
        slot->d2d_busy = false;
        slot->d2d_fence_pending = false;
        slot->d2d_event_recorded = false;
        slot->d2h_busy = false;
        if (release_streaming_on_done) slot->streaming_pinned = false;
        slot->tag = 0;
        slot->used = 0;
        slot->parts.clear();
        r.cv.notify_all();
        err = "park ring kv: prior async tile D2H failed";
        return false;
    }

    {
        // Atomically hand pin from `writing` -> `d2d_busy` + `d2h_busy` with per-slot WAR fence pending.
        std::lock_guard<std::mutex> lk(r.mu);
        slot->writing = false;
        slot->d2d_busy = true;
        slot->d2d_fence_pending = true;
        slot->d2d_event_recorded = d2d_ev_recorded;
        slot->war_fence_gen_id = slot->slot_gen_id;
        slot->n_fenced_streams = 0;
        slot->d2h_busy = true;
        ++r.d2h_launches;
        r.d2h_coalesced_runs += runs.size();
        if (is_chunked) ++r.chunked_tile_flushes;
    }

    std::future<int> prev_fut;
    {
        std::lock_guard<std::mutex> dlk(r.d2h_mu);
        if (r.d2h_kv_pending.valid()) prev_fut = std::move(r.d2h_kv_pending);
        r.active_d2h.fetch_add(1u, std::memory_order_acq_rel);
        registry().total_active_d2h.fetch_add(1u, std::memory_order_acq_rel);
        r.d2h_kv_slot_tag = slot_tag;
        r.d2h_kv_tx_tag = (tx_tag != 0ULL) ? tx_tag : slot_tag;
        r.d2h_kv_pending = std::async(
            std::launch::async,
            [&r, slot, dev, mock, runs = std::move(runs), slot_ptr, bounce0 = bounce[0], bounce1 = bounce[1],
             d2h_stream, is_chunked, release_streaming_on_done
#ifndef STRATA_PARK_RING_CPU_STANDALONE
             , kv_d2d_ev, pe0 = piece_ev[0], pe1 = piece_ev[1]
#endif
            ]() -> int {
                park_ring_bg_thread_placement();
                struct BusyGuard {
                    ParkDevRing* ring;
                    std::shared_ptr<RingSlot> sp;
                    bool chunked_mode;
                    bool release_stream;
                    ~BusyGuard() noexcept {
                        {
                            std::lock_guard<std::mutex> lk(ring->mu);
                            sp->d2d_busy = false;
                            sp->d2h_busy = false;
                            if (release_stream) sp->streaming_pinned = false;
                            if (chunked_mode && !sp->streaming_pinned) {
                                sp->tag = 0;
                                sp->used = 0;
                                sp->parts.clear();
                            }
                            ring->active_d2h.fetch_sub(1u, std::memory_order_release);
                            registry().total_active_d2h.fetch_sub(1u, std::memory_order_release);
                        }
                        ring->cv.notify_all();
                    }
                } guard{&r, slot, is_chunked, release_streaming_on_done};
                int rc = 0;
                {
                    std::lock_guard<std::mutex> xlk(r.d2h_exec_mu);
                    if (mock_enabled(mock)) {
                        for (const auto& run : runs) {
                            mock.copy_d2h(dev, bounce0, static_cast<const uint8_t*>(slot_ptr) + run.src_offset, run.total_bytes);
                            for (const auto& pc : run.pieces) {
                                std::memcpy(pc.dst, static_cast<const uint8_t*>(bounce0) + pc.bounce_offset, pc.bytes);
                            }
                        }
                    }
#ifdef STRATA_PARK_RING_CPU_STANDALONE
                    else {
                        (void) bounce1; (void) d2h_stream;
                        rc = -1;
                    }
#else
                    else {
                        const strata::core::OnDevice on(dev);
                        void* bbuf[2] = {bounce0, bounce1};
                        cudaEvent_t evs[2] = {pe0, pe1};
                        const ParkCoalescedRun* held[2] = {nullptr, nullptr};
                        int b = 0;
                        // Fence `d2h_stream` on `kv_d2d_ev` inside the async worker (ZERO foreground stall).
                        cudaError_t ce = cudaStreamWaitEvent(static_cast<cudaStream_t>(d2h_stream), kv_d2d_ev, 0);
                        auto land = [&](int k) {
                            if (held[k] == nullptr || ce != cudaSuccess) return;
                            ce = cudaEventSynchronize(evs[k]);
                            if (ce == cudaSuccess) {
                                const bool use_nt = env().park_host_nt_copy;
                                for (const auto& pc : held[k]->pieces) {
                                    park_host_copy_bytes_agx(pc.dst, static_cast<const uint8_t*>(bbuf[k]) + pc.bounce_offset, pc.bytes, use_nt);
                                }
                            }
                            held[k] = nullptr;
                        };
                        for (const auto& run : runs) {
                            if (ce != cudaSuccess) break;
                            land(b);
                            if (ce == cudaSuccess) {
                                ce = cudaMemcpyAsync(bbuf[b],
                                                     static_cast<const uint8_t*>(slot_ptr) + run.src_offset,
                                                     run.total_bytes,
                                                     cudaMemcpyDeviceToHost,
                                                     static_cast<cudaStream_t>(d2h_stream));
                            }
                            if (ce == cudaSuccess) ce = cudaEventRecord(evs[b], static_cast<cudaStream_t>(d2h_stream));
                            if (ce == cudaSuccess) held[b] = &run;
                            b ^= 1;
                        }
                        land(b);
                        land(b ^ 1);
                        if (ce != cudaSuccess) {
                            (void) cudaGetLastError();
                            rc = -1;
                        }
                    }
#endif
                }
                return rc;
            });
    }
    if (prev_fut.valid()) (void) prev_fut.get();
    return true;
}

}  // namespace

bool park_ring_kv_begin_agx(int dev, size_t need, void* src_stream) noexcept {
    if (!env().park_per_device_ring || need == 0) return false;
    auto* r = ring_for_dev(dev);
    if (r == nullptr) return false;
    const auto mock = snapshot_mock_ops();

    // Join ONLY this device's prior KV D2H so bounce buffer is free without touching other GPUs.
    (void) join_dev_kv_d2h(*r);

    // Reserve padded capacity for up to 32 aligned regions (+16 KiB alignment headroom).
    const size_t padded_need = align256(need) + size_t{16384};
    uint64_t effective_budget = 0ULL;
    std::shared_ptr<RingSlot> slot =
        acquire_slot_for_write(*r, mock, padded_need, /*is_ckpt=*/false, src_stream, &effective_budget);
    auto resolve_tx_src_stream = [&]() noexcept -> void* {
        void* s = src_stream;
#ifndef STRATA_PARK_RING_CPU_STANDALONE
        if (s == nullptr && !mock_enabled(mock) && !is_stream_capturing(*r, mock, nullptr)) {
            s = resolve_private_src_stream_cuda(dev, /*create_if_missing=*/true);
        }
#endif
        return s;
    };
    if (slot) {
        void* tx_src_stream = resolve_tx_src_stream();
        std::lock_guard<std::mutex> lk(r->mu);
        r->kv_tx = {};
        r->kv_tx.active = true;
        r->kv_tx.chunked = false;
        r->kv_tx.cur_tile = 0;
        r->kv_tx.slot = std::move(slot);
        r->kv_tx.slot_gen_id = r->kv_tx.slot->slot_gen_id;
        r->kv_tx.slot_tag = r->kv_tx.slot->tag;
        r->kv_tx.src_stream = tx_src_stream;
        return true;
    }

    // Chunked ring-streaming fallback (`<= 64 MiB` tiles) when `padded_need > effective_budget` OR
    // full-KV allocation exceeds headroom above `floor_bytes`, avoiding slow unpinned sync D2H.
    const uint64_t budget = effective_budget;
    if (budget < kParkRingStreamMinTileBytes) {
        std::lock_guard<std::mutex> lk(r->mu);
        r->kv_tx = {};
        return false;
    }
    size_t tile_want = std::min<size_t>(kParkRingStreamTileBytes,
                                        std::min<size_t>(static_cast<size_t>(budget), round_up_16m(padded_need)));
    std::shared_ptr<RingSlot> tile0;
    while (tile_want >= kParkRingStreamMinTileBytes) {
        tile0 = acquire_slot_for_write(*r, mock, tile_want, /*is_ckpt=*/false, src_stream);
        if (tile0) break;
        tile_want /= 2u;
    }
    if (!tile0) {
        std::lock_guard<std::mutex> lk(r->mu);
        r->kv_tx = {};
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(r->mu);
        tile0->streaming_pinned = true;
    }

    // Opportunistically acquire a 2nd ping-pong tile (`<= 64 MiB`) if budget & floor allow so
    // `copy_stream` D2D overlaps with `d2h_stream` PCIe DMA.
    std::shared_ptr<RingSlot> tile1;
    if (tile0->cap * 2u <= static_cast<size_t>(budget)) {
        tile1 = acquire_slot_for_write(*r, mock, tile0->cap, /*is_ckpt=*/false, src_stream);
        if (tile1) {
            std::lock_guard<std::mutex> lk(r->mu);
            tile1->streaming_pinned = true;
            tile1->writing = false;
        }
    }

    void* tx_src_stream = resolve_tx_src_stream();
    std::lock_guard<std::mutex> lk(r->mu);
    r->kv_tx = {};
    r->kv_tx.active = true;
    r->kv_tx.chunked = true;
    r->kv_tx.cur_tile = 0;
    r->kv_tx.slot = tile0;
    r->kv_tx.slot_gen_id = tile0->slot_gen_id;
    r->kv_tx.slot_tag = tile0->tag;
    r->kv_tx.src_stream = tx_src_stream;
    r->kv_tx.tile_slots.push_back(std::move(tile0));
    if (tile1) r->kv_tx.tile_slots.push_back(std::move(tile1));
    return true;
}

int park_ring_kv_stage_part_agx(int dev,
                                uint64_t img_tag,
                                size_t part_idx,
                                const void* dev_src,
                                size_t size_bytes,
                                size_t keep_bytes,
                                const std::vector<ParkD2hSpan>& host_targets,
                                std::string& err,
                                void* src_stream) noexcept {
    if (!env().park_per_device_ring) return 0;
    auto* r = ring_for_dev(dev);
    if (r == nullptr) return 0;

    bool chunked = false;
    {
        std::lock_guard<std::mutex> lk(r->mu);
        if (!r->kv_tx.active || !r->kv_tx.slot) return 0;
        chunked = r->kv_tx.chunked;
        if (!chunked) {
            RingSlot* s = r->kv_tx.slot.get();
            if (s->slot_gen_id != r->kv_tx.slot_gen_id) return 0;
            if (size_bytes == 0) return 1;
            if (dev_src == nullptr) {
                err = "park ring kv stage: null device source";
                return -1;
            }
            const size_t at0 = align256(s->used);
            if (at0 + size_bytes > s->cap) return 0;  // fall back cleanly to sync copy for this part

            s->used = at0 + size_bytes;
            s->parts.push_back({img_tag, part_idx, at0, size_bytes});
            r->kv_tx.d2d_copies.push_back({dev_src, static_cast<uint8_t*>(s->ptr) + at0, size_bytes});

            // Queue ONLY bytes past kept prefix (`[keep_bytes, size_bytes)`) for coalesced async D2H.
            for (const auto& sp : host_targets) {
                if (sp.dst != nullptr && sp.bytes > 0) {
                    r->kv_tx.d2h_spans.push_back({sp.dst, at0 + sp.src_offset, sp.bytes});
                }
            }
            (void) keep_bytes;
            return 1;
        }
    }

    // Ring-streaming: Chunked ring-streaming mode (`<= 64 MiB` tiles). Stream every `[keep_bytes, size_bytes)`
    // host target span cleanly through the active ping-pong VRAM tiles (no VRAM ring-hit parts stored).
    if (size_bytes == 0 || host_targets.empty()) return 1;
    if (dev_src == nullptr) {
        err = "park ring kv stage (chunked): null device source";
        return -1;
    }
    const auto mock = snapshot_mock_ops();
    const auto* src_bytes = static_cast<const uint8_t*>(dev_src);

    auto flush_cur_tile_and_advance = [&]() -> bool {
        std::shared_ptr<RingSlot> flush_slot;
        uint64_t flush_tag = 0;
        uint64_t tx_tag = 0;
        void* flush_src_stream = src_stream;
        int flush_ev_idx = 0;
        std::vector<PendingD2dCopy> copies;
        std::vector<ParkD2hSpan> spans;
        size_t next_idx = 0;
        {
            std::lock_guard<std::mutex> lk(r->mu);
            if (!r->kv_tx.active || !r->kv_tx.chunked || r->kv_tx.tile_slots.empty()) return false;
            flush_ev_idx = static_cast<int>(r->kv_tx.cur_tile & 1u);
            flush_slot = r->kv_tx.tile_slots[r->kv_tx.cur_tile];
            flush_tag = (flush_slot != nullptr) ? flush_slot->tag : 0ULL;
            tx_tag = r->kv_tx.slot_tag;
            if (flush_src_stream == nullptr) flush_src_stream = r->kv_tx.src_stream;
            copies.swap(r->kv_tx.d2d_copies);
            spans.swap(r->kv_tx.d2h_spans);
            next_idx = (r->kv_tx.cur_tile + 1u) % r->kv_tx.tile_slots.size();
        }
#ifndef STRATA_PARK_RING_CPU_STANDALONE
        if (flush_src_stream == nullptr && !mock_enabled(mock)) {
            flush_src_stream = resolve_private_src_stream_cuda(dev, /*create_if_missing=*/false);
        }
#endif
        if (!copies.empty()) {
            if (!launch_kv_slot_d2d_and_async_d2h(*r, dev, mock, flush_slot, flush_tag, tx_tag,
                                                   std::move(copies), std::move(spans),
                                                   flush_src_stream, flush_ev_idx,
                                                   /*is_chunked=*/true,
                                                   /*release_streaming_on_done=*/false, err)) {
                return false;
            }
        }
        // Switch to `next_idx` tile and wait ONLY if its previous D2H is still running.
        std::unique_lock<std::mutex> lk(r->mu);
        if (!r->kv_tx.active || !r->kv_tx.chunked || next_idx >= r->kv_tx.tile_slots.size()) return false;
        auto& next_slot = r->kv_tx.tile_slots[next_idx];
        r->cv.wait(lk, [&] { return !next_slot->d2h_busy; });
        next_slot->used = 0;
        next_slot->writing = true;
        next_slot->d2d_event_recorded = false;
        r->kv_tx.cur_tile = next_idx;
        r->kv_tx.slot = next_slot;
        r->kv_tx.slot_gen_id = next_slot->slot_gen_id;
        return true;
    };

    for (const auto& sp : host_targets) {
        if (sp.dst == nullptr || sp.bytes == 0) continue;
        size_t off = 0;
        while (off < sp.bytes) {
            size_t avail = 0;
            {
                std::lock_guard<std::mutex> lk(r->mu);
                if (!r->kv_tx.active || !r->kv_tx.slot) return 0;
                RingSlot* s = r->kv_tx.slot.get();
                const size_t at0 = align256(s->used);
                avail = (at0 < s->cap) ? (s->cap - at0) : 0u;
                if (avail > 0u) {
                    const size_t take = std::min(sp.bytes - off, avail);
                    s->used = at0 + take;
                    r->kv_tx.d2d_copies.push_back({src_bytes + sp.src_offset + off,
                                                   static_cast<uint8_t*>(s->ptr) + at0,
                                                   take});
                    r->kv_tx.d2h_spans.push_back({sp.dst + off, at0, take});
                    off += take;
                    continue;
                }
            }
            if (!flush_cur_tile_and_advance()) return -1;
        }
    }
    (void) img_tag;
    (void) part_idx;
    (void) keep_bytes;
    return 1;
}

bool park_ring_kv_launch_agx(int dev, std::string& err, void* src_stream) noexcept {
    if (!env().park_per_device_ring) return true;
    auto* r = ring_for_dev(dev);
    if (r == nullptr) return true;
    const auto mock = snapshot_mock_ops();

    std::shared_ptr<RingSlot> slot;
    std::vector<std::shared_ptr<RingSlot>> other_tiles;
    uint64_t slot_tag = 0;
    uint64_t tx_tag = 0;
    void* launch_src_stream = src_stream;
    bool is_chunked = false;
    int ev_idx = 0;
    std::vector<PendingD2dCopy> copies;
    std::vector<ParkD2hSpan> spans;
    {
        std::lock_guard<std::mutex> lk(r->mu);
        if (!r->kv_tx.active || !r->kv_tx.slot) return true;
        r->kv_tx.active = false;
        is_chunked = r->kv_tx.chunked;
        ev_idx = is_chunked ? static_cast<int>(r->kv_tx.cur_tile & 1u) : 0;
        slot = std::move(r->kv_tx.slot);
        tx_tag = r->kv_tx.slot_tag;
        slot_tag = (slot != nullptr && slot->tag != 0ULL) ? slot->tag : tx_tag;
        if (launch_src_stream == nullptr) launch_src_stream = r->kv_tx.src_stream;
        r->kv_tx.src_stream = nullptr;
        copies.swap(r->kv_tx.d2d_copies);
        spans.swap(r->kv_tx.d2h_spans);
        for (auto& ts : r->kv_tx.tile_slots) {
            if (ts && ts.get() != slot.get()) other_tiles.push_back(std::move(ts));
        }
        r->kv_tx.tile_slots.clear();
        r->kv_tx.chunked = false;
        r->kv_tx.cur_tile = 0;
    }

    // Release streaming pin on secondary ping-pong tile(s) once their in-flight D2H completes
    // (or immediately if idle).
    if (!other_tiles.empty()) {
        std::lock_guard<std::mutex> lk(r->mu);
        for (auto& ot : other_tiles) {
            ot->writing = false;
            ot->streaming_pinned = false;
            if (!ot->d2h_busy) {
                ot->tag = 0;
                ot->used = 0;
                ot->parts.clear();
            }
        }
        r->cv.notify_all();
    }

    return launch_kv_slot_d2d_and_async_d2h(*r, dev, mock, std::move(slot), slot_tag, tx_tag,
                                            std::move(copies), std::move(spans),
                                            launch_src_stream, ev_idx, is_chunked,
                                            /*release_streaming_on_done=*/is_chunked, err);
}

bool park_ring_kv_fence_slot_agx(int dev, uint64_t slot_tag, void* dst_stream) noexcept {
    if (!env().park_per_device_ring) return true;
    auto* r = ring_for_dev(dev);
    if (r == nullptr) return true;
    const auto mock = snapshot_mock_ops();
    const bool capturing = is_stream_capturing(*r, mock, dst_stream);

    struct FenceTarget {
        std::shared_ptr<RingSlot> slot;
        uint64_t tag = 0;
        uint64_t gen_id = 0;
        bool     busy_for_capture = false;
        bool     can_query_done = false;
        bool     has_slot_ev = true;
        bool     already_done = false;
#ifndef STRATA_PARK_RING_CPU_STANDALONE
        cudaEvent_t ev = nullptr;
#endif
    };
    std::vector<FenceTarget> targets;
    auto stream_already_fenced = [](const RingSlot& s, void* stream_ptr) noexcept -> bool {
        if (stream_ptr == nullptr) return false;
        for (uint8_t i = 0; i < s.n_fenced_streams; ++i) {
            if (s.fenced_streams[i] == stream_ptr) return true;
        }
        return false;
    };
    {
        std::lock_guard<std::mutex> lk(r->mu);
        for (const auto& sp : r->slots) {
            if (sp->is_ckpt) continue;
            if (slot_tag != 0 && sp->tag != slot_tag) continue;
            if (capturing) {
                const bool busy_cap = sp->readers > 0 || sp->fence_pins > 0 || sp->writing ||
                                      sp->d2d_busy || sp->d2h_busy || sp->d2d_fence_pending;
                if (!busy_cap) continue;
                FenceTarget ft{};
                ft.tag = sp->tag;
                ft.gen_id = sp->war_fence_gen_id != 0 ? sp->war_fence_gen_id : sp->slot_gen_id;
                ft.busy_for_capture = true;
                targets.push_back(std::move(ft));
                continue;
            }
            // Narrow writer WAR fence strictly to slots with active/pending D2D (`writing || d2d_busy || d2d_fence_pending`).
            // Slots that are only `d2h_busy` or `readers > 0` read the ring slot, never the session KV.
            const bool need_fence = sp->writing || sp->d2d_busy || sp->d2d_fence_pending;
            if (!need_fence) continue;
            if (!sp->writing && sp->d2d_event_recorded && stream_already_fenced(*sp, dst_stream)) continue;
            // Pin `RingSlot` via `fence_pins` + `shared_ptr` BEFORE releasing `r->mu` so neither
            // LRU eviction nor `release_all` can destroy `sp->d2d_copy_done_ev` mid-fence.
            ++sp->fence_pins;
            FenceTarget ft{};
            ft.slot = sp;
            ft.tag = sp->tag;
            ft.gen_id = sp->war_fence_gen_id != 0 ? sp->war_fence_gen_id : sp->slot_gen_id;
            ft.can_query_done = !sp->writing && sp->d2d_event_recorded;
            ft.has_slot_ev = sp->has_slot_ev;
#ifndef STRATA_PARK_RING_CPU_STANDALONE
            ft.ev = sp->d2d_copy_done_ev;
#endif
            targets.push_back(std::move(ft));
        }
    }

    if (capturing) {
        // Capture-mode safety: NEVER silently skip a WAR fence while a slot has active readers/D2D/D2H.
        // Hard-ban reusing an in-flight slot during capture (caller must pick a free slot or fence first).
        for (const auto& ft : targets) {
            if (ft.busy_for_capture) {
                if (mock_enabled(mock) && mock.on_war_fence) {
                    mock.on_war_fence(dev, ft.tag, ft.gen_id, dst_stream, true);
                }
                return false;
            }
        }
        return true;
    }

    // Idle fast-path: zero busy D2D slots -> return immediately WITHOUT acquiring `copy_exec_mu`!
    if (targets.empty()) return true;

    bool fence_succeeded = false;
    struct FencePinGuard {
        ParkDevRing* ring;
        std::vector<FenceTarget>& tgts;
        void* dst_s;
        bool& ok_ref;
        ~FencePinGuard() noexcept {
            {
                std::lock_guard<std::mutex> lk(ring->mu);
                for (auto& ft : tgts) {
                    if (!ft.slot) continue;
                    const bool ev_ready = ft.can_query_done && !ft.slot->writing && ft.slot->d2d_event_recorded;
                    if (ft.already_done && ev_ready && ft.slot->war_fence_gen_id == ft.gen_id) {
                        ft.slot->d2d_busy = false;
                        ft.slot->d2d_fence_pending = false;
                        ft.slot->n_fenced_streams = 0;
                    } else if (ok_ref && ev_ready && ft.slot->war_fence_gen_id == ft.gen_id) {
                        if (!ft.slot->d2d_busy) {
                            ft.slot->d2d_fence_pending = false;
                            ft.slot->n_fenced_streams = 0;
                        } else if (dst_s != nullptr && ft.slot->n_fenced_streams < ft.slot->fenced_streams.size()) {
                            bool exists = false;
                            for (uint8_t i = 0; i < ft.slot->n_fenced_streams; ++i) {
                                if (ft.slot->fenced_streams[i] == dst_s) { exists = true; break; }
                            }
                            if (!exists) ft.slot->fenced_streams[ft.slot->n_fenced_streams++] = dst_s;
                        }
                    }
                    if (ft.slot->fence_pins > 0) --ft.slot->fence_pins;
                }
            }
            ring->cv.notify_all();
        }
    } pin_guard{r, targets, dst_stream, fence_succeeded};

    if (mock_enabled(mock)) {
        bool any_pending_ev = false;
        for (auto& ft : targets) {
            if (!ft.can_query_done || !ft.has_slot_ev) {
                any_pending_ev = true;
                continue;
            }
            if (mock.mock_event_query_ready && mock.mock_event_query_ready(dev, ft.tag, true)) {
                ft.already_done = true;
            } else {
                any_pending_ev = true;
            }
        }
        if (any_pending_ev) {
            std::lock_guard<std::mutex> clk(r->copy_exec_mu);
            const int fb_idx = r->last_kv_d2d_ev_idx;
            for (const auto& ft : targets) {
                if (ft.already_done) continue;
                const bool use_fallback = !ft.has_slot_ev;
                if (use_fallback && (fb_idx < 0 || fb_idx > 1)) continue;
                if (mock.on_event_wait) {
                    mock.on_event_wait(dev, ft.tag, dst_stream, use_fallback);
                }
            }
        }
        for (const auto& ft : targets) {
            if (mock.on_war_fence) {
                mock.on_war_fence(dev, ft.tag, ft.gen_id, dst_stream, false);
            }
        }
        fence_succeeded = true;
        return true;
    }
#ifdef STRATA_PARK_RING_CPU_STANDALONE
    (void) dst_stream;
    fence_succeeded = true;
    return true;
#else
    if (dst_stream == nullptr) {
        fence_succeeded = true;
        return true;
    }
    const strata::core::OnDevice on(dev);
    bool any_pending_ev = false;
    for (auto& ft : targets) {
        // Skip `cudaEventQuery(ft.ev) == cudaSuccess` shortcut when `sp->writing || !sp->d2d_event_recorded`
        // (an unrecorded or prior-gen event reports `cudaSuccess`!) or when `ft.ev == nullptr`
        // (must fall back to `r->kv_d2d_done_ev[r->last_kv_d2d_ev_idx]` under `copy_exec_mu`).
        if (!ft.can_query_done || ft.ev == nullptr) {
            any_pending_ev = true;
            continue;
        }
        // Non-blocking GPU query: if D2D pack already completed on silicon, skip `copy_exec_mu` & wait.
        const cudaError_t qe = cudaEventQuery(ft.ev);
        if (qe == cudaSuccess) {
            ft.already_done = true;
        } else {
            if (qe != cudaErrorNotReady) (void) cudaGetLastError();
            any_pending_ev = true;
        }
    }
    bool all_fenced = true;
    if (any_pending_ev) {
        std::lock_guard<std::mutex> clk(r->copy_exec_mu);
        const int fb_idx = r->last_kv_d2d_ev_idx;
        cudaEvent_t fallback_ev = (fb_idx >= 0 && fb_idx <= 1) ? r->kv_d2d_done_ev[fb_idx] : nullptr;
        for (const auto& ft : targets) {
            if (ft.already_done) continue;
            cudaEvent_t wait_ev = (ft.ev != nullptr) ? ft.ev : fallback_ev;
            if (wait_ev == nullptr) {
                all_fenced = false;
                continue;
            }
            if (cudaStreamWaitEvent(static_cast<cudaStream_t>(dst_stream), wait_ev, 0) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
        }
    }
    fence_succeeded = all_fenced;
    return all_fenced;
#endif
}

bool park_ring_kv_fence_stream_agx(int dev, void* dst_stream) noexcept {
    if (!env().park_per_device_ring) return true;
    if (dst_stream == nullptr && !g_mock_active.load(std::memory_order_acquire)) return true;
    if (env().park_async_pipeline || g_mock_active.load(std::memory_order_acquire)) {
        return park_ring_kv_fence_slot_agx(dev, 0, dst_stream);
    }
    auto* r = ring_for_dev(dev);
    if (r == nullptr) return true;
#ifdef STRATA_PARK_RING_CPU_STANDALONE
    (void) dev;
    return true;
#else
    bool any_d2d = false;
    {
        std::lock_guard<std::mutex> lk(r->mu);
        for (const auto& sp : r->slots) {
            if (!sp->is_ckpt && (sp->writing || sp->d2d_busy || sp->d2d_fence_pending)) {
                any_d2d = true;
                break;
            }
        }
    }
    if (!any_d2d) return true;
    std::lock_guard<std::mutex> clk(r->copy_exec_mu);
    const int idx = r->last_kv_d2d_ev_idx;
    if (idx < 0 || idx > 1 || r->kv_d2d_done_ev[idx] == nullptr) return true;
    const strata::core::OnDevice on(dev);
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(static_cast<cudaStream_t>(dst_stream), &cap) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (cap != cudaStreamCaptureStatusNone) return true;
    if (cudaStreamWaitEvent(static_cast<cudaStream_t>(dst_stream), r->kv_d2d_done_ev[idx], 0) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
#endif
}

bool park_ring_sync_direct_slot_copy_streams_agx(int dev,
                                                 void* ver_stream,
                                                 void* ver_b_stream,
                                                 void* pf_stream,
                                                 void* green_stream) noexcept {
#ifdef STRATA_PARK_RING_CPU_STANDALONE
    (void) ver_b_stream;
    (void) pf_stream;
    (void) green_stream;
    return park_ring_kv_fence_slot_agx(dev, 0, ver_stream);
#else
    if (g_mock_active.load(std::memory_order_acquire)) {
        return park_ring_kv_fence_slot_agx(dev, 0, ver_stream);
    }
    const strata::core::OnDevice on(dev);
    void* priv_s = resolve_private_src_stream_cuda(dev, /*create_if_missing=*/false);
    std::array<void*, 5> streams = {ver_stream, ver_b_stream, pf_stream, green_stream, priv_s};
    for (size_t i = 0; i < streams.size(); ++i) {
        void* s = streams[i];
        if (s == nullptr) continue;
        bool dup = false;
        for (size_t j = 0; j < i; ++j) {
            if (streams[j] == s) { dup = true; break; }
        }
        if (dup) continue;
        if (single_stream_capturing_cuda(static_cast<cudaStream_t>(s))) continue;
        if (cudaStreamSynchronize(static_cast<cudaStream_t>(s)) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    // Synchronize the legacy/default stream (does NOT block on `cudaStreamNonBlocking` `d2h_stream` / `ckpt_d2h_stream`!).
    if (cudaStreamSynchronize(nullptr) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    // Order ALL compute/copy writer streams (verifier, prefill, green, private) after any active per-slot KV park `d2d_copy_done_ev`.
    void* fence_priv = priv_s != nullptr ? priv_s : resolve_private_src_stream_cuda(dev, /*create_if_missing=*/true);
    std::array<void*, 5> fence_streams = {ver_stream, ver_b_stream, pf_stream, green_stream, fence_priv};
    for (size_t i = 0; i < fence_streams.size(); ++i) {
        void* s = fence_streams[i];
        if (s == nullptr) continue;
        bool dup = false;
        for (size_t j = 0; j < i; ++j) {
            if (fence_streams[j] == s) { dup = true; break; }
        }
        if (dup) continue;
        if (!park_ring_kv_fence_slot_agx(dev, 0, s)) return false;
    }
    return true;
#endif
}

bool park_ring_slot_is_reusable_during_capture_agx(int dev, uint64_t slot_tag) noexcept {
    auto* r = ring_for_dev(dev);
    if (r == nullptr) return true;
    std::lock_guard<std::mutex> lk(r->mu);
    for (const auto& sp : r->slots) {
        if (slot_tag != 0 && sp->tag != slot_tag) continue;
        if (sp->readers > 0 || sp->fence_pins > 0 || sp->writing || sp->d2h_busy || sp->d2d_busy || sp->d2d_fence_pending) {
            return false;
        }
    }
    return true;
}

ScopedParkCkptSrcStreamAgx::ScopedParkCkptSrcStreamAgx(void* pf_stream, void* ver_stream) noexcept
    : prev_pf(g_tl_ckpt_pf_stream), prev_ver(g_tl_ckpt_ver_stream) {
    g_tl_ckpt_pf_stream = pf_stream;
    g_tl_ckpt_ver_stream = ver_stream;
}

ScopedParkCkptSrcStreamAgx::~ScopedParkCkptSrcStreamAgx() noexcept {
    g_tl_ckpt_pf_stream = prev_pf;
    g_tl_ckpt_ver_stream = prev_ver;
}

bool park_ring_arm_ckpt_stream_fence_agx(int dev, void* pf_stream, void* ver_stream, std::string& err) noexcept {
    auto* r = ring_for_dev(dev);
    if (r == nullptr) return true;
    const auto mock = snapshot_mock_ops();
    if (mock_enabled(mock)) return true;
#ifdef STRATA_PARK_RING_CPU_STANDALONE
    (void) pf_stream; (void) ver_stream; (void) err;
    return true;
#else
    {
        std::lock_guard<std::mutex> alk(park_ring_dev_vram_alloc_mu_agx(dev));
        const bool cap = is_stream_capturing(*r, mock, pf_stream);
        if (!ensure_dev_resources(*r, mock, cap)) {
            err = "park ring: failed to initialize device resources for stream-ordered ckpt";
            return false;
        }
    }
    cudaStream_t copy_s = nullptr;
    cudaEvent_t src_ev = nullptr;
    {
        std::lock_guard<std::mutex> lk(r->mu);
        copy_s = r->copy_stream;
        src_ev = r->src_ready_ev;
    }
    const strata::core::OnDevice on(dev);
    cudaStream_t priv_s = nullptr;
    const bool have_priv = (strata::core::conversation_detail::private_stream(priv_s) == cudaSuccess && priv_s != nullptr);
    if (!have_priv) (void) cudaGetLastError();

    std::lock_guard<std::mutex> clk(r->copy_exec_mu);
    auto fence_one = [&](void* s_ptr) -> bool {
        if (s_ptr == nullptr) return true;
        auto* s = static_cast<cudaStream_t>(s_ptr);
        if (cudaEventRecord(src_ev, s) != cudaSuccess) {
            err = std::string("park ring ckpt stream fence record: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        if (copy_s != nullptr && cudaStreamWaitEvent(copy_s, src_ev, 0) != cudaSuccess) {
            err = std::string("park ring ckpt copy_stream wait: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        if (have_priv && priv_s != s && cudaStreamWaitEvent(priv_s, src_ev, 0) != cudaSuccess) {
            err = std::string("park ring ckpt private_stream wait: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        return true;
    };
    if (!fence_one(pf_stream)) return false;
    if (ver_stream != nullptr && ver_stream != pf_stream && !fence_one(ver_stream)) return false;
    return true;
#endif
}

void park_ring_kv_abandon_agx(int dev) noexcept {
    if (!env().park_per_device_ring) return;
    auto* r = ring_for_dev(dev);
    if (r == nullptr) return;
    bool was_chunked = false;
    {
        std::lock_guard<std::mutex> lk(r->mu);
        if (!r->kv_tx.active) return;
        was_chunked = r->kv_tx.chunked;
    }
    if (was_chunked) (void) join_dev_kv_d2h(*r, 0);
    std::lock_guard<std::mutex> lk(r->mu);
    if (!r->kv_tx.active) return;
    r->kv_tx.active = false;
    r->kv_tx.chunked = false;
    r->kv_tx.cur_tile = 0;
    for (auto& ts : r->kv_tx.tile_slots) {
        if (ts != nullptr) {
            ts->writing = false;
            ts->d2d_event_recorded = false;
            ts->streaming_pinned = false;
            ts->tag = 0;
            ts->used = 0;
            ts->parts.clear();
        }
    }
    r->kv_tx.tile_slots.clear();
    if (r->kv_tx.slot != nullptr) {
        r->kv_tx.slot->writing = false;
        r->kv_tx.slot->d2d_event_recorded = false;
        r->kv_tx.slot->streaming_pinned = false;
        r->kv_tx.slot->tag = 0;
        r->kv_tx.slot->used = 0;
        r->kv_tx.slot->parts.clear();
        r->kv_tx.slot = nullptr;
    }
    r->kv_tx.slot_tag = 0;
    r->kv_tx.src_stream = nullptr;
    r->kv_tx.d2d_copies.clear();
    r->kv_tx.d2h_spans.clear();
    r->cv.notify_all();
}

bool park_ring_kv_join_agx(int dev) noexcept {
    if (!env().park_per_device_ring) return true;
    auto& reg = registry();
    if (dev >= 0 && dev < kParkRingMaxDevs) {
        return join_dev_kv_d2h(reg.devs[static_cast<size_t>(dev)]);
    }
    bool ok = true;
    for (int d = 0; d < kParkRingMaxDevs; ++d) {
        if (!join_dev_kv_d2h(reg.devs[static_cast<size_t>(d)])) ok = false;
    }
    return ok;
}

bool park_ring_kv_join_cur_dev_agx() noexcept {
    if (!env().park_per_device_ring) return true;
    const int dev = park_ring_current_device_agx();
    return (dev >= 0) ? park_ring_kv_join_agx(dev) : true;
}

bool park_ring_kv_join_for_tag_agx(uint64_t slot_tag) noexcept {
    if (!env().park_per_device_ring) return true;
    const int d = decode_ring_tag_dev(slot_tag);
    if (d >= 0) return join_dev_kv_d2h(registry().devs[static_cast<size_t>(d)], slot_tag);
    return park_ring_kv_join_cur_dev_agx();
}

void park_ring_quiesce_device_agx(int dev) noexcept {
    if (!env().park_per_device_ring) return;
    auto* r = ring_for_dev(dev);
    if (r == nullptr) return;
    if (r->active_d2h.load(std::memory_order_acquire) == 0u) return;
    (void) join_dev_ckpt_d2h(*r, nullptr);
    (void) join_dev_kv_d2h(*r, 0);
    // Close concurrent-join hole: if another thread already moved the `std::future` out of
    // `d2h_ckpt_pending`/`d2h_kv_pending` and is still inside `fut.get()`, wait on `r->cv` until
    // the background worker's `~BusyGuard()` actually clears `active_d2h == 0` & `d2h_busy == false`!
    std::unique_lock<std::mutex> lk(r->mu);
    r->cv.wait(lk, [&] {
        if (r->active_d2h.load(std::memory_order_acquire) != 0u) return false;
        for (const auto& sp : r->slots) {
            if (sp->d2h_busy) return false;
        }
        return true;
    });
}

void park_ring_quiesce_all_devices_agx() noexcept {
    if (!env().park_per_device_ring) return;
    if (registry().total_active_d2h.load(std::memory_order_acquire) == 0u) return;
    for (int d = 0; d < kParkRingMaxDevs; ++d) {
        park_ring_quiesce_device_agx(d);
    }
}

uint32_t park_ring_total_active_d2h_agx() noexcept {
    return registry().total_active_d2h.load(std::memory_order_acquire);
}

uint64_t park_ring_kv_slot_tag_agx(int dev) noexcept {
    if (!env().park_per_device_ring) return 0;
    auto* r = ring_for_dev(dev);
    if (r == nullptr) return 0;
    std::lock_guard<std::mutex> lk(r->mu);
    return r->kv_tx.slot_tag;
}

bool park_ring_kv_has_tag_agx(int dev, uint64_t img_tag) noexcept {
    if (!env().park_per_device_ring || img_tag == 0) return false;
    auto* r = ring_for_dev(dev);
    if (r == nullptr) return false;
    std::lock_guard<std::mutex> lk(r->mu);
    for (const auto& sp : r->slots) {
        if (sp->is_ckpt || sp->writing || sp->tag == 0) continue;
        for (const auto& p : sp->parts) {
            if (p.img_tag == img_tag) return true;
        }
    }
    return false;
}

int park_ring_kv_restore_agx(int dev,
                             uint64_t img_tag,
                             const std::array<void*, 5>& dst,
                             const std::array<size_t, 5>& sizes,
                             std::string& err) noexcept {
    if (!env().park_per_device_ring || img_tag == 0) return 0;
    auto* r = ring_for_dev(dev);
    if (r == nullptr) return 0;
    const auto mock = snapshot_mock_ops();

    std::shared_ptr<RingSlot> hit;
    std::vector<PendingD2dCopy> copies;
    void* copy_stream = nullptr;
    {
        std::lock_guard<std::mutex> lk(r->mu);
        for (auto& sp : r->slots) {
            if (sp->is_ckpt || sp->writing || sp->tag == 0 || sp->ptr == nullptr) continue;
            std::array<bool, 5> have{};
            std::array<size_t, 5> off{};
            for (const auto& p : sp->parts) {
                if (p.img_tag == img_tag && p.part_idx < 5u && p.bytes >= sizes[p.part_idx]) {
                    have[p.part_idx] = true;
                    off[p.part_idx] = p.offset;
                }
            }
            bool complete = true;
            for (size_t i = 0; i < 5u; ++i) {
                if (sizes[i] > 0 && (!have[i] || dst[i] == nullptr)) {
                    complete = false;
                    break;
                }
            }
            if (complete) {
                hit = sp;
                hit->lru_tick = ++r->lru_clock;
                ++hit->readers;  // pin across unified fused D2D WITHOUT joining D2H.
                copies.reserve(5u);
                for (size_t i = 0; i < 5u; ++i) {
                    if (sizes[i] > 0) {
                        copies.push_back({static_cast<const uint8_t*>(hit->ptr) + off[i], dst[i], sizes[i]});
                    }
                }
#ifndef STRATA_PARK_RING_CPU_STANDALONE
                copy_stream = r->copy_stream;
#endif
                ++r->ring_hits;
                break;
            }
        }
        if (!hit) {
            ++r->ring_misses;
            return 0;
        }
    }

    // Single-launch unified fused `uint4` 1-to-1 D2D restore (~60 us)
    bool ok = true;
    {
        std::lock_guard<std::mutex> clk(r->copy_exec_mu);
        ok = run_fused_d2d_copies(dev, mock, copies, copy_stream, err);
#ifndef STRATA_PARK_RING_CPU_STANDALONE
        if (ok && !mock_enabled(mock)) {
            const strata::core::OnDevice on(dev);
            if (cudaStreamSynchronize(static_cast<cudaStream_t>(copy_stream)) != cudaSuccess) {
                err = std::string("park ring kv restore sync: ") + cudaGetErrorString(cudaGetLastError());
                ok = false;
            }
        }
#endif
    }

    {
        std::lock_guard<std::mutex> lk(r->mu);
        if (hit->readers > 0) --hit->readers;
        r->cv.notify_all();
    }
    return ok ? 1 : -1;
}

void park_ring_kv_release_tag_agx(uint64_t slot_tag) noexcept {
    if (slot_tag == 0) return;
    auto& reg = registry();
    const int target_dev = decode_ring_tag_dev(slot_tag);
    const int d_lo = (target_dev >= 0) ? target_dev : 0;
    const int d_hi = (target_dev >= 0) ? (target_dev + 1) : kParkRingMaxDevs;
    for (int d = d_lo; d < d_hi; ++d) {
        auto& r = reg.devs[static_cast<size_t>(d)];
        std::unique_lock<std::mutex> lk(r.mu);
        std::shared_ptr<RingSlot> target;
        for (auto& sp : r.slots) {
            if (!sp->is_ckpt && sp->tag == slot_tag) {
                target = sp;
                break;
            }
        }
        if (!target) continue;
        // Wait until any in-flight readers, background D2H, or active write finishes before
        // clearing `tag` / `parts` (prevents eviction release from racing live D2H or restores).
        r.cv.wait(lk, [&] {
            return target->tag != slot_tag ||
                   (target->readers == 0 && !target->d2h_busy && !target->writing);
        });
        if (target->tag == slot_tag) {
            ++target->slot_gen_id;
            ++r.slot_gen_bumps;
            target->tag = 0;
            target->used = 0;
            target->parts.clear();
            r.cv.notify_all();
        }
        return;
    }
}

bool park_ring_bounded_kv_zero_agx(int dev,
                                   void* dev_buf,
                                   int64_t written_pos,
                                   int64_t max_cells,
                                   size_t bytes_per_cell,
                                   void* stream) noexcept {
    if (dev_buf == nullptr || written_pos <= 0 || max_cells <= 0 || bytes_per_cell == 0) return true;
    const int64_t cells = std::min(written_pos, max_cells);
    const size_t bytes = static_cast<size_t>(cells) * bytes_per_cell;
    const auto mock = snapshot_mock_ops();
    if (mock_enabled(mock)) {
        std::memset(dev_buf, 0, bytes);
        return true;
    }
#ifdef STRATA_PARK_RING_CPU_STANDALONE
    (void) dev; (void) stream;
    std::memset(dev_buf, 0, bytes);
    return true;
#else
    const strata::core::OnDevice on(dev);
    if (cudaMemsetAsync(dev_buf, 0, bytes, static_cast<cudaStream_t>(stream)) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
#endif
}

ParkDevRingStats park_ring_stats_for_dev_agx(int dev) noexcept {
    ParkDevRingStats out{};
    auto* r = ring_for_dev(dev);
    if (r == nullptr) return out;
    std::lock_guard<std::mutex> lk(r->mu);
    const uint64_t static_budget = park_ring_budget_bytes_for_dev_agx(dev);
    out.budget_bytes = (park_ring_auto_budget_enabled_agx() && r->auto_budget_initialized)
        ? r->auto_budget_bytes
        : static_budget;
    out.floor_bytes = park_ring_floor_bytes_for_dev_agx(dev);
    out.used_bytes = r->used_bytes;
    uint64_t live = 0;
    for (const auto& sp : r->slots) {
        if (sp->tag != 0) ++live;
    }
    out.active_slots = live;
    out.ring_hits = r->ring_hits;
    out.ring_misses = r->ring_misses;
    out.evictions = r->evictions;
    out.floor_skips = r->floor_skips;
    out.d2h_launches = r->d2h_launches;
    out.d2h_coalesced_runs = r->d2h_coalesced_runs;
    out.bounce_allocs = r->bounce_allocs;
    out.slot_gen_bumps = r->slot_gen_bumps;
    out.chunked_tile_flushes = r->chunked_tile_flushes;
    out.piece_bytes = (r->host_bounce_bytes > 0u)
        ? static_cast<uint64_t>(r->host_bounce_bytes)
        : static_cast<uint64_t>(park_ring_piece_bytes_agx());
    return out;
}

size_t park_per_device_ring_release_all_agx() noexcept {
    const auto mock = snapshot_mock_ops();
    auto& reg = registry();
    size_t freed = 0;
    for (int d = 0; d < kParkRingMaxDevs; ++d) {
        auto& r = reg.devs[static_cast<size_t>(d)];
        std::lock_guard<std::mutex> alk(park_ring_dev_vram_alloc_mu_agx(r.dev));
        (void) join_dev_ckpt_d2h(r, nullptr);
        (void) join_dev_kv_d2h(r, 0);
        std::vector<void*> vram_to_free;
        void* hb[2] = {nullptr, nullptr};
#ifndef STRATA_PARK_RING_CPU_STANDALONE
        std::vector<cudaEvent_t> slot_evs_to_destroy;
        cudaStream_t cs = nullptr, ds = nullptr;
        cudaEvent_t se = nullptr, de = nullptr, kde[2] = {nullptr, nullptr}, pe[2] = {nullptr, nullptr};
#endif
        {
            std::unique_lock<std::mutex> lk(r.mu);
            r.cv.wait(lk, [&]() {
                for (const auto& sp : r.slots) {
                    if (sp->fence_pins > 0 || sp->readers > 0) return false;
                }
                return true;
            });
            r.kv_tx = {};
            for (auto& sp : r.slots) {
                if (sp->ptr != nullptr) {
                    freed += sp->cap;
                    vram_to_free.push_back(sp->ptr);
                    sp->ptr = nullptr;
                }
#ifndef STRATA_PARK_RING_CPU_STANDALONE
                if (sp->d2d_copy_done_ev != nullptr) {
                    slot_evs_to_destroy.push_back(sp->d2d_copy_done_ev);
                    sp->d2d_copy_done_ev = nullptr;
                }
#endif
            }
            r.slots.clear();
            r.used_bytes = 0;
            r.auto_budget_bytes = 0;
            r.auto_budget_initialized = false;
            r.ring_hits = r.ring_misses = r.evictions = r.floor_skips = 0;
            r.d2h_launches = r.d2h_coalesced_runs = r.bounce_allocs = r.slot_gen_bumps = 0;
            r.chunked_tile_flushes = 0;
            hb[0] = r.host_bounce[0]; hb[1] = r.host_bounce[1];
            r.host_bounce[0] = r.host_bounce[1] = nullptr;
            r.host_bounce_bytes = 0;
            r.last_kv_d2d_ev_idx = -1;
#ifndef STRATA_PARK_RING_CPU_STANDALONE
            cs = r.copy_stream; ds = r.d2h_stream;
            se = r.src_ready_ev; de = r.d2d_done_ev;
            kde[0] = r.kv_d2d_done_ev[0]; kde[1] = r.kv_d2d_done_ev[1];
            pe[0] = r.d2h_piece_ev[0]; pe[1] = r.d2h_piece_ev[1];
            r.copy_stream = r.d2h_stream = nullptr;
            r.src_ready_ev = r.d2d_done_ev = nullptr;
            r.kv_d2d_done_ev[0] = r.kv_d2d_done_ev[1] = nullptr;
            r.d2h_piece_ev[0] = r.d2h_piece_ev[1] = nullptr;
#endif
        }
        for (void* p : vram_to_free) free_slot_vram(r.dev, mock, p);

        if (mock_enabled(mock)) {
            for (int i = 0; i < 2; ++i) {
                if (hb[i] != nullptr) std::free(hb[i]);
            }
        }
#ifndef STRATA_PARK_RING_CPU_STANDALONE
        else {
            const bool has_cuda_res =
                !slot_evs_to_destroy.empty() ||
                hb[0] != nullptr || hb[1] != nullptr ||
                cs != nullptr || ds != nullptr ||
                se != nullptr || de != nullptr ||
                kde[0] != nullptr || kde[1] != nullptr ||
                pe[0] != nullptr || pe[1] != nullptr;
            if (has_cuda_res) {
                const strata::core::OnDevice on(r.dev);
                for (cudaEvent_t sev : slot_evs_to_destroy) (void) cudaEventDestroy(sev);
                for (int i = 0; i < 2; ++i) {
                    if (hb[i] != nullptr) (void) cudaFreeHost(hb[i]);
                    if (kde[i] != nullptr) (void) cudaEventDestroy(kde[i]);
                    if (pe[i] != nullptr) (void) cudaEventDestroy(pe[i]);
                }
                if (se != nullptr) (void) cudaEventDestroy(se);
                if (de != nullptr) (void) cudaEventDestroy(de);
                if (cs != nullptr) (void) cudaStreamDestroy(cs);
                if (ds != nullptr) (void) cudaStreamDestroy(ds);
                (void) cudaGetLastError();
            }
        }
#endif
    }
    return freed;
}

int park_ring_current_device_agx() noexcept {
#ifdef STRATA_PARK_RING_CPU_STANDALONE
    return g_mock_cur_dev;
#else
    if (g_mock_active.load(std::memory_order_acquire)) return g_mock_cur_dev;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return -1;
    }
    return dev;
#endif
}

bool park_ring_ckpt_save_cur_dev_gdn_agx(uint8_t* host_dst,
                                         const void* dev_src,
                                         size_t n,
                                         uint64_t& out_tag,
                                         std::string& err,
                                         void* src_stream) noexcept {
    if (!env().park_per_device_ring) return false;
    const int dev = park_ring_current_device_agx();
    void* eff_src = (src_stream != nullptr) ? src_stream : g_tl_ckpt_pf_stream;
    return (dev >= 0) && park_ring_ckpt_save_gdn_agx(dev, host_dst, dev_src, n, out_tag, err, eff_src);
}

int park_ring_ckpt_restore_cur_dev_gdn_agx(uint64_t dev_tag,
                                           void* dev_dst,
                                           size_t n,
                                           std::string& err) noexcept {
    if (!env().park_per_device_ring || dev_tag == 0) return 0;
    const int dev = park_ring_current_device_agx();
    return (dev >= 0) ? park_ring_ckpt_restore_gdn_agx(dev, dev_tag, dev_dst, n, err) : 0;
}

bool park_ring_kv_begin_cur_dev_agx(size_t need, void* src_stream) noexcept {
    if (!env().park_per_device_ring) return false;
    const int dev = park_ring_current_device_agx();
    return (dev >= 0) && park_ring_kv_begin_agx(dev, need, src_stream);
}

uint64_t park_ring_kv_next_img_tag_cur_dev_agx() noexcept {
    if (!env().park_per_device_ring) return 0;
    const int dev = park_ring_current_device_agx();
    auto* r = ring_for_dev(dev);
    if (r == nullptr) return 0;
    std::lock_guard<std::mutex> lk(r->mu);
    if (!r->kv_tx.active || r->kv_tx.slot == nullptr) return 0;
    return encode_ring_tag(dev, r->next_gen++, /*is_ckpt=*/false);
}

bool park_ring_kv_launch_cur_dev_agx(std::string& err, void* src_stream) noexcept {
    if (!env().park_per_device_ring) return true;
    const int dev = park_ring_current_device_agx();
    return (dev >= 0) ? park_ring_kv_launch_agx(dev, err, src_stream) : true;
}

void park_ring_kv_abandon_cur_dev_agx() noexcept {
    if (!env().park_per_device_ring) return;
    const int dev = park_ring_current_device_agx();
    if (dev >= 0) park_ring_kv_abandon_agx(dev);
}

uint64_t park_ring_kv_slot_tag_cur_dev_agx() noexcept {
    if (!env().park_per_device_ring) return 0;
    const int dev = park_ring_current_device_agx();
    return (dev >= 0) ? park_ring_kv_slot_tag_agx(dev) : 0;
}

bool park_ring_kv_has_tag_cur_dev_agx(uint64_t img_tag) noexcept {
    if (!env().park_per_device_ring || img_tag == 0) return false;
    const int dev = park_ring_current_device_agx();
    return (dev >= 0) && park_ring_kv_has_tag_agx(dev, img_tag);
}

int park_ring_kv_restore_cur_dev_agx(uint64_t img_tag,
                                     const std::array<void*, 5>& dst,
                                     const std::array<size_t, 5>& sizes,
                                     std::string& err) noexcept {
    if (!env().park_per_device_ring || img_tag == 0) return 0;
    const int dev = park_ring_current_device_agx();
    return (dev >= 0) ? park_ring_kv_restore_agx(dev, img_tag, dst, sizes, err) : 0;
}

}  // namespace strata::agx
