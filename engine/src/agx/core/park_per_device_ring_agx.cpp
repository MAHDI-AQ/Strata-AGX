// src/agx/core/park_per_device_ring_agx.cpp - Per-Device Async Park & Checkpoint VRAM Ring
// (`STRATA_PARK_PER_DEVICE_RING=1`, default=0).

#include "strata/agx/park_per_device_ring.hpp"
#include "strata/agx/contig_snapshot_clone.hpp"
#include "strata/agx/env.hpp"

#ifndef STRATA_PARK_RING_CPU_STANDALONE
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
// Default per-device free VRAM floors: reserves >= 1,200 MiB on protected GPU1 while unlocking
// tighter-headroom peer stages at 600 MiB instead of upstream's hardcoded 1,536 MiB lockout!
constexpr uint64_t kDefaultFloorMib[4]  = {600ULL, 1200ULL, 600ULL, 600ULL};

std::mutex g_mock_mu;
ParkRingMockOps g_mock_ops{};
std::atomic<bool> g_mock_active{false};
thread_local int g_mock_cur_dev = 0;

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
#endif

inline uint64_t encode_ring_tag(int dev, uint64_t gen_id, bool is_ckpt) noexcept {
    // High bit distinguishes ring-owned tags from upstream VramKv/VramSlots sequential tags
    // (1, 2, 3...) so ring lookups and upstream lookups can NEVER collide!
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
    uint64_t slot_gen_id = 0;  // strictly monotonic on every reuse/evict (ABA-proof!)
    uint64_t lru_tick = 0;
    uint32_t readers = 0;      // active D2D ring-hit restores pinning this slot
    bool     writing = false;  // in-flight stage/D2D write pinning this slot before publish
    bool     d2h_busy = false; // background D2H currently reading this slot
    bool     is_ckpt = false;
    std::vector<RingPartEntry> parts;
};

struct PendingD2dCopy {
    const void* src = nullptr;
    void*       dst = nullptr;
    size_t      bytes = 0;
};

struct ActiveKvTx {
    bool      active = false;
    std::shared_ptr<RingSlot> slot;
    uint64_t  slot_gen_id = 0;
    uint64_t  slot_tag = 0;
    std::vector<PendingD2dCopy> d2d_copies;
    std::vector<ParkD2hSpan>    d2h_spans;
};

struct ParkDevRing {
    std::mutex mu;
    std::condition_variable cv;
    int dev = -1;

    std::vector<std::shared_ptr<RingSlot>> slots;
    uint64_t used_bytes = 0;
    uint64_t lru_clock = 0;
    uint64_t next_gen = 1;

    // Reusable per-device resources (allocated ONCE per device -> 0 per-park churn!).
    void* host_bounce[2] = {nullptr, nullptr};
#ifndef STRATA_PARK_RING_CPU_STANDALONE
    cudaStream_t copy_stream = nullptr;
    cudaStream_t d2h_stream = nullptr;
    cudaEvent_t  src_ready_ev = nullptr;
    cudaEvent_t  d2d_done_ev = nullptr;
    cudaEvent_t  d2h_piece_ev[2] = {nullptr, nullptr};
#endif

    // Active background D2H futures (per-device only — NEVER cross-device!).
    // `alloc_mu` serializes VRAM slot eviction/allocation outside `mu` so CUDA calls (`cudaFree`,
    // `cudaMalloc`, `cudaMemGetInfo`) are NEVER invoked while holding `mu` (prevents AB-BA deadlock
    // between `cudaFree`'s device-wide sync and `~BusyGuard()` acquiring `mu`!).
    // `copy_exec_mu` serializes `copy_stream`/`src_ready_ev`/`d2d_done_ev` per device (~60 us D2D).
    // `d2h_exec_mu` serializes concurrent ckpt + kv background jobs sharing this device's 2x4 MiB
    // pinned bounce buffer while keeping callers non-blocking and zero extra pinned RAM!
    // Lock order DAG (strict, mathematically deadlock-free): `alloc_mu` -> `mu`; `d2h_mu` is leaf;
    // `copy_exec_mu` & `d2h_exec_mu` never nest with `mu` or `alloc_mu`.
    std::mutex alloc_mu;
    std::mutex copy_exec_mu;
    std::mutex d2h_mu;
    std::mutex d2h_exec_mu;
    std::future<int> d2h_ckpt_pending;
    const void*      d2h_ckpt_dst = nullptr;

    std::future<int> d2h_kv_pending;
    uint64_t         d2h_kv_slot_tag = 0;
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

    // Anti-Xid invariant: NEVER invoke CUDA runtime APIs from static destructor!
    ~ParkDevRing() noexcept = default;
};

struct ParkRingRegistry {
    std::array<ParkDevRing, kParkRingMaxDevs> devs;
    std::atomic<uint32_t> total_active_d2h{0};
    ParkRingRegistry() noexcept {
        for (int i = 0; i < kParkRingMaxDevs; ++i) devs[static_cast<size_t>(i)].dev = i;
    }
    ~ParkRingRegistry() noexcept = default;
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
    // `join` never dereferences a raw `RingSlot*` that could already have been evicted after D2H!
    return fut.get() == 0;
}

bool join_dev_kv_d2h(ParkDevRing& r, uint64_t only_slot_tag = 0) noexcept {
    std::future<int> fut;
    {
        std::lock_guard<std::mutex> dlk(r.d2h_mu);
        if (!r.d2h_kv_pending.valid()) return true;
        if (only_slot_tag != 0 && r.d2h_kv_slot_tag != only_slot_tag) return true;
        fut = std::move(r.d2h_kv_pending);
        r.d2h_kv_slot_tag = 0;
    }
    return fut.get() == 0;
}

// Allocate per-device bounce buffers, streams, and events ONCE outside `r.mu` (caller holds `r.alloc_mu`).
bool ensure_dev_resources(ParkDevRing& r, const ParkRingMockOps& mock) noexcept {
    {
        std::lock_guard<std::mutex> lk(r.mu);
        if (mock_enabled(mock)) {
            if (r.host_bounce[0] != nullptr && r.host_bounce[1] != nullptr) return true;
        }
#ifndef STRATA_PARK_RING_CPU_STANDALONE
        else if (r.host_bounce[0] != nullptr && r.host_bounce[1] != nullptr &&
                 r.copy_stream != nullptr && r.d2h_stream != nullptr &&
                 r.src_ready_ev != nullptr && r.d2d_done_ev != nullptr &&
                 r.d2h_piece_ev[0] != nullptr && r.d2h_piece_ev[1] != nullptr) {
            return true;
        }
#endif
    }
    if (mock_enabled(mock)) {
        void* b0 = std::malloc(kParkRingPieceBytes);
        void* b1 = std::malloc(kParkRingPieceBytes);
        if (b0 == nullptr || b1 == nullptr) {
            std::free(b0);
            std::free(b1);
            return false;
        }
        std::lock_guard<std::mutex> lk(r.mu);
        r.host_bounce[0] = b0;
        r.host_bounce[1] = b1;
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
    cudaEvent_t pe[2] = {nullptr, nullptr};
    {
        std::lock_guard<std::mutex> lk(r.mu);
        b0 = r.host_bounce[0];
        b1 = r.host_bounce[1];
        cs = r.copy_stream;
        ds = r.d2h_stream;
        se = r.src_ready_ev;
        de = r.d2d_done_ev;
        pe[0] = r.d2h_piece_ev[0];
        pe[1] = r.d2h_piece_ev[1];
    }
    bool new_b = false;
    bool new_cs = false;
    bool new_ds = false;
    bool new_se = false;
    bool new_de = false;
    bool new_pe[2] = {false, false};
    auto cleanup = [&]() noexcept {
        if (new_pe[1] && pe[1]) (void) cudaEventDestroy(pe[1]);
        if (new_pe[0] && pe[0]) (void) cudaEventDestroy(pe[0]);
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
        if (cudaMallocHost(&b0, kParkRingPieceBytes) != cudaSuccess ||
            cudaMallocHost(&b1, kParkRingPieceBytes) != cudaSuccess) {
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
        r.copy_stream = cs;
        r.d2h_stream = ds;
        r.src_ready_ev = se;
        r.d2d_done_ev = de;
        r.d2h_piece_ev[0] = pe[0];
        r.d2h_piece_ev[1] = pe[1];
        if (new_b) ++r.bounce_allocs;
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
// under `r.mu` (caller frees `to_free` after unlocking `r.mu` to prevent AB-BA deadlock!).
bool detach_one_evictable_slot_locked(ParkDevRing& r,
                                      std::vector<void*>& to_free,
                                      RingSlot* skip = nullptr) noexcept {
    size_t best_idx = r.slots.size();
    uint64_t best_tick = UINT64_MAX;
    bool best_free = false;
    for (size_t i = 0; i < r.slots.size(); ++i) {
        auto* s = r.slots[i].get();
        if (s == skip || s->readers > 0 || s->d2h_busy || s->writing) continue;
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
    ++victim->slot_gen_id;
    ++r.slot_gen_bumps;
    victim->tag = 0;
    r.slots.erase(r.slots.begin() + static_cast<std::ptrdiff_t>(best_idx));
    ++r.evictions;
    return true;
}

// Acquire (or reuse / evict-then-allocate) a VRAM slot holding at least `need` bytes on `r`,
// strictly respecting `budget` AND per-device `floor_bytes` BEFORE copying a single byte, while
// NEVER invoking `cudaFree` / `cudaMalloc` / `cudaMemGetInfo` while holding `r.mu`!
std::shared_ptr<RingSlot> acquire_slot_for_write(ParkDevRing& r,
                                                 const ParkRingMockOps& mock,
                                                 size_t need,
                                                 bool is_ckpt) noexcept {
    const uint64_t budget = park_ring_budget_bytes_for_dev_agx(r.dev);
    const uint64_t floor_b = park_ring_floor_bytes_for_dev_agx(r.dev);
    if (budget == 0 || need == 0 || need > budget) return nullptr;

    std::lock_guard<std::mutex> alk(r.alloc_mu);
    if (!ensure_dev_resources(r, mock)) return nullptr;

    const size_t want = std::min<size_t>(static_cast<size_t>(budget), round_up_16m(need));
    std::vector<void*> to_free;
    {
        std::lock_guard<std::mutex> lk(r.mu);

        // 1. Best-fit reuse of an existing unpinned, non-D2H-busy free slot (tag == 0, ZERO cudaMalloc!).
        std::shared_ptr<RingSlot> best;
        for (auto& sp : r.slots) {
            if (sp->tag == 0 && sp->readers == 0 && !sp->d2h_busy && !sp->writing && sp->cap >= need) {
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
            best->lru_tick = ++r.lru_clock;
            best->parts.clear();
            return best;
        }

        // 2. Reuse oldest unpinned LRU live slot of matching/larger capacity if budget is full (evict-before-copy!).
        if (r.used_bytes + want > budget) {
            std::shared_ptr<RingSlot> lru_reuse;
            for (auto& sp : r.slots) {
                if (sp->readers == 0 && !sp->d2h_busy && !sp->writing &&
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
                lru_reuse->lru_tick = ++r.lru_clock;
                lru_reuse->parts.clear();
                return lru_reuse;
            }
        }

        // 3. Detach budget-excess LRU victims under `r.mu`; free their VRAM AFTER unlocking `r.mu`!
        while (r.used_bytes + want > budget) {
            if (!detach_one_evictable_slot_locked(r, to_free)) break;
        }
    }
    for (void* p : to_free) free_slot_vram(r.dev, mock, p);
    to_free.clear();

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
            if (!detach_one_evictable_slot_locked(r, to_free)) {
                ++r.floor_skips;
                return nullptr;
            }
        }
        for (void* p : to_free) free_slot_vram(r.dev, mock, p);
        to_free.clear();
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
    {
        std::lock_guard<std::mutex> lk(r.mu);
        ns->slot_gen_id = r.next_gen++;
        ++r.slot_gen_bumps;
        ns->tag = encode_ring_tag(r.dev, ns->slot_gen_id, is_ckpt);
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

    // Join ONLY this device's prior ckpt D2H (zero cross-device contention!).
    (void) join_dev_ckpt_d2h(*r, nullptr);

    std::shared_ptr<RingSlot> slot = acquire_slot_for_write(*r, mock, n, /*is_ckpt=*/true);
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

    auto runs = park_ring_coalesce_d2h_runs_agx({{host_dst, 0u, n}}, kParkRingPieceBytes);
    {
        // Atomically hand pin from `writing` -> `d2h_busy` so the slot is now readable by D2D
        // ring-hit restores AND remains protected from eviction until the D2H lambda finishes!
        std::lock_guard<std::mutex> lk(r->mu);
        slot->writing = false;
        slot->d2h_busy = true;
        ++r->d2h_launches;
        r->d2h_coalesced_runs += runs.size();
    }

    // Ensure no prior future is destroyed while holding `r->d2h_mu`.
    // Increment `active_d2h` & `total_active_d2h` UNDER `r->d2h_mu` atomically with publishing
    // `r->d2h_ckpt_pending` so `park_ring_quiesce_*` can NEVER observe a half-published async job!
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
                            for (const auto& pc : held[k]->pieces) {
                                std::memcpy(pc.dst, static_cast<const uint8_t*>(bbuf[k]) + pc.bounce_offset, pc.bytes);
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
                ++hit->readers;  // pins slot across D2D restore WITHOUT joining background D2H!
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

bool park_ring_kv_begin_agx(int dev, size_t need) noexcept {
    if (!env().park_per_device_ring || need == 0) return false;
    auto* r = ring_for_dev(dev);
    if (r == nullptr) return false;
    const auto mock = snapshot_mock_ops();

    // Join ONLY this device's prior KV D2H so bounce buffer is free without touching other GPUs!
    (void) join_dev_kv_d2h(*r);

    // Reserve padded capacity for up to 32 aligned regions (+8 KiB alignment headroom).
    const size_t padded_need = align256(need) + size_t{16384};
    std::shared_ptr<RingSlot> slot = acquire_slot_for_write(*r, mock, padded_need, /*is_ckpt=*/false);
    if (!slot) {
        std::lock_guard<std::mutex> lk(r->mu);
        r->kv_tx = {};
        return false;
    }

    std::lock_guard<std::mutex> lk(r->mu);
    r->kv_tx.active = true;
    r->kv_tx.slot = std::move(slot);
    r->kv_tx.slot_gen_id = r->kv_tx.slot->slot_gen_id;
    r->kv_tx.slot_tag = r->kv_tx.slot->tag;
    r->kv_tx.d2d_copies.clear();
    r->kv_tx.d2h_spans.clear();
    return true;
}

int park_ring_kv_stage_part_agx(int dev,
                                uint64_t img_tag,
                                size_t part_idx,
                                const void* dev_src,
                                size_t size_bytes,
                                size_t keep_bytes,
                                const std::vector<ParkD2hSpan>& host_targets,
                                std::string& err) noexcept {
    if (!env().park_per_device_ring) return 0;
    auto* r = ring_for_dev(dev);
    if (r == nullptr) return 0;

    std::lock_guard<std::mutex> lk(r->mu);
    if (!r->kv_tx.active || !r->kv_tx.slot) return 0;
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

    // Queue ONLY bytes past kept prefix (`[keep_bytes, size_bytes)`) for coalesced async D2H!
    for (const auto& sp : host_targets) {
        if (sp.dst != nullptr && sp.bytes > 0) {
            r->kv_tx.d2h_spans.push_back({sp.dst, at0 + sp.src_offset, sp.bytes});
        }
    }
    (void) keep_bytes;
    return 1;
}

bool park_ring_kv_launch_agx(int dev, std::string& err, void* src_stream) noexcept {
    if (!env().park_per_device_ring) return true;
    auto* r = ring_for_dev(dev);
    if (r == nullptr) return true;
    const auto mock = snapshot_mock_ops();

    std::shared_ptr<RingSlot> slot;
    uint64_t slot_tag = 0;
    void* slot_ptr = nullptr;
    std::vector<PendingD2dCopy> copies;
    std::vector<ParkD2hSpan> spans;
    void* copy_stream = nullptr;
    void* d2h_stream = nullptr;
    void* bounce[2] = {nullptr, nullptr};
#ifndef STRATA_PARK_RING_CPU_STANDALONE
    cudaEvent_t src_ev = nullptr;
    cudaEvent_t d2d_ev = nullptr;
    cudaEvent_t piece_ev[2] = {nullptr, nullptr};
#endif
    {
        std::lock_guard<std::mutex> lk(r->mu);
        if (!r->kv_tx.active || !r->kv_tx.slot) return true;
        r->kv_tx.active = false;
        slot = std::move(r->kv_tx.slot);
        slot_tag = slot->tag;
        slot_ptr = slot->ptr;
        copies.swap(r->kv_tx.d2d_copies);
        spans.swap(r->kv_tx.d2h_spans);
        bounce[0] = r->host_bounce[0];
        bounce[1] = r->host_bounce[1];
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
            // Synchronize `d2d_ev` on `copy_stream` BEFORE spawning async D2H; never mutate
            // `d2h_stream` here without `d2h_exec_mu` (in-flight ckpt D2H owns `d2h_stream`!).
            if (cudaEventRecord(d2d_ev, static_cast<cudaStream_t>(copy_stream)) != cudaSuccess ||
                cudaEventSynchronize(d2d_ev) != cudaSuccess) {
                err = std::string("park ring kv d2d sync: ") + cudaGetErrorString(cudaGetLastError());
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
        slot->parts.clear();
        r->cv.notify_all();
        return false;
    }

    if (spans.empty()) {
        std::lock_guard<std::mutex> lk(r->mu);
        slot->writing = false;
        r->cv.notify_all();
        return true;
    }

    auto runs = park_ring_coalesce_d2h_runs_agx(spans, kParkRingPieceBytes);
    {
        // Atomically hand pin from `writing` -> `d2h_busy` so slot is now published for ring-hit
        // restores while staying protected from eviction until background D2H completes!
        std::lock_guard<std::mutex> lk(r->mu);
        slot->writing = false;
        slot->d2h_busy = true;
        ++r->d2h_launches;
        r->d2h_coalesced_runs += runs.size();
    }

    // Ensure no prior future is destroyed while holding `r->d2h_mu`.
    // Increment `active_d2h` & `total_active_d2h` UNDER `r->d2h_mu` atomically with publishing
    // `r->d2h_kv_pending` so `park_ring_quiesce_*` can NEVER slip past an in-flight async job!
    (void) join_dev_kv_d2h(*r, 0);
    std::future<int> prev_fut;
    {
        std::lock_guard<std::mutex> dlk(r->d2h_mu);
        if (r->d2h_kv_pending.valid()) prev_fut = std::move(r->d2h_kv_pending);
        r->active_d2h.fetch_add(1u, std::memory_order_acq_rel);
        registry().total_active_d2h.fetch_add(1u, std::memory_order_acq_rel);
        r->d2h_kv_slot_tag = slot_tag;
        r->d2h_kv_pending = std::async(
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
                            for (const auto& pc : held[k]->pieces) {
                                std::memcpy(pc.dst, static_cast<const uint8_t*>(bbuf[k]) + pc.bounce_offset, pc.bytes);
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

void park_ring_kv_abandon_agx(int dev) noexcept {
    if (!env().park_per_device_ring) return;
    auto* r = ring_for_dev(dev);
    if (r == nullptr) return;
    std::lock_guard<std::mutex> lk(r->mu);
    if (!r->kv_tx.active) return;
    r->kv_tx.active = false;
    if (r->kv_tx.slot != nullptr) {
        r->kv_tx.slot->writing = false;
        r->kv_tx.slot->tag = 0;
        r->kv_tx.slot->used = 0;
        r->kv_tx.slot->parts.clear();
        r->kv_tx.slot = nullptr;
    }
    r->kv_tx.slot_tag = 0;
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
                ++hit->readers;  // pin across unified fused D2D WITHOUT joining D2H!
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

    // Single-launch unified fused `uint4` 1-to-1 D2D restore (~60 us)!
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
        // clearing `tag` / `parts` (prevents eviction release from racing live D2H or restores!).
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
    out.budget_bytes = park_ring_budget_bytes_for_dev_agx(dev);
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
    return out;
}

size_t park_per_device_ring_release_all_agx() noexcept {
    const auto mock = snapshot_mock_ops();
    auto& reg = registry();
    size_t freed = 0;
    for (int d = 0; d < kParkRingMaxDevs; ++d) {
        auto& r = reg.devs[static_cast<size_t>(d)];
        std::lock_guard<std::mutex> alk(r.alloc_mu);
        (void) join_dev_ckpt_d2h(r, nullptr);
        (void) join_dev_kv_d2h(r, 0);
        std::vector<void*> vram_to_free;
        void* hb[2] = {nullptr, nullptr};
#ifndef STRATA_PARK_RING_CPU_STANDALONE
        cudaStream_t cs = nullptr, ds = nullptr;
        cudaEvent_t se = nullptr, de = nullptr, pe[2] = {nullptr, nullptr};
#endif
        {
            std::lock_guard<std::mutex> lk(r.mu);
            r.kv_tx = {};
            for (auto& sp : r.slots) {
                if (sp->ptr != nullptr) {
                    freed += sp->cap;
                    vram_to_free.push_back(sp->ptr);
                    sp->ptr = nullptr;
                }
            }
            r.slots.clear();
            r.used_bytes = 0;
            r.ring_hits = r.ring_misses = r.evictions = r.floor_skips = 0;
            r.d2h_launches = r.d2h_coalesced_runs = r.bounce_allocs = r.slot_gen_bumps = 0;
            hb[0] = r.host_bounce[0]; hb[1] = r.host_bounce[1];
            r.host_bounce[0] = r.host_bounce[1] = nullptr;
#ifndef STRATA_PARK_RING_CPU_STANDALONE
            cs = r.copy_stream; ds = r.d2h_stream;
            se = r.src_ready_ev; de = r.d2d_done_ev;
            pe[0] = r.d2h_piece_ev[0]; pe[1] = r.d2h_piece_ev[1];
            r.copy_stream = r.d2h_stream = nullptr;
            r.src_ready_ev = r.d2d_done_ev = nullptr;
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
                hb[0] != nullptr || hb[1] != nullptr ||
                cs != nullptr || ds != nullptr ||
                se != nullptr || de != nullptr ||
                pe[0] != nullptr || pe[1] != nullptr;
            if (has_cuda_res) {
                const strata::core::OnDevice on(r.dev);
                for (int i = 0; i < 2; ++i) {
                    if (hb[i] != nullptr) (void) cudaFreeHost(hb[i]);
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
    return (dev >= 0) && park_ring_ckpt_save_gdn_agx(dev, host_dst, dev_src, n, out_tag, err, src_stream);
}

int park_ring_ckpt_restore_cur_dev_gdn_agx(uint64_t dev_tag,
                                           void* dev_dst,
                                           size_t n,
                                           std::string& err) noexcept {
    if (!env().park_per_device_ring || dev_tag == 0) return 0;
    const int dev = park_ring_current_device_agx();
    return (dev >= 0) ? park_ring_ckpt_restore_gdn_agx(dev, dev_tag, dev_dst, n, err) : 0;
}

bool park_ring_kv_begin_cur_dev_agx(size_t need) noexcept {
    if (!env().park_per_device_ring) return false;
    const int dev = park_ring_current_device_agx();
    return (dev >= 0) && park_ring_kv_begin_agx(dev, need);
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
