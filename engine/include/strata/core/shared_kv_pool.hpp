// include/strata/core/shared_kv_pool.hpp - Opt-in Shared Paged KV Pool, Co-Paged idx_pooled, CoW, and Tier-0 H_k Index.
//
// Design:
//   - One SharedKvArena per GPU stage owns a single physical KV + co-paged idx_pooled buffer for all
//     QSA layers on that device (`total_pages` physical 4-token pages; 2,560 B/page under q4_0 + FP16 idx_pooled).
//   - Every SessionState (main session + all --batch slots) binds to the stage's SharedKvArena via its own
//     SharedKvBinding (distinct host_page_table + fixed-address device page_table) so captured CUDA graphs
//     stay 100% valid across CoW splits and prefix shares.
//   - Prefix CoW (STRATA_PREFIX_COW=1, default=0): aliases shared 4-token page_table entries (refcount++),
//     uploads only int32 page_table indices (0 KV/idx_pooled D2D bytes).
//   - Tier-0 Merkle H_k Index: maps 2K Merkle H_k -> (arena_page_ids[0..T*/4), page_gens, private GDN anchor).
//     Hydration validates page epochs atomically, increments refcounts (0 QSA H2D bytes), and H2D-DMAs only
//     the stage's GDN Anchor Snapshot in <= 8 MiB paced slices.
#pragma once

#include "strata/core/geometry.hpp"
#include "strata/core/shared_kv_plan.hpp"
#include "strata/kernels/kv_stream.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>
#ifdef STRATA_Q4_OPT
namespace strata::kernels {
struct BatchStepMeta;
}  // namespace strata::kernels
#endif

namespace strata::core {

struct QsaState;
struct SessionState;

/// Opt-in gate: STRATA_SHARED_KV_POOL=1 (default: 0).
bool shared_kv_pool_enabled();
/// Opt-in gate: STRATA_PREFIX_COW=1 (default: 0; requires STRATA_SHARED_KV_POOL=1).
bool prefix_cow_enabled();
/// Optional pool size override in cells: STRATA_SHARED_KV_CELLS=N (0 = auto).
int64_t shared_kv_pool_cells_env();
#ifdef STRATA_Q4_OPT
/// Opt-in gate: STRATA_TIER0_PINNED_ASYNC=1 (default: 0).
/// Pre-allocates per-GPU 1 GiB pinned-async Tier-0 GDN/metadata staging slabs + double-buffered
/// persistent device staging buffers + dedicated low-priority async D2H streams (0 runtime cudaMalloc/cudaFree).
bool tier0_pinned_async_enabled();
/// Opt-in gate: STRATA_NO_HOT_DEV_SYNC=1 (default: 0).
/// Replaces hot-path cudaDeviceSynchronize() with targeted stream/event syncs and enables
/// batched inline-PTX bulk D2D page copies in SharedKvArena.
bool no_hot_dev_sync_enabled();
#endif

/// Default per-stage VRAM headroom floor enforced by eager boot dry-run (768 MiB).
constexpr uint64_t kSharedKvMinHeadroomBytes = 768ull * 1024ull * 1024ull;
/// Default paced H2D slice cap for GDN anchor transfers on PCIe x4 links (8 MiB).
constexpr size_t kSharedKvGdnPacedSliceBytes = 8ull * 1024ull * 1024ull;
/// Array slot index of co-paged idx_pooled inside SharedKvArena::array_page_bytes / layer_array_ptr.
constexpr int kSharedKvIdxPooledArray = 4;

struct SharedKvStats {
    int64_t total_pages = 0;
    int64_t used_pages = 0;
    int64_t peak_used_pages = 0;
    int64_t page_size = 4;
    uint64_t pool_bytes = 0;
    uint64_t bytes_per_page_per_layer = 0;
    uint64_t alloc_ops = 0;
    uint64_t free_ops = 0;
    uint64_t cow_page_copies = 0;
    uint64_t prefix_share_calls = 0;
    uint64_t prefix_shared_pages = 0;
    uint64_t tier0_attach_hits = 0;
    uint64_t tier0_attach_pages = 0;
    uint64_t tier0_attach_misses = 0;
    uint64_t evict_ops = 0;
    uint64_t evicted_pages = 0;
};

struct SharedKvLayer {
    uint16_t* k_pool = nullptr;
    uint16_t* v_pool = nullptr;
    int8_t*   k_q = nullptr;
    int8_t*   v_q = nullptr;
    uint16_t* k_scale = nullptr;
    uint16_t* v_scale = nullptr;
    uint8_t*  k_q4 = nullptr;
    uint8_t*  v_q4 = nullptr;
    float*    idx_pooled = nullptr;  // Co-paged: (total_pages, idx_dim) in FP16 (256 B/page) or FP32 (512 B/page)
};

struct SharedKvArena {
    int device = 0;
    int kv_format = strata::kernels::kKvInt8;
    bool kv_rot = false;
    bool idx_pooled_fp16 = false;
#ifdef STRATA_Q4_OPT
    bool idx_pooled_fp8 = false;
#endif
    int64_t n_qsa_layers = 0;
    int64_t qsa_ord0 = 0;
    int64_t total_pages = 0;
    int64_t page_size = 4;
    int64_t n_head_kv = 2;
    int64_t head_dim = 256;
    int64_t idx_dim = 128;

    void* device_buf = nullptr;
    uint64_t device_bytes = 0;
    std::vector<SharedKvLayer> layers;

    // Active KV array count (2..4) plus optional co-paged idx_pooled at array index 4 (kSharedKvIdxPooledArray).
    int n_kv_arrays = 0;
    size_t array_page_bytes[5] = {};

    std::mutex mu;
    SharedKvPageCore core;
#ifdef STRATA_Q4_OPT
    // STRATA_QSA_SHARED_PREFIX_DEDUP=1: tiny epoch-keyed cache of verified shared prefix lengths.
    struct PrefixLenCacheEntry {
        uint64_t sig = 0;
        int64_t len = 0;
    };
    static constexpr size_t kPrefixLenCacheSize = 16;
    PrefixLenCacheEntry prefix_len_cache[kPrefixLenCacheSize]{};
    size_t prefix_len_cache_next = 0;
    uint64_t prefix_cache_epoch = 1;
    uint64_t prefix_len_cache_hits = 0;
    uint64_t prefix_len_cache_misses = 0;
    // Batched inline-PTX bulk D2D plane descriptors (allocated once when STRATA_NO_HOT_DEV_SYNC=1).
    uint64_t* dev_plane_bases = nullptr;
    uint32_t* dev_plane_pbytes = nullptr;
    uint32_t n_active_planes = 0;
    // Persistent per-arena source page-table staging buffer for PTX bulk D2D clone_prefix.
    std::mutex clone_src_mu;
    int32_t* dev_clone_src_pages = nullptr;
    int64_t dev_clone_src_cap = 0;
    void* clone_src_done_ev = nullptr;  // cudaEvent_t
#endif

    SharedKvArena() = default;
    SharedKvArena(const SharedKvArena&) = delete;
    SharedKvArena& operator=(const SharedKvArena&) = delete;
    ~SharedKvArena();

    SharedKvStats stats();
    int64_t free_pages();
    void note_eviction(int64_t pages_freed);
    void* layer_array_ptr(int64_t local_layer, int array_idx) const;
    size_t page_bytes_per_layer() const;
};

struct SharedKvBinding {
    std::shared_ptr<SharedKvArena> arena;
    int32_t* host_page_table = nullptr;  // pinned if possible, else heap
    bool host_pinned = false;
    int32_t* dev_page_table = nullptr;   // owned by SessionState arena (fixed address)
    int64_t max_pages = 0;
    int64_t active_pages = 0;
#ifdef STRATA_Q4_OPT
    // Complete immutable shared prefix pages [0, cow_safe_prefix_pages), strictly
    // floored on share_prefix/tier0_attach and clamped on prepare_write/release_from so partial CoW
    // split boundary pages are NEVER included in cross-slot shared-prefix indexer dedup.
    int64_t cow_safe_prefix_pages = 0;
    uint64_t pt_epoch = 1;
    // Bumped ONLY when shared prefix blocks are created, mutated, CoW-split, cloned, truncated, or evicted
    // (never on exclusive tail-page appends), keeping prefix_len_cache warm under STRATA_SHARED_KV_PREFIX_EPOCH=1.
    uint64_t prefix_epoch = 1;
#endif

    SharedKvBinding() = default;
    SharedKvBinding(const SharedKvBinding&) = delete;
    SharedKvBinding& operator=(const SharedKvBinding&) = delete;
    ~SharedKvBinding();
};

/// Configuration passed optionally to session_bytes / session_init for shared paged KV and/or slim batch slots.
/// When `arena` is null and `borrow_scratch` is true (STRATA_SLOT_SLIM), the session borrows `share_rope_from`
/// and omits unused single-token scratch arenas (0-ULP).
struct SharedKvSessionConfig {
    std::shared_ptr<SharedKvArena> arena;
    const QsaState* share_rope_from = nullptr;
    bool borrow_scratch = false;
    const SessionState* scratch_owner = nullptr;
};

#ifdef STRATA_Q4_OPT
/// Ref-counted lease into a per-GPU pre-allocated 1 GiB pinned-async Tier-0 staging slab.
/// Async staging safety invariants:
///   - `ready_ev` (cudaEvent_t) is recorded on the stage's dedicated low-priority D2H stream;
///     restoring siblings issue cudaStreamWaitEvent(restore_s, ready_ev, 0) and NEVER read half-DMA'd pinned RAM.
///   - `dma_inflight_refs()` tracks all in-flight capture D2H + sibling H2D DMA operations referencing this slot;
///     a released slot is NEVER overwritten until `ready_ev` and all recorded H2D events complete.
struct SharedKvTier0PinnedLease {
    int device = 0;
    uint8_t* host_ptr = nullptr;
    size_t payload_bytes = 0;
    size_t gdn_bytes = 0;
    size_t ple_bytes = 0;
    size_t tail_bytes = 0;
    size_t dead_bytes = 0;
    size_t gdn_off = 0;
    size_t tail_off = 0;
    size_t dead_off = 0;
    size_t bpos_off = 0;
    size_t ple_off = 0;
    int64_t qsa_alloc = 0;
    uint64_t qsa_tail_mask = 0;
    uint64_t qsa_dead_mask = 0;
    uint64_t qsa_bpos_mask = 0;
    void* ready_ev = nullptr;  // cudaEvent_t (non-owning; owned by pool slot)

    void* pool_owner = nullptr;
    int32_t slot_idx = -1;
    void (*release_fn)(void*, int32_t) = nullptr;
    int32_t (*refs_fn)(void*, int32_t) = nullptr;
    bool (*ready_fn)(void*, int32_t) = nullptr;
    bool (*wait_host_fn)(void*, int32_t, std::string&) = nullptr;

    SharedKvTier0PinnedLease() = default;
    SharedKvTier0PinnedLease(const SharedKvTier0PinnedLease&) = delete;
    SharedKvTier0PinnedLease& operator=(const SharedKvTier0PinnedLease&) = delete;
    ~SharedKvTier0PinnedLease() {
        if (release_fn != nullptr) release_fn(pool_owner, slot_idx);
    }

    int32_t dma_inflight_refs() const noexcept {
        return refs_fn != nullptr ? refs_fn(pool_owner, slot_idx) : 0;
    }
    bool d2h_ready_query() const noexcept {
        return ready_fn != nullptr ? ready_fn(pool_owner, slot_idx) : true;
    }
    bool wait_d2h_host(std::string& err) const {
        return wait_host_fn != nullptr ? wait_host_fn(pool_owner, slot_idx, err) : true;
    }
};
#endif

/// Per-stage Tier-0 Merkle H_k anchor: active SharedKvArena page IDs + generation epochs + private GDN state.
struct SharedKvTier0StageAnchor {
    int device = 0;
    int64_t prefix_tokens = 0;
    std::vector<int32_t> phys_pages;
    std::vector<uint64_t> page_gens;
    // Stage-private recurrent GDN state (S + conv4 FP32; 62.8125 MiB total across 30 Qwen4 GDN layers).
    std::vector<uint8_t> gdn_state;
    // Stage-private QSA indexer metadata per stage QSA layer (idx_tail, idx_dead, idx_block_pos).
    std::vector<std::vector<uint8_t>> qsa_idx_tail;
    std::vector<std::vector<uint8_t>> qsa_idx_dead;
    std::vector<int32_t> qsa_idx_block_pos;
    // Stage-private PLE history if present.
    std::vector<uint8_t> ple_hist;
#ifdef STRATA_Q4_OPT
    // Opt-in STRATA_TIER0_PINNED_ASYNC=1 ref-counted lease into per-GPU 1 GiB pinned staging slab.
    std::shared_ptr<SharedKvTier0PinnedLease> pinned_lease;
    void* ready_ev() const noexcept { return pinned_lease ? pinned_lease->ready_ev : nullptr; }
    int32_t dma_inflight_refs() const noexcept { return pinned_lease ? pinned_lease->dma_inflight_refs() : 0; }

    uint64_t bytes() const noexcept {
        uint64_t total = static_cast<uint64_t>(phys_pages.size()) * sizeof(int32_t) +
                         static_cast<uint64_t>(page_gens.size()) * sizeof(uint64_t) +
                         static_cast<uint64_t>(gdn_state.size()) +
                         static_cast<uint64_t>(qsa_idx_block_pos.size()) * sizeof(int32_t) +
                         static_cast<uint64_t>(ple_hist.size()) +
                         (pinned_lease ? static_cast<uint64_t>(pinned_lease->payload_bytes) : 0ull);
        for (const auto& t : qsa_idx_tail) total += static_cast<uint64_t>(t.size());
        for (const auto& d : qsa_idx_dead) total += static_cast<uint64_t>(d.size());
        return total;
    }
#endif
};

/// Multi-stage Tier-0 Merkle H_k index entry (bounded LRU; holds 0 pinned VRAM refcounts so eviction never leaks).
struct SharedKvTier0Entry {
    uint64_t merkle_key64 = 0;
    int64_t prefix_tokens = 0;
    uint64_t last_tick = 0;
    std::vector<SharedKvTier0StageAnchor> stages;
#ifdef STRATA_Q4_OPT
    static constexpr size_t kMaxTier0Stages = 4;
    void* ready_ev[kMaxTier0Stages] = {nullptr, nullptr, nullptr, nullptr};

    void sync_ready_evs() noexcept {
        for (size_t i = 0; i < kMaxTier0Stages; ++i) {
            ready_ev[i] = (i < stages.size()) ? stages[i].ready_ev() : nullptr;
        }
    }
    int32_t total_dma_inflight_refs() const noexcept {
        int32_t sum = 0;
        for (const auto& st : stages) sum += st.dma_inflight_refs();
        return sum;
    }
    uint64_t bytes() const noexcept {
        uint64_t total = 0;
        for (const auto& st : stages) total += st.bytes();
        return total;
    }
#endif
};

#ifdef STRATA_Q4_OPT
class SharedKvTier0Index {
public:
    static constexpr uint64_t kDefaultMaxBytes = uint64_t(1024) << 20;  // 1024 MiB

    explicit SharedKvTier0Index(size_t max_entries = 64, uint64_t max_bytes = kDefaultMaxBytes)
        : max_entries_(max_entries > 0 ? max_entries : 1), max_bytes_(max_bytes) {}

    void put(SharedKvTier0Entry entry) {
        if (entry.merkle_key64 == 0 || entry.prefix_tokens <= 0 || entry.stages.empty()) return;
        entry.sync_ready_evs();
        const uint64_t eb = entry.bytes();
        std::lock_guard<std::mutex> lk(mu_);
        const uint64_t k = entry.merkle_key64;
        auto it = map_.find(k);
        if (it != map_.end()) {
            const uint64_t old_b = it->second.bytes();
            total_bytes_ = total_bytes_ >= old_b ? (total_bytes_ - old_b) : 0;
            map_.erase(it);
        }
        if (max_bytes_ == 0 || eb > max_bytes_) return;
        while (!map_.empty() && (map_.size() >= max_entries_ || total_bytes_ > max_bytes_ - eb)) {
            if (evict_oldest_locked() == 0) break;
        }
        if (map_.size() >= max_entries_ || total_bytes_ > max_bytes_ - eb) return;
        map_.emplace(k, std::move(entry));
        total_bytes_ += eb;
    }

    bool find_copy(uint64_t key64, uint64_t now_tick, SharedKvTier0Entry& out) {
        if (key64 == 0) return false;
        std::lock_guard<std::mutex> lk(mu_);
        auto it = map_.find(key64);
        if (it == map_.end()) return false;
        it->second.last_tick = now_tick;
        out = it->second;
        return true;
    }

    bool contains(uint64_t key64) const {
        if (key64 == 0) return false;
        std::lock_guard<std::mutex> lk(mu_);
        return map_.find(key64) != map_.end();
    }

    void erase(uint64_t key64) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = map_.find(key64);
        if (it == map_.end()) return;
        const uint64_t b = it->second.bytes();
        total_bytes_ = total_bytes_ >= b ? (total_bytes_ - b) : 0;
        map_.erase(it);
    }

    void clear() {
        std::lock_guard<std::mutex> lk(mu_);
        map_.clear();
        total_bytes_ = 0;
    }

    size_t size() const {
        std::lock_guard<std::mutex> lk(mu_);
        return map_.size();
    }

    uint64_t total_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return total_bytes_;
    }

    uint64_t max_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return max_bytes_;
    }

    void set_max_bytes(uint64_t max_bytes) {
        std::lock_guard<std::mutex> lk(mu_);
        max_bytes_ = max_bytes;
        while (!map_.empty() && total_bytes_ > max_bytes_) {
            if (evict_oldest_locked() == 0) break;
        }
    }

    uint64_t evict_oldest() {
        std::lock_guard<std::mutex> lk(mu_);
        return evict_oldest_locked();
    }

    uint64_t evict_to_budget(uint64_t target_bytes) {
        std::lock_guard<std::mutex> lk(mu_);
        uint64_t freed = 0;
        while (!map_.empty() && total_bytes_ > target_bytes) {
            const uint64_t b = evict_oldest_locked();
            if (b == 0) break;
            freed += b;
        }
        return freed;
    }

private:
    uint64_t evict_oldest_locked() {
        if (map_.empty()) return 0;
        // Prefer evicting idle entries (dma_inflight_refs == 0) over slots with active async DMA.
        auto victim = map_.end();
        for (int pass = 0; pass < 2 && victim == map_.end(); ++pass) {
            for (auto cur = map_.begin(); cur != map_.end(); ++cur) {
                if (pass == 0 && cur->second.total_dma_inflight_refs() > 0) continue;
                if (victim == map_.end() ||
                    cur->second.last_tick < victim->second.last_tick ||
                    (cur->second.last_tick == victim->second.last_tick && cur->first < victim->first)) {
                    victim = cur;
                }
            }
        }
        if (victim == map_.end()) return 0;
        const uint64_t b = victim->second.bytes();
        total_bytes_ = total_bytes_ >= b ? (total_bytes_ - b) : 0;
        map_.erase(victim);
        return b;
    }

    size_t max_entries_ = 64;
    uint64_t max_bytes_ = kDefaultMaxBytes;
    uint64_t total_bytes_ = 0;
    mutable std::mutex mu_;
    std::unordered_map<uint64_t, SharedKvTier0Entry> map_;
};
#else
class SharedKvTier0Index {
public:
    explicit SharedKvTier0Index(size_t max_entries = 64) : max_entries_(max_entries > 0 ? max_entries : 1) {}

    void put(SharedKvTier0Entry entry);
    bool find_copy(uint64_t key64, uint64_t now_tick, SharedKvTier0Entry& out);
    void erase(uint64_t key64);
    void clear();
    size_t size() const;

private:
    size_t max_entries_ = 64;
    mutable std::mutex mu_;
    std::unordered_map<uint64_t, SharedKvTier0Entry> map_;
};
#endif

/// Allocate a SharedKvArena on `device` for `n_qsa_layers` layers holding `total_cells` pooled cells
/// and co-paged `idx_pooled` (FP16 256 B/page when `idx_pooled_fp16` is true, else FP32 512 B/page).
#ifdef STRATA_Q4_OPT
std::shared_ptr<SharedKvArena> shared_kv_create_arena(const ModelGeometry& g, int64_t n_qsa_layers, int64_t qsa_ord0,
                                                      int64_t total_cells, int kv_format, bool kv_rot,
                                                      bool idx_pooled_fp16, int device, std::string& err,
                                                      bool idx_pooled_fp8 = false);
#else
std::shared_ptr<SharedKvArena> shared_kv_create_arena(const ModelGeometry& g, int64_t n_qsa_layers, int64_t qsa_ord0,
                                                      int64_t total_cells, int kv_format, bool kv_rot,
                                                      bool idx_pooled_fp16, int device, std::string& err);
#endif
/// Overload compatible with upstream 7-arg callers (defaults co-paged idx_pooled to FP32).
std::shared_ptr<SharedKvArena> shared_kv_create_arena(const ModelGeometry& g, int64_t n_qsa_layers, int64_t qsa_ord0,
                                                      int64_t total_cells, int kv_format, bool kv_rot, int device,
                                                      std::string& err);

/// Create a per-session binding backed by `dev_page_table` (length `max_pages` int32s in device memory).
std::shared_ptr<SharedKvBinding> shared_kv_create_binding(const std::shared_ptr<SharedKvArena>& arena,
                                                          int32_t* dev_page_table, int64_t max_pages,
                                                          std::string& err);

/// Release all logical pages >= `first_logical_page`, decrementing refcounts and returning 0-ref pages to free_list.
void shared_kv_release_from(SharedKvBinding& b, int64_t first_logical_page, void* stream = nullptr);

/// Truncate a session's shared KV pages past `upto_cells` (keeps logical pages [0, ceil(upto_cells / page_size))).
void shared_kv_truncate(SessionState& s, int64_t upto_cells, void* stream = nullptr);

/// Exact physical pages `shared_kv_prepare_write` would allocate for [pos0, pos0 + n_tokens), or 0 if not shared.
int64_t shared_kv_estimate_write_pages(const SessionState& s, int64_t pos0, int64_t n_tokens);

/// Count of physical pages currently held exclusively (refcount == 1) by `s`.
int64_t shared_kv_exclusive_pages(const SessionState& s);

/// Ensure every logical page covering [pos0, pos0 + n_tokens) is mapped with refcount == 1 (alloc + zero-cleanse / CoW).
bool shared_kv_prepare_write(SharedKvBinding& b, int64_t pos0, int64_t n_tokens, void* stream, std::string& err);
bool shared_kv_prepare_write(SessionState& s, int64_t pos0, int64_t n_tokens, void* stream, std::string& err);
#ifdef STRATA_Q4_OPT
struct SharedKvBatchWriteItem {
    SharedKvBinding* binding = nullptr;
    int64_t pos0 = 0;
    int64_t n_tokens = 0;
};
/// Opt-in (STRATA_SHARED_KV_BATCH_PREP=1): prepare multiple slot runs sharing an arena under a single
/// mutex lock, zeroing fresh physical pages and scattering small page-table updates via one fused kernel.
bool shared_kv_prepare_write_batch(const SharedKvBatchWriteItem* items, int n_items, void* stream, std::string& err);
#endif

/// Zero-copy CoW prefix sharing: `to` shares physical pages [0, ceil(upto_cells / page_size)) of `from` (refcount++).
bool shared_kv_share_prefix(SharedKvBinding& from, SharedKvBinding& to, int64_t upto_cells, void* stream,
                            std::string& err);

/// Physical D2D page clone (used when STRATA_SHARED_KV_POOL=1 and STRATA_PREFIX_COW=0 for A/B).
bool shared_kv_clone_prefix(SharedKvBinding& from, SharedKvBinding& to, int64_t upto_cells, void* stream,
                            std::string& err);

#ifdef STRATA_Q4_OPT
/// Returns the physical page ID mapped at `logical_page` iff it is mapped and exclusively owned
/// (refcount == 1), else -1. Never returns a CoW-shared page so callers cannot mutate sibling slots.
int32_t shared_kv_exclusive_phys_page(const SharedKvBinding& b, int64_t logical_page);

/// Populates BatchStepMeta::n_prefix_groups, pgrp_*, and row_shared_blocks for active runs sharing
/// immutable complete physical pages in the same SharedKvArena (refcount >= group_size), strictly
/// excluding partial CoW split boundary pages and uncommitted verify pages.
void shared_kv_fill_prefix_dedup_meta(const std::vector<SessionState*>& slots,
                                      const int64_t* row_pos,
                                      strata::kernels::BatchStepMeta& m,
                                      int64_t min_blocks = 64);
#endif

/// Zero unused sub-page KV tail cells [L % page_size .. page_size) on logical page `L / page_size`
/// ONLY if that physical page is exclusively owned (refcount == 1). Never mutates shared pages.
bool shared_kv_zero_partial_page_tail(const SharedKvBinding& b, int64_t local_layer, int64_t L, void* stream,
                                      std::string& err);

/// Capture one stage's Tier-0 Merkle H_k anchor (active page IDs, page epochs, private GDN + QSA idx metadata).
bool shared_kv_tier0_capture_stage(const SessionState& s, const ModelGeometry& g, int64_t prefix_tokens, int device,
                                   void* stream, SharedKvTier0StageAnchor& out, std::string& err);

#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
/// RAII refcount pin over [0, ceil(prefix_tokens / page_size)) physical pages inside a SharedKvArena.
/// Holds refcount++ so subsequent writes to a shared boundary page trigger automatic CoW (leaving the
/// pinned physical page immutable for post-TTFT async D2H), and guarantees unpin + event cleanup on all
/// normal, error, cancel, BYIELD, OOM, and shutdown paths (0 B extra VRAM).
struct SharedKvBasePin {
    std::shared_ptr<SharedKvArena> arena;
    std::vector<int32_t> phys_pages;
    int64_t prefix_tokens = 0;
    int device = -1;
    void* ready_event = nullptr;  // cudaEvent_t (cudaEventDisableTiming) recorded on compute_stream

    SharedKvBasePin() = default;
    SharedKvBasePin(SharedKvBasePin&& o) noexcept;
    SharedKvBasePin& operator=(SharedKvBasePin&& o) noexcept;
    SharedKvBasePin(const SharedKvBasePin&) = delete;
    SharedKvBasePin& operator=(const SharedKvBasePin&) = delete;
    ~SharedKvBasePin() { release(); }

    bool valid() const noexcept { return arena != nullptr && !phys_pages.empty(); }
    void release() noexcept;
};

/// Pin [0, prefix_tokens) physical pages of `s`'s SharedKvBinding under arena->mu and record a
/// non-blocking CUDA event on `compute_stream` (zero host sync, 0 B extra VRAM).
bool shared_kv_pin_prefix(const SessionState& s, int64_t prefix_tokens, void* compute_stream,
                          SharedKvBasePin& out, std::string& err);

/// Coalesce contiguous physical runs from an explicit pinned physical page table (`phys_pages`)
/// instead of a live SessionState's mutable `host_page_table`.
bool shared_kv_save_pinned_layer_array(
    const SharedKvArena& arena, const std::vector<int32_t>& phys_pages, int64_t local_layer,
    int array_idx, int64_t n_pages,
    const std::function<bool(size_t logical_off, const void* dev_src, size_t bytes)>& emit,
    std::string& err);
#endif

/// Atomically attach a Tier-0 Merkle H_k anchor to `dst`: validates every page epoch under arena mutex,
/// increments refcounts (0 QSA H2D bytes!), uploads only int32 page_table, and H2D-DMAs only the private
/// GDN Anchor Snapshot in <= `max_slice_bytes` paced slices plus QSA idx metadata.
bool shared_kv_tier0_attach_stage(const SharedKvTier0StageAnchor& anchor, SessionState& dst, const ModelGeometry& g,
                                  void* stream, std::string& err,
                                  size_t max_slice_bytes = kSharedKvGdnPacedSliceBytes);

/// Paced H2D upload helper (<= max_slice_bytes per cudaMemcpyAsync) for GDN anchor transfers on PCIe x4 GPUs.
bool shared_kv_upload_gdn_paced(void* dev_dst, const void* host_src, size_t total_bytes, void* stream,
                                std::string& err, size_t max_slice_bytes = kSharedKvGdnPacedSliceBytes);

/// Save/restore one layer's logical pages [0, n_pages) through `st.shared_kv` (KV arrays 0..3 or idx_pooled=4).
bool shared_kv_save_layer_array(const SharedKvBinding& b, int64_t local_layer, int array_idx, int64_t n_pages,
                                const std::function<bool(size_t logical_off, const void* dev_src, size_t bytes)>& emit,
                                std::string& err);
bool shared_kv_restore_layer_array(const SharedKvBinding& b, int64_t local_layer, int array_idx, int64_t n_pages,
                                   const std::function<bool(size_t logical_off, void* dev_dst, size_t bytes)>& fill,
                                   std::string& err);

/// Verify min_g(free_bytes[g]) >= min_free_bytes across all stage GPU devices (e.g. >= 768 MiB post-boot dry-run).
bool shared_kv_check_vram_headroom(const std::vector<int>& devices, uint64_t min_free_bytes,
                                   int& worst_dev, uint64_t& worst_free_bytes, std::string& err);

#ifdef STRATA_Q4_OPT
/// Pre-allocate per-GPU pinned-async Tier-0 staging slab (default 1 GiB/GPU) + double-buffered tmp_dev
/// + dedicated low-priority async D2H stream (STRATA_TIER0_PINNED_ASYNC=1).
bool shared_kv_tier0_pinned_prealloc(int device, size_t min_tmp_dev_bytes, std::string& err,
                                     size_t slab_bytes = (size_t(1024) << 20));

struct SharedKvTier0PinnedStats {
    uint64_t runtime_dev_allocs = 0;
    uint64_t runtime_dev_frees = 0;
    uint64_t capture_count = 0;
    uint64_t attach_count = 0;
    uint64_t slot_reuses = 0;
    uint64_t slot_wait_evictions = 0;
    size_t slab_bytes = 0;
    size_t slot_stride = 0;
    size_t total_slots = 0;
    size_t active_slots = 0;
};

SharedKvTier0PinnedStats shared_kv_tier0_pinned_stats(int device);
size_t shared_kv_tier0_pinned_free_slots(int device);
bool shared_kv_tier0_pinned_slab_full(int device);
bool shared_kv_tier0_is_slab_exhausted_error(const std::string& err);
void shared_kv_tier0_pinned_reset_for_test(int device);
bool shared_kv_copy_page_d2d_for_test(SharedKvArena& a, int32_t src_phys, int32_t dst_phys,
                                      void* stream, std::string& err);
#endif

}  // namespace strata::core
