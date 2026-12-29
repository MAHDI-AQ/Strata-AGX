#pragma once
// include/strata/agx/radix_cow_kv_pool.hpp - Opt-in Zero-Copy Shared-Prefix Radix-COW Paged KV Pool.
//
// Gated strictly behind STRATA_KV_RADIX_COW=1 (default=0, zero overhead and upstream-identical when off).
//
// Architecture:
//   - Content-addressed prefix registry indexed by rolling 128-bit page hashes:
//       H(p) = Sponge128(H(p-1), token_slice[0..page_tokens-1], lora_epoch, kv_format, kv_rot, idx_pooled, p)
//     paired with exact token-slice & metadata equality checks (0% false-positive aliasing).
//   - Zero-copy read sharing: fresh or resuming slots matching an existing committed prefix bind directly
//     to the existing physical page IDs via refcount++ (0 KV bytes copied, 0 duplicate VRAM pages).
//   - Concurrent cold-prefill / snapshot-restore coalescing: `commit_prefix` deduplicates full committed
//     pages already present in the registry, rebinding duplicate physical pages to the canonical physical
//     page and immediately freeing redundant VRAM pages.
//   - Sub-page Copy-on-Write on divergence: when a slot writes into a shared page (refcount > 1) at a
//     partial-page boundary (0 < pos0 % page_tokens < page_tokens), allocates a fresh physical page and
//     emits a sub-page copy of ONLY the valid shared prefix slice (`copy_tokens = pos0 % page_tokens`),
//     never copying trailing cells past the divergence point.
//   - Leaf-first O(1) LRU eviction ring: when a slot releases/drops a committed radix page whose refcount
//     reaches 0, the physical page is retained in an unreferenced LRU ring for instant zero-copy resurrection
//     by subsequent slots, and reclaimed leaf-first (`evict_lru_unreferenced`) under pool pressure BEFORE
//     ever failing with pool OOM.
//   - CUDA-Graph-Capture Safe: all pool pointers and per-session `dev_page_table` device addresses remain
//     fixed for process lifetime; all page-table mutations, sub-page D2D CoW copies, and H2D page-table
//     uploads execute strictly outside CUDA graph capture.

#include "strata/core/shared_kv_plan.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::core {
struct SharedKvArena;
struct SharedKvBinding;
}  // namespace strata::core

namespace strata::agx {

inline constexpr int32_t kRadixCowMaxPlanes = 64;
inline constexpr int32_t kRadixCowMaxSubpageCopies = 32;

/// Single-launch batched sub-page / full-page CoW descriptor passed via __grid_constant__ (<= 2048 B).
struct RadixCowSubpageBatchDesc {
    void*    plane_base[kRadixCowMaxPlanes] = {};
    uint32_t plane_page_bytes[kRadixCowMaxPlanes] = {};
    uint32_t plane_head_stride[kRadixCowMaxPlanes] = {};
    uint32_t plane_cell_bytes[kRadixCowMaxPlanes] = {};
    uint8_t  plane_is_idx[kRadixCowMaxPlanes] = {};
    int32_t  src_phys[kRadixCowMaxSubpageCopies] = {};
    int32_t  dst_phys[kRadixCowMaxSubpageCopies] = {};
    uint16_t copy_tokens[kRadixCowMaxSubpageCopies] = {};
    uint8_t  copy_idx[kRadixCowMaxSubpageCopies] = {};
    int32_t  n_planes = 0;
    int32_t  n_copies = 0;
    int32_t  n_heads = 0;
    int32_t  page_size = 4;
};

static_assert(sizeof(RadixCowSubpageBatchDesc) <= 2048,
              "RadixCowSubpageBatchDesc must stay within 2048 B constant-parameter budget");

/// Multi-plane physical pool descriptor for single-launch scattered page clone and pack/unpack (<= 2048 B).
struct RadixKvPlaneTable {
    void*    pool_base[kRadixCowMaxPlanes] = {};
    void*    flat_base[kRadixCowMaxPlanes] = {};
    uint32_t page_bytes[kRadixCowMaxPlanes] = {};
    int32_t  n_planes = 0;
};

static_assert(sizeof(RadixKvPlaneTable) <= 2048,
              "RadixKvPlaneTable must stay within 2048 B constant-parameter budget");

namespace cuda {

/// Single-launch batched D2D sub-page / full-page CoW copy across all layers, arrays, and idx_pooled.
bool radix_cow_copy_subpage_batch_cuda(const RadixCowSubpageBatchDesc& desc, void* stream) noexcept;

/// Single-launch 128-bit uint4 scattered-to-scattered page clone across all layers, arrays, and idx_pooled.
bool radix_kv_clone_pages_cuda(const RadixKvPlaneTable& planes,
                               const int32_t* d_src_pages,
                               const int32_t* d_dst_pages,
                               int32_t n_pages,
                               void* stream) noexcept;

/// Single-launch 128-bit uint4 GPU gather (unpack=false) or scatter (unpack=true) for fragmented save/restore.
bool radix_kv_pack_unpack_cuda(const RadixKvPlaneTable& planes,
                               const int32_t* d_page_table,
                               int32_t n_pages,
                               bool unpack,
                               void* stream) noexcept;

/// Fail-closed query for whether `stream` is actively capturing a CUDA Graph.
bool radix_cow_stream_is_capturing(void* stream) noexcept;

}  // namespace cuda

/// 128-bit rolling content hash identifying a full committed KV page in the prefix tree.
struct RadixHash128 {
    uint64_t lo = 0;
    uint64_t hi = 0;

    constexpr bool operator==(const RadixHash128& o) const noexcept { return lo == o.lo && hi == o.hi; }
    constexpr bool operator!=(const RadixHash128& o) const noexcept { return !(*this == o); }
    constexpr bool is_zero() const noexcept { return lo == 0 && hi == 0; }
};

struct RadixHash128Hasher {
    size_t operator()(const RadixHash128& h) const noexcept {
        uint64_t x = h.lo ^ (h.hi * 0x9e3779b97f4a7c15ull);
        x ^= x >> 30;
        x *= 0xbf58476d1ce4e5b9ull;
        x ^= x >> 27;
        x *= 0x94d049bb133111ebull;
        x ^= x >> 31;
        return static_cast<size_t>(x);
    }
};

/// Namespace isolation key preventing cross-LoRA, cross-format, or cross-rotation KV aliasing.
struct RadixNamespace {
    uint64_t lora_epoch = 0;     ///< LoRA adapter epoch / scale mix (e.g., 0 = base/vision bypass, >0 = active LoRA)
    int32_t  kv_format = 0;      ///< strata::kernels::KvFormat tag (F16 / Int8 / Q4 / Hybrid)
    bool     kv_rot = false;     ///< Walsh-Hadamard KV rotation flag
    bool     idx_pooled = false; ///< 1:1 pooled FP32 QSA indexer plane active in arena

    constexpr bool operator==(const RadixNamespace& o) const noexcept {
        return lora_epoch == o.lora_epoch && kv_format == o.kv_format &&
               kv_rot == o.kv_rot && idx_pooled == o.idx_pooled;
    }
    constexpr bool operator!=(const RadixNamespace& o) const noexcept { return !(*this == o); }
};

/// Exact sub-page or full-page Copy-on-Write descriptor emitted by `RadixCowKvPool::prepare_write`.
struct RadixCowCopy {
    int32_t src_phys = -1;
    int32_t dst_phys = -1;
    int64_t logical_page = -1;
    int32_t copy_tokens = 0;       ///< Valid prefix cells to copy per KV head: strictly in (0, page_tokens]
    bool    copy_idx_pooled = false;
};

struct RadixCowPrepareResult {
    bool ok = false;
    int64_t dirty_lo = 0;
    int64_t dirty_hi = -1;
    int64_t evicted_pages = 0;
    std::vector<RadixCowCopy> cow_copies;
};

struct RadixCowMatchResult {
    int64_t matched_pages = 0;
    int64_t matched_tokens = 0;
    int64_t resurrected_from_lru = 0;
    RadixHash128 deepest_hash{};
};

struct RadixCowCommitResult {
    int64_t registered_pages = 0;
    int64_t dedup_rebound_pages = 0;
    int64_t freed_duplicate_pages = 0;
    int64_t dirty_lo = 0;
    int64_t dirty_hi = -1;
    RadixHash128 deepest_hash{};
    /// Physical pages pinned (refcount held at 1) until `dev_page_table` H2D upload finishes on GPU.
    std::vector<int32_t> deferred_free_pages;
};

struct RadixCowStats {
    int64_t total_pages = 0;
    int64_t page_tokens = 4;
    int64_t indexed_pages = 0;
    int64_t active_shared_pages = 0;
    int64_t cached_unreferenced_pages = 0;
    int64_t leaf_evictable_pages = 0;
    uint64_t prefix_attach_calls = 0;
    uint64_t prefix_hit_pages = 0;
    uint64_t prefix_resurrected_pages = 0;
    uint64_t commit_calls = 0;
    uint64_t commit_registered_pages = 0;
    uint64_t commit_dedup_rebound_pages = 0;
    uint64_t cow_splits = 0;
    uint64_t cow_subpage_copies = 0;
    uint64_t cow_fullpage_copies = 0;
    uint64_t cow_zero_copy_splits = 0;
    uint64_t cow_tokens_copied = 0;
    uint64_t cow_tokens_skipped = 0;
    uint64_t lru_evictions = 0;
    uint64_t lora_epoch_invalidations = 0;
    uint64_t capture_blocked = 0;
    uint64_t batched_cow_launches = 0;
    uint64_t clone_prefix_calls = 0;
};

/// Exact analytical VRAM savings report for shared-prefix multi-slot deployments.
struct RadixVramSavingsReport {
    int64_t  n_qsa_layers = 0;
    int64_t  n_slots = 0;
    int64_t  shared_prefix_tokens = 0;
    int64_t  page_tokens = 4;
    int64_t  pages_per_slot = 0;
    uint64_t bytes_per_page_per_layer = 0;
    uint64_t idx_bytes_per_page_per_layer = 0;
    uint64_t single_copy_kv_bytes = 0;
    uint64_t single_copy_total_bytes = 0;
    uint64_t naive_kv_bytes = 0;
    uint64_t naive_total_bytes = 0;
    uint64_t radix_kv_bytes = 0;
    uint64_t radix_total_bytes = 0;
    uint64_t saved_kv_bytes = 0;
    uint64_t saved_total_bytes = 0;
    double   page_reduction_factor = 1.0;
};

/// Compute deterministic 128-bit namespace root hash seed (logical page -1).
RadixHash128 radix_root_hash(const RadixNamespace& ns, int64_t page_tokens) noexcept;

/// Advance rolling 128-bit content hash over one full `page_tokens`-aligned token block.
RadixHash128 radix_next_page_hash(const RadixHash128& parent, const int32_t* page_toks,
                                  int64_t page_tokens, int64_t logical_page,
                                  const RadixNamespace& ns) noexcept;

/// Compute exact VRAM footprint & savings for `n_slots` sharing `shared_prefix_tokens`.
/// `kv_format`: 0=FP16, 1=INT8, 2=Q4_0, 3=Hybrid(K8V4) (matching strata::kernels::kKv*).
RadixVramSavingsReport compute_radix_vram_savings(int64_t n_qsa_layers, int64_t n_slots,
                                                  int64_t shared_prefix_tokens, int32_t kv_format,
                                                  bool idx_pooled_enabled, int64_t page_tokens = 4,
                                                  int64_t n_head_kv = 2, int64_t head_dim = 256,
                                                  int64_t idx_dim = 128) noexcept;

/// Pure-CPU content-addressed Radix-COW registry layered directly onto `strata::core::SharedKvPageCore`.
/// Caller holds external arena mutex (`SharedKvArena::mu`) when shared across threads.
class RadixCowKvPool {
public:
    static constexpr int64_t kInlineMaxTokens = 16;

    RadixCowKvPool() = default;

    void init(int64_t total_pages, int64_t page_tokens = 4);

    int64_t total_pages() const noexcept { return total_pages_; }
    int64_t page_tokens() const noexcept { return page_tokens_; }
    int64_t cached_unreferenced_pages() const noexcept { return cached_unreferenced_pages_; }
    int64_t indexed_pages() const noexcept { return static_cast<int64_t>(hash_to_phys_.size()); }
    bool    is_indexed(int32_t phys) const noexcept;

    /// Total immediately available + LRU-reclaimable physical pages without dropping any live slot.
    int64_t reclaimable_free_pages(const strata::core::SharedKvPageCore& core) const noexcept {
        return core.free_pages() + cached_unreferenced_pages_;
    }

    /// Zero-copy prefix attachment for a slot: matches the longest `page_tokens`-aligned committed prefix
    /// in `(lora_epoch, kv_format, kv_rot, idx_pooled)`, resurrects any LRU-cached pages (`0 -> 1`),
    /// increments refcounts BEFORE releasing the slot's prior pages, and writes `host_pt[0..matched-1]`.
    /// Optional `max_align_tokens >= 0` caps attachment to a GDN checkpoint boundary.
    RadixCowMatchResult attach_prefix(strata::core::SharedKvPageCore& core,
                                      int32_t* host_pt, int64_t max_pages, int64_t& active_pages,
                                      const int32_t* tokens, int64_t n_tokens,
                                      const RadixNamespace& ns,
                                      int64_t max_align_tokens = -1);

    /// Read-only prefix probe (no refcount mutation, no LRU removal) returning longest aligned hit length.
    RadixCowMatchResult probe_prefix(const int32_t* tokens, int64_t n_tokens,
                                     const RadixNamespace& ns,
                                     int64_t max_align_tokens = -1) const noexcept;

    /// Commit full `page_tokens`-aligned pages `[0 .. floor(n_tokens / page_tokens))` into the radix tree.
    /// If another slot already committed an identical page to a canonical physical ID `canon_phys != phys`,
    /// rebinds `host_pt[p] = canon_phys` (`refcount++`). When `defer_duplicate_frees == true`, any duplicate
    /// page whose refcount would drop to 0 stays pinned at refcount == 1 in `res.deferred_free_pages` until
    /// `finalize_deferred_frees()` is called AFTER `dev_page_table` H2D upload completes on GPU (prevents async UAF).
    RadixCowCommitResult commit_prefix(strata::core::SharedKvPageCore& core,
                                       int32_t* host_pt, int64_t max_pages, int64_t active_pages,
                                       const int32_t* tokens, int64_t n_tokens,
                                       const RadixNamespace& ns,
                                       bool defer_duplicate_frees = false);

    /// Release duplicate physical pages pinned by `commit_prefix(..., defer_duplicate_frees=true)` once
    /// the corresponding `dev_page_table` H2D upload has completed on GPU.
    int64_t finalize_deferred_frees(strata::core::SharedKvPageCore& core,
                                    std::vector<int32_t>& deferred_pages);

    /// Fast read-only check for whether `prepare_write` requires any allocation, CoW split, or radix detach.
    /// Returns false when every target page is already exclusive & unindexed (capture-safe O(1) fast path).
    bool prepare_write_needs_mutation(const strata::core::SharedKvPageCore& core,
                                      const int32_t* host_pt, int64_t max_pages,
                                      int64_t pos0, int64_t n_tokens) const noexcept;

    /// Atomic write preparation with automatic leaf-first LRU eviction and sub-page CoW planning.
    /// - Reclaims up to `need_alloc - core.free_pages()` unreferenced cached pages BEFORE failing OOM.
    /// - On `refcount > 1`: allocates fresh physical page and emits exact `copy_tokens < page_tokens`
    ///   sub-page slice copy for partial-head divergence (preserving `idx_pooled` for all `p >= 0`).
    /// - On `refcount == 1 && is_indexed(phys)`: detaches stale radix key before in-place overwrite.
    RadixCowPrepareResult prepare_write(strata::core::SharedKvPageCore& core,
                                        int32_t* host_pt, int64_t max_pages, int64_t& active_pages,
                                        int64_t pos0, int64_t n_tokens, std::string& err,
                                        bool preserve_suffix = false);

    /// Zero-copy explicit slot-to-slot prefix sharing (`from_pt -> to_pt`) preserving radix LRU invariants
    /// when releasing `to_pt`'s previous mappings.
    bool share_prefix(strata::core::SharedKvPageCore& core,
                      const int32_t* from_pt, int64_t from_max,
                      int32_t* to_pt, int64_t to_max, int64_t& to_active,
                      int64_t upto_cells, int64_t& n_pages_out, std::string& err);

    /// Radix-safe physical page clone (`from_pt -> to_pt`): releases `to_pt` through `RadixCowKvPool::release_from`
    /// (preserving radix/LRU invariants!), reclaims LRU pages if needed, and allocates fresh ascending physical pages.
    bool clone_prefix(strata::core::SharedKvPageCore& core,
                      const int32_t* from_pt, int64_t from_max,
                      int32_t* to_pt, int64_t to_max, int64_t& to_active,
                      int64_t upto_cells,
                      std::vector<int32_t>& src_pages, std::vector<int32_t>& dst_pages,
                      std::string& err);

    void note_capture_blocked() noexcept { ++capture_blocked_; }
    void note_batched_cow_launch() noexcept { ++batched_cow_launches_; }

    /// Release logical pages `[first_logical_page .. active_pages)` in reverse order.
    /// Zero-ref indexed pages enter the leaf-first LRU eviction ring; unindexed pages return directly
    /// to `core.free_list`.
    void release_from(strata::core::SharedKvPageCore& core,
                      int32_t* host_pt, int64_t& active_pages, int64_t first_logical_page);

    /// Reclaim up to `target_pages` unreferenced cached pages (`refcount == 0`) from the LRU ring
    /// (leaf nodes first so shared shallow system/repo prefixes survive deepest tail eviction).
    int64_t evict_lru_unreferenced(strata::core::SharedKvPageCore& core, int64_t target_pages);

    /// Invalidate all indexed pages belonging to `lora_epoch`:
    /// - Unreferenced pages in that epoch are immediately returned to `core.free_list`.
    /// - Active pages (`refcount >= 1`) are detached from the index so no new slot matches them,
    ///   while active owners finish cleanly and free directly to `core.free_list` on release.
    int64_t invalidate_lora_epoch(strata::core::SharedKvPageCore& core, uint64_t lora_epoch);

    /// Reclaim all unreferenced cached pages to `core.free_list`.
    int64_t clear_all_unreferenced(strata::core::SharedKvPageCore& core) {
        return evict_lru_unreferenced(core, cached_unreferenced_pages_);
    }

    RadixCowStats stats(const strata::core::SharedKvPageCore& core) const noexcept;

    /// Full structural & conservation invariant check (for unit tests and audits).
    bool verify_invariants(const strata::core::SharedKvPageCore& core, std::string* reason = nullptr) const;

private:
    enum class LruList : uint8_t { None = 0, Leaf = 1, NonLeaf = 2 };

    struct PhysMeta {
        bool indexed = false;
        RadixHash128 hash{};
        RadixHash128 parent_hash{};
        RadixNamespace ns{};
        int64_t logical_page = -1;
        int32_t parent_phys = -1;
        uint64_t parent_gen = 0;
        uint64_t gen = 1;
        uint32_t children_count = 0;
        LruList lru_list = LruList::None;
        int32_t lru_prev = -1;
        int32_t lru_next = -1;
        uint64_t last_touch_tick = 0;
        int32_t inline_tokens[kInlineMaxTokens]{};
        std::vector<int32_t> overflow_tokens;
    };

    bool tokens_equal(const PhysMeta& m, const int32_t* tok) const noexcept;
    void store_tokens(PhysMeta& m, const int32_t* tok);
    int32_t find_exact_phys(const RadixHash128& h, const RadixHash128& parent_h,
                            int64_t logical_page, const RadixNamespace& ns,
                            const int32_t* tok) const noexcept;

    void lru_link_tail(int32_t phys, LruList which) noexcept;
    void lru_unlink(int32_t phys) noexcept;
    void enter_lru_if_unreferenced(int32_t phys) noexcept;
    void resurrect_from_lru(int32_t phys) noexcept;
    void detach_indexed_phys(int32_t phys) noexcept;
    void on_parent_child_added(int32_t parent_phys, uint64_t parent_gen) noexcept;
    void on_parent_child_removed(int32_t parent_phys, uint64_t parent_gen) noexcept;
    void ensure_free_list_ascending(strata::core::SharedKvPageCore& core);

    int64_t total_pages_ = 0;
    int64_t page_tokens_ = 4;
    int64_t cached_unreferenced_pages_ = 0;
    int64_t leaf_lru_count_ = 0;
    int64_t nonleaf_lru_count_ = 0;
    int32_t leaf_lru_head_ = -1;
    int32_t leaf_lru_tail_ = -1;
    int32_t nonleaf_lru_head_ = -1;
    int32_t nonleaf_lru_tail_ = -1;
    uint64_t touch_clock_ = 0;
    bool free_list_unsorted_ = false;

    std::vector<PhysMeta> phys_meta_;
    // Hash -> head of bucket or direct vector (handles theoretical 128-bit collision cleanly with exact compare).
    std::unordered_map<RadixHash128, std::vector<int32_t>, RadixHash128Hasher> hash_to_phys_;

    // Telemetry counters
    uint64_t prefix_attach_calls_ = 0;
    uint64_t prefix_hit_pages_ = 0;
    uint64_t prefix_resurrected_pages_ = 0;
    uint64_t commit_calls_ = 0;
    uint64_t commit_registered_pages_ = 0;
    uint64_t commit_dedup_rebound_pages_ = 0;
    uint64_t cow_splits_ = 0;
    uint64_t cow_subpage_copies_ = 0;
    uint64_t cow_fullpage_copies_ = 0;
    uint64_t cow_zero_copy_splits_ = 0;
    uint64_t cow_tokens_copied_ = 0;
    uint64_t cow_tokens_skipped_ = 0;
    uint64_t lru_evictions_ = 0;
    uint64_t lora_epoch_invalidations_ = 0;
    uint64_t capture_blocked_ = 0;
    uint64_t batched_cow_launches_ = 0;
    uint64_t clone_prefix_calls_ = 0;
};

// =================================================================================================
// Sidecar Runtime Hooks (opt-in STRATA_KV_RADIX_COW=1, default=0)
// =================================================================================================

struct SharedKvArenaExt;

bool kv_radix_cow_enabled_agx() noexcept;

/// Attach a `SharedKvArenaExt` owning a `RadixCowKvPool` when `STRATA_KV_RADIX_COW=1` (no-op when off).
void shared_kv_arena_on_init_agx(strata::core::SharedKvArena& arena);

/// True iff `arena` has an active Radix-COW registry (`STRATA_KV_RADIX_COW=1`).
bool shared_kv_radix_active_agx(const strata::core::SharedKvArena& arena) noexcept;

/// Unreferenced LRU-cached prefix pages reclaimable from `arena` without dropping any live slot.
int64_t shared_kv_arena_reclaimable_agx(const strata::core::SharedKvArena& arena) noexcept;

/// Radix-aware `release_from` (caller holds `arena.mu`). Returns false when radix mode is off.
bool shared_kv_radix_release_from_agx(strata::core::SharedKvArena& arena,
                                      strata::core::SharedKvBinding& b,
                                      int64_t first_logical_page);

/// Reclaim unreferenced LRU pages so `arena.core.free_pages() >= need_pages` (caller holds `arena.mu`).
int64_t shared_kv_radix_reclaim_for_agx(strata::core::SharedKvArena& arena, int64_t need_pages);

/// Radix-aware `prepare_write` with automatic LRU eviction and exact `< page_tokens` D2D sub-page CoW.
bool shared_kv_radix_prepare_write_agx(strata::core::SharedKvBinding& b, int64_t pos0, int64_t n_tokens,
                                       void* stream, std::string& err);

/// Radix-aware `share_prefix` preserving LRU ring invariants on target release.
bool shared_kv_radix_share_prefix_agx(strata::core::SharedKvBinding& from, strata::core::SharedKvBinding& to,
                                      int64_t upto_cells, void* stream, std::string& err);

/// Radix-safe `clone_prefix` releasing target through RadixCowKvPool and cloning via single-launch uint4 GPU kernel.
bool shared_kv_radix_clone_prefix_agx(strata::core::SharedKvBinding& from, strata::core::SharedKvBinding& to,
                                      int64_t upto_cells, void* stream, std::string& err);

/// Fragmentation-immune GPU-gathered save / GPU-scattered restore hooks for radix-enabled arenas.
bool shared_kv_radix_save_layer_array_agx(
    const strata::core::SharedKvBinding& b, int64_t local_layer, int array_idx, int64_t n_pages,
    const std::function<bool(size_t logical_off, const void* dev_src, size_t bytes)>& emit,
    std::string& err);
bool shared_kv_radix_restore_layer_array_agx(
    const strata::core::SharedKvBinding& b, int64_t local_layer, int array_idx, int64_t n_pages,
    const std::function<bool(size_t logical_off, void* dev_dst, size_t bytes)>& fill,
    std::string& err);
bool shared_kv_radix_save_idx_pooled_agx(
    const strata::core::SharedKvBinding& b, int64_t local_layer, int64_t n_completed_blocks,
    const std::function<bool(size_t logical_off, const void* dev_src, size_t bytes)>& emit,
    std::string& err);
bool shared_kv_radix_restore_idx_pooled_agx(
    const strata::core::SharedKvBinding& b, int64_t local_layer, int64_t n_completed_blocks,
    const std::function<bool(size_t logical_off, void* dev_dst, size_t bytes)>& fill,
    std::string& err);

/// Zero-copy content-addressed prefix attach onto `b` (uploads `dev_page_table` asynchronously on `stream`).
bool shared_kv_radix_attach_prefix_agx(strata::core::SharedKvBinding& b, const int32_t* tokens, int64_t n_tokens,
                                       uint64_t lora_epoch, void* stream, RadixCowMatchResult& out,
                                       std::string& err, int64_t max_align_tokens = -1);

/// Commit full pages of `b` into the arena's radix registry and deduplicate any redundant physical pages
/// (deferring duplicate page free until `dev_page_table` H2D upload finishes on GPU).
bool shared_kv_radix_commit_prefix_agx(strata::core::SharedKvBinding& b, const int32_t* tokens, int64_t n_tokens,
                                       uint64_t lora_epoch, void* stream, RadixCowCommitResult& out,
                                       std::string& err);

/// Invalidate all radix entries belonging to `lora_epoch` on `arena`.
int64_t shared_kv_radix_invalidate_lora_epoch_agx(strata::core::SharedKvArena& arena, uint64_t lora_epoch);

/// Invalidate all radix entries belonging to `lora_epoch` across all live radix-enabled arenas.
int64_t shared_kv_radix_invalidate_all_arenas_lora_epoch_agx(uint64_t lora_epoch);

/// Session-teardown safety hook called from `session_release()` (returns shared pages to LRU ring & bumps epochs).
void session_on_release_shared_kv_agx(strata::core::SharedKvBinding& b);

/// Test-only helper to toggle simulated CUDA-graph capture state in offline CPU standalone builds.
void shared_kv_radix_set_test_capturing_agx(bool capturing) noexcept;

/// Access the underlying `RadixCowKvPool` of a radix-enabled `SharedKvArena` (nullptr when off).
RadixCowKvPool* shared_kv_arena_radix_pool_agx(strata::core::SharedKvArena& arena) noexcept;

}  // namespace strata::agx
