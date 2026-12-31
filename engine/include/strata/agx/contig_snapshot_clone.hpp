#pragma once
// include/strata/agx/contig_snapshot_clone.hpp - Track N: 0.0%-Decode-Overhead Admission-Time
// Contiguous Snapshot Cloning (`STRATA_CONTIG_SNAPSHOT_CLONE=1`, default=0).
//
// Preserves 100% flat contiguous private slot buffers (`STRATA_SHARED_KV_POOL=0`, in-place Zero-Shadow
// 144 B/blk INT8 `idx_pooled`, `30L GDN`, `BADMIT run_multi`, `BUCKET_GRAPH`, `PIPED_CONCURRENT`)
// with ZERO touches to `verify.cpp` decode loop or `shared_kv_pool.cpp` -> literal 0.0% runtime
// decode overhead.
//
// Components:
//   1. Single-launch 1D `uint4` (16 B) multi-region 1-to-1 and 1-to-N multicast D2D kernel
//      (`contig_snapshot_clone_agx.cu`) using PTX `ld.global.ca.v4.u32` on immutable shared src
//      and `st.global.cs.v4.u32` (streaming/evict-first) on destinations to avoid L2 decode-weight
//      eviction on sm_89 (72 MiB L2) & sm_86 (6 MiB L2), plus exact byte-tail & unaligned handling
//      (0 B ptxas reg-spills STACK:0 LOCAL:0 on sm_86 & sm_89).
//   2. Per-stage immutable refcounted VRAM-bounded LRU snapshot pool (`contig_snapshot_clone_agx.cpp`)
//      keyed by `(hash128(ids[0..L)), L, lora_epoch, kv_format, kv_rot, zs_mode, stage_idx, device)`
//      with O(1) LoRA epoch invalidation, `cudaEventDisableTiming` async refcount release,
//      hard per-device free VRAM floor, and BAR1-P2P peer-source support.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::core {
struct ModelGeometry;
struct QsaState;
struct SessionState;
}  // namespace strata::core

namespace strata::agx {

inline constexpr int kContigMaxRegions      = 64;
inline constexpr int kContigMtpMaxRegions   = 8;
inline constexpr int kContigMaxFanout       = 24;
inline constexpr int kContigMulticastChunk  = 12;  // <= 12 dsts/wave keeps regs <= 38 & STACK:0 on sm_86/sm_89
inline constexpr size_t kContigRegionAlign  = 256;

/// Hard WDDM DXGI VRAM guard for `kv_mode==1` streamed-KV snapshot cloning (>1,275 MiB DXGI wall).
inline constexpr uint64_t kContigKvMode1MinFreeMib = 1350ULL;
inline constexpr uint64_t kContigKvMode1MaxPoolMib = 512ULL;

/// Pure CPU-testable `kv_mode==1` safety gate: unblocks streamed-KV snapshot cloning ONLY when
/// authoritative `st.host` & `KvStreamMap` are present AND `min_free_mib >= 1350` & `pool_mib <= 512`.
inline constexpr bool contig_kv_mode1_policy_ok_agx(uint64_t min_free_mib,
                                                    uint64_t pool_mib,
                                                    bool host_present,
                                                    bool map_valid) noexcept {
    return host_present && map_valid &&
           min_free_mib >= kContigKvMode1MinFreeMib &&
           pool_mib <= kContigKvMode1MaxPoolMib;
}

/// Pure CPU-testable parser for per-device park-ring VRAM floor (`default = 600 MiB` uniformly across GPUs 0..3).
uint64_t contig_parse_park_floor_mib_agx(const std::string& spec, int dev) noexcept;

/// Parse a comma-separated per-device MiB list (e.g. "2048,512,1536,1280" or "600,512,600,600").
/// If `spec` is empty or contains no valid entries, returns `fallback_mib`.
/// If `spec` has fewer entries than `dev + 1`, repeats its last entry.
uint64_t contig_parse_dev_mib_agx(const std::string& spec, int dev, uint64_t fallback_mib) noexcept;

/// Single contiguous device region descriptor for fused 1-to-1 or 1-to-N multicast cloning.
struct ContigCopyRegion {
    const void* src = nullptr;
    void*       dsts[kContigMaxFanout] = {};
    uint64_t    bytes = 0;
};

/// 128-bit collision-resistant snapshot identity key (O(1) LoRA epoch & format isolation).
struct ContigSnapshotKey {
    uint64_t prefix_hash_lo = 0;
    uint64_t prefix_hash_hi = 0;
    int64_t  prefix_len     = 0;
    uint64_t lora_epoch     = 0;
    uint64_t image_key_hash = 0;  // 0 for text / STRATA_CONTIG_SNAPSHOT_IMAGE_KEYS=0
    uint32_t kv_format      = 0;
    uint8_t  kv_rot         = 0;
    uint8_t  zs_mode        = 0;
    uint8_t  has_mtp_kv     = 0;
    uint8_t  kv_mode        = 0;  // 0=resident VRAM, 1=WDDM streamed KV with explicit st.host mirror
    uint32_t stage_idx      = 0;
    int32_t  device         = 0;

    bool operator==(const ContigSnapshotKey& o) const noexcept {
        return prefix_hash_lo == o.prefix_hash_lo &&
               prefix_hash_hi == o.prefix_hash_hi &&
               prefix_len == o.prefix_len &&
               lora_epoch == o.lora_epoch &&
               image_key_hash == o.image_key_hash &&
               kv_format == o.kv_format &&
               kv_rot == o.kv_rot &&
               zs_mode == o.zs_mode &&
               has_mtp_kv == o.has_mtp_kv &&
               kv_mode == o.kv_mode &&
               stage_idx == o.stage_idx &&
               device == o.device;
    }
};

struct ContigSnapshotKeyHash {
    size_t operator()(const ContigSnapshotKey& k) const noexcept {
        uint64_t h = k.prefix_hash_lo ^ (k.prefix_hash_hi * 0x9E3779B97F4A7C15ULL);
        h ^= static_cast<uint64_t>(k.prefix_len) * 0xBF58476D1CE4E5B9ULL;
        h ^= k.lora_epoch * 0x94D049BB133111EBULL;
        h ^= k.image_key_hash * 0xD6E8FEB86659FD93ULL;
        h ^= (static_cast<uint64_t>(k.kv_format) << 32) |
             (static_cast<uint64_t>(k.kv_rot) << 24) |
             (static_cast<uint64_t>(k.zs_mode) << 16) |
             static_cast<uint64_t>(k.stage_idx);
        h ^= static_cast<uint64_t>(k.has_mtp_kv) * 0x9E3779B185EBCA87ULL;
        h ^= static_cast<uint64_t>(k.kv_mode) * 0xC2B2AE3D27D4EB4FULL;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(k.device)) * 0x517CC1B727220A95ULL;
        h ^= h >> 33;
        h *= 0xFF51AFD7ED558CCDULL;
        h ^= h >> 33;
        return static_cast<size_t>(h);
    }
};

/// Expanded-span multimodal image descriptor for `STRATA_CONTIG_SNAPSHOT_IMAGE_KEYS=1`.
struct ContigImageSpan {
    int64_t  start           = 0;  ///< first `<|image_pad|>` token index in prompt
    int64_t  count           = 0;  ///< number of `<|image_pad|>` tokens in this image
    uint64_t image_digest    = 0;  ///< content digest (SHA/FNV of image payload)
    uint64_t preprocess_hash = 0;  ///< resize/pad/normalize preprocess options hash
    uint32_t encoder_rev     = 0;  ///< vision encoder revision/model epoch
};

/// Compute expanded-span image-aware prefix key hash for `[0, prefix_len)`.
/// Rejects mid-image-span partial matches (`span.start < prefix_len < span.start + span.count`)
/// by returning `false` (fail-closed). Returns `true` and sets `out_image_key_hash` (0 if no
/// images fall inside `[0, prefix_len)`).
bool contig_compute_image_prefix_key_agx(const std::vector<ContigImageSpan>& spans,
                                         int64_t prefix_len,
                                         uint64_t& out_image_key_hash) noexcept;

/// Compute deterministic 128-bit prefix hash over `ids[0..n)`.
void contig_prefix_hash128_i32(const int32_t* ids, int64_t n, uint64_t& lo, uint64_t& hi) noexcept;
void contig_prefix_hash128_i64(const int64_t* ids, int64_t n, uint64_t& lo, uint64_t& hi) noexcept;

/// Compute aligned total slab bytes & per-region offsets for a region byte-size array.
struct ContigSlabLayout {
    uint64_t total_bytes = 0;
    int      n_regions   = 0;
    uint64_t offsets[kContigMaxRegions] = {};
    uint64_t sizes[kContigMaxRegions]   = {};
};

bool contig_compute_slab_layout(const uint64_t* region_bytes, int n_regions, ContigSlabLayout& out) noexcept;

/// Pool telemetry counters (thread-safe snapshot).
struct ContigPoolStats {
    uint64_t used_bytes       = 0;
    uint64_t protected_bytes  = 0;
    uint64_t budget_bytes     = 0;
    uint64_t min_free_bytes   = 0;
    uint64_t entries          = 0;
    uint64_t protected_entries = 0;
    uint64_t hits             = 0;
    uint64_t misses           = 0;
    uint64_t inserts          = 0;
    uint64_t evictions        = 0;
    uint64_t slru_promotions  = 0;
    uint64_t slru_demotions   = 0;
    uint64_t vram_floor_skips = 0;
    uint64_t lora_invalidations = 0;
    uint64_t clone_ops        = 0;
    uint64_t clone_fanout_sum = 0;
};

/// Immutable read-only snapshot entry held in a per-stage VRAM pool (2-segment Protected 75% SLRU).
struct ContigSnapshotEntry {
    ContigSnapshotKey key{};
    void*             slab_ptr   = nullptr;
    ContigSlabLayout  layout{};
    int32_t           ple_prev[2] = {-1, -1};
    int32_t           mrope_delta = 0;      // preserved post-prompt mRoPE delta for image snapshots
    int               device     = 0;
    uint64_t          lru_tick   = 0;
    uint32_t          hit_count  = 0;
    uint32_t          refcount   = 0;
    bool              is_protected  = false;  // Protected SLRU segment (<= 75% of budget_bytes)
    bool              evict_pending = false;
    // Host-RAM KV mirror for `kv_mode==1` streamed KV (0 B GPU VRAM).
    std::vector<uint8_t> host_kv_blob;
    ContigSlabLayout     host_layout{};

    const void* region_ptr(int idx) const noexcept {
        if (slab_ptr == nullptr || idx < 0 || idx >= layout.n_regions || layout.sizes[idx] == 0) return nullptr;
        return static_cast<const uint8_t*>(slab_ptr) + layout.offsets[idx];
    }

    const void* host_region_ptr(int idx) const noexcept {
        if (host_kv_blob.empty() || idx < 0 || idx >= host_layout.n_regions || host_layout.sizes[idx] == 0) return nullptr;
        return host_kv_blob.data() + host_layout.offsets[idx];
    }
};

/// Injectable memory/event ops so CPU standalone unit tests can exercise every LRU, refcount,
/// LoRA-epoch, shared per-device allocation mutex, live park-ring accounting, and free-VRAM floor
/// invariant without a GPU.
struct ContigPoolOps {
    std::function<bool(int dev, size_t& free_b, size_t& total_b)> mem_info;
    std::function<void*(int dev, size_t bytes)>                   alloc_slab;
    std::function<void(int dev, void* ptr)>                       free_slab;
    std::function<void(int dev)>                                  trim_pool;
    std::function<void*(int dev, void* stream)>                   record_done_event;
    std::function<bool(int dev, void* ev)>                        query_done_event;
    std::function<void(int dev, void* ev)>                        destroy_event;
    std::function<std::mutex&(int dev)>                           dev_alloc_mutex;
    std::function<uint64_t(int dev)>                              park_live_bytes;
};

/// Thread-safe per-stage VRAM-bounded LRU pool of immutable read-only flat contiguous snapshots.
/// Enforces:
///   - ZERO in-place mutation of pooled slabs (parent immutability).
///   - Refcount pinned across async clone launches, released strictly on `cudaEventQuery == Ready`.
///   - Hard `min_free_bytes` floor checked BEFORE every new slab allocation.
///   - O(1) LoRA epoch invalidation.
class ContigSnapshotPool {
public:
    ContigSnapshotPool(uint64_t budget_bytes, uint64_t min_free_bytes, ContigPoolOps ops = {});
    ~ContigSnapshotPool();
    ContigSnapshotPool(const ContigSnapshotPool&) = delete;
    ContigSnapshotPool& operator=(const ContigSnapshotPool&) = delete;

    /// Configure budget & free VRAM floor (used in tests or runtime reconfiguration).
    void configure(uint64_t budget_bytes, uint64_t min_free_bytes) noexcept;

    /// Lookup & pin (`refcount++`) an immutable snapshot matching `key`. Returns nullptr on miss.
    ContigSnapshotEntry* acquire(const ContigSnapshotKey& key) noexcept;

    /// Allocate & insert an immutable slab (pinned with `refcount = 1` so caller can populate it
    /// and optionally fan it out before calling `release_async` / `release_sync`).
    /// Returns nullptr if VRAM floor or pool budget prevents allocation (fail-open, never OOMs).
    /// If `key` already exists, pins & returns the existing entry (`already_existed = true`).
    ContigSnapshotEntry* create_pinned(const ContigSnapshotKey& key,
                                       const ContigSlabLayout& layout,
                                       const int32_t ple_prev[2],
                                       bool& already_existed,
                                       int32_t mrope_delta = 0) noexcept;

    /// Unpin after synchronous operation (or failed populate: pass `discard_on_fail=true` to drop).
    void release_sync(ContigSnapshotEntry* entry, bool discard_on_fail = false) noexcept;

    /// Attach a completion event recorded on `stream` so `refcount` stays pinned until the GPU
    /// finishes reading `entry` (reclaimed non-blockingly on future `acquire`/`create_pinned`).
    void release_async(ContigSnapshotEntry* entry, void* stream) noexcept;

    /// Record clone telemetry (`clone_ops++`, `clone_fanout_sum += fanout`).
    void note_clone(int fanout) noexcept;

    /// Poll all inflight async completion events and release completed refcounts + deferred frees.
    void poll_completed() noexcept;

    /// O(1) amortized invalidation of all entries matching `stale_lora_epoch` (or != `active_epoch`).
    size_t invalidate_lora_epoch(uint64_t stale_lora_epoch) noexcept;
    size_t invalidate_except_lora_epoch(uint64_t active_lora_epoch) noexcept;

    /// Evict all unreferenced entries (respects Anti-Xid teardown when `skip_cuda_free=true`).
    void clear(bool skip_cuda_free = false) noexcept;

    ContigPoolStats stats() const noexcept;

private:
    struct InflightPin {
        ContigSnapshotEntry* entry = nullptr;
        int                  dev   = 0;
        void*                ev    = nullptr;
    };

    void poll_completed_locked() noexcept;
    void promote_to_protected_locked(ContigSnapshotEntry* e) noexcept;
    void enforce_protected_cap_locked() noexcept;
    bool evict_lru_one_locked(int dev) noexcept;
    void destroy_entry_locked(ContigSnapshotEntry* e, bool skip_cuda_free) noexcept;

    mutable std::mutex mu_;
    ContigPoolOps ops_;
    uint64_t budget_bytes_   = 512ULL << 20;
    uint64_t min_free_bytes_ = 1200ULL << 20;
    uint64_t used_bytes_     = 0;
    uint64_t protected_bytes_ = 0;
    uint64_t lru_clock_      = 0;
    uint64_t hits_           = 0;
    uint64_t misses_         = 0;
    uint64_t inserts_        = 0;
    uint64_t evictions_      = 0;
    uint64_t slru_promotions_ = 0;
    uint64_t slru_demotions_  = 0;
    uint64_t vram_floor_skips_ = 0;
    uint64_t lora_invalidations_ = 0;
    uint64_t clone_ops_      = 0;
    uint64_t clone_fanout_sum_ = 0;

    std::unordered_map<ContigSnapshotKey, std::unique_ptr<ContigSnapshotEntry>, ContigSnapshotKeyHash> map_;
    std::vector<std::unique_ptr<ContigSnapshotEntry>> orphaned_;
    std::vector<InflightPin> inflight_;
};

// =================================================================================================
// CUDA Kernel Entry Points (`engine/src/agx/cuda/contig_snapshot_clone_agx.cu`)
// =================================================================================================
namespace cuda {

/// Single-launch 1D `uint4` multi-region 1-to-N multicast D2D copy kernel.
///   - `regions[0..n_regions-1]`: each specifies immutable `src`, `dsts[0..fanout-1]`, and `bytes`.
///   - `fanout`: number of target destinations per region (`1..kContigMaxFanout`).
///   - `stream_st`: when true, uses PTX `ld.global.ca.v4.u32` + `st.global.cs.v4.u32` (evict-first)
///     so bulk clone writes do not evict L2-hot decode weights; when false, uses standard stores.
///   - Handles arbitrary odd-tail sizes (`idx_block_pos` 4 B, 1..15 B tails) and unaligned pointers.
///   - Strictly `0` spills (`STACK:0 LOCAL:0`) on BOTH `sm_86` and `sm_89`, `< 4 KB` kernel params.
bool contig_snapshot_multicast_copy_cuda(const ContigCopyRegion* regions,
                                         int n_regions,
                                         int fanout,
                                         bool stream_st,
                                         int device,
                                         void* stream) noexcept;

/// Release per-device kernel descriptor staging buffers (call explicitly in tests; never in static dtor).
void contig_snapshot_release_cuda_staging() noexcept;

}  // namespace cuda

// =================================================================================================
// High-Level Engine Integration Helpers (`engine/src/agx/core/contig_snapshot_clone_agx.cpp`)
// =================================================================================================

/// Global per-stage snapshot pool registry (`stage_idx` in `0..7`).
/// Pass the real owning CUDA `device >= 0` whenever known so non-identity stage->device layouts
/// bind the exact per-device budget (`STRATA_CONTIG_SNAPSHOT_POOL_MIB_BY_DEV`) and free floor
/// (`STRATA_CONTIG_SNAPSHOT_MIN_FREE_MIB_BY_DEV`) rather than `stage_idx`.
ContigSnapshotPool& contig_snapshot_stage_pool_agx(int stage_idx, int device = -1) noexcept;

/// Sibling per-device snapshot pool for MTP draft KV (`blk.40`, `<= 8` regions, capped <= 128 MiB).
/// Kept separate from main stage pools so single-GPU layouts (10 QSA layers = 62 regions)
/// never exceed `kContigMaxRegions` (64).
ContigSnapshotPool& contig_snapshot_mtp_pool_agx(int device) noexcept;

/// Reset global stage/MTP pool registries (CPU standalone unit tests only).
void contig_snapshot_reset_stage_pools_for_tests_agx() noexcept;

/// Canonical MTP snapshot cell count for shared prefix length `shared_len`:
/// strictly `[0 .. shared_len - 1)` so cell `shared_len - 1` (which pairs `R_{shared_len - 1}`
/// with leader's unique suffix token `ids[shared_len]`) is NEVER captured or broadcast to peers.
inline int64_t contig_mtp_prefix_cells_agx(int64_t shared_len) noexcept {
    return (shared_len > 1) ? (shared_len - 1) : 0;
}

/// Effective per-device main snapshot pool budget in bytes, reading opt-in
/// `STRATA_CONTIG_SNAPSHOT_POOL_MIB_BY_DEV` (e.g. "2048,512,1536,1280") with fallback to
/// scalar `STRATA_CONTIG_SNAPSHOT_POOL_MIB` (default 512 MiB).
uint64_t contig_snapshot_pool_budget_bytes_for_dev_agx(int device) noexcept;

/// Bounded MTP sibling pool budget in bytes for `device` (strictly capped <= 128 MiB; 0 when
/// the device's main pool budget is 0).
uint64_t contig_snapshot_mtp_pool_budget_bytes_agx(int device = 0) noexcept;

/// Effective per-device free VRAM floor in bytes, reading opt-in
/// `STRATA_CONTIG_SNAPSHOT_MIN_FREE_MIB_BY_DEV` (fallback: scalar `STRATA_CONTIG_SNAPSHOT_MIN_FREE_MIB`)
/// and harmonizing with `STRATA_PARK_PER_DEVICE_RING` per-device floors.
uint64_t contig_snapshot_effective_min_free_bytes_agx(int device) noexcept;

// =================================================================================================
// Natural-Boundary Host Prefix Trie & Hierarchical Prefix Clustering (CPU-Testable, Zero GPU Deps)
// =================================================================================================

struct ContigPrefixMatch {
    int64_t  prefix_len     = 0;
    uint64_t prefix_hash_lo = 0;
    uint64_t prefix_hash_hi = 0;
};

/// Thread-safe compressed radix host Prefix Trie tracking ONLY natural snapshot boundaries
/// (cluster `shared_L` + prompt-end boundaries; ZERO power-of-2 checkpoints).
/// Returns matching ancestor boundaries strictly longest-first so staggered solo arrivals and
/// multi-level swarm hierarchies restore the longest cached prefix in O(depth) host time.
class ContigPrefixTrie {
public:
    explicit ContigPrefixTrie(size_t max_entries = 128) noexcept;
    ~ContigPrefixTrie() = default;
    ContigPrefixTrie(const ContigPrefixTrie&) = delete;
    ContigPrefixTrie& operator=(const ContigPrefixTrie&) = delete;

    void insert_i64(const int64_t* ids, int64_t prefix_len, uint64_t lora_epoch,
                    uint64_t image_key_hash = 0) noexcept;
    void insert_i32(const int32_t* ids, int64_t prefix_len, uint64_t lora_epoch,
                    uint64_t image_key_hash = 0) noexcept;

    /// Return all registered natural-boundary matches with `prefix_len <= max_prefix_len`,
    /// ordered strictly longest-first (`matches[0]` is longest).
    std::vector<ContigPrefixMatch> find_matches_descending_i64(const int64_t* ids,
                                                               int64_t max_prefix_len,
                                                               uint64_t lora_epoch,
                                                               uint64_t image_key_hash = 0) const noexcept;
    std::vector<ContigPrefixMatch> find_matches_descending_i32(const int32_t* ids,
                                                               int64_t max_prefix_len,
                                                               uint64_t lora_epoch,
                                                               uint64_t image_key_hash = 0) const noexcept;

    /// Prune a stale natural boundary (e.g. evicted from VRAM pool) by `(prefix_len, hash128)`.
    bool erase_by_hash(int64_t prefix_len, uint64_t hash_lo, uint64_t hash_hi,
                       uint64_t lora_epoch, uint64_t image_key_hash = 0) noexcept;

    size_t invalidate_except_lora_epoch(uint64_t active_lora_epoch) noexcept;
    void clear() noexcept;
    size_t size() const noexcept;

private:
    struct TermKey {
        uint64_t lora_epoch     = 0;
        uint64_t image_key_hash = 0;
        bool operator==(const TermKey& o) const noexcept {
            return lora_epoch == o.lora_epoch && image_key_hash == o.image_key_hash;
        }
    };
    struct TermMeta {
        TermKey  tk{};
        int64_t  prefix_len = 0;
        uint64_t hash_lo    = 0;
        uint64_t hash_hi    = 0;
        uint64_t lru_tick   = 0;
    };
    struct Node {
        std::vector<int32_t> edge;
        std::vector<TermMeta> terms;
        std::unordered_map<int32_t, std::unique_ptr<Node>> children;
    };

    void insert_vec_locked(const std::vector<int32_t>& seq, uint64_t lora_epoch,
                           uint64_t image_key_hash) noexcept;
    void evict_oldest_locked() noexcept;
    bool prune_empty_locked(Node* n) noexcept;

    mutable std::mutex mu_;
    std::unique_ptr<Node> root_;
    size_t max_entries_ = 128;
    size_t n_entries_   = 0;
    uint64_t lru_clock_ = 0;
};

/// Global process-wide natural-boundary host Prefix Trie singleton.
ContigPrefixTrie& contig_prefix_trie_agx() noexcept;

/// Cluster of >= 2 requests sharing an aligned prefix strictly longer than their current `base_pfx`.
struct ContigPrefixCluster {
    std::vector<int> member_indices;
    int64_t          base_pfx   = 0;
    int64_t          shared_len = 0;
};

/// Vision-aware cluster of >= 2 requests sharing BOTH an aligned token prefix strictly longer than
/// `base_pfx` AND an identical non-zero expanded-span `image_key_hash` over `[0..shared_len)`.
struct ContigVisionPrefixCluster {
    std::vector<int> member_indices;
    int64_t          base_pfx       = 0;
    int64_t          shared_len     = 0;
    uint64_t         image_key_hash = 0;
};

/// Bucket `count` sequences by `(base_pfxs[i], hash128(seqs[i][base_pfx .. base_pfx + min_delta)))`
/// and compute exact `idx_block`-aligned `shared_len` per bucket of size >= 2 (isolating stray
/// probes and enabling multi-level hierarchical prefix trees).
std::vector<ContigPrefixCluster> contig_cluster_prefixes_agx(const int64_t* const* seqs,
                                                             const int64_t* lens,
                                                             const int64_t* base_pfxs,
                                                             int count,
                                                             int64_t idx_block,
                                                             int64_t min_prefix) noexcept;

/// Image-keyed prefix clustering for vision cohorts (`STRATA_BADMIT_VISION_SNAPSHOT_CLONE=1` +
/// `STRATA_CONTIG_SNAPSHOT_IMAGE_KEYS=1`). Requires non-empty expanded image spans and
/// `delta_clean[i] != 0` (`mrope_decoupled_compute_delta_agx == true`) for every member, buckets
/// strictly by `(base_pfx, req_total, token_hash128, image_key_hash)`, clamps before any mid-image
/// cut or diverging image span, and guarantees identical non-zero `image_key_hash` across all
/// returned cluster members (zero cross-image foreign leak even for identical-resolution frames).
std::vector<ContigVisionPrefixCluster> contig_cluster_vision_prefixes_agx(
    const int64_t* const* seqs,
    const int64_t* lens,
    const int64_t* base_pfxs,
    const std::vector<ContigImageSpan>* const* spans,
    const uint8_t* delta_clean,
    int count,
    int64_t idx_block,
    int64_t min_prefix) noexcept;

/// Choose the best cluster leader offset in `member_indices` (preferring a slot whose `slot_mtp`
/// resides on `last_dev_pfx` for zero-copy MTP residual prefill under `STRATA_GROUP_DIST_MTP=3`).
int contig_pick_cluster_leader_index_agx(const int* member_mtp_devs,
                                         int count,
                                         int last_dev_pfx) noexcept;

/// Cross-GPU BAR1-P2P MTP copy (`1x cudaMemcpyPeerAsync` per region over `[0..prefix_len-1)`) from
/// `src` on `src_dev` into `dst_rep` on `dst_dev`, then local pool capture + multicast to
/// `dst_peers_rest[0..n_rest-1]` on `dst_dev` (zero cross-device kernel dereference -> zero Xid 31).
bool contig_snapshot_p2p_copy_mtp_to_peer_agx(int src_dev,
                                              const strata::core::QsaState& src,
                                              int dst_dev,
                                              strata::core::QsaState& dst_rep,
                                              strata::core::QsaState* const* dst_peers_rest,
                                              int n_rest,
                                              const int64_t* ids,
                                              int64_t prefix_len,
                                              uint64_t lora_epoch,
                                              const strata::core::ModelGeometry& draft_g,
                                              void* dst_stream,
                                              std::string& err) noexcept;

/// Restore MTP KV on `dst_dev` from an immutable pooled MTP snapshot resident on `src_dev` via
/// `1x cudaMemcpyPeerAsync` per region into `dsts[0]`, followed by local capture + multicast into
/// `dsts[1..n_dst-1]` on `dst_dev`.
bool contig_snapshot_try_restore_mtp_from_peer_pool_agx(int src_dev,
                                                        int dst_dev,
                                                        const int64_t* ids,
                                                        int64_t prefix_len,
                                                        uint64_t lora_epoch,
                                                        strata::core::QsaState* const* dsts,
                                                        int n_dst,
                                                        const strata::core::ModelGeometry& draft_g,
                                                        void* dst_stream,
                                                        std::string& err) noexcept;

/// Flat contiguous region descriptor for a single MTP draft `QsaState` (`include_index=false`).
struct ContigMtpLayoutInfo {
    uint32_t kv_format = 0;
    uint8_t  kv_rot    = 0;
    int      n_regions = 0;
    void*    ptrs[kContigMtpMaxRegions]  = {};
    uint64_t bytes[kContigMtpMaxRegions] = {};
};

/// Extract flat contiguous KV regions of an MTP draft `QsaState` (`include_index=false`) for `upto`.
bool contig_extract_mtp_qsa_regions_agx(const strata::core::QsaState& st,
                                        const strata::core::ModelGeometry& draft_g,
                                        int64_t upto,
                                        ContigMtpLayoutInfo& out,
                                        std::string& err) noexcept;

/// Restore & multicast-clone MTP draft KV snapshot from the sibling per-device MTP pool.
bool contig_snapshot_try_restore_multicast_mtp_agx(int device,
                                                   const int64_t* ids,
                                                   int64_t prefix_len,
                                                   uint64_t lora_epoch,
                                                   strata::core::QsaState* const* dsts,
                                                   int n_dst,
                                                   const strata::core::ModelGeometry& draft_g,
                                                   void* stream,
                                                   std::string& err) noexcept;

/// Capture an immutable MTP draft KV snapshot of `src` and multicast-clone into `peers[0..n_peers-1]`.
bool contig_snapshot_capture_and_multicast_mtp_agx(int device,
                                                   const int64_t* ids,
                                                   int64_t prefix_len,
                                                   uint64_t lora_epoch,
                                                   const strata::core::QsaState& src,
                                                   strata::core::QsaState* const* peers,
                                                   int n_peers,
                                                   const strata::core::ModelGeometry& draft_g,
                                                   void* stream,
                                                   std::string& err) noexcept;

/// Metadata describing a flat contiguous private session layout for snapshot keying.
/// Supports both `kv_mode==0` (resident VRAM) and `kv_mode==1` (WDDM streamed KV with explicit
/// `st.host` mirror sync + `kv_stream_reset`, gated on `min_free_mib >= 1350 && pool_mib <= 512`).
struct ContigSessionLayoutInfo {
    uint32_t kv_format = 0;
    uint8_t  kv_rot    = 0;
    uint8_t  zs_mode   = 0;
    uint8_t  kv_mode   = 0;
    int      n_regions = 0;
    void*    ptrs[kContigMaxRegions]  = {};
    uint64_t bytes[kContigMaxRegions] = {};
    // Authoritative `st.host` mirror regions populated ONLY when `kv_mode == 1`.
    int      n_host_regions = 0;
    void*    host_cpu_ptrs[kContigMaxRegions] = {};
    void*    host_dev_ptrs[kContigMaxRegions] = {};
    uint64_t host_bytes[kContigMaxRegions]    = {};
};

/// Extract all flat contiguous device regions of a private `SessionState` for prefix length `upto`.
/// Returns false (fail-closed) if the session uses `shared_kv`, `idx_pooled_shared`, `kv_mode != 0`,
/// `gdn_defer`, `gdn_cow_fork`, `ReplaySSM/State16`, `E12` shadow, or non-contiguous layout.
bool contig_extract_session_regions_agx(const strata::core::SessionState& ss,
                                        const strata::core::ModelGeometry& g,
                                        int64_t upto,
                                        ContigSessionLayoutInfo& out,
                                        std::string& err) noexcept;

/// Single-launch 1-to-1 flat contiguous clone between two same-stage `SessionState` objects
/// (`direct_slot_copy` & `copy_slot_to_slot` fast path). Returns true when handled; false falls
/// back cleanly to stock copy path (`err` empty on decline, non-empty on hard CUDA error).
bool contig_snapshot_try_clone_session_agx(const strata::core::SessionState& from,
                                           strata::core::SessionState& to,
                                           const strata::core::ModelGeometry& g,
                                           int64_t upto,
                                           const int32_t* ids,
                                           int64_t ids_len,
                                           int device,
                                           void* stream,
                                           std::string& err) noexcept;

/// Single-launch 1-to-N multicast flat contiguous clone from one `src` `SessionState` (or BAR1-P2P
/// peer session) into `n_dst` same-stage target `SessionState*` pointers (`1..kContigMaxFanout`).
bool contig_snapshot_multicast_from_session_agx(const strata::core::SessionState& src,
                                                int src_device,
                                                strata::core::SessionState* const* dsts,
                                                int n_dst,
                                                int dst_device,
                                                const strata::core::ModelGeometry& g,
                                                int64_t upto,
                                                const int32_t ple_prev[2],
                                                void* stream,
                                                std::string& err) noexcept;

/// Try immutable snapshot HIT in stage `stage_idx`'s pool for
/// `(ids[0..prefix_len), lora_epoch, image_key_hash)` and multicast-clone directly into
/// `dsts[0..n_dst-1]` in ONE kernel launch.
/// Returns true on HIT + successful async clone launch; false on MISS (or ineligible layout).
bool contig_snapshot_try_restore_multicast_agx(int stage_idx,
                                               int device,
                                               const int64_t* ids,
                                               int64_t prefix_len,
                                               uint64_t lora_epoch,
                                               strata::core::SessionState* const* dsts,
                                               int n_dst,
                                               const strata::core::ModelGeometry& g,
                                               void* stream,
                                               std::string& err,
                                               uint64_t image_key_hash = 0,
                                               int32_t* out_mrope_delta = nullptr) noexcept;

/// Build expanded `ContigImageSpan` descriptors from prompt token IDs, image key starts/hashes,
/// and 3D `mrope_host` `(t, h, w)` coordinates (hashing exact per-image preprocess geometry).
/// Returns false fail-closed on malformed/out-of-bounds spans.
bool contig_build_image_spans_agx(const int64_t* ids,
                                  int64_t n,
                                  int64_t image_pad_id,
                                  const int64_t* img_starts,
                                  const uint64_t* img_hashes,
                                  size_t n_imgs,
                                  const int32_t* mrope_host,
                                  int64_t mrope_cells,
                                  uint32_t encoder_rev,
                                  std::vector<ContigImageSpan>& out_spans) noexcept;

/// Overload accepting `int32_t*` token IDs (used by `generate.cpp` cold `BGEN` restore hook).
bool contig_snapshot_try_restore_single_i32_agx(int stage_idx,
                                                int device,
                                                const int32_t* ids,
                                                int64_t prefix_len,
                                                uint64_t lora_epoch,
                                                strata::core::SessionState& dst,
                                                const strata::core::ModelGeometry& g,
                                                void* stream,
                                                std::string& err,
                                                uint64_t image_key_hash = 0,
                                                int32_t* out_mrope_delta = nullptr) noexcept;

/// Capture an immutable snapshot of `src` at prefix `ids[0..prefix_len)` into stage `stage_idx`'s
/// VRAM-bounded LRU pool (respecting configured free VRAM floor), and optionally fan out to
/// `peers[0..n_peers-1]` in ONE multicast launch directly from the immutable snapshot (or directly
/// from `src` if VRAM floor declined pool insertion).
bool contig_snapshot_capture_and_multicast_agx(int stage_idx,
                                               int device,
                                               const int64_t* ids,
                                               int64_t prefix_len,
                                               uint64_t lora_epoch,
                                               const strata::core::SessionState& src,
                                               strata::core::SessionState* const* peers,
                                               int n_peers,
                                               const strata::core::ModelGeometry& g,
                                               void* stream,
                                               std::string& err,
                                               uint64_t image_key_hash = 0,
                                               int32_t mrope_delta = 0) noexcept;

/// Compute longest shared aligned prefix across `K >= 2` token sequences (`>= min_prefix`,
/// aligned down to `idx_block`, strictly `< min_len - 1`). Returns 0 if below `min_prefix`.
int64_t contig_find_shared_prefix_len_agx(const int64_t* const* seqs,
                                          const int64_t* lens,
                                          int count,
                                          int64_t idx_block,
                                          int64_t min_prefix) noexcept;

/// Synchronize a `cudaStream_t` (passed as opaque `void*`) on `device` without pulling CUDA headers into `core_hooks.hpp`.
bool contig_snapshot_sync_stream_agx(int device, void* stream) noexcept;

}  // namespace strata::agx
