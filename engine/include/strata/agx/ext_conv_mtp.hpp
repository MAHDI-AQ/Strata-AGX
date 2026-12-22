// include/strata/agx/ext_conv_mtp.hpp - Lane C opaque extension structs and side-table registry.
//
// Strictly isolated from engine/include/strata/agx/ext_state.hpp so Lane C merges with zero
// conflicts against Lanes A/B/D. Phase 6 may optionally inline these fields into ext_state.hpp
// or retain this lock-guarded O(1) side-table as-is.
#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::agx::lane_c {

inline constexpr size_t kPrefixLenCacheSize = 64;
inline constexpr size_t kDefaultTier0MaxEntries = 64;

struct PrefixLenCacheEntry {
    uint64_t key_hash = 0;
    uint64_t arena_epoch = 0;
    int64_t shared_blocks = 0;
    bool valid = false;
};

struct Tier0StageAnchorState {
    uint64_t merkle_hk = 0;
    int64_t prefix_tokens = 0;
    std::vector<int32_t> phys_pages;
    std::vector<uint64_t> page_epochs;
    std::vector<uint8_t> gdn_snapshot;
    uint64_t lru_tick = 0;
};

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

/// Lane C extension state attached to a SharedKvArena instance.
struct SharedKvArenaLaneCExt {
    std::array<PrefixLenCacheEntry, kPrefixLenCacheSize> prefix_len_cache{};
    size_t prefix_len_cache_next = 0;
    uint64_t prefix_cache_epoch = 1;
    uint64_t prefix_len_cache_hits = 0;
    uint64_t prefix_len_cache_misses = 0;

    // Device plane tables for batched zeroing / PTX bulk D2D (owned by SharedKvArena lifetime).
    uint64_t* dev_plane_bases = nullptr;
    uint32_t* dev_plane_pbytes = nullptr;
    uint32_t n_active_planes = 0;

    // Bounded Tier-0 Merkle H_k anchor map (evicts LRU when exceeding tier0_max_entries).
    size_t tier0_max_entries = kDefaultTier0MaxEntries;
    uint64_t tier0_tick = 0;
    std::unordered_map<uint64_t, Tier0StageAnchorState> tier0_anchors;

    // Per-page monotonic epoch counters for lock-free/atomic Tier-0 validation.
    std::vector<uint64_t> page_epochs;
};

/// Lane C extension state attached to a SharedKvBinding instance.
struct SharedKvBindingLaneCExt {
    // Upper bound on logical pages proven safe for cross-slot shared-prefix dedup.
    int64_t cow_safe_prefix_pages = 0;
    // Bumped on every page-table change (including exclusive tail appends).
    uint64_t pt_epoch = 1;
    // Bumped ONLY on shared-prefix create/mutate/CoW-split/clone/truncate/evict (never on exclusive tail append).
    uint64_t prefix_epoch = 1;
};

/// Lane C extension state attached to an MtpDrafter instance.
/// Owns persistent host-bounce staging and dedicated non-blocking D2H stream/event (Xid 31 fix B-06)
/// as well as group-distributed / wide-chain metadata (B-10).
struct MtpLaneCExt {
    float* h_bounce_pin = nullptr;
    size_t h_bounce_pin_bytes = 0;
    void* bounce_d2h_stream = nullptr;   // cudaStream_t (cudaStreamNonBlocking) on bounce_d2h_dev
    void* bounce_d2h_ev = nullptr;       // cudaEvent_t (cudaEventDisableTiming) on bounce_d2h_dev
    int bounce_d2h_dev = -1;

    // Group-distributed 2-pool placement metadata.
    int pool_group_parity = 0;           // 0 = even groups (home_dev), 1 = odd groups (peer_dev)
    int peer_dev = -1;
    bool wide_chain_active = false;
    bool quad_chain_active = false;
    uint64_t async_memset_count = 0;
    uint64_t wait_event_post_capture_count = 0;
};

/// Singleflight state for BaseClone cold-base build deduplication (A-19).
struct BaseCloneFlight {
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    bool ok = false;
    std::string error;
    uint64_t result_serial = 0;
};

/// Immutable-base KV dedup descriptor reconciled with v0.2.37 STRATA_CKPT_COW.
struct BaseDedupRecord {
    uint64_t base_hash = 0;
    uint64_t serial = 0;
    size_t prefix_tokens = 0;
    bool ckpt_cow_shared = false;
    uint64_t hits = 0;
};

/// Lane C extension state attached to a ConversationCache instance.
struct ConvCacheLaneCExt {
    std::mutex mu;
    std::unordered_map<uint64_t, BaseDedupRecord> base_dedup;
    std::unordered_map<uint64_t, std::shared_ptr<BaseCloneFlight>> singleflight;
    std::unordered_map<uint64_t, uint64_t> merkle_serial_index;   // prefix H_k -> entry serial
    uint64_t merkle_hits = 0;
    uint64_t merkle_misses = 0;
    uint64_t dedup_bytes_saved = 0;
    uint64_t singleflight_coalesced = 0;
};

/// Lane C extension state attached to a SessionState instance.
struct SessionLaneCExt {
    int bounce_slot = 0;
    uint8_t gdn_host_cur_buf = 0;
    bool ccd0_affinity_applied = false;
};

/// Generic thread-safe side-table keyed by owner pointer (zero edits to upstream headers / ext_state.hpp).
template <class ExtT>
class SideTable {
public:
    std::shared_ptr<ExtT> get_or_create(const void* key) {
        std::lock_guard<std::mutex> lk(mu_);
        auto& slot = map_[key];
        if (!slot) slot = std::make_shared<ExtT>();
        return slot;
    }

    std::shared_ptr<ExtT> find(const void* key) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = map_.find(key);
        return it == map_.end() ? nullptr : it->second;
    }

    std::shared_ptr<ExtT> erase(const void* key) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = map_.find(key);
        if (it == map_.end()) return nullptr;
        auto out = std::move(it->second);
        map_.erase(it);
        return out;
    }

private:
    std::mutex mu_;
    std::unordered_map<const void*, std::shared_ptr<ExtT>> map_;
};

inline SideTable<SharedKvArenaLaneCExt>& shared_kv_arena_table() {
    static SideTable<SharedKvArenaLaneCExt> t;
    return t;
}

inline SideTable<SharedKvBindingLaneCExt>& shared_kv_binding_table() {
    static SideTable<SharedKvBindingLaneCExt> t;
    return t;
}

inline SideTable<MtpLaneCExt>& mtp_ext_table() {
    static SideTable<MtpLaneCExt> t;
    return t;
}

inline SideTable<ConvCacheLaneCExt>& conv_cache_ext_table() {
    static SideTable<ConvCacheLaneCExt> t;
    return t;
}

inline SideTable<SessionLaneCExt>& session_ext_table() {
    static SideTable<SessionLaneCExt> t;
    return t;
}

}  // namespace strata::agx::lane_c
