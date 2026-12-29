#pragma once
// include/strata/agx/hybrid_cow_coordinator.hpp - Crash-Safe Unified KV (Radix-COW) + GDN (COW Fork)
// Lifecycle Coordinator.
//
// Coordinates non-reversible Gated DeltaNet (GDN) recurrent state forking (`GdnCowForkPool`) with
// content-addressed paged QSA KV prefix sharing (`RadixCowKvPool`) under strict invariants:
//   1. `joint_attach_and_fork`: aligns Radix KV prefix attachment strictly to the GDN checkpoint boundary
//      (`max_align_tokens = min(n_tokens, gdn_checkpoint_tokens)`), executes O(1) GDN fork, and rolls
//      back KV mappings atomically on any failure (0 dangling KV or GDN refs).
//   2. `joint_prepare_write`: guarantees exclusive writable ownership of BOTH KV (+ `idx_pooled`) and
//      all GDN layers before any write or CUDA Graph capture (KL = 0.0, capture-safe fail-closed).
//   3. `joint_commit_prefix`: commits full KV pages with deferred duplicate free finalized strictly
//      after `dev_page_table` H2D upload completion.
//   4. `joint_release_slot` / `joint_unregister_slot`: crash-safe, leak-free teardown across both pools.
//
// Pure standard C++ header (no <cuda_runtime.h> dependency) so it compiles cleanly in both `strata_engine`
// and offline CPU unit tests.

#include "strata/agx/gdn_cow_fork.hpp"
#include "strata/agx/radix_cow_kv_pool.hpp"

#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::core {
struct SharedKvArena;
struct SharedKvBinding;
struct SharedKvPageCore;
}  // namespace strata::core

namespace strata::agx {

struct HybridForkResult {
    bool ok = false;
    bool used_radix_attach = false;
    bool used_explicit_share = false;
    int64_t aligned_tokens = 0;
    int64_t matched_kv_pages = 0;
    int64_t resurrected_kv_pages = 0;
    RadixHash128 deepest_hash{};
};

struct HybridWriteResult {
    bool ok = false;
    bool gdn_materialized = false;
    bool kv_mutated = false;
    int64_t kv_dirty_lo = 0;
    int64_t kv_dirty_hi = -1;
    int64_t kv_evicted_pages = 0;
    std::vector<RadixCowCopy> kv_cow_copies;
};

struct HybridCowStats {
    uint64_t joint_forks_ok = 0;
    uint64_t joint_forks_rolled_back = 0;
    uint64_t joint_prepare_writes_ok = 0;
    uint64_t joint_prepare_writes_blocked = 0;
    uint64_t joint_commits_ok = 0;
    uint64_t joint_releases = 0;
    uint64_t joint_unregisters = 0;
    uint64_t lora_invalidations = 0;
};

/// Descriptor binding one logical conversation slot across both GDN and paged KV pools.
struct HybridSlotBinding {
    int32_t slot_id = -1;
    // ---- GDN home registration ----
    float*   gdn_home_base = nullptr;
    int32_t  gdn_n_layers = 0;
    uint64_t gdn_layer_bytes = 0;
    int32_t  device = 0;
    bool     gdn_pinned_home = true;
    // ---- Paged KV binding (either runtime SharedKvBinding* OR raw CPU host_pt/max_pages) ----
    strata::core::SharedKvBinding* kv_binding = nullptr;
    int32_t* kv_host_pt = nullptr;
    int64_t  kv_max_pages = 0;
    int64_t* kv_active_pages_ptr = nullptr;  // optional external counter; internal used when null
};

/// Optional GPU/CPU callback bridge for standalone tests or custom KV memory simulators.
struct HybridCowCallbacks {
    std::function<bool(const std::vector<RadixCowCopy>& copies, void* stream, std::string& err)> apply_kv_cow;
    std::function<bool(int32_t slot_id, int64_t dirty_lo, int64_t dirty_hi, void* stream, std::string& err)> upload_kv_pt;
    std::function<bool(void* stream)> is_capturing;
};

/// Crash-safe coordinator unifying `GdnCowForkPool` and `RadixCowKvPool` + `SharedKvPageCore`.
class HybridCowCoordinator {
  public:
    /// Construct over a `GdnCowForkPool` + (`RadixCowKvPool`, `SharedKvPageCore`) pair.
    /// If `arena != nullptr`, runtime `SharedKvBinding` hooks (GPU batched CoW, H2D uploads, events) are used.
    HybridCowCoordinator(GdnCowForkPool* gdn_pool,
                         RadixCowKvPool* kv_radix,
                         strata::core::SharedKvPageCore* kv_core,
                         strata::core::SharedKvArena* kv_arena = nullptr,
                         HybridCowCallbacks callbacks = {});

    HybridCowCoordinator(const HybridCowCoordinator&) = delete;
    HybridCowCoordinator& operator=(const HybridCowCoordinator&) = delete;

    /// Register a slot across both GDN and KV state machines (transactional: rolls back on partial failure).
    bool register_slot(const HybridSlotBinding& desc, std::string& err);

    /// Jointly attach Radix KV prefix (strictly capped at `gdn_checkpoint_tokens`) and fork GDN O(1)
    /// from `src_slot -> dst_slot`. Atomically rolls back KV on ANY GDN fork or upload failure (0 dangling refs).
    bool joint_attach_and_fork(int32_t src_slot,
                               int32_t dst_slot,
                               const int32_t* tokens,
                               int64_t n_tokens,
                               int64_t gdn_checkpoint_tokens,
                               const RadixNamespace& ns,
                               void* stream,
                               HybridForkResult& out,
                               std::string& err);

    /// Guarantee exclusive writable ownership of BOTH GDN (all layers) and KV (+ `idx_pooled`) for
    /// `[pos0, pos0 + n_tokens)` before any write or CUDA Graph capture. Capture-safe fail-closed.
    bool joint_prepare_write(int32_t slot_id,
                             int64_t pos0,
                             int64_t n_tokens,
                             void* stream,
                             HybridWriteResult& out,
                             std::string& err);

    /// Commit full KV pages `[0 .. floor(n_tokens / page_tokens))` into the radix registry with deferred
    /// duplicate free finalized strictly after `dev_page_table` upload completes.
    bool joint_commit_prefix(int32_t slot_id,
                             const int32_t* tokens,
                             int64_t n_tokens,
                             const RadixNamespace& ns,
                             void* stream,
                             RadixCowCommitResult& out,
                             std::string& err);

    /// Crash-safe slot release (abort / eviction / idle drop): releases BOTH GDN and KV references cleanly.
    bool joint_release_slot(int32_t slot_id, void* stream);

    /// Crash-safe slot teardown before VRAM free: evacuates any GDN readers, releases all KV pages, removes slot.
    bool joint_unregister_slot(int32_t slot_id, void* stream);

    /// Invalidate all radix KV entries for `lora_epoch`.
    int64_t joint_invalidate_lora_epoch(uint64_t lora_epoch);

    /// Full cross-pool invariant audit (Radix KV conservation + LRU + hash bijection + GDN refcount sanity).
    bool verify_invariants(std::string* reason = nullptr) const;

    bool has_slot(int32_t slot_id) const noexcept;
    int64_t slot_active_kv_pages(int32_t slot_id) const noexcept;
    int64_t slot_aligned_tokens(int32_t slot_id) const noexcept;
    HybridCowStats stats() const noexcept;

  private:
    struct SlotRecord {
        int32_t slot_id = -1;
        strata::core::SharedKvBinding* kv_binding = nullptr;
        int32_t* kv_host_pt = nullptr;
        int64_t  kv_max_pages = 0;
        int64_t* kv_active_ext = nullptr;
        int64_t  kv_active_local = 0;
        int64_t  aligned_tokens = 0;
        uint64_t lora_epoch = 0;

        int32_t* host_pt() const noexcept;
        int64_t max_pages() const noexcept;
        int64_t& active_pages() noexcept;
        int64_t active_pages_const() const noexcept;
    };

    bool check_capturing(void* stream) const noexcept;
    void release_kv_locked(SlotRecord& sl);

    GdnCowForkPool* gdn_pool_ = nullptr;
    RadixCowKvPool* kv_radix_ = nullptr;
    strata::core::SharedKvPageCore* kv_core_ = nullptr;
    strata::core::SharedKvArena* kv_arena_ = nullptr;
    HybridCowCallbacks callbacks_{};

    mutable std::mutex mu_;
    std::unordered_map<int32_t, SlotRecord> slots_;
    HybridCowStats stats_{};
};

}  // namespace strata::agx
