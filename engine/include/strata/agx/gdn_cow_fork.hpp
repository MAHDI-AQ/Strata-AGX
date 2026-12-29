#pragma once
// include/strata/agx/gdn_cow_fork.hpp - < 0.2 ms GPU Copy-on-Write (COW) GDN Recurrent State Forking.
//
// Opt-in Strata-AGX sidecar (STRATA_GDN_COW_FORK=1, default=0) that eliminates multi-second re-prefill
// and PCIe host-bouncing when a coordinator spawns 10-35+ subagents sharing a common prefix across all
// Gated DeltaNet (GDN) recurrent [H_v, 128, 128] + conv_hist [conv_channels, d_conv - 1] states:
//
//   1. Refcounted GPU-resident handle table: `(slot_id, layer) -> refcounted physical block`.
//   2. O(1) instant fork (`fork_session(src_slot, dst_slot)`): pointer + refcount bump only (< 0.01 ms,
//      0 bytes copied, 0 GPU launches), with automatic ReplaySSM ring flush on `src` and invalidation on `dst`.
//   3. Copy-on-Write materialization (`ensure_writable(slot, layer, stream)` / `ensure_all_writable(slot, stream)`):
//      - `refcount == 1` (and resident in fixed home buffer for pinned sessions): 0 copies, O(1) fast path.
//      - `refcount > 1` (or foreign shared block): single-launch 128-bit (`uint4`) vectorized batched D2D clone
//        (`gdn_cow_clone_all_layers_agx_kernel`, <= 0.15 ms across all 30 layers at 800+ GB/s VRAM bandwidth),
//        strictly outside CUDA Graph capture so captured graphs retain fixed device pointers and determinism.
//      - Parent-mutation snapshot promotion: when a shared parent mutates with >= 2 live children, clones
//        ONCE to a pooled GPU snapshot block and rebinds all children in O(N) CPU time.
//   4. Clean `detach_for_overwrite()` (0-copy detach for forked child on `session_zero`; protects children
//      on parent `session_zero`), `release_slot()` refcount decrement, `unregister_slot()` safe evacuation,
//      and ReplaySSM ring invalidation.
//
// Pure standard C++ header (no <cuda_runtime.h> dependency) so upstream files and offline CPU unit tests
// compile cleanly across every backend (CUDA, HIP, Metal, SYCL, CPU-only).

#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::core {
struct ModelGeometry;
struct SessionState;
}  // namespace strata::core

namespace strata::agx {

inline constexpr int32_t kGdnCowMaxBatchLayers = 64;
inline constexpr uint64_t kGdnCowAlignBytes = 16ull;
inline constexpr uint64_t kGdnCowDefaultSnapshotCapBytes = 64ull << 20;    // 64 MiB default snapshot pool cap
inline constexpr uint64_t kGdnCowMinFreeVramHeadroomBytes = 700ull << 20;  // 700 MiB free-VRAM headroom guard

/// Single-launch batched D2D clone descriptor passed via __grid_constant__ (0 stack spills on sm_86/sm_89).
struct GdnCowCloneBatch {
    const void* src[kGdnCowMaxBatchLayers] = {};
    void*       dst[kGdnCowMaxBatchLayers] = {};
    uint64_t    bytes[kGdnCowMaxBatchLayers] = {};
    int32_t     n = 0;
};

static_assert(sizeof(GdnCowCloneBatch) <= 2048,
              "GdnCowCloneBatch must stay well within sm_86/sm_89 4 KiB kernel parameter budget");

namespace cuda {

/// Vectorized 128-bit (uint4) single-launch batched D2D clone across up to 64 GDN layers.
/// Zero register spills (STACK=0, LOCAL=0) on sm_86 and sm_89.
bool gdn_cow_clone_all_layers(const GdnCowCloneBatch& batch, void* stream) noexcept;

/// Safe query for whether `stream` is actively capturing a CUDA Graph (false when not capturing / no GPU).
bool gdn_cow_stream_is_capturing(void* stream) noexcept;

}  // namespace cuda

/// Physical GPU (or test-injected host) memory block storing one GDN layer's recurrent + conv_hist state.
struct GdnCowPhysicalBlock {
    void*    ptr = nullptr;            ///< 16-byte aligned buffer pointer.
    uint32_t refcount = 0;             ///< Number of `(slot_id, layer)` handles currently referencing this block.
    int32_t  home_slot = -1;           ///< Owning slot_id if backed by fixed SessionState::gdn_state, else -1.
    int32_t  home_layer = -1;          ///< Owning local layer index if home_slot >= 0, else -1.
    int32_t  device = 0;               ///< GPU ordinal.
    uint64_t bytes = 0;                ///< Byte size of this layer slice (recurrent + conv_hist).
    uint64_t generation = 0;           ///< Monotonic generation counter bumped on every write/clone.
    bool     owned_vram = false;       ///< True if allocated by pool backend (freed on clear/shutdown).
    void*    last_write_stream = nullptr;
    void*    ready_event = nullptr;    ///< Optional CUDA event for cross-stream GPU-side ordering (no host sync).
    bool     has_pending_write = false;
};

/// Operational telemetry counters for unit tests, audits, and diagnostics.
struct GdnCowStats {
    uint64_t forks_total = 0;
    uint64_t fast_writable_hits = 0;
    uint64_t cow_materializations = 0;
    uint64_t cow_batched_launches = 0;
    uint64_t cow_layers_cloned = 0;
    uint64_t cow_bytes_cloned = 0;
    uint64_t parent_promotions = 0;
    uint64_t direct_evacuations = 0;
    uint64_t detach_zero_copies = 0;
    uint64_t capture_blocked = 0;
    uint64_t replay_ssm_flushes = 0;
    uint64_t replay_ssm_invalidations = 0;
    uint64_t snapshot_blocks_alloc = 0;
    uint64_t snapshot_blocks_reused = 0;
    uint64_t snapshot_blocks_freed = 0;
    uint64_t slot_releases = 0;
    uint64_t slot_unregisters = 0;
};

/// Injectable execution/memory backend so the exact production GdnCowForkPool state machine runs on
/// real CUDA GPUs AND in 100% offline CPU unit tests without GPU hardware.
struct GdnCowBackend {
    std::function<void*(int32_t device, uint64_t bytes)> alloc_block;
    std::function<void(int32_t device, void* ptr)> free_block;
    std::function<bool(int32_t device, const GdnCowCloneBatch& batch, void* stream)> clone_batch;
    std::function<bool(void* stream)> is_capturing;
    std::function<void*(int32_t device)> create_event;
    std::function<void(int32_t device, void* ev)> destroy_event;
    std::function<bool(int32_t device, void* ev, void* stream)> record_event;
    std::function<bool(int32_t device, void* ev, void* stream)> wait_event;
    std::function<bool(int32_t device, void* stream)> sync_stream;
    std::function<void(float* home_base, void* stream)> flush_replay_ssm;
    std::function<void(float* home_base, void* stream)> invalidate_replay_ssm;
    std::function<void(float* home_base)> release_replay_ssm;
};

/// Build the default CUDA backend (uses gdn_cow_clone_all_layers_agx_kernel, cudaMalloc, ReplaySSM hooks).
/// Under STRATA_GDN_COW_CPU_STANDALONE, returns a safe host-memory fallback backend.
GdnCowBackend make_default_gdn_cow_backend();

/// Thread-safe refcounted GPU Copy-on-Write GDN recurrent state pool.
class GdnCowForkPool {
  public:
    explicit GdnCowForkPool(GdnCowBackend backend = make_default_gdn_cow_backend(),
                            uint64_t snapshot_cap_bytes = kGdnCowDefaultSnapshotCapBytes);
    ~GdnCowForkPool();

    GdnCowForkPool(const GdnCowForkPool&) = delete;
    GdnCowForkPool& operator=(const GdnCowForkPool&) = delete;

    /// Process-wide singleton used by Strata-AGX runtime hooks when STRATA_GDN_COW_FORK=1.
    static GdnCowForkPool& instance();

    /// Update snapshot VRAM pool budget (bytes). Does not evict in-use blocks.
    void set_snapshot_cap_bytes(uint64_t cap_bytes) noexcept;
    uint64_t snapshot_cap_bytes() const noexcept;

    /// Register a slot backed by a fixed contiguous home buffer `home_base` (`n_layers * layer_bytes`).
    /// When `pinned_home == true` (Strata SessionState mode), writable materializations ALWAYS land in
    /// `home_base` so captured CUDA Graphs see immutable device pointers.
    /// Idempotent if already registered with matching geometry and base pointer.
    bool register_slot(int32_t slot_id, float* home_base, int32_t n_layers, uint64_t layer_bytes,
                       int32_t device = 0, bool pinned_home = true) noexcept;

    /// Register a dynamic pool-managed slot (`pinned_home == false`) allocating `n_layers` physical blocks.
    bool register_pool_slot(int32_t slot_id, int32_t n_layers, uint64_t layer_bytes,
                            int32_t device = 0) noexcept;

    /// O(1) instant fork (`< 0.01 ms`): rebinds every layer of `dst_slot` to `src_slot`'s physical blocks
    /// with refcount increments only (0 GPU bytes copied). Flushes `src_slot`'s ReplaySSM ring if active,
    /// and invalidates `dst_slot`'s ReplaySSM ring. Refuses cleanly while `stream` is capturing.
    bool fork_session(int32_t src_slot, int32_t dst_slot, void* stream = nullptr) noexcept;

    /// Ensure `(slot_id, layer)` has exclusive write ownership (`refcount == 1`, and resident in `home_base`
    /// if `pinned_home`). Zero-copy fast path when already exclusive; single-layer COW clone or parent
    /// snapshot promotion otherwise. Fails closed if a COW clone is needed during active CUDA Graph capture.
    bool ensure_writable(int32_t slot_id, int32_t layer, void* stream = nullptr) noexcept;

    /// Ensure ALL layers `[0, n_layers)` of `slot_id` have exclusive write ownership in ONE single-launch
    /// vectorized `uint4` batched D2D kernel (`gdn_cow_clone_all_layers_agx_kernel`, <= 0.15 ms for 30L).
    /// Zero-copy O(1) fast path if every layer is already exclusive & resident in home.
    /// Fails closed if any COW copy is needed during active CUDA Graph capture.
    bool ensure_all_writable(int32_t slot_id, void* stream = nullptr) noexcept;

    /// Prepare `slot_id` for a full overwrite (e.g., `session_zero`):
    /// - If `slot_id` currently references a foreign shared block, detaches in O(1) with 0 bytes copied!
    /// - If `slot_id`'s own home block is still referenced by children, promotes/evacuates children FIRST
    ///   so overwriting `slot_id` never corrupts children.
    /// Invalidates `slot_id`'s ReplaySSM ring.
    bool detach_for_overwrite(int32_t slot_id, void* stream = nullptr) noexcept;

    /// Release logical COW references held by `slot_id` on abort / eviction / completion:
    /// decrements refcounts, returns 0-ref snapshot blocks to free pool, invalidates ReplaySSM ring,
    /// and rebinds to own free home blocks if available.
    bool release_slot(int32_t slot_id, void* stream = nullptr) noexcept;

    /// Unregister `slot_id` before its home VRAM is freed (`session_release`):
    /// evacuates any remaining slots still referencing `slot_id`'s home blocks (syncing the stream so
    /// no in-flight kernel reads freed VRAM), decrements `slot_id`'s refs, releases ReplaySSM ring.
    bool unregister_slot(int32_t slot_id, void* stream = nullptr) noexcept;

    /// Free all currently unused snapshot blocks held in the free list. Returns number of blocks freed.
    size_t trim_free_snapshots() noexcept;

    /// Clear all slots and free all pool-owned snapshot blocks & events.
    void clear() noexcept;

    // ---- Read-only inspection & verification queries ----
    bool has_slot(int32_t slot_id) const noexcept;
    void* resolve_layer_ptr(int32_t slot_id, int32_t layer) const noexcept;
    uint32_t block_id_of(int32_t slot_id, int32_t layer) const noexcept;
    uint32_t refcount_of(int32_t slot_id, int32_t layer) const noexcept;
    bool is_shared(int32_t slot_id, int32_t layer) const noexcept;
    bool is_any_layer_shared(int32_t slot_id) const noexcept;
    size_t live_snapshot_blocks() const noexcept;
    size_t free_snapshot_blocks() const noexcept;
    uint64_t allocated_snapshot_bytes() const noexcept;
    uint64_t total_live_refcounts() const noexcept;
    GdnCowStats stats() const noexcept;

  private:
    struct SlotEntry {
        int32_t  slot_id = -1;
        float*   home_base = nullptr;
        int32_t  device = 0;
        int32_t  n_layers = 0;
        uint64_t layer_bytes = 0;
        bool     pinned_home = false;
        std::vector<uint32_t> layer_blocks;
        std::vector<uint32_t> home_blocks;
    };

    struct CopyOp {
        uint32_t src_bid = 0;
        uint32_t dst_bid = 0;
        uint64_t bytes = 0;
    };

    struct RebindOp {
        int32_t  slot_id = -1;
        int32_t  layer = 0;
        uint32_t old_bid = 0;
        uint32_t new_bid = 0;
    };

    static uint64_t free_pool_key(int32_t device, uint64_t bytes) noexcept;
    uint32_t acquire_snapshot_block_locked(int32_t device, uint64_t bytes) noexcept;
    void release_block_ref_locked(uint32_t bid) noexcept;
    void return_snapshot_block_locked(uint32_t bid) noexcept;
    bool execute_copy_stage_locked(int32_t device, const std::vector<CopyOp>& ops, void* stream) noexcept;
    bool plan_evacuate_block_locked(uint32_t target_bid, int32_t skip_slot, int32_t layer,
                                    int32_t device, uint64_t layer_bytes,
                                    std::vector<CopyOp>& copies, std::vector<RebindOp>& rebinds,
                                    std::vector<uint32_t>& acquired_snaps,
                                    std::vector<float*>& replay_invalidate,
                                    uint64_t& promotions_out, uint64_t& direct_evacs_out) noexcept;
    bool materialize_layers_locked(SlotEntry& slot, int32_t layer_begin, int32_t layer_end,
                                   bool detach_only, void* stream) noexcept;
    void apply_rebinds_locked(const std::vector<RebindOp>& rebinds) noexcept;

    GdnCowBackend backend_;
    uint64_t snapshot_cap_bytes_ = kGdnCowDefaultSnapshotCapBytes;
    uint64_t allocated_snapshot_bytes_ = 0;
    uint64_t next_generation_ = 1;
    mutable std::mutex mu_;
    std::vector<GdnCowPhysicalBlock> blocks_;
    std::unordered_map<int32_t, SlotEntry> slots_;
    std::unordered_map<uint64_t, std::vector<uint32_t>> free_blocks_;
    GdnCowStats stats_{};
};

// =================================================================================================
// Thin Engine / SessionState / generate.cpp Sidecar Hooks (opt-in STRATA_GDN_COW_FORK=1, default=0)
// =================================================================================================

/// Prefix-fork replacement for `conversation_checkpoint_copy(from, to, ...)` in generate.cpp.
/// When STRATA_GDN_COW_FORK=0: delegates verbatim to `strata::core::conversation_checkpoint_copy`.
/// When STRATA_GDN_COW_FORK=1: executes O(1) GPU COW fork on GDN state (< 0.01 ms, 0 bytes GDN copied)
/// and copies only tiny non-GDN running state (PLE hist + QSA indexer tail/dead/block_pos).
bool gdn_cow_try_checkpoint_copy_agx(const strata::core::SessionState& from,
                                     strata::core::SessionState& to,
                                     const std::vector<int32_t>& ids,
                                     const strata::core::ModelGeometry& g,
                                     std::string& error,
                                     bool queued = false,
                                     void* stream = nullptr);

/// Ensure all layers of a session's GDN state are materialized & writable before CUDA Graph capture
/// or external reads (`park_slot`, `Verifier::run*`, `flush_gdn_deferred`). O(1) no-op when off or exclusive.
bool session_gdn_cow_ensure_all_writable_agx(float* gdn_state_base, void* stream) noexcept;

/// Ensure a session is writable when `flush_gdn_deferred_layer` is invoked outside CUDA Graph capture
/// (e.g., `Prefill::run*`). Batch-materializes all layers on first write in ONE launch.
bool session_gdn_cow_ensure_writable_layer_agx(float* gdn_state_base, int64_t local_layer, void* stream) noexcept;

/// Detach a session before `session_zero` overwrites `gdn_state` with zeros (0 copies for forked child;
/// promotes/evacuates children first if `gdn_state_base` is a shared parent).
bool session_gdn_cow_detach_overwrite_agx(float* gdn_state_base, void* stream) noexcept;

/// Release logical COW references held by a batch slot on abort/eviction/drop + ReplaySSM invalidation.
void session_gdn_cow_release_slot_agx(float* gdn_state_base, void* stream) noexcept;

/// Unregister `gdn_state_base` during `session_release` before its VRAM arena is freed (evacuates readers).
void session_gdn_cow_unregister_agx(float* gdn_state_base) noexcept;

/// Header-only helper to pre-materialize all unique batch slots in `rows[0..S-1]` on a stage outside capture.
/// Returns false (fail-closed) if any slot fails to materialize its GDN state.
template <typename SlotPtrVec>
inline bool session_gdn_cow_prepare_slots_agx(const SlotPtrVec& stage_slots, const int* rows, int S,
                                              void* stream) noexcept {
    if (!rows || S <= 0) return true;
    for (int t = 0; t < S; ++t) {
        if (t > 0 && rows[t] == rows[t - 1]) continue;
        const int b = rows[t];
        if (b >= 0 && static_cast<size_t>(b) < stage_slots.size() && stage_slots[static_cast<size_t>(b)]) {
            float* ptr = stage_slots[static_cast<size_t>(b)]->gdn_state;
            if (ptr != nullptr && !session_gdn_cow_ensure_all_writable_agx(ptr, stream)) {
                return false;
            }
        }
    }
    return true;
}

}  // namespace strata::agx
