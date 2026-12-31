#pragma once
// include/strata/agx/prefill_graph_capture.hpp - Opt-in CUDA-Graph-Captured Fixed Micro-Chunk Prefill.
//
// SGLang #50684-style fixed micro-chunk graph capture (C in {512, 1024, 2048}) for Strata-AGX prefill:
//   1. 64-byte cacheline-aligned device-resident `PrefillChunkDesc` updated by a <5 us, 0-reg-spill CUDA
//      kernel (`prefill_graph_desc_agx.cu`) strictly before graph replay.
//   2. Segment-split architecture separating capture-eligible fixed-shape dense/GDN/QSA-proj/
//      VRAM-resident fused-MoE segments from host-baked position-dependent QSA core ops, PLE host
//      gathers, and dynamic host-grouped/streamed MoE routing.
//   3. LRU fixed-shape graph cache keyed by canonicalized
//      `(stage_id, chunk_T, kv_mode, lora_epoch, has_handoff, segment_id, arena_fp)` with:
//        - mandatory warmup-first pass before capture (prevents lazy cudaMalloc/cublasLt failures),
//        - proactive epoch invalidation on LoRA weight/scale swaps,
//        - fail-closed eager fallback on odd tails (< 512 or non-canonical T), active LoRA swaps,
//          dynamic routing, unsupported features, or capture errors (sticky circuit breaker),
//        - Anti-Xid-safe `cudaGraphExecDestroy` strictly synced outside active stream capture.
//
// Strictly opt-in via STRATA_PF_CUDA_GRAPH=1 (default=0: zero allocations, upstream-identical).

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace strata::agx {

// =================================================================================================
// 1. Canonical Fixed Micro-Chunk Shapes & Segment Taxonomy
// =================================================================================================

inline constexpr std::array<int32_t, 3> kPrefillGraphCanonicalShapes = {512, 1024, 2048};
inline constexpr int32_t kPrefillGraphMinChunkT = 512;
inline constexpr int32_t kPrefillGraphMaxChunkT = 2048;

/// Returns true iff `T` is one of the canonical fixed micro-chunk shapes `{512, 1024, 2048}`.
/// Variable tails (`T < 512`), odd sizes, or oversized chunks (`T > 2048`) fail closed to eager.
inline constexpr bool is_prefill_graph_eligible_t(int64_t T) noexcept {
    return T == 512 || T == 1024 || T == 2048;
}

/// Canonical KV mode encoding in PrefillGraphKey / PrefillChunkDesc.
enum class PrefillKvMode : int32_t {
    kResident    = 0,  ///< All KV pages resident in VRAM (kv_mode == 0, non-shared)
    kStaged      = 1,  ///< Host-streamed KV staging pool (kv_mode == 1)
    kSharedPaged = 2,  ///< Shared paged KV arena (kv_mode == 0 with shared_kv)
};

/// Capture-eligible fixed-shape segment kinds within a prefill micro-chunk.
/// Dynamic segments (PLE host gather, p0-baked QSA core, host-grouped/streamed MoE) execute
/// eagerly between these fixed-shape graph segments.
enum class PrefillSegmentKind : uint16_t {
    kWholeChunkFixed  = 0,  ///< Whole eligible chunk (unit/synthetic or future fully-indirect QSA)
    kGdnAttention     = 1,  ///< GDN layer half=0: QKV/Z/AB projections + conv/recurrence + ssm_out
    kQsaProjections   = 2,  ///< QSA layer half=0: K/V/Q + indexer K/Q fixed-shape projections
    kQsaPostOutput    = 3,  ///< QSA layer half=0: output projection + HC-write post-core segment
    kMoeDensePreamble = 4,  ///< MoE layer half=1: shared-expert dense projections + SwiGLU
    kMoeFusedFull     = 5,  ///< MoE layer half=1: 100% VRAM-resident GPU-grouped fused MoE path
    kMoePostCombine   = 6,  ///< MoE layer half=1: combine + HC-write post-dynamic-MoE segment
};

/// Bitmask flags carried in `PrefillChunkDesc::flags`.
inline constexpr int32_t kPrefillDescFlagHasGdn         = 1 << 0;
inline constexpr int32_t kPrefillDescFlagHasQsa         = 1 << 1;
inline constexpr int32_t kPrefillDescFlagAllMoeResident = 1 << 2;
inline constexpr int32_t kPrefillDescFlagHasHandoff     = 1 << 3;

/// Encodes `(layer, kind, state_bits)` into a compact deterministic 32-bit segment identifier.
inline constexpr uint32_t make_prefill_segment_id(
    int64_t layer,
    PrefillSegmentKind kind,
    uint8_t state_bits = 0u) noexcept {
    const uint32_t l_bits = (layer >= 0) ? (static_cast<uint32_t>(layer) & 0xFFFFu) : 0xFFFFu;
    const uint32_t k_bits = (static_cast<uint32_t>(kind) & 0xFFu) << 16u;
    const uint32_t s_bits = (static_cast<uint32_t>(state_bits) & 0xFFu) << 24u;
    return l_bits | k_bits | s_bits;
}

/// Extract segment kind from a packed `segment_id`.
inline constexpr PrefillSegmentKind prefill_segment_kind_of(uint32_t segment_id) noexcept {
    return static_cast<PrefillSegmentKind>((segment_id >> 16u) & 0xFFu);
}

/// Returns true iff the segment bakes session-bound pointers (`gdn_state` / `kv_block_table`) and
/// must be invalidated on `set_session()`. Fixed dense/projection/MoE segments (`kQsaProjections`,
/// `kMoeDensePreamble`, `kMoeFusedFull`, `kQsaPostOutput`, `kMoePostCombine`) depend only on the
/// stage's static scratch arena (`m.R`, `d_desc`) and survive slot switches intact.
inline constexpr bool is_prefill_segment_session_dependent(uint32_t segment_id) noexcept {
    const PrefillSegmentKind k = prefill_segment_kind_of(segment_id);
    return k == PrefillSegmentKind::kGdnAttention || k == PrefillSegmentKind::kWholeChunkFixed;
}

/// Snap a candidate PP4 chunk size to a canonical CUDA-Graph bucket `{512, 1024, 2048}` not
/// exceeding `chunk_t` (returns `chunk_t` unchanged if `< 512`).
inline constexpr int64_t prefill_graph_snap_chunk_t(int64_t chunk_t) noexcept {
    if (chunk_t >= 2048) return 2048;
    if (chunk_t >= 1024) return 1024;
    if (chunk_t >= 512)  return 512;
    return chunk_t;
}

// =================================================================================================
// 2. Device-Resident 64-Byte Chunk Descriptor POD
// =================================================================================================

struct alignas(64) PrefillChunkDesc {
    int64_t  pos0 = 0;                 ///< Absolute token position of chunk token 0
    uint64_t kv_block_table_ptr = 0;   ///< Device address of active QSA page table (or 0)
    uint64_t gdn_state_ptr = 0;        ///< Device address of active session GDN state base (or 0)
    uint64_t lora_scale_epoch = 0;     ///< Monotonic LoRA weight/scale epoch stamped for this chunk
    uint64_t desc_seq = 0;             ///< Monotonic descriptor update sequence number
    int32_t  seq_len = 0;              ///< Fixed micro-chunk token count (512, 1024, or 2048)
    int32_t  stage_id = 0;             ///< Pipeline stage ordinal [0..n_stages-1]
    int32_t  qsa_idx_block = 4;        ///< QSA indexer block granule r (default 4)
    int32_t  qsa_idx_top_k = 2048;     ///< QSA selection budget (default 2048)
    uint16_t kv_mode = 0;              ///< Canonical PrefillKvMode (0=resident, 1=staged, 2=shared)
    uint16_t has_handoff = 0;          ///< 1 when inter-stage handoff is active, else 0
    int32_t  flags = 0;                ///< kPrefillDescFlag* bitmask
};

static_assert(sizeof(PrefillChunkDesc) == 64, "PrefillChunkDesc must be exact 64-byte cacheline POD");
static_assert(std::is_trivially_copyable_v<PrefillChunkDesc>, "PrefillChunkDesc must be trivially copyable");

// =================================================================================================
// 3. Canonical Graph Cache Key & Fail-Closed Eligibility Gate
// =================================================================================================

struct PrefillGraphKey {
    int32_t  stage_id    = 0;      ///< Pipeline stage index (>= 0)
    int32_t  chunk_T     = 0;      ///< Canonical fixed chunk length in {512, 1024, 2048}
    int32_t  kv_mode     = 0;      ///< Canonical PrefillKvMode in {0, 1, 2}
    uint64_t lora_epoch  = 0;      ///< Monotonic LoRA weight/scale epoch (0 when no LoRA loaded)
    bool     has_handoff = false;  ///< Inter-stage handoff active flag
    uint32_t segment_id  = 0;      ///< Segment discriminator (layer + PrefillSegmentKind + state)
    uint64_t arena_fp    = 0;      ///< Device pointer fingerprint (R, gdn_state, kv_table, desc)

    bool operator==(const PrefillGraphKey& o) const noexcept {
        return stage_id == o.stage_id &&
               chunk_T == o.chunk_T &&
               kv_mode == o.kv_mode &&
               lora_epoch == o.lora_epoch &&
               has_handoff == o.has_handoff &&
               segment_id == o.segment_id &&
               arena_fp == o.arena_fp;
    }

    bool operator!=(const PrefillGraphKey& o) const noexcept {
        return !(*this == o);
    }
};

struct PrefillGraphKeyHash {
    size_t operator()(const PrefillGraphKey& k) const noexcept {
        auto mix = [](uint64_t h, uint64_t v) noexcept -> uint64_t {
            h ^= v + 0x9e3779b97f4a7c15ull + (h << 6u) + (h >> 2u);
            return h;
        };
        uint64_t h = 0xcbf29ce484222325ull;
        h = mix(h, static_cast<uint64_t>(static_cast<uint32_t>(k.stage_id)));
        h = mix(h, static_cast<uint64_t>(static_cast<uint32_t>(k.chunk_T)));
        h = mix(h, static_cast<uint64_t>(static_cast<uint32_t>(k.kv_mode)));
        h = mix(h, k.lora_epoch);
        h = mix(h, k.has_handoff ? 1ull : 0ull);
        h = mix(h, static_cast<uint64_t>(k.segment_id));
        h = mix(h, k.arena_fp);
        return static_cast<size_t>(h);
    }
};

/// Canonicalize a raw key so equivalent configurations always map to one identical cache slot.
/// Returns false when any mandatory field is invalid (negative stage_id, non-canonical chunk_T,
/// or out-of-range kv_mode).
bool canonicalize_prefill_graph_key(
    const PrefillGraphKey& raw,
    bool lora_loaded,
    PrefillGraphKey& out) noexcept;

/// Deterministic 64-bit FNV-1a fingerprint over fixed device arena pointers captured by a graph.
/// Any `relayout()` / `set_session()` pointer move changes this fingerprint so stale pointers can
/// never be replayed.
uint64_t prefill_graph_compute_arena_fp(
    const void* r_ptr,
    const void* gdn_state_ptr,
    const void* kv_block_table_ptr,
    const void* desc_ptr) noexcept;

enum class PrefillGraphEligibility : int32_t {
    kEligible              = 0,
    kDisabled              = 1,   ///< STRATA_PF_CUDA_GRAPH=0 (default OFF)
    kInvalidStage          = 2,   ///< stage_id < 0
    kUnsupportedShape      = 3,   ///< T not in {512, 1024, 2048} (e.g. odd tail < 512)
    kUnsupportedKvMode     = 4,   ///< kv_mode not in {0, 1, 2}
    kActiveLoraSwap        = 5,   ///< LoRA weight/scale swap currently active
    kLoraRuntimeDelta      = 6,   ///< Unmerged runtime LoRA delta active (needs_runtime_delta)
    kDynamicMoeRoute       = 7,   ///< Dynamic/streamed/host-grouped MoE (must split around MoE)
    kQsaPositionBaked      = 8,   ///< Host-baked p0/active QSA ops (must split around QSA core)
    kPleHostSync           = 9,   ///< Layer-1 PLE host gather / H2D sync boundary
    kUnsupportedFeature    = 10,  ///< KVA, loop, cvec, taps, vision embd, r16, debug/timer, peer
    kCaptureErrorFallback  = 11,  ///< Sticky fail-closed fallback after a prior capture failure
    kStreamAlreadyCapturing = 12, ///< Stream is already inside an outer CUDA capture
    kVramBudgetExceeded    = 13,  ///< Graph pool cap or free-VRAM safety floor reached (fail-closed eager)
};

const char* prefill_graph_eligibility_name(PrefillGraphEligibility status) noexcept;

struct PrefillGraphEligibilityInput {
    bool    enabled                 = false;  ///< STRATA_PF_CUDA_GRAPH > 0
    int32_t stage_id                = 0;
    int64_t chunk_T                 = 0;
    int32_t kv_mode                 = 0;
    bool    lora_swap_active        = false;
    bool    lora_needs_runtime_delta = false;
    bool    has_dynamic_moe         = false;
    bool    has_qsa_pos_baked_ops   = false;
    bool    has_ple_block           = false;
    bool    has_unsupported_feature = false;
    bool    capture_blacklisted     = false;
    bool    stream_capturing        = false;
};

PrefillGraphEligibility check_prefill_graph_eligibility(
    const PrefillGraphEligibilityInput& in) noexcept;

// =================================================================================================
// 4. LRU Fixed-Shape Graph Cache with Anti-Xid Synced Destruction
// =================================================================================================

struct PrefillGraphStats {
    uint64_t hits                = 0;  ///< Cached cudaGraphLaunch replays
    uint64_t misses              = 0;  ///< Cache misses on eligible keys
    uint64_t warmups             = 0;  ///< Warmup-first eager passes before capture
    uint64_t captures            = 0;  ///< Successful graph captures + instantiations
    uint64_t capture_failures    = 0;  ///< Failed captures that fell back cleanly to eager
    uint64_t evictions           = 0;  ///< LRU evictions (destroyed strictly outside capture)
    uint64_t epoch_invalidations = 0;  ///< Entries purged on LoRA epoch advance
    uint64_t eager_fallbacks     = 0;  ///< Calls executed eagerly due to eligibility/error
    uint64_t deferred_destroys   = 0;  ///< Anti-Xid destroys deferred while stream was capturing
    uint64_t desc_updates        = 0;  ///< Device PrefillChunkDesc kernel updates submitted
    uint64_t vram_budget_skips   = 0;  ///< Captures skipped (eager fallback) due to VRAM cap / floor
    uint64_t pool_trims          = 0;  ///< Calls to cudaDeviceGraphMemTrim outside capture
    uint64_t session_invalidations = 0;///< Session-bound entries purged on set_session()
    uint64_t growth_invalidations  = 0;///< Smaller-T entries purged on high-water T growth (anti-UAF)
    size_t   peak_graph_pool_bytes = 0;///< High-water observed device graph pool bytes
};

struct PrefillGraphCacheConfig {
    size_t max_entries               = 60;          ///< Max live cudaGraphExec_t handles/stage (safe under BATCH_GRAPH_CAP=64)
    size_t max_graph_pool_bytes      = 48ull << 20; ///< Hard per-GPU graph pool cap (default 48 MiB)
    size_t min_free_vram_bytes       = 700ull << 20;///< Minimum free VRAM floor before capture (default 700 MiB)
    uint32_t warmup_hits_before_capture = 1;        ///< Eager warmup calls per key before capture
    bool trace                       = false;       ///< Verbose stderr trace (STRATA_PF_CUDA_GRAPH=2)
};

/// Pluggable backend ops (defaults to real CUDA Graph runtime; mockable for offline CPU tests).
struct PrefillGraphBackendOps {
    void* ctx = nullptr;
    bool (*is_stream_capturing)(void* ctx, void* stream) noexcept = nullptr;
    bool (*begin_capture)(void* ctx, int device, void* stream, std::string& err) noexcept = nullptr;
    bool (*end_and_instantiate)(void* ctx, int device, void* stream, void** out_exec,
                                size_t* out_nodes, std::string& err) noexcept = nullptr;
    void (*abort_capture)(void* ctx, int device, void* stream) noexcept = nullptr;
    bool (*launch_exec)(void* ctx, int device, void* exec, void* stream, std::string& err) noexcept = nullptr;
    void (*sync_and_destroy_exec)(void* ctx, int device, void* stream, void* exec) noexcept = nullptr;
    /// Optional VRAM telemetry hook: returns true when both `graph_used_bytes` and `free_vram_bytes`
    /// were populated cleanly (used to enforce hard VRAM ceiling and free-VRAM floor before capture).
    bool (*query_vram_usage)(void* ctx, int device, size_t* graph_used_bytes, size_t* free_vram_bytes) noexcept = nullptr;
    /// Optional graph-pool memory trim hook (`cudaDeviceGraphMemTrim`) called strictly outside capture.
    void (*trim_graph_mem)(void* ctx, int device) noexcept = nullptr;
};

/// Real CUDA runtime backend ops (implemented in prefill_graph_capture_agx.cpp).
PrefillGraphBackendOps cuda_prefill_graph_backend_ops() noexcept;

class PrefillGraphCache {
public:
    explicit PrefillGraphCache(
        int device = 0,
        PrefillGraphCacheConfig cfg = {},
        PrefillGraphBackendOps backend = cuda_prefill_graph_backend_ops()) noexcept;
    ~PrefillGraphCache();

    PrefillGraphCache(const PrefillGraphCache&) = delete;
    PrefillGraphCache& operator=(const PrefillGraphCache&) = delete;

    void set_device(int device) noexcept { device_ = device; }
    int device() const noexcept { return device_; }
    const PrefillGraphCacheConfig& config() const noexcept { return cfg_; }
    const PrefillGraphStats& stats() const noexcept { return stats_; }
    size_t size() const noexcept { return lru_.size(); }
    size_t deferred_destroy_count() const noexcept { return deferred_destroy_.size(); }
    size_t blacklisted_count() const noexcept { return blacklist_.size(); }
    uint64_t active_lora_epoch() const noexcept { return active_lora_epoch_; }

    /// Check if `key` is currently resident in the LRU (read-only; does not alter LRU order).
    bool contains(const PrefillGraphKey& key) const noexcept;

    /// Returns keys in MRU -> LRU order (diagnostic / unit-test inspection).
    std::vector<PrefillGraphKey> lru_keys_snapshot() const;

    /// Proactive LoRA epoch invalidation: if `current_lora_epoch` differs from `active_lora_epoch_`,
    /// purges all entries whose `key.lora_epoch != current_lora_epoch` strictly outside capture.
    /// Returns the number of invalidated entries.
    size_t invalidate_if_epoch_changed(uint64_t current_lora_epoch, void* stream) noexcept;

    /// Invalidate and destroy all cached graphs + reset warmup/blacklist state (e.g. on relayout,
    /// stream change, or stage destruction). Anti-Xid safe: syncs stream strictly outside capture.
    size_t invalidate_all(void* stream) noexcept;

    /// Invalidate ONLY session-dependent segments (e.g. `kGdnAttention`), keeping session-independent
    /// dense/QSA-proj/MoE graphs warm across `set_session()` slot switches.
    size_t invalidate_session_dependent(void* stream) noexcept;

    /// Anti-UAF scratch-growth guard: when a larger canonical `chunk_T` arrives (e.g., 512 -> 1024 -> 2048),
    /// grow-on-demand scratch buffers (`gemm.cu` `q81_buf_`/`tc_w_`/`unpadded_x_`) may reallocate via
    /// `cudaFree+cudaMalloc`. Purges all cached graphs with `chunk_T < new_chunk_T` strictly outside capture.
    size_t invalidate_smaller_chunks(int32_t new_chunk_T, void* stream) noexcept;

    /// Drain any Anti-Xid deferred graph destroys once `stream` is confirmed outside capture.
    size_t drain_deferred_destroys(void* stream) noexcept;

    int32_t max_seen_chunk_t() const noexcept { return max_seen_chunk_t_; }

    /// Main execution entrypoint:
    ///   - Fails closed to eager `body()` if ineligible, disabled, blacklisted, or capture fails.
    ///   - Runs `warmup_hits_before_capture` eager passes before attempting CUDA graph capture.
    ///   - Preserves and restores `segment_flags` (e.g., `dm16_used` bit) on replay hits.
    bool execute_or_capture(
        const PrefillGraphKey& raw_key,
        bool lora_loaded,
        const PrefillGraphEligibilityInput& elig_in,
        void* stream,
        const std::function<bool()>& body,
        uint32_t& segment_flags,
        bool& was_replayed,
        std::string& err) noexcept;

    void record_desc_update() noexcept { ++stats_.desc_updates; }

private:
    struct Entry {
        PrefillGraphKey key{};
        void* exec = nullptr;
        size_t node_count = 0;
        uint32_t captured_flags = 0;
    };

    using LruList = std::list<Entry>;
    using KeyMap = std::unordered_map<PrefillGraphKey, LruList::iterator, PrefillGraphKeyHash>;

    void destroy_exec_anti_xid(void* exec, void* stream) noexcept;
    void evict_lru_one(void* stream) noexcept;
    void maybe_trim_graph_mem(void* stream) noexcept;
    bool ensure_vram_budget_for_capture(void* stream) noexcept;

    int device_ = 0;
    PrefillGraphCacheConfig cfg_{};
    PrefillGraphBackendOps backend_{};
    LruList lru_;
    KeyMap index_;
    std::unordered_map<PrefillGraphKey, uint32_t, PrefillGraphKeyHash> warmup_counts_;
    std::unordered_set<PrefillGraphKey, PrefillGraphKeyHash> blacklist_;
    std::vector<void*> deferred_destroy_;
    uint64_t active_lora_epoch_ = 0;
    bool has_active_lora_epoch_ = false;
    int32_t max_seen_chunk_t_ = 0;
    PrefillGraphStats stats_{};
};

// =================================================================================================
// 5. Pure CPU Reference & 40-Layer Segment Partition Helpers
// =================================================================================================

/// Bit-exact CPU reference matching `qsa_step_fill` and `prefill_graph_desc_and_steps_update_kernel`.
inline void prefill_graph_fill_step_cpu(
    int32_t out_step[4],
    int64_t pos,
    int32_t idx_block,
    int32_t idx_top_k) noexcept {
    const int64_t n_kv = pos + 1;
    const int64_t b = (idx_block > 0) ? idx_block : 4;
    const int64_t max_w = static_cast<int64_t>(idx_top_k) + b - 1;
    out_step[0] = static_cast<int32_t>(pos);
    out_step[1] = static_cast<int32_t>(n_kv);
    out_step[2] = static_cast<int32_t>(n_kv / b);
    out_step[3] = static_cast<int32_t>(n_kv < max_w ? n_kv : max_w);
}

struct PrefillSegmentPlanSummary {
    bool chunk_eligible           = false;
    int32_t captured_gdn_segs     = 0;
    int32_t captured_qsa_proj_segs = 0;
    int32_t captured_moe_sh_segs  = 0;
    int32_t captured_moe_fused_segs = 0;
    int32_t eager_qsa_core_segs   = 0;
    int32_t eager_dynamic_moe_segs = 0;
    int32_t eager_ple_segs        = 0;
    int32_t baseline_launches_est = 0;
    int32_t graphed_launches_est  = 0;
};

/// Deterministic segment plan & launch-reduction calculator for a 40-layer Qwen4 chunk
/// (30 GDN + 10 QSA + 40 MoE + 1 PLE).
PrefillSegmentPlanSummary prefill_graph_plan_40l_segments(
    int64_t chunk_T,
    bool all_moe_resident) noexcept;

// =================================================================================================
// 6. Per-Stage Runtime State Owner (Attached to PrefillExt) & CUDA Descriptor API
// =================================================================================================

struct PrefillGraphStageState;

PrefillGraphStageState* prefill_graph_stage_create_agx(int device) noexcept;
void prefill_graph_stage_destroy_agx(PrefillGraphStageState*& state) noexcept;

void prefill_graph_stage_begin_chunk_agx(
    PrefillGraphStageState* state,
    int32_t stage_id,
    int64_t chunk_T,
    int64_t pos0,
    const void* r_ptr,
    const void* gdn_state_ptr,
    const void* kv_block_table_ptr,
    int32_t kv_mode,
    bool has_handoff,
    bool lora_loaded,
    uint64_t lora_epoch,
    bool lora_needs_runtime_delta,
    bool lora_swap_active,
    int32_t qsa_idx_block,
    int32_t qsa_idx_top_k,
    bool chunk_features_ok,
    void* stream) noexcept;

bool prefill_graph_stage_chunk_active_agx(const PrefillGraphStageState* state) noexcept;

bool prefill_graph_stage_exec_segment_agx(
    PrefillGraphStageState* state,
    uint32_t segment_id,
    bool segment_eligible,
    bool is_dynamic_moe,
    void* stream,
    const std::function<bool()>& body,
    uint32_t& segment_flags,
    bool& was_replayed,
    std::string& err) noexcept;

void prefill_graph_stage_invalidate_agx(PrefillGraphStageState* state, void* stream) noexcept;
void prefill_graph_stage_invalidate_session_agx(PrefillGraphStageState* state, void* stream) noexcept;
bool prefill_graph_is_stream_capturing_agx(void* stream) noexcept;

namespace cuda {

bool prefill_graph_desc_alloc_agx(int device, PrefillChunkDesc** d_desc_out, void* stream = nullptr) noexcept;
void prefill_graph_desc_free_agx(int device, PrefillChunkDesc*& d_desc) noexcept;

/// Launch the <5 us, 0-reg-spill device descriptor update kernel (`<<<1, 1>>>`).
bool prefill_graph_desc_update_agx(
    PrefillChunkDesc* d_desc,
    const PrefillChunkDesc& host_desc,
    void* stream) noexcept;

/// Launch the fused <5 us, 0-reg-spill device descriptor + QSA `steps_dev` update kernel.
/// When `d_steps == nullptr`, updates only `*d_desc`.
bool prefill_graph_desc_and_steps_update_agx(
    PrefillChunkDesc* d_desc,
    const PrefillChunkDesc& host_desc,
    int32_t* d_steps,
    void* stream) noexcept;

}  // namespace cuda

}  // namespace strata::agx
