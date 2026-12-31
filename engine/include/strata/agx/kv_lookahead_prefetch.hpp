#pragma once
// include/strata/agx/kv_lookahead_prefetch.hpp - 3-GDN-Layer Lookahead PCIe KV Prefetcher (STRATA_KV_GDN_LOOKAHEAD_PREFETCH=1).
//
// Targets long-context KV streaming (kv_mode == 1, e.g. --max-context 262144 --kv-resident 131072):
//   - Qwen4 places 3 GDN layers (~1.5 ms compute) immediately before every QSA layer
//     (L0,1,2 -> QSA L3; L4,5,6 -> QSA L7; ...; L36,37,38 -> QSA L39).
//   - At trigger layer l == next_qsa - 3 (or stage entry if a non-4-aligned split straddles a group),
//     launches non-blocking H2D cudaMemcpyAsync on a dedicated cudaStreamNonBlocking `prefetch_stream_`
//     for the upcoming QSA layer's predicted hot host-tier sparse KV blocks (previous round's Top-K
//     selected block set union sliding-window recency blocks, deduplicated and resident-filtered).
//   - Double-buffered bounded VRAM staging cache (STRATA_KV_PREFETCH_STAGING_MIB, default 64 MiB/GPU ->
//     2 x 32 MiB ping-pong banks) with O(1) LRU eviction and per-block/per-bank GPU event fences
//     (`cudaStreamWaitEvent(compute_stream, ev_ready, 0)` right before QSA attention — zero host blocking,
//     strictly guarded against CUDA Graph stream capture).
//   - WSL2 `/dev/dxg` safety: never calls `cudaHostRegister` on giant host KV slabs under WDDM/WSL2;
//     routes unpinned/pageable or `/dev/dxg` host blocks through a small pre-allocated pinned host staging
//     ring (STRATA_KV_PREFETCH_PINNED_RING_MIB, default 16 MiB, hard-capped <= 32 MiB) with per-slab
//     completion events.
//   - Opt-in (`STRATA_KV_GDN_LOOKAHEAD_PREFETCH=1`, default 0 = zero allocations, zero streams, untouched).

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace strata::agx {

// =================================================================================================
// 1. Constants, Configuration & Qwen4 3-GDN-Layer Schedule Helpers
// =================================================================================================

inline constexpr int      kKvPrefetchKvF16    = 0;
inline constexpr int      kKvPrefetchKvInt8   = 1;
inline constexpr int      kKvPrefetchKvQ4     = 2;
inline constexpr int      kKvPrefetchKvHybrid = 3;

inline constexpr uint64_t kKvPrefetchDefaultStagingMib    = 64ull;
inline constexpr uint64_t kKvPrefetchMinStagingMib        = 4ull;
inline constexpr uint64_t kKvPrefetchMaxStagingMib        = 512ull;

inline constexpr uint64_t kKvPrefetchDefaultPinnedRingMib = 16ull;
inline constexpr uint64_t kKvPrefetchMinPinnedRingMib     = 4ull;
inline constexpr uint64_t kKvPrefetchMaxPinnedRingMib     = 32ull;   // Strict WSL2 /dev/dxg WDDM ceiling.
inline constexpr size_t   kKvPrefetchPinnedRingSlabs      = 8u;      // 8 x 2 MiB slabs at 16 MiB default

inline constexpr int      kKvPrefetchDefaultRecencyBlocks = 16;
inline constexpr int      kKvPrefetchMaxRecencyBlocks     = 128;
inline constexpr size_t   kKvPrefetchDefaultMaxBlocksKick = 512u;
inline constexpr size_t   kKvPrefetchMaxRuns              = 4u;
inline constexpr size_t   kKvPrefetchAlignBytes           = 256u;

inline constexpr uint64_t kv_prefetch_align_up(uint64_t n, uint64_t align = kKvPrefetchAlignBytes) noexcept {
    return align > 0 ? ((n + align - 1ull) / align) * align : n;
}

inline constexpr bool kv_is_qsa_layer(int64_t layer, int64_t qsa_interval) noexcept {
    return layer >= 0 && qsa_interval > 0 && (layer % qsa_interval) == (qsa_interval - 1);
}

inline constexpr int64_t kv_qsa_ordinal(int64_t layer, int64_t qsa_interval) noexcept {
    return (layer >= 0 && qsa_interval > 0) ? (layer / qsa_interval) : -1;
}

inline constexpr int64_t kv_lookahead_distance(int64_t qsa_interval) noexcept {
    if (qsa_interval <= 1) return 0;
    return (qsa_interval - 1) < 3 ? (qsa_interval - 1) : 3;
}

struct KvLookaheadTrigger {
    bool    should_trigger     = false;
    int64_t target_qsa_layer   = -1;
    int64_t target_qsa_ordinal = -1;
    int64_t lead_gdn_layers    = 0;
};

/// Determine whether executing GDN layer `cur_layer` inside stage `[stage_lb, stage_le)` should kick
/// off an asynchronous PCIe KV prefetch for an upcoming QSA layer owned by this stage.
///
/// Primary rule (Qwen4 `qsa_interval == 4`): triggers at `cur_layer == next_qsa - 3`
///   (`L0 -> QSA L3`, `L4 -> QSA L7`, ..., `L36 -> QSA L39`, exact 3-GDN-layer lookahead).
/// Boundary rule (non-4-aligned stage split, e.g. PP4 `[10, 20)`): if `cur_layer == stage_lb` and
///   `next_qsa - 3 < stage_lb < next_qsa`, fires at `stage_lb` for maximum remaining lead time.
inline constexpr KvLookaheadTrigger kv_lookahead_trigger_for_layer(int64_t cur_layer,
                                                                   int64_t stage_lb,
                                                                   int64_t stage_le,
                                                                   int64_t n_layers,
                                                                   int64_t qsa_interval) noexcept {
    KvLookaheadTrigger out{};
    if (qsa_interval < 2 || n_layers <= 0) return out;
    const int64_t hi = stage_le < n_layers ? stage_le : n_layers;
    if (cur_layer < stage_lb || cur_layer >= hi) return out;
    if (kv_is_qsa_layer(cur_layer, qsa_interval)) return out;

    const int64_t dist = kv_lookahead_distance(qsa_interval);
    // Next QSA layer strictly after `cur_layer`:
    const int64_t rem = cur_layer % qsa_interval;
    const int64_t next_qsa = cur_layer + ((qsa_interval - 1) - rem);
    if (next_qsa >= hi || !kv_is_qsa_layer(next_qsa, qsa_interval)) return out;

    const int64_t ideal_trigger = next_qsa - dist;
    if (cur_layer == ideal_trigger || (cur_layer == stage_lb && ideal_trigger < stage_lb)) {
        out.should_trigger = true;
        out.target_qsa_layer = next_qsa;
        out.target_qsa_ordinal = kv_qsa_ordinal(next_qsa, qsa_interval);
        out.lead_gdn_layers = next_qsa - cur_layer;
    }
    return out;
}

/// Exact byte size of one KV block (page) matching `kv_stream.cu::kv_block_bytes` and `kv_stream_telemetry.hpp`.
inline constexpr uint64_t kv_prefetch_block_bytes(int64_t n_head_kv, int64_t head_dim,
                                                  int64_t page_size, int kv_format) noexcept {
    if (n_head_kv <= 0 || head_dim <= 0 || page_size <= 0) return 0ull;
    const uint64_t rows = static_cast<uint64_t>(n_head_kv) * static_cast<uint64_t>(page_size);
    const uint64_t hd = static_cast<uint64_t>(head_dim);
    if (kv_format == kKvPrefetchKvHybrid) {
        return rows * hd + rows * (hd / 64ull) * 2ull + rows * (hd / 32ull) * 18ull;
    }
    if (kv_format == kKvPrefetchKvQ4) {
        return rows * (hd / 32ull) * 18ull * 2ull;
    }
    if (kv_format == kKvPrefetchKvInt8) {
        return rows * hd * 2ull + rows * (hd / 64ull) * 4ull;
    }
    return rows * hd * 4ull;
}

/// Per-block sub-array byte run lengths matching `kv_stream.cu::runs_of`.
struct KvBlockRunLayout {
    int n_runs = 0;
    std::array<uint32_t, kKvPrefetchMaxRuns> run_bytes = {0, 0, 0, 0};
    uint32_t total_bytes = 0;
};

inline constexpr KvBlockRunLayout kv_prefetch_run_layout(int64_t n_head_kv, int64_t head_dim,
                                                         int64_t page_size, int kv_format) noexcept {
    KvBlockRunLayout lay{};
    if (n_head_kv <= 0 || head_dim <= 0 || page_size <= 0) return lay;
    const uint32_t rows = static_cast<uint32_t>(n_head_kv * page_size);
    const uint32_t hd = static_cast<uint32_t>(head_dim);
    const uint32_t q4_head = (hd / 32u) * 18u;
    if (kv_format == kKvPrefetchKvHybrid) {
        lay.n_runs = 3;
        lay.run_bytes[0] = rows * hd;
        lay.run_bytes[1] = rows * (hd / 64u) * 2u;
        lay.run_bytes[2] = rows * q4_head;
    } else if (kv_format == kKvPrefetchKvQ4) {
        lay.n_runs = 2;
        lay.run_bytes[0] = rows * q4_head;
        lay.run_bytes[1] = rows * q4_head;
    } else if (kv_format == kKvPrefetchKvInt8) {
        lay.n_runs = 4;
        lay.run_bytes[0] = rows * hd;
        lay.run_bytes[1] = rows * hd;
        lay.run_bytes[2] = rows * (hd / 64u) * 2u;
        lay.run_bytes[3] = rows * (hd / 64u) * 2u;
    } else {
        lay.n_runs = 2;
        lay.run_bytes[0] = rows * hd * 2u;
        lay.run_bytes[1] = rows * hd * 2u;
    }
    uint32_t sum = 0;
    for (int i = 0; i < lay.n_runs; ++i) sum += lay.run_bytes[static_cast<size_t>(i)];
    lay.total_bytes = sum;
    return lay;
}

/// First-principles PCIe Gen4 H2D hiding roofline across the lookahead GDN layers.
struct KvPrefetchRoofline {
    uint64_t block_bytes = 0;
    double   hiding_window_ms = 0.0;
    double   pcie_bw_gbps = 0.0;
    double   hiding_budget_bytes = 0.0;
    double   topk_payload_bytes = 0.0;
    double   total_payload_bytes = 0.0;
    double   hidden_ratio_topk = 0.0;    // hiding_budget_bytes / topk_payload_bytes (>1.0 => >100% hidden)
    double   hidden_pct_topk = 0.0;      // clamped [0, 100]
    uint64_t max_blocks_hidden = 0;
    double   max_cold_slots_hidden = 0.0;
};

inline KvPrefetchRoofline compute_kv_prefetch_roofline(int64_t n_head_kv, int64_t head_dim,
                                                       int64_t page_size, int kv_format,
                                                       int64_t topk_blocks = 512,
                                                       int64_t recency_blocks = 16,
                                                       int64_t lookahead_gdn_layers = 3,
                                                       double gdn_layer_ms = 0.5,
                                                       double pcie_bw_gbps = 12.0) noexcept {
    KvPrefetchRoofline r{};
    r.block_bytes = kv_prefetch_block_bytes(n_head_kv, head_dim, page_size, kv_format);
    r.hiding_window_ms = static_cast<double>(lookahead_gdn_layers > 0 ? lookahead_gdn_layers : 0) *
                         (gdn_layer_ms > 0.0 ? gdn_layer_ms : 0.0);
    r.pcie_bw_gbps = pcie_bw_gbps > 0.0 ? pcie_bw_gbps : 0.0;
    r.hiding_budget_bytes = r.hiding_window_ms * 1e-3 * r.pcie_bw_gbps * 1e9;
    r.topk_payload_bytes = static_cast<double>(topk_blocks > 0 ? topk_blocks : 0) * static_cast<double>(r.block_bytes);
    r.total_payload_bytes = static_cast<double>((topk_blocks > 0 ? topk_blocks : 0) +
                                                (recency_blocks > 0 ? recency_blocks : 0)) *
                            static_cast<double>(r.block_bytes);
    if (r.topk_payload_bytes > 0.0) {
        r.hidden_ratio_topk = r.hiding_budget_bytes / r.topk_payload_bytes;
        r.hidden_pct_topk = std::min(100.0, r.hidden_ratio_topk * 100.0);
        r.max_cold_slots_hidden = r.hidden_ratio_topk;
    }
    if (r.block_bytes > 0) {
        r.max_blocks_hidden = static_cast<uint64_t>(r.hiding_budget_bytes / static_cast<double>(r.block_bytes));
    }
    return r;
}

// =================================================================================================
// 2. Runtime Config, Keys, Sources, Telemetry & Injectable Backend Interface
// =================================================================================================

struct KvPrefetchConfig {
    bool     enabled = false;                                       // STRATA_KV_GDN_LOOKAHEAD_PREFETCH (default 0)
    int      device = 0;                                            // Owning GPU ordinal
    uint64_t staging_mib = kKvPrefetchDefaultStagingMib;            // STRATA_KV_PREFETCH_STAGING_MIB (default 64)
    uint64_t pinned_ring_mib = kKvPrefetchDefaultPinnedRingMib;     // STRATA_KV_PREFETCH_PINNED_RING_MIB (default 16, <=32)
    int      recency_blocks = kKvPrefetchDefaultRecencyBlocks;      // STRATA_KV_PREFETCH_RECENCY_BLOCKS (default 16)
    size_t   max_blocks_per_kick = kKvPrefetchDefaultMaxBlocksKick; // Per-QSA-layer prefetch cap
    double   pcie_bw_gbps = 12.0;                                   // Conservative Gen4 effective H2D BW
    double   gdn_layer_ms = 0.5;                                    // Nominal RTX 3090 GDN layer compute ms
    int      force_dxg_mode = -1;                                   // -1=auto (/dev/dxg), 0=native Linux, 1=WSL2 /dev/dxg

    KvPrefetchConfig normalized() const noexcept {
        KvPrefetchConfig c = *this;
        c.staging_mib = std::clamp(c.staging_mib, kKvPrefetchMinStagingMib, kKvPrefetchMaxStagingMib);
        c.pinned_ring_mib = std::clamp(c.pinned_ring_mib, kKvPrefetchMinPinnedRingMib, kKvPrefetchMaxPinnedRingMib);
        c.recency_blocks = std::clamp(c.recency_blocks, 0, kKvPrefetchMaxRecencyBlocks);
        if (c.max_blocks_per_kick == 0) c.max_blocks_per_kick = kKvPrefetchDefaultMaxBlocksKick;
        if (c.pcie_bw_gbps <= 0.0) c.pcie_bw_gbps = 12.0;
        if (c.gdn_layer_ms <= 0.0) c.gdn_layer_ms = 0.5;
        return c;
    }
};

struct KvBlockKey {
    uint64_t state_id = 0;
    int32_t  qsa_ordinal = 0;
    int32_t  block_id = 0;

    bool operator==(const KvBlockKey& o) const noexcept {
        return state_id == o.state_id && qsa_ordinal == o.qsa_ordinal && block_id == o.block_id;
    }
};

struct KvBlockKeyHash {
    size_t operator()(const KvBlockKey& k) const noexcept {
        uint64_t h = k.state_id * 11400714819323198485ull;
        h ^= (static_cast<uint64_t>(static_cast<uint32_t>(k.qsa_ordinal)) << 32) |
             static_cast<uint64_t>(static_cast<uint32_t>(k.block_id));
        h ^= h >> 30;
        h *= 0xbf58476d1ce4e5b9ull;
        h ^= h >> 27;
        h *= 0x94d049bb133111ebull;
        h ^= h >> 31;
        return static_cast<size_t>(h);
    }
};

/// Descriptor of one streamed QSA state's host-tier KV copy for a single layer.
struct KvHostBlockSource {
    uint64_t state_id = 0;
    int32_t  qsa_ordinal = 0;
    int32_t  kv_format = kKvPrefetchKvQ4;
    int64_t  n_blocks = 0;
    int64_t  pinned_blocks_limit = 0;       // <= n_blocks; blocks >= limit are never touched (kv_lazy guard)
    int64_t  page_size = 4;
    int64_t  last_pos_cell = -1;            // Latest active token position for sliding-window recency blocks
    bool     host_is_pinned = false;        // True when host arrays are already pinned & DMA-ready on bare-metal Linux
    KvBlockRunLayout layout{};
    std::array<const uint8_t*, kKvPrefetchMaxRuns> host_runs = {nullptr, nullptr, nullptr, nullptr};
    // Optional fast resident check (returns true if `block_id` is already resident in VRAM page_table).
    std::function<bool(int32_t block_id)> is_resident_fn{};
};

/// Lookup result for a prefetched block in the double-buffered VRAM staging cache.
struct StagedBlockView {
    bool     found = false;
    int      bank_idx = -1;
    void*    device_ptr = nullptr;
    void*    ready_event = nullptr;
    uint32_t block_bytes = 0;
    uint64_t state_epoch = 0;
};

/// Detailed runtime & verification telemetry counters.
struct KvPrefetchStats {
    uint64_t gdn_triggers = 0;
    uint64_t prefetch_kicks = 0;
    uint64_t blocks_predicted = 0;
    uint64_t blocks_dedup_dropped = 0;
    uint64_t blocks_resident_skipped = 0;
    uint64_t blocks_budget_capped = 0;
    uint64_t staging_cache_hits = 0;
    uint64_t blocks_h2d_prefetched = 0;
    uint64_t bytes_h2d_prefetched = 0;
    uint64_t direct_pinned_h2d_copies = 0;
    uint64_t dxg_ring_bounces = 0;
    uint64_t dxg_ring_wrap_waits = 0;
    uint64_t staging_lru_evictions = 0;
    uint64_t qsa_event_waits = 0;
    uint64_t qsa_host_blocking_syncs = 0;   // Must remain 0 during steady-state QSA arrival.
    uint64_t capture_guarded_skips = 0;
    uint64_t state_invalidations = 0;
    uint64_t partial_invalidations = 0;
    uint64_t temporal_eval_blocks = 0;
    uint64_t temporal_overlap_hits = 0;
    uint64_t host_register_calls = 0;       // Must remain 0 under WSL2 /dev/dxg.

    double temporal_overlap_rate() const noexcept {
        return temporal_eval_blocks > 0
            ? static_cast<double>(temporal_overlap_hits) / static_cast<double>(temporal_eval_blocks)
            : 0.0;
    }
};

/// Injectable GPU/DMA backend abstraction enabling deterministic offline CPU verification of the exact
/// same production prefetcher code without touching a live GPU.
class IKvPrefetchBackend {
public:
    virtual ~IKvPrefetchBackend() = default;

    virtual bool  detect_wsl2_dxg() const noexcept = 0;
    virtual void* alloc_device(int device, size_t bytes) noexcept = 0;
    virtual void  free_device(int device, void* ptr) noexcept = 0;
    virtual void* alloc_pinned_host(int device, size_t bytes) noexcept = 0;
    virtual void  free_pinned_host(int device, void* ptr) noexcept = 0;

    virtual void* create_stream(int device) noexcept = 0;
    virtual void  destroy_stream(int device, void* stream) noexcept = 0;
    virtual bool  sync_stream(int device, void* stream) noexcept = 0;

    virtual void* create_event(int device) noexcept = 0;
    virtual void  destroy_event(int device, void* ev) noexcept = 0;
    virtual bool  record_event(int device, void* ev, void* stream) noexcept = 0;
    virtual bool  query_event_ready(int device, void* ev) noexcept = 0;
    virtual bool  sync_event(int device, void* ev) noexcept = 0;
    virtual bool  stream_wait_event(int device, void* stream, void* ev) noexcept = 0;

    virtual bool  is_stream_capturing(void* stream) noexcept = 0;
    virtual bool  memcpy_h2d_async(int device, void* dst_dev, const void* src_host,
                                   size_t bytes, void* stream) noexcept = 0;
    virtual bool  memcpy_d2h_async(int device, void* dst_host, const void* src_dev,
                                   size_t bytes, void* stream) noexcept = 0;
};

/// Production CUDA runtime backend (never calls cudaHostRegister; uses copy_split_async & capture guards).
std::shared_ptr<IKvPrefetchBackend> make_cuda_kv_prefetch_backend();

// =================================================================================================
// 3. Double-Buffered Bounded VRAM Staging Cache + WSL2 Pinned Ring + Lookahead Prefetcher
// =================================================================================================

class KvLookaheadPrefetcher {
public:
    explicit KvLookaheadPrefetcher(KvPrefetchConfig cfg,
                                   std::shared_ptr<IKvPrefetchBackend> backend = nullptr);
    ~KvLookaheadPrefetcher();

    KvLookaheadPrefetcher(const KvLookaheadPrefetcher&) = delete;
    KvLookaheadPrefetcher& operator=(const KvLookaheadPrefetcher&) = delete;

    const KvPrefetchConfig& config() const noexcept { return cfg_; }
    bool enabled() const noexcept { return cfg_.enabled; }
    bool initialized() const noexcept { std::lock_guard<std::mutex> lk(mu_); return initialized_; }
    bool dxg_mode() const noexcept { std::lock_guard<std::mutex> lk(mu_); return dxg_mode_; }
    uint64_t staging_total_bytes() const noexcept { std::lock_guard<std::mutex> lk(mu_); return bank_bytes_ * 2ull; }
    uint64_t staging_bank_bytes() const noexcept { std::lock_guard<std::mutex> lk(mu_); return bank_bytes_; }
    uint64_t pinned_ring_total_bytes() const noexcept { std::lock_guard<std::mutex> lk(mu_); return ring_slab_bytes_ * ring_slabs_.size(); }
    size_t   bank_slot_capacity() const noexcept { std::lock_guard<std::mutex> lk(mu_); return bank_slot_cap_; }
    size_t   cached_block_count() const noexcept;
    KvPrefetchStats stats() const noexcept;
    void reset_stats() noexcept;

    /// Ensure GPU resources (dedicated non-blocking stream, 2x VRAM staging banks, WSL2 pinned ring)
    /// are lazily allocated for `block_bytes`. Returns false if disabled or allocation fails.
    bool ensure_initialized(uint32_t block_bytes);

    /// Strict Anti-Xid teardown: synchronize prefetch stream, destroy events, destroy stream, free buffers.
    void shutdown() noexcept;

    /// Record the actual Top-K selected cell IDs (or pre-converted block IDs) observed at QSA layer
    /// `qsa_ordinal` for `state_id`. Updates round-over-round temporal overlap statistics and stores
    /// the deduplicated block set for the next round's 3-GDN-layer lookahead trigger.
    void observe_qsa_selected_cells(uint64_t state_id, int32_t qsa_ordinal,
                                    const int32_t* cell_ids, size_t n_cells,
                                    int64_t page_size, int64_t pos_cell);

    /// Directly record already-deduplicated logical block IDs (convenience for callers & tests).
    void observe_qsa_selected_blocks(uint64_t state_id, int32_t qsa_ordinal,
                                     const int32_t* block_ids, size_t n_blocks,
                                     int64_t pos_cell, int64_t page_size = 4);

    /// Build the deduplicated, resident-filtered, budget-capped predicted hot block list for
    /// `(src.state_id, src.qsa_ordinal)` combining previous round's Top-K blocks + sliding-window recency.
    std::vector<int32_t> predict_hot_blocks(const KvHostBlockSource& src,
                                            size_t max_blocks_override = 0);

    /// Called at every GDN layer `cur_layer` in `[stage_lb, stage_le)`. If `cur_layer` is the 3-GDN-layer
    /// lookahead trigger for an upcoming QSA layer, kicks off non-blocking H2D prefetch on `prefetch_stream_`.
    /// Returns the number of host-tier blocks newly enqueued for H2D transfer (0 if not a trigger or disabled).
    size_t on_gdn_layer(int64_t cur_layer, int64_t stage_lb, int64_t stage_le,
                        int64_t n_layers, int64_t qsa_interval,
                        const KvHostBlockSource& upcoming_qsa_src,
                        void* compute_stream = nullptr);

    /// Directly kick off non-blocking H2D prefetch for `src` into the ping-pong bank assigned to
    /// `src.qsa_ordinal & 1`. Safe to call outside CUDA Graph capture.
    size_t kick_prefetch(const KvHostBlockSource& src, void* compute_stream = nullptr);

    /// Called right before QSA attention/resolve at `qsa_ordinal`: issues non-blocking
    /// `cudaStreamWaitEvent(compute_stream, ev_ready, 0)` (zero host blocking) unless `compute_stream`
    /// is currently capturing a CUDA Graph. Returns true if an event wait was issued.
    bool await_qsa_ready(int32_t qsa_ordinal, void* compute_stream);

    /// Per-block GPU event completion fence wait: issues non-blocking
    /// `cudaStreamWaitEvent(compute_stream, slot.ready_event, 0)` for a single staged block.
    bool await_block_ready(uint64_t state_id, int32_t qsa_ordinal, int32_t block_id, void* compute_stream);

    /// Query whether a specific `(state_id, qsa_ordinal, block_id)` is currently valid in the VRAM staging cache.
    StagedBlockView lookup_staged_block(uint64_t state_id, int32_t qsa_ordinal, int32_t block_id);

    /// Asynchronously harvest device `d_sel_ids` into a tiny pinned readback buffer on `prefetch_stream_`
    /// without blocking the host (consumed via non-blocking `query_event_ready` on the next round).
    void schedule_async_sel_readback(uint64_t state_id, int32_t qsa_ordinal,
                                     const int32_t* d_sel_ids, size_t n_cells,
                                     int64_t page_size, int64_t pos_cell,
                                     void* compute_stream);

    /// Poll completed async Top-K readback for `(state_id, qsa_ordinal)` without blocking the host.
    bool poll_async_sel_readback(uint64_t state_id, int32_t qsa_ordinal);

    /// Invalidate all cached staging blocks and history for `state_id` (on reset / release / teardown).
    void invalidate_state(uint64_t state_id);

    /// Invalidate cached staging blocks for `state_id` with `block_id >= first_logical_page`
    /// (on SharedKvPool truncate / prefix mutation).
    void invalidate_state_from_block(uint64_t state_id, int32_t first_logical_page);

    /// Invalidate all states (full cache flush).
    void invalidate_all();

private:
    struct StagingSlot {
        KvBlockKey key{};
        uint64_t   state_epoch = 0;
        uint32_t   block_bytes = 0;
        size_t     slot_index = 0;
        size_t     byte_offset = 0;
        void*      ready_event = nullptr;
        bool       valid = false;
        bool       pinned_round = false;
        std::list<size_t>::iterator lru_it{};
    };

    struct StagingBank {
        void*  device_buf = nullptr;
        void*  bank_ready_event = nullptr;
        bool   bank_has_pending_dma = false;
        int32_t last_qsa_ordinal = -1;
        std::vector<void*> event_pool;
        size_t event_cursor = 0;
        std::vector<StagingSlot> slots;
        std::list<size_t> lru_order;  // front = MRU, back = LRU
        std::unordered_map<KvBlockKey, size_t, KvBlockKeyHash> index;
    };

    struct PinnedRingSlab {
        void*  host_ptr = nullptr;
        void*  done_event = nullptr;
        bool   in_flight = false;
    };

    struct LayerHistory {
        std::vector<int32_t> prev_topk_blocks;
        std::vector<int32_t> last_predicted_blocks;
        int64_t last_pos_block = -1;
        // Optional non-blocking D2H readback slot for device `sel_` IDs
        void*   h_readback_ids = nullptr;
        void*   ev_sel_ready = nullptr;
        void*   ev_d2h_done = nullptr;
        size_t  readback_cap = 0;
        size_t  pending_n_cells = 0;
        int64_t pending_page_size = 4;
        int64_t pending_pos_cell = -1;
        bool    readback_pending = false;
    };

    struct StateRecord {
        uint64_t epoch = 1;
        std::unordered_map<int32_t, LayerHistory> layers;
    };

    bool   ensure_initialized_locked(uint32_t block_bytes);
    size_t acquire_bank_slot_locked(StagingBank& bank, const KvBlockKey& key, uint64_t epoch,
                                    uint32_t block_bytes, bool& was_hit);
    bool   transfer_block_h2d_locked(const KvHostBlockSource& src, int32_t block_id,
                                     uint8_t* dst_dev_slot, uint32_t total_block_bytes,
                                     size_t& active_ring_slab, size_t& active_ring_used);
    void   finalize_ring_slab_locked(size_t& active_ring_slab, size_t& active_ring_used);
    bool   acquire_ring_slab_locked(size_t& active_ring_slab, size_t& active_ring_used);
    uint64_t state_epoch_locked(uint64_t state_id);
    bool   poll_async_sel_readback_locked(uint64_t state_id, int32_t qsa_ordinal);

    KvPrefetchConfig cfg_;
    std::shared_ptr<IKvPrefetchBackend> backend_;
    mutable std::mutex mu_;

    bool     initialized_ = false;
    bool     dxg_mode_ = false;
    uint32_t slot_stride_bytes_ = 0;
    uint64_t bank_bytes_ = 0;
    size_t   bank_slot_cap_ = 0;
    void*    prefetch_stream_ = nullptr;

    std::array<StagingBank, 2> banks_{};
    std::vector<PinnedRingSlab> ring_slabs_{};
    uint64_t ring_slab_bytes_ = 0;
    size_t   ring_cursor_ = 0;

    std::unordered_map<uint64_t, StateRecord> states_{};
    KvPrefetchStats stats_{};
};

}  // namespace strata::agx
