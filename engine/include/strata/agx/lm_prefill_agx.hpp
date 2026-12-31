#pragma once
// include/strata/agx/lm_prefill_agx.hpp - Layer-Major Prefill Acceleration Sidecars:
//   1. `STRATA_PF_LM_BATCH_DENSE=1` (default 0): strip-tiled dense projection planner (`B <= m.T`,
//      requiring `lb.r_dev == true` and `!lora_active` to guarantee 0-OOB safety).
//   2. `STRATA_PF_LM_PP4_MICRO=1` (default 0): exact 0-ULP FP32 2-slot inter-stage P2P ring
//      (`R_in[2]`, NO BF16 P2P truncation) with explicit non-static `release()`.
//   3. `STRATA_PF_LM_PERSIST=1` (default 0): non-borrowed persistent `LmBufs` slab cache capped at
//      `S_persist <= 2048` (~111 MiB/GPU), guarded by per-device free VRAM floors (`park_ring_floor_bytes_for_dev_agx`
//      protected GPU1, `600 MiB` on peer stages), released on OOM & exit (Anti-Xid).
//
// Zero `env.hpp` edits (inline static env helpers, all default OFF).

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

namespace strata::agx {

inline constexpr int64_t kLmPersistMaxTokens = 2048;
inline constexpr int     kLmPp4MicroRingSlots = 2;
inline constexpr int     kLmMaxDevices = 8;

inline bool pf_lm_batch_dense_enabled_agx() noexcept {
    const char* v = std::getenv("STRATA_PF_LM_BATCH_DENSE");
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

inline bool pf_lm_pp4_micro_enabled_agx() noexcept {
    const char* v = std::getenv("STRATA_PF_LM_PP4_MICRO");
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

inline bool pf_lm_persist_enabled_agx() noexcept {
    const char* v = std::getenv("STRATA_PF_LM_PERSIST");
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

// =================================================================================================
// 1. `STRATA_PF_LM_BATCH_DENSE=1` — Strip-Tiled Dense Projection Planner (`B <= m.T` OOB-Proof)
// =================================================================================================

struct LmDenseStrip {
    int64_t row0 = 0;
    int64_t rows = 0;
};

struct LmBatchDensePlan {
    bool enabled = false;
    std::vector<LmDenseStrip> strips;
};

/// Plan hoisted dense projection strips over `Sn` super-chunk tokens.
/// Enforces EVERY safety invariant:
///   - Requires `batch_dense_env == true` (opt-in, default 0).
///   - Requires `r_dev == true` (`STRATA_PF_LM_LATER_VRAM=1` on later stages).
///   - Fails closed (`enabled = false`) when `lora_needs_runtime_delta == true`.
///   - Tiles in strips `B = min(Sn - row0, m_T)` strictly `<= m_T` so scratch buffers sized for
///     `m.T` rows (`m.xn16`, `m.lo`, `m.gated`, `m.inj`, `m.mixed`) NEVER overflow when `Sn > m.T`!
inline LmBatchDensePlan plan_lm_batch_dense_strips_agx(int64_t Sn,
                                                       int64_t m_T,
                                                       bool r_dev,
                                                       bool lora_needs_runtime_delta,
                                                       bool batch_dense_env = pf_lm_batch_dense_enabled_agx()) {
    LmBatchDensePlan plan{};
    if (!batch_dense_env || !r_dev || lora_needs_runtime_delta || Sn <= 0 || m_T <= 0) {
        return plan;
    }
    plan.enabled = true;
    const size_t est = static_cast<size_t>((Sn + m_T - 1) / m_T);
    plan.strips.reserve(est);
    for (int64_t row0 = 0; row0 < Sn; row0 += m_T) {
        const int64_t B = (std::min)(Sn - row0, m_T);
        plan.strips.push_back(LmDenseStrip{row0, B});
    }
    return plan;
}

// =================================================================================================
// 2. `STRATA_PF_LM_PP4_MICRO=1` — Exact 0-ULP FP32 2-Slot Inter-Stage Ring Planner & CUDA Runtime
// =================================================================================================

struct LmPp4MicroChunk {
    size_t  seg_lo = 0;
    size_t  seg_hi = 0;
    int64_t tokens = 0;
    int     ring_slot = 0;  // alternates 0, 1 into 2-slot FP32 `R_in[2]`
};

/// Partition `seg_tokens[0..n)` into `2..4` micro-super-chunks for exact FP32 PP4 pipelining.
/// Returns a single chunk (disabled) when `pp4_micro_env` is off or `n < 4`.
inline std::vector<LmPp4MicroChunk> plan_lm_pp4_micro_chunks_agx(
    const std::vector<int64_t>& seg_tokens,
    int target_chunks = 2,
    bool pp4_micro_env = pf_lm_pp4_micro_enabled_agx()) {
    std::vector<LmPp4MicroChunk> out;
    const size_t n = seg_tokens.size();
    if (n == 0u) return out;
    int64_t total = 0;
    for (int64_t t : seg_tokens) total += t;
    const int k = std::clamp(target_chunks, 2, 4);
    if (!pp4_micro_env || n < 4u || total <= 0) {
        out.push_back(LmPp4MicroChunk{0u, n, total, 0});
        return out;
    }
    const size_t eff_k = (std::min)(static_cast<size_t>(k), n);
    size_t lo = 0u;
    for (size_t idx = 0u; idx < eff_k && lo < n; ++idx) {
        const size_t rem_segs = n - lo;
        const size_t rem_chunks = eff_k - idx;
        const size_t take = (rem_segs + rem_chunks - 1u) / rem_chunks;
        const size_t hi = (std::min)(n, lo + take);
        int64_t toks = 0;
        for (size_t s = lo; s < hi; ++s) toks += seg_tokens[s];
        out.push_back(LmPp4MicroChunk{lo, hi, toks, static_cast<int>(idx & 1u)});
        lo = hi;
    }
    return out;
}

/// Exact 0-ULP FP32 2-slot inter-stage handoff ring (`R_in[2]`).
/// Strictly FP32 (`sizeof(float)` per element — ZERO BF16 truncation), non-static lifetime,
/// explicit `release()` teardown (Anti-Xid compliant).
class LmPp4MicroFp32Ring {
public:
    LmPp4MicroFp32Ring() = default;
    ~LmPp4MicroFp32Ring() noexcept;
    LmPp4MicroFp32Ring(const LmPp4MicroFp32Ring&) = delete;
    LmPp4MicroFp32Ring& operator=(const LmPp4MicroFp32Ring&) = delete;

    /// Allocate or grow `R_in[0..1]` on `dst_dev` to hold `max_rows * row_floats` FP32 elements each,
    /// checking `free_b >= need + floor_bytes` before allocation.
    bool ensure(int dst_dev, size_t max_rows, size_t row_floats, uint64_t floor_bytes,
                std::string& err) noexcept;

    /// Enqueue exact 0-ULP FP32 transfer from `src_on_src_dev` (on `src_dev`) into `R_in[slot]`
    /// (on `dst_dev`) using direct BAR1-P2P `cudaMemcpyPeerAsync` when peer access is available,
    /// falling back to pinned host bounce otherwise. Records `ev_tx_done[slot]` on `copy_stream`.
    bool send_fp32_slot(int slot, int src_dev, const float* src_on_src_dev,
                        size_t rows, size_t row_floats, void* src_compute_stream,
                        void* copy_stream, bool p2p_ok, std::string& err) noexcept;

    /// Order `dst_compute_stream` on `dst_dev` after `ev_tx_done[slot]`.
    bool wait_rx_slot(int slot, void* dst_compute_stream, std::string& err) noexcept;

    /// Record `ev_rx_done[slot]` on `dst_compute_stream` once consumer finishes reading `R_in[slot]`.
    bool mark_rx_done(int slot, void* dst_compute_stream, std::string& err) noexcept;

    float* slot_ptr(int slot) const noexcept {
        return (slot >= 0 && slot < kLmPp4MicroRingSlots) ? d_in_[slot] : nullptr;
    }
    size_t slot_cap_bytes() const noexcept { return cap_bytes_; }
    int device() const noexcept { return dst_dev_; }

    /// Explicit Anti-Xid teardown (safe to call multiple times).
    void release() noexcept;

private:
    int ev_src_dev_[kLmPp4MicroRingSlots] = {-1, -1};
    int dst_dev_ = -1;
    size_t cap_bytes_ = 0;
    float* d_in_[kLmPp4MicroRingSlots] = {nullptr, nullptr};
    float* h_bounce_[kLmPp4MicroRingSlots] = {nullptr, nullptr};
    void*  dst_h2d_stream_ = nullptr;
    void*  ev_src_ready_[kLmPp4MicroRingSlots] = {nullptr, nullptr};
    void*  ev_tx_src_[kLmPp4MicroRingSlots] = {nullptr, nullptr};
    void*  ev_tx_done_[kLmPp4MicroRingSlots] = {nullptr, nullptr};
    void*  ev_tx_active_[kLmPp4MicroRingSlots] = {nullptr, nullptr};
    void*  ev_rx_done_[kLmPp4MicroRingSlots] = {nullptr, nullptr};
    bool   rx_pending_[kLmPp4MicroRingSlots] = {false, false};
};

// =================================================================================================
// 3. `STRATA_PF_LM_PERSIST=1` — Non-Borrowed Persistent `LmBufs` Slab Cache (`S_persist <= 2048`)
// =================================================================================================

struct LmPersistMockOps {
    std::function<bool(int dev, size_t& free_b, size_t& total_b)> mem_info;
    std::function<void*(int dev, size_t bytes)>                   alloc_vram;
    std::function<void(int dev, void* ptr)>                       free_vram;
};

struct LmPersistAcquireResult {
    void*  ptr = nullptr;
    size_t bytes = 0;
    bool   from_cache = false;
    bool   cached = false;
};

/// Non-static per-device persistent slab cache for `LmBufs` allocations.
/// Enforces every VRAM-safety guardrail:
///   1. NEVER caches `dev_borrowed == true` (protects resident expert slabs).
///   2. Caps persistent caching strictly to `s_use <= kLmPersistMaxTokens` (`2048` tokens, ~111 MiB/GPU).
///   3. Enforces per-device free VRAM floor (`free_b >= bytes + floor_b`, resolved per device
///      via `park_ring_floor_bytes_for_dev_agx`).
///   4. Explicit `release_dev(dev)` and `release_all()` for OOM recovery & Anti-Xid teardown.
class LmPersistSlabCache {
public:
    LmPersistSlabCache() = default;
    ~LmPersistSlabCache() noexcept;
    LmPersistSlabCache(const LmPersistSlabCache&) = delete;
    LmPersistSlabCache& operator=(const LmPersistSlabCache&) = delete;

    void set_mock_ops_for_tests(LmPersistMockOps ops) { mock_ = std::move(ops); }

    /// Try to acquire a cached non-borrowed slab of at least `need_bytes` on `dev` for `s_use` tokens.
    /// Returns `{ptr != nullptr, ...}` on hit or fresh cached alloc; returns `{nullptr, ...}` when
    /// `dev_borrowed`, `s_use > kLmPersistMaxTokens`, `persist_env == false`, or VRAM floor fails.
    LmPersistAcquireResult acquire(int dev,
                                   int64_t s_use,
                                   size_t need_bytes,
                                   bool dev_borrowed,
                                   uint64_t floor_bytes,
                                   bool persist_env = pf_lm_persist_enabled_agx()) noexcept;

    /// Return a slab to the cache when done (no-op if not owned by cache; never accepts borrowed ptrs).
    void checkin(int dev, void* ptr, bool dev_borrowed) noexcept;

    /// Free cached slab on `dev` (call on OOM before retrying allocation).
    size_t release_dev(int dev) noexcept;

    /// Free all cached slabs across all devices (explicit Anti-Xid exit hook).
    size_t release_all() noexcept;

    uint64_t hits() const noexcept { return hits_; }
    uint64_t misses() const noexcept { return misses_; }
    uint64_t floor_declines() const noexcept { return floor_declines_; }
    uint64_t borrowed_rejects() const noexcept { return borrowed_rejects_; }
    uint64_t cap_rejects() const noexcept { return cap_rejects_; }

private:
    struct Entry {
        void*  ptr = nullptr;
        size_t cap = 0;
        bool   in_use = false;
    };
    std::array<Entry, kLmMaxDevices> entries_{};
    LmPersistMockOps mock_{};
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
    uint64_t floor_declines_ = 0;
    uint64_t borrowed_rejects_ = 0;
    uint64_t cap_rejects_ = 0;
};

}  // namespace strata::agx
