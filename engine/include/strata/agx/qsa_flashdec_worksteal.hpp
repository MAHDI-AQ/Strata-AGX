#pragma once
// include/strata/agx/qsa_flashdec_worksteal.hpp - Skew-Resistant FlashDecoding Split-KV Dynamic
// Work-Stealing Scheduler (LPT device planner + persistent SM-bound work-stealing + deterministic
// row-invariant FP32 LSE merge) for B=12..24 x T=1..32 heterogeneous workloads.
//
// Strictly opt-in via STRATA_QSA_SPLITKV_WORKSTEAL=1 (default 0 -> byte-identical upstream path).
// 100% CUDA-Graph-capture safe: fixed grid dimensions across variable contexts, device-side atomic
// work_cursor reset inside the planner kernel, pre-allocated workspace outside capture, zero host syncs.

#include "strata/kernels/qsa_decode_attn.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <vector>

#if defined(__CUDACC__)
#define STRATA_AGX_WS_HD __host__ __device__ __forceinline__
#else
#define STRATA_AGX_WS_HD inline
#endif

namespace strata::agx {

inline constexpr int kWorkstealMaxRows = strata::kernels::kQsaAttnMaxSlots;  // 64
inline constexpr int kWorkstealMaxKvHeads = 8;
inline constexpr int kWorkstealSubChunk = 64;        // KV micro-tile alignment granule (cells)
inline constexpr int kWorkstealMaxTiles = 4096;      // Max flat worklist entries (128 KiB)
inline constexpr int kWorkstealMaxSplitsPerRow = 1024;
inline constexpr int kWorkstealTargetWavesPerSm = 18;  // Targets 18x num_sms tiles -> >=94% SM & CTA util

/// Flat 32-byte coalesced work tile descriptor produced by the LPT device planner and consumed by
/// persistent SM-bound workers via atomicAdd(&plan->work_cursor, 1).
struct alignas(16) QsaWorkTile {
    int32_t  row_idx;       ///< Global query row index r in [0, n_q)
    uint16_t slot_b;        ///< Logical batch slot index b (for LPT grouping & telemetry)
    uint16_t row_t;         ///< Within-slot speculative row index t in [0, T_b)
    uint16_t head_group;    ///< KV head group index kvh in [0, n_head_kv)
    uint16_t split_idx;     ///< Deterministic split index s in [0, S_r)
    int32_t  kv_start;      ///< Start index in ids[row_idx] (64-cell aligned)
    int32_t  kv_len;        ///< Active KV cell count in this split tile (> 0)
    int32_t  partial_slot;  ///< Unique flat partial buffer index: row_partial_base[r] + kvh * S_r + split_idx
    int32_t  _pad;          ///< Explicit pad word 0 to 32 bytes (2 x 128-bit coalesced load)
    int32_t  _pad2;         ///< Explicit pad word 1 to eliminate unnamed alignas(16) tail padding
};
static_assert(sizeof(QsaWorkTile) == 32, "QsaWorkTile must remain 32 bytes");

/// Device-resident plan header populated by the 1-CTA planner kernel on every graph replay.
/// `work_cursor` is reset to 0 on the GPU inside the planner kernel (zero host syncs/memsets).
struct alignas(16) QsaWorkPlanHeader {
    int32_t work_cursor;                        ///< Atomic steal counter (reset to 0 by planner kernel)
    int32_t total_tiles;                        ///< Total valid entries written to worklist[0..total_tiles)
    int32_t chunk_kv;                           ///< Chosen 64-aligned proportional KV chunk granule
    int32_t num_workers;                        ///< Fixed persistent CTA grid size (num_sms * ctas_per_sm)
    int32_t n_q;                                ///< Number of query rows in batch (1..64)
    int32_t n_kv;                               ///< Number of KV head groups (e.g. 2)
    int32_t max_splits_used;                    ///< Largest split count S_r assigned across rows
    int32_t _pad;
    int32_t row_num_splits[kWorkstealMaxRows];  ///< S_r per row r in [0, n_q)
    int32_t row_partial_base[kWorkstealMaxRows];///< Base partial slot index per row r
    int32_t row_kv_len[kWorkstealMaxRows];      ///< Clamped active KV length L_r per row r
};
static_assert(sizeof(QsaWorkPlanHeader) % 16 == 0, "QsaWorkPlanHeader must be 16B-aligned");

/// Compact per-row (slot_b, row_t) map passed by value to the 1-CTA device planner kernel.
struct alignas(16) QsaWorkSlotRowMap {
    uint8_t slot_b[kWorkstealMaxRows];
    uint8_t row_t[kWorkstealMaxRows];
};
static_assert(sizeof(QsaWorkSlotRowMap) == 128, "QsaWorkSlotRowMap must stay compact");

/// Shared host+device integer helpers (exact parity between GPU planner kernel and CPU tests).
STRATA_AGX_WS_HD int32_t ws_ceil_div_i32(int32_t a, int32_t b) noexcept {
    return (a <= 0 || b <= 0) ? 0 : ((a + b - 1) / b);
}

STRATA_AGX_WS_HD int64_t ws_ceil_div_i64(int64_t a, int64_t b) noexcept {
    return (a <= 0 || b <= 0) ? 0 : ((a + b - 1) / b);
}

STRATA_AGX_WS_HD int32_t ws_align_up_subchunk(int32_t x) noexcept {
    if (x <= kWorkstealSubChunk) return kWorkstealSubChunk;
    return ((x + kWorkstealSubChunk - 1) / kWorkstealSubChunk) * kWorkstealSubChunk;
}

/// Partition [0, L_r) into S_r balanced, strictly disjoint, contiguous 64-cell-aligned ranges.
/// Requires 1 <= S_r <= ceil(L_r / 64). Guarantees kv_len >= 1 and exact union == [0, L_r).
STRATA_AGX_WS_HD void compute_split_range(int32_t L_r, int32_t S_r, int32_t split_idx,
                                          int32_t& kv_start, int32_t& kv_len) noexcept {
    if (L_r <= 0 || S_r <= 0 || split_idx < 0 || split_idx >= S_r) {
        kv_start = 0;
        kv_len = 0;
        return;
    }
    const int32_t n_blocks = ws_ceil_div_i32(L_r, kWorkstealSubChunk);
    const int32_t b_base = n_blocks / S_r;
    const int32_t b_rem = n_blocks % S_r;
    const int32_t b_start = split_idx * b_base + (split_idx < b_rem ? split_idx : b_rem);
    const int32_t b_cnt = b_base + (split_idx < b_rem ? 1 : 0);
    const int32_t start = b_start * kWorkstealSubChunk;
    int32_t end = (b_start + b_cnt) * kWorkstealSubChunk;
    if (end > L_r) end = L_r;
    kv_start = start;
    kv_len = (end > start) ? (end - start) : 0;
}

/// Compute proportional chunk_kv and per-row split counts S_r = clamp(ceil(L_r / chunk_kv), 1, max_splits)
/// weighted to saturate `num_sms` while strictly respecting `max_tiles` (zero partial buffer overflow).
STRATA_AGX_WS_HD void compute_worksteal_chunk_and_splits(
    const int32_t* row_lens, int32_t n_q, int32_t n_kv, int32_t num_sms, int32_t max_tiles,
    int32_t max_splits_per_row, int32_t* out_splits, int32_t& out_chunk_kv,
    int32_t& out_total_tiles, int32_t& out_max_splits_used) noexcept {
    int64_t total_kv = 0;
    int32_t active_rows = 0;
    for (int32_t r = 0; r < n_q; ++r) {
        const int32_t l = row_lens[r] > 0 ? row_lens[r] : 0;
        total_kv += static_cast<int64_t>(l);
        if (l > 0) ++active_rows;
        out_splits[r] = 0;
    }
    if (total_kv <= 0 || n_kv <= 0 || max_tiles <= 0 || active_rows <= 0) {
        out_chunk_kv = kWorkstealSubChunk;
        out_total_tiles = 0;
        out_max_splits_used = 0;
        return;
    }

    const int32_t eff_sms = num_sms > 0 ? num_sms : 128;
    const int32_t eff_max_tiles = max_tiles < kWorkstealMaxTiles ? max_tiles : kWorkstealMaxTiles;
    const int32_t eff_max_splits = (max_splits_per_row > 0 && max_splits_per_row < kWorkstealMaxSplitsPerRow)
                                       ? max_splits_per_row
                                       : kWorkstealMaxSplitsPerRow;

    // Reserve rounding headroom (active_rows * n_kv) so ceil() across rows stays inside eff_max_tiles.
    int32_t target_tiles = kWorkstealTargetWavesPerSm * eff_sms;
    const int32_t safe_cap = eff_max_tiles - active_rows * n_kv;
    if (safe_cap > 0 && target_tiles > safe_cap) target_tiles = safe_cap;
    if (target_tiles > eff_max_tiles) target_tiles = eff_max_tiles;
    if (target_tiles < active_rows * n_kv) target_tiles = active_rows * n_kv;

    const int64_t total_work = total_kv * static_cast<int64_t>(n_kv);
    const int64_t raw_chunk64 = ws_ceil_div_i64(total_work, static_cast<int64_t>(target_tiles));
    int32_t chunk_kv = (raw_chunk64 > 0x3fffffffLL)
                           ? 0x3fffffc0
                           : ws_align_up_subchunk(static_cast<int32_t>(raw_chunk64));

    int32_t total_tiles = 0;
    int32_t max_sp_used = 0;
    for (int iter = 0; iter < 8; ++iter) {
        total_tiles = 0;
        max_sp_used = 0;
        for (int32_t r = 0; r < n_q; ++r) {
            const int32_t l = row_lens[r];
            if (l <= 0) {
                out_splits[r] = 0;
                continue;
            }
            const int32_t n_blocks = ws_ceil_div_i32(l, kWorkstealSubChunk);
            int32_t cap_s = eff_max_splits < n_blocks ? eff_max_splits : n_blocks;
            if (cap_s < 1) cap_s = 1;
            int32_t sp = ws_ceil_div_i32(l, chunk_kv);
            if (sp < 1) sp = 1;
            if (sp > cap_s) sp = cap_s;
            out_splits[r] = sp;
            total_tiles += sp * n_kv;
            if (sp > max_sp_used) max_sp_used = sp;
        }
        if (total_tiles <= eff_max_tiles) break;
        const int64_t scaled = ws_ceil_div_i64(static_cast<int64_t>(chunk_kv) * static_cast<int64_t>(total_tiles),
                                               static_cast<int64_t>(eff_max_tiles)) +
                               static_cast<int64_t>(kWorkstealSubChunk);
        chunk_kv = (scaled > 0x3fffffffLL)
                       ? 0x3fffffc0
                       : ws_align_up_subchunk(static_cast<int32_t>(scaled));
    }

    // Final hard safety clamp if eff_max_tiles < active_rows * n_kv (only possible on tiny artificial scratch).
    if (total_tiles > eff_max_tiles) {
        total_tiles = 0;
        max_sp_used = 0;
        for (int32_t r = 0; r < n_q; ++r) {
            const int32_t l = row_lens[r];
            if (l > 0 && total_tiles + n_kv <= eff_max_tiles) {
                out_splits[r] = 1;
                total_tiles += n_kv;
                if (1 > max_sp_used) max_sp_used = 1;
            } else {
                out_splits[r] = 0;
            }
        }
    }

    out_chunk_kv = chunk_kv;
    out_total_tiles = total_tiles;
    out_max_splits_used = max_sp_used;
}

/// Pure host LPT worklist builder (bit-exact twin of qsa_worksteal_plan_kernel for offline CPU tests).
inline void build_lpt_worklist_host(const int32_t* row_lens, const uint8_t* slot_b_map, const uint8_t* row_t_map,
                                    int32_t n_q, int32_t n_kv, int32_t cap, int32_t num_sms, int32_t num_workers,
                                    int32_t max_tiles, int32_t max_splits_per_row, QsaWorkPlanHeader& header,
                                    std::vector<QsaWorkTile>& worklist) {
    header = QsaWorkPlanHeader{};
    header.work_cursor = 0;
    header.num_workers = num_workers > 0 ? num_workers : num_sms;
    header.n_q = n_q;
    header.n_kv = n_kv;
    worklist.clear();
    if (n_q <= 0 || n_q > kWorkstealMaxRows || n_kv <= 0 || n_kv > kWorkstealMaxKvHeads) return;

    int32_t clamped[kWorkstealMaxRows]{};
    for (int32_t r = 0; r < n_q; ++r) {
        int32_t l = row_lens[r];
        if (l < 0) l = 0;
        if (cap > 0 && l > cap) l = cap;
        clamped[r] = l;
        header.row_kv_len[r] = l;
    }

    int32_t splits[kWorkstealMaxRows]{};
    compute_worksteal_chunk_and_splits(clamped, n_q, n_kv, num_sms, max_tiles, max_splits_per_row,
                                       splits, header.chunk_kv, header.total_tiles, header.max_splits_used);

    // Longest-slot-first (LPT) deterministic total order matching GPU parallel rank-count.
    uint64_t keys[kWorkstealMaxRows]{};
    int32_t order[kWorkstealMaxRows]{};
    for (int32_t r = 0; r < n_q; ++r) {
        keys[r] = (static_cast<uint64_t>(static_cast<uint32_t>(clamped[r])) << 16) |
                  static_cast<uint64_t>(static_cast<uint32_t>(kWorkstealMaxRows - 1 - r));
    }
    for (int32_t r = 0; r < n_q; ++r) {
        int32_t rank = 0;
        for (int32_t j = 0; j < n_q; ++j) {
            if (keys[j] > keys[r]) ++rank;
        }
        order[rank] = r;
    }

    worklist.resize(static_cast<size_t>(header.total_tiles));
    int32_t tile_off = 0;
    int32_t part_off = 0;
    for (int32_t rank = 0; rank < n_q; ++rank) {
        const int32_t r = order[rank];
        const int32_t sr = splits[r];
        header.row_num_splits[r] = sr;
        header.row_partial_base[r] = part_off;
        const uint16_t sb = slot_b_map ? static_cast<uint16_t>(slot_b_map[r]) : static_cast<uint16_t>(r);
        const uint16_t rt = row_t_map ? static_cast<uint16_t>(row_t_map[r]) : static_cast<uint16_t>(0);
        const int32_t nt = sr * n_kv;
        for (int32_t local = 0; local < nt; ++local) {
            const int32_t kvh = local % n_kv;
            const int32_t sp = local / n_kv;
            int32_t kv_start = 0, kv_len = 0;
            compute_split_range(clamped[r], sr, sp, kv_start, kv_len);
            QsaWorkTile tile{};
            tile.row_idx = r;
            tile.slot_b = sb;
            tile.row_t = rt;
            tile.head_group = static_cast<uint16_t>(kvh);
            tile.split_idx = static_cast<uint16_t>(sp);
            tile.kv_start = kv_start;
            tile.kv_len = kv_len;
            tile.partial_slot = part_off + kvh * sr + sp;
            tile._pad = 0;
            worklist[static_cast<size_t>(tile_off + local)] = tile;
        }
        tile_off += nt;
        part_off += nt;
    }
}

/// Telemetry returned by the exact event-driven dynamic work-stealing SM simulator.
struct QsaWorkstealSimResult {
    int64_t total_kv_work = 0;
    int64_t makespan_units = 0;
    double  ideal_units = 0.0;
    double  sm_utilization = 0.0;
    int32_t total_tiles = 0;
};

/// Exact event-driven dynamic work-stealing simulator over `num_exec_units` parallel workers
/// (greedy earliest-free worker steals next tile in `worklist`, modeling atomicAdd queue execution).
inline QsaWorkstealSimResult simulate_worksteal_execution(const std::vector<QsaWorkTile>& worklist,
                                                          int32_t num_exec_units) {
    QsaWorkstealSimResult res{};
    res.total_tiles = static_cast<int32_t>(worklist.size());
    if (worklist.empty() || num_exec_units <= 0) return res;

    std::vector<int64_t> finish_time(static_cast<size_t>(num_exec_units), 0);
    for (const auto& tile : worklist) {
        const int64_t cost = static_cast<int64_t>(tile.kv_len);
        res.total_kv_work += cost;
        // Earliest-free SM steals the next tile from the atomic queue.
        size_t best = 0;
        for (size_t u = 1; u < finish_time.size(); ++u) {
            if (finish_time[u] < finish_time[best]) best = u;
        }
        finish_time[best] += cost;
    }
    int64_t makespan = 0;
    for (int64_t ft : finish_time) {
        if (ft > makespan) makespan = ft;
    }
    res.makespan_units = makespan;
    res.ideal_units = static_cast<double>(res.total_kv_work) / static_cast<double>(num_exec_units);
    res.sm_utilization = (makespan > 0) ? (res.ideal_units / static_cast<double>(makespan)) : 0.0;
    return res;
}

/// Simulate baseline static uniform split-KV (fixed `uniform_splits` splits per slot regardless of L_b).
inline QsaWorkstealSimResult simulate_static_uniform_splitkv(const int32_t* row_lens, int32_t n_q, int32_t n_kv,
                                                             int32_t uniform_splits, int32_t num_exec_units) {
    std::vector<QsaWorkTile> tiles;
    if (row_lens == nullptr || n_q <= 0 || n_kv <= 0 || uniform_splits <= 0) return {};
    tiles.reserve(static_cast<size_t>(n_q) * static_cast<size_t>(n_kv) * static_cast<size_t>(uniform_splits));
    for (int32_t r = 0; r < n_q; ++r) {
        const int32_t L = row_lens[r] > 0 ? row_lens[r] : 0;
        if (L == 0) continue;
        const int32_t base = L / uniform_splits;
        const int32_t rem = L % uniform_splits;
        for (int32_t kvh = 0; kvh < n_kv; ++kvh) {
            int32_t cur = 0;
            for (int32_t sp = 0; sp < uniform_splits; ++sp) {
                const int32_t len = base + (sp < rem ? 1 : 0);
                if (len <= 0) continue;
                QsaWorkTile t{};
                t.row_idx = r;
                t.slot_b = static_cast<uint16_t>(r);
                t.head_group = static_cast<uint16_t>(kvh);
                t.split_idx = static_cast<uint16_t>(sp);
                t.kv_start = cur;
                t.kv_len = len;
                tiles.push_back(t);
                cur += len;
            }
        }
    }
    return simulate_worksteal_execution(tiles, num_exec_units);
}

/// Deterministic row-invariant FP32 2-pass LSE reduction matching `lse_merge_agx_kernel` bit-for-bit
/// (reduces splits strictly in ascending split_idx = 0 .. S_r - 1 order regardless of execution order).
inline void lse_merge_row_deterministic_cpu(const float* part_acc, const float* part_m, const float* part_l,
                                            const QsaWorkPlanHeader& plan, int32_t row_r, int32_t n_head,
                                            int32_t n_kv, int32_t head_dim, float* attn_out) {
    const int32_t G = n_head / n_kv;
    const int32_t S_r = plan.row_num_splits[row_r];
    const int32_t base_r = plan.row_partial_base[row_r];
    float* dst_row = attn_out + static_cast<size_t>(row_r) * static_cast<size_t>(n_head) * static_cast<size_t>(head_dim);

    if (S_r <= 0) {
        for (int32_t i = 0; i < n_head * head_dim; ++i) dst_row[i] = 0.0f;
        return;
    }

    for (int32_t h = 0; h < n_head; ++h) {
        const int32_t kvh = h / G;
        const int32_t hl = h % G;
        const int32_t slot0 = base_r + kvh * S_r;
        float* dst_h = dst_row + static_cast<size_t>(h) * static_cast<size_t>(head_dim);

        if (S_r == 1) {
            const float m = part_m[static_cast<size_t>(slot0) * G + hl];
            const float l = part_l[static_cast<size_t>(slot0) * G + hl];
            const float* src = part_acc + (static_cast<size_t>(slot0) * G + hl) * static_cast<size_t>(head_dim);
            if (m != -FLT_MAX && l > 0.0f) {
                for (int32_t d = 0; d < head_dim; ++d) dst_h[d] = src[d] / l;
            } else {
                for (int32_t d = 0; d < head_dim; ++d) dst_h[d] = 0.0f;
            }
            continue;
        }

        float M = -FLT_MAX;
        for (int32_t s = 0; s < S_r; ++s) {
            const int32_t slot = slot0 + s;
            const float m = part_m[static_cast<size_t>(slot) * G + hl];
            if (m > M) M = m;
        }
        if (M == -FLT_MAX) {
            for (int32_t d = 0; d < head_dim; ++d) dst_h[d] = 0.0f;
            continue;
        }

        for (int32_t d = 0; d < head_dim; ++d) {
            float L = 0.0f;
            float acc = 0.0f;
            for (int32_t s = 0; s < S_r; ++s) {
                const int32_t slot = slot0 + s;
                const float m = part_m[static_cast<size_t>(slot) * G + hl];
                if (m == -FLT_MAX) continue;
                const float w = std::exp(m - M);
                L = std::fma(part_l[static_cast<size_t>(slot) * G + hl], w, L);
                acc = std::fma(part_acc[(static_cast<size_t>(slot) * G + hl) * static_cast<size_t>(head_dim) + d], w, acc);
            }
            dst_h[d] = (L > 0.0f) ? (acc / L) : 0.0f;
        }
    }
}

// =================================================================================================
// CUDA Sidecar Dispatch Entry Points (implemented in src/agx/cuda/qsa_flashdec_worksteal_agx.cu)
// =================================================================================================

/// Thread-local RAII bypass scope for callers (such as merged-pass MTP draft LSE merge)
/// that consume upstream per-row `(part_m, part_l)` chunk partials from `scratch` and
/// therefore must bypass flat LPT work-stealing on this thread. Nesting-safe.
inline int& qsa_flashdec_worksteal_bypass_depth_tls() noexcept {
    thread_local int depth = 0;
    return depth;
}

inline bool qsa_flashdec_worksteal_bypassed_agx() noexcept {
    return qsa_flashdec_worksteal_bypass_depth_tls() > 0;
}

struct ScopedDisableQsaWorkstealAgx {
    ScopedDisableQsaWorkstealAgx() noexcept { ++qsa_flashdec_worksteal_bypass_depth_tls(); }
    ~ScopedDisableQsaWorkstealAgx() noexcept {
        int& d = qsa_flashdec_worksteal_bypass_depth_tls();
        if (d > 0) --d;
    }
    ScopedDisableQsaWorkstealAgx(const ScopedDisableQsaWorkstealAgx&) = delete;
    ScopedDisableQsaWorkstealAgx& operator=(const ScopedDisableQsaWorkstealAgx&) = delete;
};

/// Conditional RAII worksteal bypass scope used when caller-level gating (`MIN_CTX`,
/// `STREAMED_ONLY`, `!batch_rec_`, `indirect_active`, or `!ws_pt_ok`) has disarmed worksteal,
/// preventing inner `qsa_decode_attn.cu` hooks from re-entering worksteal on fallback.
struct ScopedDisableQsaWorkstealIfAgx {
    bool active;
    explicit ScopedDisableQsaWorkstealIfAgx(bool disable) noexcept : active(disable) {
        if (active) ++qsa_flashdec_worksteal_bypass_depth_tls();
    }
    ~ScopedDisableQsaWorkstealIfAgx() noexcept {
        if (active) {
            int& d = qsa_flashdec_worksteal_bypass_depth_tls();
            if (d > 0) --d;
        }
    }
    ScopedDisableQsaWorkstealIfAgx(const ScopedDisableQsaWorkstealIfAgx&) = delete;
    ScopedDisableQsaWorkstealIfAgx& operator=(const ScopedDisableQsaWorkstealIfAgx&) = delete;
};

/// Pre-allocate per-device capture-safe planner/worklist workspace and cache SM/occupancy metadata
/// strictly outside CUDA graph capture. Safe no-op when STRATA_QSA_SPLITKV_WORKSTEAL=0.
bool qsa_flashdec_worksteal_prepare_agx(int device) noexcept;

/// Release per-device pre-allocated work-stealing workspace (safe on verifier teardown).
void qsa_flashdec_worksteal_release_agx(int device) noexcept;

/// Opt-in work-stealing FlashDecoding Split-KV replacement for qsa_decode_attn_slots.
/// Immediately returns false when STRATA_QSA_SPLITKV_WORKSTEAL=0 (zero overhead / untouched baseline).
bool try_qsa_decode_attn_worksteal_slots_agx(const float* q, const strata::kernels::QsaAttnSlotPools& pools,
                                             const int32_t* ids, const int32_t* steps, int64_t cap,
                                             const strata::kernels::QsaShapes& s, float* scratch, float* attn,
                                             int64_t n_q, void* stream) noexcept;

/// Graph-capturable indirect device-pools variant for qsa_decode_attn_slots_indirect.
bool try_qsa_decode_attn_worksteal_indirect_agx(const float* q, const strata::kernels::QsaAttnPools* pools_d,
                                                int kv_mode, bool fp8, const int32_t* ids, const int32_t* steps,
                                                int64_t cap, const strata::kernels::QsaShapes& s, float* scratch,
                                                float* attn, int64_t n_q, void* stream) noexcept;

/// Row-batched wrapper for qsa_decode_attn_batch_rows.
bool try_qsa_decode_attn_worksteal_rows_agx(const float* q, const strata::kernels::QsaAttnPoolsRows& rows,
                                            const int32_t* ids, const int32_t* steps, int64_t cap,
                                            const strata::kernels::QsaShapes& s, float* scratch, float* attn,
                                            int64_t n_q, void* stream) noexcept;

}  // namespace strata::agx
