// include/strata/agx/cuda/topk64_types.hpp - Canonical Zero-DRAM BM=64 Top-64 & DIST_TOPK types (B-08).
#pragma once

#include <cstdint>

namespace strata::kernels {

constexpr int kDistSplitBlockSpan = 4096;
constexpr int kDistSplitMaxBlocks = 64;
constexpr int kDistSplitMaxK = 64;
constexpr int kDistSplitMaxRows = 64;

constexpr int kTopk64MaxPenRows = 16;
constexpr int kTopk64MaxPenEntries = 64;

/// Compact per-row deduplicated penalty table for Zero-DRAM BM=64 Top-64 split-head kernels
/// (penalty_last_n <= 64). Pre-allocated in VRAM outside CUDA graph capture and populated before
/// graph replay; loaded into a block-local 512-bit/token SMEM bitmap by dense_i8_tc_bm64_topk64_mmvq.
struct alignas(16) Topk64PenaltyRow {
    int32_t tok_id[kTopk64MaxPenEntries];
    uint16_t count[kTopk64MaxPenEntries];
    float penalty_repeat;
    float penalty_freq;
    float penalty_present;
    int32_t n_entries;
};
static_assert(sizeof(Topk64PenaltyRow) == 400, "Topk64PenaltyRow must stay compact and 16B-aligned");

struct alignas(16) Topk64PenaltyTable {
    uint32_t active_mask;
    uint32_t _pad[3];
    Topk64PenaltyRow rows[kTopk64MaxPenRows];
};

/// Pack one token row's tail history [history + max(0, history_len - take), +take) into a
/// deduplicated Topk64PenaltyRow (max 64 entries). Returns true iff n_entries > 0 (row active).
inline bool pack_topk64_penalty_row(const int32_t* history, int history_len,
                                    int penalty_last_n, float penalty_repeat,
                                    float penalty_freq, float penalty_present,
                                    int full_n_vocab, Topk64PenaltyRow& out) noexcept {
    out.n_entries = 0;
    out.penalty_repeat = penalty_repeat;
    out.penalty_freq = penalty_freq;
    out.penalty_present = penalty_present;
    const bool pen = penalty_last_n > 0 &&
                     (penalty_repeat != 1.0f || penalty_freq != 0.0f || penalty_present != 0.0f);
    if (!pen || history == nullptr || history_len <= 0 || penalty_last_n > kTopk64MaxPenEntries) return false;
    const int hlen = penalty_last_n < history_len ? penalty_last_n : history_len;
    const int32_t* hrow = history + (history_len - hlen);
    int n = 0;
    for (int i = 0; i < hlen; ++i) {
        const int32_t v = hrow[i];
        if (v < 0 || (full_n_vocab > 0 && v >= full_n_vocab)) continue;
        int found = -1;
        for (int e = 0; e < n; ++e) {
            if (out.tok_id[e] == v) { found = e; break; }
        }
        if (found >= 0) {
            out.count[found] = static_cast<uint16_t>(out.count[found] + 1u);
        } else if (n < kTopk64MaxPenEntries) {
            out.tok_id[n] = v;
            out.count[n] = 1u;
            ++n;
        }
    }
    out.n_entries = n;
    return n > 0;
}

}  // namespace strata::kernels
