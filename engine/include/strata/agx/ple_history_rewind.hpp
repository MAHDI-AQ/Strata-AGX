#pragma once
// include/strata/agx/ple_history_rewind.hpp - 0-ULP PLE History Rewind Sidecar Contract & CPU Reference.
//
// Opt-in via `STRATA_PLE_HISTORY_REWIND=1` (default 0 = upstream-identical).
// Replaces per-token 9-row channel-major `[D][9]` history snapshots with 1-row normalized conv inputs
// `[T][D]` (`1*HCD` vs `9*HCD`, 8/9 VRAM reduction on Stage-0 deferred commit arenas) plus one
// pre-window history snapshot per slot (`[n_slots][D][9]`), reconstructing the exact committed
// channel-major `[D][9]` history bitwise (`memcmp == 0`) via a 0-reg-spill 128-ch/CTA SMEM kernel.

#include "strata/kernels/window_limits.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace strata::agx {

inline constexpr int kPleRewindHistDepth = 9;

/// By-value kernel descriptor for batched multi-slot PLE history rewind (`<= 928 B`, `__grid_constant__`).
/// `keep_ptr[g]` MUST point to `commit[0]` (`accepted` count in `[0, run_len[g]]`), NEVER `commit[1]`.
struct PleRewindGroupsAgx {
    float*         dst_hist[strata::kernels::kWindowMaxT]  = {};
    const float*   prev_hist[strata::kernels::kWindowMaxT] = {};
    const int32_t* keep_ptr[strata::kernels::kWindowMaxT]  = {};
    int16_t        first_row[strata::kernels::kWindowMaxT] = {};
    int16_t        run_len[strata::kernels::kWindowMaxT]   = {};
    int            n_groups                                = 0;
};

namespace cuda {

/// Reconstruct channel-major `[dim][9]` PLE histories for `groups.n_groups` slots in one CUDA-Graph-safe
/// launch from pre-window `prev_hist[g]` and token-major `[T][dim]` `norm_rows`.
/// Requires `(dim & 127) == 0` and 16-byte alignment on `norm_rows`, `dst_hist[*]`, and `prev_hist[*]`.
bool try_ple_history_rewind_commit_groups_agx(const PleRewindGroupsAgx& groups,
                                              const float* norm_rows,
                                              int dim,
                                              void* stream) noexcept;

/// Single-slot (solo C=1) rewind commit helper wrapping `try_ple_history_rewind_commit_groups_agx`.
bool try_ple_history_rewind_commit_solo_agx(float* dst_hist,
                                            const float* prev_hist,
                                            const float* norm_rows,
                                            const int32_t* keep_ptr,
                                            int max_t,
                                            int dim,
                                            void* stream) noexcept;

}  // namespace cuda

// =================================================================================================
// Header-Only Bit-Exact CPU Reference Oracle & Stage-0 VRAM Savings Calculator
// =================================================================================================

namespace ple_history_rewind_ref {

/// Advance one channel-major `[dim][9]` history buffer by one token's normalized row `[dim]` (raw 32-bit copy).
inline void advance_channel_major_u32(uint32_t* hist, const uint32_t* norm_row, int dim) noexcept {
    if (hist == nullptr || norm_row == nullptr || dim <= 0) return;
    for (int c = 0; c < dim; ++c) {
        uint32_t* col = hist + static_cast<size_t>(c) * static_cast<size_t>(kPleRewindHistDepth);
        for (int r = 0; r < kPleRewindHistDepth - 1; ++r) {
            col[r] = col[r + 1];
        }
        col[kPleRewindHistDepth - 1] = norm_row[c];
    }
}

/// Bit-exact `memcmp == 0` reconstruction of channel-major `[dim][9]` history after accepting `accepted`
/// tokens from `[first_row, first_row + run_len)` starting from `prev_hist`. Safe when `dst_hist == prev_hist`.
inline void rewind_channel_major_u32(uint32_t* dst_hist,
                                     const uint32_t* prev_hist,
                                     const uint32_t* norm_rows,
                                     int dim,
                                     int first_row,
                                     int run_len,
                                     int accepted) noexcept {
    if (dst_hist == nullptr || prev_hist == nullptr || norm_rows == nullptr || dim <= 0 || run_len <= 0) return;
    const int a = std::clamp(accepted, 0, run_len);
    for (int c = 0; c < dim; ++c) {
        const uint32_t* prev_col = prev_hist + static_cast<size_t>(c) * static_cast<size_t>(kPleRewindHistDepth);
        uint32_t* dst_col        = dst_hist + static_cast<size_t>(c) * static_cast<size_t>(kPleRewindHistDepth);
        uint32_t out[kPleRewindHistDepth];
        for (int r = 0; r < kPleRewindHistDepth; ++r) {
            const int p = r + a - kPleRewindHistDepth;
            if (p < 0) {
                out[r] = prev_col[r + a];
            } else {
                out[r] = norm_rows[static_cast<size_t>(first_row + p) * static_cast<size_t>(dim) +
                                   static_cast<size_t>(c)];
            }
        }
        for (int r = 0; r < kPleRewindHistDepth; ++r) {
            dst_col[r] = out[r];
        }
    }
}

struct PleRewindVramAudit {
    uint64_t baseline_dc_bytes = 0;
    uint64_t rewind_dc_bytes   = 0;
    uint64_t prev_b_bytes      = 0;
    int64_t  saved_bytes       = 0;
};

inline PleRewindVramAudit compute_vram_audit(int dc_rows, int n_slots, int dim) noexcept {
    PleRewindVramAudit a{};
    if (dc_rows <= 0 || n_slots <= 0 || dim <= 0) return a;
    const uint64_t u_rows  = static_cast<uint64_t>(dc_rows);
    const uint64_t u_slots = static_cast<uint64_t>(n_slots);
    const uint64_t u_dim   = static_cast<uint64_t>(dim);
    const uint64_t hs      = static_cast<uint64_t>(kPleRewindHistDepth) * u_dim;
    a.baseline_dc_bytes = u_rows * hs * sizeof(float);
    a.rewind_dc_bytes   = u_rows * u_dim * sizeof(float);
    a.prev_b_bytes      = u_slots * hs * sizeof(float);
    a.saved_bytes       = static_cast<int64_t>(a.baseline_dc_bytes) -
                          static_cast<int64_t>(a.rewind_dc_bytes + a.prev_b_bytes);
    return a;
}

}  // namespace ple_history_rewind_ref
}  // namespace strata::agx
