#pragma once
// include/strata/agx/canonical_graph_collapse.hpp - Canonical uniform-width group bucketing,
// lock-free per-slot pad registry, and telemetry for STRATA_GRAPH_KEY_COLLAPSE=2 (default=0).
//
// Eliminates combinatorial deferred CUDA-graph capture explosions under ragged speculative
// verification (e.g. --spec-min-p pruning or mixed MTP/SAM lengths) by quantizing active
// decode-only group widths onto a minimal uniform ladder {2, 3, 4, 6}, masking pad rows to
// zero extra MoE expert loads inside VerifyMoeTruncDesc, and clamping verdict keep <= real_rows
// via an atomic (slot_id, anchor_pos)-keyed registry so zero pad rows ever enter KV or output.

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace strata::agx {

inline constexpr int kCanonicalMaxSlots = 64;
inline constexpr int kCanonicalLadder[4] = {2, 3, 4, 6};

struct CanonicalBucketResult {
    bool padded = false;      ///< true iff at least one active slot receives >= 1 pad row
    int  bucket_width = 0;    ///< uniform per-slot row width in {2, 3, 4, 6}, or 0 when fail-closed
    int  total_rows = 0;      ///< g_active * bucket_width when active, else 0
    int  pad_rows = 0;        ///< total pad rows appended across the group
};

struct CanonicalCollapseTelemetry {
    uint64_t canonical_groups_padded = 0;
    uint64_t canonical_pad_rows_total = 0;
    uint64_t canonical_unique_bkeys = 0;
    uint64_t canonical_unique_dkeys = 0;
};

/// Quantize a positive maximum real row width onto the minimal canonical ladder {2, 3, 4, 6}.
inline int canonical_quantize_width(int max_real) noexcept {
    if (max_real <= 2) return 2;
    if (max_real == 3) return 3;
    if (max_real == 4) return 4;
    return 6;
}

/// Plan a canonical uniform-width group bucket for `g_active` decode-only slots.
/// When `min_bucket_width > 0`, lifts the target width up to `canonical_quantize_width(min_bucket_width)`
/// whenever all slots and group caps safely fit (locking a group to a single steady-state shape from
/// Step 0 so low-draft warmup rounds never trigger a separate lower-width graph capture); falls back
/// seamlessly to `canonical_quantize_width(max_real)` if any slot is near context/cap limits.
/// Fails closed (returns `{}`) if:
///   - `g_active < 2`, `real_rows == nullptr`, `eff_group_cap <= 0`, or `pack_slot_cap <= 0`
///   - any slot has `real_rows[i] < 1` or `max_real > 6`
///   - `T_bucket > pack_slot_cap` or `g_active * T_bucket > eff_group_cap`
///   - `max_safe_rows != nullptr` and any slot has `T_bucket > max_safe_rows[i]`
inline CanonicalBucketResult plan_canonical_uniform_group_bucket(const int* real_rows,
                                                                 const int* max_safe_rows,
                                                                 int g_active,
                                                                 int eff_group_cap,
                                                                 int pack_slot_cap,
                                                                 int min_bucket_width = 0) noexcept {
    CanonicalBucketResult out{};
    if (real_rows == nullptr || g_active < 2 || eff_group_cap <= 0 || pack_slot_cap <= 0) {
        return out;
    }
    int max_real = 0;
    int sum_real = 0;
    for (int i = 0; i < g_active; ++i) {
        const int r = real_rows[i];
        if (r < 1) return out;
        if (r > max_real) max_real = r;
        sum_real += r;
    }
    if (max_real > 6) return out;

    auto fits = [&](int cand) noexcept -> bool {
        if (cand > pack_slot_cap) return false;
        if (g_active * cand > eff_group_cap) return false;
        if (max_safe_rows != nullptr) {
            for (int i = 0; i < g_active; ++i) {
                if (cand > max_safe_rows[i]) return false;
            }
        }
        return true;
    };

    const int base_bucket = canonical_quantize_width(max_real);
    int t_bucket = base_bucket;
    if (min_bucket_width > base_bucket) {
        const int clamped_min = (min_bucket_width > 6) ? 6 : min_bucket_width;
        const int target_bucket = canonical_quantize_width(clamped_min);
        if (target_bucket > base_bucket && fits(target_bucket)) {
            t_bucket = target_bucket;
        }
    }
    if (!fits(t_bucket)) return out;

    out.bucket_width = t_bucket;
    out.total_rows   = g_active * t_bucket;
    out.pad_rows     = out.total_rows - sum_real;
    out.padded       = (out.pad_rows > 0);
    return out;
}

/// Lock-free per-slot pad registry keyed by `(slot_id, anchor_pos = sl.p)`.
/// Records `{anchor_pos, real_rows, padded_rows}` when a slot is padded to canonical width.
void canonical_pad_record_slot_agx(int slot_id, int64_t anchor_pos, int real_rows, int padded_rows) noexcept;

/// Clear any active pad entry for `slot_id` (called before group packing and on slot reuse).
void canonical_pad_clear_slot_agx(int slot_id) noexcept;

/// Non-destructive query used by stage MoE truncation staging:
/// returns `min(real_rows, observed_n_rows)` iff `(slot_id, anchor_pos)` matches and `real_rows >= 1`,
/// otherwise returns `observed_n_rows`.
int canonical_pad_query_real_rows_agx(int slot_id, int64_t anchor_pos, int observed_n_rows) noexcept;

/// Destructive verdict-time query & clear:
/// returns `min(real_rows, observed_n_rows)` and atomically clears the entry on `(slot_id, anchor_pos)`
/// match so stale entries can never leak across slot reuse.
int canonical_pad_consume_real_rows_agx(int slot_id, int64_t anchor_pos, int observed_n_rows) noexcept;

/// Reset entire pad registry and telemetry counters (intended for unit tests).
void canonical_pad_reset_all_for_tests_agx() noexcept;

/// Atomic telemetry helpers and 1-shot activation logger.
void canonical_telemetry_note_group_padded_agx(int pad_rows) noexcept;
void canonical_telemetry_note_bkey_agx(bool deferred) noexcept;
CanonicalCollapseTelemetry canonical_telemetry_snapshot_agx() noexcept;
void canonical_log_mode2_once_agx(size_t cap) noexcept;

}  // namespace strata::agx
