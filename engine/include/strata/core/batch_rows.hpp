#pragma once
// The row layout of a batch window (Verifier::stage_batch), as pure logic so a CPU test can pin it down.
//
// A batch window carries S rows, each a token of one slot.  A slot owns one row (plain --batch) or a contiguous group
// of rows at consecutive positions (--batch-mtp: the slot's current token and its MTP proposal; a layer split's every
// stage sees the same layout).  The rows travel between the stages of a layer split in hand-off buffers of
// `handoff_rows` rows, the window's group starting at row `hbase`.

#include <cstdint>

namespace strata::core {

/// nullptr when the layout is valid, else why not.  `rows[t]` is row t's slot, `pos[t]` its position.  `n_slots`: the
/// slots the verifier holds; `max_t`: its window capacity; `via_handoff`: the stage hands its rows on or takes them from
/// another stage (a layer split), so [hbase, hbase + S) must fit the `handoff_rows` rows of the hand-off buffers.
inline const char* batch_rows_error(const int* rows, int S, const int64_t* pos, int n_slots, int max_t, int hbase,
                                    bool via_handoff, int handoff_rows) {
    if (S < 1 || S > max_t || hbase < 0 || (via_handoff && (int64_t) hbase + (int64_t) S > (int64_t) handoff_rows))
        return "verify: batch rows out of range (init_slots)";
    for (int t = 0; t < S; ++t) {
        if (rows[t] < 0 || rows[t] >= n_slots) return "verify: a batch row's slot is out of range";
        for (int u = 0; u < t - 1; ++u)
            if (rows[u] == rows[t] && rows[t - 1] != rows[t]) return "verify: a slot's proposed rows must be contiguous";
        if (t > 0 && rows[t] == rows[t - 1] && pos[t] != pos[t - 1] + 1)
            return "verify: proposed rows must have consecutive positions";
    }
    return nullptr;
}

/// Compact a window in place. source[i] is the old row of retained row i; the
/// predicate sees the slot and its row number within a contiguous run.
template<class Keep>
inline int batch_select_rows(int* rows, int32_t* tokens, int64_t* pos, int count, int* source, Keep keep) {
    int n = 0, first = 0, last = -1;
    for (int t = 0; t < count; ++t) {
        if (rows[t] != last) { last = rows[t]; first = t; }
        if (!keep(last, t - first)) continue;
        source[n] = t;
        rows[n] = last;
        tokens[n] = tokens[t];
        pos[n++] = pos[t];
    }
    return n;
}

/// A split handoff is three planes, not an array of row structs. Even dropping
/// just the last row moves bo and inj. Ordered source indices only move data
/// left; each individual move must support overlap.
template<class Move>
inline void batch_repack_handoff(int old_count, int count, const int* source, int64_t embd, int64_t hc, Move move) {
    int64_t offset = 0;
    const int64_t widths[] = {hc * embd, embd, hc};
    for (const int64_t width : widths) {
        for (int i = 0; i < count; ++i) {
            const int64_t dst = offset * count + i * width;
            const int64_t src = offset * old_count + source[i] * width;
            if (src != dst) move(dst, src, width);
        }
        offset += width;
    }
}

/// Planned row inputs for one slot in a non-ragged piped-MTP group.
struct PipedSlotPlan {
    bool active = false;
    bool rd_on = false;
    bool stop = false;
    bool w_lk = false;
    int w_rd = 0;
    int w_n = 0;
    int64_t slot_limit = 0;
    int64_t produced = 0;
    int64_t pos = 0;
};

/// Planned draft rows for one non-reading piped-MTP slot, matching the clamping used when emitting rows.
inline int piped_slot_planned_drafts(bool stop, int w_n, int64_t slot_limit, int64_t produced,
                                     int64_t max_context, int64_t pos) {
    if (stop || w_n <= 0) return 0;
    const int64_t cap_new = slot_limit - produced - 1;
    const int64_t cap_ctx = max_context - pos - 2;
    int64_t nd = (int64_t) w_n;
    if (cap_new < nd) nd = cap_new;
    if (cap_ctx < nd) nd = cap_ctx;
    return nd > 0 ? (int) nd : 0;
}

/// Planned total rows for one active piped-MTP slot (target token + planned read/draft rows).
inline int piped_slot_planned_rows(const PipedSlotPlan& s, int64_t max_context) {
    if (!s.active) return 0;
    if (s.rd_on) return 1 + (s.w_rd > 0 ? s.w_rd : 0);
    return 1 + piped_slot_planned_drafts(s.stop, s.w_n, s.slot_limit, s.produced, max_context, s.pos);
}

/// Total planned rows for active slots strictly after index `t` in a group of `gs` slots.
inline int piped_later_planned_rows(const PipedSlotPlan* slots, int gs, int t, int64_t max_context,
                                    int* later_active_out = nullptr) {
    int later_rows = 0;
    int later_active = 0;
    for (int u = t + 1; u < gs; ++u) {
        if (!slots[u].active) continue;
        ++later_active;
        later_rows += piped_slot_planned_rows(slots[u], max_context);
    }
    if (later_active_out != nullptr) *later_active_out = later_active;
    return later_rows;
}

/// Maximum extra rows (drafts or read rows) the current active slot may emit after its target token
/// without exceeding `row_budget` or starving any of the `later_active` remaining active slots
/// of their mandatory target row (1 row each).
inline int piped_clamp_slot_drafts(int planned_nd, int cur_rows_after_target, int row_budget,
                                   int later_active) {
    const int reserve = later_active > 0 ? later_active : 0;
    const int avail = row_budget - cur_rows_after_target - reserve;
    if (avail <= 0 || planned_nd <= 0) return 0;
    return planned_nd < avail ? planned_nd : avail;
}

/// Available suffix rows for a non-ragged piped-MTP slot (0 when the slot already uses lookup drafts).
inline int piped_suffix_room(bool w_lk, int cur_rows, int cap, int later_rows) {
    if (w_lk) return 0;
    const int room = cap - cur_rows - (later_rows > 0 ? later_rows : 0);
    return room > 0 ? room : 0;
}

}  // namespace strata::core
