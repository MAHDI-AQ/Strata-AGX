// The batch window's row layout (include/strata/core/batch_rows.hpp): plain one-row slots, a slot's contiguous group of
// proposed rows (--batch-mtp), and the hand-off capacity of a layer split's stages.  Header-only, CPU.
#include "strata/core/batch_rows.hpp"

#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}
const char* run(const int* rows, const long long* p, int S, int n_slots, int max_t, int hbase, bool handoff) {
    int64_t pos[8];
    for (int t = 0; t < S; ++t) pos[t] = p[t];
    return strata::core::batch_rows_error(rows, S, pos, n_slots, max_t, hbase, handoff, 8);
}
}  // namespace

int main() {
    using strata::core::batch_rows_error;
    // plain batch: one row per slot, any positions
    {
        const int rows[] = {0, 1, 2};
        const long long pos[] = {10, 500, 3};
        check(run(rows, pos, 3, 3, 8, 0, false) == nullptr, "one row per slot");
        check(run(rows, pos, 3, 3, 8, 0, true) == nullptr, "one row per slot through the hand-off");
    }
    // --batch-mtp: a slot's two rows at consecutive positions; also on a layer split (S > slots)
    {
        const int rows[] = {1, 1, 0, 0};
        const long long pos[] = {40, 41, 7, 8};
        check(run(rows, pos, 4, 2, 8, 0, false) == nullptr, "two rows per slot, one stage");
        check(run(rows, pos, 4, 2, 8, 0, true) == nullptr, "two rows per slot across a layer split (S > slots)");
    }
    // eight rows = four slots of two: the whole hand-off
    {
        const int rows[] = {0, 0, 1, 1, 2, 2, 3, 3};
        const long long pos[] = {1, 2, 5, 6, 9, 10, 20, 21};
        check(run(rows, pos, 8, 4, 8, 0, true) == nullptr, "eight rows fill the hand-off");
        check(run(rows, pos, 8, 4, 8, 1, true) != nullptr, "a group past the hand-off's end");
        check(run(rows, pos, 8, 4, 8, 1, false) == nullptr, "no hand-off: the base does not bound the rows");
    }
    // refused layouts
    {
        const int rows[] = {0, 1, 0};
        const long long pos[] = {5, 9, 6};
        check(run(rows, pos, 3, 2, 8, 0, false) != nullptr, "a slot's rows must be contiguous");
    }
    {
        const int rows[] = {0, 0};
        const long long pos[] = {5, 7};
        check(run(rows, pos, 2, 1, 8, 0, false) != nullptr, "a slot's rows need consecutive positions");
    }
    {
        const int rows[] = {0, 2};
        const long long pos[] = {5, 7};
        check(run(rows, pos, 2, 2, 8, 0, false) != nullptr, "a slot past the slots held");
        const int neg[] = {-1};
        const long long p1[] = {1};
        check(run(neg, p1, 1, 2, 8, 0, false) != nullptr, "a negative slot");
    }
    {
        const int rows[] = {0, 0, 0};
        const long long pos[] = {1, 2, 3};
        check(run(rows, pos, 3, 1, 2, 0, false) != nullptr, "more rows than the window holds");
        check(run(rows, pos, 0, 1, 8, 0, false) != nullptr, "an empty window");
        check(run(rows, pos, 3, 1, 8, -1, false) != nullptr, "a negative hand-off base");
        check(run(rows, pos, 3, 1, 8, 0, false) == nullptr, "three rows of one slot are a group");
    }
    // signed-overflow guard and explicit S > max_t / hbase + S > handoff_rows checks
    {
        const int rows1[] = {0};
        const int64_t pos1[] = {10};
        const char* ov1 = batch_rows_error(rows1, 1, pos1, 4, 8, INT_MAX, true, 8);
        check(ov1 != nullptr && std::strcmp(ov1, "verify: batch rows out of range (init_slots)") == 0,
              "hbase=INT_MAX + S=1 overflow must be rejected with exact message");
        const int rows4[] = {0, 0, 0, 0};
        const int64_t pos4[] = {10, 11, 12, 13};
        check(batch_rows_error(rows4, 4, pos4, 4, 8, INT_MAX - 2, true, 16) != nullptr,
              "hbase=INT_MAX-2 + S=4 overflow must be rejected");
        check(batch_rows_error(rows1, 1, pos1, 4, 8, INT_MAX, false, 8) == nullptr,
              "no hand-off: INT_MAX base is ignored");

        // Exact M-V2 failure bounds: S=10 > max_t=8, hbase=8 + S=10 > handoff_rows=16
        const int rows10[] = {2, 2, 2, 2, 2, 2, 3, 3, 3, 3};
        const int64_t pos10[] = {1, 2, 3, 4, 5, 6, 10, 11, 12, 13};
        const char* mv2 = batch_rows_error(rows10, 10, pos10, 4, 8, 8, true, 16);
        check(mv2 != nullptr && std::strcmp(mv2, "verify: batch rows out of range (init_slots)") == 0,
              "S=10 > max_t=8 rejected with exact message");
        check(batch_rows_error(rows10, 9, pos10, 4, 16, 8, true, 16) != nullptr,
              "hbase=8 + S=9 > handoff_rows=16 rejected even when S <= max_t");
    }
    // non-ragged piped MTP later_rows & clamping regression (w_lk=true, w_n=3, n_drafts=1, piped_suffix=true)
    {
        using strata::core::PipedSlotPlan;
        using strata::core::piped_clamp_slot_drafts;
        using strata::core::piped_later_planned_rows;
        using strata::core::piped_slot_planned_drafts;
        using strata::core::piped_suffix_room;

        const int64_t max_ctx = 4096;
        PipedSlotPlan slots[2]{};
        // Slot 0 (b=2): MTP window with w_n=1, piped_suffix eligible (!w_lk)
        slots[0].active = true;
        slots[0].w_lk = false;
        slots[0].w_n = 1;
        slots[0].slot_limit = 512;
        slots[0].produced = 10;
        slots[0].pos = 100;
        // Slot 1 (b=3): lookup window with w_lk=true, w_n=3 (4 planned rows; MTP n_drafts was only 1)
        slots[1].active = true;
        slots[1].w_lk = true;
        slots[1].w_n = 3;
        slots[1].slot_limit = 512;
        slots[1].produced = 10;
        slots[1].pos = 200;

        const int group_cap = 8;
        const int hbase = 8;
        const int hrows = 16;
        const int row_budget = group_cap < (hrows - hbase) ? group_cap : (hrows - hbase);

        int rows[16]{};
        int64_t pos[16]{};
        int S = 0;

        // Slot 0
        int later_active0 = 0;
        const int later_rows0 = piped_later_planned_rows(slots, 2, 0, max_ctx, &later_active0);
        check(later_active0 == 1 && later_rows0 == 4,
              "later_rows uses later lookup slot w_n=3 (4 rows), not stale n_drafts=1");
        rows[S] = 2; pos[S] = slots[0].pos; ++S;
        const int nd0_plan = piped_slot_planned_drafts(slots[0].stop, slots[0].w_n, slots[0].slot_limit,
                                                       slots[0].produced, max_ctx, slots[0].pos);
        const int nd0 = piped_clamp_slot_drafts(nd0_plan, S, row_budget, later_active0);
        check(nd0 == 1, "slot 0 emits planned draft");
        for (int j = 0; j < nd0; ++j) { rows[S] = 2; pos[S] = slots[0].pos + 1 + j; ++S; }
        const int sfx_room0 = piped_suffix_room(slots[0].w_lk, S, row_budget, later_rows0);
        check(sfx_room0 == 2, "slot 0 suffix room leaves 4 rows for slot 1 (cap 8 - 2 - 4 = 2)");
        for (int j = 0; j < sfx_room0; ++j) { rows[S] = 2; pos[S] = slots[0].pos + 1 + nd0 + j; ++S; }

        // Slot 1
        int later_active1 = 0;
        const int later_rows1 = piped_later_planned_rows(slots, 2, 1, max_ctx, &later_active1);
        check(later_active1 == 0 && later_rows1 == 0, "last slot has 0 later rows");
        rows[S] = 3; pos[S] = slots[1].pos; ++S;
        const int nd1_plan = piped_slot_planned_drafts(slots[1].stop, slots[1].w_n, slots[1].slot_limit,
                                                       slots[1].produced, max_ctx, slots[1].pos);
        const int nd1 = piped_clamp_slot_drafts(nd1_plan, S, row_budget, later_active1);
        check(nd1 == 3, "slot 1 keeps all 3 lookup drafts without overflowing group_cap");
        for (int j = 0; j < nd1; ++j) { rows[S] = 3; pos[S] = slots[1].pos + 1 + j; ++S; }
        check(piped_suffix_room(slots[1].w_lk, S, row_budget, later_rows1) == 0,
              "lookup window (w_lk=true) never chains piped_suffix");
        check(S == 8 && hbase + S <= hrows, "M-V2 group stays within S<=8 and hbase+S<=16");
        check(batch_rows_error(rows, S, pos, 4, group_cap, hbase, true, hrows) == nullptr,
              "M-V2 planned layout passes batch_rows_error");

        // Later reading slot (rd_on=true, w_rd=3) also counts 1 + w_rd = 4 rows
        PipedSlotPlan rd_slots[2]{};
        rd_slots[0] = slots[0];
        rd_slots[1].active = true;
        rd_slots[1].rd_on = true;
        rd_slots[1].w_rd = 3;
        check(piped_later_planned_rows(rd_slots, 2, 0, max_ctx) == 4,
              "later reading slot counts 1 + w_rd rows");

        // Oversized w_n is clamped to reserve 1 target row per remaining active slot
        check(piped_clamp_slot_drafts(7, 1, 8, 2) == 5,
              "clamp reserves 1 row per later active slot (8 - 1 - 2 = 5)");
        check(piped_clamp_slot_drafts(3, 7, 8, 1) == 0,
              "clamp returns 0 when only later active target rows fit");
    }
    if (failures != 0) return EXIT_FAILURE;
    std::printf("batch_rows_test: ok\n");
    return EXIT_SUCCESS;
}
