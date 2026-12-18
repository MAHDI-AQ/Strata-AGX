// include/strata/program/piped_spec_cascade.hpp - opt-in Qwen4 piped speculation cascade.
//
// Pure, deterministic planner for:
//   - Confidence-gated ragged Piped-Suffix (STRATA_PIPED_LOOKUP / STRATA_PIPED_SUFFIX)
//     packing ragged sum(T_s) <= group_cap (never rectangular-padding non-matching slots)
//     and KV-preserving full-group SAM blk.40 draft-skip scheduling.
//   - Concurrency-adaptive piped MTP / SAM depth (STRATA_PIPED_MTP_ADAPTIVE_DEPTH):
//           c_active <= 4  -> pm_drafts = 3 (T=4), sam_k_suf = 5 (T=6)
//           c_active = 5..8 -> pm_drafts = 2 (T=3), sam_k_suf = 4 (T=5)
//           c_active >= 9  -> pm_drafts = 1 (T=2), sam_k_suf = 3 (T=4)
//
// Strictly guarded behind #ifdef STRATA_Q4_OPT at all inclusion sites; default-off (0).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace strata::program::piped_spec {

inline constexpr int kMaxRaggedGroupRows = 16;
inline constexpr int kDefaultMinSamLcs = 6;
inline constexpr int kDefaultMinSamChainDrafts = 3;
inline constexpr int kAdaptiveMaxMtpDrafts = 3;
inline constexpr int kAdaptiveMaxSamDrafts = 5;

/// Grace-pick stall timeout (ms) before cancelling a lagging slot's pending MTP drafts in a piped group.
/// Returns <= 0.0 when grace-pick must NOT cancel the slot's drafts:
///   - A solo active slot (`n_act <= 1`) blocks no sibling slot in its group; cancelling its own MTP chain
///     at 0.5 ms starves low-concurrency adaptive depth=3 (`c=1..4`) down to 0-draft decode.
///   - For multi-slot groups (`n_act >= 2`) under adaptive depth (`pm_drafts > 1`), scale the 0.5 ms
///     single-draft grace window proportionally so healthy multi-draft MTP chains complete cleanly.
inline double piped_grace_stall_threshold_ms(int n_act, int pm_drafts, bool adaptive_active) {
    if (n_act <= 1) return 0.0;
    if (adaptive_active && pm_drafts > 1) return 0.5 * (double) pm_drafts;
    return 0.5;
}

struct AdaptivePipedSchedule {
    int pm_drafts = 1;
    int sam_k_suf = 0;
    int max_slot_rows = 2;
};

/// Compute dynamic piped MTP depth and SAM draft ceiling from active batch concurrency `c_active`
/// and active decode slots in the current group `g_active`, strictly bounded by `group_cap`.
inline AdaptivePipedSchedule compute_adaptive_piped_schedule(int c_active,
                                                             int g_active,
                                                             int base_pm_drafts,
                                                             int max_mtp_drafts,
                                                             int max_suf_drafts,
                                                             int group_cap,
                                                             bool adaptive_depth_on,
                                                             bool ragged_suffix_on) {
    AdaptivePipedSchedule out;
    const int g_act = std::max(1, g_active);
    const int cap = std::max(1, group_cap);
    const int mtp_lim = std::max(0, std::min(max_mtp_drafts, cap - 1));
    const int suf_lim = ragged_suffix_on ? std::max(0, std::min(max_suf_drafts, cap - 1)) : 0;

    int target_pm = std::max(1, base_pm_drafts);
    int target_suf = 3;
    if (adaptive_depth_on) {
        if (c_active <= 4) {
            target_pm = 3;
            target_suf = 5;
        } else if (c_active <= 8) {
            target_pm = 2;
            target_suf = 4;
        } else {
            target_pm = 1;
            target_suf = 3;
        }
    }

    // Keep every active slot in this group within group_cap even under skewed slot placement.
    const int fair_slot_drafts = std::max(0, (cap / g_act) - 1);
    out.pm_drafts = std::min({target_pm, mtp_lim, fair_slot_drafts});
    out.sam_k_suf = ragged_suffix_on ? std::min(target_suf, suf_lim) : 0;
    out.max_slot_rows = std::min(cap, std::max(1 + out.pm_drafts, 1 + out.sam_k_suf));
    return out;
}

/// Confidence gate for ragged Piped-Suffix: require LCS >= max(6, min_lcs) AND at least
/// min(min_chain_drafts, room) continuation tokens so noisy short trigram hits never widen a slot.
inline bool is_confident_piped_sam_hit(int lk_n, int lk_m, int room, int min_chain_drafts, int min_lcs) {
    if (room <= 0 || lk_n <= 0) return false;
    const int req_lcs = std::max(kDefaultMinSamLcs, min_lcs);
    const int req_k = std::min(std::max(1, min_chain_drafts), room);
    return lk_m >= req_lcs && lk_n >= req_k;
}

struct RaggedSlotInput {
    int slot_id = 0;
    bool active = false;
    bool rd_on = false;
    bool stop = false;
    int room = 0;       ///< max draft tokens allowed by max_new / hold / max_context
    bool mtp_ready = false;
    int mtp_n = 0;      ///< available MTP draft count in sl.draft[]
    bool sam_hit = false;
    int sam_n = 0;      ///< available SAM/lookup draft count in sl.lk_tok[]
    int sam_lcs = 0;
};

struct RaggedSlotDecision {
    int total_rows = 0;   ///< T_s: 0 if inactive/rd_on, else 1 + draft_count
    int draft_count = 0;
    bool use_sam = false;
};

struct RaggedGroupPlan {
    static constexpr int kMaxGroupSlots = 16;
    RaggedSlotDecision slots[kMaxGroupSlots]{};
    int n_slots = 0;
    int active_slots = 0;
    int total_rows = 0;   ///< M_grp = sum T_s <= group_cap
    int sam_slots = 0;
    bool all_active_sam = false;
};

/// Pack ragged per-slot row counts for one pipelined group:
///   - Non-matching slots stay strictly at T_s = 1 + min(mtp_n, eff_pm_drafts, room) (NEVER rectangular-padded!).
///   - Confident SAM-matching slots expand up to T_s = 1 + min(sam_n, eff_sam_k, room, per_slot_cap - 1)
///     within the remaining group_cap budget (sum T_s <= group_cap).
inline RaggedGroupPlan pack_ragged_piped_group(const RaggedSlotInput* in,
                                               int n_slots,
                                               int eff_pm_drafts,
                                               int eff_sam_k,
                                               int group_cap,
                                               int per_slot_cap,
                                               bool ragged_suffix_on) {
    RaggedGroupPlan plan;
    const int n = std::min(std::max(0, n_slots), RaggedGroupPlan::kMaxGroupSlots);
    const int cap = std::max(1, group_cap);
    const int slot_cap = std::max(1, std::min(per_slot_cap, cap));
    plan.n_slots = n;

    int sum_base = 0;
    for (int i = 0; i < n; ++i) {
        if (!in[i].active || in[i].rd_on) continue;
        ++plan.active_slots;
        const int r_lim = in[i].stop ? 0 : std::max(0, std::min(in[i].room, slot_cap - 1));
        const int base_mtp = (!in[i].stop && in[i].mtp_ready)
                                 ? std::min({std::max(0, in[i].mtp_n), std::max(0, eff_pm_drafts), r_lim})
                                 : 0;
        plan.slots[i].draft_count = base_mtp;
        plan.slots[i].total_rows = 1 + base_mtp;
        plan.slots[i].use_sam = false;
        sum_base += plan.slots[i].total_rows;
    }

    // Defensive fair trim if base MTP rows ever exceed group_cap.
    while (sum_base > cap) {
        int best_i = -1;
        int best_d = 0;
        for (int i = 0; i < n; ++i) {
            if (plan.slots[i].draft_count > best_d) {
                best_d = plan.slots[i].draft_count;
                best_i = i;
            }
        }
        if (best_i < 0) break;
        --plan.slots[best_i].draft_count;
        --plan.slots[best_i].total_rows;
        --sum_base;
    }

    int budget = std::max(0, cap - sum_base);
    if (ragged_suffix_on && eff_sam_k > 0) {
        // Pass 2a: Prioritize slots whose blk.40 was skipped (!mtp_ready) so they receive SAM drafts first.
        for (int pass = 0; pass < 2; ++pass) {
            for (int i = 0; i < n; ++i) {
                if (!in[i].active || in[i].rd_on || in[i].stop || !in[i].sam_hit) continue;
                const bool skipped_slot = !in[i].mtp_ready;
                if ((pass == 0) != skipped_slot) continue;
                const int r_lim = std::max(0, std::min(in[i].room, slot_cap - 1));
                const int want_sam = std::min({std::max(0, in[i].sam_n), eff_sam_k, r_lim});
                if (want_sam <= 0) continue;
                const int cur_d = plan.slots[i].draft_count;
                if (want_sam > cur_d) {
                    const int grant = std::min(want_sam - cur_d, budget);
                    if (grant > 0 || cur_d > 0) {
                        plan.slots[i].use_sam = true;
                        plan.slots[i].draft_count = cur_d + grant;
                        plan.slots[i].total_rows = 1 + plan.slots[i].draft_count;
                        budget -= grant;
                    }
                } else if (want_sam == cur_d && cur_d > 0) {
                    // Exact confident SAM match (LCS >= 6) beats autoregressive MTP at equal width.
                    plan.slots[i].use_sam = true;
                }
            }
        }
    }

    int total = 0;
    int need_drafts = 0;
    int sam_cnt = 0;
    for (int i = 0; i < n; ++i) {
        if (!in[i].active || in[i].rd_on) continue;
        total += plan.slots[i].total_rows;
        if (!in[i].stop && in[i].room > 0) ++need_drafts;
        if (plan.slots[i].use_sam) ++sam_cnt;
    }
    plan.total_rows = total;
    plan.sam_slots = sam_cnt;
    plan.all_active_sam = (need_drafts > 0 && sam_cnt == need_drafts);
    return plan;
}

/// Return true iff ALL active decode slots in the group have confident SAM/lookup drafts for the
/// next round (and no slot needs blk.40 catchup for in-slot prompt reading), allowing a full
/// CUDA1 blk.40 GPU launch skip for this group.
inline bool should_skip_group_blk40(const RaggedSlotInput* in,
                                    int n_slots,
                                    bool ragged_suffix_on,
                                    bool has_slot_read_ended) {
    if (!ragged_suffix_on || has_slot_read_ended) return false;
    int active_decode = 0;
    int need_drafts = 0;
    int confident_sam = 0;
    for (int i = 0; i < n_slots; ++i) {
        if (!in[i].active) continue;
        if (in[i].rd_on) return false;
        ++active_decode;
        if (in[i].stop || in[i].room <= 0) continue;
        ++need_drafts;
        if (!in[i].sam_hit) return false;
        ++confident_sam;
    }
    return active_decode > 0 && need_drafts > 0 && confident_sam == need_drafts;
}

/// Return true iff every active slot in a skipped group has a valid accepted row count
/// `1 <= keep <= drafter_max_t`, so KV-only `record_front` catch-up can populate every accepted
/// `blk.40` KV cell without leaving unwritten holes or exceeding the drafter's row capacity.
inline bool can_kv_catchup_group(const int* keep_rows,
                                 const bool* active,
                                 const int* drafter_max_t,
                                 int n_slots) {
    int n_act = 0;
    for (int i = 0; i < n_slots; ++i) {
        if (!active[i]) continue;
        ++n_act;
        if (keep_rows[i] < 1 || keep_rows[i] > drafter_max_t[i]) return false;
    }
    return n_act > 0;
}

/// Cap STRATA_SLOT_READ_WIDE / STRATA_SLOT_READ_AHEAD rows strictly by the per-slot drafter
/// capacity (`pm_drafter_rows() <= kVerifyNarrowT`) so `slot_mtp_rows[b]` and `MtpDrafter::max_t_`
/// can never overflow even when ragged/adaptive packing widens `group_cap` to 16.
inline int wide_slot_read_cap(int group_cap, int drafter_rows) {
    return std::max(1, std::min(group_cap, drafter_rows));
}

enum class BadmitSamReuseAction {
    kResetAndRebuild = 0,
    kReusePrefix = 1,
    kTruncateToPfx = 2,
};

/// Reconcile a slot's SuffixDrafter history `h[0..h_len)` with a BADMIT prompt `all[0..n_all)`
/// whose matched KV prefix length is `pfx`. Handles both forward continuation (`h_len <= n_all`
/// with exact match) and multi-turn checkpoint rewinds where `pfx < h_len <= n_all` (for example
/// stripping Turn 1 thinking tokens before appending a longer Turn 2 prompt) via `truncate_to(pfx)`.
template <typename AllT, typename HashStepFn>
inline BadmitSamReuseAction plan_badmit_sam_reuse(bool sam_528k,
                                                  bool sfx_epoch,
                                                  const int32_t* h,
                                                  size_t h_len,
                                                  const AllT* all,
                                                  size_t n_all,
                                                  size_t pfx,
                                                  uint64_t sx_hash64,
                                                  uint64_t slot_ids_hash64,
                                                  HashStepFn step_hash64) {
    bool reuse = false;
    if (h_len > 0 && h_len <= n_all) {
        if (sfx_epoch || sam_528k) {
            if (h_len == pfx && sx_hash64 == slot_ids_hash64) {
                reuse = true;
            } else {
                uint64_t th = 0;
                for (size_t hi = 0; hi < h_len; ++hi) th = step_hash64(th, (int32_t) all[hi]);
                reuse = (th == sx_hash64);
            }
        } else {
            reuse = true;
            for (size_t hi = 0; hi < h_len; ++hi) {
                if (h[hi] != (int32_t) all[hi]) { reuse = false; break; }
            }
        }
    }
    if (reuse) return BadmitSamReuseAction::kReusePrefix;
    if (sam_528k && pfx > 0 && h_len > pfx && pfx <= n_all) {
        bool pfx_ok = true;
        for (size_t hi = 0; hi < pfx; ++hi) {
            if (h[hi] != (int32_t) all[hi]) { pfx_ok = false; break; }
        }
        if (pfx_ok) return BadmitSamReuseAction::kTruncateToPfx;
    }
    return BadmitSamReuseAction::kResetAndRebuild;
}

}  // namespace strata::program::piped_spec
