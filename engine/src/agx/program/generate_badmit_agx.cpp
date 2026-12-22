// src/agx/program/generate_badmit_agx.cpp - Strata-AGX Lane C Interactive Scheduler, BADMIT,
// Piped Grace Fix, and 528K Lazy SAM Epoch Table sidecar (A-09, A-13a, A-13b).
#include "strata/agx/dispatch_conv_mtp.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace strata::agx::lane_c {
namespace {

inline uint64_t hash6_ngram(const int32_t* p) noexcept {
    uint64_t h = 14695981039346656037ULL;
    for (int i = 0; i < 6; ++i) {
        h ^= static_cast<uint32_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h == 0 ? 1ULL : h;
}

}  // namespace

// ============================================================================
// Critical single-GPU BADMIT draft_ready guard (c33e838f0)
// ============================================================================

int generate_batch_mtp_extra_rows(bool batch_mtp, bool draft_ready) noexcept {
    return (batch_mtp && draft_ready) ? 1 : 0;
}

// ============================================================================
// A-13a: piped_grace_stall_threshold_ms (+28.7% c=1 fix)
// ============================================================================

double generate_piped_grace_stall_threshold_ms(int n_act, int pm_drafts, bool adaptive_active) noexcept {
    if (n_act <= 1) return 0.0;
    if (adaptive_active && pm_drafts > 1) return 0.5 * static_cast<double>(pm_drafts);
    return 0.5;
}

int generate_piped_mtp_adaptive_drafts(int c_active,
                                       int g_active,
                                       int base_pm_drafts,
                                       int max_mtp_drafts,
                                       int group_cap) noexcept {
    const int g_act = std::max(1, g_active);
    const int cap = std::max(1, group_cap);
    const int mtp_lim = std::max(0, std::min(max_mtp_drafts, cap - 1));
    int target_pm = std::max(1, base_pm_drafts);
    if (c_active <= 4) {
        target_pm = 3;
    } else if (c_active <= 8) {
        target_pm = 2;
    } else {
        target_pm = 1;
    }
    const int fair_slot_drafts = std::max(0, (cap / g_act) - 1);
    return std::max(0, std::min({target_pm, mtp_lim, fair_slot_drafts}));
}

PipedSpecSchedule generate_compute_piped_spec_schedule(int c_active,
                                                       int g_active,
                                                       int base_pm_drafts,
                                                       int max_mtp_drafts,
                                                       int max_suf_drafts,
                                                       int group_cap,
                                                       bool adaptive_depth_on,
                                                       bool ragged_suffix_on) noexcept {
    PipedSpecSchedule out{};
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

    const int fair_slot_drafts = std::max(0, (cap / g_act) - 1);
    out.pm_drafts = std::min({target_pm, mtp_lim, fair_slot_drafts});
    out.sam_k_suf = ragged_suffix_on ? std::min(target_suf, suf_lim) : 0;
    out.max_slot_rows = std::min(cap, std::max(1 + out.pm_drafts, 1 + out.sam_k_suf));
    return out;
}

bool generate_is_confident_piped_sam_hit(int lk_n,
                                         int lk_m,
                                         int room,
                                         int min_chain_drafts,
                                         int min_lcs) noexcept {
    if (room <= 0 || lk_n <= 0) return false;
    const int req_lcs = std::max(6, min_lcs);
    const int req_k = std::min(std::max(1, min_chain_drafts), room);
    return lk_m >= req_lcs && lk_n >= req_k;
}

// ============================================================================
// A-09: Interactive Scheduler (PICK_SLOT_GROUP_SPREAD, HRRN, INTERLEAVE_AGED, BADMIT)
// ============================================================================

int generate_pick_slot_interactive(const std::vector<InteractiveSlotCandidate>& candidates,
                                   int n_groups,
                                   int last_group,
                                   uint64_t step_tick) {
    if (candidates.empty()) return -1;
    const auto& f = flags();

    // Count active slots per group for group-spread tie-breaking.
    const int ng = std::max(1, n_groups);
    std::vector<int> group_load(static_cast<size_t>(ng), 0);
    for (const auto& c : candidates) {
        if (c.active && c.group >= 0 && c.group < ng) {
            ++group_load[static_cast<size_t>(c.group)];
        }
    }

    int best_slot = -1;
    double best_score = -std::numeric_limits<double>::infinity();

    for (const auto& c : candidates) {
        if (!c.ready || c.slot < 0) continue;

        double score = 0.0;
        if (f.sched_hrrn) {
            // Highest Response Ratio Next: R = (wait + service) / service.
            const double svc = std::max(1.0, c.est_service_ms);
            score += (c.wait_ms + svc) / svc;
        }
        if (f.interleave_aged) {
            // Prevent starvation of aged requests on alternate ticks.
            const bool aged_turn = ((step_tick & 1ULL) != 0ULL);
            const double age_boost = static_cast<double>(c.age_steps) * (aged_turn ? 2.0 : 0.25);
            score += age_boost;
        }
        if (f.pick_slot_group_spread && c.group >= 0 && c.group < ng) {
            // Prefer least-loaded group, breaking ties away from last_group.
            score -= static_cast<double>(group_load[static_cast<size_t>(c.group)]) * 100.0;
            if (c.group != last_group) score += 0.5;
        }

        if (best_slot < 0 || score > best_score || (score == best_score && c.slot < best_slot)) {
            best_score = score;
            best_slot = c.slot;
        }
    }
    return best_slot;
}

bool generate_badmit_admit_check(int cohort_slots,
                                 int64_t max_slot_delta,
                                 int64_t max_slot_total,
                                 const BadmitCohortBudget& budget,
                                 std::string& reason) {
    if (cohort_slots <= 0) {
        reason = "badmit: empty cohort";
        return false;
    }
    if (cohort_slots > budget.max_slots) {
        reason = "badmit: cohort exceeds max_slots";
        return false;
    }
    const int64_t delta_cap = (flags().badmit_max_delta > 0) ? flags().badmit_max_delta : budget.max_delta_tokens;
    if (delta_cap > 0 && max_slot_delta > delta_cap) {
        reason = "badmit: max_slot_delta exceeds cap";
        return false;
    }
    if (budget.max_context > 0 && max_slot_total > budget.max_context) {
        reason = "badmit: prompt exceeds max_context";
        return false;
    }
    return true;
}

// ============================================================================
// A-13b: 528K Lazy SAM / O(1)-Clear Epoch Table
// ============================================================================

LazySam528kEpochTable::LazySam528kEpochTable() : table_(kTableSize) {
    hist_.reserve(4096);
}

void LazySam528kEpochTable::clear_o1() noexcept {
    hist_.clear();
    if (++epoch_ == 0u) {
        for (auto& e : table_) e.epoch = 0u;
        epoch_ = 1u;
    }
}

void LazySam528kEpochTable::append(const int32_t* tokens, size_t n) {
    if (tokens == nullptr || n == 0) return;
    const size_t old_n = hist_.size();
    const size_t room = (old_n < kMaxTokens528K) ? (kMaxTokens528K - old_n) : 0;
    const size_t take = std::min(n, room);
    if (take == 0) return;
    hist_.insert(hist_.end(), tokens, tokens + take);

    const size_t start = (old_n >= 6) ? (old_n - 6) : 0;
    for (size_t i = start; i + 6 < hist_.size(); ++i) {
        const uint64_t key = hash6_ngram(hist_.data() + i);
        const size_t slot = static_cast<size_t>(key) & kTableMask;
        table_[slot] = Entry{key, static_cast<uint32_t>(i + 6), epoch_};
    }
}

void LazySam528kEpochTable::truncate_to(size_t new_len) {
    if (new_len >= hist_.size()) return;
    std::vector<int32_t> kept(hist_.begin(), hist_.begin() + static_cast<std::ptrdiff_t>(new_len));
    clear_o1();
    if (!kept.empty()) append(kept.data(), kept.size());
}

int LazySam528kEpochTable::propose(int max_k, int32_t* out_tokens, int* out_match_len) const {
    if (out_match_len) *out_match_len = 0;
    if (max_k <= 0 || out_tokens == nullptr || hist_.size() < 7) return 0;

    const size_t n = hist_.size();
    const uint64_t key = hash6_ngram(hist_.data() + (n - 6));
    const size_t slot = static_cast<size_t>(key) & kTableMask;
    const Entry& e = table_[slot];
    if (e.epoch != epoch_ || e.key != key || e.pos == 0 || e.pos >= n) return 0;

    // Verify exact 6-gram match and measure full backward match length.
    const size_t end_pos = static_cast<size_t>(e.pos);
    if (end_pos < 6) return 0;
    for (size_t j = 0; j < 6; ++j) {
        if (hist_[end_pos - 6 + j] != hist_[n - 6 + j]) return 0;
    }
    int match_len = 6;
    while (static_cast<size_t>(match_len) < end_pos &&
           static_cast<size_t>(match_len) < n &&
           match_len < 64 &&
           hist_[end_pos - 1 - static_cast<size_t>(match_len)] == hist_[n - 1 - static_cast<size_t>(match_len)]) {
        ++match_len;
    }

    const int avail = static_cast<int>(std::min<size_t>(static_cast<size_t>(max_k), n - end_pos));
    for (int i = 0; i < avail; ++i) {
        out_tokens[i] = hist_[end_pos + static_cast<size_t>(i)];
    }
    if (out_match_len) *out_match_len = match_len;
    return avail;
}

}  // namespace strata::agx::lane_c
