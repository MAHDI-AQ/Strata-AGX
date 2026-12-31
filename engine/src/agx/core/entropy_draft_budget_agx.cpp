// src/agx/core/entropy_draft_budget_agx.cpp - Entropy-Gated Dynamic EAGLE / NEXTN Draft Allocator
// inside STRATA_SPEC_ROW_BUDGET & Static-Capacity CUDA Graph Buckets (`STRATA_ENTROPY_DRAFT_BUDGET=1`).

#include "strata/agx/entropy_draft_budget.hpp"
#include "strata/agx/env.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>

namespace strata::agx {
namespace {

struct MarginalCandidate {
    int slot_pos = 0;     ///< Index inside `slots[]` input array
    int slot_id = 0;
    int group_id = 0;
    int step_k = 1;       ///< 1..3
    float gain = 0.0f;
};

bool layout_matches(const GroupLayoutEntry& e,
                    const int* ids,
                    const uint8_t* rows,
                    int n) noexcept {
    if (e.n_active != n) return false;
    for (int i = 0; i < n; ++i) {
        if (e.slot_ids[i] != ids[i] || e.slot_rows[i] != rows[i]) return false;
    }
    return true;
}

bool layout_same_membership(const GroupLayoutEntry& e, const int* ids, int n) noexcept {
    if (e.n_active != n) return false;
    for (int i = 0; i < n; ++i) {
        if (e.slot_ids[i] != ids[i]) return false;
    }
    return true;
}

bool layout_is_feasible(const GroupLayoutEntry& e,
                        const int* max_rows_for_pos,
                        int n,
                        int group_cap,
                        int max_group_rows_budget) noexcept {
    if (e.n_active != n) return false;
    int sum = 0;
    for (int i = 0; i < n; ++i) {
        const int r = static_cast<int>(e.slot_rows[i]);
        if (r < 1 || r > max_rows_for_pos[i]) return false;
        sum += r;
    }
    return sum <= group_cap && sum <= max_group_rows_budget;
}

double layout_expected_tokens(const GroupLayoutEntry& e,
                              const float* alphas_for_pos,
                              int n,
                              float gamma) noexcept {
    double tot = 0.0;
    for (int i = 0; i < n; ++i) {
        const int d = std::max(0, static_cast<int>(e.slot_rows[i]) - 1);
        tot += expected_tokens_for_drafts(alphas_for_pos[i], d, gamma);
    }
    return tot;
}

// Mutex-guarded pointer to latest split-head BM=64 mapped host-pinned `[cap_t, 2]` (p_top1, H_bits) telemetry.
std::mutex& global_head_ent_mutex() noexcept {
    static std::mutex mu;
    return mu;
}
const float* g_head_ent_p1 = nullptr;
int g_head_ent_cap_t = 0;

}  // namespace

bool compute_top64_entropy_p1_cpu(const float* logits,
                                  const int32_t* ids,
                                  int k,
                                  int sentinel_id,
                                  float& p_top1_out,
                                  float& h_bits_out) noexcept {
    p_top1_out = 0.0f;
    h_bits_out = 6.0f;
    if (logits == nullptr || k <= 0) return false;
    const int n = std::min(k, kEntropyTopK);

    float max_v = -std::numeric_limits<float>::infinity();
    bool any_valid = false;
    for (int i = 0; i < n; ++i) {
        if (ids != nullptr && ids[i] >= sentinel_id) continue;
        const float v = logits[i];
        if (!std::isfinite(v)) continue;
        if (!any_valid || v > max_v) {
            max_v = v;
            any_valid = true;
        }
    }
    if (!any_valid || !std::isfinite(max_v)) return false;

    double w_sum = 0.0;
    double wd_sum = 0.0;
    for (int i = 0; i < n; ++i) {
        if (ids != nullptr && ids[i] >= sentinel_id) continue;
        const float v = logits[i];
        if (!std::isfinite(v)) continue;
        const double d = static_cast<double>(v) - static_cast<double>(max_v);
        if (d > -80.0) {
            const double w = std::exp(d);
            w_sum += w;
            wd_sum += w * d;
        }
    }
    if (!(w_sum > 0.0) || !std::isfinite(w_sum) || !std::isfinite(wd_sum)) return false;

    const double inv_z = 1.0 / w_sum;
    const double p1 = std::clamp(inv_z, 0.0, 1.0);
    const double h_bits = std::max(0.0, std::log2(w_sum) - (wd_sum * inv_z) * static_cast<double>(kEntropyInvLn2));
    p_top1_out = static_cast<float>(p1);
    h_bits_out = static_cast<float>(h_bits);
    return true;
}

float entropy_to_prior_alpha(float p_top1, float h_bits) noexcept {
    const float p1 = std::clamp(p_top1, 0.0f, 1.0f);
    const float h = std::max(0.0f, h_bits);
    const float a = 0.50f * p1 + 0.50f * std::exp(-0.55f * h);
    return std::clamp(a, 0.05f, 0.96f);
}

float marginal_gain_for_step(float alpha, int step_1based, float step_decay_gamma) noexcept {
    if (step_1based <= 0) return 0.0f;
    const float a = std::clamp(alpha, 0.0f, 0.99f);
    const float g = std::clamp(step_decay_gamma, 0.50f, 1.0f);
    float prod = 1.0f;
    float cur = a;
    for (int j = 1; j <= step_1based; ++j) {
        prod *= std::clamp(cur, 0.0f, 0.99f);
        cur *= g;
    }
    return prod;
}

double expected_tokens_for_drafts(float alpha, int drafts, float step_decay_gamma) noexcept {
    double total = 1.0;
    const int d = std::max(0, drafts);
    for (int k = 1; k <= d; ++k) {
        total += static_cast<double>(marginal_gain_for_step(alpha, k, step_decay_gamma));
    }
    return total;
}

int static_graph_bucket_rows(int rows, int group_cap) noexcept {
    const int cap = std::max(1, group_cap);
    if (rows <= 0) return 0;
    constexpr int kBuckets[] = {1, 2, 4, 6, 8, 12, 16, 18, 24, 32};
    for (int b : kBuckets) {
        if (b >= rows && b <= cap) return b;
    }
    return std::min(cap, rows);
}

int entropy_cliff_guard_row_cap(int g_active, int group_cap,
                                const EntropyCliffGuardContext& ctx) noexcept {
    const int cap = std::max(1, group_cap);
    if (g_active <= 1 || (ctx.wide_hc_unlock && ctx.t32_dense_exact_on)) {
        return cap;
    }
    const int cliff = ctx.t32_dense_exact_on ? kEntropyCliffGuardRows : kEntropyTightCliffRows;
    return std::max(g_active, std::min(cap, cliff));
}

EntropyDraftBudgetController::EntropyDraftBudgetController(const EntropyDraftConfig& cfg) noexcept
    : cfg_(cfg) {
    reset();
}

void EntropyDraftBudgetController::configure(const EntropyDraftConfig& cfg) noexcept {
    cfg_ = cfg;
    cfg_.max_group_layouts = std::clamp(cfg_.max_group_layouts, 1, kEntropyMaxCachedLayouts);
    cfg_.min_dwell_rounds = std::max(0, cfg_.min_dwell_rounds);
    cfg_.group_replan_cooldown = std::max(0, cfg_.group_replan_cooldown);
    cfg_.probe_interval_rounds = std::max(1, cfg_.probe_interval_rounds);
}

void EntropyDraftBudgetController::reset() noexcept {
    for (auto& st : slots_) {
        st = SlotEntropyTelemetry{};
        st.alpha_ema = cfg_.prior_alpha;
        st.fused_alpha = cfg_.prior_alpha;
    }
    for (auto& gc : group_caches_) {
        gc = GroupLayoutCache{};
    }
    total_graph_hits_ = 0;
    total_graph_misses_ = 0;
    total_blk40_skips_ = 0;
}

void EntropyDraftBudgetController::reset_slot(int slot_id, uint64_t req_gen) noexcept {
    if (slot_id < 0 || slot_id >= kEntropyMaxSlots) return;
    SlotEntropyTelemetry& st = slots_[static_cast<size_t>(slot_id)];
    st = SlotEntropyTelemetry{};
    st.req_gen = req_gen;
    st.initialized = true;
    st.alpha_ema = cfg_.prior_alpha;
    st.fused_alpha = cfg_.prior_alpha;
    st.tier = DraftEntropyTier::kProseLow;
}

void EntropyDraftBudgetController::ensure_slot_gen(SlotEntropyTelemetry& st, uint64_t req_gen) noexcept {
    if (!st.initialized || (req_gen != 0 && st.req_gen != req_gen)) {
        st = SlotEntropyTelemetry{};
        st.req_gen = req_gen;
        st.initialized = true;
        st.alpha_ema = cfg_.prior_alpha;
        st.fused_alpha = cfg_.prior_alpha;
        st.tier = DraftEntropyTier::kProseLow;
    }
}

void EntropyDraftBudgetController::recompute_fused_alpha(SlotEntropyTelemetry& st, float inst_h_jump) noexcept {
    const float a_ent = entropy_to_prior_alpha(st.p_top1_ema, st.h_bits_ema);
    if (st.has_entropy && st.has_alpha) {
        // Rapid regime shift (e.g. exiting </think> into code or entering <think>): lean strongly on live entropy.
        const float shift_damp = (inst_h_jump >= 0.85f) ? 0.25f : 1.0f;
        const float w_alpha = shift_damp * 0.55f * (st.n_obs_ema / (st.n_obs_ema + 2.0f));
        st.fused_alpha = std::clamp(w_alpha * st.alpha_ema + (1.0f - w_alpha) * a_ent, 0.05f, 0.96f);
    } else if (st.has_alpha) {
        st.fused_alpha = std::clamp(st.alpha_ema, 0.05f, 0.96f);
    } else if (st.has_entropy) {
        st.fused_alpha = a_ent;
    } else {
        st.fused_alpha = cfg_.prior_alpha;
    }
}

void EntropyDraftBudgetController::update_slot_tier(SlotEntropyTelemetry& st, bool allow_emergency_skip) noexcept {
    const DraftEntropyTier cur = st.tier;
    DraftEntropyTier want = cur;

    // 1. Check Tier 0 (high-entropy <think> skip blk.40) entry & exit with Schmitt deadband.
    const bool ent_high = st.has_entropy &&
                          (st.h_bits_ema >= cfg_.t0_enter_h || st.p_top1_ema <= cfg_.t0_enter_p1);
    const bool ent_emergency = allow_emergency_skip && st.has_entropy &&
                               (st.h_bits_last >= cfg_.t0_emergency_h && st.h_bits_ema >= cfg_.t0_enter_h);
    const bool ent_confirms_det = st.has_entropy &&
                                  (st.h_bits_ema <= cfg_.t3_exit_h && st.p_top1_ema >= cfg_.t3_exit_p1);
    const int eff_t0_rej = ent_confirms_det ? (cfg_.t0_consec_rejects + 2) : cfg_.t0_consec_rejects;
    const bool rej_high = (st.consec_rejects >= eff_t0_rej) ||
                          (!ent_confirms_det && st.has_alpha && st.alpha_ema <= cfg_.t0_enter_alpha &&
                           st.consec_rejects >= 2);

    if (cur == DraftEntropyTier::kSkipThink) {
        bool wake = false;
        if (st.has_entropy) {
            wake = (st.h_bits_ema <= cfg_.t0_exit_h && st.p_top1_ema >= cfg_.t0_exit_p1);
        } else {
            // Acceptance-only fallback: wake for a 1-draft probe every `probe_interval_rounds`.
            wake = (st.skip_rounds_no_ent >= cfg_.probe_interval_rounds) ||
                   (st.has_alpha && st.alpha_ema >= cfg_.t0_exit_alpha && st.consec_rejects == 0);
        }
        if (wake && st.dwell_rounds >= cfg_.min_dwell_rounds) {
            st.skip_rounds_no_ent = 0;
            // Fast-track directly to Tier 3 if entropy plummeted into deterministic code/JSON.
            if (st.has_entropy && st.h_bits_ema <= cfg_.t3_enter_h && st.p_top1_ema >= cfg_.t3_enter_p1) {
                want = DraftEntropyTier::kCodeDeterministic;
            } else if (st.fused_alpha >= cfg_.t2_enter_alpha) {
                want = DraftEntropyTier::kProseHigh;
            } else {
                want = DraftEntropyTier::kProseLow;
            }
        }
    } else if (ent_emergency || st.consec_rejects >= eff_t0_rej) {
        // Immediate downward protection: do not waste verify rows on runaway rejections / <think> spikes.
        want = DraftEntropyTier::kSkipThink;
    } else if (ent_high || rej_high) {
        if (st.dwell_rounds >= cfg_.min_dwell_rounds) {
            want = DraftEntropyTier::kSkipThink;
        }
    } else {
        // Active speculative tiers {1, 2, 3} with Schmitt deadbands and dwell protection.
        const bool can_switch = (st.dwell_rounds >= cfg_.min_dwell_rounds);
        const bool t3_enter = (st.consec_rejects == 0) &&
                              ((st.has_alpha && st.alpha_ema >= cfg_.t3_enter_alpha &&
                                (!st.has_entropy || st.h_bits_ema <= cfg_.t3_exit_h)) ||
                               (st.has_entropy && st.h_bits_ema <= cfg_.t3_enter_h && st.p_top1_ema >= cfg_.t3_enter_p1));
        const bool t3_stay = (ent_confirms_det && st.consec_rejects < eff_t0_rej) ||
                             ((st.consec_rejects < 2) &&
                              ((st.has_alpha && st.alpha_ema >= cfg_.t3_exit_alpha &&
                                (!st.has_entropy || st.h_bits_ema <= cfg_.t2_enter_h)) ||
                               (st.has_entropy && st.h_bits_ema <= cfg_.t3_exit_h && st.p_top1_ema >= cfg_.t3_exit_p1)));

        const bool t2_enter = (st.fused_alpha >= cfg_.t2_enter_alpha) ||
                              (st.has_entropy && st.h_bits_ema <= cfg_.t2_enter_h);
        const bool t2_stay = (st.fused_alpha >= cfg_.t2_exit_alpha) ||
                             (st.has_entropy && st.h_bits_ema <= cfg_.t2_exit_h);

        if (cur == DraftEntropyTier::kCodeDeterministic) {
            if (!t3_stay && (can_switch || (!ent_confirms_det && st.consec_rejects >= 2))) {
                want = t2_stay ? DraftEntropyTier::kProseHigh : DraftEntropyTier::kProseLow;
            }
        } else if (cur == DraftEntropyTier::kProseHigh) {
            if (t3_enter && can_switch) {
                want = DraftEntropyTier::kCodeDeterministic;
            } else if (!t2_stay && can_switch) {
                want = DraftEntropyTier::kProseLow;
            }
        } else {
            // cur == kProseLow
            if (t3_enter && can_switch) {
                want = DraftEntropyTier::kCodeDeterministic;
            } else if (t2_enter && can_switch) {
                want = DraftEntropyTier::kProseHigh;
            }
        }
    }

    if (want != cur) {
        st.tier = want;
        st.dwell_rounds = 0;
        ++st.tier_transitions;
    } else {
        ++st.dwell_rounds;
    }
}

void EntropyDraftBudgetController::observe_top64_stats(int slot_id, uint64_t req_gen,
                                                       float p_top1, float h_bits) noexcept {
    if (slot_id < 0 || slot_id >= kEntropyMaxSlots) return;
    if (!std::isfinite(p_top1) || !std::isfinite(h_bits)) {
        p_top1 = 0.0f;
        h_bits = 6.0f;
    }
    p_top1 = std::clamp(p_top1, 0.0f, 1.0f);
    h_bits = std::clamp(h_bits, 0.0f, 6.0f);

    SlotEntropyTelemetry& st = slots_[static_cast<size_t>(slot_id)];
    ensure_slot_gen(st, req_gen);

    const float prev_h = st.h_bits_ema;
    const float lam = std::clamp(cfg_.ema_lambda_entropy, 0.05f, 1.0f);
    if (!st.has_entropy) {
        st.p_top1_ema = p_top1;
        st.h_bits_ema = h_bits;
        st.has_entropy = true;
    } else {
        st.p_top1_ema = (1.0f - lam) * st.p_top1_ema + lam * p_top1;
        st.h_bits_ema = (1.0f - lam) * st.h_bits_ema + lam * h_bits;
    }
    st.p_top1_last = p_top1;
    st.h_bits_last = h_bits;
    const float h_jump = std::fabs(h_bits - prev_h);
    recompute_fused_alpha(st, h_jump);
    update_slot_tier(st, /*allow_emergency_skip=*/true);
}

void EntropyDraftBudgetController::observe_top64_logits(int slot_id, uint64_t req_gen,
                                                        const float* logits, const int32_t* ids,
                                                        int k, int sentinel_id) noexcept {
    float p1 = 0.0f;
    float hb = 6.0f;
    (void) compute_top64_entropy_p1_cpu(logits, ids, k, sentinel_id, p1, hb);
    observe_top64_stats(slot_id, req_gen, p1, hb);
}

void EntropyDraftBudgetController::observe_verdict(int slot_id, uint64_t req_gen,
                                                   int drafts_offered, int drafts_accepted,
                                                   bool has_top64, float p_top1, float h_bits) noexcept {
    if (slot_id < 0 || slot_id >= kEntropyMaxSlots) return;
    SlotEntropyTelemetry& st = slots_[static_cast<size_t>(slot_id)];
    ensure_slot_gen(st, req_gen);
    ++st.total_rounds;

    float h_jump = 0.0f;
    if (has_top64) {
        if (!std::isfinite(p_top1) || !std::isfinite(h_bits)) {
            p_top1 = 0.0f;
            h_bits = 6.0f;
        }
        p_top1 = std::clamp(p_top1, 0.0f, 1.0f);
        h_bits = std::clamp(h_bits, 0.0f, 6.0f);
        const float prev_h = st.h_bits_ema;
        const float lam_h = std::clamp(cfg_.ema_lambda_entropy, 0.05f, 1.0f);
        if (!st.has_entropy) {
            st.p_top1_ema = p_top1;
            st.h_bits_ema = h_bits;
            st.has_entropy = true;
        } else {
            st.p_top1_ema = (1.0f - lam_h) * st.p_top1_ema + lam_h * p_top1;
            st.h_bits_ema = (1.0f - lam_h) * st.h_bits_ema + lam_h * h_bits;
        }
        st.p_top1_last = p_top1;
        st.h_bits_last = h_bits;
        h_jump = std::fabs(h_bits - prev_h);
    }

    const int d = std::max(0, drafts_offered);
    const int a = std::clamp(drafts_accepted, 0, d);
    if (d > 0) {
        // Exact unbiased censored-geometric sufficient statistics:
        // observed Bernoulli trials = min(a + 1, d).
        const int n_obs = std::min(a + 1, d);
        const float decay = 1.0f - std::clamp(cfg_.ema_lambda_alpha, 0.05f, 1.0f);
        st.n_acc_ema = decay * st.n_acc_ema + static_cast<float>(a);
        st.n_obs_ema = decay * st.n_obs_ema + static_cast<float>(n_obs);
        st.alpha_ema = std::clamp(
            (st.n_acc_ema + cfg_.prior_weight * cfg_.prior_alpha) /
                (st.n_obs_ema + cfg_.prior_weight),
            0.0f, 1.0f);
        st.has_alpha = true;
        if (a == 0) {
            ++st.consec_rejects;
        } else {
            st.consec_rejects = 0;
        }
        st.skip_rounds_no_ent = 0;
    } else {
        // Skipped blk.40 round (T=1, d=0): preserve unbiased alpha stats without 0/0 corruption.
        ++st.blk40_skips;
        ++total_blk40_skips_;
        if (!st.has_entropy) {
            ++st.skip_rounds_no_ent;
        }
    }

    recompute_fused_alpha(st, h_jump);
    update_slot_tier(st, /*allow_emergency_skip=*/true);
}

EntropyBatchAllocation EntropyDraftBudgetController::allocate_batch(const EntropySlotInput* slots,
                                                                    int n_slots,
                                                                    int global_row_budget,
                                                                    int group_cap,
                                                                    int max_drafts_cap,
                                                                    bool enforce_graph_cache,
                                                                    int target_group) noexcept {
    EntropyBatchAllocation out{};
    if (slots == nullptr || n_slots <= 0) return out;

    const int n = std::min(n_slots, kEntropyMaxSlots);
    const int gcap = std::max(1, group_cap);
    const int d_cap = std::clamp(max_drafts_cap, 0, kEntropyMaxDrafts);
    out.n_slots = n;

    int group_active_cnt[kEntropyMaxGroups]{};
    int slot_max_d[kEntropyMaxSlots]{};
    float slot_alpha[kEntropyMaxSlots]{};

    // Pass 1: Assign mandatory 1 base row per active decode slot, classify tiers, build laminar constraints.
    for (int i = 0; i < n; ++i) {
        const auto& in = slots[i];
        if (!in.active || in.rd_on) continue;
        const int sid = in.slot_id;
        const int gid = std::clamp(in.group_id, 0, kEntropyMaxGroups - 1);

        DraftEntropyTier tier = DraftEntropyTier::kProseLow;
        float alpha = cfg_.prior_alpha;
        if (sid >= 0 && sid < kEntropyMaxSlots) {
            SlotEntropyTelemetry& st = slots_[static_cast<size_t>(sid)];
            ensure_slot_gen(st, in.req_gen);
            tier = st.tier;
            alpha = st.fused_alpha;
        }

        out.tiers[i] = tier;
        slot_alpha[i] = alpha;
        out.total_rows[i] = 1;
        out.drafts[i] = 0;
        ++out.active_decode_slots;
        ++out.total_batch_rows;
        ++out.group_rows[gid];
        ++group_active_cnt[gid];

        if (in.stop || in.room <= 0) {
            slot_max_d[i] = 0;
            continue;
        }
        int tier_max = static_cast<int>(tier);
        if (tier == DraftEntropyTier::kSkipThink) {
            out.skip_blk40[i] = true;
            tier_max = 0;
        }
        int lim = std::min({tier_max, in.room, d_cap, gcap - 1});
        if (in.avail_drafts >= 0) {
            lim = std::min(lim, in.avail_drafts);
        }
        slot_max_d[i] = std::max(0, lim);
    }

    if (out.active_decode_slots == 0) return out;

    // Effective global budget: never starve active slots below 1 base row, and honor STRATA_SPEC_ROW_BUDGET.
    int active_groups = 0;
    for (int g = 0; g < kEntropyMaxGroups; ++g) {
        if (group_active_cnt[g] > 0) ++active_groups;
    }
    const int natural_cap = active_groups * gcap;
    const int eff_global_budget = (global_row_budget > 0)
                                      ? std::max(out.active_decode_slots, std::min(global_row_budget, natural_cap))
                                      : natural_cap;

    // Pass 2: Build marginal-utility candidates (concavity => descending greedy is provably globally optimal
    // over the laminar polymatroid {slot <= slot_max_d, group <= group_cap, batch <= eff_global_budget}!).
    MarginalCandidate cands[kEntropyMaxSlots * kEntropyMaxDrafts]{};
    int n_cands = 0;
    for (int i = 0; i < n; ++i) {
        if (slot_max_d[i] <= 0) continue;
        const int gid = std::clamp(slots[i].group_id, 0, kEntropyMaxGroups - 1);
        for (int k = 1; k <= slot_max_d[i]; ++k) {
            const float gain = marginal_gain_for_step(slot_alpha[i], k, cfg_.step_decay_gamma);
            if (gain < cfg_.min_marginal_utility) continue;
            cands[n_cands++] = MarginalCandidate{i, slots[i].slot_id, gid, k, gain};
        }
    }

    std::sort(cands, cands + n_cands, [](const MarginalCandidate& a, const MarginalCandidate& b) {
        if (a.gain != b.gain) return a.gain > b.gain;
        if (a.step_k != b.step_k) return a.step_k < b.step_k;
        return a.slot_id < b.slot_id;
    });

    for (int c = 0; c < n_cands && out.total_batch_rows < eff_global_budget; ++c) {
        const auto& mc = cands[c];
        if (out.group_rows[mc.group_id] >= gcap) continue;
        // Enforce monotonic step order (step k only after step k-1 was granted).
        if (out.drafts[mc.slot_pos] + 1 != mc.step_k) continue;
        ++out.drafts[mc.slot_pos];
        ++out.total_rows[mc.slot_pos];
        ++out.group_rows[mc.group_id];
        ++out.total_batch_rows;
    }

    // Pass 3: Static-Capacity CUDA Graph Layout Cache & Cooldown Projection (`STRATA_GRAPH_KEY_COLLAPSE=1`).
    // Guarantees bounded distinct `(slot_id, T_s)` graph keys per group (`<= cfg_.max_group_layouts`)
    // without ever violating `sum(1+d_b) <= eff_global_budget` or `group_rows[g] <= group_cap`.
    if (enforce_graph_cache && cfg_.graph_collapse_buckets) {
        for (int g = 0; g < kEntropyMaxGroups; ++g) {
            if (group_active_cnt[g] == 0) continue;
            if (target_group >= 0 && g != target_group) continue;

            int pos_list[kEntropyMaxGroupSlots]{};
            int id_list[kEntropyMaxGroupSlots]{};
            uint8_t want_rows[kEntropyMaxGroupSlots]{};
            int max_rows_pos[kEntropyMaxGroupSlots]{};
            float alpha_pos[kEntropyMaxGroupSlots]{};
            int ng = 0;
            for (int i = 0; i < n && ng < kEntropyMaxGroupSlots; ++i) {
                if (!slots[i].active || slots[i].rd_on) continue;
                if (std::clamp(slots[i].group_id, 0, kEntropyMaxGroups - 1) != g) continue;
                pos_list[ng] = i;
                id_list[ng] = slots[i].slot_id;
                want_rows[ng] = static_cast<uint8_t>(out.total_rows[i]);
                max_rows_pos[ng] = 1 + slot_max_d[i];
                alpha_pos[ng] = slot_alpha[i];
                ++ng;
            }
            if (ng == 0) continue;

            GroupLayoutCache& gc = group_caches_[static_cast<size_t>(g)];
            ++gc.tick;
            const int other_groups_rows = out.total_batch_rows - out.group_rows[g];
            const int max_g_budget = std::max(ng, std::min(gcap, eff_global_budget - other_groups_rows));

            // Check if desired layout is ALREADY in the per-group static layout cache.
            int hit_idx = -1;
            for (int e = 0; e < gc.count; ++e) {
                if (layout_matches(gc.entries[e], id_list, want_rows, ng)) {
                    hit_idx = e;
                    break;
                }
            }

            if (hit_idx >= 0) {
                gc.entries[hit_idx].last_used_tick = gc.tick;
                if (gc.active_entry_idx == hit_idx) {
                    ++gc.rounds_since_change;
                } else {
                    gc.active_entry_idx = hit_idx;
                    gc.rounds_since_change = 0;
                }
                ++out.graph_cache_hits;
                ++total_graph_hits_;
                continue;
            }

            // Desired layout is unseen. Find best feasible already-cached layout with identical slot membership.
            double want_toks = 0.0;
            for (int j = 0; j < ng; ++j) {
                want_toks += expected_tokens_for_drafts(alpha_pos[j], static_cast<int>(want_rows[j]) - 1,
                                                        cfg_.step_decay_gamma);
            }

            int best_cached_idx = -1;
            double best_cached_toks = -1.0;
            for (int e = 0; e < gc.count; ++e) {
                if (!layout_same_membership(gc.entries[e], id_list, ng)) continue;
                if (!layout_is_feasible(gc.entries[e], max_rows_pos, ng, gcap, max_g_budget)) continue;
                const double toks = layout_expected_tokens(gc.entries[e], alpha_pos, ng, cfg_.step_decay_gamma);
                if (toks > best_cached_toks) {
                    best_cached_toks = toks;
                    best_cached_idx = e;
                }
            }

            // Check whether any slot flipped zero <-> non-zero relative to the best cached layout.
            bool zero_flip = false;
            if (best_cached_idx >= 0) {
                const auto& be = gc.entries[best_cached_idx];
                for (int j = 0; j < ng; ++j) {
                    if ((be.slot_rows[j] == 1) != (want_rows[j] == 1)) {
                        zero_flip = true;
                        break;
                    }
                }
            }

            const int cap_layouts = std::clamp(cfg_.max_group_layouts, 1, kEntropyMaxCachedLayouts);
            const bool cache_full = (gc.count >= cap_layouts);
            const bool in_cooldown = (gc.active_entry_idx >= 0 && gc.rounds_since_change < cfg_.group_replan_cooldown);
            const bool small_gain = (best_cached_toks > 0.0) &&
                                    ((want_toks - best_cached_toks) / best_cached_toks <
                                     static_cast<double>(cfg_.replan_min_gain_frac));

            // Check if the universal floor layout (1, 1, ..., 1) for this membership is already cached.
            uint8_t floor_rows[kEntropyMaxGroupSlots]{};
            for (int j = 0; j < ng; ++j) floor_rows[j] = 1;
            int floor_idx = -1;
            for (int e = 0; e < gc.count; ++e) {
                if (layout_matches(gc.entries[e], id_list, floor_rows, ng)) {
                    floor_idx = e;
                    break;
                }
            }
            // Reserve the final slot (cap_layouts - 1) for the universal floor (1,...,1) whenever
            // cap_layouts >= 2 so fixed-membership groups NEVER evict or exceed cap_layouts keys.
            const bool need_reserve_floor = (cap_layouts >= 2) && (floor_idx < 0) && (gc.count >= cap_layouts - 1);

            // Reuse best feasible cached layout when:
            //   (a) group cache is at its hard cap (or reserving last slot for universal floor), OR
            //   (b) we are inside cooldown and not doing an emergency zero-flip, OR
            //   (c) expected gain over cached layout is negligible (< replan_min_gain_frac) without zero-flip.
            if (best_cached_idx >= 0 &&
                (cache_full || need_reserve_floor || (in_cooldown && !zero_flip) || (small_gain && !zero_flip))) {
                const auto& chosen = gc.entries[best_cached_idx];
                out.total_batch_rows -= out.group_rows[g];
                out.group_rows[g] = 0;
                for (int j = 0; j < ng; ++j) {
                    const int pos = pos_list[j];
                    const int r = static_cast<int>(chosen.slot_rows[j]);
                    out.total_rows[pos] = r;
                    out.drafts[pos] = r - 1;
                    out.group_rows[g] += r;
                    out.total_batch_rows += r;
                }
                gc.entries[best_cached_idx].last_used_tick = gc.tick;
                if (gc.active_entry_idx == best_cached_idx) {
                    ++gc.rounds_since_change;
                } else {
                    gc.active_entry_idx = best_cached_idx;
                    gc.rounds_since_change = 0;
                }
                ++out.graph_cache_hits;
                ++total_graph_hits_;
                continue;
            }

            // If reserving the last slot for the universal floor (and no cached layout was feasible),
            // emit & cache (1, ..., 1) as the final slot so all future unseen masks project cleanly with 0 misses.
            if (need_reserve_floor) {
                out.total_batch_rows -= out.group_rows[g];
                out.group_rows[g] = 0;
                for (int j = 0; j < ng; ++j) {
                    const int pos = pos_list[j];
                    want_rows[j] = 1;
                    out.total_rows[pos] = 1;
                    out.drafts[pos] = 0;
                    out.group_rows[g] += 1;
                    out.total_batch_rows += 1;
                }
            }

            // Insert new layout into bounded cache (LRU replace only if membership changed while full).
            int ins = gc.count;
            if (gc.count < cap_layouts) {
                ++gc.count;
            } else {
                ins = 0;
                for (int e = 1; e < gc.count; ++e) {
                    if (gc.entries[e].last_used_tick < gc.entries[ins].last_used_tick) ins = e;
                }
            }
            GroupLayoutEntry& dst = gc.entries[ins];
            dst.n_active = ng;
            dst.total_rows = out.group_rows[g];
            for (int j = 0; j < ng; ++j) {
                dst.slot_ids[j] = id_list[j];
                dst.slot_rows[j] = want_rows[j];
            }
            dst.last_used_tick = gc.tick;
            gc.active_entry_idx = ins;
            gc.rounds_since_change = 0;
            ++out.graph_cache_misses;
            ++total_graph_misses_;
        }
    }

    // Pass 4: Finalize summary telemetry & canonical static graph buckets.
    out.skipped_blk40_slots = 0;
    out.expected_accepted_tokens = 0.0;
    for (int i = 0; i < n; ++i) {
        if (!slots[i].active || slots[i].rd_on) continue;
        if (out.drafts[i] == 0) {
            out.skip_blk40[i] = true;
            ++out.skipped_blk40_slots;
        } else {
            out.skip_blk40[i] = false;
        }
        out.expected_accepted_tokens +=
            expected_tokens_for_drafts(slot_alpha[i], out.drafts[i], cfg_.step_decay_gamma);
    }
    for (int g = 0; g < kEntropyMaxGroups; ++g) {
        out.group_bucket_t[g] = static_graph_bucket_rows(out.group_rows[g], gcap);
    }
    return out;
}

EntropyBatchAllocation EntropyDraftBudgetController::allocate_batch_guarded(
    const EntropySlotInput* slots,
    int n_slots,
    int global_row_budget,
    int group_cap,
    const EntropyCliffGuardContext& cliff_ctx,
    bool enforce_graph_cache,
    int target_group) noexcept {
    EntropyBatchAllocation out{};
    if (slots == nullptr || n_slots <= 0) return out;

    const int n = std::min(n_slots, kEntropyMaxSlots);
    const int gcap = std::max(1, group_cap);
    const int mtp_cap_cfg = std::clamp(cliff_ctx.mtp_max_drafts, 0, kEntropyMaxMtpDrafts);
    const int sam_cap_cfg = std::clamp(cliff_ctx.sam_max_drafts, 0, kEntropyMaxSamDrafts);
    out.n_slots = n;

    int group_active_cnt[kEntropyMaxGroups]{};
    int slot_max_d[kEntropyMaxSlots]{};
    bool slot_is_sam[kEntropyMaxSlots]{};
    float slot_alpha[kEntropyMaxSlots]{};
    float slot_gamma[kEntropyMaxSlots]{};

    // Pass 0: Count active decode slots per group to evaluate solo/low-C vs multi-slot cliff guards.
    int total_active_seen = 0;
    for (int i = 0; i < n; ++i) {
        if (!slots[i].active || slots[i].rd_on) continue;
        const int gid = std::clamp(slots[i].group_id, 0, kEntropyMaxGroups - 1);
        ++group_active_cnt[gid];
        ++total_active_seen;
    }
    if (total_active_seen == 0) return out;
    const int eff_c_active = std::max(cliff_ctx.c_active, total_active_seen);

    int group_cliff_d3_cap[kEntropyMaxGroups]{};
    for (int g = 0; g < kEntropyMaxGroups; ++g) {
        group_cliff_d3_cap[g] = (group_active_cnt[g] > 0)
                                    ? entropy_cliff_guard_row_cap(group_active_cnt[g], gcap, cliff_ctx)
                                    : gcap;
    }

    // Pass 1: Assign mandatory 1 base row per active decode slot, classify tiers, and compute
    // per-slot ceiling D in [0..6]:
    //   - Confident SAM spans (lcs >= 6, avail >= 3): up to D=6 (T=7), zero blk.40 cost.
    //   - High-entropy <think> (H >= 1.80, Tier 0) without confident SAM: D=0 (skip blk.40).
    //   - Pure MTP: up to D=5 (kAdaptiveMaxMtpDrafts==5) when solo/low-C (c<=4 && g<=2),
    //     clamped to D<=3 under multi-slot high concurrency so pure MTP never triggers T=12->18.
    for (int i = 0; i < n; ++i) {
        const auto& in = slots[i];
        if (!in.active || in.rd_on) continue;
        const int sid = in.slot_id;
        const int gid = std::clamp(in.group_id, 0, kEntropyMaxGroups - 1);

        DraftEntropyTier tier = DraftEntropyTier::kProseLow;
        float alpha = cfg_.prior_alpha;
        if (sid >= 0 && sid < kEntropyMaxSlots) {
            SlotEntropyTelemetry& st = slots_[static_cast<size_t>(sid)];
            ensure_slot_gen(st, in.req_gen);
            tier = st.tier;
            alpha = st.fused_alpha;
        }

        out.tiers[i] = tier;
        out.total_rows[i] = 1;
        out.drafts[i] = 0;
        ++out.active_decode_slots;
        ++out.total_batch_rows;
        ++out.group_rows[gid];

        if (in.stop || in.room <= 0) {
            slot_max_d[i] = 0;
            slot_alpha[i] = alpha;
            slot_gamma[i] = cfg_.step_decay_gamma;
            continue;
        }

        const bool has_sam = in.sam_confident && sam_cap_cfg > 0 && in.sam_avail >= 3 && in.sam_lcs >= 6;
        if (has_sam) {
            slot_is_sam[i] = true;
            const int lcs_bonus = std::min(10, std::max(0, in.sam_lcs - 6));
            slot_alpha[i] = std::clamp(0.84f + 0.012f * static_cast<float>(lcs_bonus), 0.84f, 0.96f);
            slot_gamma[i] = 0.98f;
            const int lim = std::min({in.sam_avail, sam_cap_cfg, in.room, gcap - 1});
            slot_max_d[i] = std::max(0, lim);
            out.skip_blk40[i] = true;
            continue;
        }

        slot_alpha[i] = alpha;
        slot_gamma[i] = cfg_.step_decay_gamma;
        if (tier == DraftEntropyTier::kSkipThink) {
            out.skip_blk40[i] = true;
            slot_max_d[i] = 0;
            continue;
        }

        int tier_max = static_cast<int>(tier);
        const bool low_conc_mtp_wide = (eff_c_active <= 4) && (group_active_cnt[gid] <= 2);
        if (tier == DraftEntropyTier::kCodeDeterministic && low_conc_mtp_wide) {
            tier_max = mtp_cap_cfg;  // Up to kAdaptiveMaxMtpDrafts == 5 (NOT 4)
        } else {
            tier_max = std::min(tier_max, std::min(kEntropyMaxDrafts, mtp_cap_cfg));
        }
        int lim = std::min({tier_max, in.room, gcap - 1});
        if (in.avail_drafts >= 0) {
            lim = std::min(lim, in.avail_drafts);
        }
        slot_max_d[i] = std::max(0, lim);
    }

    int active_groups = 0;
    for (int g = 0; g < kEntropyMaxGroups; ++g) {
        if (group_active_cnt[g] > 0) ++active_groups;
    }
    const int natural_cap = active_groups * gcap;
    const int eff_global_budget = (global_row_budget > 0)
                                      ? std::max(out.active_decode_slots, std::min(global_row_budget, natural_cap))
                                      : natural_cap;

    // Pass 2: Laminar polymatroid greedy over D in 1..6 with hard `T=12->18` cliff guard for D > 3.
    MarginalCandidate cands[kEntropyMaxSlots * kEntropyMaxSamDrafts]{};
    int n_cands = 0;
    for (int i = 0; i < n; ++i) {
        if (slot_max_d[i] <= 0) continue;
        const int gid = std::clamp(slots[i].group_id, 0, kEntropyMaxGroups - 1);
        for (int k = 1; k <= slot_max_d[i]; ++k) {
            const float gain = marginal_gain_for_step(slot_alpha[i], k, slot_gamma[i]);
            if (!slot_is_sam[i] && gain < cfg_.min_marginal_utility) continue;
            cands[n_cands++] = MarginalCandidate{i, slots[i].slot_id, gid, k, gain};
        }
    }

    std::sort(cands, cands + n_cands, [](const MarginalCandidate& a, const MarginalCandidate& b) {
        if (a.gain != b.gain) return a.gain > b.gain;
        if (a.step_k != b.step_k) return a.step_k < b.step_k;
        return a.slot_id < b.slot_id;
    });

    for (int c = 0; c < n_cands && out.total_batch_rows < eff_global_budget; ++c) {
        const auto& mc = cands[c];
        const int gid = mc.group_id;
        // Enforce monotonic step order (step k only after step k-1 was granted).
        if (out.drafts[mc.slot_pos] + 1 != mc.step_k) continue;
        // Guard multi-slot groups against the T=12->18 decode cliff:
        //   - For D > 3 (step_k >= 4), strictly enforce `group_rows + 1 <= group_cliff_d3_cap[gid]`.
        //   - For multi-slot groups with `!wide_hc_unlock`, also stay inside `group_cliff_d3_cap[gid]`
        //     so multi-slot groups never cross into the T=18 decode cliff.
        const int hard_g_lim = (mc.step_k > kEntropyMaxDrafts ||
                                (group_active_cnt[gid] >= 2 && !cliff_ctx.wide_hc_unlock))
                                   ? group_cliff_d3_cap[gid]
                                   : gcap;
        if (out.group_rows[gid] >= hard_g_lim) {
            continue;
        }
        ++out.drafts[mc.slot_pos];
        ++out.total_rows[mc.slot_pos];
        ++out.group_rows[gid];
        ++out.total_batch_rows;
    }

    for (int i = 0; i < n; ++i) {
        if (!slots[i].active || slots[i].rd_on) continue;
        const int gid = std::clamp(slots[i].group_id, 0, kEntropyMaxGroups - 1);
        if (slot_max_d[i] > out.drafts[i] &&
            group_cliff_d3_cap[gid] < gcap &&
            out.group_rows[gid] >= group_cliff_d3_cap[gid]) {
            ++out.cliff_capped_slots;
        }
    }

    // Pass 3: Static-Capacity CUDA Graph Layout Cache projection respecting cliff ceilings.
    if (enforce_graph_cache && cfg_.graph_collapse_buckets) {
        for (int g = 0; g < kEntropyMaxGroups; ++g) {
            if (group_active_cnt[g] == 0) continue;
            if (target_group >= 0 && g != target_group) continue;

            int pos_list[kEntropyMaxGroupSlots]{};
            int id_list[kEntropyMaxGroupSlots]{};
            uint8_t want_rows[kEntropyMaxGroupSlots]{};
            int max_rows_pos[kEntropyMaxGroupSlots]{};
            float alpha_pos[kEntropyMaxGroupSlots]{};
            int ng = 0;
            for (int i = 0; i < n && ng < kEntropyMaxGroupSlots; ++i) {
                if (!slots[i].active || slots[i].rd_on) continue;
                if (std::clamp(slots[i].group_id, 0, kEntropyMaxGroups - 1) != g) continue;
                pos_list[ng] = i;
                id_list[ng] = slots[i].slot_id;
                want_rows[ng] = static_cast<uint8_t>(out.total_rows[i]);
                max_rows_pos[ng] = 1 + slot_max_d[i];
                alpha_pos[ng] = slot_alpha[i];
                ++ng;
            }
            if (ng == 0) continue;

            GroupLayoutCache& gc = group_caches_[static_cast<size_t>(g)];
            ++gc.tick;
            const int other_groups_rows = out.total_batch_rows - out.group_rows[g];
            const int eff_gcap_cliff = (group_active_cnt[g] >= 2 && !cliff_ctx.wide_hc_unlock)
                                           ? group_cliff_d3_cap[g]
                                           : gcap;
            const int max_g_budget = std::max(ng, std::min(eff_gcap_cliff, eff_global_budget - other_groups_rows));

            int hit_idx = -1;
            for (int e = 0; e < gc.count; ++e) {
                if (layout_matches(gc.entries[e], id_list, want_rows, ng)) {
                    hit_idx = e;
                    break;
                }
            }
            if (hit_idx >= 0) {
                gc.entries[hit_idx].last_used_tick = gc.tick;
                if (gc.active_entry_idx == hit_idx) ++gc.rounds_since_change;
                else {
                    gc.active_entry_idx = hit_idx;
                    gc.rounds_since_change = 0;
                }
                ++out.graph_cache_hits;
                ++total_graph_hits_;
                continue;
            }

            double want_toks = 0.0;
            for (int j = 0; j < ng; ++j) {
                want_toks += expected_tokens_for_drafts(alpha_pos[j], static_cast<int>(want_rows[j]) - 1,
                                                        cfg_.step_decay_gamma);
            }

            int best_cached_idx = -1;
            double best_cached_toks = -1.0;
            for (int e = 0; e < gc.count; ++e) {
                if (!layout_same_membership(gc.entries[e], id_list, ng)) continue;
                if (!layout_is_feasible(gc.entries[e], max_rows_pos, ng, eff_gcap_cliff, max_g_budget)) continue;
                const double toks = layout_expected_tokens(gc.entries[e], alpha_pos, ng, cfg_.step_decay_gamma);
                if (toks > best_cached_toks) {
                    best_cached_toks = toks;
                    best_cached_idx = e;
                }
            }

            bool zero_flip = false;
            if (best_cached_idx >= 0) {
                const auto& be = gc.entries[best_cached_idx];
                for (int j = 0; j < ng; ++j) {
                    if ((be.slot_rows[j] == 1) != (want_rows[j] == 1)) {
                        zero_flip = true;
                        break;
                    }
                }
            }

            const int cap_layouts = std::clamp(cfg_.max_group_layouts, 1, kEntropyMaxCachedLayouts);
            const bool cache_full = (gc.count >= cap_layouts);
            const bool in_cooldown = (gc.active_entry_idx >= 0 && gc.rounds_since_change < cfg_.group_replan_cooldown);
            const bool small_gain = (best_cached_toks > 0.0) &&
                                    ((want_toks - best_cached_toks) / best_cached_toks <
                                     static_cast<double>(cfg_.replan_min_gain_frac));

            uint8_t floor_rows[kEntropyMaxGroupSlots]{};
            for (int j = 0; j < ng; ++j) floor_rows[j] = 1;
            int floor_idx = -1;
            for (int e = 0; e < gc.count; ++e) {
                if (layout_matches(gc.entries[e], id_list, floor_rows, ng)) {
                    floor_idx = e;
                    break;
                }
            }
            const bool need_reserve_floor = (cap_layouts >= 2) && (floor_idx < 0) && (gc.count >= cap_layouts - 1);

            if (best_cached_idx >= 0 &&
                (cache_full || need_reserve_floor || (in_cooldown && !zero_flip) || (small_gain && !zero_flip))) {
                const auto& chosen = gc.entries[best_cached_idx];
                out.total_batch_rows -= out.group_rows[g];
                out.group_rows[g] = 0;
                for (int j = 0; j < ng; ++j) {
                    const int pos = pos_list[j];
                    const int r = static_cast<int>(chosen.slot_rows[j]);
                    out.total_rows[pos] = r;
                    out.drafts[pos] = r - 1;
                    out.group_rows[g] += r;
                    out.total_batch_rows += r;
                }
                gc.entries[best_cached_idx].last_used_tick = gc.tick;
                if (gc.active_entry_idx == best_cached_idx) ++gc.rounds_since_change;
                else {
                    gc.active_entry_idx = best_cached_idx;
                    gc.rounds_since_change = 0;
                }
                ++out.graph_cache_hits;
                ++total_graph_hits_;
                continue;
            }

            if (need_reserve_floor) {
                out.total_batch_rows -= out.group_rows[g];
                out.group_rows[g] = 0;
                for (int j = 0; j < ng; ++j) {
                    const int pos = pos_list[j];
                    want_rows[j] = 1;
                    out.total_rows[pos] = 1;
                    out.drafts[pos] = 0;
                    out.group_rows[g] += 1;
                    out.total_batch_rows += 1;
                }
            }

            int ins = gc.count;
            if (gc.count < cap_layouts) {
                ++gc.count;
            } else {
                ins = 0;
                for (int e = 1; e < gc.count; ++e) {
                    if (gc.entries[e].last_used_tick < gc.entries[ins].last_used_tick) ins = e;
                }
            }
            GroupLayoutEntry& dst = gc.entries[ins];
            dst.n_active = ng;
            dst.total_rows = out.group_rows[g];
            for (int j = 0; j < ng; ++j) {
                dst.slot_ids[j] = id_list[j];
                dst.slot_rows[j] = want_rows[j];
            }
            dst.last_used_tick = gc.tick;
            gc.active_entry_idx = ins;
            gc.rounds_since_change = 0;
            ++out.graph_cache_misses;
            ++total_graph_misses_;
        }
    }

    // Pass 4: Finalize summary telemetry & canonical static graph buckets.
    out.skipped_blk40_slots = 0;
    out.expected_accepted_tokens = 0.0;
    for (int i = 0; i < n; ++i) {
        if (!slots[i].active || slots[i].rd_on) continue;
        out.use_sam_span[i] = slot_is_sam[i] && (out.drafts[i] > 0);
        if (out.drafts[i] == 0 || out.use_sam_span[i]) {
            out.skip_blk40[i] = true;
            ++out.skipped_blk40_slots;
        } else {
            out.skip_blk40[i] = false;
        }
        out.expected_accepted_tokens +=
            expected_tokens_for_drafts(slot_alpha[i], out.drafts[i], slot_gamma[i]);
    }
    for (int g = 0; g < kEntropyMaxGroups; ++g) {
        out.group_bucket_t[g] = static_graph_bucket_rows(out.group_rows[g], gcap);
    }
    return out;
}

const SlotEntropyTelemetry& EntropyDraftBudgetController::slot_state(int slot_id) const noexcept {
    static const SlotEntropyTelemetry kEmpty{};
    if (slot_id < 0 || slot_id >= kEntropyMaxSlots) return kEmpty;
    return slots_[static_cast<size_t>(slot_id)];
}

int EntropyDraftBudgetController::unique_layouts_for_group(int group_id) const noexcept {
    if (group_id < 0 || group_id >= kEntropyMaxGroups) return 0;
    return group_caches_[static_cast<size_t>(group_id)].count;
}

int EntropyDraftBudgetController::total_unique_layouts() const noexcept {
    int sum = 0;
    for (int g = 0; g < kEntropyMaxGroups; ++g) {
        sum += group_caches_[static_cast<size_t>(g)].count;
    }
    return sum;
}

// =================================================================================================
// Global Sidecar Runtime Accessors
// =================================================================================================

bool entropy_draft_budget_enabled_agx() noexcept {
    return env().entropy_draft_budget;
}

std::mutex& global_entropy_draft_mutex() noexcept {
    static std::mutex mu;
    return mu;
}

EntropyDraftBudgetController& global_entropy_draft_controller() noexcept {
    static EntropyDraftBudgetController ctrl{};
    return ctrl;
}

void entropy_draft_reset_global_for_tests() noexcept {
    std::lock_guard<std::mutex> lk(global_entropy_draft_mutex());
    global_entropy_draft_controller().reset();
    std::lock_guard<std::mutex> hlk(global_head_ent_mutex());
    g_head_ent_p1 = nullptr;
    g_head_ent_cap_t = 0;
}

void entropy_draft_bind_head_top64_agx(const float* h_ent_p1, int cap_t) noexcept {
    std::lock_guard<std::mutex> hlk(global_head_ent_mutex());
    g_head_ent_cap_t = (cap_t > 0) ? cap_t : 0;
    g_head_ent_p1 = h_ent_p1;
}

bool entropy_draft_read_head_top64_agx(int row, float& p_top1_out, float& h_bits_out) noexcept {
    std::lock_guard<std::mutex> hlk(global_head_ent_mutex());
    const float* p = g_head_ent_p1;
    const int cap = g_head_ent_cap_t;
    if (p == nullptr || row < 0 || row >= cap) return false;
    const float p1 = p[static_cast<size_t>(row) * 2u + 0u];
    const float hb = p[static_cast<size_t>(row) * 2u + 1u];
    if (!std::isfinite(p1) || !std::isfinite(hb)) return false;
    p_top1_out = p1;
    h_bits_out = hb;
    return true;
}

}  // namespace strata::agx
