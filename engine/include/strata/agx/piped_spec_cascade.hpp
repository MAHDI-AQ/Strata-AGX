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

inline constexpr int kMaxRaggedGroupRows = 32;
inline constexpr int kDefaultMinSamLcs = 6;
inline constexpr int kDefaultMinSamChainDrafts = 3;
inline constexpr int kAdaptiveMaxMtpDrafts = 5;
inline constexpr int kAdaptiveMaxSamDrafts = 5;
inline constexpr int kAdaptiveMaxSamDraftsJetSpec = 6;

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

/// Bole/TreeWY knee-law ragged batch row budget:
/// Caps active verification rows per pipelined group so total active rows across all active groups
/// stay at or below `spec_row_budget` (e.g. ~96-128 on Ada 4x4090, ~48-64 on Ampere 2x3090), while
/// guaranteeing every active slot retains >= 1 base row (`g_active`) and never exceeding `group_cap`
/// (keeping 100% of verification windows inside pre-allocated static-capacity CUDA Graphs).
inline int compute_knee_group_row_budget(int spec_row_budget,
                                         int active_groups,
                                         int g_active,
                                         int group_cap) {
    const int cap = std::max(1, group_cap);
    if (spec_row_budget <= 0) return cap;
    const int n_grp = std::max(1, active_groups);
    const int floor_rows = std::min(cap, std::max(1, g_active));
    const int share = spec_row_budget / n_grp;
    return std::clamp(share, floor_rows, cap);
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
        if (c_active <= 2) {
            target_pm = std::min(5, std::max(3, max_mtp_drafts));
            target_suf = 5;
        } else if (c_active <= 4) {
            target_pm = std::min(4, std::max(3, max_mtp_drafts));
            target_suf = 5;
        } else if (c_active <= 8) {
            target_pm = 2;
            target_suf = 4;
        } else {
            // Preserve explicit WT=32 base_pm_drafts (e.g. pm_drafts=2) when group_cap / g_active fits;
            // fair_slot_drafts below automatically clamps WT=16 (cap=12, g_act=6) to 1.
            target_pm = std::max(1, base_pm_drafts);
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

/// Per-group / global decaying ratio-of-sums acceptance, latency/throughput & hysteresis controller
/// for calibrated MoE marginal-utility depth selection (`STRATA_PIPED_MTP_ADAPTIVE_DEPTH=1`, WT=32 & WT=16).
/// Uses strict 15/16 decaying ratio-of-sums (`ema_acc_sum / ema_draft_sum` and `ema_ms_sum / ema_tok_sum`)
/// with > 4x stall/capture outlier rejection — NEVER mean-of-ratios.
struct AdaptiveDepthEmaState {
    static constexpr double kDecay = 15.0 / 16.0;
    static constexpr double kLatencyOutlierRatio = 4.0;

    double ema_acc_sum = 0.72 * 8.0;
    double ema_draft_sum = 8.0;
    double ema_accept_rate = 0.72;
    double ema_p2_acc_sum = 0.0;
    double ema_p2_trial_sum = 0.0;
    double ema_p2_rate = 0.0;
    double ema_ms_sum = 0.0;
    double ema_tok_sum = 0.0;
    double ema_ms_per_tok = 0.0;
    int current_pm_drafts = 0;
    int pending_pm_drafts = 0;
    int hysteresis_streak = 0;
    uint64_t rounds_observed = 0;
    uint64_t p2_rounds_observed = 0;
    uint64_t p2_stale_rounds = 0;
    uint64_t latency_outliers_rejected = 0;

    void reset() noexcept {
        ema_acc_sum = 0.72 * 8.0;
        ema_draft_sum = 8.0;
        ema_accept_rate = 0.72;
        ema_p2_acc_sum = 0.0;
        ema_p2_trial_sum = 0.0;
        ema_p2_rate = 0.0;
        ema_ms_sum = 0.0;
        ema_tok_sum = 0.0;
        ema_ms_per_tok = 0.0;
        current_pm_drafts = 0;
        pending_pm_drafts = 0;
        hysteresis_streak = 0;
        rounds_observed = 0;
        p2_rounds_observed = 0;
        p2_stale_rounds = 0;
        latency_outliers_rejected = 0;
    }

    /// Per-slot depth-invariant geometric MLE observation with separate conditional draft-2 survival
    /// (`p2_trials` = slots with `d >= 2 && acc >= 1`, `p2_accepted` = slots with `d >= 2 && acc >= 2`).
    /// Eliminates the naive `acc/drafted` `T=12 <-> T=18` limit-cycle oscillation.
    void observe_verdict_mle(int total_mle_trials, int total_accepted,
                             int p2_trials = 0, int p2_accepted = 0,
                             double step_ms = 0.0, int total_produced_toks = 0) noexcept {
        if (total_mle_trials > 0) {
            const int acc = std::clamp(total_accepted, 0, total_mle_trials);
            ema_acc_sum = kDecay * ema_acc_sum + static_cast<double>(acc);
            ema_draft_sum = kDecay * ema_draft_sum + static_cast<double>(total_mle_trials);
            ema_accept_rate = (ema_draft_sum > 1e-9) ? (ema_acc_sum / ema_draft_sum) : 0.72;
            ++rounds_observed;
        }
        if (p2_trials > 0) {
            const int p2_acc = std::clamp(p2_accepted, 0, p2_trials);
            ema_p2_acc_sum = kDecay * ema_p2_acc_sum + static_cast<double>(p2_acc);
            ema_p2_trial_sum = kDecay * ema_p2_trial_sum + static_cast<double>(p2_trials);
            ema_p2_rate = (ema_p2_trial_sum > 1e-9) ? (ema_p2_acc_sum / ema_p2_trial_sum) : 0.0;
            ++p2_rounds_observed;
            p2_stale_rounds = 0;
        } else if (total_mle_trials > 0 && p2_rounds_observed > 0) {
            ++p2_stale_rounds;
            // Allow re-probing k=2 only on a strong regime shift (e.g. prose -> code, alpha >= 0.80)
            // after cooldown, never oscillating on steady-state prose.
            if (p2_stale_rounds >= 64u && ema_accept_rate >= 0.80) {
                ema_p2_acc_sum = 0.0;
                ema_p2_trial_sum = 0.0;
                ema_p2_rate = 0.0;
                p2_rounds_observed = 0;
                p2_stale_rounds = 0;
            }
        }
        const int prod_toks = (total_produced_toks > 0)
                                  ? total_produced_toks
                                  : ((total_mle_trials > 0) ? (1 + std::clamp(total_accepted, 0, total_mle_trials)) : 0);
        if (step_ms > 0.0 && prod_toks > 0) {
            const double sample_mpt = step_ms / static_cast<double>(prod_toks);
            if (ema_tok_sum > 1e-9 && ema_ms_per_tok > 1e-9 &&
                sample_mpt > kLatencyOutlierRatio * ema_ms_per_tok) {
                ++latency_outliers_rejected;
            } else {
                ema_ms_sum = kDecay * ema_ms_sum + step_ms;
                ema_tok_sum = kDecay * ema_tok_sum + static_cast<double>(prod_toks);
                ema_ms_per_tok = (ema_tok_sum > 1e-9) ? (ema_ms_sum / ema_tok_sum) : 0.0;
            }
        }
    }

    void observe_verdict(int total_drafted, int total_accepted,
                         double step_ms = 0.0, int total_produced_toks = 0) noexcept {
        observe_verdict_mle(total_drafted, total_accepted, 0, 0, step_ms, total_produced_toks);
    }

    double ema_tok_per_s() const noexcept {
        return (ema_ms_sum > 1e-9 && ema_tok_sum > 0.0) ? (1000.0 * ema_tok_sum / ema_ms_sum) : 0.0;
    }
};

/// Exact per-slot geometric MLE sufficient statistics (excludes SAM / EOS rounds at caller):
///   - `trials = acc + (acc < d ? 1 : 0)` (depth-invariant: E[acc]/E[trials] == p for all d >= 1)
///   - `p2_trials = (d >= 2 && acc >= 1) ? 1 : 0`, `p2_acc = (d >= 2 && acc >= 2) ? 1 : 0`
inline void accumulate_slot_geometric_mle(int slot_drafted, int slot_accepted,
                                          int& total_mle_trials, int& total_accepted,
                                          int& p2_trials, int& p2_accepted) noexcept {
    if (slot_drafted <= 0) return;
    const int acc = std::clamp(slot_accepted, 0, slot_drafted);
    total_mle_trials += acc + (acc < slot_drafted ? 1 : 0);
    total_accepted += acc;
    if (slot_drafted >= 2 && acc >= 1) {
        ++p2_trials;
        if (acc >= 2) ++p2_accepted;
    }
}

/// M>=9-gated Pad-to-Draft survival floor (C1-safe):
///   - M <= 8 (C1..C4 flat MoE regime): max(tau, 0.12f)
///   - M >= 9 (multi-slot MoE ramp, +90 MB/row -> q* = 0.435): max(tau, 0.44f)
inline float compute_pad_to_draft_floor_p(int group_m_rows, float verify_moe_trunc_tau) noexcept {
    const float base_floor = (verify_moe_trunc_tau > 0.0f) ? verify_moe_trunc_tau : 0.12f;
    return (group_m_rows >= 9) ? std::max(base_floor, 0.44f) : base_floor;
}

/// Exact host mirror of `piped_moe_trunc_mask_agx_kernel`: returns the active kept row count
/// `[1..n_rows]` for one slot whose rows `[0..n_rows)` have anchor at 0 and draft survival probs
/// `draft_probs[1..n_rows-1]`. Guarantees `active_len >= 2` whenever `n_rows > 2` (anchor + draft 1
/// always kept) and `active_len == n_rows` whenever `n_rows <= 2` or `tau <= 0.0f`.
inline int compute_moe_trunc_active_len(const float* draft_probs, int n_rows, float tau) noexcept {
    if (n_rows <= 2 || !(tau > 0.0f) || draft_probs == nullptr) return std::max(0, n_rows);
    float p_cum = 1.0f;
    for (int j = 1; j < n_rows; ++j) {
        const float raw_p = draft_probs[j];
        const float pj = (raw_p != raw_p) ? 1.0f : std::clamp(raw_p, 0.0f, 1.0f);
        p_cum *= pj;
        if (p_cum < tau) {
            return (j < 2) ? 2 : j;
        }
    }
    return n_rows;
}

/// Calibrated 256-expert Top-8 MoE marginal-utility verify+draft cost model selecting `pm_drafts` in
/// `[1..min(max_mtp_drafts, cap/g_active - 1)]`:
///   - Expected accepted tokens for depth `k`: `E(k) = (1 - alpha^(k+1)) / (1 - alpha)`
///   - Relative MoE verify step cost for `M = g_active * (k + 1)` rows (captures flat `M <= 8` floor,
///     mild `M = 9..16` unique-expert union ramp, and steeper `M = 17..32` ramp) + parallel MTP cost.
///   - Solo `C1` (`c_active <= 1`) `<think>` protection: preserves `pm_drafts >= min(k_max, max(3, base))`
///     unless sustained EMA acceptance collapses below `0.40`.
///   - Hysteresis (`state != nullptr`): requires >= 2 consecutive rounds (>= 4 for solo C1 drops below 3)
///     before switching depth, preventing rapid graph-cache thrashing.
inline int compute_calibrated_moe_pm_drafts(int c_active,
                                            int g_active,
                                            int active_groups,
                                            int base_pm_drafts,
                                            int max_mtp_drafts,
                                            int group_cap,
                                            double ema_alpha,
                                            AdaptiveDepthEmaState* state = nullptr,
                                            bool mtp_chain_wide = true,
                                            bool t32_dense_exact_on = true) noexcept {
    const int g_act = std::max(1, g_active);
    const int cap = std::max(1, group_cap);
    const int fair_slot_drafts = std::max(0, (cap / g_act) - 1);
    // Keep high-concurrency (c_active > 8) EMA exploration capped at d <= 2 (T <= 18 at g_act=6)
    // unless base_pm_drafts >= 3 is explicitly requested, avoiding T=24 capture/cliff storms.
    const int hc_draft_cap = (c_active > 8 && base_pm_drafts <= 2) ? 2 : cap - 1;
    const int k_max = std::min({std::max(0, max_mtp_drafts), cap - 1, fair_slot_drafts, hc_draft_cap});
    if (k_max <= 1) {
        if (state != nullptr) {
            state->current_pm_drafts = k_max;
            state->hysteresis_streak = 0;
        }
        return k_max;
    }

    const double alpha = std::clamp(ema_alpha, 0.05, 0.98);
    const double n_grp_eff = static_cast<double>(std::clamp(active_groups, 1, 4));
    const bool have_p2_obs =
        (state != nullptr && state->p2_rounds_observed >= 2u && state->ema_p2_trial_sum >= 2.5);
    const double p2_eff = have_p2_obs ? std::clamp(state->ema_p2_rate, 0.05, 0.98) : alpha;

    int best_k = std::clamp(std::max(1, base_pm_drafts), 1, k_max);
    double best_util = -1.0;
    double e_tok = 1.0;
    double term = 1.0;
    for (int k = 1; k <= k_max; ++k) {
        term *= (k == 1) ? alpha : p2_eff;
        e_tok += term;
        // High-concurrency empirical p2 gate: block k>=2 when measured p1*p2 <= 0.42 break-even
        // so steady prose (e.g. p1=0.686, p2=0.50) locks cleanly at k=1 with zero 12<->18 limit cycle.
        if (have_p2_obs && k >= 2 && c_active > 8 && g_act >= 4 && (alpha * p2_eff) <= 0.42) {
            continue;
        }
        const int M = g_act * (k + 1);
        double ver_cost = 1.0;
        if (M <= 8) {
            ver_cost = 1.0 + 0.025 * static_cast<double>(M - 1);
        } else if (M <= 16) {
            ver_cost = 1.175 + 0.045 * static_cast<double>(M - 8);
        } else {
            ver_cost = 1.535 + 0.065 * static_cast<double>(M - 16);
            if (!t32_dense_exact_on) {
                // Real 2x-DRAM native_mmvq (MAX_NCOLS=16) split + SH9-drop cliff for M > 16.
                ver_cost += 0.55;
            }
        }
        const double mtp_cost = (!mtp_chain_wide && g_act >= 3)
            ? ((0.14 * static_cast<double>(k) * static_cast<double>(g_act)) / n_grp_eff)
            : ((0.14 * static_cast<double>(k)) / n_grp_eff);
        const double util = e_tok / (ver_cost + mtp_cost);
        if (util > best_util + 1e-6) {
            best_util = util;
            best_k = k;
        }
    }

    // Solo C1 <think> protection: keep >= 3 drafts unless sustained acceptance drops below 0.40.
    if (c_active <= 1 && alpha >= 0.40) {
        const int c1_floor = std::min(k_max, std::max(3, base_pm_drafts));
        if (best_k < c1_floor) best_k = c1_floor;
    }

    if (state == nullptr) return best_k;
    if (state->current_pm_drafts <= 0 || state->current_pm_drafts > k_max) {
        state->current_pm_drafts = best_k;
        state->pending_pm_drafts = best_k;
        state->hysteresis_streak = 0;
        return best_k;
    }
    if (best_k == state->current_pm_drafts) {
        state->pending_pm_drafts = best_k;
        state->hysteresis_streak = 0;
        return state->current_pm_drafts;
    }
    if (best_k == state->pending_pm_drafts) {
        ++state->hysteresis_streak;
    } else {
        state->pending_pm_drafts = best_k;
        state->hysteresis_streak = 1;
    }
    const int req_streak = (c_active <= 2 && best_k < 3 && state->current_pm_drafts >= 3) ? 4 : 2;
    if (state->hysteresis_streak >= req_streak) {
        state->current_pm_drafts = best_k;
        state->hysteresis_streak = 0;
    }
    return state->current_pm_drafts;
}

/// Extended adaptive piped schedule integrating calibrated MoE marginal utility + EMA + hysteresis.
inline AdaptivePipedSchedule compute_adaptive_piped_schedule_ema(int c_active,
                                                                 int g_active,
                                                                 int active_groups,
                                                                 int base_pm_drafts,
                                                                 int max_mtp_drafts,
                                                                 int max_suf_drafts,
                                                                 int group_cap,
                                                                 bool adaptive_depth_on,
                                                                 bool ragged_suffix_on,
                                                                 AdaptiveDepthEmaState* ema_state,
                                                                 bool mtp_chain_wide = true,
                                                                 bool t32_dense_exact_on = true,
                                                                 bool ema_adaptive_on = true,
                                                                 bool allow_wide_high_conc = false) noexcept {
    AdaptivePipedSchedule out = compute_adaptive_piped_schedule(
        c_active, g_active, base_pm_drafts, max_mtp_drafts, max_suf_drafts,
        group_cap, adaptive_depth_on, ragged_suffix_on);
    if (!adaptive_depth_on || ema_state == nullptr || !ema_adaptive_on) return out;
    const int cap = std::max(1, group_cap);
    // Keep high-concurrency (c_active > 8) base_pm_drafts <= 1 inside the T <= 16 fast-kernel
    // knee unless wide high-concurrency (WT=32 d=2 T=18 via EMA=2 or SPEC_ROW_BUDGET >= 18*G)
    // is explicitly unlocked AND cliff-free T > 16 dense/MoE kernels are enabled.
    const int eff_cap = (c_active > 8 && base_pm_drafts <= 1 && !(allow_wide_high_conc && t32_dense_exact_on))
                            ? std::min(cap, 16)
                            : cap;
    out.pm_drafts = compute_calibrated_moe_pm_drafts(
        c_active, g_active, active_groups, base_pm_drafts, max_mtp_drafts,
        eff_cap, ema_state->ema_accept_rate, ema_state, mtp_chain_wide, t32_dense_exact_on);
    out.max_slot_rows = std::min(cap, std::max(1 + out.pm_drafts, 1 + out.sam_k_suf));
    return out;
}

/// Planner-level canonical graph-key bucket quantization (`STRATA_GRAPH_KEY_COLLAPSE=1`):
/// Keeps pure-MTP slots exact at `base_drafts` while snapping ragged SAM-widened slot draft counts
/// down to discrete buckets `{base_drafts, max(base_drafts, 3), max(base_drafts, 5)}` so available
/// SAM tokens are never exceeded and unique `(rows[], S)` CUDA-graph shapes per group stay <= 16.
inline int quantize_sam_bucket_drafts(int raw_sam_drafts, int base_drafts, int cap_drafts) noexcept {
    const int hi = std::max(0, std::min(raw_sam_drafts, cap_drafts));
    const int b = std::max(0, std::min(base_drafts, hi));
    if (hi <= b) return hi;
    const int b5 = std::max(b, 5);
    const int b3 = std::max(b, 3);
    if (hi >= b5 && b5 <= cap_drafts) return b5;
    if (hi >= b3 && b3 <= cap_drafts) return b3;
    return b;
}

/// 512-byte L1-resident per-slot zero-false-negative 3-gram presence Bloom filter.
/// Tracks ONLY 3-grams ending at positions `<= total_len - 2` (which have >= 1 continuation token),
/// so a miss on the current trailing 3-gram `[tail[2], tail[1], tail[0]]` mathematically proves
/// `GPU_SAM_TRIE` (`min_match >= 3`) cannot have ANY match of length 3, 4, 6, or 8 -> skips GPU
/// lookup + host sync completely on solo C1 cold prose / `<think>` turns (`~5 ns` CPU, `0.0 us` GPU).
struct HostSam4GramPrefilter {
    static constexpr size_t kWords = 64u;       // 64 * 64 = 4096 bits = 512 B/slot (12 KiB for 24 slots)
    static constexpr uint32_t kBitMask = 4095u;
    uint64_t bits[kWords]{};
    int32_t tail[3]{-1, -1, -1};  ///< sliding last 3 tokens: tail[0]=oldest, tail[1]=prev, tail[2]=newest
    uint32_t n_seen = 0u;

    void reset() noexcept {
        for (size_t i = 0; i < kWords; ++i) bits[i] = 0ull;
        tail[0] = tail[1] = tail[2] = -1;
        n_seen = 0u;
    }

    static uint64_t hash3(int32_t a, int32_t b, int32_t c) noexcept {
        uint64_t h = 0xcbf29ce484222325ull;
        auto mix = [&](int32_t t) noexcept {
            h ^= static_cast<uint64_t>(static_cast<uint32_t>(t));
            h *= 0x100000001b3ull;
            h ^= (h >> 33);
        };
        mix(a);
        mix(b);
        mix(c);
        h *= 0xff51afd7ed558ccdull;
        h ^= (h >> 33);
        return h;
    }

    void mark_3gram(int32_t a, int32_t b, int32_t c) noexcept {
        if (a < 0 || b < 0 || c < 0) return;
        const uint64_t h = hash3(a, b, c);
        const uint32_t b0 = static_cast<uint32_t>(h) & kBitMask;
        const uint32_t b1 = static_cast<uint32_t>(h >> 16) & kBitMask;
        bits[b0 >> 6] |= (1ull << (b0 & 63u));
        bits[b1 >> 6] |= (1ull << (b1 & 63u));
    }

    bool query_3gram(int32_t a, int32_t b, int32_t c) const noexcept {
        if (a < 0 || b < 0 || c < 0) return false;
        const uint64_t h = hash3(a, b, c);
        const uint32_t b0 = static_cast<uint32_t>(h) & kBitMask;
        const uint32_t b1 = static_cast<uint32_t>(h >> 16) & kBitMask;
        return ((bits[b0 >> 6] & (1ull << (b0 & 63u))) != 0ull) &&
               ((bits[b1 >> 6] & (1ull << (b1 & 63u))) != 0ull);
    }

    void push_token(int32_t tok) noexcept {
        // Before shifting `tok` into the new tail, the PREVIOUS trailing 3-gram now has `tok`
        // as its continuation -> commit it into the bitset.
        if (n_seen >= 3u) {
            mark_3gram(tail[0], tail[1], tail[2]);
        }
        tail[0] = tail[1];
        tail[1] = tail[2];
        tail[2] = tok;
        ++n_seen;
    }

    void ingest_tokens(const int32_t* toks, size_t n) noexcept {
        if (toks == nullptr || n == 0u) return;
        for (size_t i = 0; i < n; ++i) push_token(toks[i]);
    }

    /// True iff the current trailing 3-gram (ending at `total_len - 1`) MAY have appeared at an
    /// earlier position `<= total_len - 2`. False guarantees 0% chance of any >= 3-gram SAM hit.
    bool maybe_has_prior_match() const noexcept {
        if (n_seen < 4u) return false;
        return query_3gram(tail[0], tail[1], tail[2]);
    }
};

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
    int target_drafts = -1;  ///< Optional per-slot entropy-gated draft cap (-1 = uniform eff_pm_drafts)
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
///   - Non-matching slots stay strictly at T_s = 1 + min(mtp_n, eff_pm_drafts, room) (NEVER rectangular-padded).
///   - Confident SAM-matching slots expand up to T_s = 1 + min(sam_n, eff_sam_k, room, per_slot_cap - 1)
///     within the remaining group_cap budget (sum T_s <= group_cap).
///   - When `jetspec_budget` (`STRATA_JETSPEC_BUDGET=1`) is enabled and confident SAM slots coexist
///     with novel-token MTP slots in the same group, caps novel-token MTP siblings at 1..2 drafts so
///     confident SAM slots receive 3..6 zero-cost tokens while minimizing MoE unique-expert fanout.
inline RaggedGroupPlan pack_ragged_piped_group(const RaggedSlotInput* in,
                                               int n_slots,
                                               int eff_pm_drafts,
                                               int eff_sam_k,
                                               int group_cap,
                                               int per_slot_cap,
                                               bool ragged_suffix_on,
                                               bool graph_key_collapse = false,
                                               bool jetspec_budget = false) {
    RaggedGroupPlan plan;
    const int n = std::min(std::max(0, n_slots), RaggedGroupPlan::kMaxGroupSlots);
    const int cap = std::max(1, group_cap);
    const int slot_cap = std::max(1, std::min(per_slot_cap, cap));
    plan.n_slots = n;

    // JetSpec MoE expert-fanout budget for mixed SAM + novel-MTP groups inside WT=32:
    //   - Count confident SAM slots (lcs >= 6, len >= 3) vs novel MTP slots.
    //   - When mixed, cap novel MTP slots to 1..2 tokens (2 if small group fits comfortably, else 1)
    //     and grant confident SAM slots up to 6 zero-cost tokens inside group_cap.
    int n_sam_conf = 0;
    int n_novel_mtp = 0;
    int active_cnt = 0;
    if (jetspec_budget && ragged_suffix_on) {
        for (int i = 0; i < n; ++i) {
            if (!in[i].active || in[i].rd_on) continue;
            ++active_cnt;
            if (in[i].stop || in[i].room <= 0) continue;
            if (in[i].sam_hit && in[i].sam_lcs >= kDefaultMinSamLcs &&
                in[i].sam_n >= kDefaultMinSamChainDrafts) {
                ++n_sam_conf;
            } else if (in[i].mtp_ready && in[i].mtp_n > 0) {
                ++n_novel_mtp;
            }
        }
    }
    const bool jetspec_mixed = jetspec_budget && ragged_suffix_on && (n_sam_conf > 0) && (n_novel_mtp > 0);
    const int jetspec_novel_cap =
        (jetspec_mixed && active_cnt <= 4 && (n_sam_conf * 5 + n_novel_mtp * 3) <= cap) ? 2 : 1;
    const int eff_sam_lim =
        (jetspec_budget && ragged_suffix_on)
            ? std::min(slot_cap - 1, std::max(eff_sam_k, kAdaptiveMaxSamDraftsJetSpec))
            : eff_sam_k;

    int sum_base = 0;
    for (int i = 0; i < n; ++i) {
        if (!in[i].active || in[i].rd_on) continue;
        ++plan.active_slots;
        const int r_lim = in[i].stop ? 0 : std::max(0, std::min(in[i].room, slot_cap - 1));
        int slot_pm = (in[i].target_drafts >= 0) ? in[i].target_drafts : eff_pm_drafts;
        if (jetspec_mixed && !(in[i].sam_hit && in[i].sam_lcs >= kDefaultMinSamLcs &&
                               in[i].sam_n >= kDefaultMinSamChainDrafts)) {
            slot_pm = std::min(slot_pm, jetspec_novel_cap);
        }
        const int base_mtp = (!in[i].stop && in[i].mtp_ready && slot_pm > 0)
                                 ? std::min({std::max(0, in[i].mtp_n), std::max(0, slot_pm), r_lim})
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
    if (ragged_suffix_on && eff_sam_lim > 0) {
        // Pass 2a: Prioritize slots whose blk.40 was skipped (!mtp_ready) so they receive SAM drafts first.
        for (int pass = 0; pass < 2; ++pass) {
            for (int i = 0; i < n; ++i) {
                if (!in[i].active || in[i].rd_on || in[i].stop || !in[i].sam_hit) continue;
                const bool skipped_slot = !in[i].mtp_ready;
                if ((pass == 0) != skipped_slot) continue;
                const int r_lim = std::max(0, std::min(in[i].room, slot_cap - 1));
                const int raw_sam = std::min({std::max(0, in[i].sam_n), eff_sam_lim, r_lim});
                if (raw_sam <= 0) continue;
                const int cur_d = plan.slots[i].draft_count;
                const int want_sam = graph_key_collapse
                                         ? quantize_sam_bucket_drafts(raw_sam, cur_d, std::min(eff_sam_lim, r_lim))
                                         : raw_sam;
                if (want_sam <= 0) continue;
                if (want_sam > cur_d) {
                    int grant = std::min(want_sam - cur_d, budget);
                    if (graph_key_collapse) {
                        const int q_total = quantize_sam_bucket_drafts(cur_d + grant, cur_d, cur_d + grant);
                        grant = std::max(0, q_total - cur_d);
                    }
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
/// GPU-resident SAM trie full-group blk.40 skip predicate (`STRATA_GPU_SAM_TRIE=1`, default=0).
inline bool should_skip_group_blk40_gpu_sam(bool gpu_sam_on, bool gpu_all_matched, bool has_rd_ended) noexcept {
    return gpu_sam_on && gpu_all_matched && !has_rd_ended;
}

/// Return true iff every active slot in a skipped group has a valid accepted row count
/// (`keep >= 1`) and drafter capacity (`drafter_max_t >= 1`). Accepted bursts wider than
/// `drafter_max_t` (e.g. T=16/32 Shadow-JSON jumps) are chunked through `MtpDrafter::prefill`
/// in `<= drafter_max_t` slices so `blk.40` KV stays exact without widening narrow MTP arenas.
inline bool can_kv_catchup_group(const int* keep_rows,
                                 const bool* active,
                                 const int* drafter_max_t,
                                 int n_slots) {
    int n_act = 0;
    for (int i = 0; i < n_slots; ++i) {
        if (!active[i]) continue;
        ++n_act;
        if (keep_rows[i] < 1 || drafter_max_t[i] < 1) return false;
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
