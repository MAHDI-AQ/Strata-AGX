#pragma once
// include/strata/agx/ratio_of_sums_gov.hpp - Opt-in Gem #8 Unbiased Ratio-of-Sums Speculation
// Governors (`STRATA_RATIO_OF_SUMS_GOVERNOR=1`, default=0).
//
// Fixes 4 confirmed mean-of-ratios / capture-spike / context-bucket bugs:
//   1. `KqpSpecRatioGov` (`generate.cpp:24117-24144, 24881`): replaces biased per-step EMA of
//      `step_acc / step_off` with decaying ratio-of-sums `acc_sum / off_sum` + hysteresis + 4-step
//      wake probe so low-sample steps never swing depth erratically.
//   2. `BwDeepSpec` (`bw_deep_spec.hpp:79, 93-105`): clamps verify latency samples to
//      `[0.5 * cw[t], 2.0 * cw[t]]` (capture-spike guard) and computes `acc_ema`, `cal_look`,
//      `cal_b1`, `cal_b2` via decaying numerator/denominator sum pairs.
//   3. `DraftBandit` (`generate.cpp:22135, 35604-35608`): replaces mean-of-ratios `tps` EMA with
//      true decaying throughput `1000.0 * tok_sum / ms_sum`.
//   4. `bpolicy.set_context(sl.p)` (`generate.cpp:25689, 25785`): routes batched piped lookup
//      `choose()` and `observe()` to the exact context-length bucket for `sl.p`.

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace strata::agx {

/// Decaying unbiased ratio-of-sums pair (`num / den`).
struct DecayingRatioPair {
    double num = 0.0;
    double den = 0.0;
    double decay = 0.85;

    void reset(double prior_ratio, double prior_weight, double d = 0.85) noexcept {
        decay = std::clamp(d, 0.50, 0.995);
        den = std::max(0.0, prior_weight);
        num = prior_ratio * den;
    }

    void observe(double add_num, double add_den) noexcept {
        if (add_den <= 0.0) return;
        num = decay * num + add_num;
        den = decay * den + add_den;
    }

    double ratio(double fallback = 0.0) const noexcept {
        return (den > 1e-9) ? (num / den) : fallback;
    }
};

/// Capture-spike clamped verify latency update for `BwDeepSpec::observe_verify`.
inline double bw_deep_clamp_verify_ms_agx(double ms, double cw_prev) noexcept {
    if (cw_prev <= 0.05) return ms;
    return std::clamp(ms, 0.5 * cw_prev, 2.0 * cw_prev);
}

/// Decaying ratio-of-sums state for `BwDeepSpec::observe_outcome`.
struct BwDeepRatioState {
    DecayingRatioPair acc{};
    DecayingRatioPair look{};
    DecayingRatioPair b1{};
    DecayingRatioPair b2{};
    bool inited = false;

    void ensure_init(double acc0, double look0, double b10, double b20) noexcept {
        if (inited) return;
        acc.reset(acc0, 4.0, 0.88);
        look.reset(look0, 4.0, 0.85);
        b1.reset(b10, 4.0, 0.90);
        b2.reset(b20, 4.0, 0.88);
        inited = true;
    }

    void observe(int drafted,
                 int accepted,
                 bool from_look,
                 double pred_sum_b1,
                 int b1_n,
                 double pred_sum_b2,
                 int b2_n,
                 double& acc_ema,
                 double& cal_look,
                 double& cal_b1,
                 double& cal_b2) noexcept {
        ensure_init(acc_ema, cal_look, cal_b1, cal_b2);
        if (drafted <= 0) return;
        acc.observe(static_cast<double>(accepted), static_cast<double>(drafted));
        acc_ema = std::clamp(acc.ratio(acc_ema), 0.0, 1.0);
        if (from_look) {
            look.observe(static_cast<double>(accepted), static_cast<double>(drafted));
            cal_look = std::clamp(look.ratio(cal_look), 0.35, 0.99);
            return;
        }
        if (b1_n > 0 && pred_sum_b1 > 0.25) {
            const int acc1 = std::min(accepted, b1_n);
            b1.observe(static_cast<double>(acc1), pred_sum_b1);
            cal_b1 = std::clamp(b1.ratio(cal_b1), 0.50, 1.30);
        }
        if (b2_n > 0 && accepted >= b1_n && pred_sum_b2 > 0.25) {
            const int acc2 = std::min(accepted - b1_n, b2_n);
            b2.observe(static_cast<double>(acc2), pred_sum_b2);
            cal_b2 = std::clamp(b2.ratio(cal_b2), 0.45, 1.25);
        }
    }
};

/// Unbiased decaying ratio-of-sums + hysteresis + 4-step probe governor for `kqp_snap_extra`.
struct KqpSpecRatioGov {
    static constexpr int    kProbeSteps = 4;
    static constexpr double kHystBand   = 0.04;

    DecayingRatioPair acc{};
    int obs = 0;
    int backoff_wins = 0;
    int last_extra = -1;
    int probe_steps_rem = 0;
    bool backed_off = false;

    KqpSpecRatioGov() noexcept { reset(); }

    void reset() noexcept {
        acc.reset(0.70, 4.0, 0.85);
        obs = 0;
        backoff_wins = 0;
        last_extra = -1;
        probe_steps_rem = 0;
        backed_off = false;
    }

    void observe_step(int64_t step_off, int64_t step_acc) noexcept {
        if (step_off > 0) {
            const double clamped_acc = static_cast<double>(std::clamp<int64_t>(step_acc, 0, step_off));
            const double off_d = static_cast<double>(step_off);
            if (obs == 0) {
                acc.num = clamped_acc;
                acc.den = off_d;
            } else {
                acc.observe(clamped_acc, off_d);
            }
            ++obs;
            backoff_wins = 0;
            if (probe_steps_rem > 0) --probe_steps_rem;
        } else if (obs >= 5) {
            ++backoff_wins;
        }
    }

    double acc_ratio() const noexcept { return acc.ratio(0.70); }
    double rate() const noexcept { return acc_ratio(); }

    /// Choose snapped extra rows/slot `{0, 1, 3}` with hysteresis + 4-step wake probe.
    int choose_extra(int nact, int raw_extra, bool force, bool parallel_fast) noexcept {
        int e = raw_extra;
        if (force || obs < 5) {
            backed_off = false;
            last_extra = e;
            return e;
        }
        if (probe_steps_rem > 0) {
            last_extra = e;
            return e;
        }
        if (backoff_wins >= 32) {
            probe_steps_rem = kProbeSteps;
            backoff_wins = 0;
            last_extra = e;
            return e;
        }
        const double r = acc_ratio();
        const double base_e1 = (nact > 32) ? (parallel_fast ? 0.65 : 0.72) : 0.42;
        if (e == 1) {
            // Stay at 1 until below (base - hyst); step back up from 0 only above (base + hyst).
            const double thr = backed_off ? (base_e1 + kHystBand)
                                          : std::max(0.05, base_e1 - kHystBand);
            if (r < thr) e = 0;
        } else if (e == 3) {
            const double thr0 = (last_extra == 0) ? (0.12 + kHystBand) : std::max(0.02, 0.12 - kHystBand);
            const double thr1 = (last_extra <= 1) ? (0.25 + kHystBand) : std::max(0.05, 0.25 - kHystBand);
            if (r < thr0) e = 0;
            else if (r < thr1) e = 1;
        }
        backed_off = (raw_extra > 0 && e == 0);
        last_extra = e;
        return e;
    }
};

/// Unbiased decaying throughput update for `DraftBandit` (`1000.0 * tok_sum / ms_sum`).
inline void draft_bandit_ratio_update_agx(double& tok_sum,
                                          double& ms_sum,
                                          double& tps,
                                          int& n,
                                          int64_t produced_n,
                                          double decode_ms,
                                          double decay = 0.65) noexcept {
    if (produced_n <= 0 || decode_ms <= 0.0 || !std::isfinite(decode_ms)) return;
    const double tok = static_cast<double>(produced_n);
    const double ms  = std::max(1e-3, decode_ms);
    if (n <= 0) {
        tok_sum = tok;
        ms_sum  = ms;
    } else {
        tok_sum = decay * tok_sum + (1.0 - decay) * tok;
        ms_sum  = decay * ms_sum  + (1.0 - decay) * ms;
    }
    ++n;
    tps = (ms_sum > 1e-6) ? (1000.0 * tok_sum / ms_sum) : 0.0;
}

}  // namespace strata::agx
