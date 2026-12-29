#pragma once
// include/strata/agx/ubtree_evict_agx.hpp - Opt-in EVICT Tree16 Width Pruning Sidecar
// (`STRATA_UBTREE_EVICT=1`, default OFF).
//
// Features:
//   - Static bucket quantization `{1, 2, 4, 8, 12, 16}` (caps non-linear Tree16 CUDA graph
//     captures to at most 4 graphs `{4, 8, 12, 16}` instead of 15).
//   - Qwen4 256-expert top-8 coupon-collector prior: U(T) = 256 * (1 - (248/256)^T).
//   - Online per-depth reach calibration `gamma_d in [0.25, 1.05]` so high-entropy prose trees
//     auto-prune to narrow widths while structured/code trees keep full depth.

#include "strata/spec/ubtree.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace strata::agx {

inline bool ubtree_evict_enabled_agx() noexcept {
    const char* e = std::getenv("STRATA_UBTREE_EVICT");
    return e != nullptr && e[0] != '\0' && e[0] != '0';
}

/// Qwen4 256-expert top-8 coupon-collector expected unique experts U(T) = 256 * (1 - (248/256)^T).
inline double ubtree_evict_coupon_unique_experts_agx(int t) noexcept {
    if (t <= 0) return 0.0;
    return 256.0 * (1.0 - std::pow(248.0 / 256.0, static_cast<double>(t)));
}

/// Static bucket quantization for EVICT: `{1, 2, 4, 8, 12, 16}` (plus `{20, 24, 28, 32}` if > 16).
inline constexpr bool ubtree_evict_is_bucket_agx(int t, int lim) noexcept {
    if (t == 1 || t == 2 || t == 4 || t == 8 || t == 12 || t == 16) return true;
    if (t > 16 && (t & 3) == 0) return true;
    return t == lim && lim <= 2;
}

/// Coupon-collector prior latency for width T anchored at `t0 = prior_of(1)`.
inline double ubtree_evict_prior_of_agx(int t, double t0, int max_n = 32,
                                        double alpha_exp_ms = 0.028) noexcept {
    const int idx = std::clamp(t, 1, max_n);
    const double u1 = ubtree_evict_coupon_unique_experts_agx(1);
    const double ut = ubtree_evict_coupon_unique_experts_agx(idx);
    return t0 + alpha_exp_ms * std::max(0.0, ut - u1);
}

/// Online per-depth reach calibration `gamma_d in [0.25, 1.05]`.
inline void ubtree_evict_observe_depths_agx(const strata::spec::TreePlan16& plan,
                                            const int32_t* path,
                                            int n_keep,
                                            int T_used,
                                            double* depth_gamma,
                                            int* depth_obs,
                                            int max_n) noexcept {
    if (path == nullptr || T_used < 2 || depth_gamma == nullptr || depth_obs == nullptr) return;
    const int lim = std::min({T_used, plan.T, max_n});
    double pred_d[33] = {};
    double hit_d[33] = {};
    int max_d = 0;
    const int cap_d = std::min(max_n, 32);
    for (int u = 1; u < lim; ++u) {
        const int d = std::clamp(plan.depth[u], 1, cap_d);
        pred_d[d] += std::clamp(static_cast<double>(plan.reach[u]), 0.0, 1.0);
        if (d > max_d) max_d = d;
    }
    for (int k = 1; k < n_keep; ++k) {
        const int u = path[k];
        if (u >= 1 && u < lim) {
            const int d = std::clamp(plan.depth[u], 1, cap_d);
            hit_d[d] += 1.0;
        }
    }
    for (int d = 1; d <= max_d; ++d) {
        if (pred_d[d] < 0.05) continue;
        const double ratio = std::clamp(hit_d[d] / pred_d[d], 0.25, 1.05);
        const double alpha = (depth_obs[d] < 8) ? 0.20 : 0.05;
        depth_gamma[d] = std::clamp((1.0 - alpha) * depth_gamma[d] + alpha * ratio, 0.25, 1.05);
        ++depth_obs[d];
    }
}

/// EVICT argmax width selection over static buckets `{1, 2, 4, 8, 12, 16}` maximizing
/// calibrated expected committed tokens per millisecond `E[C(T)] / ms[T]`.
inline int ubtree_evict_choose_tree16_agx(const strata::spec::TreePlan16& plan,
                                          int lim,
                                          double draft_ms_saved,
                                          const double* ms,
                                          const int* obs,
                                          double prior_1,
                                          const double* depth_gamma,
                                          const int* depth_obs,
                                          int max_n,
                                          double alpha_exp_ms = 0.028) noexcept {
    if (lim <= 1) return std::max(1, lim);
    double shift_sum = 0.0;
    int shift_n = 0;
    for (int u = 1; u <= max_n; ++u) {
        if (obs[u] > 0) {
            shift_sum += (ms[u] - ubtree_evict_prior_of_agx(u, prior_1, max_n, alpha_exp_ms));
            ++shift_n;
        }
    }
    const double shift = (shift_n > 0) ? (shift_sum / static_cast<double>(shift_n)) : 0.0;
    auto evict_ms = [&](int t) {
        const double base = (obs[t] > 0)
            ? ms[t]
            : std::max(1.0, ubtree_evict_prior_of_agx(t, prior_1, max_n, alpha_exp_ms) + shift);
        return std::max(base - draft_ms_saved, 0.5);
    };
    double best_rate = 1.0 / evict_ms(1);
    int best_T = 1;
    double ec = 1.0;
    for (int t = 2; t <= lim; ++t) {
        const int u = t - 1;
        const double r_raw = std::clamp(static_cast<double>(plan.reach[u]), 0.0, 1.0);
        if (r_raw <= 1e-5) break;
        const int d = std::clamp(plan.depth[u], 1, max_n);
        const double gd = (depth_obs[d] >= 2) ? depth_gamma[d] : 1.0;
        ec += std::clamp(r_raw * gd, 0.0, 1.0);
        if (!ubtree_evict_is_bucket_agx(t, lim)) continue;
        const double rate = ec / evict_ms(t);
        if (rate >= best_rate) {
            best_rate = rate;
            best_T = t;
        }
    }
    return best_T;
}

}  // namespace strata::agx
