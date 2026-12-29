#pragma once
// include/strata/agx/mtp_topk_agx.hpp - Lossless runtime Top-K expert pruning for blk.40 MTP drafter.
//
// Opt-in via `STRATA_MTP_TOP_K` (1..model_k, default unset/0 -> full model_k, bit-identical upstream).
// Because the main verifier (`verify.cpp`) never consumes blk.40 logits or hidden states and verifies
// every drafted token at 0-ULP exactness, pruning blk.40 MoE top-K (e.g. 8 -> 2/3/4/6) cuts MTP MoE
// HBM traffic by 25-75% while mathematically preserving KL == 0.0 on verified output tokens.
//
// Zero env.hpp edits; header-only and CPU-standalone testable.

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::agx {

inline std::atomic<int64_t>& mtp_top_k_cache_agx() noexcept {
    // -1 = uninitialized, 0 = unset/disabled (use full model_k), >= 1 = requested top-K
    static std::atomic<int64_t> s_cached{-1};
    return s_cached;
}

inline std::atomic<bool>& mtp_top_k_logged_agx() noexcept {
    static std::atomic<bool> s_logged{false};
    return s_logged;
}

/// Pure parser for `STRATA_MTP_TOP_K`: returns clamped effective top-K in `[1, model_k]`,
/// or `model_k` whenever unset, empty, non-numeric, or `<= 0`.
inline int64_t mtp_top_k_parse_agx(const char* env_val, int64_t model_k) noexcept {
    if (model_k <= 1) return model_k;
    if (env_val == nullptr || env_val[0] == '\0') return model_k;
    char* endp = nullptr;
    const long long parsed = std::strtoll(env_val, &endp, 10);
    if (endp == env_val || parsed <= 0) return model_k;
    if (parsed >= model_k) return model_k;
    return static_cast<int64_t>(parsed);
}

/// Estimated blk.40 MoE routed-expert HBM traffic reduction percentage (`0.0` when unpruned).
inline double mtp_top_k_hbm_savings_pct_agx(int64_t eff_k, int64_t model_k) noexcept {
    if (model_k <= 0 || eff_k >= model_k) return 0.0;
    const int64_t clamped = eff_k < 1 ? 1 : eff_k;
    return 100.0 * static_cast<double>(model_k - clamped) / static_cast<double>(model_k);
}

/// Runtime cached effective top-K for blk.40 MoE across all 4 MTP dispatch sites
/// (`mtp.cpp`: `record_rest`, `record_rest_slots`; `mtp_merged_pass_agx.cpp`:
/// `record_rest_slots_overlay`, single-slot merged pass).
inline int64_t mtp_top_k_eff_agx(int64_t model_k) noexcept {
    if (model_k <= 1) return model_k;
    auto& cache = mtp_top_k_cache_agx();
    int64_t raw = cache.load(std::memory_order_acquire);
    if (raw < 0) {
        const char* env_val = std::getenv("STRATA_MTP_TOP_K");
        if (env_val == nullptr || env_val[0] == '\0') {
            raw = 0;
        } else {
            char* endp = nullptr;
            const long long parsed = std::strtoll(env_val, &endp, 10);
            raw = (endp != env_val && parsed > 0) ? static_cast<int64_t>(parsed) : 0;
        }
        cache.store(raw, std::memory_order_release);
    }
    if (raw <= 0 || raw >= model_k) return model_k;
    if (!mtp_top_k_logged_agx().exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr,
                     "[strata-agx] STRATA_MTP_TOP_K=%lld active (blk.40 MoE top-K pruned %lld -> %lld, "
                     "-%.1f%% MoE HBM, KL=0.0)\n",
                     static_cast<long long>(raw), static_cast<long long>(model_k),
                     static_cast<long long>(raw), mtp_top_k_hbm_savings_pct_agx(raw, model_k));
    }
    return raw;
}

/// Check stride-packing validity for `moe_group_resident` (`n = T * K_eff <= 1024`) and
/// `native_moe_combine{,_multi}` (`K_eff in [1..15]`).
inline constexpr bool mtp_top_k_dispatch_valid_agx(int64_t T, int64_t k_eff, int64_t model_k) noexcept {
    return T >= 1 && k_eff >= 1 && k_eff <= model_k && k_eff <= 15 && (T * k_eff) <= 1024;
}

/// Test-only helper to clear the cached `STRATA_MTP_TOP_K` value after mutating env.
inline void mtp_top_k_reset_for_tests_agx() noexcept {
    mtp_top_k_cache_agx().store(-1, std::memory_order_release);
    mtp_top_k_logged_agx().store(false, std::memory_order_release);
}

}  // namespace strata::agx
