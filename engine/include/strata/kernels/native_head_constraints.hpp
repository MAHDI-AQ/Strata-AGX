#pragma once

namespace strata {
namespace kernels {

inline bool sampler_constraints_require_dram_logits(
    bool has_filter,
    const void* logit_bias,
    int penalty_last_n,
    float penalty_repeat,
    float penalty_freq,
    float penalty_present,
    int top_k,
    int vocab_size,
    float top_p,
    float min_p,
    bool need_logprobs
) noexcept {
    if (has_filter || logit_bias != nullptr || need_logprobs) return true;
    if (penalty_last_n > 0 && (penalty_repeat != 1.0f || penalty_freq != 0.0f || penalty_present != 0.0f)) {
        return true;
    }
    if (top_k > 0 && (vocab_size <= 0 || top_k < vocab_size)) return true;
    if (top_p > 0.0f && top_p < 1.0f) return true;
    if (min_p > 0.0f) return true;
    return false;
}

} // namespace kernels
} // namespace strata
