#pragma once
// include/strata/agx/split_head_tp_agx.hpp - Multi-Shard (2/3/4-Way) Vocab-Sharded LM-Head
// Topology Planner, Dual-Mode FlashSampling/Top-64 Eligibility, & Host Reference Math.
//
// Pure C++20 header (zero CUDA runtime header dependencies) so CPU unit tests and GPU tests
// share the exact same topology planner, safety clamps, and zero-FP64 Gumbel-Max reference.
// Opt-in via `STRATA_SPLIT_HEAD_TP4=1` (default 0).

#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/split_head_bm64_mask.hpp"
#include "strata/kernels/sampler.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace strata::agx {

inline constexpr int kSplitHeadTpMaxShards = cuda::kTpHeadMaxShards;
inline constexpr uint32_t kSplitHeadFlashDomainSalt = 0x517CC1B7u;

enum class TpHeadGatherMode : uint8_t {
    kTopk64_576B = 0,
    kFlashSample_16B = 1,
};

struct TpHeadShardSpec {
    int      device = -1;
    int      stage_idx = -1;
    int      vocab_offset = 0;
    int      vocab_rows = 0;
    int      nb_blocks = 0;
    uint64_t weight_bytes = 0;
    uint32_t mask_words = 0;
    uint32_t mask_stride_words = 0;
};

struct TpHeadTopologyPlan {
    bool            active = false;
    int             n_shards = 0;
    int             master_idx = -1;     // Always n_shards - 1 (last shard owns master stage)
    int             master_device = -1;
    uint32_t        mask_used = 0u;
    TpHeadShardSpec shards[kSplitHeadTpMaxShards]{};
    std::string     decline_reason;
};

/// Parse colon- or comma-separated 64-aligned row counts (e.g. "100352:47616:100352").
inline bool parse_split_head_tp_rows_spec(const std::string& spec, int expected_shards, int n_out,
                                          std::vector<int>& out_rows, std::string& err) {
    out_rows.clear();
    if (spec.empty()) return true;
    const char* p = spec.c_str();
    while (*p != '\0') {
        while (*p == ' ' || *p == '\t' || *p == ':' || *p == ',') ++p;
        if (*p == '\0') break;
        char* end = nullptr;
        const long long v = std::strtoll(p, &end, 10);
        if (end == p || v <= 0 || v > n_out) {
            err = "invalid row count in STRATA_SPLIT_HEAD_TP4_ROWS";
            out_rows.clear();
            return false;
        }
        out_rows.push_back(static_cast<int>(v));
        p = end;
    }
    if (static_cast<int>(out_rows.size()) != expected_shards) {
        err = "STRATA_SPLIT_HEAD_TP4_ROWS shard count mismatch";
        out_rows.clear();
        return false;
    }
    int64_t sum = 0;
    for (int r : out_rows) {
        if ((r % 64) != 0) {
            err = "STRATA_SPLIT_HEAD_TP4_ROWS entries must be 64-row aligned";
            out_rows.clear();
            return false;
        }
        sum += r;
    }
    if (sum != static_cast<int64_t>(n_out)) {
        err = "STRATA_SPLIT_HEAD_TP4_ROWS sum does not equal output vocabulary size";
        out_rows.clear();
        return false;
    }
    return true;
}

/// Pure deterministic planner for 2/3/4-way vocab-sharded LM head with 64-row shard alignment
/// and per-peer free-VRAM safety floor clamping (`min_free_mib`, default 900 MiB).
///
/// Stage indices in `stage_devs[0..n_stages)` are addressed by `mask` bits:
///   - `0x9` (default 2-way on 4-stage pipeline): `{stage 0, stage 3}`
///   - `0xD` (3-way): `{stage 0, stage 2, stage 3}`
///   - `0xF` (4-way): `{stage 0, stage 1, stage 2, stage 3}`
/// The master stage (`master_dev`, typically last pipeline stage) is always placed last in
/// `plan.shards[plan.n_shards - 1]` so peer shards occupy indices `0..n_shards-2`.
inline TpHeadTopologyPlan plan_split_head_tp_topology(
    const int* stage_devs, const uint64_t* stage_free_bytes, int n_stages,
    int master_dev, int n_out, uint64_t row_bytes, uint64_t peer_scratch_bytes,
    uint32_t requested_mask, bool mask_explicit, const std::string& rows_spec,
    uint64_t min_free_mib) {
    TpHeadTopologyPlan plan{};
    if (stage_devs == nullptr || n_stages < 2 || master_dev < 0 || n_out < 128 ||
        (n_out % 64) != 0 || row_bytes == 0u) {
        plan.decline_reason = "insufficient stages or non-64-aligned vocab";
        return plan;
    }

    int master_stage = -1;
    for (int s = 0; s < n_stages; ++s) {
        if (stage_devs[s] == master_dev) master_stage = s;
    }
    if (master_stage < 0) {
        plan.decline_reason = "master device not found in stage list";
        return plan;
    }

    // Default mask when unset: stage 0 + master_stage (2-way safe default, zero load on middle stages).
    uint32_t mask = mask_explicit ? requested_mask
                                  : ((1u << 0) | (1u << static_cast<unsigned>(master_stage)));
    // Master stage bit is mandatory.
    mask |= (1u << static_cast<unsigned>(master_stage));

    std::vector<int> active_stages;
    for (int s = 0; s < n_stages && s < 32; ++s) {
        if (((mask >> static_cast<unsigned>(s)) & 1u) == 0u) continue;
        if (stage_devs[s] < 0) continue;
        bool dup = false;
        for (int prev : active_stages) {
            if (stage_devs[prev] == stage_devs[s]) { dup = true; break; }
        }
        if (!dup) active_stages.push_back(s);
    }
    // Keep peers in stage order, and move master_stage to the final slot.
    std::vector<int> ordered_stages;
    for (int s : active_stages) {
        if (s != master_stage) ordered_stages.push_back(s);
    }
    ordered_stages.push_back(master_stage);

    if (ordered_stages.size() < 2 || ordered_stages.size() > static_cast<size_t>(kSplitHeadTpMaxShards)) {
        plan.decline_reason = "active shard count must be in 2..4";
        return plan;
    }

    const int m = static_cast<int>(ordered_stages.size());
    std::vector<int> rows;
    if (!rows_spec.empty()) {
        std::string parse_err;
        if (!parse_split_head_tp_rows_spec(rows_spec, m, n_out, rows, parse_err)) {
            plan.decline_reason = parse_err;
            return plan;
        }
    } else {
        // Balanced 64-row-aligned split across all m shards.
        const int total_g64 = n_out / 64;
        const int base_g64 = total_g64 / m;
        int rem_g64 = total_g64 % m;
        rows.resize(static_cast<size_t>(m));
        for (int i = 0; i < m; ++i) {
            rows[static_cast<size_t>(i)] = (base_g64 + (i < rem_g64 ? 1 : 0)) * 64;
        }
    }

    // Apply per-peer free-VRAM safety clamp when free-memory telemetry is provided.
    const uint64_t floor_bytes = min_free_mib * 1024ull * 1024ull;
    if (stage_free_bytes != nullptr && floor_bytes > 0u) {
        std::vector<int> cap_rows(static_cast<size_t>(m), n_out);
        for (int i = 0; i < m; ++i) {
            const int st_idx = ordered_stages[static_cast<size_t>(i)];
            const uint64_t fb = stage_free_bytes[st_idx];
            if (i == m - 1) continue;   // Master already holds full head baseline (splitting frees VRAM on master)
            if (fb <= floor_bytes + peer_scratch_bytes) {
                cap_rows[static_cast<size_t>(i)] = 0;
            } else {
                const uint64_t avail = fb - floor_bytes - peer_scratch_bytes;
                const uint64_t max_r = (avail / row_bytes) & ~uint64_t(63);
                cap_rows[static_cast<size_t>(i)] = static_cast<int>(std::min<uint64_t>(max_r, static_cast<uint64_t>(n_out)));
            }
        }

        // Exclude peers whose safe allowance is < 4,096 rows (~6.5 MiB) when rows_spec was NOT explicit,
        // or fail closed if an explicit rows_spec violates a peer's safety floor.
        if (!rows_spec.empty()) {
            for (int i = 0; i < m - 1; ++i) {
                if (rows[static_cast<size_t>(i)] > cap_rows[static_cast<size_t>(i)]) {
                    plan.decline_reason = "explicit STRATA_SPLIT_HEAD_TP4_ROWS exceeds peer min_free_mib floor";
                    return plan;
                }
            }
        } else {
            // Iteratively clamp any constrained peer and redistribute remaining 64-row groups across unconstrained shards.
            std::vector<int> kept_stages;
            std::vector<int> kept_caps;
            for (int i = 0; i < m; ++i) {
                if (i == m - 1 || cap_rows[static_cast<size_t>(i)] >= 4096) {
                    kept_stages.push_back(ordered_stages[static_cast<size_t>(i)]);
                    kept_caps.push_back(cap_rows[static_cast<size_t>(i)]);
                }
            }
            if (kept_stages.size() < 2) {
                plan.decline_reason = "no peer meets min_free_mib VRAM safety floor";
                return plan;
            }
            ordered_stages = std::move(kept_stages);
            const int km = static_cast<int>(ordered_stages.size());
            rows.assign(static_cast<size_t>(km), 0);
            std::vector<bool> pinned(static_cast<size_t>(km), false);
            int remaining_g64 = n_out / 64;

            for (int iter = 0; iter < km; ++iter) {
                int unpinned = 0;
                for (int i = 0; i < km; ++i) if (!pinned[static_cast<size_t>(i)]) ++unpinned;
                if (unpinned == 0) break;
                const int share_g64 = remaining_g64 / unpinned;
                const int rem = remaining_g64 % unpinned;
                bool any_clamped = false;
                int u_idx = 0;
                for (int i = 0; i < km; ++i) {
                    if (pinned[static_cast<size_t>(i)]) continue;
                    const int want = (share_g64 + (u_idx < rem ? 1 : 0)) * 64;
                    ++u_idx;
                    if (i < km - 1 && want > kept_caps[static_cast<size_t>(i)]) {
                        rows[static_cast<size_t>(i)] = kept_caps[static_cast<size_t>(i)];
                        pinned[static_cast<size_t>(i)] = true;
                        remaining_g64 -= kept_caps[static_cast<size_t>(i)] / 64;
                        any_clamped = true;
                    }
                }
                if (!any_clamped) {
                    int idx = 0;
                    for (int i = 0; i < km; ++i) {
                        if (pinned[static_cast<size_t>(i)]) continue;
                        rows[static_cast<size_t>(i)] = (share_g64 + (idx < rem ? 1 : 0)) * 64;
                        ++idx;
                    }
                    remaining_g64 = 0;
                    break;
                }
            }
            if (remaining_g64 != 0) {
                plan.decline_reason = "unable to allocate vocab within peer VRAM floors";
                return plan;
            }
        }
    }

    const int final_m = static_cast<int>(ordered_stages.size());
    uint32_t final_mask = 0u;
    int offset = 0;
    for (int i = 0; i < final_m; ++i) {
        const int r = rows[static_cast<size_t>(i)];
        const int nb = (r + cuda::kTopk64BlockSpan - 1) / cuda::kTopk64BlockSpan;
        if (r <= 0 || (r % 64) != 0 || nb < 1 || nb > cuda::kTopk64MaxBlocks) {
            plan.decline_reason = "shard block count out of supported BM=64 range";
            return plan;
        }
        TpHeadShardSpec& sp = plan.shards[i];
        sp.stage_idx = ordered_stages[static_cast<size_t>(i)];
        sp.device = stage_devs[sp.stage_idx];
        sp.vocab_offset = offset;
        sp.vocab_rows = r;
        sp.nb_blocks = nb;
        sp.weight_bytes = static_cast<uint64_t>(r) * row_bytes;
        sp.mask_words = static_cast<uint32_t>((r + 31) / 32);
        sp.mask_stride_words = bm64_bitmask_stride_words(r);
        final_mask |= (1u << static_cast<unsigned>(sp.stage_idx));
        offset += r;
    }
    if (offset != n_out) {
        plan.decline_reason = "internal shard offset sum mismatch";
        return plan;
    }

    plan.active = true;
    plan.n_shards = final_m;
    plan.master_idx = final_m - 1;
    plan.master_device = master_dev;
    plan.mask_used = final_mask;
    return plan;
}

/// Exact mathematical eligibility for `kFlashSample_16B` (`16 B/row` wire packet):
///   - Greedy (`sp.greedy || temp<=0 || top_k==1`) when `!has_logit_bias` -> mode 0 (0.0-ULP exact)
///   - Unconstrained categorical (`temp>0 && top_k<=0 && top_p>=1.0f && min_p<=0.0f && !sp.gumbel`)
///     when `flash_env_enabled && !has_logit_bias` -> mode 1 (zero-FP64 Gumbel-Max, TP-invariant)
///   - Any `1 < top_k <= 64` or `top_p < 1.0f` or `min_p > 0.0f` -> returns false (uses `kTopk64_576B`!).
inline bool split_head_flash_sampling_eligible(const strata::kernels::SamplerParams& sp,
                                               bool flash_env_enabled,
                                               bool has_logit_bias = false) noexcept {
    if (has_logit_bias || sp.logit_bias != nullptr) return false;
    if (!sp.greedy && !std::isfinite(sp.temperature)) return false;
    if (sp.greedy || strata::kernels::sampler_temperature_greedy(sp.temperature) || sp.top_k == 1) {
        return true;
    }
    if (!flash_env_enabled) return false;
    return std::isfinite(sp.temperature) && (sp.temperature > 0.0f) &&
           (sp.top_k <= 0) && (sp.top_p >= 1.0f) && (sp.min_p <= 0.0f) && !sp.gumbel;
}

/// Non-planar AoS Flash16 cap (`T <= 16`): avoids `flash16_wide_kernel` (`T = 17..32`), which
/// dequantizes Q6_K twice per chunk with extra barriers and regresses against `topk64_t32_reg`.
inline constexpr int kSplitHeadFlashAosMaxT = 16;

/// Stage-3 batch graph-key discriminator separating Flash16 from TopK64 graphs (`'FL16'`).
inline constexpr int kSplitHeadFlash16BkeyTag = 0x464C3136;

/// Idempotently append `'FL16'` to a Verifier batch graph key when `flash_step` is true.
inline void append_split_head_flash16_bkey_tag(std::vector<int>& key, bool flash_step) noexcept {
    if (flash_step && !key.empty() && key.back() != kSplitHeadFlash16BkeyTag) {
        key.push_back(kSplitHeadFlash16BkeyTag);
    }
}

/// Pure per-window Flash16 vs TopK64 selector for single-GPU solo windows (`T` rows, shared `sp`).
inline bool select_bm64_solo_flash_mode(bool flash_allocated,
                                        bool planar_ready,
                                        int T,
                                        const strata::kernels::SamplerParams& sp,
                                        bool flash_env_enabled,
                                        bool head_sampling,
                                        bool gmask_requested,
                                        int tmask_rows,
                                        bool gmask_unavailable,
                                        bool need_spec_proposal,
                                        int64_t pos0) noexcept {
    if (!flash_allocated || T < 1) return false;
    if (!planar_ready && T > kSplitHeadFlashAosMaxT) return false;
    if (need_spec_proposal || gmask_unavailable) return false;
    const int n_samp = head_sampling ? T : (gmask_requested ? std::min(tmask_rows, T) : 0);
    if (n_samp == 0) return true;
    const bool is_greedy_sp =
        sp.greedy || strata::kernels::sampler_temperature_greedy(sp.temperature) || sp.top_k == 1;
    if (!is_greedy_sp && pos0 < 0) return false;
    return split_head_flash_sampling_eligible(sp, flash_env_enabled);
}

/// Pure per-window Flash16 vs TopK64 selector for single-GPU batch windows (`S` rows across `slot_sp`).
/// Must be evaluated BEFORE batch graph-key construction and capture so Flash16 and TopK64 graphs
/// never alias and never read a stale previous step's `step_use_flash`.
inline bool select_bm64_batch_flash_mode(bool flash_allocated,
                                         bool planar_ready,
                                         const int* rows,
                                         int S,
                                         const strata::kernels::SamplerParams* slot_sp,
                                         int n_slots,
                                         const int64_t* pos_b,
                                         bool flash_env_enabled,
                                         bool has_unavailable_gmask = false) noexcept {
    if (!flash_allocated || rows == nullptr || slot_sp == nullptr || S < 1 || n_slots < 1) return false;
    if (!planar_ready && S > kSplitHeadFlashAosMaxT) return false;
    if (has_unavailable_gmask) return false;
    for (int t = 0; t < S; ++t) {
        const int s = rows[t];
        if (s < 0 || s >= n_slots) return false;
        const auto& sp = slot_sp[s];
        if (!split_head_flash_sampling_eligible(sp, flash_env_enabled)) return false;
        const bool is_greedy_row =
            sp.greedy || strata::kernels::sampler_temperature_greedy(sp.temperature) || sp.top_k == 1;
        if (!is_greedy_row && (pos_b == nullptr || pos_b[t] < 0)) return false;
    }
    return true;
}

/// Bit-exact host mirror of GPU 4-lane Philox4x32_10 keyed on `(seed, counter, global_tok_id >> 2, salt)`.
inline uint32_t split_head_tp_host_philox_u32(uint64_t seed, uint64_t counter,
                                              uint32_t global_tok_id,
                                              uint32_t domain_salt = kSplitHeadFlashDomainSalt) noexcept {
    uint32_t c0 = static_cast<uint32_t>(counter);
    uint32_t c1 = static_cast<uint32_t>(counter >> 32);
    uint32_t c2 = global_tok_id >> 2;
    uint32_t c3 = domain_salt;
    uint32_t k0 = static_cast<uint32_t>(seed);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32);
    for (int i = 0; i < 10; ++i) {
        const uint64_t p0 = static_cast<uint64_t>(0xD2511F53u) * static_cast<uint64_t>(c0);
        const uint64_t p1 = static_cast<uint64_t>(0xCD9E8D57u) * static_cast<uint64_t>(c2);
        const uint32_t n0 = static_cast<uint32_t>(p1 >> 32) ^ c1 ^ k0;
        const uint32_t n1 = static_cast<uint32_t>(p1);
        const uint32_t n2 = static_cast<uint32_t>(p0 >> 32) ^ c3 ^ k1;
        const uint32_t n3 = static_cast<uint32_t>(p0);
        c0 = n0; c1 = n1; c2 = n2; c3 = n3;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    const uint32_t lane = global_tok_id & 3u;
    return (lane == 0u) ? c0 : ((lane == 1u) ? c1 : ((lane == 2u) ? c2 : c3));
}

/// Zero-FP64 two-sided FP32 Gumbel transform matching GPU `bm64_flash_gumbel_from_u32` (finite for all 2^32 u32).
inline float split_head_tp_host_gumbel_u32(uint32_t r) noexcept {
    const bool hi_tail = (r < 0x80000000u);
    const uint32_t r_sym = hi_tail ? r : ~r;
    const float t = std::fma(static_cast<float>(r_sym), 2.3283064365386963e-10f, 1.1641532182693481e-10f);
    const float e = hi_tail ? -std::log1p(-t) : -std::log(t);
    return -std::log(e);
}

// ---- Internal sidecar bridge called by split_head_bm64_agx.cpp when TP multi-shard head is active ----
bool native_head_tp_is_active_agx(const void* head_key) noexcept;
bool native_head_tp_flash_active_agx(const void* head_key) noexcept;
void native_head_tp_on_unload_agx(const void* head_key) noexcept;
bool native_head_tp_try_split_agx(const void* head_key, int ggml_type, int n_in, int n_out,
                                  const void* xq, int h0, int HT,
                                  int32_t* m_out_row, uint32_t* m_nf_row, void* stream0) noexcept;
bool native_head_tp_try_materialize_agx(const void* head_key, int ggml_type, int n_in, int n_out,
                                        float* head_logits_dev0, int T, void* stream0) noexcept;
bool native_head_tp_stage_mask_agx(const void* head_key, int T, int n_vocab,
                                   const uint32_t* host_tmask, int64_t tmask_words, int tmask_rows,
                                   const int32_t* d_hist, int hist_len,
                                   const strata::kernels::SamplerParams& sp,
                                   bool need_spec_proposal, void* stream0,
                                   int64_t pos0 = -1, bool head_sampling = true) noexcept;
bool native_head_tp_try_finish_mask_agx(const void* head_key, int T, int n_vocab, int64_t pos0,
                                        bool tmask_on, int tmask_rows,
                                        const strata::kernels::SamplerParams& sp,
                                        bool head_sampling, bool need_spec_proposal,
                                        int32_t* h_out, std::string& err, bool& fatal_err,
                                        int32_t* m_out, void* stream0) noexcept;
bool native_head_tp_try_finish_pl_agx(const void* head_key, int T, int n_vocab, int64_t pos0,
                                      const strata::kernels::SamplerParams& sp,
                                      int32_t* m_out, void* stream0) noexcept;
bool native_head_tp_stage_batch_agx(const void* head_key, const int* rows, int S,
                                    const int32_t* tokens,
                                    const std::vector<std::vector<int32_t>>& slot_tails,
                                    const std::vector<strata::kernels::SamplerParams>& slot_sp,
                                    int n_vocab, void* stream0,
                                    const uint32_t* const* slot_tmasks,
                                    int64_t slot_tmask_words,
                                    const int64_t* pos_b = nullptr,
                                    const Bm64BatchSlotMaskView* slot_mask_views = nullptr) noexcept;
bool native_head_tp_try_finish_batch_agx(const void* head_key, const int* rows, int S,
                                         const int64_t* pos_b,
                                         const std::vector<strata::kernels::SamplerParams>& slot_sp,
                                         int n_vocab, int32_t* h_out,
                                         int32_t* m_out, void* stream0) noexcept;

// Single-GPU planar Q6_K delegation helpers (implemented in split_head_bm64_agx.cpp).
int native_head_single_planar_try_run_agx(const void* head_key, const float* mixed, void* scratch,
                                          float* logits, void* stream, std::string& err) noexcept;
int native_head_single_planar_try_gather_rows_agx(const void* head_key, const int32_t* vocab_host, int64_t n_rows,
                                                  int dst_dev, uint8_t* dst, std::string& err) noexcept;

}  // namespace strata::agx
