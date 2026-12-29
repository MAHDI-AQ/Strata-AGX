#pragma once
// include/strata/agx/entropy_draft_budget.hpp - Opt-in Entropy-Gated Dynamic EAGLE / NEXTN
// Draft Allocation (0..3 steps) inside STRATA_SPEC_ROW_BUDGET & Static-Capacity CUDA Graphs.
//
// Activated strictly when `STRATA_ENTROPY_DRAFT_BUDGET=1` (default 0: upstream-identical).
//
// Core design:
//   1. Zero-overhead Top-64 logit confidence & Shannon entropy `(p_top1, H_bits)` extracted
//      directly inside the existing split-head BM=64 Top-64 warp merge epilogue (0 extra DRAM
//      reads, 0 full-vocab scans, 0 per-element logf, 0 spills on sm_86/sm_89, CUDA-Graph safe).
//   2. Unbiased censored-geometric acceptance EMA `alpha_ema_b` from verify verdicts
//      `(drafts_offered, drafts_accepted)` using exact observed Bernoulli trials `min(a + 1, d)`
//      so promoting a slot from 1 -> 3 drafts never biases `alpha_ema` downward.
//   3. Schmitt-trigger hysteresis + minimum dwell time classifying slots into 4 draft tiers:
//        - Tier 3 (code/JSON/tool-call, alpha >= 0.80 or H <= 0.35): up to 3 drafts (T = 4)
//        - Tier 2 (structured prose): up to 2 drafts (T = 3)
//        - Tier 1 (normal prose): up to 1 draft (T = 2)
//        - Tier 0 (high-entropy <think>, H >= 1.80 or consecutive rejections): 0 drafts (T = 1,
//          skip blk.40 MoE/draft-head completely; reallocate freed verify rows to coding siblings).
//   4. Exact globally optimal laminar-polymatroid marginal-utility solver guaranteeing:
//        sum_b (1 + drafts_b) <= STRATA_SPEC_ROW_BUDGET  AND  sum_{b in g} (1 + drafts_b) <= group_cap
//      with bounded per-group static layout caching (zero CUDA Graph key explosion under
//      STRATA_GRAPH_KEY_COLLAPSE=1).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>

namespace strata::agx {

inline constexpr int kEntropyMaxSlots = 64;
inline constexpr int kEntropyMaxGroups = 16;
inline constexpr int kEntropyMaxGroupSlots = 16;
inline constexpr int kEntropyMaxDrafts = 3;          ///< Base high-concurrency MTP tier ceiling (backwards-compatible)
inline constexpr int kEntropyMaxMtpDrafts = 5;       ///< Matches piped_spec::kAdaptiveMaxMtpDrafts == 5 (NOT 4!)
inline constexpr int kEntropyMaxSamDrafts = 6;       ///< Maximum confident SAM span depth (D=6 -> T=7 <= kVerifyNarrowT)
inline constexpr int kEntropyCliffGuardRows = 16;    ///< Decode cliff guard when T>16 dense exact kernels are enabled (< T=18)
inline constexpr int kEntropyTightCliffRows = 12;    ///< Tight T=12->18 decode cliff guard when T>16 dense exact kernels are off
inline constexpr int kEntropyTopK = 64;
inline constexpr int kEntropyMaxCachedLayouts = 32;
inline constexpr float kEntropyInvLn2 = 1.4426950408889634f;

static_assert(kEntropyMaxMtpDrafts == 5, "Hard invariant: kAdaptiveMaxMtpDrafts == 5 (NOT 4)");
static_assert(kEntropyMaxSamDrafts == 6, "Hard invariant: SAM span ceiling == 6 (T=7 <= kVerifyNarrowT=8)");

// =================================================================================================
// 1. Device-Side Warp-Level Top-64 (p_top1, H_bits) Epilogue Helper (0 SMEM, 0 Spills, Graph-Safe)
// =================================================================================================
#if defined(__CUDACC__)
/// Computes exact Top-K truncated softmax `(p_top1, H_bits)` from sorted descending `s_vals[0..k-1]`
/// already resident in shared memory inside `split_head_topk64_merge_final_kernel`.
/// Uses the log-free identity:
///   w_i = exp(z_i - z_0),  Z = sum w_i,  p_top1 = 1 / Z,
///   H_bits = log2(Z) - (1 / (Z * ln 2)) * sum(w_i * (z_i - z_0)).
/// Writes `out_p1_h2[0] = p_top1`, `out_p1_h2[1] = H_bits` from lane 0.
__device__ __forceinline__ void compute_top64_warp_entropy_p1_dev(
    const float* __restrict__ s_vals,
    const int32_t* __restrict__ s_ids,
    int k_stride,
    int sentinel_id,
    int lane,
    float* __restrict__ out_p1_h2) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const float max_v = s_vals[0];
    const bool max_ok = (k_stride > 0) && (s_ids[0] < sentinel_id) && isfinite(max_v);
    float w_sum = 0.0f;
    float wd_sum = 0.0f;
    if (max_ok) {
        const int r0 = lane;
        if (r0 < k_stride && s_ids[r0] < sentinel_id) {
            const float v0 = s_vals[r0];
            if (isfinite(v0)) {
                const float d0 = v0 - max_v;
                if (d0 > -80.0f) {
                    const float w0 = __expf(d0);
                    w_sum += w0;
                    wd_sum = fmaf(w0, d0, wd_sum);
                }
            }
        }
        const int r1 = lane + 32;
        if (r1 < k_stride && s_ids[r1] < sentinel_id) {
            const float v1 = s_vals[r1];
            if (isfinite(v1)) {
                const float d1 = v1 - max_v;
                if (d1 > -80.0f) {
                    const float w1 = __expf(d1);
                    w_sum += w1;
                    wd_sum = fmaf(w1, d1, wd_sum);
                }
            }
        }
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        w_sum += __shfl_xor_sync(0xFFFFFFFFu, w_sum, off);
        wd_sum += __shfl_xor_sync(0xFFFFFFFFu, wd_sum, off);
    }
    if (lane == 0) {
        if (max_ok && w_sum > 0.0f && isfinite(w_sum) && isfinite(wd_sum)) {
            const float inv_z = 1.0f / w_sum;
            const float p1 = fminf(1.0f, fmaxf(0.0f, inv_z));
            const float h_bits = fmaxf(0.0f, log2f(w_sum) - (wd_sum * inv_z) * kEntropyInvLn2);
            out_p1_h2[0] = p1;
            out_p1_h2[1] = h_bits;
        } else {
            // Fail-safe high entropy on non-finite logits: never over-draft invalid rows.
            out_p1_h2[0] = 0.0f;
            out_p1_h2[1] = 6.0f;
        }
    }
#else
    (void) s_vals; (void) s_ids; (void) k_stride; (void) sentinel_id; (void) lane; (void) out_p1_h2;
#endif
}
#endif  // defined(__CUDACC__)

// =================================================================================================
// 2. Host Math, Tier Classification & Knapsack Contracts
// =================================================================================================

enum class DraftEntropyTier : uint8_t {
    kSkipThink = 0,         ///< 0 drafts (T=1), skip blk.40 MoE/draft-head completely
    kProseLow = 1,          ///< 1 draft  (T=2), normal/uncertain prose
    kProseHigh = 2,         ///< 2 drafts (T=3), fluent/structured prose
    kCodeDeterministic = 3  ///< 3 drafts (T=4), deterministic code / JSON / tool-call
};

struct EntropyDraftConfig {
    // EMA smoothing & unbiased censored-geometric acceptance estimator
    float ema_lambda_entropy = 0.30f;
    float ema_lambda_alpha = 0.25f;
    float prior_alpha = 0.55f;
    float prior_weight = 0.50f;
    float step_decay_gamma = 0.96f;      ///< Qwen4 MTP empirical step taper (0.89 -> 0.86 -> 0.85)
    float min_marginal_utility = 0.32f;  ///< Minimum expected accepted tokens per +1 verify row

    // Tier 3 (deterministic code/JSON/tool-call, 3 drafts) Schmitt trigger
    float t3_enter_alpha = 0.80f;
    float t3_exit_alpha = 0.72f;
    float t3_enter_h = 0.35f;
    float t3_exit_h = 0.52f;
    float t3_enter_p1 = 0.88f;
    float t3_exit_p1 = 0.80f;

    // Tier 2 (fluent prose, 2 drafts) Schmitt trigger
    float t2_enter_alpha = 0.60f;
    float t2_exit_alpha = 0.50f;
    float t2_enter_h = 0.90f;
    float t2_exit_h = 1.15f;

    // Tier 0 (high-entropy <think> skip blk.40, 0 drafts) Schmitt trigger
    float t0_enter_h = 1.80f;
    float t0_exit_h = 1.35f;
    float t0_enter_p1 = 0.45f;
    float t0_exit_p1 = 0.55f;
    float t0_enter_alpha = 0.28f;
    float t0_exit_alpha = 0.42f;
    int t0_consec_rejects = 3;
    float t0_emergency_h = 2.15f;        ///< Immediate downward protection bypassing dwell

    // Hysteresis anti-oscillation & static CUDA-Graph bucket bounds
    int min_dwell_rounds = 3;
    int probe_interval_rounds = 8;       ///< Periodic 1-draft probe when Top-64 logits are unavailable
    int group_replan_cooldown = 8;       ///< Minimum rounds before emitting a new unseen group layout
    float replan_min_gain_frac = 0.05f;  ///< Min relative expected-token gain to switch cached layout
    int max_group_layouts = 16;          ///< Hard cap on unique graph layouts per group (4*16=64 << 256)
    bool graph_collapse_buckets = true;  ///< Project onto cached static layouts under graph collapse
};

struct SlotEntropyTelemetry {
    uint64_t req_gen = 0;
    bool initialized = false;
    bool has_entropy = false;
    bool has_alpha = false;

    float p_top1_last = 0.55f;
    float h_bits_last = 1.10f;
    float p_top1_ema = 0.55f;
    float h_bits_ema = 1.10f;

    // Unbiased censored-geometric acceptance statistics:
    //   n_acc_ema += accepted,  n_obs_ema += min(accepted + 1, offered)
    //   E[accepted] / E[min(accepted + 1, offered)] == true alpha for every draft depth d >= 1!
    float n_acc_ema = 0.0f;
    float n_obs_ema = 0.0f;
    float alpha_ema = 0.55f;
    float fused_alpha = 0.55f;

    int consec_rejects = 0;
    int dwell_rounds = 0;
    int skip_rounds_no_ent = 0;
    uint64_t total_rounds = 0;
    uint64_t blk40_skips = 0;
    uint64_t tier_transitions = 0;
    DraftEntropyTier tier = DraftEntropyTier::kProseLow;
};

struct EntropySlotInput {
    int slot_id = 0;
    int group_id = 0;
    bool active = false;
    bool rd_on = false;
    bool stop = false;
    uint64_t req_gen = 0;
    int room = 3;
    int avail_drafts = -1;     ///< -1: planning for next blk.40 launch; >= 0: packing ready drafts
    bool sam_confident = false; ///< true iff GPU/CPU SAM hit is confident (lcs >= 6, len >= 3)
    int sam_avail = 0;          ///< available confident SAM continuation tokens (0..6)
    int sam_lcs = 0;            ///< matched SAM suffix length (for marginal-utility calibration)
};

/// Context for guarding `D > 3` expansions against the `T=12->18` decode cliff (`native_mmvq`
/// `MAX_NCOLS=16` split + MoE coupon-collector ramp) while preserving `D=0..6` (solo/SAM) and
/// `kAdaptiveMaxMtpDrafts == 5`.
struct EntropyCliffGuardContext {
    int c_active = 1;                  ///< Total active decode slots across all groups
    bool t32_dense_exact_on = false;   ///< True when cliff-free T>16 dense/MoE kernels are enabled
    bool wide_hc_unlock = false;       ///< True only when wide high-concurrency (T>16) is explicitly unlocked
    int mtp_max_drafts = kEntropyMaxMtpDrafts;  ///< Solo/low-C MTP ceiling (== 5, NOT 4!)
    int sam_max_drafts = kEntropyMaxSamDrafts;  ///< Confident SAM span ceiling (== 6)
};

struct EntropyBatchAllocation {
    int n_slots = 0;
    int active_decode_slots = 0;
    int total_batch_rows = 0;
    int skipped_blk40_slots = 0;
    int cliff_capped_slots = 0;
    int drafts[kEntropyMaxSlots]{};
    int total_rows[kEntropyMaxSlots]{};
    bool skip_blk40[kEntropyMaxSlots]{};
    bool use_sam_span[kEntropyMaxSlots]{};
    DraftEntropyTier tiers[kEntropyMaxSlots]{};
    int group_rows[kEntropyMaxGroups]{};
    int group_bucket_t[kEntropyMaxGroups]{};
    double expected_accepted_tokens = 0.0;
    int graph_cache_hits = 0;
    int graph_cache_misses = 0;
};

/// Exact CPU implementation matching `compute_top64_warp_entropy_p1_dev` (supports sorted or unsorted logits).
/// Returns false iff no finite non-sentinel logit exists (writing fail-safe p_top1=0.0, h_bits=6.0).
bool compute_top64_entropy_p1_cpu(const float* logits,
                                  const int32_t* ids,
                                  int k,
                                  int sentinel_id,
                                  float& p_top1_out,
                                  float& h_bits_out) noexcept;

/// Calibrated prior acceptance estimate from Top-64 `(p_top1, H_bits)`.
float entropy_to_prior_alpha(float p_top1, float h_bits) noexcept;

/// Marginal expected extra accepted tokens for adding the `step_1based`-th draft row (`1..3`).
float marginal_gain_for_step(float alpha, int step_1based, float step_decay_gamma = 0.96f) noexcept;

/// Total expected accepted tokens `1 + sum_{k=1..drafts} marginal_gain_for_step(alpha, k, gamma)`.
double expected_tokens_for_drafts(float alpha, int drafts, float step_decay_gamma = 0.96f) noexcept;

/// Snap an active group row count onto canonical static CUDA-Graph capacity buckets
/// `{1, 2, 4, 6, 8, 12, 16, 18, 24, 32}`, strictly `<= group_cap`.
int static_graph_bucket_rows(int rows, int group_cap) noexcept;

/// Compute the maximum group row count permitted when expanding any slot beyond `D > 3`
/// (`T=12->18` decode cliff guard):
///   - Solo (`g_active <= 1`): full `group_cap` (max `1 + 6 = 7 <= 12`).
///   - Multi-slot (`g_active >= 2`) with `!wide_hc_unlock`: strictly capped at
///     `min(group_cap, t32_dense_exact_on ? 16 : 12)` so `D > 3` never crosses into the `T=18` cliff.
int entropy_cliff_guard_row_cap(int g_active, int group_cap,
                                const EntropyCliffGuardContext& ctx) noexcept;

/// Bounded per-group static CUDA-Graph layout cache preventing graph-key explosion.
struct GroupLayoutEntry {
    int n_active = 0;
    int total_rows = 0;
    int slot_ids[kEntropyMaxGroupSlots]{};
    uint8_t slot_rows[kEntropyMaxGroupSlots]{};  ///< T_s = 1 + drafts_s
    uint64_t last_used_tick = 0;
};

struct GroupLayoutCache {
    GroupLayoutEntry entries[kEntropyMaxCachedLayouts]{};
    int count = 0;
    int active_entry_idx = -1;
    int rounds_since_change = 0;
    uint64_t tick = 0;
};

/// Stateful entropy-gated dynamic draft budget controller (zero heap allocation in hot paths).
class EntropyDraftBudgetController {
public:
    explicit EntropyDraftBudgetController(const EntropyDraftConfig& cfg = {}) noexcept;

    void configure(const EntropyDraftConfig& cfg) noexcept;
    const EntropyDraftConfig& config() const noexcept { return cfg_; }
    void reset() noexcept;
    void reset_slot(int slot_id, uint64_t req_gen = 0) noexcept;

    /// Ingest Top-64 `(p_top1, H_bits)` telemetry extracted by `split_head_topk64_merge_final_kernel`
    /// or CPU reference without waiting for a verify verdict.
    void observe_top64_stats(int slot_id, uint64_t req_gen, float p_top1, float h_bits) noexcept;

    /// Convenience wrapper computing `(p_top1, H_bits)` from raw Top-64 logits on CPU.
    void observe_top64_logits(int slot_id, uint64_t req_gen, const float* logits,
                              const int32_t* ids, int k, int sentinel_id = (std::numeric_limits<int32_t>::max)()) noexcept;

    /// Ingest verify verdict `(drafts_offered, drafts_accepted)` plus optional Top-64 `(p_top1, H_bits)`.
    /// Updates unbiased censored-geometric EMA, hysteresis tier state, and consecutive-rejection guard.
    void observe_verdict(int slot_id, uint64_t req_gen,
                         int drafts_offered, int drafts_accepted,
                         bool has_top64 = false, float p_top1 = 0.0f, float h_bits = 0.0f) noexcept;

    /// Solve exact laminar-polymatroid marginal-utility draft allocation across `slots[0..n_slots-1]`:
    ///   - Guarantees `sum_b (1 + drafts_b) <= global_row_budget` (whenever `global_row_budget >= active_decode_slots`)
    ///   - Guarantees `sum_{b in g} (1 + drafts_b) <= group_cap` for every group `g`
    ///   - Assigns `0` drafts (`skip_blk40 = true`) to `Tier 0` high-entropy `<think>` slots
    ///   - Enforces static per-group layout caching (`<= cfg_.max_group_layouts` distinct keys/group)
    /// `target_group == -1`: update all active groups (batch step); `>= 0`: update layout cache only for `target_group`.
    EntropyBatchAllocation allocate_batch(const EntropySlotInput* slots,
                                          int n_slots,
                                          int global_row_budget,
                                          int group_cap,
                                          int max_drafts_cap = kEntropyMaxDrafts,
                                          bool enforce_graph_cache = true,
                                          int target_group = -1) noexcept;

    /// Extended D=0..6 allocator with `T=12->18` decode cliff guard for `D > 3`:
    ///   - High-entropy `<think>` (`H >= 1.80`, Tier 0) -> `D = 0` (`skip_blk40 = true`, `T = 1`)
    ///   - Pure MTP -> `D = 1..3` in HC (`c_active > 4 || g_active > 2`), up to `D = 5`
    ///     (`kAdaptiveMaxMtpDrafts == 5`) in solo/low-C (`c_active <= 4 && g_active <= 2`)
    ///   - Confident SAM spans (`sam_confident && sam_lcs >= 6 && sam_avail >= 3`) -> up to `D = 6`
    ///     (`use_sam_span = true`, `skip_blk40 = true`) strictly inside `entropy_cliff_guard_row_cap(...)`.
    EntropyBatchAllocation allocate_batch_guarded(const EntropySlotInput* slots,
                                                  int n_slots,
                                                  int global_row_budget,
                                                  int group_cap,
                                                  const EntropyCliffGuardContext& cliff_ctx,
                                                  bool enforce_graph_cache = true,
                                                  int target_group = -1) noexcept;

    const SlotEntropyTelemetry& slot_state(int slot_id) const noexcept;
    int unique_layouts_for_group(int group_id) const noexcept;
    int total_unique_layouts() const noexcept;
    uint64_t total_graph_hits() const noexcept { return total_graph_hits_; }
    uint64_t total_graph_misses() const noexcept { return total_graph_misses_; }
    uint64_t total_blk40_skips() const noexcept { return total_blk40_skips_; }

private:
    void ensure_slot_gen(SlotEntropyTelemetry& st, uint64_t req_gen) noexcept;
    void recompute_fused_alpha(SlotEntropyTelemetry& st, float inst_h_jump) noexcept;
    void update_slot_tier(SlotEntropyTelemetry& st, bool allow_emergency_skip) noexcept;

    EntropyDraftConfig cfg_{};
    std::array<SlotEntropyTelemetry, kEntropyMaxSlots> slots_{};
    std::array<GroupLayoutCache, kEntropyMaxGroups> group_caches_{};
    uint64_t total_graph_hits_ = 0;
    uint64_t total_graph_misses_ = 0;
    uint64_t total_blk40_skips_ = 0;
};

// =================================================================================================
// 3. Process-Global Sidecar Runtime Hooks (Opt-In: STRATA_ENTROPY_DRAFT_BUDGET=1, default 0)
// =================================================================================================

/// Returns true iff `STRATA_ENTROPY_DRAFT_BUDGET=1` is active in `strata::agx::env()`.
bool entropy_draft_budget_enabled_agx() noexcept;

/// Process-global mutex-guarded access to the live serve controller.
std::mutex& global_entropy_draft_mutex() noexcept;
EntropyDraftBudgetController& global_entropy_draft_controller() noexcept;
void entropy_draft_reset_global_for_tests() noexcept;

/// Publish & query latest GPU-produced Top-64 `(p_top1, H_bits)` telemetry from split-head BM=64
/// (mapped host-pinned buffer written inside CUDA Graph capture; zero synchronization overhead).
void entropy_draft_bind_head_top64_agx(const float* h_ent_p1, int cap_t) noexcept;
bool entropy_draft_read_head_top64_agx(int row, float& p_top1_out, float& h_bits_out) noexcept;

}  // namespace strata::agx
