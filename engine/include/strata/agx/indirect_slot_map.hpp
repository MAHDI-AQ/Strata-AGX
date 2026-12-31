#pragma once
// include/strata/agx/indirect_slot_map.hpp - Stream-ordered `IndirectSlotMapDesc[kMaxGroups]`
// single-graph heterogeneous knapsack and TileB R=2 contract (`STRATA_INDIRECT_KNAPSACK=1`, default 0).
// Stages per-launch slot/run topology from double-buffered pinned host memory into `d_indirect_desc[gid]`
// via 320 B H2D outside graph capture and resolves per-slot VRAM pointers via epoch-validated
// `IndirectSlotTableDev`, collapsing per-slot-partition CUDA graphs across sm_86 and sm_89.

#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/window_limits.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace strata::kernels {
struct RopeScaling;
}  // namespace strata::kernels

namespace strata::agx {

inline constexpr int kIndirectMaxGroups   = 8;
inline constexpr int kIndirectMaxBufs     = 2;
inline constexpr int kIndirectMaxT        = 32;  // Fixed 32-row descriptor cap (supports STRATA_VERIFY_MAX_T=8/16/32)
inline constexpr int kIndirectMaxSlots    = 64;
inline constexpr int kIndirectMaxRuns     = 32;
inline constexpr int kIndirectMaxPairs    = 32;  // TileB R=2 same-slot query pairs
inline constexpr int kIndirectMaxQsaStage = 16;  // Covers PP4 (2-4 QSA/stage) & single-GPU (10 QSA)
inline constexpr int kIndirectCommitMaxQsa = 16;

/// Monotonic global epoch bumped on EVERY mutation to GdnReplayRingPool, QsaState host/elastic
/// pointers, SessionState release/gdn_defer/init_slots, or d_ple_prev_b reallocations.
/// Allows `verifier_indirect_prepare_launch_agx` to skip ~158 KiB stack-zero/rebuild/memcmp and
/// GdnReplayRingPool mutex locks in steady state while preventing any UAF on ring release/realloc.
inline std::atomic<uint64_t>& indirect_slot_table_epoch_counter_agx() noexcept {
    static std::atomic<uint64_t> s_epoch{1ull};
    return s_epoch;
}

inline uint64_t indirect_slot_table_epoch_agx() noexcept {
    return indirect_slot_table_epoch_counter_agx().load(std::memory_order_acquire);
}

inline void indirect_slot_table_bump_epoch_agx() noexcept {
    indirect_slot_table_epoch_counter_agx().fetch_add(1ull, std::memory_order_acq_rel);
}

/// 320-byte (5 cache-line, <= 512 B) device-resident per-launch topology descriptor.
/// Populated on pinned host memory and copied via one stream-ordered H2D `cudaMemcpyAsync`
/// outside CUDA graph capture; read by all 14 indirect kernel sites via cached `__ldg` loads
/// (stays 100% hot in GPU L1/L2 across all 40 layers with zero PCIe traffic).
struct alignas(64) IndirectSlotMapDesc {
    int32_t  S;                             ///< [1..32] active rows in window
    int32_t  n_runs;                        ///< [1..32] unique contiguous slot runs
    int32_t  n_idx_pairs;                   ///< [1..32] TileB R=2 same-slot query pairs
    uint32_t gen_seq;                       ///< monotonic launch stamp (debug / dual-canary verify)
    int8_t   row_slot[kIndirectMaxT];       ///< row t -> physical slot ID b in [0..n_slots-1]
    int8_t   row_run[kIndirectMaxT];        ///< row t -> run index r in [0..n_runs-1]
    int8_t   run_slot[kIndirectMaxRuns];    ///< run r -> physical slot ID b
    int8_t   run_first[kIndirectMaxRuns];   ///< run r -> first row index in [0..S-1]
    int8_t   run_ntok[kIndirectMaxRuns];    ///< run r -> row count in [1..S]
    int8_t   pair_slot[kIndirectMaxPairs];  ///< TileB R=2: pair p -> physical slot ID b
    int8_t   pair_q0[kIndirectMaxPairs];    ///< TileB R=2: pair p -> first query row in [0..S-1]
    int8_t   pair_q1[kIndirectMaxPairs];    ///< TileB R=2: pair p -> second query row in [0..S-1] or -1
    int8_t   _pad[48];                      ///< exact 320 B (5 x 64 B cache lines)
};
static_assert(sizeof(IndirectSlotMapDesc) == 320, "IndirectSlotMapDesc must be 320 bytes (<= 512 B)");
static_assert(offsetof(IndirectSlotMapDesc, row_slot)  % 4 == 0, "4-byte alignment for descriptor arrays");
static_assert(offsetof(IndirectSlotMapDesc, row_run)   % 4 == 0, "4-byte alignment for descriptor arrays");
static_assert(offsetof(IndirectSlotMapDesc, run_slot)  % 4 == 0, "4-byte alignment for descriptor arrays");
static_assert(offsetof(IndirectSlotMapDesc, run_first) % 4 == 0, "4-byte alignment for descriptor arrays");
static_assert(offsetof(IndirectSlotMapDesc, run_ntok)  % 4 == 0, "4-byte alignment for descriptor arrays");
static_assert(offsetof(IndirectSlotMapDesc, pair_slot) % 4 == 0, "4-byte alignment for descriptor arrays");
static_assert(offsetof(IndirectSlotMapDesc, pair_q0)   % 4 == 0, "4-byte alignment for descriptor arrays");
static_assert(offsetof(IndirectSlotMapDesc, pair_q1)   % 4 == 0, "4-byte alignment for descriptor arrays");

/// Per-stage-local QSA layer static slot pointer table (indexed by physical slot ID `b`).
struct IndirectQsaLayerSlotsDev {
    float*                        idx_tail[kIndirectMaxSlots]      = {};
    float*                        idx_dead[kIndirectMaxSlots]      = {};
    float*                        idx_pooled[kIndirectMaxSlots]    = {};  ///< FP32 or Zero-Shadow in-place
    int32_t*                      idx_block_pos[kIndirectMaxSlots] = {};
    const int32_t*                page_table[kIndirectMaxSlots]    = {};  ///< non-null iff idx_pooled_shared
    uint8_t*                      k_q4[kIndirectMaxSlots]          = {};
    uint8_t*                      v_q4[kIndirectMaxSlots]          = {};
    const int32_t*                kv_page_table[kIndirectMaxSlots] = {};  ///< always non-null for Q4_0 KV
    int32_t                       max_cells[kIndirectMaxSlots]     = {};
    int32_t                       total_pages[kIndirectMaxSlots]   = {};
    strata::kernels::QsaAttnPools attn_pools[kIndirectMaxSlots]    = {};
};

/// L2-resident per-stage static slot pointer table (allocated once in VRAM; ~168 KiB/stage).
/// Updated strictly outside CUDA graph capture only when a session pointer changes.
struct IndirectSlotTableDev {
    int32_t  n_slots = 0;
    int32_t  n_qsa_stage = 0;
    int32_t  n_gdn_stage = 0;
    int32_t  qsa_zs_mode = 0;       ///< 0=FP32, 1=ZeroShadow INT8 K_GRP=32, 2=ZeroShadow FP16
    int32_t  qsa_kv_mode = 2;       ///< 2=Q4_0
    int32_t  ple_rewind_active = 0;
    int32_t  gdn_deltalog_active = 0;
    int32_t  qsa_any_paged = 0;
    uint64_t gdn_floats = 0;
    uint64_t gdn_conv_off = 0;
    float*   ple_hist[kIndirectMaxSlots]          = {};
    float*   ple_prev[kIndirectMaxSlots]          = {};  ///< d_ple_prev_b + b*HS (Site #2)
    float*   gdn_state_base[kIndirectMaxSlots]    = {};  ///< sx.gdn_state + (gdn_start - gdn_ord0)*gdn_floats
    void*    gdn_deltalog_ring[kIndirectMaxSlots] = {};  ///< DeltaLog ring_base for gdn_start (Site #14)
    IndirectQsaLayerSlotsDev qsa[kIndirectMaxQsaStage]{};
};

/// Compact by-value kernel parameters for indirect stage commit mega-kernel (fits well under 4 KB).
struct alignas(16) IndirectCommitMegaParamAgx {
    const float*   qsa_wikn[kIndirectCommitMaxQsa] = {};
    const float*   qkv_base      = nullptr;  ///< Stage-local qkv base (gdn_start + hbase)
    const float*   h_base        = nullptr;  ///< Stage-local h base
    const float*   gate_base     = nullptr;  ///< Stage-local gate base
    const float*   beta_base     = nullptr;  ///< Stage-local beta base
    const float*   idx_raw_base  = nullptr;  ///< Stage-local idx_raw base (qsa_start + hbase)
    const float*   ple_hist_src  = nullptr;  ///< dc_hist base (nullptr if !has_ple)
    const float*   tail_snap_b   = nullptr;  ///< tail_snap_b_ base: [slot * nQ_b + qi_local] * TS
    int32_t*       commit_dst_base = nullptr;///< commitd_ base: slot * commit_stride
    const int32_t* commit_src_base = nullptr;///< m_commitd_ base: slot * commit_stride
    uint64_t       gdn_floats    = 0;
    uint64_t       gdn_conv_off  = 0;
    int64_t        gdn_layer_rows= 0;
    int64_t        qsa_layer_rows= 0;
    int64_t        commit_stride = 0;
    int64_t        nQ_b          = 0;        ///< tail_snap_b QSA layer stride
    int64_t        idx_block     = 0;
    int64_t        idx_key_dim   = 0;
    int64_t        idx_rot_dim   = 0;
    int64_t        page_size     = 0;
    int64_t        ple_hist_floats = 0;
    int32_t        hbase         = 0;
    int32_t        max_runs      = 0;        ///< Fixed launch upper bound (S <= 32); CTAs >= d_desc->n_runs exit
    float          eps           = 1e-6f;
    float          rope_freq_base   = 1e7f;
    float          rope_freq_scale  = 1.0f;
    float          rope_corr_low    = 0.0f;
    float          rope_corr_high   = 0.0f;
    float          rope_ext_factor  = 0.0f;
    float          rope_attn_factor = 1.0f;
    int32_t        conv_channels = 0;
    int32_t        h_k           = 0;
    int32_t        h_v           = 0;
    int32_t        n_gdn         = 0;
    int32_t        n_qsa         = 0;        ///< QSA layers handled inside commit_mega (0 when handled by ZS indirect)
    int32_t        has_ple       = 0;        ///< 1 for direct copy_indexed PLE commit, 0 when rewind/no PLE
    int32_t        mirror_commit = 1;
    int32_t        gdn_deltalog_mode   = 0;  ///< 0=dense GDN commit, 1=DeltaLog Split-4 4B ring-pointer commit
    int32_t        gdn_deltalog_ring_m = 0;  ///< Ring depth M (=8 when gdn_deltalog_mode==1)
};
static_assert(sizeof(IndirectCommitMegaParamAgx) <= 512, "IndirectCommitMegaParamAgx must be compact");

/// Pure host helper: populate `IndirectSlotMapDesc` from `rows[0..S-1]` including TileB `R=2`
/// same-slot query pairing. Fails closed (returns false) on out-of-range slots or non-contiguous repeats.
inline bool populate_indirect_slot_map_desc(IndirectSlotMapDesc& dst, const int* rows, int S,
                                            int n_slots_cap, uint32_t gen_seq) noexcept {
    if (rows == nullptr || S <= 0 || S > kIndirectMaxT) return false;
    const int slot_lim = (std::min)(n_slots_cap, kIndirectMaxSlots);
    if (slot_lim <= 0) return false;

    IndirectSlotMapDesc tmp{};
    std::memset(&tmp, 0, sizeof(tmp));
    for (int i = 0; i < kIndirectMaxPairs; ++i) {
        tmp.pair_q0[i] = -1;
        tmp.pair_q1[i] = -1;
    }

    uint64_t seen_mask = 0ull;
    int n_runs = 0;
    int n_pairs = 0;
    for (int t = 0; t < S;) {
        const int b = rows[t];
        if (b < 0 || b >= slot_lim) return false;
        const uint64_t bit = 1ull << static_cast<unsigned>(b);
        if ((seen_mask & bit) != 0ull) return false;  // non-contiguous duplicate slot -> fail closed
        seen_mask |= bit;
        if (n_runs >= kIndirectMaxRuns) return false;

        const int first = t;
        while (t < S && rows[t] == b) {
            tmp.row_slot[t] = static_cast<int8_t>(b);
            tmp.row_run[t]  = static_cast<int8_t>(n_runs);
            ++t;
        }
        const int ntok = t - first;
        tmp.run_slot[n_runs]  = static_cast<int8_t>(b);
        tmp.run_first[n_runs] = static_cast<int8_t>(first);
        tmp.run_ntok[n_runs]  = static_cast<int8_t>(ntok);
        ++n_runs;

        // TileB R=2 pairing: adjacent queries of the same slot share 1 pooled-key read.
        for (int off = 0; off < ntok; off += 2) {
            if (n_pairs >= kIndirectMaxPairs) return false;
            tmp.pair_slot[n_pairs] = static_cast<int8_t>(b);
            tmp.pair_q0[n_pairs]   = static_cast<int8_t>(first + off);
            tmp.pair_q1[n_pairs]   = (off + 1 < ntok) ? static_cast<int8_t>(first + off + 1)
                                                      : static_cast<int8_t>(-1);
            ++n_pairs;
        }
    }
    tmp.S           = S;
    tmp.n_runs      = n_runs;
    tmp.n_idx_pairs = n_pairs;
    tmp.gen_seq     = gen_seq;
    dst = tmp;
    return true;
}

// =================================================================================================
// Host Greedy Marginal-Utility Heterogeneous Knapsack Planner (~80 ns CPU, 0 pad rows)
// =================================================================================================

struct KnapsackSlotInput {
    bool  active         = false;
    bool  stop           = false;
    bool  sam_hit        = false;
    bool  mtp_calibrated = false; ///< true when alpha_mtp reflects observed ratio-of-sums verdicts
    int   room           = 0;     ///< max additional drafts respecting context & max_new
    int   sam_n          = 0;     ///< available confident SAM draft tokens
    int   mtp_avail      = 0;     ///< available real MTP draft tokens (raw_avail or sl.n_drafts)
    float alpha_mtp      = 0.0f;  ///< per-slot 15/16 ratio-of-sums MTP acceptance rate (0 -> default)
    float alpha_sam      = 0.0f;  ///< per-slot 15/16 ratio-of-sums SAM acceptance rate (0 -> 0.94f)
    float mtp_p[8]       = {};    ///< per-step draft probabilities [0..mtp_avail-1]
};

struct KnapsackCostConfig {
    bool  cost_aware        = false; ///< STRATA_INDIRECT_KNAPSACK_COST_AWARE (default 0 -> legacy)
    float t_fixed           = 5.0f;  ///< fixed per-step overhead (attn/GDN/PLE/launch) in ms-equiv
    float c_moe             = 0.078f;///< per-unique-expert MoE HBM cost in ms-equiv (4090 Qwen4-35B)
    float hysteresis_margin = 0.03f; ///< min relative score gain required to switch bucket target_S
    int   prev_target_S     = 0;     ///< previous round's bucket target_S (0 = unset)
};

struct KnapsackSlotDecision {
    bool use_sam     = false;
    int  draft_count = 0;       ///< allocated drafts in [0..room]
};

struct KnapsackGroupPlan {
    KnapsackSlotDecision slots[kIndirectMaxRuns]{};
    int total_rows = 0;
    int target_S   = 0;         ///< chosen coarse bucket target in {6,8,12,16} (or max_reachable < 6)
};

/// Expected unique routed experts per layer for S tokens under Qwen4-35B-A3B (E=256, k=8):
///   U(S) = 256 * (1 - (31/32)^S).
inline float moe_union_expected_experts(int S) noexcept {
    if (S <= 0) return 0.0f;
    float p_miss = 1.0f;
    const int n = (std::min)(S, kIndirectMaxT);
    for (int i = 0; i < n; ++i) p_miss *= (31.0f / 32.0f);
    return 256.0f * (1.0f - p_miss);
}

/// Exact greedy marginal-utility heterogeneous knapsack over `n_slots` slots in a group:
///   - Starts every active slot at 1 anchor row (`d=0`).
///   - Legacy (`cost_cfg == nullptr || !cost_cfg->cost_aware`): locks `target_S` onto the largest
///     feasible bucket in `{16, 12, 8, 6}` (or `max_reachable < 6`) and runs Pass 1 + Pass 2 top-up.
///   - Cost-aware (`cost_cfg->cost_aware`): calibrates per-slot MTP/SAM survival probabilities from
///     ratio-of-sums `alpha_mtp`/`alpha_sam` and picks `target_S in {6, 8, 12, 16}` maximizing
///     `E[accepted(S)] / (t_fixed + c_moe * U_expected(S))` with hysteresis against `prev_target_S`.
inline KnapsackGroupPlan plan_indirect_knapsack_group(const KnapsackSlotInput* in, int n_slots,
                                                      int t_cap, int max_slot_rows,
                                                      const KnapsackCostConfig* cost_cfg = nullptr) noexcept {
    KnapsackGroupPlan out{};
    if (in == nullptr || n_slots <= 0) return out;
    const bool cost_aware = (cost_cfg != nullptr && cost_cfg->cost_aware);
    const int n = (std::min)(n_slots, kIndirectMaxRuns);
    const int slot_max_d = (std::max)(0, max_slot_rows - 1);

    int max_d[kIndirectMaxRuns]{};
    float cum_q[kIndirectMaxRuns][8]{};
    bool is_sam[kIndirectMaxRuns]{};

    int total = 0;
    int max_reachable = 0;
    for (int i = 0; i < n; ++i) {
        if (!in[i].active) continue;
        ++total;
        ++max_reachable;
        if (in[i].stop || in[i].room <= 0 || slot_max_d <= 0) continue;
        if (in[i].sam_hit && in[i].sam_n > 0) {
            is_sam[i] = true;
            max_d[i] = (std::min)({in[i].room, in[i].sam_n, slot_max_d, 7});
            if (cost_aware && in[i].alpha_sam > 0.0f) {
                const float a_sam = (std::max)(0.05f, (std::min)(0.99f, in[i].alpha_sam));
                float pc = 1.0f;
                for (int j = 0; j < max_d[i]; ++j) {
                    pc *= a_sam;
                    cum_q[i][j] = pc;
                }
            } else {
                // Confident SAM hits yield ~0.92..0.95 per token; gentle monotonic tie-break prefers earlier steps.
                for (int j = 0; j < max_d[i]; ++j) {
                    cum_q[i][j] = 0.94f - 0.01f * static_cast<float>(j);
                }
            }
        } else if (in[i].mtp_avail > 0) {
            is_sam[i] = false;
            max_d[i] = (std::min)({in[i].room, in[i].mtp_avail, slot_max_d, 7});
            const float a_fallback = (cost_aware && in[i].alpha_mtp > 0.0f)
                                         ? (std::max)(0.05f, (std::min)(0.99f, in[i].alpha_mtp))
                                         : 0.68f;
            const float a_cap = (cost_aware && in[i].mtp_calibrated && in[i].alpha_mtp > 0.0f)
                                    ? (std::max)(0.05f, (std::min)(0.99f, in[i].alpha_mtp * 1.15f))
                                    : 1.0f;
            float pc = 1.0f;
            for (int j = 0; j < max_d[i]; ++j) {
                const float raw = in[i].mtp_p[j];
                float pj = (raw > 0.0f && raw <= 1.0f) ? raw : a_fallback;
                if (pj > a_cap) pj = a_cap;
                pc *= pj;
                cum_q[i][j] = pc;
            }
        }
        max_reachable += max_d[i];
    }

    const int active_anchors = total;
    const int eff_cap = (std::max)(active_anchors, (std::min)(t_cap, kIndirectMaxT));
    max_reachable = (std::min)(max_reachable, eff_cap);

    int target_S = max_reachable;
    if (cost_aware) {
        // Collect all candidate draft survival probabilities in descending order for exact concave E[accepted(S)].
        float all_q[kIndirectMaxRuns * 7]{};
        int n_q = 0;
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < max_d[i]; ++j) {
                if (cum_q[i][j] > 0.0f && n_q < kIndirectMaxRuns * 7) all_q[n_q++] = cum_q[i][j];
            }
        }
        std::sort(all_q, all_q + n_q, [](float a, float b) { return a > b; });

        static constexpr int kBuckets[4] = {6, 8, 12, 16};
        const float tf = (std::max)(0.01f, cost_cfg->t_fixed);
        const float cm = (std::max)(0.0f, cost_cfg->c_moe);
        const float margin = (std::max)(0.0f, cost_cfg->hysteresis_margin);

        auto score_for_S = [&](int S) noexcept -> float {
            const int take = (std::max)(0, (std::min)(n_q, S - active_anchors));
            float ea = static_cast<float>(active_anchors);
            for (int k = 0; k < take; ++k) ea += all_q[k];
            return ea / (tf + cm * moe_union_expected_experts(S));
        };

        int best_S = -1;
        float best_score = -1.0f;
        int prev_S = -1;
        float prev_score = -1.0f;
        for (int bi = 0; bi < 4; ++bi) {
            const int cand = kBuckets[bi];
            if (cand < active_anchors || cand > max_reachable || cand > eff_cap) continue;
            const float sc = score_for_S(cand);
            if (cand == cost_cfg->prev_target_S) {
                prev_S = cand;
                prev_score = sc;
            }
            if (best_S < 0 || sc > best_score) {
                best_S = cand;
                best_score = sc;
            }
        }
        if (best_S >= 0) {
            if (prev_S >= 0 && best_S != prev_S && best_score <= prev_score * (1.0f + margin)) {
                target_S = prev_S;
            } else {
                target_S = best_S;
            }
        } else {
            target_S = (std::max)(active_anchors, max_reachable);
        }
    } else {
        if (eff_cap >= 16 && max_reachable >= 16) {
            target_S = 16;
        } else if (eff_cap >= 12 && max_reachable >= 12) {
            target_S = 12;
        } else if (eff_cap >= 8 && max_reachable >= 8) {
            target_S = 8;
        } else if (eff_cap >= 6 && max_reachable >= 6) {
            target_S = 6;
        }
        target_S = (std::max)(active_anchors, target_S);
    }
    out.target_S = target_S;

    // Pass 1: greedy marginal-utility stealing down to min_q (0.35 below 12, 0.435 at >= 12).
    while (total < target_S) {
        const float min_q = (total >= 12) ? 0.435f : 0.35f;
        int best_i = -1;
        float best_q = min_q;
        for (int i = 0; i < n; ++i) {
            const int cur_d = out.slots[i].draft_count;
            if (cur_d >= max_d[i]) continue;
            const float q = cum_q[i][cur_d];
            if (q >= best_q) {
                if (best_i < 0 || q > best_q) {
                    best_q = q;
                    best_i = i;
                }
            }
        }
        if (best_i < 0) break;
        ++out.slots[best_i].draft_count;
        out.slots[best_i].use_sam = is_sam[best_i];
        ++total;
    }

    // Pass 2: Single-Graph Target-S Top-Up (ZERO pad rows, ZERO capture thrash).
    while (total < target_S) {
        int best_i = -1;
        float best_q = 0.0f;
        for (int i = 0; i < n; ++i) {
            const int cur_d = out.slots[i].draft_count;
            if (cur_d >= max_d[i]) continue;
            const float q = cum_q[i][cur_d];
            if (q > best_q) {
                best_q = q;
                best_i = i;
            }
        }
        if (best_i < 0) break;
        ++out.slots[best_i].draft_count;
        out.slots[best_i].use_sam = is_sam[best_i];
        ++total;
    }
    out.total_rows = total;
    return out;
}

// =================================================================================================
// CUDA Indirect Consumer Kernel Entry Points (0 B ptxas reg-spills, sm_86 & sm_89 compatible, 0-ULP exact)
// =================================================================================================

namespace cuda {

/// Sites #11 & #12 helper: materialize per-row QsaAttnPools[n_qsa_stage][S] on GPU from
/// `d_tbl->qsa[qi_l].attn_pools[d_desc->row_slot[t]]` in 1 tiny launch so `qsa_decode_attn_slots_indirect`
/// (and worksteal + q4_vec128) runs unchanged at 100% peak speed.
bool materialize_indirect_qsa_pools_agx(
    const IndirectSlotMapDesc* d_desc, const IndirectSlotTableDev* d_tbl,
    strata::kernels::QsaAttnPools* d_row_pools, int n_qsa_stage, int S, void* stream) noexcept;

/// Site #6: indirect QSA indexer tail snapshot into `tail_snap_b[(b * nQall + qi_l) * TS]`.
bool qsa_idx_snap_indirect_agx(
    const IndirectSlotMapDesc* d_desc, const IndirectSlotTableDev* d_tbl,
    int qi_l, int64_t nQall, int64_t TS, float* tail_snap_b, int max_runs, void* stream) noexcept;

/// Site #9 (+ TileB R=2): indirect FP32 exact QSA block scoring reading each slot's
/// `idx_pooled`/`idx_dead` ONCE per TileB R=2 query pair (`2x` BW cut, 0-ULP).
bool qsa_block_scores_indirect_tileb_agx(
    const IndirectSlotMapDesc* d_desc, const IndirectSlotTableDev* d_tbl,
    int qi_l, const float* q_idx, const int32_t* steps, int nq,
    int64_t max_blocks, const strata::kernels::QsaShapes& s, float* scores, void* stream) noexcept;

/// Sites #1 & #2: indirect PLE postops (direct + rewind + `d_ple_prev_b[brow]`).
bool try_ple_postops_indirect_agx(
    const IndirectSlotMapDesc* d_desc, const IndirectSlotTableDev* d_tbl,
    const float* projected_key, float* hidden, const float* value,
    const float* norm_key, const float* norm_query, const float* norm_conv,
    const uint16_t* conv1d_f16, int T, float* snap_or_norm_out,
    bool keep_rows, bool rewind_mode, int cc, void* stream,
    float* gate_scale_scratch) noexcept;

/// Site #13 (PLE rewind commit): indirect PLE history rewind commit (`STRATA_PLE_HISTORY_REWIND=1`).
bool try_ple_history_rewind_commit_indirect_agx(
    const IndirectSlotMapDesc* d_desc, const IndirectSlotTableDev* d_tbl,
    const float* norm_win, const int32_t* commit_buf_base, int64_t commit_stride,
    int max_runs, int dim, void* stream) noexcept;

/// Sites #3 & #4: indirect GDN decode prep (`run_ab=true` fused conv+ab; `run_ab=false` conv-only).
bool try_gdn_decode_prep_fused_indirect_agx(
    const IndirectSlotMapDesc* d_desc, const IndirectSlotTableDev* d_tbl,
    int gdn_local_idx, uint64_t gdn_floats, uint64_t conv_off,
    const float* qkv, const float* conv_w, float* hbuf,
    int channels, int qk_heads, float eps, bool commit, bool run_ab,
    const float* x, const uint16_t* w_alpha, const uint16_t* w_beta,
    const float* dt, const float* ssm_a, float* gate, float* beta,
    int n_embd, int h_v, int n_tok, void* stream) noexcept;

/// Site #5a: indirect DeltaLog Split-4 GDN verify (`gdn_replay_ssm_agx.cu`).
bool try_gdn_deltalog_split4_verify_indirect_agx(
    const IndirectSlotMapDesc* d_desc, const IndirectSlotTableDev* d_tbl,
    int gdn_local_idx, uint64_t gdn_floats,
    const float* hbuf, int C, const float* gate, const float* beta,
    const float* z, const float* gamma, float eps, float* y,
    int h_k, int h_v, int n_tok, bool self_commit, void* xq_out, void* stream) noexcept;

/// Site #5b: indirect direct-state GDN verify + out-norm/Q8_1 fallback (`gdn_groups_w64_agx.cu`).
bool try_gdn_groups_w64_indirect_agx(
    const IndirectSlotMapDesc* d_desc, const IndirectSlotTableDev* d_tbl,
    int gdn_local_idx, uint64_t gdn_floats,
    const float* h, int conv_channels, const float* gate, const float* beta,
    const float* z, const float* gamma, float eps, float* y,
    int h_k, int h_v, int n_tok, bool commit, const int32_t* one_keep_dev,
    void* xq_out, void* stream) noexcept;

/// Site #7 (Zero-Shadow & FP32 unpaged): indirect QSA indexer append (`qsa_indexer_tc_zeroshadow_agx.cu`).
bool try_qsa_zs_append_indirect_agx(
    const IndirectSlotMapDesc* d_desc, const IndirectSlotTableDev* d_tbl,
    int qi_l, int zs_mode, int max_runs,
    const float* raw, const int32_t* pos, int pos_stride,
    const float* gamma, float epsilon,
    const strata::kernels::QsaShapes& s, const strata::kernels::RopeScaling& scaling,
    void* stream) noexcept;

/// Site #7 (paged/unpaged FP32 exact fallback) & Site #13 (deferred commit QSA ZS):
bool try_qsa_indexer_append_fp32_indirect_agx(
    const IndirectSlotMapDesc* d_desc, const IndirectSlotTableDev* d_tbl,
    int qi_l, int max_runs,
    const float* raw, const int32_t* pos, int pos_stride,
    const float* gamma, float epsilon,
    const strata::kernels::QsaShapes& s, const strata::kernels::RopeScaling& scaling,
    void* stream) noexcept;

bool try_qsa_zs_commit_indirect_agx(
    const IndirectSlotMapDesc* d_desc, const IndirectSlotTableDev* d_tbl,
    int qi_l, int zs_mode, int max_runs, int64_t nQ_b, int64_t commit_stride,
    const float* raw_win, const float* tail_snap_b, const int32_t* commit_src_base,
    const float* gamma, float epsilon,
    const strata::kernels::QsaShapes& s, const strata::kernels::RopeScaling& scaling,
    void* stream) noexcept;

/// Site #8 (+ TileB R=2): indirect Zero-Shadow TC select (`qsa_indexer_tc_zeroshadow_agx.cu`).
bool try_qsa_zs_select_indirect_agx(
    const IndirectSlotMapDesc* d_desc, const IndirectSlotTableDev* d_tbl,
    int qi_l, int zs_mode, const float* q_idx, const int32_t* steps,
    int64_t nq, int64_t max_blocks, int64_t cap,
    const strata::kernels::QsaShapes& s, int32_t* ids, void* stream) noexcept;

/// Site #10: indirect Q4_0 KV append (`qsa_decode_attn_agx.cu`).
bool try_kv_append_q4_indirect_agx(
    const IndirectSlotMapDesc* d_desc, const IndirectSlotTableDev* d_tbl,
    int qi_l, int n_tokens,
    const int32_t* steps, int step_stride,
    const float* kcur, const float* vcur, int cur_stride,
    int kv_heads, int head_dim, int page_size, void* stream) noexcept;

/// Sites #13 & #14: indirect deferred stage commit mega-kernel (`commit_mega_agx.cu`,
/// dynamically resolves `gdn_deltalog_ring[b]` + `gdn_state_base[b]` + QSA + PLE from `d_tbl`).
bool try_commit_mega_indirect_agx(
    const IndirectCommitMegaParamAgx& param,
    const IndirectSlotMapDesc* d_desc,
    const IndirectSlotTableDev* d_tbl,
    void* stream) noexcept;

}  // namespace cuda
}  // namespace strata::agx
