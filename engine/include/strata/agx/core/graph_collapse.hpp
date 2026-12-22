// include/strata/agx/core/graph_collapse.hpp - Pure CPU helpers for STRATA_GRAPH_KEY_COLLAPSE / BatchStepMeta.
//
// WARNING: Do NOT collapse Verifier::bkey() until ALL slot-dependent kernels inside record_window()
// and commit_slot_prefixes_async() dispatch through their *_meta variants when batch_meta_collapsed is active.
// Missing kernels in engine/src/agx/cuda/ (must be ported before wiring verify.cpp):
//   - kv_append_q4_meta
//   - kv_append_q8_meta
//   - kv_stream_resolve_meta
//   - native_qsa_indexer_append_meta
//   - native_qsa_indexer_append_steps_layers_meta
//   - ple_block_projected_meta (thin wrapper over existing ple_postops_meta)
#pragma once

#include "strata/agx/core/batch_meta.hpp"

#include <cstdint>
#include <cstring>

namespace strata::agx::decode {

enum class CollapsedGraphKind : int32_t {
    Run = -1,
    Persist = -2,
    DeferredCommit = -3,
};

inline constexpr int32_t collapsed_key_tag(CollapsedGraphKind kind) noexcept {
    return static_cast<int32_t>(kind);
}

/// Bucket batch row count S into graph-capture tiers matching batch_group_graphs_ckpt_test.
inline constexpr int batch_s_tier(int S, int b_group_max, bool bgg_on) noexcept {
    if (bgg_on) {
        if (S <= 1) return 1;
        if (S <= 2) return 2;
        if (S <= 3) return 3;
        if (S <= 4) return 4;
        if (S <= 5) return 5;
        if (S <= 8) return 8;
        if (S <= 12) return 12;
        if (S <= 16) return 16;
        if (S <= 24) return 24;
        if (S <= 32) return 32;
        if (b_group_max > 4) {
            if (S <= 48) return 48;
            if (S <= 64) return 64;
        }
        return S;
    }
    if (S <= 1) return 1;
    if (S <= 4) return 4;
    if (S <= 8) return 8;
    if (S <= 16) return 16;
    return S;
}

inline constexpr int effective_s_key(int S, int max_t, bool s_tiers_on, int b_group_max, bool bgg_on) noexcept {
    if (!s_tiers_on) return S;
    const int t = batch_s_tier(S, b_group_max, bgg_on);
    return t <= max_t ? t : S;
}

/// Populate a contiguous-run BatchStepMeta for rows[0..S-1]. Returns false if bounds are exceeded.
inline bool fill_batch_step_meta(strata::kernels::BatchStepMeta& out,
                                 const int* rows,
                                 int S,
                                 int cap_S,
                                 int hbase,
                                 int n_slots) noexcept {
    if (rows == nullptr || S < 1 || S > strata::kernels::kBatchMaxRows || cap_S < S ||
        cap_S > strata::kernels::kBatchMaxRows || n_slots < 1) {
        return false;
    }
    std::memset(&out, 0, sizeof(out));
    out.hbase = hbase;
    out.active_S = S;
    out.cap_S = cap_S;
    int n_runs = 0;
    for (int i = 0; i < S; ) {
        const int slot = rows[i];
        if (slot < 0 || slot >= n_slots) return false;
        int j = i + 1;
        while (j < S && rows[j] == slot) ++j;
        if (n_runs >= strata::kernels::kBatchMaxRuns) return false;
        out.run_slot[n_runs] = slot;
        out.run_first[n_runs] = i;
        out.run_ntok[n_runs] = j - i;
        out.row_is_run_head[i] = 1;
        for (int k = i; k < j; ++k) {
            out.row_slot[k] = slot;
#if defined(STRATA_AGX_EXT) || defined(STRATA_Q4_OPT)
            out.row_run_head[k] = i;
#endif
        }
#if defined(STRATA_AGX_EXT) || defined(STRATA_Q4_OPT)
        if (slot < strata::kernels::kBatchGdnMaxSlots) {
            out.slot_n_tok[slot] += (j - i);
        }
#endif
        ++n_runs;
        i = j;
    }
    out.n_runs = n_runs;
    return true;
}

/// Populate a contiguous-run BatchCommitMeta for rows[0..S-1]. Returns false if bounds are exceeded.
inline bool fill_batch_commit_meta(strata::kernels::BatchCommitMeta& out,
                                   const int* rows,
                                   int S,
                                   int hbase,
                                   int n_slots) noexcept {
    if (rows == nullptr || S < 1 || S > strata::kernels::kBatchMaxRows || n_slots < 1) {
        return false;
    }
    std::memset(&out, 0, sizeof(out));
    out.hbase = hbase;
    out.active_S = S;
    int n_runs = 0;
    for (int i = 0; i < S; ) {
        const int slot = rows[i];
        if (slot < 0 || slot >= n_slots) return false;
        int j = i + 1;
        while (j < S && rows[j] == slot) ++j;
        if (n_runs >= strata::kernels::kBatchMaxRuns) return false;
        out.run_slot[n_runs] = slot;
        out.run_first[n_runs] = i;
        out.run_ntok[n_runs] = j - i;
        ++n_runs;
        i = j;
    }
    out.n_runs = n_runs;
    return true;
}

}  // namespace strata::agx::decode
