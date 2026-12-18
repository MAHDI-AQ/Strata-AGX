// include/strata/program/draft_kv_plan.hpp - which code computes the draft layer's prompt K/V for a chunk.
//
// One GPU: the prompt path's batched pass (E-9, `Prefill::draft_kv`) tries first and the drafter's own
// per-8-row pass (`MtpDrafter::prefill`) takes what it declines.  A layer split: only the drafter's own pass
// ran, until `STRATA_SPLIT_MTP_BATCH=1` (opt-in) lets the last stage's prompt path try E-9 as well.  The
// drafter's K/V then come from Q8_1 x Q8_0 MMQ instead of its own mmvq, so its drafts can differ a little; the
// target's tokens are decided by the verify window and do not.
//
// Pure (no GPU, no environment read): generate.cpp passes in what it knows.
#pragma once

#include <cstdlib>
#ifdef STRATA_Q4_OPT
#include <cstdint>
#endif

namespace strata::program::draft_kv {

/// `STRATA_SPLIT_MTP_BATCH`'s value: any whole number other than 0 turns it on; unset, empty, `0` and text
/// that is not a number leave it off.
inline bool split_env_on(const char* value) { return value != nullptr && std::atoi(value) != 0; }

/// Whether Prefill::run_impl on the last split stage may offload `on_chunk` to its background
/// `chunk_cb_worker` while advancing to the next micro-chunk.
/// When `STRATA_SPLIT_MTP_BATCH=1`, `on_chunk` re-enters `stages.back()->sp.draft_kv(...)`, which
/// carves scratch from `m.region` and submits work on `m.cs` / `m.up_ring` / `m.gemm` / `m.amax_mixed`;
/// overlapping that with the next micro-chunk's `run_impl` races those stage-owned resources and
/// corrupts activations / GDN state (#879 / illegal memory access). Keep `on_chunk` synchronous.
inline bool chunk_cb_offload_allowed(const char* split_mtp_batch_env) {
    return !split_env_on(split_mtp_batch_env);
}

struct Plan {
    bool try_batched = false;      ///< call Prefill::draft_kv for this chunk
    const char* why = nullptr;     ///< when `try_batched` is false only because of a missing prerequisite: what is missing
};

/// `use_mtp`: the engine runs a draft layer. `multi_gpu`: a layer split. `split_env`: split_env_on(...) of the
/// variable. `has_native_embed`: the GGUF-form token embedding table exists (a --native pack): the split's
/// last stage reads it, a single GPU's path can also gather from its own weights.
inline Plan plan(bool use_mtp, bool multi_gpu, bool split_env, bool has_native_embed) {
    Plan p;
    if (!use_mtp) return p;
    if (!multi_gpu) {
        p.try_batched = true;
        return p;
    }
    if (!split_env) return p;   // the default on a split: the drafter's own pass, nothing to say
    if (!has_native_embed) {
        p.why = "the split's last stage has no GGUF-form token embedding table (not --native)";
        return p;
    }
    p.try_batched = true;
    return p;
}

#ifdef STRATA_Q4_OPT
struct RingSinkRowRange {
    int64_t begin = 0;   ///< inclusive local row offset in [0, n]
    int64_t end = 0;     ///< exclusive local row offset in [0, n]
};

struct RingSinkPlan {
    RingSinkRowRange ranges[2];
    int n_ranges = 0;
    int64_t skipped_end_cell = -1;   ///< if > 0, logical cells below this (outside sink) were skipped
};

/// Compute the local row sub-ranges of `[cell0, cell0 + n)` that `Prefill::draft_kv` MUST compute.
/// When `rs_on && rs_sink_tok > 0` (`STRATA_MTP_KV_SINK_TOKENS`), tokens in `[0, rs_sink_tok)` are
/// always preserved even when `first_needed >= cell0 + n` (e.g., cold >16K prompts under
/// `STRATA_SPLIT_MTP_BATCH=1` + `STRATA_PREFILL_DISJOINT_DRAFT_SCRATCH=1`).
inline RingSinkPlan plan_ring_sink_ranges(int64_t cell0, int64_t n, int64_t first_needed,
                                          bool rs_on, int64_t rs_sink_tok) {
    RingSinkPlan out;
    if (n <= 0) return out;
    const int64_t r0 = (first_needed > cell0) ? (first_needed - cell0) : 0;
    const int64_t tail_begin = (r0 < n) ? r0 : n;
    if (!rs_on || rs_sink_tok <= 0) {
        if (tail_begin > 0) out.skipped_end_cell = cell0 + tail_begin;
        if (tail_begin < n) out.ranges[out.n_ranges++] = {tail_begin, n};
        return out;
    }
    const int64_t sink_end = (cell0 < rs_sink_tok)
                                 ? ((rs_sink_tok - cell0 < n) ? (rs_sink_tok - cell0) : n)
                                 : 0;
    if (sink_end > 0) {
        if (tail_begin <= sink_end) {
            // Sink prefix touches or overlaps the rolling tail: process as one contiguous range.
            out.ranges[out.n_ranges++] = {0, n};
            return out;
        }
        // Disjoint sink prefix [0, sink_end) + skipped gap [sink_end, tail_begin) + optional tail [tail_begin, n).
        out.ranges[out.n_ranges++] = {0, sink_end};
        out.skipped_end_cell = cell0 + tail_begin;
        if (tail_begin < n) out.ranges[out.n_ranges++] = {tail_begin, n};
        return out;
    }
    if (tail_begin > 0) out.skipped_end_cell = cell0 + tail_begin;
    if (tail_begin < n) out.ranges[out.n_ranges++] = {tail_begin, n};
    return out;
}

/// Maximum rows per ring batch so no two cells in one `kv_append` launch share a physical rolling slot.
inline int64_t ring_batch_cap_rows(int64_t n_slots, int64_t page_size, bool rs_on, int64_t rs_sink_tok) {
    if (page_size <= 0 || n_slots <= 1) return 0;
    const int64_t sink_pages = (rs_on && rs_sink_tok > 0) ? ((rs_sink_tok - 1) / page_size + 1) : 0;
    const int64_t eff_slots = n_slots - sink_pages;
    if (eff_slots <= 1) return 0;
    return ((eff_slots - 1) * page_size) & ~(int64_t) 63;
}
#endif

}  // namespace strata::program::draft_kv
