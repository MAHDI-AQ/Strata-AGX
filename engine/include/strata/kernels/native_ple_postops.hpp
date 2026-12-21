#pragma once
#include "strata/kernels/ple.hpp"

namespace strata::kernels {
struct BatchStepMeta;

// Fixed qwen4exp single-token geometry: embd=2560, streams=4, history=9,
// convolution kernel=4/dilation=3. All buffers are caller-owned and capture-safe.
struct NativePlePostopsBuffers {
    float* key;        // 10240, normalized projected key
    float* query;      // 10240, temporary normalized hidden; may equal normalized
    float* gate;       // 4
    float* gated;      // 10240
    float* normalized; // 10240, append this to history AFTER this function
    float* conv;       // 10240
    float* result;     // 10240, may equal hidden exactly
};

// Matches pinned llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d CUDA
// build_ple AFTER the two projections. Only norm_key/query/conv and conv1d_f16
// fields of weights are used. Gamma is full [2560,4]; history is row-fastest
// [9,10240], and F16 taps are [4,10240]. Inputs must be finite.
// Require an explicit stream, nonnull aligned pointers and disjoint writable
// spans, with only the two exact aliases documented above allowed. No allocation
// or synchronization; retain every buffer through any captured graph execution.
void native_ple_postops(const float* projected_key, const float* hidden,
                        const float* value, const float* history,
                        const PleWeights& weights, const NativePlePostopsBuffers& buffers,
                        void* stream);

/// The prompt path: T tokens at once, element for element the arithmetic of T calls of native_ple_postops with
/// the history advanced after each.  `key` (T x 10240) holds the projected keys and is normalized in place;
/// `hidden` (T x 10240) becomes the result; `value` T x 2560; `query_norm` (T x 10240, the normalized hidden, then
/// the normalized gated values), `gated` (T x 10240) and `gate` (T x 4) are scratch; `history` (9 rows per
/// channel) is advanced past the T tokens.
void native_ple_postops_batch(float* key, float* hidden, const float* value, float* history, const PleWeights& w,
                              float* query_norm, float* gated, float* gate, int T, void* stream);

/// The verify window: native_ple_postops_batch whose norms divide by the column count at run time, exactly as
/// native_gr_rms_norm_weighted (the per-token path's) does, so every value is bitwise that of T native_ple_postops
/// calls with the history advanced after each; it also writes `snap` (T x 9 x 10240): the history after each token,
/// as the per-token path's copies leave it for the commit.
void native_ple_postops_batch_snap(float* key, float* hidden, const float* value, float* history, const PleWeights& w,
                                   float* query_norm, float* gated, float* gate, int T, float* snap, void* stream);
void native_ple_postops_meta(const float* projected_key, const float* hidden, const float* value,
                             int row_t, const BatchStepMeta* meta, float* const* slot_hists,
                             const PleWeights& weights, const NativePlePostopsBuffers& buffers, void* stream);

/// Batch rows by history pointer; repeated pointers advance serially in row order. Distinct histories must not
/// overlap. `histories` is a host array of T device-accessible pointers (T <= kWindowMaxT), copied into launch arguments;
/// `snap` may be null when no snapshots are needed.
void native_ple_postops_slot_batch(float* key, float* hidden, const float* value, float* const* histories,
                                   const PleWeights& w, float* query_norm, float* gated, float* gate, int T,
                                   float* snap, void* stream);

#ifdef STRATA_Q4_OPT
/// Opt-in (STRATA_QWEN4_PLE_BATCH_GATHER=1, default 0): single-node CUDA-graph-capturable
/// batched Stage-0 PLE postops + history advance + optional history snapshot across `n_rows`
/// collapsed-meta rows [row_t0, row_t0 + n_rows), 0-ULP bitwise identical to `n_rows` sequential
/// ple_block_projected_meta + ple_history_advance_meta + ple_hist_snap_meta launches.
void native_ple_postops_meta_batch(const float* projected_key, float* hidden, const float* value,
                                   int row_t0, int n_rows, const BatchStepMeta* meta,
                                   float* const* slot_hists, const PleWeights& weights,
                                   float* hist_snap, int64_t hs, void* stream);
#endif

} // namespace strata::kernels
