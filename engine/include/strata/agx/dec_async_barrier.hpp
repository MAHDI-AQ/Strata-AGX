#pragma once
// include/strata/agx/dec_async_barrier.hpp - Opt-in Decode Step Dead-Air & Deferred-Graph Collapse.
//
// Activated strictly via `STRATA_DEC_ASYNC_BARRIER_OPT=1` (default=0, upstream-identical when off):
//   1. Single-launch zero-reg-spill vectorized `float4` deferred-save kernel (`dc_save_rows_fused_agx`)
//      replacing 33-45 separate `cudaMemcpyAsync` D2D nodes + 2nd `cudaGraphLaunch(save_bm_)`,
//      eliminating 100% of `save_bm_` `cudaGraphExec_t` VRAM.
//   2. Grouped deferred commit capture (`gdn_conv_commit_groups` + `gdn_step_norm_groups` +
//      `native_qsa_indexer_append_groups`) collapsing 162-180 serial kernels/stage -> ~22 kernels
//      inside `dcommit_bm_` (cuts GPU commit time and shrinks `dcommit_bm_` VRAM ~8x).
//   3. LRU eviction of `save_bm_` & `dcommit_bm_` paired with `STRATA_BATCH_GRAPH_CAP` (fixes
//      latent monotonic graph-exec VRAM leak on tight-VRAM GPUs).
//   4. Zero-driver-call mapped GPU completion sentinel (`*h_done_seq_`) + skipping redundant
//      `cudaStreamQuery(copy_)` when `ar_on() == true` in `batch_poll()`.
//   5. Skip redundant `std::fflush(stdout)` in `finish_group()` when `STRATA_SHM_TOKEN_RING=1`
//      emitted all window tokens via shared memory without writing stdout.

#include "strata/agx/env.hpp"
#include "strata/agx/ext_state.hpp"

#include <chrono>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace strata::core {
struct ModelGeometry;
struct SessionState;
struct WeightTable;
}  // namespace strata::core

namespace strata::kernels {
struct QsaShapes;
struct RopeScaling;
}  // namespace strata::kernels

namespace strata::agx {

struct DcSaveFusedArgs {
    float*       dc_qkv      = nullptr;
    const float* qkv_l_base  = nullptr;
    float*       dc_h        = nullptr;
    const float* h_l_base    = nullptr;
    float*       dc_gate     = nullptr;
    const float* gate_l_base = nullptr;
    float*       dc_beta     = nullptr;
    const float* beta_l_base = nullptr;
    float*       dc_idx      = nullptr;
    const float* idx_l_base  = nullptr;
    float*       dc_hist     = nullptr;
    const float* hist_snap   = nullptr;
    int32_t      n_gdn       = 0;
    int32_t      n_qsa       = 0;
    int32_t      dc_rows     = 0;
    int32_t      max_t       = 0;
    int32_t      hbase       = 0;
    int32_t      S           = 0;
    int32_t      C           = 0;
    int32_t      HV          = 0;
    int32_t      ID          = 0;
    int32_t      HS          = 0;
    bool         has_ple     = false;
    void*        stream      = nullptr;
};

namespace cuda {

/// Single-launch, 0-reg-spill vectorized float4 deferred-commit row snapshot kernel.
/// Copies all stage-local GDN `(qkv, h, gate, beta)`, QSA `idx_raw`, and optional PLE `hist_snap`
/// rows `[0, S)` into `dc_*` at offset `hbase` with exact bitwise parity to the serial D2D loop.
bool try_dc_save_rows_fused_agx(const DcSaveFusedArgs& args) noexcept;

/// 0-reg-spill `<<<1, 1>>>` GPU completion sentinel (`__threadfence_system(); *m_done_seq = target_seq`).
bool try_dec_done_seq_signal_agx(uint32_t* m_done_seq, uint32_t target_seq, void* stream) noexcept;

}  // namespace cuda

/// Record touch timestamp for a deferred graph key (used for bounded LRU eviction).
void verifier_touch_dcommit_key_agx(ExtPtr<VerifierExt>& ext, const std::vector<int>& dkey) noexcept;

/// Evict least-recently-used `save_bm_` / `dcommit_bm_` entries exceeding `cap` (excluding
/// `keep_dkey`). Anti-Xid safe: synchronizes `stream` strictly before `cudaGraphExecDestroy`.
/// Fixes the latent monotonic VRAM leak where `evict_batch_graph()` skipped `save_bm_`/`dcommit_bm_`.
size_t verifier_evict_deferred_bm_agx(
    ExtPtr<VerifierExt>& ext,
    std::map<std::vector<int>, void*>& save_bm_opaque,
    std::map<std::vector<int>, void*>& dcommit_bm_opaque,
    const std::vector<int>* keep_dkey,
    size_t cap,
    void* stream,
    std::string& err) noexcept;

/// Typed adapter for `std::map<std::vector<int>, cudaGraphExec_t>` inside `verify.cpp`.
template <typename GraphExecT>
inline size_t verifier_evict_deferred_maps_agx(
    ExtPtr<VerifierExt>& ext,
    std::map<std::vector<int>, GraphExecT>& save_bm,
    std::map<std::vector<int>, GraphExecT>& dcommit_bm,
    const std::vector<int>* keep_dkey,
    size_t cap,
    void* stream,
    std::string& err) noexcept {
    // Only invoke heavy eviction when either map actually exceeds cap (or opt-in flag active).
    if (!env().dec_async_barrier_opt && save_bm.size() <= cap && dcommit_bm.size() <= cap) {
        return 0;
    }
    if (save_bm.size() <= cap && dcommit_bm.size() <= cap) return 0;
    std::map<std::vector<int>, void*> s_tmp, d_tmp;
    for (const auto& kv : save_bm)    s_tmp.emplace(kv.first, static_cast<void*>(kv.second));
    for (const auto& kv : dcommit_bm) d_tmp.emplace(kv.first, static_cast<void*>(kv.second));
    const size_t evicted = verifier_evict_deferred_bm_agx(ext, s_tmp, d_tmp, keep_dkey, cap, stream, err);
    if (evicted > 0) {
        for (auto it = save_bm.begin(); it != save_bm.end(); ) {
            if (s_tmp.find(it->first) == s_tmp.end()) it = save_bm.erase(it);
            else ++it;
        }
        for (auto it = dcommit_bm.begin(); it != dcommit_bm.end(); ) {
            if (d_tmp.find(it->first) == d_tmp.end()) it = dcommit_bm.erase(it);
            else ++it;
        }
    }
    return evicted;
}

/// Launch single-kernel fused `dc_save_rows_fused_agx` + optional mapped done-seq sentinel.
/// Returns true when handled (caller skips `cudaGraphLaunch(save_bm_[dkey], cs_)`).
bool verifier_try_fused_dc_save_agx(
    ExtPtr<VerifierExt>& ext,
    const strata::core::ModelGeometry& g,
    int64_t lb, int64_t le,
    int dc_rows, int max_t, int hbase, int S, bool has_ple,
    float* dc_qkv, const float* qkv_l,
    float* dc_h, const float* h_l,
    float* dc_gate, const float* gate_l,
    float* dc_beta, const float* beta_l,
    float* dc_idx, const float* idx_l,
    float* dc_hist, const float* hist_snap,
    void* stream, bool force_eager = false) noexcept;

/// Record grouped `dcommit_bm_` body (`gdn_conv_commit_groups` + `gdn_step_norm_groups` +
/// `native_qsa_indexer_append_groups`) inside `Verifier::capture_deferred`.
/// Returns 1 = handled cleanly, 0 = disabled / ineligible (run stock serial loop), -1 = error.
int verifier_try_record_grouped_dcommit_agx(
    const ExtPtr<VerifierExt>& ext,
    const strata::core::ModelGeometry& g,
    const strata::core::WeightTable& wt,
    const std::vector<strata::core::SessionState*>& slots,
    int64_t lb, int64_t le,
    const int* rows, int S, int hbase, int dc_rows, int max_t,
    bool has_ple, float eps,
    const strata::kernels::QsaShapes& s,
    const strata::kernels::RopeScaling& rope_sc,
    const float* dc_qkv, const float* dc_h, const float* dc_gate,
    const float* dc_beta, const float* dc_idx, const float* dc_hist,
    const float* z_buf, float* y_dummy, const float* tail_snap_b,
    int32_t* commitd, const int32_t* m_commitd,
    void* stream, std::string& err, bool force_eager = false) noexcept;

/// Arm the 0-reg-spill mapped GPU completion sentinel at the tail of `batch_launch_rows` / `batch_launch`.
void verifier_arm_done_seq_agx(ExtPtr<VerifierExt>& ext, bool ar_on, void* stream) noexcept;

/// Fast ~5 ns host-RAM poll check at entry of `batch_poll()` BEFORE `OnDevice` / `cudaStreamQuery`.
/// Returns true iff GPU sentinel proves the stream is still busy and within the 2 ms watchdog window.
bool verifier_fast_poll_pending_agx(
    const ExtPtr<VerifierExt>& ext,
    bool ar_on,
    std::chrono::steady_clock::time_point last_ring) noexcept;

/// Clear armed sentinel once `batch_poll()` observes completion (or error) and return whether
/// `cudaStreamQuery(copy_)` can be safely skipped (true when `dec_async_barrier_opt && ar_on`).
bool verifier_finish_fast_poll_agx(ExtPtr<VerifierExt>& ext, bool ar_on) noexcept;

/// Returns true iff `std::fflush(stdout)` in `finish_group()` can be skipped because
/// `STRATA_DEC_ASYNC_BARRIER_OPT=1`, the SHM token ring is genuinely active at runtime (so zero
/// `BT` lines fell back to stdout), and no `BDONE`/`nonfinite` stdout lines were printed.
inline bool dec_skip_stdout_flush_agx(bool stdout_written, bool shm_ring_active) noexcept {
    return env().dec_async_barrier_opt && shm_ring_active && !stdout_written;
}

}  // namespace strata::agx
