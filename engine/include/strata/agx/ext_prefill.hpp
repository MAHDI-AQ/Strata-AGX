#pragma once
// include/strata/agx/ext_prefill.hpp - Prefill BF16 Handoff, Async Checkpoint & 24-CTA PLE Postops Sidecar API.
//
// Keeps all Sprint E2-A prefill & PLE postops hook declarations strictly inside our owned header
// so core_hooks.hpp / env.hpp remain 100% conflict-free with decode/integration work.

#include "strata/agx/env_prefill.hpp"
#include "strata/agx/ext_state.hpp"
#include "strata/agx/prefill_graph_capture.hpp"

#include <cstdint>
#include <cstdio>
#include <functional>
#include <mutex>
#include <string>
#if !defined(__CUDACC__)
#include <future>
#include <vector>
#endif

namespace strata::core {
struct ConversationCheckpoint;
struct ModelGeometry;
struct SessionState;
struct WeightTable;
}  // namespace strata::core

namespace strata::kernels {
struct QsaAttnPools;
struct QsaShapes;
}  // namespace strata::kernels

namespace strata::core {
class GreenPartition;
}  // namespace strata::core

namespace strata::agx {

namespace cuda {

/// 0-ULP 24-CTA coalesced Stage-0 PLE slot-batch postops (sm_89+ gated, 0 B ptxas reg-spills).
/// Fuses all 6 native_ple_postops_slot_batch kernels into a single dim3(H=4, groups) launch with
/// bank-conflict-free SMEM history staging (`gcd(9, 32) == 1`) and exact 0-ULP bitwise parity.
/// Opt-in via STRATA_PLE_POSTOPS_FAST=1 (returns false when disabled, cc < 89, or invalid args).
bool try_ple_postops_slot_batch_24cta_sm89(
    const float* projected_key,
    float* hidden,
    const float* value,
    float* const* histories,
    const float* norm_key,
    const float* norm_query,
    const float* norm_conv,
    const uint16_t* conv1d_f16,
    int T,
    float* snap,
    int cc,
    void* stream,
    float* gate_scale_scratch) noexcept;

}  // namespace cuda

// =================================================================================================
// 1. Opt-In BF16 Prefill Stage Handoffs (STRATA_PF_HANDOFF_BF16=1, default 0)
// =================================================================================================

/// Consumer stage entry hook: when producer sent a chunk into `ext`, waits on piece/P2P events,
/// uploads (if host-staged), and unpacks into `dst_R` — or flips `dst_R` zero-copy to `R_slot[slot]`
/// for exact 0-ULP double-buffered BAR1-P2P / async-H2D handoffs (`+0.0 MiB` on S1..S3).
/// On Stage 0 when zero-copy BAR1-P2P is active, flips `dst_R` to `R_slot[hand_buf & 1]`, waits on
/// `zc_p2p_done_ev[slot]` on GPU, and returns 0 so Stage 0 embeds directly into `R_slot[slot]`.
/// Returns:  1 = handled (skip upstream FP32 handoff upload),
///           0 = inactive / Stage-0 embed into flipped `dst_R`,
///          -1 = CUDA error (`err` populated).
int prefill_bf16_handoff_receive_agx(
    ExtPtr<PrefillExt>& ext,
    int hand_buf,
    float*& dst_R,
    int64_t c0,
    int64_t T,
    int64_t D,
    void* stream,
    std::string& err) noexcept;

/// Register upstream's carved `m.R` base pointer & token capacity (`init` and `relayout`)
/// so double-buffered zero-copy BAR1-P2P uses `R_slot[0] = m.R_orig` (`0 MiB` extra) and
/// `R_slot[1] = d_bf16_in[1]` (`64 MiB`, replacing `d_bf16_in[0]` -> `+0.0 MiB` on S1..S3).
void prefill_register_r_base_agx(
    ExtPtr<PrefillExt>& ext,
    float* r_ptr,
    int64_t cap_T,
    int64_t D,
    bool layout_eligible) noexcept;

/// Enter a `Prefill::run_impl` scope for zero-copy double-buffered `R_slot[0..1]` pointer-flipping:
/// links stage chain eagerly, records `r_orig` / `run_max_T` (ramp-safe single-shot slot-1 sizing),
/// and validates eligibility (`!pf_r16 && !use_r16 && pf_cuda_graph==0 && !loop_on && !cyclic`).
void prefill_zc_begin_run_agx(
    ExtPtr<PrefillExt>& ext,
    ExtPtr<PrefillExt>* next_ext,
    float* r_orig,
    int64_t cap_T,
    int64_t run_max_T,
    int64_t D,
    void* stream,
    bool is_downstream,
    bool run_eligible) noexcept;

/// RAII exit guard for `Prefill::run_impl`: unconditionally restores `m.R = r_orig` and settles
/// any unrecorded Stage-3 / async-H2D consumer completion event on early exit.
void prefill_zc_leave_run_agx(
    ExtPtr<PrefillExt>& ext,
    float*& r_ref,
    float* r_orig,
    void* stream) noexcept;

/// Downstream `run_impl` tail synchronization: records Stage-3 `zc_stage_done_ev[slot]` (and deferred
/// non-P2P `unpack_done[slot]`), then synchronizes ONLY the prior slot (`slot ^ 1`) event instead
/// of blocking on the current chunk's `m.cs` (eliminating inter-chunk CPU launch bubbles while
/// bounding queue depth to 1 chunk ahead; `drain_pipeline` syncs the final chunk).
/// Returns:  1 = handled (skip upstream `cudaStreamSynchronize(m.cs)`),
///           0 = run upstream `cudaStreamSynchronize(m.cs)`,
///          -1 = CUDA error (`err` populated).
int prefill_zc_tail_sync_agx(
    ExtPtr<PrefillExt>& ext,
    bool is_downstream,
    bool has_next,
    bool force_full_sync,
    void* stream,
    std::string& err) noexcept;

/// Returns true when Stage N-1 can skip the blocking `cudaStreamSynchronize(m.cs)` before
/// `on_stage_chunk`/`on_chunk` (`STRATA_PF_ASYNC_CKPT >= 2`, multi-GPU final stage), letting
/// `draft_kv` execute directly on `m.cs` and ordering `cur_mtp.prefill` via GPU event.
bool prefill_can_skip_final_sync_agx(
    const ExtPtr<PrefillExt>& ext,
    int64_t done,
    const std::function<int64_t(int64_t)>& on_stage_ckpt_due = {}) noexcept;

/// Returns true when `Prefill::draft_kv` can skip its trailing `cudaStreamSynchronize(m.cs)`
/// on Stage N-1 because `zc_stage_done_ev[slot]` + `drain_pipeline` enforce GPU stream ordering.
bool prefill_can_skip_draft_sync_agx(const ExtPtr<PrefillExt>& ext) noexcept;

/// GPU-side event fence ordering `mtp_stream` after Stage N-1 `pf_stream` when `on_chunk` skipped
/// blocking `cudaStreamSynchronize(m.cs)` and falls back to `cur_mtp.prefill` (`p0 + T > first_needed`).
bool prefill_order_mtp_prefill_agx(
    ExtPtr<PrefillExt>& ext,
    void* pf_stream,
    void* mtp_stream,
    int64_t p0,
    int64_t T,
    int64_t first_needed,
    std::string& err) noexcept;

/// Begin a Stage-3 chunk under `STRATA_PF_ZERO_SYNC_S3=1`: allocates alternate `R_slot[1]` (with
/// 600 MiB free VRAM guard), waits on `s3_mtp_done_ev[slot]` on `stream` so `on_chunk` / `cur_mtp.prefill`
/// never races, and flips `dst_R` to `R_slot[slot]`. Fails closed (leaves `dst_R` unchanged, returns 0)
/// when disabled, not Stage N-1, VRAM floor is tight, or upstream P2P aliases `hand_in == r_orig`.
int prefill_s3_begin_chunk_agx(
    ExtPtr<PrefillExt>& ext,
    float*& dst_R,
    const float* hand_in,
    int64_t T,
    int64_t D,
    void* stream,
    std::string& err) noexcept;

/// Record post-`cur_mtp.prefill` completion event on `mtp_stream` for the active Stage-3 `R_slot`
/// so the next reuse of that slot waits on GPU (`cudaStreamWaitEvent`) before overwriting `R_slot`.
bool prefill_mark_mtp_prefill_done_agx(
    ExtPtr<PrefillExt>& ext,
    void* mtp_stream,
    int64_t p0,
    int64_t T,
    int64_t first_needed,
    std::string& err) noexcept;

/// Opt-in fused stage-exit `gr_write` + BF16 handoff pack (`STRATA_PF_EXIT_FUSE_PACK=1`, default 0).
/// Strictly gated on `pf_p2p_direct != 2 && pf_handoff_bf16 == 1` and non-steered FP32 `m.R` exits.
/// Returns true iff `m.R` was updated AND `ext->d_bf16_out` was populated bit-identically.
bool prefill_try_fused_exit_pack_agx(
    ExtPtr<PrefillExt>& ext,
    ExtPtr<PrefillExt>& next_ext,
    float* R,
    const float* bo,
    const float* inj,
    int64_t inj_ld,
    int64_t T,
    int64_t N,
    int64_t HC,
    void* stream) noexcept;

/// Arm per-stage stream completion events (`pf_stream`, optional `ver_stream`) for `checkpoint_at`
/// under `STRATA_PF_ASYNC_CKPT_PINNED=1` so pinned-ring D2H waits on GPU without `cudaDeviceSynchronize()`.
bool prefill_arm_ckpt_stream_ev_agx(
    ExtPtr<PrefillExt>& ext,
    void* pf_stream,
    void* ver_stream,
    std::string& err) noexcept;

/// Producer stage Phase 1 (before on_stage_chunk & next_run_.get()): packs `src_R` FP32 -> BF16
/// (64 MiB vs 128 MiB at C=4096; 32 MiB at C=2048). On host-staged links, streams pieces over a
/// dedicated non-blocking D2H side stream into double-buffered pinned host RAM and syncs only
/// `pack_done` (or `pack_done[slot^1]` under `STRATA_PF_HANDOFF_ASYNC_H2D=1` with double-buffered
/// outgoing staging). When `next_idle` is true (`!next_run_.valid()`), prewarms consumer async H2D
/// buffers under `next_ext->h2d_mu` so Chunk 0 overlaps immediately. On direct P2P links, packs
/// into `d_bf16_out[0]` and defers peer copy to `prefill_bf16_handoff_finish_agx` once
/// `next_run_.get()` completes.
/// Returns:  1 = handled (skip upstream FP32 D2H), 0 = disabled, -1 = error.
int prefill_bf16_handoff_begin_agx(
    ExtPtr<PrefillExt>& ext,
    ExtPtr<PrefillExt>& next_ext,
    int hand_buf,
    int hand_pieces,
    const float* src_R,
    int64_t T,
    int64_t D,
    void* src_stream,
    std::string& err,
    bool next_idle = false) noexcept;

/// Producer stage Phase 2 (right after next_run_.get()): completes P2P BF16 copy (if peer path)
/// and populates `next_ext`'s BF16 receive descriptor before `next_->run_impl` is submitted.
/// Returns:  1 = handled (skip upstream FP32 handoff pointer setup), 0 = disabled, -1 = error.
int prefill_bf16_handoff_finish_agx(
    ExtPtr<PrefillExt>& ext,
    ExtPtr<PrefillExt>& next_ext,
    int hand_buf,
    int hand_pieces,
    int64_t T,
    int64_t D,
    void* src_stream,
    std::string& err) noexcept;

/// Clear incoming BF16 handoff marker on a stage (used before layer-major / non-BF16 handoffs).
void prefill_bf16_handoff_clear_in_agx(ExtPtr<PrefillExt>& ext) noexcept;

// =================================================================================================
// 1b. Pure-Host State-Machine Policies & Packed-Conveyor Pieced-DMA-CE Handoff
// =================================================================================================

struct PrefillAsyncH2dOutPlan {
    int out_slot = 0;               // 0 or (slot&1) when double-buffered d_bf16_out[2] is active
    int d2h_fence_slot = -1;        // -1 = no prior D2H fence needed on cs before pack; 0/1 = d2h_done[slot]
    bool sync_pack_host = false;    // true when begin_agx must host-sync pack_done[sync_pack_slot]
    int sync_pack_slot = -1;        // slot^1 for async-H2D 1-chunk depth, or slot for blocking mode
};

/// Pure host-testable outgoing staging & pack_done sync planner for host-staged async D2H/H2D.
/// Guarantees that when single-buffered (`!use_dbl_out`), `cs` fences `d2h_done[last_d2h_buf]`
/// before packing so overwriting `d_bf16_out[0]` can never race an in-flight D2H copy; when
/// double-buffered (`use_dbl_out`), `cs` fences only `d2h_done[slot]` (`slot` reuse) so chunk k
/// packs in parallel with chunk k-1's D2H on `slot^1`.
inline constexpr PrefillAsyncH2dOutPlan prefill_plan_async_h2d_out_agx(
    int slot,
    bool use_dbl_out,
    int last_d2h_buf,
    bool d2h_in_flight_0,
    bool d2h_in_flight_1,
    bool async_h2d,
    bool shadow_skip_sync,
    bool pack_done_rec_0,
    bool pack_done_rec_1) noexcept {
    PrefillAsyncH2dOutPlan p{};
    const int s = slot & 1;
    p.out_slot = use_dbl_out ? s : 0;
    if (use_dbl_out) {
        const bool slot_in_flight = (s == 0) ? d2h_in_flight_0 : d2h_in_flight_1;
        p.d2h_fence_slot = slot_in_flight ? s : -1;
    } else if (last_d2h_buf >= 0) {
        const int lb = last_d2h_buf & 1;
        const bool lb_in_flight = (lb == 0) ? d2h_in_flight_0 : d2h_in_flight_1;
        p.d2h_fence_slot = lb_in_flight ? lb : -1;
    }
    if (shadow_skip_sync) {
        p.sync_pack_host = false;
        p.sync_pack_slot = -1;
    } else if (async_h2d) {
        const int prev = s ^ 1;
        const bool prev_rec = (prev == 0) ? pack_done_rec_0 : pack_done_rec_1;
        p.sync_pack_host = prev_rec;
        p.sync_pack_slot = prev_rec ? prev : -1;
    } else {
        p.sync_pack_host = true;
        p.sync_pack_slot = s;
    }
    return p;
}

/// Pure gate deciding whether host-staged handoff may borrow upstream `m.hand[0..1]` (`+0 MiB` pinned).
inline constexpr bool prefill_can_borrow_upstream_hand_agx(
    bool borrow_enabled,
    const void* hand0,
    const void* hand1,
    size_t upstream_bytes,
    size_t need_bytes) noexcept {
    return borrow_enabled && hand0 != nullptr && hand1 != nullptr &&
           need_bytes > 0u && upstream_bytes >= need_bytes;
}

/// Pure gate deciding whether Chunk-0 async H2D consumer prewarm is safe (`!next_run_.valid()`).
inline constexpr bool prefill_should_prewarm_async_h2d_agx(
    bool async_h2d,
    bool next_idle,
    bool slot_ready) noexcept {
    return async_h2d && next_idle && !slot_ready;
}

/// Pure gate deciding whether final-stage non-P2P async-H2D consumer may skip blocking `m.cs` sync.
inline constexpr bool prefill_should_async_h2d_tail_sync_agx(
    bool tail_sync_enabled,
    bool is_downstream,
    bool has_next,
    bool force_full_sync,
    bool unpack_event_ready) noexcept {
    return tail_sync_enabled && is_downstream && !has_next && !force_full_sync && unpack_event_ready;
}

struct PrefillPackedCeDecision {
    bool active = false;
    int fmt_mode = 0;           // 0 = exact 0-ULP FP32 (default), 1 = opt-in BF16
    size_t row_bytes = 0u;
    size_t total_bytes = 0u;
    bool need_alloc = false;
    const char* reason = "disabled";
};

/// Pure host-testable eligibility & format selector for packed-conveyor pieced DMA CE handoffs.
/// Default opt-in `STRATA_PREFILL_PACKED_HANDOFF_CE=1` runs FP32 (`0-ULP` exact); BF16 requires
/// explicit separate opt-in `STRATA_PREFILL_PACKED_HANDOFF_BF16=1`. Fails closed cleanly to the
/// baseline `p2p_r_done_ev` path on ZC `R_slot[1]` collision, pointer alias, tiny payload, or
/// insufficient free VRAM when buffers are not already sized `>= T_tot * row_bytes`.
inline constexpr PrefillPackedCeDecision prefill_eval_packed_handoff_ce_agx(
    bool ce_enabled,
    bool bf16_opt_in,
    int64_t T_tot,
    int64_t D,
    bool zc_busy,
    bool pointer_alias,
    size_t out_cap_bytes,
    size_t in_cap_bytes,
    bool alloc_floor_ok) noexcept {
    PrefillPackedCeDecision d{};
    if (!ce_enabled) {
        d.reason = "disabled";
        return d;
    }
    if (T_tot <= 0 || D <= 0) {
        d.reason = "empty-payload";
        return d;
    }
    if (zc_busy) {
        d.reason = "zc-r-slot-busy";
        return d;
    }
    if (pointer_alias) {
        d.reason = "pointer-alias";
        return d;
    }
    d.fmt_mode = bf16_opt_in ? 1 : 0;
    d.row_bytes = static_cast<size_t>(D) * (bf16_opt_in ? sizeof(uint16_t) : sizeof(float));
    d.total_bytes = static_cast<size_t>(T_tot) * d.row_bytes;
    if (d.total_bytes < (size_t(64) << 10)) {
        d.reason = "below-min-dma-ce-bytes";
        return d;
    }
    const bool caps_ready = (out_cap_bytes >= d.total_bytes) && (in_cap_bytes >= d.total_bytes);
    d.need_alloc = !caps_ready;
    if (d.need_alloc && !alloc_floor_ok) {
        d.reason = "vram-floor-fallback";
        return d;
    }
    d.active = true;
    d.reason = bf16_opt_in ? "packed-ce-bf16" : "packed-ce-fp32";
    return d;
}

/// Producer-side packed-conveyor pieced DMA CE handoff (`STRATA_PREFILL_PACKED_HANDOFF_CE=1`,
/// FP32 0-ULP default; `STRATA_PREFILL_PACKED_HANDOFF_BF16=1` opt-in BF16). Uses double-buffered
/// `next_ext->d_bf16_in[slot]` + `PfP2pPiecedDmaCeRouter` to decouple stage P2P DMA from `cs`.
/// Returns:  1 = enqueued on CE router (skip baseline `p2p_r_done_ev` wait + inline peer copy),
///           0 = disabled or fell back cleanly to baseline `p2p_r_done_ev`,
///          -1 = CUDA error (`err` populated).
int prefill_packed_handoff_enqueue_agx(
    ExtPtr<PrefillExt>& ext,
    ExtPtr<PrefillExt>& next_ext,
    int hand_buf,
    const float* src_R,
    int64_t T,
    int64_t D,
    void* src_stream,
    std::string& err) noexcept;

/// Consumer-side packed-conveyor pieced DMA CE receive: waits per-piece on `piece_ev[slot][i]`
/// (or `p2p_ev[slot]`), unpacks/copies from `d_bf16_in[slot]` into `dst_R`, and records
/// `unpack_done[slot]` on `stream` for the producer CE stream's next cycle.
/// Returns:  1 = received & unpacked, 0 = inactive (use baseline receive), -1 = CUDA error.
int prefill_packed_handoff_receive_agx(
    ExtPtr<PrefillExt>& ext,
    float* dst_R,
    int64_t T,
    int64_t D,
    void* stream,
    std::string& err) noexcept;

/// Unconditionally drain the per-device `PfP2pPiecedDmaCeRouter` CE stream and clear packed CE
/// handoff tracking state (called on error exits, `PackedDrainGuard`, Sarathi yield, and drain).
void prefill_packed_handoff_drain_agx(ExtPtr<PrefillExt>& ext) noexcept;

// =================================================================================================
// 2. Opt-In Non-Blocking Per-Stage Periodic Checkpoints (STRATA_PF_ASYNC_CKPT=1, default 0)
// =================================================================================================

/// Bind per-stage low-priority Green Context prefill streams and G3 token threshold onto a stage.
void prefill_bind_green_streams_agx(
    ExtPtr<PrefillExt>& ext,
    void* green_pf_cs,
    void* green_pf_side,
    int64_t min_tokens) noexcept;

/// Decide whether a `Prefill::run_impl` invocation of `n_tokens` should switch onto the bound
/// Green Context prefill streams (requires `decode_active && n_tokens >= min_tokens`, so solo
/// prefills with 0 active decode slots stay on 100% full-GPU SMs). Returns true iff switched,
/// outputting `(out_cs, out_side)` for `set_compute_stream`.
bool prefill_enter_green_run_agx(
    ExtPtr<PrefillExt>& ext,
    int64_t n_tokens,
    bool decode_active,
    void* cur_cs,
    void*& out_cs,
    void*& out_side) noexcept;

/// Restore default prefill stream after a Green Context run finishes (synchronizes `active_cs` first).
void* prefill_leave_green_run_agx(
    ExtPtr<PrefillExt>& ext,
    void* active_cs) noexcept;

/// Bind per-stage GreenPartition pointer onto `PrefillExt` so auxiliary prefill compute streams
/// (such as BAR1-P2P `p2p_stream`) stay confined to `prefill_ctx` with primary-ctx fallback.
void prefill_bind_green_partition_agx(
    ExtPtr<PrefillExt>& ext,
    const strata::core::GreenPartition* green_part) noexcept;

/// Per-chunk dynamic Green Context transition: re-evaluates `decode_active` (`g_share_blocked`)
/// across multi-chunk runs so Stage 0 never stays stuck on primary ctx or green ctx.
/// Returns +1 on enter-green, -1 on leave-green, 0 on unchanged (zero sync).
int prefill_sync_green_chunk_agx(
    ExtPtr<PrefillExt>& ext,
    int64_t remaining_tokens,
    bool decode_active,
    void* cur_cs,
    void*& out_cs,
    void*& out_side) noexcept;

/// Returns true iff `free_bytes` leaves at least 600 MiB free after allocating a `need_bytes` shadow buffer.
bool prefill_shadow_vram_floor_ok_agx(size_t free_bytes, size_t need_bytes) noexcept;

/// Returns true iff the per-device one-time `reason=reserve_floor` W8A8 warning has fired on `dev`.
bool pf_w8a8_reserve_warned_agx(int dev) noexcept;

/// Assemble multi-GPU stage checkpoint parts off-thread on Stage N-1 (`STRATA_PF_ASYNC_CKPT=2`),
/// releasing `part_mu` before invoking `checkpoint_at_fn` so Stages 0..N-2 never stall.
template <class MapT, class SaveFn, class SurvFn>
inline bool prefill_assemble_final_stage_ckpt_agx(
    std::mutex& part_mu,
    MapT& part_at,
    int64_t done,
    size_t n_parts,
    SaveFn&& checkpoint_at_fn,
    SurvFn&& survivable_fn,
    const std::string& ckpt_why,
    int64_t& pp_next_check,
    int64_t next_check_val,
    std::string& err) {
    typename MapT::mapped_type parts;
    {
        std::lock_guard<std::mutex> lk(part_mu);
        auto it = part_at.find(done);
        if (it != part_at.end()) parts = std::move(it->second);
        part_at.erase(part_at.begin(), part_at.upper_bound(done));
    }
    bool complete = parts.size() == n_parts;
    for (const auto& k : parts) {
#ifdef STRATA_WITH_LOOP
        complete = complete && (static_cast<int64_t>(k.ids.size()) == done);
#else
        complete = complete && !k.gdn.empty();
#endif
    }
    if (complete && !checkpoint_at_fn(done, &parts)) {
        if (!ckpt_why.empty() || !survivable_fn()) {
            err = "saving a conversation checkpoint failed" + ckpt_why;
            return false;
        }
        std::fprintf(stderr,
                     "strata serve: checkpoint at %lld skipped: its state could not be copied out (see "
                     "above); the request goes on without it\n",
                     static_cast<long long>(done));
    }
    pp_next_check = next_check_val;
    return true;
}

/// Pure testable batch-size resolver for `Prefill::draft_kv`.
/// Mandatory OOB guard: whenever `q8 || pf_gemm_w8a8_on`, strictly caps `B <= (m_T / hc) & ~63`
/// (`0` if `m_T / hc < 64` so `draft_kv` cleanly declines instead of overflowing `m_T`).
/// Raises `B` up to `2048` ONLY when `!q8 && !pf_gemm_w8a8_on` (or `m_T >= B * hc`).
int64_t prefill_resolve_draft_kv_batch_agx(
    int64_t B,
    int64_t m_T,
    int64_t hc,
    bool q8,
    bool pf_gemm_w8a8_on,
    bool uncap_opt_in) noexcept;

/// Cap `Prefill::draft_kv` batch rows unconditionally when `q8 || STRATA_PF_GEMM_W8A8 > 0` so dense
/// W8A8/Q8_1 activation scratch (`nb * hc <= m.T`) never overflows (`Xid 31`), and allow up to `B=2048`
/// ONLY when `!q8 && !pf_gemm_w8a8_on` (or explicitly sized `m_T`).
int64_t prefill_cap_draft_kv_batch_agx(int64_t B, int64_t m_T, int64_t hc, bool q8 = true) noexcept;

/// Execute final-stage periodic checkpoint handling: when `STRATA_PF_ASYNC_CKPT=2` submits
/// Stage N-1's shadow snapshot + off-thread D2H + assembly asynchronously; otherwise runs
/// the `=1` barrier + synchronous `on_stage_chunk`.
bool prefill_final_stage_ckpt_agx(
    ExtPtr<PrefillExt>& ext,
    int64_t done,
    void* stream,
    const std::function<bool(int64_t, std::string&)>& on_stage_chunk,
    std::string& err,
    const std::function<int64_t(int64_t)>& on_stage_ckpt_due = {}) noexcept;

/// Register upstream's already-allocated double-buffered pinned host handoff slots (`m.hand[0..1]`)
/// so `STRATA_SM86_PF_HANDOFF_WC` reuses them with +0 MiB extra `cudaHostAlloc` pinned RAM.
void prefill_register_host_hand_agx(
    ExtPtr<PrefillExt>& ext,
    void* hand0,
    void* hand1,
    size_t slot_bytes) noexcept;

/// Returns the working SessionState for Prefill::run_impl. When STRATA_PF_ASYNC_CKPT>=1 is enabled
/// on an intermediate stage with `on_stage_chunk`, redirects running state (gdn_state, ple_hist,
/// qsa idx_tail/idx_dead/idx_block_pos) to a per-stage ~20 MiB VRAM shadow buffer initialized by a
/// ~20 us D2D copy, keeping `real_ss` frozen for background `on_stage_chunk` D2H. Fails closed to
/// synchronous `real_ss` when deferred GDN, ReplaySSM/16-bit GDN, GDN COW fork, cyclic loop visits,
/// or <600 MiB free VRAM headroom applies.
strata::core::SessionState& prefill_working_session_agx(
    ExtPtr<PrefillExt>& ext,
    strata::core::SessionState& real_ss,
    const strata::core::ModelGeometry& g,
    void* stream,
    bool has_on_stage_chunk,
    bool is_intermediate,
    bool is_cyclic = false,
    bool ckpt_can_fire = true) noexcept;

#if !defined(__CUDACC__)
/// RAII helper overlapping CPU Suffix Automaton (`sfx.append`) construction with multi-GPU
/// prompt prefill (`read_part`) when prompt `ids` are immutable; unconditionally joins on exit.
struct ScopedAsyncSfxBuild {
    std::future<void> fut;
    bool active = false;

    template <class SfxT>
    void start(SfxT& sfx, const std::vector<int64_t>& ids) {
        if (active || ids.empty()) return;
        active = true;
        fut = std::async(std::launch::async, [&sfx, &ids]() {
            sfx.reset();
            if (sfx.sam_mode() && !ids.empty()) {
                std::vector<int32_t> ids32(ids.size());
                for (size_t i = 0; i < ids.size(); ++i) ids32[i] = static_cast<int32_t>(ids[i]);
                sfx.append(ids32.data(), ids32.size());
            } else {
                for (int64_t t : ids) sfx.append(static_cast<int32_t>(t));
            }
            sfx.set_prompt_len(ids.size());
        });
    }

    bool join() {
        if (!active) return false;
        active = false;
        if (fut.valid()) fut.get();
        return true;
    }

    ~ScopedAsyncSfxBuild() {
        if (fut.valid()) {
            try { fut.get(); } catch (...) {}
        }
    }
};
#endif

/// Submit `on_stage_chunk(done, err)` asynchronously after a ~20 us on-GPU D2D snapshot from
/// working shadow `B` -> frozen `real_ss` (`A`). When `on_stage_ckpt_due` is set, returns `0`
/// for non-checkpoint chunks (0 D2D, 0 event, 0 worker wakeup) or `next_due` (`> done`, or `1`
/// if unknown) when due — preventing chunk `c+1` from stalling on `join_ckpt_locked` if chunk
/// `c`'s worker has not yet advanced `part_next[i]`.
bool prefill_async_ckpt_submit_agx(
    ExtPtr<PrefillExt>& ext,
    int64_t done,
    void* stream,
    const std::function<bool(int64_t, std::string&)>& on_stage_chunk,
    std::string& err,
    const std::function<int64_t(int64_t)>& on_stage_ckpt_due = {}) noexcept;

/// True iff `STRATA_SPARSE_GDN_ANCHORS=1` (with `gdn_cow_fork==0`) and at least one natural
/// anchor boundary (`K_anchor = 4096`) falls inside `(pos0, pos0 + n]`. Used by
/// `prefill_working_session_agx` so async shadow D2D stays armed even when `--prompt-cache-every`
/// is disabled or coarser than `K_anchor`.
bool prefill_sparse_anchor_can_fire_agx(int64_t pos0, int64_t n, int64_t idx_block) noexcept;

/// On the final stage before `on_chunk`, ensure all predecessor stages' async checkpoint saves
/// for `done` have completed cleanly ONLY when `done` is an actual checkpoint boundary (returning
/// true immediately on non-checkpoint chunks so earlier saves overlap across 4-8 chunks), and arm
/// the final stage's snapshot event on `stream` for pinned-ring D2H save.
bool prefill_async_ckpt_barrier_up_to_agx(
    ExtPtr<PrefillExt>& ext,
    int64_t done,
    std::string& err,
    const std::function<int64_t(int64_t)>& on_stage_ckpt_due = {},
    void* stream = nullptr) noexcept;

/// Save one stage's running-state checkpoint (`gdn`, `ple`, `tails`, `dead`, `block_pos`) through
/// that stage's dedicated `ckpt_d2h_stream` + `2 x 4 MiB` `cudaHostAllocPortable` ping-pong pinned
/// ring (bypassing global `CkptAsync`/`CkptGather` singletons). Output is bit-exact (`memcmp == 0`)
/// to upstream `conversation_checkpoint_save`.
/// Returns:  1 = saved cleanly via pinned ring,
///           0 = opt-in inactive / unsupported mode / ring alloc fallback (caller runs upstream save),
///          -1 = CUDA error (`err` populated and logged).
int prefill_save_stage_ckpt_pinned_agx(
    ExtPtr<PrefillExt>& ext,
    strata::core::ConversationCheckpoint& dst,
    const strata::core::SessionState& ss,
    const strata::core::ModelGeometry& g,
    int64_t lb,
    int64_t le,
    int64_t done,
    std::string& err) noexcept;

/// Mark whether subsequent `prefill_on_drain_agx` calls along this stage chain should commit the
/// working shadow `B -> real_ss` (`true` on successful run, `false` on cancel/error/exception).
void prefill_set_drain_commit_agx(ExtPtr<PrefillExt>& ext, bool commit_shadow) noexcept;

/// Called during `Prefill::drain_pipeline` on every stage: drains any in-flight BF16 side-stream
/// D2H, joins any in-flight async checkpoint worker, syncs `ckpt_d2h_stream`, and (ONLY when
/// `commit_shadow && ext->drain_commit_shadow`) copies final shadow running state `B -> A` back
/// into `real_ss` (including `ple_prev`).
bool prefill_on_drain_agx(
    ExtPtr<PrefillExt>& ext,
    strata::core::SessionState* real_ss,
    const strata::core::ModelGeometry* g,
    void* stream,
    std::string& err,
    bool commit_shadow = true) noexcept;

// =================================================================================================
// 3. Opt-In Producer-Fused HC-Mix / RMSNorm -> Q8_1 (STRATA_PF_FUSE_RMS_Q8=1, default 0)
// =================================================================================================

/// Fuses `gr_mix_r` (R, rs, w_norm, gated -> mixed, mixed_bf, mixed_h) directly with canonical
/// 80 B/64-elem Q8_1 activation quantization (`xa_q8`) in one single pass (0 extra DRAM traffic,
/// bit-exact FP32 arithmetic). Returns true when handled (caller skips separate quantize_act_native).
bool prefill_try_fuse_gr_mix_q8_agx(
    const float* R,
    const float* rs,
    const float* w_norm,
    const float* gated,
    float* mixed,
    uint16_t* mixed_bf,
    uint16_t* mixed_h,
    void* xa_q8,
    int64_t T,
    void* stream) noexcept;

// =================================================================================================
// 4. Opt-In QSA Attention Gate + FWHT-256 Epilogue Fusion (STRATA_PF_QSA_GATE_EPILOGUE=1, default 0)
// =================================================================================================

/// Runs FP32-parity Tensor-Core QSA prompt attention with shared-KV SMEM (<32 KiB, 3 CTAs/SM for
/// q4_0 & int8), optional in-epilogue FWHT-256 (`rot_out`), and fused sigmoid attention gate directly
/// into FP16 `o16` (eliminating FP32 `attn`, `fwht256_inplace_cuda`, and `gate_attn` passes).
bool prefill_try_qsa_gated_attn_agx(
    const float* q,
    const strata::kernels::QsaAttnPools& pools,
    const int32_t* ids,
    const int32_t* steps,
    int64_t cap,
    const strata::kernels::QsaShapes& s,
    const float* qf,
    uint16_t* o16,
    int64_t ld16,
    int64_t n_q,
    bool rot_out,
    void* stream) noexcept;

// =================================================================================================
// 5. Opt-In SGLang CPP Dynamic Context-Length Chunk Shrinking (STRATA_PP4_DYNAMIC_SHRINK=1)
// =================================================================================================

/// Pure deterministic chunk length `T(pos0, c0)` for `Prefill::run_impl` and lookahead `ple_gather`.
/// Returns `min(C, n - c0)` identically when disabled or on downstream stages (`is_downstream`).
/// When enabled on stage 0 (`STRATA_PP4_DYNAMIC_SHRINK=1` or `STRATA_PP4_MICRO_CHUNK=dynamic`),
/// smoothly shrinks late 131K-262K chunks aligned to 64 (respecting `min_floor >= 512` / `stream_all_min`)
/// to equalize per-chunk QSA latency and cut PP4 drain bubbles.
int64_t prefill_dynamic_chunk_t_agx(
    const ExtPtr<PrefillExt>& ext,
    int64_t pos0,
    int64_t c0,
    int64_t n,
    int64_t base_chunk,
    int n_stages,
    bool is_downstream,
    int64_t min_floor) noexcept;

// =================================================================================================
// 6. Opt-In CUDA-Graph Micro-Chunk Prefill Cache (`STRATA_PF_CUDA_GRAPH=1`, default 0)
// =================================================================================================

void prefill_graph_begin_chunk_agx(
    ExtPtr<PrefillExt>& ext,
    int64_t chunk_T,
    int64_t pos0,
    const void* r_ptr,
    const strata::core::SessionState& ss,
    const strata::kernels::QsaShapes& s,
    bool has_handoff,
    bool chunk_features_ok,
    void* stream) noexcept;

bool prefill_graph_exec_segment_agx(
    ExtPtr<PrefillExt>& ext,
    uint32_t segment_id,
    bool segment_eligible,
    bool is_dynamic_moe,
    void* stream,
    const std::function<bool()>& body,
    uint32_t* segment_flags_inout,
    bool* was_replayed_out,
    std::string& err) noexcept;

void prefill_graph_invalidate_agx(ExtPtr<PrefillExt>& ext, void* stream) noexcept;
void prefill_graph_invalidate_session_agx(ExtPtr<PrefillExt>& ext, void* stream) noexcept;
bool is_stream_capturing_agx(void* stream) noexcept;

namespace cuda {

/// Producer-fused `gr_mix_r` -> FP32/BF16/FP16 + canonical 80 B/64-elem Q8_1 (`moe_prefill_i8_2cta_agx.cu`).
bool try_gr_mix_r_to_q8_nat80_agx(
    const float* R,
    const float* rs,
    const float* w_norm,
    const float* gated,
    float* mixed,
    uint16_t* mixed_bf,
    uint16_t* mixed_h,
    uint8_t* xa_q8,
    int64_t T,
    void* stream) noexcept;

/// Standalone producer-fused `RMSNorm(x, w, eps)` -> optional FP32/BF16 + canonical 80 B/64-elem Q8_1.
bool try_rmsnorm_to_q8_nat80_agx(
    const float* x,
    const float* w_norm,
    float eps,
    float* out_fp32,
    uint16_t* out_bf16,
    uint8_t* xa_q8,
    int64_t T,
    int64_t N,
    void* stream) noexcept;

/// QSA prompt attention + optional FWHT-256 + sigmoid attention-gate epilogue (`qsa_prompt_attn_agx.cu`).
bool try_qsa_prompt_attn_gated_agx(
    const float* q,
    const strata::kernels::QsaAttnPools& pools,
    const int32_t* ids,
    const int32_t* steps,
    int64_t cap,
    const strata::kernels::QsaShapes& s,
    const float* qf,
    uint16_t* o16,
    int64_t ld16,
    int64_t n_q,
    bool rot_out,
    void* stream) noexcept;

/// 4-warp/CTA Q4_0 V3 transposed Tensor-Core QSA prompt attention + FWHT-256 + gate (`qsa_prompt_attn_q4_v3_agx.cu`).
bool try_qsa_prompt_attn_q4_v3_agx(
    const float* q,
    const strata::kernels::QsaAttnPools& pools,
    const int32_t* ids,
    const int32_t* steps,
    int64_t cap,
    const strata::kernels::QsaShapes& s,
    const float* qf,
    uint16_t* o16,
    int64_t ld16,
    int64_t n_q,
    bool rot_out,
    int mode,
    void* stream) noexcept;

/// 2-warp cooperative Split-D 4-CTA/SM Q4_0 V4 QSA prompt attention + FWHT-256 + gate (`qsa_prompt_attn_q4_v4_agx.cu`).
/// mode=3: exact 0-ULP Ozaki (OZAKI_QK=true, OZAKI_PV=true + exact sum32);
/// mode=4: Asymmetric Ozaki (OZAKI_QK=true, OZAKI_PV=false + per-head qm + ex2.approx).
bool try_qsa_prompt_attn_q4_v4_agx(
    const float* q,
    const strata::kernels::QsaAttnPools& pools,
    const int32_t* ids,
    const int32_t* steps,
    int64_t cap,
    const strata::kernels::QsaShapes& s,
    const float* qf,
    uint16_t* o16,
    int64_t ld16,
    int64_t n_q,
    bool rot_out,
    int mode,
    void* stream) noexcept;

}  // namespace cuda

/// Check whether next half's HC down & inject weights are eligible for `STRATA_PF_MHC_RMSNORM_REORDER=1`
/// (independent of `STRATA_PF_FUSE_INJECT` so m.xn16 write-skip works standalone across all 22/22 halves).
bool prefill_mhc_next_half_ok_agx(
    const strata::core::WeightTable& wt,
    int64_t nl,
    int next_half,
    int64_t D,
    int64_t HC,
    int64_t LR) noexcept;

/// prefill-v4 Stage 3: Fused `hc_write` (+ optional deferred MoE combine) -> strictly FP32 `R` + `grs` +
/// L2-hot K_GRP=256 `xn_i8`/`xn_sc` (skips dead `m.xn16` & `m.R` re-read when next half is K256-eligible).
/// Keeps `FUSE_INJ=false` by default (`STRATA_PF_HC_K256_FUSE_INJ=1` opt-in).
bool prefill_try_hc_k256_write_agx(
    const strata::core::WeightTable& wt,
    int64_t nl,
    int next_half,
    float* R,
    const float* bo,
    float*& inj_cur,
    float*& inj_alt,
    bool& inj_ready,
    int64_t inj_ld,
    const float* w_norm_next,
    float eps,
    float* grs,
    int64_t T,
    int64_t N,
    int64_t HC,
    int64_t LR,
    bool allow_fuse_inj,
    void* stream) noexcept;

bool prefill_try_hc_k256_combine_write_agx(
    const strata::core::WeightTable& wt,
    int64_t nl,
    int next_half,
    float* R,
    const void* dm,
    bool dm_is_f16,
    const int32_t* slot_dev,
    const float* w,
    const float* shared,
    const float* sg,
    float*& inj_cur,
    float*& inj_alt,
    bool& inj_ready,
    int64_t inj_ld,
    const float* w_norm_next,
    float eps,
    float* grs,
    int64_t T,
    int64_t N,
    int64_t HC,
    int64_t LR,
    int64_t K,
    bool allow_fuse_inj,
    void* stream) noexcept;

/// Producer-fused prefill HC up-mix + 80B Q8_1 Xa wrapper (`STRATA_PF_HC_UPMIX_Q8=1`, arena-overlap & LoRA guarded).
bool prefill_try_hc_upmix_q8_agx(
    const uint16_t* lo16,
    const uint16_t* wu_bf16,
    const float* R,
    const float* grs,
    const float* w_norm,
    float* mixed_f32,
    uint16_t* mixed_bf,
    uint16_t* mixed_h,
    void* xq_q8_1,
    int64_t T,
    int64_t N,
    int64_t HC,
    int64_t LR,
    bool can_skip_f32,
    void* stream) noexcept;

/// Zero-DRAM-scores fused Zero-Shadow prefill top-K selector wrapper (`STRATA_QSA_ZS_PF_FUSED_TOPK=1`).
bool prefill_try_qsa_zs_fused_select_agx(
    const float* pooled,
    const float* dead,
    const float* q_idx,
    const int32_t* steps,
    int64_t nq,
    int64_t max_blocks,
    int64_t cap,
    const strata::kernels::QsaShapes& s,
    int32_t* ids,
    void* scratch,
    size_t scratch_bytes,
    int64_t active_blocks,
    void* stream) noexcept;

}  // namespace strata::agx
