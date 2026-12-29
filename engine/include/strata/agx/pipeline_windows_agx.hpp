#pragma once
// include/strata/agx/pipeline_windows_agx.hpp - CUDA --pipeline-windows 2 safety, BAR1-P2P,
// and VRAM-hygiene helpers (zero env.hpp edits, zero-symbol diff when STRATA_AGX_EXT is off).
//
// Covers all 7 CUDA/Strata-AGX hazards for multi-stage overlapped speculative decode:
//   H1: Guard solo ReplaySSM / State16 sidecars with !always_publish so PlSnap stays 0-ULP exact.
//   H2: Restore ss.ple.hist & st.idx_tail via drop_window() on stop_skip (both B.launched paths).
//   H3: Close sn.side -> pl_stream WAR races with cudaStreamWaitEvent(pl_stream, sn.ev[seq & 1]).
//   H4: Allocate odd-parity hand_b[si] in peer dev_to VRAM over BAR1-P2P (host-alloc fallback).
//   H5: Enable CUDA3 <-> CUDA0 wrap hop (kP2pHopGroupMtp) before mtp.bind() + cudaMemcpyDefault.
//   H6: Block doomed speculative B when MoE truncation caps A below A.T + ensure GDN CoW writable.
//   H7: Reserve exact middle front-stage PlSnap VRAM + skip redundant exec_nr_ graphs on static-AR.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

#if !defined(STRATA_PIPELINE_WINDOWS_CPU_STANDALONE) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && \
    !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && \
    __has_include(<cuda_runtime.h>)
#include <cuda_runtime.h>
#include "strata/agx/core_hooks.hpp"
#include "strata/agx/ccd_affinity_agx.hpp"
#include "strata/agx/df2_split_44_agx.hpp"
#include "strata/agx/env.hpp"
#include "strata/agx/partial_p2p.hpp"
#include "strata/core/on_device.hpp"
#define STRATA_AGX_PIPELINE_WINDOWS_CUDA 1
#else
#define STRATA_AGX_PIPELINE_WINDOWS_CUDA 0
#endif

namespace strata::agx {

// -------------------------------------------------------------------------------------------------
// Hazard 1: Solo GDN sidecar (ReplaySSM / State16) gate
// -------------------------------------------------------------------------------------------------

/// Pipelined verifiers set `always_publish_ = true` on both parities across every stage.
/// Uncommitted ReplaySSM / State16 sidecar ring entries live outside `ss.gdn_state`, which
/// `PlSnap` copies directly; disabling the solo sidecar path under `always_publish_` forces
/// canonical `ss.gdn_state` writes while leaving multi-slot batched ReplaySSM/State16 untouched.
inline constexpr bool pipeline_solo_gdn_sidecar_allowed_agx(bool always_publish) noexcept {
    return !always_publish;
}

// -------------------------------------------------------------------------------------------------
// Hazard 2 & 3: Pure host-testable rollback & WAR-fence planning helpers
// -------------------------------------------------------------------------------------------------

struct PipelineStopRollbackPlan {
    bool defer_to_doomed_undo = false;
    bool drop_window_now = false;
    bool drop_window_on_undo = false;
    uint32_t gdn_restore_stage_mask = 0u;
    uint32_t war_wait_doomed_stage_mask = 0u;
    bool restore_ple_prev = false;
};

/// Compute exact rollback actions when `stop_skip` drops window `A` (`undo_keep == 0`).
/// - If `b_launched == false`: `A` was never committed on any front stage (`a_com_mask == 0`),
///   so `VF(0, A).drop_window()` runs immediately to restore `ss.ple.hist` and every stage's
///   `st.idx_tail` before `ending = true`.
/// - If `b_launched == true`: `B` becomes doomed `D` with `undo_keep = 0`. Once `!D.fl`, every
///   front stage in `a_com_mask` waits on `sn.ev[D.seq & 1]` (if `snap_overlap`), restores
///   `sn.state` from `sn.buf[A.seq & 1]`, restores `ss.ple_prev` on stage 0, and then invokes
///   `VF(0, undo_w).drop_window()` to restore `ss.ple.hist` and every stage's `st.idx_tail`.
inline PipelineStopRollbackPlan compute_pipeline_stop_rollback_plan(
    int pl_nf, uint32_t a_com_mask, bool b_launched, bool snap_overlap) noexcept {
    PipelineStopRollbackPlan plan{};
    const uint32_t front_mask = (pl_nf <= 0) ? 0u : (pl_nf >= 32 ? ~0u : ((1u << static_cast<uint32_t>(pl_nf)) - 1u));
    const uint32_t committed = a_com_mask & front_mask;
    if (!b_launched) {
        plan.drop_window_now = true;
        return plan;
    }
    plan.defer_to_doomed_undo = true;
    plan.drop_window_on_undo = true;
    plan.gdn_restore_stage_mask = committed;
    plan.war_wait_doomed_stage_mask = snap_overlap ? committed : 0u;
    plan.restore_ple_prev = (committed & 1u) != 0u;
    return plan;
}

/// Bitmask of front stages `[0, pl_nf)` that need a WAR `cudaStreamWaitEvent(pl_stream[st],
/// sn.ev[A.seq & 1])` before a non-speculative `VF(st, A).pl_commit_async(...)` writes `sn.state`.
inline uint32_t pipeline_commit_war_wait_mask(int pl_nf, uint32_t a_com_mask, bool snap_overlap) noexcept {
    if (!snap_overlap || pl_nf <= 0) return 0u;
    const uint32_t front_mask = (pl_nf >= 32) ? ~0u : ((1u << static_cast<uint32_t>(pl_nf)) - 1u);
    return front_mask & ~a_com_mask;
}

// -------------------------------------------------------------------------------------------------
// Hazard 4 & 5: Pure P2P handoff policy helpers + CUDA BAR1-P2P allocators
// -------------------------------------------------------------------------------------------------

/// Mirror `hand[si]`'s `p2p_handoff` legacy opt-in predicate for `hand_b[si]`.
inline bool pipeline_p2p_handoff_requested(const char* p2p_handoff_env, bool partial_p2p_flag) noexcept {
    return (p2p_handoff_env != nullptr && p2p_handoff_env[0] != '\0' && p2p_handoff_env[0] != '0') ||
           partial_p2p_flag;
}

/// Whether `mtp_first` cross-stage wrap hop (`last_dev <-> mtp_dev`) should try enabling
/// `kP2pHopGroupMtp` (bit 3 / `0x8` of `STRATA_P2P_HOP_MASK`) before `mtp.bind()`.
inline constexpr bool pipeline_mtp_stage0_needs_wrap_p2p(
    bool pipe, bool mtp_first, int last_dev, int mtp_dev) noexcept {
    return pipe && mtp_first && last_dev >= 0 && mtp_dev >= 0 && last_dev != mtp_dev;
}

// -------------------------------------------------------------------------------------------------
// Hazard 6: MoE truncation vs speculative B gate
// -------------------------------------------------------------------------------------------------

/// If solo MoE truncation caps window `A` to `trunc_active_len < T`, `A` can never be accepted
/// whole (`a <= trunc_active_len - 1 < T - 1`), so speculative `B` is guaranteed doomed.
/// Returns `0.0f` to short-circuit `a_whole()` and suppress launching a 100%-doomed `B`.
inline constexpr float pipeline_a_whole_after_trunc(float raw_pa, int T, int trunc_active_len) noexcept {
    return (trunc_active_len < T) ? 0.0f : raw_pa;
}

// -------------------------------------------------------------------------------------------------
// Hazard 7: Middle front-stage PlSnap VRAM reserve + static-AR exec_nr_ capture skip
// -------------------------------------------------------------------------------------------------

/// Exact bytes to reserve on middle front stages (`1..pl_nf-1`, i.e., `later && !last_stage`)
/// for double-buffered `PlSnap` (`2 * gdn_snapshot_bytes`) when `pipeline_windows >= 2`.
/// Leaves `stage_reserve.hpp` and its pinned upstream unit test untouched.
inline int64_t pipeline_front_stage_snap_reserve_bytes_agx(
    int pipeline_windows, bool is_front_stage, size_t gdn_snap_bytes) noexcept {
    if (pipeline_windows < 2 || !is_front_stage || gdn_snap_bytes == 0u) return 0;
    return static_cast<int64_t>(2u * gdn_snap_bytes);
}

inline std::atomic<bool>& pipeline_static_ar_flag_agx() noexcept {
    static std::atomic<bool> s_static_ar{false};
    return s_static_ar;
}

/// Record whether the current pipelined server configuration guarantees static 100% VRAM expert
/// residency (no prompt loan, no adaptive swaps, no elastic KV/VRAM shrink) so `capture_all()`
/// may safely omit redundant `exec_nr_` doorbell graphs (`-30 MiB/GPU`, `-10s` warm-up).
inline void pipeline_set_static_ar_agx(bool static_ar_guaranteed) noexcept {
    pipeline_static_ar_flag_agx().store(static_ar_guaranteed, std::memory_order_release);
}

/// Pure testable decision for skipping redundant `exec_nr_` graph capture in `Verifier::capture_all`.
/// Fails closed (`false` -> capture `exec_nr_`) whenever any precondition is unmet or the user
/// explicitly forces doorbell capture with `STRATA_PIPELINE_CAPTURE_NR=1`.
inline bool pipeline_should_skip_nr_capture_eval(
    bool all_resident, bool ar_off, bool static_ar_guaranteed, const char* capture_nr_env) noexcept {
    if (!all_resident || ar_off || !static_ar_guaranteed) return false;
    if (capture_nr_env != nullptr && capture_nr_env[0] != '\0' && capture_nr_env[0] != '0') return false;
    return true;
}

inline bool pipeline_should_skip_nr_capture_agx(bool all_resident, bool ar_off) noexcept {
    return pipeline_should_skip_nr_capture_eval(
        all_resident, ar_off,
        pipeline_static_ar_flag_agx().load(std::memory_order_acquire),
        std::getenv("STRATA_PIPELINE_CAPTURE_NR"));
}

/// Static-AR eligibility predicate from generate.cpp runtime flags.
inline constexpr bool pipeline_config_is_static_ar(
    bool no_prefill_borrow, bool pf_borrow, int adapt_every, bool adapt_async,
    bool kv_grow, bool vram_elastic) noexcept {
    return no_prefill_borrow && !pf_borrow && adapt_every == 0 && !adapt_async && !kv_grow && !vram_elastic;
}

// -------------------------------------------------------------------------------------------------
// CUDA runtime helpers (compiled only in native CUDA engine builds)
// -------------------------------------------------------------------------------------------------

#if STRATA_AGX_PIPELINE_WINDOWS_CUDA

/// Hazard 3 helper: order `cs` after `ev` on `dev` so `sn.side` finishes reading `sn.state`
/// before `cs` writes `sn.state`.
inline bool pipeline_wait_snap_event_agx(bool snap_overlap, int dev, cudaStream_t cs, cudaEvent_t ev) noexcept {
    if (!snap_overlap || ev == nullptr) return true;
    const strata::core::OnDevice on(dev);
    return cudaStreamWaitEvent(cs, ev, 0) == cudaSuccess;
}

/// Hazard 4 helper: mirror `hand[si]` BAR1-P2P allocation in `dev_to` VRAM for odd-parity `hand_b[si]`.
/// Returns `true` and writes `*out_h` on success; returns `false` (leaving `*out_h == nullptr`) so
/// the caller falls back cleanly to pinned host memory.
inline bool pipeline_try_alloc_p2p_handoff_agx(
    int hop_bit, int dev_from, int dev_to, bool split_same, size_t bytes,
    const char* p2p_handoff_env, float** out_h) noexcept {
    if (out_h == nullptr || bytes == 0u || split_same || dev_from == dev_to) return false;
    const bool legacy_allow = pipeline_p2p_handoff_requested(p2p_handoff_env, env().partial_p2p);
    if (!partial_p2p_try_enable_hop_agx(hop_bit, dev_from, dev_to, "decode-handoff-b", legacy_allow)) {
        return false;
    }
    const strata::core::OnDevice on_dst(dev_to);
    float* ptr = nullptr;
    if (cudaMalloc(reinterpret_cast<void**>(&ptr), bytes) == cudaSuccess &&
        cudaMemset(ptr, 0, bytes) == cudaSuccess) {
        *out_h = ptr;
        return true;
    }
    (void) cudaGetLastError();
    if (ptr != nullptr) (void) cudaFree(ptr);
    *out_h = nullptr;
    return false;
}

/// 4-way parallel stage-0 + stages 1..n_st park helper under `STRATA_PARK_PER_DEVICE_RING=1`.
template <typename ImageT, typename ViewT, typename SrcT, typename GeomT, typename Draft0T,
          typename StagesT, typename CsT, typename DraftOfFn, typename ReuseT, typename StageReuseT,
          typename StorageT, typename MovedT, typename CkptPoolT, typename PoolTopupFn>
inline bool serve_park_all_stages_early_agx(size_t n_st,
                                            int primary_dev,
                                            ImageT& image,
                                            const ViewT& view,
                                            SrcT& src,
                                            const GeomT& g,
                                            Draft0T draft0,
                                            const StagesT& stages,
                                            CsT& cs,
                                            DraftOfFn&& draft_of,
                                            ReuseT& reuse,
                                            StageReuseT& stage_reuse,
                                            StorageT& storage,
                                            MovedT& moved,
                                            CkptPoolT& ckpt_pool,
                                            PoolTopupFn&& pool_topup,
                                            size_t& reused_bytes,
                                            std::string& err,
                                            bool skip_dev_sync = false) {
    const bool saved = serve_park_all_stages_parallel_agx(
        n_st, image, reused_bytes, err,
        [&](ImageT& img0, size_t& rb0, std::string& e0) {
            const strata::core::OnDevice on0(primary_dev);
            const ScopedParkSkipDevSyncAgx skip_sync_guard(skip_dev_sync);
            if (!skip_dev_sync && cudaDeviceSynchronize() != cudaSuccess) {
                e0 = "stage 0 sync failed";
                return false;
            }
            return conversation_snapshot_save(
                img0, view, src.session, g, draft0, e0, std::move(reuse), &rb0,
                storage.empty() ? nullptr : &storage, moved.empty() ? nullptr : &moved);
        },
        [&](size_t k, ImageT& part, size_t& rb, std::string& e) {
            const strata::core::OnDevice on(stages[k]->dev);
            const ScopedParkSkipDevSyncAgx skip_sync_guard(skip_dev_sync);
            if (!skip_dev_sync && cudaDeviceSynchronize() != cudaSuccess) {
                e = "stage sync failed";
                return false;
            }
            const auto vk = serve_park_make_view_agx<ViewT>(src, cs.parts[k]);
            return conversation_snapshot_save(
                part, vk, *src.stage_sessions[k], g, draft_of(k), e, std::move(stage_reuse[k]), &rb);
        });
    for (auto& c : storage) ckpt_pool.give(std::move(c));
    if (!saved) return false;
    pool_topup();
    return true;
}

/// Zero-duplicate park rule under `STRATA_PARK_PER_DEVICE_RING=1`: returns true when `main_ss`
/// was just staged into `bs[main_admitted_slot]` and that slot still holds the same live lineage.
template <typename BSlotVecT, typename VecI32T, typename CvecT>
inline bool serve_slot_holds_admitted_live_agx(const BSlotVecT& bs,
                                               int main_admitted_slot,
                                               uint64_t main_admitted_gen,
                                               bool live_ok,
                                               const VecI32T& live,
                                               bool from_live,
                                               bool live_imgs_empty,
                                               bool cvec_match,
                                               const CvecT& cvec_cached) noexcept {
    if (!env().park_per_device_ring || main_admitted_slot < 0 ||
        static_cast<size_t>(main_admitted_slot) >= bs.size() ||
        !live_ok || live.empty() || from_live || !live_imgs_empty || !cvec_match) {
        return false;
    }
    const auto& msl = bs[static_cast<size_t>(main_admitted_slot)];
    return msl.req_gen == main_admitted_gen && (msl.active || msl.cached) && !msl.tainted &&
           !msl.img && msl.cvec == cvec_cached && msl.ids.size() >= live.size() &&
           std::equal(live.begin(), live.end(), msl.ids.begin());
}

#endif  // STRATA_AGX_PIPELINE_WINDOWS_CUDA

}  // namespace strata::agx
