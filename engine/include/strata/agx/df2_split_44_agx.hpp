#pragma once
// include/strata/agx/df2_split_44_agx.hpp - Opt-in DFlash2 Split-Block 4+4 Pipelined Speculation
// (`STRATA_DF2_SPLIT_44=1`, default OFF) & Multi-GPU `ctx_exec_[n]` Overlap Policy Helpers.
//
// Zero `env.hpp` edits: uses inline static env helpers, default OFF (0).
// Decouples `--pipeline-windows 2` from `mtp.chain_*` so a single DFlash2 7-draft pass (0.45 ms)
// feeds two consecutive T<=4 pipeline windows:
//   - Window A = [anchor, d0, d1, d2]  (T_A <= 4)
//   - Window B = [d3, d4, d5, d6]      (T_B <= 4), launched speculatively 1 stage behind A
//     with exact joint on-path probability p_on = prod_{i=0..3} p[i].
// Mandatory doom-skip guard: whenever B is rolled back (partial A accept, bonus mismatch,
// stop_skip, cancel, or error), callers MUST invoke `spec_ctx_cancel()` and clear DFlash2's KV
// ring tags covering [B.p, B.p + B.T) so the drafter ring is never poisoned.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace strata::agx {

inline bool df2_split_44_enabled_agx() noexcept {
    const char* v = std::getenv("STRATA_DF2_SPLIT_44");
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

inline bool df2_overlap_ctx_enabled_agx() noexcept {
    const char* v = std::getenv("STRATA_DF2_OVERLAP_CTX");
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

/// Pure check for multi-GPU `ctx_exec_[n]`-only overlap eligibility.
/// Strictly mutually exclusive with `tree_mode` / `tree16_mode` and never overlaps `exec_[0]`
/// (Layer-35 `exec_[0]` violates anchor causality because `outv[a]` is unknown until post-head).
inline constexpr bool df2_ctx_overlap_eligible_agx(bool env_on,
                                                   bool use_df2,
                                                   bool tree_mode,
                                                   bool tree16_mode,
                                                   bool last_stage_tapping,
                                                   bool df2_on_last_dev) noexcept {
    return env_on && use_df2 && !tree_mode && !tree16_mode && last_stage_tapping && df2_on_last_dev;
}

struct SplitBlock44Window {
    int     T = 0;
    int64_t p = 0;
    int32_t tok[4] = {};
    float   prob[4] = {};   // prob[i] = drafter probability of tok[i + 1]
    float   p_on = 0.0f;    // for B: joint prob that A accepts whole and bonus == B.tok[0]
    bool    valid = false;
};

struct SplitBlock44Plan {
    SplitBlock44Window A{};
    SplitBlock44Window B{};
};

/// Partition one 7-draft DFlash2 output (`anchor` at `pos0`, drafts `d[0..n_drafts)` with probs
/// `pr[0..n_drafts)`) into Window A (up to 4 tokens) and speculative Window B (up to 4 tokens).
/// Respects `spec_min_p` cutoff, per-window width cap `max_win_t`, and `max_context` boundary.
inline SplitBlock44Plan plan_df2_split_44_agx(int32_t anchor,
                                              int64_t pos0,
                                              const int32_t* d,
                                              const float* pr,
                                              int n_drafts,
                                              int max_win_t,
                                              float spec_min_p,
                                              int64_t max_context) noexcept {
    SplitBlock44Plan out{};
    if (pos0 < 0 || pos0 >= max_context) return out;
    const int cap_a = std::max(1, std::min({4, max_win_t, static_cast<int>(max_context - pos0)}));
    out.A.p = pos0;
    out.A.tok[0] = anchor;
    out.A.T = 1;
    out.A.valid = true;

    const int avail = (d != nullptr && pr != nullptr && n_drafts > 0) ? n_drafts : 0;
    int taken = 0;
    float p_a_whole = 1.0f;
    while (out.A.T < cap_a && taken < avail) {
        const float pv = std::clamp(pr[taken], 0.0f, 1.0f);
        if (spec_min_p > 0.0f && pv < spec_min_p) break;
        out.A.tok[out.A.T] = d[taken];
        out.A.prob[out.A.T - 1] = pv;
        p_a_whole *= pv;
        ++out.A.T;
        ++taken;
    }

    // Only emit speculative B when A took the full 4-token split (3 drafts) AND we have at least
    // d[3] as B's row-0 bonus prediction inside `max_context`.
    const int64_t pos_b = pos0 + out.A.T;
    if (out.A.T == 4 && taken == 3 && avail >= 4 && pos_b < max_context) {
        const float p_bonus = std::clamp(pr[3], 0.0f, 1.0f);
        const int cap_b = std::max(1, std::min({4, max_win_t, static_cast<int>(max_context - pos_b)}));
        out.B.p = pos_b;
        out.B.tok[0] = d[3];
        out.B.T = 1;
        out.B.p_on = p_a_whole * p_bonus;
        out.B.valid = true;
        int idx = 4;
        while (out.B.T < cap_b && idx < avail) {
            const float pv = std::clamp(pr[idx], 0.0f, 1.0f);
            if (spec_min_p > 0.0f && pv < spec_min_p) break;
            out.B.tok[out.B.T] = d[idx];
            out.B.prob[out.B.T - 1] = pv;
            ++out.B.T;
            ++idx;
        }
    }
    return out;
}

struct Df2DoomClearRange {
    int64_t pos0 = -1;
    int     count = 0;
    bool    need_clear = false;
};

/// Compute the exact KV-ring tag range to invalidate when speculative window `B` is doomed
/// (partial accept on `A`, bonus mismatch, `stop_skip`, or request cancellation).
inline constexpr Df2DoomClearRange df2_split_44_doom_clear_range_agx(bool b_was_launched,
                                                                     int64_t b_pos0,
                                                                     int b_T) noexcept {
    if (!b_was_launched || b_pos0 < 0 || b_T <= 0) return {};
    return Df2DoomClearRange{b_pos0, b_T, true};
}

// -------------------------------------------------------------------------------------------------
// Thin runtime orchestration templates for generate.cpp (<= 5-line upstream hook budget)
// -------------------------------------------------------------------------------------------------

template <typename Df2T>
inline void df2_split_44_cancel_doomed_agx(bool pl_use_df2, bool b_launched, int64_t b_p, int b_T,
                                           Df2T& df2) {
    if (!pl_use_df2) return;
    const auto clr = df2_split_44_doom_clear_range_agx(b_launched, b_p, b_T);
    df2.invalidate_ring_range(clr.need_clear ? clr.pos0 : -1, clr.need_clear ? clr.count : 0);
}

template <typename VerT, typename Df2T, typename PWT>
inline bool df2_split_44_on_hit_ctx_agx(VerT& v0, Df2T& df2, const PWT& A,
                                        int& chain_kind, bool& b_done, std::string& err) {
    if (!v0.gather_taps(df2.landing(), df2.device(), 0, A.T, 0, df2.stream(), err) ||
        !df2.context(df2.landing(), A.T, A.p, err)) {
        return false;
    }
    df2.note_rows(A.tok, A.T, A.p);
    chain_kind = 0;
    b_done = true;
    return true;
}

template <typename VerT, typename Df2T, typename PWT, typename CalRowFn, typename GatePassFn, typename Vf0Fn>
inline bool df2_split_44_miss_step_agx(VerT& v0_a,
                                       Df2T& df2,
                                       PWT& A,
                                       PWT& B,
                                       int32_t anchor,
                                       int a,
                                       int s_mtp,
                                       float spec_min_p,
                                       int64_t max_context,
                                       CalRowFn&& cal_row,
                                       GatePassFn&& gate_pass,
                                       int force_miss,
                                       int64_t& pl_fm,
                                       bool pl_prestage,
                                       bool doomed,
                                       const int32_t* ple_prev,
                                       Vf0Fn&& vf0_of,
                                       int& chain_kind,
                                       bool& early_used,
                                       bool& b_done,
                                       std::string& err) {
    int32_t dd[Df2T::kDrafts] = {};
    float pp[Df2T::kDrafts] = {};
    if (!v0_a.gather_taps(df2.landing(), df2.device(), 0, a + 1, 0, df2.stream(), err) ||
        !df2.draft(df2.landing(), a + 1, A.p, anchor, dd, pp, err)) {
        return false;
    }
    df2.note_rows(A.tok, a + 1, A.p);
    const auto split44 = plan_df2_split_44_agx(
        anchor, A.p + a + 1, dd, pp, Df2T::kDrafts, std::min(s_mtp, 4), spec_min_p, max_context);
    PWT nA{};
    nA.seq = A.seq + 1;
    nA.p = split44.A.valid ? split44.A.p : (A.p + a + 1);
    nA.T = split44.A.valid ? split44.A.T : 1;
    nA.tok[0] = anchor;
    for (int i = 1; i < nA.T; ++i) {
        nA.tok[i] = split44.A.tok[i];
        nA.prob[i - 1] = split44.A.prob[i - 1];
    }
    nA.ready = true;
    A = nA;
    if (split44.B.valid) {
        B = PWT{};
        B.seq = A.seq + 1;
        B.p = split44.B.p;
        B.T = split44.B.T;
        for (int i = 0; i < B.T; ++i) B.tok[i] = split44.B.tok[i];
        for (int i = 1; i < B.T; ++i) B.prob[i - 1] = split44.B.prob[i - 1];
        B.p_on = split44.B.p_on;
        B.row = cal_row(B.p_on, false);
        B.go = gate_pass(B.p_on, false);
        if (force_miss > 0 && ++pl_fm % force_miss == 0) B.tok[0] = (B.tok[0] == 0) ? 1 : 0;
        B.ready = true;
        B.made = true;
        auto& vf0_b = vf0_of(B);
        if (B.go && pl_prestage && !vf0_b.in_flight() && !doomed) {
            int32_t prev[2] = {ple_prev[0], ple_prev[1]};
            for (int i = 0; i < A.T; ++i) {
                prev[0] = prev[1];
                prev[1] = A.tok[i];
            }
            if (!vf0_b.prestage(B.T, B.tok, B.p, prev, err)) return false;
        }
    }
    chain_kind = 0;
    early_used = true;
    b_done = true;
    return true;
}

template <typename VerT, typename Df2T, typename PWT>
inline void df2_split_44_final_ctx_agx(VerT& v0, Df2T& df2, const PWT& A, int a, std::string& err) {
    if (v0.gather_taps(df2.landing(), df2.device(), 0, a + 1, 0, df2.stream(), err)) {
        (void) df2.context(df2.landing(), a + 1, A.p, err);
        df2.note_rows(A.tok, a + 1, A.p);
    }
}

#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && \
    !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && defined(CUDART_VERSION) && CUDART_VERSION >= 11010
template <typename VerT, typename Df2T>
struct SrvDf2OverlapScopeAgx {
    bool active = false;
    VerT* v = nullptr;
    Df2T* d = nullptr;

    SrvDf2OverlapScopeAgx() = default;
    SrvDf2OverlapScopeAgx(bool on, VerT* ver_ptr, Df2T* df2_ptr) noexcept
        : active(on), v(ver_ptr), d(df2_ptr) {}
    SrvDf2OverlapScopeAgx(const SrvDf2OverlapScopeAgx&) = delete;
    SrvDf2OverlapScopeAgx& operator=(const SrvDf2OverlapScopeAgx&) = delete;
    SrvDf2OverlapScopeAgx(SrvDf2OverlapScopeAgx&& o) noexcept
        : active(o.active), v(o.v), d(o.d) {
        o.active = false;
        o.v = nullptr;
        o.d = nullptr;
    }
    ~SrvDf2OverlapScopeAgx() {
        if (active && v != nullptr && d != nullptr) {
            v->set_taps_launch_cb(nullptr);
            if (d->spec_ctx_in_flight()) (void) v->release_gpu_waits(5000);
            d->spec_ctx_cancel();
        }
    }
};

template <typename VerT, typename StagesT, typename Df2T>
inline SrvDf2OverlapScopeAgx<VerT, Df2T> arm_srv_df2_overlap_ctx_agx(
    bool use_df2,
    int n_stages,
    bool multi_gpu,
    bool has_last_st,
    bool df2_first,
    bool split_df2_on,
    VerT& ver,
    StagesT& stages,
    Df2T& df2) {
    VerT* ov_ver = (n_stages > 1 && !stages.empty()) ? &stages.back()->ver : &ver;
    if (!df2_ctx_overlap_eligible_agx(df2_overlap_ctx_enabled_agx(), use_df2, df2.tree_mode(),
                                      df2.tree16_mode(), ov_ver->tapping(),
                                      df2.device() == ov_ver->device())) {
        return {};
    }
    const bool multi_ctx_ok = (n_stages <= 1) || (multi_gpu && has_last_st && !df2_first && split_df2_on);
    if (!multi_ctx_ok) return {};
    std::string ov_err;
    const float* ctx_taps = (n_stages > 1) ? df2.landing() : ver.tap_dev();
    if (!df2.prepare_spec_ctx(ctx_taps, ov_err) || !ov_ver->enable_taps_ready_event(ov_err)) {
        std::fprintf(stderr, "strata serve: STRATA_DF2_OVERLAP_CTX=1 inactive (%s)\n", ov_err.c_str());
        return {};
    }
    cudaEvent_t ov_ev = ov_ver->taps_ready_event();
    if (n_stages <= 1) {
        ov_ver->set_taps_launch_cb([&df2, ov_ev](int T_win, int64_t pos0_win) {
            df2.spec_ctx_launch(ov_ev, T_win, pos0_win);
        });
    } else {
        ov_ver->set_taps_launch_cb([&ver, &df2, ov_ev](int T_win, int64_t pos0_win) {
            if (ver.prepare_spec_ctx_landing_async(df2.landing(), df2.device(), T_win,
                                                   df2.spec_ctx_stream(), ov_ev)) {
                df2.spec_ctx_launch_ready(T_win, pos0_win);
            }
        });
    }
    std::fprintf(stderr,
                 "strata serve: STRATA_DF2_OVERLAP_CTX=1 active (ctx_exec_[n]-only overlap on %s, mutually exclusive with tree_mode)\n",
                 n_stages > 1 ? "multi-GPU last stage" : "single-GPU");
    return SrvDf2OverlapScopeAgx<VerT, Df2T>{true, ov_ver, &df2};
}
#endif

}  // namespace strata::agx
