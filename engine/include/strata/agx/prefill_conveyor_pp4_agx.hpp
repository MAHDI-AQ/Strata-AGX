#pragma once
// include/strata/agx/prefill_conveyor_pp4_agx.hpp - Continuous Conveyor-Belt PP4 Multi-Prompt Prefill.
//
// Opt-in via `STRATA_PF_CONVEYOR_PP4=1` (default 0 = off, bit-identical upstream path).
// Eliminates the (P - 1)-stage drain bubble between consecutive prompts on multi-stage layer splits
// (`PP2`/`PP4`) by attaching a per-chunk `(seg_idx, stage_ss[])` descriptor to each inter-stage
// handoff job submitted to `HandWorker`, feeding Prompt B Chunk 0 into Stage 0 immediately after
// Prompt A's last chunk leaves Stage 0 while Prompt A's tail chunks finish on Stages 1..P-1.
//
// Safety invariants:
//   - Disjoint-session barrier: if Prompt B shares any non-null `SessionState*` with an in-flight
//     segment, automatically drains the conveyor before starting Prompt B (zero data races).
//   - Anti-Xid RAII drain guard: on any error or early exit, unconditionally drains all downstream
//     worker threads and CUDA streams before returning.
//   - Stage 0 PLE borrow mirrors `Prefill::run_into_slot` and restores `dst_ss->ple` via RAII.
//   - Preserves `on_multi_chunk(seg_idx, R, T, pos0, err)` on the last stage for async slot MTP.
//   - Zero env.hpp or ext_state.hpp edits; CPU-standalone testable.

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

#if !defined(STRATA_PF_CONVEYOR_CPU_STANDALONE) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && \
    !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && \
    __has_include(<cuda_runtime.h>)
#include <cuda_runtime.h>
#define STRATA_AGX_PF_CONVEYOR_CUDA 1
#else
#define STRATA_AGX_PF_CONVEYOR_CUDA 0
#endif

#include "strata/agx/env_prefill.hpp"
#include "strata/agx/prefill_chunk_plan_agx.hpp"
#if defined(STRATA_AGX_EXT) && !defined(STRATA_PF_CONVEYOR_CPU_STANDALONE)
#include "strata/agx/core_hooks.hpp"
#endif

namespace strata::core {
struct SessionState;
}  // namespace strata::core

namespace strata::agx {

inline constexpr int kConveyorMaxStages = 8;
using PrefillMultiChunkCb = std::function<bool(size_t, const float*, int64_t, int64_t, std::string&)>;

/// Per-chunk conveyor descriptor propagated by value across inter-stage HandWorker submissions.
struct PrefillConveyorTag {
    bool active = false;
    size_t seg_idx = 0;
    int stage_idx = 0;
    int n_stages = 0;
    std::array<strata::core::SessionState*, kConveyorMaxStages> stage_ss{};
    const PrefillMultiChunkCb* multi_cb = nullptr;
    const int32_t* mrope_table = nullptr;
    int64_t mrope_cells = 0;
    const void* stage0_key = nullptr;

    strata::core::SessionState* target_ss_for_current_stage() const noexcept {
        if (!active || stage_idx < 0 || stage_idx >= n_stages || stage_idx >= kConveyorMaxStages) return nullptr;
        return stage_ss[static_cast<size_t>(stage_idx)];
    }

    PrefillConveyorTag for_next_stage() const noexcept {
        if (!active) return PrefillConveyorTag{};
        PrefillConveyorTag nxt = *this;
        nxt.stage_idx = stage_idx + 1;
        return nxt;
    }
};

inline std::atomic<int>& prefill_conveyor_pp4_env_cache_agx() noexcept {
    static std::atomic<int> s_on{-1};  // -1 = uninit, 0 = off, 1 = on
    return s_on;
}

inline std::atomic<int>& prefill_conveyor_pp4_depth_cache_agx() noexcept {
    static std::atomic<int> s_depth{-1};  // 0 = full stage_count(), >= 1 = explicit cap
    return s_depth;
}

inline std::atomic<bool>& prefill_conveyor_pp4_logged_agx() noexcept {
    static std::atomic<bool> s_logged{false};
    return s_logged;
}

inline bool prefill_conveyor_pp4_enabled_agx() noexcept {
    auto& st = prefill_conveyor_pp4_env_cache_agx();
    int v = st.load(std::memory_order_acquire);
    if (v < 0) {
        const char* e = std::getenv("STRATA_PF_CONVEYOR_PP4");
        v = (e != nullptr && e[0] != '\0' && e[0] != '0') ? 1 : 0;
        st.store(v, std::memory_order_release);
    }
    return v != 0;
}

/// Optional depth cap via `STRATA_PF_CONVEYOR_PP4_MAX_DEPTH` (`0` = natural HandWorker backpressure
/// with collision-only draining; `> 0` = explicit drain every N segments).
inline int prefill_conveyor_pp4_max_depth_agx(int stage_count) noexcept {
    (void) stage_count;
    auto& st = prefill_conveyor_pp4_depth_cache_agx();
    int cap = st.load(std::memory_order_acquire);
    if (cap < 0) {
        const char* e = std::getenv("STRATA_PF_CONVEYOR_PP4_MAX_DEPTH");
        cap = (e != nullptr && e[0] != '\0') ? std::max(0, std::atoi(e)) : 0;
        st.store(cap, std::memory_order_release);
    }
    return cap;
}

inline void prefill_conveyor_pp4_reset_for_tests_agx() noexcept {
    prefill_conveyor_pp4_env_cache_agx().store(-1, std::memory_order_release);
    prefill_conveyor_pp4_depth_cache_agx().store(-1, std::memory_order_release);
    prefill_conveyor_pp4_logged_agx().store(false, std::memory_order_release);
}

// =================================================================================================
// Packed Multi-Agent Super-Batch Conveyor (`STRATA_PF_PACKED_CONVEYOR=1`, default 0, 0 MiB extra VRAM)
// =================================================================================================

inline std::atomic<int>& prefill_packed_conveyor_env_cache_agx() noexcept {
    static std::atomic<int> s_on{-1};
    return s_on;
}

inline std::atomic<int>& prefill_packed_conveyor_cap_cache_agx() noexcept {
    static std::atomic<int> s_cap{-1};  // 0 = default (min(stage_min_T, 2048)), >0 = explicit cap
    return s_cap;
}

inline std::atomic<bool>& prefill_packed_conveyor_logged_agx() noexcept {
    static std::atomic<bool> s_logged{false};
    return s_logged;
}

inline bool prefill_packed_conveyor_enabled_agx() noexcept {
    auto& st = prefill_packed_conveyor_env_cache_agx();
    int v = st.load(std::memory_order_acquire);
    if (v < 0) {
        const char* e = std::getenv("STRATA_PF_PACKED_CONVEYOR");
        v = (e != nullptr && e[0] != '\0' && e[0] != '0') ? 1 : 0;
        st.store(v, std::memory_order_release);
    }
    return v != 0;
}

/// Resolve super-batch token cap (`0 MiB` extra VRAM: strictly `<= stage_min_T`).
/// Default packs up to `min(stage_min_T, 2048)` (target `1024-2048` super-batches), and shrinks to
/// preemptible `512`/`1024` slices when `STRATA_PP_MICRO_GREEN=1` and concurrent decode is active.
inline int64_t prefill_packed_conveyor_cap_agx(
    int64_t stage_min_T,
    bool micro_green_decode_active = false,
    int64_t micro_slice_tokens = 1024) noexcept {
    if (stage_min_T <= 0) return 0;
    auto& st = prefill_packed_conveyor_cap_cache_agx();
    int env_cap = st.load(std::memory_order_acquire);
    if (env_cap < 0) {
        const char* e = std::getenv("STRATA_PF_PACKED_CONVEYOR_MAX_T");
        env_cap = (e != nullptr && e[0] != '\0') ? std::max(0, std::atoi(e)) : 0;
        st.store(env_cap, std::memory_order_release);
    }
    int64_t cap = (env_cap > 0) ? std::min<int64_t>(stage_min_T, static_cast<int64_t>(env_cap))
                                : std::min<int64_t>(stage_min_T, int64_t{2048});
    if (micro_green_decode_active) {
        const int64_t ms = (micro_slice_tokens <= 512 && micro_slice_tokens > 0) ? int64_t{512} : int64_t{1024};
        cap = std::min<int64_t>(cap, ms);
    }
    return std::max<int64_t>(1, cap);
}

inline void prefill_packed_conveyor_reset_for_tests_agx() noexcept {
    prefill_packed_conveyor_env_cache_agx().store(-1, std::memory_order_release);
    prefill_packed_conveyor_cap_cache_agx().store(-1, std::memory_order_release);
    prefill_packed_conveyor_logged_agx().store(false, std::memory_order_release);
}

// =================================================================================================
// Live Packed-Conveyor Telemetry & Sarathi Whole-Chunk Quantum Yield (`DRR/Sarathi`, opt-in, default 0)
// =================================================================================================

struct PackedConveyorTelemetryAgx {
    std::atomic<uint64_t> attempts{0};
    std::atomic<uint64_t> hits{0};
    std::atomic<uint64_t> decline_dm16{0};
    std::atomic<uint64_t> decline_alias{0};
    std::atomic<uint64_t> decline_taps{0};
    std::atomic<uint64_t> decline_other{0};
    std::atomic<uint64_t> sarathi_yields{0};
    std::atomic<uint64_t> sarathi_yield_tokens{0};
    std::atomic<bool> decline_logged{false};
};

inline PackedConveyorTelemetryAgx& packed_conveyor_telemetry_agx() noexcept {
    static PackedConveyorTelemetryAgx s_tel;
    return s_tel;
}

inline void packed_conveyor_record_attempt_agx(bool hit, const std::string& why = {}) noexcept {
    auto& tel = packed_conveyor_telemetry_agx();
    tel.attempts.fetch_add(1, std::memory_order_relaxed);
    if (hit) {
        tel.hits.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    if (why.find("dm16") != std::string::npos || why.find("r16") != std::string::npos ||
        why.find("cvec") != std::string::npos) {
        tel.decline_dm16.fetch_add(1, std::memory_order_relaxed);
    } else if (why.find("ALIAS") != std::string::npos || why.find("alias") != std::string::npos) {
        tel.decline_alias.fetch_add(1, std::memory_order_relaxed);
    } else if (why.find("taps") != std::string::npos || why.find("DFlash2") != std::string::npos) {
        tel.decline_taps.fetch_add(1, std::memory_order_relaxed);
    } else {
        tel.decline_other.fetch_add(1, std::memory_order_relaxed);
    }
    if (!tel.decline_logged.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr,
                     "[strata-agx] STRATA_PF_PACKED_CONVEYOR=1 declined (reason=%s)\n",
                     why.empty() ? "unknown" : why.c_str());
    }
}

inline std::atomic<int>& sarathi_decode_round_env_cache_agx() noexcept {
    static std::atomic<int> s_on{-1};
    return s_on;
}

inline bool sarathi_decode_round_enabled_agx() noexcept {
    auto& st = sarathi_decode_round_env_cache_agx();
    int v = st.load(std::memory_order_acquire);
    if (v < 0) {
        const char* e = std::getenv("STRATA_SARATHI_DECODE_ROUND");
        v = (e != nullptr && e[0] != '\0' && e[0] != '0') ? 1 : 0;
        st.store(v, std::memory_order_release);
    }
    return v != 0;
}

inline std::atomic<int>& sarathi_bgen_override_env_cache_agx() noexcept {
    static std::atomic<int> s_on{-1};
    return s_on;
}

inline bool sarathi_bgen_yield_override_enabled_agx() noexcept {
    auto& st = sarathi_bgen_override_env_cache_agx();
    int v = st.load(std::memory_order_acquire);
    if (v < 0) {
        const char* e = std::getenv("STRATA_SARATHI_BGEN_YIELD_OVERRIDE");
        v = (e != nullptr && e[0] != '\0' && e[0] != '0') ? 1 : 0;
        st.store(v, std::memory_order_release);
    }
    return v != 0;
}

inline std::atomic<int64_t>& sarathi_pf_quantum_env_cache_agx() noexcept {
    // -2 = uninit, -1 = auto (8192 PP4 / 4096 PP2), 0 = off, >0 = explicit token quantum
    static std::atomic<int64_t> s_q{-2};
    return s_q;
}

inline int64_t sarathi_pf_quantum_raw_agx(int stage_count) noexcept {
    auto& st = sarathi_pf_quantum_env_cache_agx();
    int64_t v = st.load(std::memory_order_acquire);
    if (v == -2) {
        const char* e = std::getenv("STRATA_SARATHI_PF_QUANTUM");
        if (e == nullptr || e[0] == '\0' || (e[0] == '0' && e[1] == '\0')) {
            v = 0;
        } else if (std::string(e) == "auto" || std::string(e) == "1" ||
                   std::string(e) == "on" || std::string(e) == "true") {
            v = -1;
        } else {
            const long long parsed = std::atoll(e);
            v = (parsed > 0) ? static_cast<int64_t>(parsed) : int64_t{0};
        }
        st.store(v, std::memory_order_release);
    }
    if (v == 0) return 0;
    if (v < 0) return (stage_count >= 4) ? int64_t{8192} : int64_t{4096};
    return v;
}

/// Snap `raw_quantum` onto whole `grid_chunk` (`4096`) boundaries (`>= grid_chunk` when enabled).
/// Returns `0` when `raw_quantum <= 0`. Guarantees we NEVER split a prefill chunk mid-grid (`0-ULP`).
inline constexpr int64_t sarathi_snap_quantum_agx(int64_t raw_quantum, int64_t grid_chunk) noexcept {
    if (raw_quantum <= 0) return 0;
    const int64_t g = (grid_chunk > 0) ? grid_chunk : int64_t{4096};
    if (raw_quantum < g) return g;
    return (raw_quantum / g) * g;
}

inline std::atomic<int>& sarathi_pp4_adaptive_q_env_cache_agx() noexcept {
    static std::atomic<int> s_on{-1};  // -1 = uninit, 0 = off (default Q=4096), 1 = opt-in Q=8192
    return s_on;
}

/// Opt-in env gate `STRATA_SARATHI_PP4_ADAPTIVE_Q` (default 0 = keep base Q=4096 on PP4;
/// set `=1` to allow PP4 adaptive Q=8192 escalation on >16384-token text cohorts).
inline bool sarathi_pp4_adaptive_q_enabled_agx() noexcept {
    auto& st = sarathi_pp4_adaptive_q_env_cache_agx();
    int v = st.load(std::memory_order_acquire);
    if (v < 0) {
        const char* e = std::getenv("STRATA_SARATHI_PP4_ADAPTIVE_Q");
        v = (e != nullptr && e[0] != '\0' && e[0] != '0') ? 1 : 0;
        st.store(v, std::memory_order_release);
    }
    return v != 0;
}

/// Compute the effective Sarathi yield quantum inside `prefill_run_conveyor_pp4_agx`.
/// Keeps `sarathi_pf_quantum_raw_agx` untouched so `badmit_driver.hpp` entry gates never bypass.
/// Default (`adaptive_q=false`, `STRATA_SARATHI_PP4_ADAPTIVE_Q=0`/unset) keeps base quantum (`Q=4096`)
/// unchanged (capped at `<= 8192`). Only when `adaptive_q=true` (`STRATA_SARATHI_PP4_ADAPTIVE_Q=1`),
/// `!has_vision`, `stage_count >= 4`, and `total_seg_tokens > 16384` does it escalate to `Q=8192` max
/// (NEVER `16384`!).
inline constexpr int64_t sarathi_pp4_adaptive_quantum_agx(
    int64_t raw_quantum, int64_t grid_chunk, int stage_count,
    int64_t total_seg_tokens, bool has_vision, bool adaptive_q = false) noexcept {
    const int64_t snapped = sarathi_snap_quantum_agx(raw_quantum, grid_chunk);
    if (snapped <= 0) return 0;
    const int64_t pp4_cap = sarathi_snap_quantum_agx(int64_t{8192}, grid_chunk);
    if (adaptive_q && !has_vision && stage_count >= 4 && total_seg_tokens > 16384) {
        return pp4_cap;
    }
    return (snapped > pp4_cap) ? pp4_cap : snapped;
}

struct SarathiYieldContextAgx {
    int64_t quantum_tokens = 0;
    std::function<bool()> has_active_decoders;
    std::function<bool(std::string&)> yield_round_fn;
};

inline SarathiYieldContextAgx*& sarathi_yield_ctx_slot_agx() noexcept {
    thread_local SarathiYieldContextAgx* s_ctx = nullptr;
    return s_ctx;
}

inline SarathiYieldContextAgx* sarathi_active_yield_ctx_agx() noexcept {
    return sarathi_yield_ctx_slot_agx();
}

class ScopedSarathiYieldHookAgx {
public:
    explicit ScopedSarathiYieldHookAgx(SarathiYieldContextAgx* ctx) noexcept
        : prev_(sarathi_yield_ctx_slot_agx()) {
        sarathi_yield_ctx_slot_agx() = ctx;
    }
    ~ScopedSarathiYieldHookAgx() noexcept {
        sarathi_yield_ctx_slot_agx() = prev_;
    }
    ScopedSarathiYieldHookAgx(const ScopedSarathiYieldHookAgx&) = delete;
    ScopedSarathiYieldHookAgx& operator=(const ScopedSarathiYieldHookAgx&) = delete;

private:
    SarathiYieldContextAgx* prev_ = nullptr;
};

inline void sarathi_reset_for_tests_agx() noexcept {
    sarathi_decode_round_env_cache_agx().store(-1, std::memory_order_release);
    sarathi_bgen_override_env_cache_agx().store(-1, std::memory_order_release);
    sarathi_pf_quantum_env_cache_agx().store(-2, std::memory_order_release);
    sarathi_pp4_adaptive_q_env_cache_agx().store(-1, std::memory_order_release);
    auto& tel = packed_conveyor_telemetry_agx();
    tel.attempts.store(0, std::memory_order_relaxed);
    tel.hits.store(0, std::memory_order_relaxed);
    tel.decline_dm16.store(0, std::memory_order_relaxed);
    tel.decline_alias.store(0, std::memory_order_relaxed);
    tel.decline_taps.store(0, std::memory_order_relaxed);
    tel.decline_other.store(0, std::memory_order_relaxed);
    tel.sarathi_yields.store(0, std::memory_order_relaxed);
    tel.sarathi_yield_tokens.store(0, std::memory_order_relaxed);
    tel.decline_logged.store(false, std::memory_order_relaxed);
}

/// One isolated segment slice packed inside a multi-agent super-batch (`total_tokens <= pack_cap`).
struct PackedConveyorSlice {
    size_t  seg_idx = 0;
    int64_t seg_c0  = 0;
    int64_t pos0    = 0;
    int64_t n       = 0;
    int64_t off     = 0;
};

struct PackedConveyorSuperBatch {
    std::vector<PackedConveyorSlice> slices;
    int64_t total_tokens = 0;
};

/// Pure CPU-testable multi-agent super-batch packer: packs `seg_lens[0..K-1]` into super-batches of
/// at most `pack_cap` tokens (`<= m.T`, `0 MiB` extra VRAM) while preserving strictly monotonic
/// per-segment chronological ordering across super-batches (zero GDN/QSA/PLE temporal inversion).
inline std::vector<PackedConveyorSuperBatch> plan_packed_conveyor_batches_agx(
    const std::vector<int64_t>& seg_lens,
    const std::vector<int64_t>& seg_pos0,
    int64_t pack_cap) {
    std::vector<PackedConveyorSuperBatch> batches;
    if (pack_cap <= 0 || seg_lens.empty() || seg_lens.size() != seg_pos0.size()) return batches;
    for (size_t i = 0; i < seg_lens.size(); ++i) {
        if (seg_lens[i] <= 0 || seg_pos0[i] < 0) return {};
    }

    std::vector<int64_t> cursor(seg_lens.size(), 0);
    PackedConveyorSuperBatch cur{};
    auto flush = [&]() {
        if (!cur.slices.empty()) {
            batches.push_back(std::move(cur));
            cur = PackedConveyorSuperBatch{};
        }
    };

    bool any_left = true;
    while (any_left) {
        any_left = false;
        for (size_t i = 0; i < seg_lens.size(); ++i) {
            if (cursor[i] >= seg_lens[i]) continue;
            const int64_t rem = seg_lens[i] - cursor[i];
            const int64_t take = (rem < pack_cap) ? rem : pack_cap;
            if (!cur.slices.empty() && cur.total_tokens + take > pack_cap) {
                flush();
            }
            PackedConveyorSlice sl{};
            sl.seg_idx = i;
            sl.seg_c0  = cursor[i];
            sl.pos0    = seg_pos0[i] + cursor[i];
            sl.n       = take;
            sl.off     = cur.total_tokens;
            cur.slices.push_back(sl);
            cur.total_tokens += take;
            cursor[i] += take;
            if (cursor[i] < seg_lens[i]) any_left = true;
        }
    }
    flush();
    return batches;
}

/// Pure CPU-testable eligibility contract for multi-stage `Prefill::run_packed_conveyor_agx`.
/// Explicitly guards `pf_dm16()`, vision (`embd_rows`/`mrope_table`), DFlash2 taps, `pf_r16`,
/// `kva`, `loop`, `cvec`, `peer`, and GDN/QSA buffer aliasing across all stages `[1..kConveyorMaxStages]`.
struct PackedConveyorEligibility {
    bool   enabled            = false;  ///< STRATA_PF_PACKED_CONVEYOR=1
    int    stage_count        = 0;      ///< 1..kConveyorMaxStages (covers PP2/PP4 & single-stage)
    size_t seg_count          = 0;      ///< >= 2 segments
    bool   has_hand_in        = false;  ///< stage-0 must not already have hand_in_
    bool   has_vision         = false;  ///< embd_rows != nullptr or any seg embd_rows/mrope_table
    bool   has_taps           = false;  ///< DFlash2 tap_layers_ active on any stage
    bool   pf_dm16            = false;  ///< STRATA_PF_DM16 active
    bool   pf_r16             = false;  ///< STRATA_PF_R16 active
    bool   has_cvec           = false;  ///< control vector active
    bool   has_loop           = false;  ///< cyclic / loop adapter active
    bool   kva_on             = false;  ///< STRATA_KVA active
    bool   has_peer           = false;  ///< peer GPU / stage helper active
    bool   pf_alias_gdn_qsa   = false;  ///< GDN/QSA scratch union aliasing active (`STRATA_PF_ALIAS=1`)
    bool   fused_experts_ok   = false;  ///< every stage layer supports fused native/fp4/fp8 experts
    bool   buffers_ready      = false;  ///< existing m.T buffers + m.hand[0..1] (for multi-stage) ready
    bool   sessions_disjoint  = true;   ///< distinct per-agent SessionState* across concurrent slices
};

inline constexpr bool prefill_packed_conveyor_eligible_agx(const PackedConveyorEligibility& e) noexcept {
    return e.enabled &&
           e.stage_count >= 1 && e.stage_count <= kConveyorMaxStages &&
           e.seg_count >= 2u &&
           !e.has_hand_in &&
           !e.has_vision &&
           !e.has_taps &&
           !e.pf_dm16 &&
           !e.pf_r16 &&
           !e.has_cvec &&
           !e.has_loop &&
           !e.kva_on &&
           !e.has_peer &&
           !e.pf_alias_gdn_qsa &&
           e.fused_experts_ok &&
           e.buffers_ready &&
           e.sessions_disjoint;
}

/// Packed conveyor: Stage-0 must not already have `hand_in_ != nullptr`, while stale downstream `hand_in_`
/// left behind by a completed `run_impl` is NOT busy once `next_run_.valid()` is false.
/// `next_run_.valid()` MUST remain false on every stage `k = 0..P-1`.
inline constexpr bool prefill_packed_conveyor_stage_busy_agx(
    size_t stage_k,
    bool has_hand_in,
    bool next_run_valid) noexcept {
    return (stage_k == 0u && has_hand_in) || next_run_valid;
}

/// Packed conveyor ROI gate: packed conveyor only beats `prefill_conveyor_pp4` (`run_impl`) when
/// super-batching strictly reduces the number of stage passes (`!batches.empty() && batches.size() < seg_lens.size()`).
/// Keeps long cohorts (e.g. `8x3024` at `pack_cap=2048` -> 12 >= 8) on the faster `run_impl` conveyor,
/// while unlocking short-segment bursts (small multi-slot cohorts and warm deltas) where `batches.size() < segs.size()`.
inline bool prefill_packed_conveyor_roi_ok_agx(
    const std::vector<int64_t>& seg_lens,
    const std::vector<int64_t>& seg_pos0,
    int64_t pack_cap,
    size_t* out_batch_count = nullptr) {
    const auto batches = plan_packed_conveyor_batches_agx(seg_lens, seg_pos0, pack_cap);
    if (out_batch_count != nullptr) *out_batch_count = batches.size();
    return !batches.empty() && batches.size() < seg_lens.size();
}

/// Compact thread-safe registry mapping a stage identity key (`ext.get()`) -> active `PrefillConveyorTag`.
/// Avoids touching `PrefillExt` or `env.hpp` while supporting concurrent multi-stage HandWorker threads.
class PrefillConveyorRegistry {
public:
    static constexpr size_t kSlots = 16;

    void set(const void* key, const PrefillConveyorTag& tag) noexcept {
        if (key == nullptr) return;
        std::lock_guard<std::mutex> lk(mu_);
        size_t free_idx = kSlots;
        for (size_t i = 0; i < kSlots; ++i) {
            if (slots_[i].key == key) {
                if (!tag.active) {
                    slots_[i].key = nullptr;
                    slots_[i].tag = PrefillConveyorTag{};
                } else {
                    slots_[i].tag = tag;
                }
                return;
            }
            if (slots_[i].key == nullptr && free_idx == kSlots) free_idx = i;
        }
        if (tag.active && free_idx < kSlots) {
            slots_[free_idx].key = key;
            slots_[free_idx].tag = tag;
        }
    }

    PrefillConveyorTag get(const void* key) const noexcept {
        if (key == nullptr) return PrefillConveyorTag{};
        std::lock_guard<std::mutex> lk(mu_);
        for (size_t i = 0; i < kSlots; ++i) {
            if (slots_[i].key == key) return slots_[i].tag;
        }
        return PrefillConveyorTag{};
    }

    void clear(const void* key) noexcept {
        set(key, PrefillConveyorTag{});
    }

    void record_main_ss(const void* stage0_key, int stage_idx, const void* ss_ptr) noexcept {
        if (stage0_key == nullptr || ss_ptr == nullptr || stage_idx < 0 || stage_idx >= kConveyorMaxStages) return;
        std::lock_guard<std::mutex> lk(mu_);
        size_t free_idx = kSlots;
        for (size_t i = 0; i < kSlots; ++i) {
            if (main_ss_slots_[i].stage0_key == stage0_key) {
                main_ss_slots_[i].main_ss[static_cast<size_t>(stage_idx)] = ss_ptr;
                return;
            }
            if (main_ss_slots_[i].stage0_key == nullptr && free_idx == kSlots) free_idx = i;
        }
        if (free_idx < kSlots) {
            main_ss_slots_[free_idx].stage0_key = stage0_key;
            main_ss_slots_[free_idx].main_ss.fill(nullptr);
            main_ss_slots_[free_idx].main_ss[static_cast<size_t>(stage_idx)] = ss_ptr;
        }
    }

    std::vector<const void*> get_main_ss(const void* stage0_key, int stage_count) const {
        std::vector<const void*> out;
        if (stage0_key == nullptr || stage_count <= 0) return out;
        const int n = std::min(stage_count, kConveyorMaxStages);
        std::lock_guard<std::mutex> lk(mu_);
        for (size_t i = 0; i < kSlots; ++i) {
            if (main_ss_slots_[i].stage0_key == stage0_key) {
                out.resize(static_cast<size_t>(n), nullptr);
                for (int st = 0; st < n; ++st) {
                    out[static_cast<size_t>(st)] = main_ss_slots_[i].main_ss[static_cast<size_t>(st)];
                }
                return out;
            }
        }
        return out;
    }

    void reset_all() noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto& s : slots_) {
            s.key = nullptr;
            s.tag = PrefillConveyorTag{};
        }
        for (auto& m : main_ss_slots_) {
            m.stage0_key = nullptr;
            m.main_ss.fill(nullptr);
        }
    }

private:
    struct Slot {
        const void* key = nullptr;
        PrefillConveyorTag tag{};
    };
    struct MainSsSlot {
        const void* stage0_key = nullptr;
        std::array<const void*, kConveyorMaxStages> main_ss{};
    };
    mutable std::mutex mu_;
    std::array<Slot, kSlots> slots_{};
    std::array<MainSsSlot, kSlots> main_ss_slots_{};
};

inline PrefillConveyorRegistry& global_prefill_conveyor_registry_agx() noexcept {
    static PrefillConveyorRegistry reg;
    return reg;
}

template <typename ExtPtrT>
inline const void* prefill_conveyor_key_agx(const ExtPtrT& ext) noexcept {
    return static_cast<const void*>(ext.get());
}

inline const void* prefill_conveyor_key_agx(const void* raw) noexcept {
    return raw;
}

template <typename ExtPtrT>
inline bool prefill_conveyor_active_agx(const ExtPtrT& ext) noexcept {
    return global_prefill_conveyor_registry_agx().get(prefill_conveyor_key_agx(ext)).active;
}

template <typename ExtPtrT>
inline bool prefill_conveyor_has_mrope_agx(const ExtPtrT& ext) noexcept {
    const PrefillConveyorTag tag = global_prefill_conveyor_registry_agx().get(prefill_conveyor_key_agx(ext));
    return tag.active && tag.mrope_table != nullptr;
}

/// Returns true for non-conveyor runs AND for the lead segment (`seg_idx == 0`) of a conveyor batch.
/// Follower segments (`seg_idx >= 1`) must NOT fire Stage-0's lead `on_chunk` / `on_stage_chunk`.
template <typename ExtPtrT>
inline bool prefill_conveyor_is_lead_seg_agx(const ExtPtrT& ext) noexcept {
    const PrefillConveyorTag tag = global_prefill_conveyor_registry_agx().get(prefill_conveyor_key_agx(ext));
    return !tag.active || tag.seg_idx == 0u;
}

template <typename ExtPtrT>
inline PrefillConveyorTag prefill_conveyor_next_tag_agx(const ExtPtrT& ext) noexcept {
    return global_prefill_conveyor_registry_agx().get(prefill_conveyor_key_agx(ext)).for_next_stage();
}

template <typename ExtPtrT>
inline bool prefill_conveyor_has_multi_cb_agx(const ExtPtrT& ext, bool has_cb) noexcept {
    const PrefillConveyorTag tag = global_prefill_conveyor_registry_agx().get(prefill_conveyor_key_agx(ext));
    if (!tag.active) return false;
    return has_cb || (tag.multi_cb != nullptr && static_cast<bool>(*tag.multi_cb));
}

template <typename ExtPtrT, typename CallbackT>
inline bool prefill_conveyor_fire_multi_chunk_agx(
    const ExtPtrT& ext, const CallbackT& on_multi_chunk,
    const float* R_rows, int64_t T, int64_t p0, std::string& err) {
    const PrefillConveyorTag tag = global_prefill_conveyor_registry_agx().get(prefill_conveyor_key_agx(ext));
    if (!tag.active) return true;
    if (on_multi_chunk) return on_multi_chunk(tag.seg_idx, R_rows, T, p0, err);
    if (tag.multi_cb != nullptr && static_cast<bool>(*tag.multi_cb)) {
        return (*tag.multi_cb)(tag.seg_idx, R_rows, T, p0, err);
    }
    return true;
}

/// RAII binder executed on downstream stages (`1..P-1`) inside each HandWorker / async lambda.
/// Swaps `stage_ss_slot` (`next_->impl_->ss`) to the chunk's `SessionState*`, binds decoupled
/// M-RoPE on vision conveyor segments (`tag.mrope_table != nullptr`), and publishes `tag` in the
/// stage registry so this stage forwards the exact same segment identity to `stage + 1`.
/// Unconditionally restores `stage_ss_slot` and clears the registry entry on scope exit.
template <typename SessionPtrT>
class ScopedPrefillConveyorStageBind {
public:
    template <typename ExtPtrT>
    ScopedPrefillConveyorStageBind(const ExtPtrT& ext, SessionPtrT& stage_ss_slot,
                                   const PrefillConveyorTag& tag,
                                   void* stream = nullptr, int dev = -1,
                                   std::string* err = nullptr)
        : key_(prefill_conveyor_key_agx(ext)),
          ss_slot_(stage_ss_slot),
          saved_ss_(stage_ss_slot),
          active_(tag.active) {
        if (!active_) return;
        if (tag.stage0_key != nullptr && saved_ss_ != nullptr) {
            global_prefill_conveyor_registry_agx().record_main_ss(
                tag.stage0_key, tag.stage_idx, static_cast<const void*>(saved_ss_));
        }
        global_prefill_conveyor_registry_agx().set(key_, tag);
        auto* target = tag.target_ss_for_current_stage();
        if (target != nullptr) ss_slot_ = reinterpret_cast<SessionPtrT>(target);
#if defined(STRATA_AGX_EXT) && !defined(STRATA_PF_CONVEYOR_CPU_STANDALONE)
        if (tag.mrope_table != nullptr) {
            std::string local_err;
            std::string& e_ref = (err != nullptr) ? *err : local_err;
            mrope_guard_ = new ScopedLmSegMropeAgx(tag.mrope_table, tag.mrope_cells, stream, e_ref, dev);
            ok_ = mrope_guard_->ok();
        }
#else
        (void) stream; (void) dev; (void) err;
#endif
    }

    ~ScopedPrefillConveyorStageBind() noexcept {
#if defined(STRATA_AGX_EXT) && !defined(STRATA_PF_CONVEYOR_CPU_STANDALONE)
        delete mrope_guard_;
        mrope_guard_ = nullptr;
#endif
        if (!active_) return;
        ss_slot_ = saved_ss_;
        global_prefill_conveyor_registry_agx().clear(key_);
    }

    bool ok() const noexcept { return ok_; }

    ScopedPrefillConveyorStageBind(const ScopedPrefillConveyorStageBind&) = delete;
    ScopedPrefillConveyorStageBind& operator=(const ScopedPrefillConveyorStageBind&) = delete;

private:
    const void* key_ = nullptr;
    SessionPtrT& ss_slot_;
    SessionPtrT saved_ss_;
    bool active_ = false;
    bool ok_ = true;
#if defined(STRATA_AGX_EXT) && !defined(STRATA_PF_CONVEYOR_CPU_STANDALONE)
    ScopedLmSegMropeAgx* mrope_guard_ = nullptr;
#endif
};

/// Build a Stage-0 `PrefillConveyorTag` from a `stage_ss` vector (`nullptr` -> default main session).
inline PrefillConveyorTag make_prefill_conveyor_stage0_tag_agx(
    size_t seg_idx, const std::vector<strata::core::SessionState*>* stage_ss,
    const PrefillMultiChunkCb* multi_cb = nullptr,
    const int32_t* mrope_table = nullptr, int64_t mrope_cells = 0,
    const void* stage0_key = nullptr) noexcept {
    PrefillConveyorTag tag{};
    tag.active = true;
    tag.seg_idx = seg_idx;
    tag.stage_idx = 0;
    tag.multi_cb = multi_cb;
    tag.mrope_table = mrope_table;
    tag.mrope_cells = mrope_cells;
    tag.stage0_key = stage0_key;
    if (stage_ss != nullptr) {
        const int n = static_cast<int>(std::min<size_t>(stage_ss->size(), static_cast<size_t>(kConveyorMaxStages)));
        tag.n_stages = n;
        for (int i = 0; i < n; ++i) tag.stage_ss[static_cast<size_t>(i)] = (*stage_ss)[static_cast<size_t>(i)];
    }
    return tag;
}

/// Bind Stage 0's `impl_->ss` (mirroring `Prefill::run_into_slot`'s PLE borrowing) and run `fn()`
/// without draining downstream stages. Restores `impl_->ss`, `dst_ss->ple`, and the conveyor registry
/// unconditionally via RAII.
template <typename ExtPtrT, typename SessionT, typename RunFn>
inline bool prefill_conveyor_bind_stage0_and_run_agx(
    const ExtPtrT& ext, SessionT*& stage0_ss_slot,
    const std::vector<SessionT*>* stage_ss, size_t seg_idx, RunFn&& fn,
    const PrefillMultiChunkCb* multi_cb = nullptr,
    const int32_t* mrope_table = nullptr, int64_t mrope_cells = 0,
    void* stream = nullptr, int dev = -1, std::string* err = nullptr) {
#if defined(STRATA_AGX_EXT) && !defined(STRATA_PF_CONVEYOR_CPU_STANDALONE)
    std::string local_err;
    ScopedLmSegMropeAgx seg_mrope(mrope_table, mrope_cells, stream, err ? *err : local_err, dev);
    if (!seg_mrope.ok()) return false;
#else
    (void) stream; (void) dev; (void) err;
#endif
    const void* key = prefill_conveyor_key_agx(ext);
    const PrefillConveyorTag tag =
        make_prefill_conveyor_stage0_tag_agx(seg_idx, stage_ss, multi_cb, mrope_table, mrope_cells, key);
    SessionT* const main_ss = stage0_ss_slot;
    if (key != nullptr && main_ss != nullptr) {
        global_prefill_conveyor_registry_agx().record_main_ss(key, 0, static_cast<const void*>(main_ss));
    }
    SessionT* const dst_ss = (stage_ss != nullptr && !stage_ss->empty() && (*stage_ss)[0] != nullptr)
                                 ? (*stage_ss)[0]
                                 : main_ss;
    const bool swapped = (dst_ss != nullptr && dst_ss != main_ss);

    struct Stage0Guard {
        const void* key;
        SessionT*& ss_slot;
        SessionT* main_s;
        SessionT* dst_s;
        bool swapped;
        decltype(dst_s->ple) saved_ple;
        ~Stage0Guard() noexcept {
            if (swapped) {
                ss_slot = main_s;
                dst_s->ple = saved_ple;
            }
            global_prefill_conveyor_registry_agx().clear(key);
        }
    };

    decltype(dst_ss->ple) saved_ple{};
    if (swapped) {
        saved_ple = dst_ss->ple;
        dst_ss->ple = main_ss->ple;
        if (dst_ss->ple.ready()) {
            dst_ss->ple.hist = dst_ss->ple_hist;
            dst_ss->ple.prev = dst_ss->ple_prev;
        }
        stage0_ss_slot = dst_ss;
    }
    global_prefill_conveyor_registry_agx().set(key, tag);
    Stage0Guard guard{key, stage0_ss_slot, main_ss, dst_ss, swapped, saved_ple};
    return fn();
}

/// Tagged in-flight segment entry for `prefill_run_conveyor_pp4_agx`, allowing same-segment
/// continuations (`inf.seg_idx == cand_seg_idx`) to skip false self-collision while keeping
/// strict cross-segment collision detection and `max_depth` draining intact.
struct PrefillConveyorInflightEntry {
    size_t seg_idx = 0;
    std::vector<const void*> stage_ss;
};

/// Pairwise stage-by-stage session collision check resolving empty/nullptr entries to `main_ss[st]`.
/// Conservatively returns `true` whenever a needed `main_ss[st]` is unavailable (prevents partial-nullptr
/// aliasing against an unknown main session pointer).
inline bool prefill_conveyor_pair_collides_agx(
    const std::vector<const void*>& active,
    const std::vector<const void*>& candidate,
    const std::vector<const void*>& main_ss = {}) noexcept {
    const size_t n_st = std::max(std::max(active.size(), candidate.size()), main_ss.size());
    if (n_st == 0u) return true;
    auto resolve_st = [&](const std::vector<const void*>& v, size_t st) noexcept -> const void* {
        if (st < v.size() && v[st] != nullptr) return v[st];
        if (st < main_ss.size() && main_ss[st] != nullptr) return main_ss[st];
        return nullptr;
    };
    for (size_t st = 0; st < n_st; ++st) {
        const void* a_ptr = resolve_st(active, st);
        const void* c_ptr = resolve_st(candidate, st);
        if (a_ptr == nullptr || c_ptr == nullptr) return true;
        if (a_ptr == c_ptr) return true;
    }
    return false;
}

/// Pure host-testable collision detector: returns true iff `candidate` shares any resolved
/// `SessionState*` on any stage with any segment currently in `inflight`. Empty/nullptr entries
/// are resolved against `main_ss[st]` when available; if unavailable, conservatively returns `true`.
inline bool prefill_conveyor_sessions_collide_agx(
    const std::vector<std::vector<const void*>>& inflight,
    const std::vector<const void*>& candidate,
    const std::vector<const void*>& main_ss = {}) noexcept {
    for (const auto& active : inflight) {
        if (prefill_conveyor_pair_collides_agx(active, candidate, main_ss)) return true;
    }
    return false;
}

/// Tagged collision detector: skips self-collision strictly when `inf.seg_idx == cand_seg_idx`
/// (same-segment pieces preserve strict FIFO stage order on each stage's HandWorker).
inline bool prefill_conveyor_sessions_collide_agx(
    const std::vector<PrefillConveyorInflightEntry>& inflight,
    size_t cand_seg_idx,
    const std::vector<const void*>& candidate,
    const std::vector<const void*>& main_ss = {}) noexcept {
    for (const auto& inf : inflight) {
        if (inf.seg_idx == cand_seg_idx) continue;
        if (prefill_conveyor_pair_collides_agx(inf.stage_ss, candidate, main_ss)) return true;
    }
    return false;
}

/// Pure eligibility gate for `Prefill::run_multi` -> Continuous Conveyor-Belt PP4.
/// Supports both pure-text cohorts and decoupled M-RoPE vision packs (`vision-accel`, when
/// `STRATA_BADMIT_VISION_PACK=1 && STRATA_MROPE_DECOUPLED_PREFILL=1 && !force_global && pf_cuda_graph==0`).
template <typename SegT>
inline bool prefill_conveyor_pp4_eligible_agx(
    bool has_next_stage, bool has_hand_in, bool has_taps, bool has_embd_rows,
    const std::vector<SegT>& segs) noexcept {
    if (!prefill_conveyor_pp4_enabled_agx()) return false;
    if (!has_next_stage || has_hand_in || has_taps || has_embd_rows) return false;
    if (segs.size() < 2u) return false;
    bool any_vision = false;
    for (const auto& sg : segs) {
        if (sg.tokens == nullptr || sg.n <= 0) return false;
        if (sg.stage_ss.size() > static_cast<size_t>(kConveyorMaxStages)) return false;
#ifdef STRATA_AGX_EXT
        if (sg.embd_rows != nullptr || sg.mrope_table != nullptr) any_vision = true;
#endif
    }
    if (!any_vision) return true;
#if defined(STRATA_AGX_EXT) && !defined(STRATA_PF_CONVEYOR_CPU_STANDALONE)
    if (!env().badmit_vision_pack || !env().mrope_decoupled_prefill ||
        mrope_decoupled_force_global_agx() || prefill_env().pf_cuda_graph > 0) {
        return false;
    }
    for (const auto& sg : segs) {
        if constexpr (requires { sg.mrope_cells; }) {
            if (sg.embd_rows == nullptr || sg.mrope_table == nullptr ||
                sg.pos0 < 0 || sg.mrope_cells < sg.pos0 + sg.n) {
                return false;
            }
        } else {
            return false;
        }
    }
    return true;
#else
    return false;
#endif
}

/// Execute `segs` across PP2/PP4 without inter-prompt drain bubbles.
/// Enforces:
///   - Automatic drain barrier if two segments collide on a `SessionState*` or exceed `max_depth`.
///   - Unconditional RAII `ConveyorDrainGuard` on error paths (Anti-Xid invariant).
///   - Per-segment Stage-0 `embd_rows` + decoupled `ScopedLmSegMropeAgx` propagation on vision packs.
///   - Single final `drain_conveyor_agx()` after the final segment's last chunk leaves Stage 0.
namespace detail {
template <typename PrefillT, typename SegT,
          typename = decltype(std::declval<PrefillT&>().packed_conveyor_can_run_agx(
              std::declval<const std::vector<SegT>&>(), std::declval<std::string*>())),
          typename = decltype(std::declval<PrefillT&>().run_packed_conveyor_agx(
              std::declval<const std::vector<SegT>&>(), std::declval<std::string&>()))>
inline int try_run_packed_conveyor_agx(PrefillT& pf, const std::vector<SegT>& segs, std::string& err, int) {
    if (!prefill_packed_conveyor_enabled_agx()) return 0;
    std::string why;
    if (pf.packed_conveyor_can_run_agx(segs, &why)) {
        packed_conveyor_record_attempt_agx(true);
        return pf.run_packed_conveyor_agx(segs, err) ? 1 : -1;
    }
    packed_conveyor_record_attempt_agx(false, why);
    return 0;
}

template <typename PrefillT, typename SegT>
inline int try_run_packed_conveyor_agx(PrefillT&, const std::vector<SegT>&, std::string&, long) noexcept {
    return 0;
}
}  // namespace detail

template <typename PrefillT, typename SegT>
inline bool prefill_run_conveyor_pp4_agx(
    PrefillT& pf, int stage_count, const std::vector<SegT>& segs, std::string& err,
    bool check_packed = true) {
    if (check_packed) {
        if (const int packed_rc = detail::try_run_packed_conveyor_agx(pf, segs, err, 0); packed_rc != 0) {
            return packed_rc > 0;
        }
    }
    const int max_depth = prefill_conveyor_pp4_max_depth_agx(stage_count);
    if (!prefill_conveyor_pp4_logged_agx().exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr,
                     "[strata-agx] STRATA_PF_CONVEYOR_PP4=1 active (%d stages, max_depth=%d)\n",
                     stage_count, max_depth);
    }

    struct ConveyorDrainGuard {
        PrefillT* p = nullptr;
        bool armed = true;
        ~ConveyorDrainGuard() noexcept {
            if (armed && p != nullptr) {
                std::string de;
                (void) p->drain_conveyor_agx(de, false);
            }
        }
    } guard{&pf, true};

    SarathiYieldContextAgx* const sarathi_ctx = sarathi_active_yield_ctx_agx();
    const bool sarathi_hook_ready =
        (sarathi_ctx != nullptr && sarathi_ctx->quantum_tokens > 0 &&
         static_cast<bool>(sarathi_ctx->has_active_decoders) &&
         static_cast<bool>(sarathi_ctx->yield_round_fn));
    int64_t base_grid = 4096;
    if constexpr (requires { pf.chunk(); }) {
        base_grid = std::max<int64_t>(1, static_cast<int64_t>(pf.chunk()));
    }
    int64_t total_seg_tokens = 0;
    bool cohort_has_vision = false;
    for (const auto& sg : segs) {
        if (sg.n > 0) total_seg_tokens += sg.n;
        if constexpr (requires { sg.embd_rows; sg.mrope_table; }) {
            if (sg.embd_rows != nullptr || sg.mrope_table != nullptr) cohort_has_vision = true;
        }
    }
    const bool pp4_adaptive_q = sarathi_pp4_adaptive_q_enabled_agx();
    const int64_t base_quantum =
        sarathi_hook_ready
            ? sarathi_pp4_adaptive_quantum_agx(
                  sarathi_ctx->quantum_tokens, base_grid, stage_count, total_seg_tokens, cohort_has_vision,
                  pp4_adaptive_q)
            : int64_t{0};
    int64_t tokens_since_yield = 0;

    int64_t min_floor = 1024;
    if constexpr (requires { PrefillT::stream_all_min_tokens(); }) {
        min_floor = PrefillT::stream_all_min_tokens();
    } else if constexpr (requires { pf.stream_all_min_tokens(); }) {
        min_floor = pf.stream_all_min_tokens();
    }
    const auto& penv = prefill_env();
    const bool use_cohort_stage_mc =
        penv.prefill_stage_micro_chunk && penv.pp4_ramp_chunks == 0 &&
        segs.size() >= 2u && stage_count >= 2 && total_seg_tokens > 0;
    const int64_t cohort_stage_c =
        use_cohort_stage_mc
            ? resolve_stage_micro_chunk_agx(total_seg_tokens, base_grid, stage_count, min_floor,
                                            penv.pf_cuda_graph, penv.pf_hc_strip)
            : int64_t{0};

    auto query_main_ss = [&]() -> std::vector<const void*> {
        if constexpr (requires { pf.conveyor_main_ss_agx(); }) {
            const auto ms = pf.conveyor_main_ss_agx();
            std::vector<const void*> out;
            out.reserve(ms.size());
            for (const auto* p : ms) out.push_back(static_cast<const void*>(p));
            return out;
        } else if constexpr (requires { pf.agx_ext(); }) {
            return global_prefill_conveyor_registry_agx().get_main_ss(
                prefill_conveyor_key_agx(pf.agx_ext()), stage_count);
        } else {
            return {};
        }
    };

    std::vector<PrefillConveyorInflightEntry> inflight;
    inflight.reserve(segs.size());

    for (size_t si = 0; si < segs.size(); ++si) {
        const auto& sg = segs[si];
        std::vector<const void*> cand;
        cand.reserve(sg.stage_ss.size());
        for (const auto* ptr : sg.stage_ss) cand.push_back(static_cast<const void*>(ptr));

        bool has_vision_seg = false;
        if constexpr (requires { sg.embd_rows; sg.mrope_table; }) {
            has_vision_seg = (sg.embd_rows != nullptr || sg.mrope_table != nullptr);
        }

        int64_t planned_c = 0;
        if (use_cohort_stage_mc && cohort_stage_c > 0) {
            // Cohort-total micro-chunk sizing (e.g. when ROI gate declines packing):
            // size chunks across the uninterrupted multi-segment cohort using total_seg_tokens
            // rather than shrinking each individual segment independently.
            planned_c = cohort_stage_c;
        } else if constexpr (requires { pf.plan_chunk(sg.n); }) {
            planned_c = pf.plan_chunk(sg.n);
        }
        const int64_t seg_grid = (planned_c > 0 && planned_c < base_grid) ? planned_c : base_grid;
        const int64_t seg_quantum =
            (sarathi_hook_ready && !has_vision_seg)
                ? sarathi_pp4_adaptive_quantum_agx(
                      sarathi_ctx->quantum_tokens, seg_grid, stage_count, total_seg_tokens,
                      cohort_has_vision || has_vision_seg, pp4_adaptive_q)
                : int64_t{0};

        for (int64_t off = 0; off < sg.n;) {
            const bool decoders_live = sarathi_hook_ready && sarathi_ctx->has_active_decoders();
            int64_t piece_n = sg.n - off;
            if (decoders_live && seg_quantum > 0) {
                const int64_t rem_to_q = seg_quantum - tokens_since_yield;
                const int64_t take_grid =
                    (rem_to_q <= 0) ? seg_grid : (((rem_to_q + seg_grid - 1) / seg_grid) * seg_grid);
                piece_n = std::min<int64_t>(sg.n - off, take_grid);
            }

            const bool need_drain =
                !inflight.empty() &&
                ((max_depth > 0 && static_cast<int>(inflight.size()) >= max_depth) ||
                 prefill_conveyor_sessions_collide_agx(inflight, si, cand, query_main_ss()));
            if (need_drain) {
                if (!pf.drain_conveyor_agx(err, true)) {
                    guard.armed = false;
                    return false;
                }
                inflight.clear();
            }

            const bool force_for_cohort = use_cohort_stage_mc && cohort_stage_c > 0;
            if (piece_n < sg.n || force_for_cohort) {
                if constexpr (requires { pf.force_chunk(seg_grid, false, false); }) {
                    const bool is_single = (sg.n <= seg_grid);
                    const bool is_planned =
                        force_for_cohort
                            ? (seg_grid < std::min<int64_t>(sg.n, base_grid))
                            : (planned_c > 0 && planned_c < std::min<int64_t>(sg.n, base_grid));
                    pf.force_chunk(seg_grid, is_single, is_planned);
                }
            }

            bool seg_ok = false;
            if constexpr (requires { sg.mrope_cells; pf.embd_rows; }) {
                if (sg.embd_rows != nullptr || sg.mrope_table != nullptr) {
                    const float* const* const saved_embd = pf.embd_rows;
                    struct EmbdRestore {
                        PrefillT* p;
                        const float* const* prev;
                        ~EmbdRestore() noexcept { p->embd_rows = prev; }
                    } embd_guard{&pf, saved_embd};
                    pf.embd_rows = sg.embd_rows;
                    seg_ok = pf.run_nodrain_agx(sg.tokens + off, piece_n, sg.pos0 + off, err,
                                                &sg.stage_ss, si, sg.mrope_table, sg.mrope_cells);
                } else {
                    seg_ok = pf.run_nodrain_agx(sg.tokens + off, piece_n, sg.pos0 + off, err,
                                                &sg.stage_ss, si);
                }
            } else {
                seg_ok = pf.run_nodrain_agx(sg.tokens + off, piece_n, sg.pos0 + off, err,
                                            &sg.stage_ss, si);
            }
            if (!seg_ok) {
                return false;  // ConveyorDrainGuard drains downstream stages cleanly with commit_shadow=false
            }
            inflight.push_back(PrefillConveyorInflightEntry{si, cand});
            off += piece_n;
            tokens_since_yield += piece_n;

            const bool more_work = (off < sg.n) || (si + 1u < segs.size());
            const int64_t eff_q =
                (seg_quantum > 0)
                    ? seg_quantum
                    : ((sarathi_hook_ready && !has_vision_seg)
                           ? base_quantum
                           : (sarathi_hook_ready
                                  ? sarathi_snap_quantum_agx(sarathi_ctx->quantum_tokens, base_grid)
                                  : int64_t{0}));
            if (more_work && sarathi_hook_ready && eff_q > 0 && tokens_since_yield >= eff_q &&
                sarathi_ctx->has_active_decoders()) {
                if (!pf.drain_conveyor_agx(err, true)) {
                    guard.armed = false;
                    return false;
                }
                inflight.clear();
                std::string yerr;
                if (!sarathi_ctx->yield_round_fn(yerr)) {
                    err = yerr.empty() ? "prefill (conveyor): sarathi decode round failed" : yerr;
                    guard.armed = false;
                    return false;
                }
                packed_conveyor_telemetry_agx().sarathi_yields.fetch_add(1, std::memory_order_relaxed);
                packed_conveyor_telemetry_agx().sarathi_yield_tokens.fetch_add(
                    static_cast<uint64_t>(tokens_since_yield), std::memory_order_relaxed);
                tokens_since_yield = 0;
            }
        }
    }

    guard.armed = false;
    std::string drain_err;
    if (!pf.drain_conveyor_agx(drain_err, true)) {
        err = drain_err;
        return false;
    }
    return true;
}

}  // namespace strata::agx
