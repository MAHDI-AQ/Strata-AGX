#pragma once
// include/strata/agx/prefill_chunk_plan_agx.hpp - Deterministic prefill chunk planner
// (tail-balanced split + PP4 symmetric/tail ramp) and multi-stage unread final-layer skip gate.
//
// Pure C++17 host logic with zero CUDA runtime dependency so it can be unit-tested standalone
// on CPU as well as linked into strata_prefill. All features default to OFF (upstream-identical).

#include <cstdint>
#include <vector>

#ifdef STRATA_WITH_LOOP
#define STRATA_AGX_PF_LOOP_ACTIVE (loop_on || cyc_vis_ != nullptr)
#else
#define STRATA_AGX_PF_LOOP_ACTIVE false
#endif

namespace strata::agx {

/// Effective minimum streamed chunk floor clamped strictly to `max(1024, live stream_all_min())`,
/// aligned up to 512 when `pf_hc_strip == 512` (else 256). NEVER hardcodes 1024 so `fused_bufs`
/// remains valid when `stream_all_min()` is 1536, 3072, or user-overridden.
inline constexpr int64_t prefill_stage_eff_floor_agx(int64_t min_floor,
                                                     int64_t pf_hc_strip = 0) noexcept {
    const int64_t base = (min_floor > int64_t{1024}) ? min_floor : int64_t{1024};
    const int64_t gran = (pf_hc_strip == 512) ? int64_t{512} : int64_t{256};
    return ((base + gran - 1) / gran) * gran;
}

/// Pure dual-rig PP2/PP4 stage cost-model micro-chunk selector (`STRATA_PREFILL_STAGE_MICRO_CHUNK=1`,
/// 1-release alias `STRATA_PP4_MICRO_CHUNK=2`):
///   - PP4 (`n_stages >= 4`): `n <= 12288 -> 1024`, `n > 12288 -> 2048`
///   - PP2/PP3 (`n_stages == 2 || n_stages == 3`): `n <= 8192 -> 1024`, `n <= 50176 (49K) -> 2048`, `n > 50176 -> 4096`
///   - Single-stage (`n_stages < 2`): returns `cap` untouched.
/// Strictly clamped to `eff_floor = align_up_{256|512}(max(1024, live stream_all_min()))`.
/// Under `pf_cuda_graph > 0`, snaps strictly UP onto the capturable `{512, 1024, 2048}` graph bucket
/// set (`>= eff_floor`), failing closed to `cap` if no valid bucket satisfies `>= eff_floor`.
inline constexpr int64_t resolve_stage_micro_chunk_agx(int64_t n,
                                                       int64_t cap,
                                                       int n_stages,
                                                       int64_t min_floor,
                                                       int64_t pf_cuda_graph = 0,
                                                       int64_t pf_hc_strip = 0) noexcept {
    if (n <= 0 || cap <= 0 || n_stages < 2) return cap;
    const int64_t eff_floor = prefill_stage_eff_floor_agx(min_floor, pf_hc_strip);
    int64_t raw_target = cap;
    if (n_stages >= 4) {
        raw_target = (n <= int64_t{12288}) ? int64_t{1024} : int64_t{2048};
    } else {
        if (n <= int64_t{8192}) {
            raw_target = int64_t{1024};
        } else if (n <= int64_t{50176}) {
            raw_target = int64_t{2048};
        } else {
            raw_target = int64_t{4096};
        }
    }
    int64_t target = (raw_target > eff_floor) ? raw_target : eff_floor;
    if (pf_cuda_graph > 0) {
        // Capturable prefill CUDA graph buckets are strictly {512, 1024, 2048}.
        if (target <= 512) {
            target = 512;
        } else if (target <= 1024) {
            target = 1024;
        } else if (target <= 2048) {
            target = 2048;
        } else {
            return cap;
        }
    }
    if (target >= cap || n <= target) return cap;
    return target;
}

/// Pure tail-balanced uniform chunk resolver:
///   k = ceil(n / cap), rem = n - (k - 1) * cap
///   Only reshapes when 0 < rem < 1024 (runt tail), computing C' = align_up(ceil(n / k), 256)
///   (or align_up_512 when `pf_hc_strip == 512`).
///   Uses scaled knee = max(eff_floor, align_up_256(cap * 3 / 4)) (3072 at cap=4096, 1536 at cap=2048),
///   enforces `new_tail >= eff_floor` (preserving `fused_bufs` on `stream_all_min()` 1536/3072/override),
///   and under `pf_cuda_graph > 0` rejects any non-`{512, 1024, 2048}` graph bucket.
int64_t resolve_tail_balanced_chunk_agx(int64_t n,
                                        int64_t cap,
                                        int64_t min_floor,
                                        int64_t pf_cuda_graph = 0,
                                        int64_t pf_hc_strip = 0) noexcept;

/// Build the complete deterministic chunk-size sequence for prompt length `n` and max buffer `cap`.
/// Guarantees:
///   - sum(chunks) == n
///   - 1 <= chunks[i] <= cap for every chunk
///   - When tail_balance == false && ramp_mode == 0: exact upstream fixed `cap` + final remainder
///   - When ramp_mode == 1 (PP4 symmetric ramp): [1024, 2048, body..., 2048, 1024] for stages >= 4,
///     cap >= 4096, min_floor <= 1024, n >= 10240, with zero <1024 runt chunks
///   - When ramp_mode == 2 (PP4 tail-only ramp): [body..., 2048, 1024] for stages >= 4,
///     cap >= 4096, min_floor <= 1024, n >= 7168, with monotonically non-increasing tail
std::vector<int64_t> plan_prefill_chunks_agx(int64_t n,
                                             int64_t cap,
                                             int n_stages,
                                             int64_t min_floor,
                                             bool tail_balance,
                                             int ramp_mode,
                                             int64_t pf_cuda_graph = 0,
                                             int64_t pf_hc_strip = 0);

/// Pure step lookup returning the exact chunk length `T` starting at offset `c0` in `[0, n)`.
/// Returns `min(cap, n - c0)` identically when disabled or when `is_downstream == true`.
int64_t prefill_chunk_step_t_pure_agx(int64_t c0,
                                      int64_t n,
                                      int64_t cap,
                                      int n_stages,
                                      bool is_downstream,
                                      int64_t min_floor,
                                      bool tail_balance,
                                      int ramp_mode,
                                      int64_t pf_cuda_graph = 0,
                                      int64_t pf_hc_strip = 0) noexcept;

/// True when `STRATA_PP4_RAMP_CHUNKS` is enabled (> 0) in prefill_env().
bool prefill_ramp_chunks_active_agx() noexcept;

/// True when `STRATA_PP4_RAMP_CHUNKS` will actually reshape `(n, cap, n_stages, min_floor)`.
bool prefill_ramp_chunks_will_activate_agx(int64_t n,
                                           int64_t cap,
                                           int n_stages,
                                           int64_t min_floor) noexcept;

/// Hook for `Prefill::plan_chunk`: preserves full `cap` when PP4 ramp chunks will run, and
/// applies `STRATA_PREFILL_TAIL_BALANCE=1` when enabled. Returns `base_plan` verbatim when off.
int64_t prefill_plan_chunk_cap_agx(int64_t n,
                                   int64_t full_t,
                                   int64_t cap,
                                   int64_t base_plan,
                                   int n_stages,
                                   int64_t min_floor) noexcept;

/// Hook for `Prefill::run_impl` (unforced path): applies `STRATA_PREFILL_TAIL_BALANCE=1` on top
/// of the resolved chunk cap `C` (no-op when off or when PP4 ramp chunks will run).
int64_t prefill_resolve_run_chunk_agx(int64_t C,
                                      int64_t n,
                                      int n_stages,
                                      int64_t min_floor) noexcept;

/// Env-driven per-chunk length `T(c0)` for both `ple_gather` lookahead and main chunk loop.
int64_t prefill_plan_step_t_agx(int64_t c0,
                                int64_t n,
                                int64_t cap,
                                int n_stages,
                                bool is_downstream,
                                int64_t min_floor) noexcept;

/// True when persistent `m.hand_worker` should be reused across multi-stage chunks.
bool prefill_use_persistent_hand_worker_agx() noexcept;

// =================================================================================================
// Cross-Thread Unread Final-Layer (Layer 39) Pruning Scope (`STRATA_PF_SKIP_UNREAD_L39=1`)
// =================================================================================================

/// Process-visible RAII scope binding the first prompt token position whose final residual row
/// `m.R` after the final layer will actually be read by `on_chunk` (e.g., `INT64_MAX` when no
/// drafter is active, or `active_mtp().first_needed()` when an MTP drafter window is active).
/// Unlike thread-local `TerminalRead`, this is safe across multi-stage pipeline worker threads
/// where Stage 0 runs on the caller thread and the final stage runs on `hand_worker` / `std::async`.
class ScopedPrefillUnreadL39 {
public:
    ScopedPrefillUnreadL39(const void* last_stage_pf, int64_t first_needed, bool eligible) noexcept;
    ~ScopedPrefillUnreadL39() noexcept;

    ScopedPrefillUnreadL39(const ScopedPrefillUnreadL39&) = delete;
    ScopedPrefillUnreadL39& operator=(const ScopedPrefillUnreadL39&) = delete;

private:
    const void* owner_ = nullptr;
    bool active_ = false;
    bool had_prev_ = false;
    int64_t prev_first_needed_ = 0;
    bool prev_eligible_ = false;
};

/// Inspect the active cross-thread unread bound for `pf_ptr` (for unit testing and runtime gating).
bool prefill_lookup_unread_l39_agx(const void* pf_ptr, int64_t& first_needed_out) noexcept;

/// Exact 0.0-ULP safety gate for skipping unread final-layer (layer `n_layers - 1 == 39`)
/// stateless query/attention-output + MoE FFN/HC compute after persistent KV cache and QSA
/// indexer appends have completed for all `T` tokens in `[p0, p0 + T)`.
///
/// Always fails closed (returns `false`) unless:
///   - `STRATA_PF_SKIP_UNREAD_L39=1` is explicitly enabled,
///   - this stage is the final stage (`!has_next_stage && stage_le == n_layers`),
///   - architecture is verified 40-layer with final layer QSA (`n_layers == 40 && is_last_layer_qsa`),
///   - no consumer of final residuals or layer-39 routing is active (`!has_taps`, `!has_kva`,
///     `!has_routes`, `!has_cvec`, `!has_loop`, and no debug dump/override env vars set),
///   - and every token in `[p0, p0 + T)` lies strictly before `first_needed` (`p0 + T <= first_needed`),
///     where `first_needed == INT64_MAX` when `!has_on_chunk`, or comes from an active
///     `ScopedPrefillUnreadL39` registration on `pf_ptr` when `has_on_chunk == true`.
bool prefill_skip_unread_l39_agx(const void* pf_ptr,
                                 int64_t p0,
                                 int64_t T,
                                 int64_t n_layers,
                                 int64_t stage_le,
                                 bool has_next_stage,
                                 bool is_last_layer_qsa,
                                 bool has_on_chunk,
                                 bool has_taps,
                                 bool has_kva,
                                 bool has_routes,
                                 bool has_cvec,
                                 bool has_loop) noexcept;

}  // namespace strata::agx
