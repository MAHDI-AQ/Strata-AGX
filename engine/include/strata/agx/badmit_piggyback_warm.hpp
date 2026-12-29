#pragma once
// include/strata/agx/badmit_piggyback_warm.hpp - Opt-in Zero-Drain Piggybacked Warm-Delta Admission.
//
// Enforces the 6-clause D2D & recurrent-state recall safety contract (INV-1..INV-6) when admitting
// short warm delta turns (`<= 1024` tokens) alongside active decoding slots without draining the
// 4-stage pipeline (`STRATA_BADMIT_PIGGYBACK_WARM=1`, default=0).
//
// Safety invariants:
//   INV-1 (Disjoint Slot Partition): admitted slot `b` MUST be idle (`!active`, `!partial`) and
//         absent from every in-flight pipeline group `pg`.
//   INV-2 (Per-Slot Fence, Zero Global Drain): slot `b` must have `!commit_pending` and
//         `!shared_kv_release_pending`; only slot `b`'s own drafter/stream is fenced.
//   INV-3 (Strict Private-Slot Prefill): warm delta tokens execute into private `bslot_ss[k][b]`
//         via the full verifier forward+commit path (never aliases `main_ss`, never skips Prefill).
//   INV-4 (CRC32 & Strict Rewind Order): prefix hash validated before state mutation; checkpoint
//         restore runs strictly stream-ordered on `vk.stream()` before `shared_kv_truncate` & read.
//   INV-5 (Atomic Publication): slot becomes `active=true` only after async restore & drafter sync.
//   INV-6 (Fail-Closed Fallback): any image, logprobs, pin, non-default lora_scale, SharedKvArena
//         drain, lazy host upgrade, or ineligible `slot_read` falls back cleanly to `pipe_drain()`.

#include "strata/agx/env.hpp"

namespace strata::agx {
bool gdn_replay_ssm_or_state16_active_agx() noexcept;
bool gdn_deltalog_split4_enabled_agx() noexcept;
}  // namespace strata::agx

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

namespace strata::core {
struct ConversationCheckpoint;
struct ModelGeometry;
struct SessionState;
}  // namespace strata::core

namespace strata::agx {

struct WarmPiggybackParseResult {
    bool is_bgen_cmd = false;
    bool has_slot_read = false;
    bool has_piggyback = false;
    bool has_blocker_opt = false;
    int  slot = -1;
};

struct WarmPiggybackBypassInput {
    bool enabled = false;
    bool piped = false;
    bool slot_read_global = false;
    bool pipe_skv_drain = false;
    bool pipe_skv_uploads = false;
    bool in_prompt_read = false;
    bool nan_flush = false;
    bool slot_active = false;
    bool slot_partial = false;
    bool slot_in_inflight_group = false;
    bool slot_commit_pending = false;
    bool slot_commit_ev_done = false;
    bool slot_skv_release_pending = false;
    bool slot_mtp_busy = false;
    bool has_slot_read_opt = false;
    bool has_blocker_opt = false;
    int  slot = -1;
    int  n_slots = 0;
};

struct WarmPiggybackDecision {
    bool bypass_drain = false;
    int  slot = -1;
    const char* reason = "disabled";
};

namespace detail {

inline bool token_starts_with(const char* s, size_t len, const char* prefix) noexcept {
    const size_t plen = std::strlen(prefix);
    return len >= plen && std::memcmp(s, prefix, plen) == 0;
}

inline bool token_equals(const char* s, size_t len, const char* lit) noexcept {
    const size_t llen = std::strlen(lit);
    return len == llen && std::memcmp(s, lit, llen) == 0;
}

}  // namespace detail

/// Parse a `BGEN` / `BGENB` / `BGEND` command line header to determine target slot and whether
/// `slot_read=1` / `piggyback=1` is requested without any INV-6 disqualifier options.
inline WarmPiggybackParseResult parse_warm_piggyback_cmd_agx(const std::string& line, int n_slots) noexcept {
    WarmPiggybackParseResult out{};
    const char* p = line.c_str();
    const char* end = p + line.size();
    while (p < end && (*p == ' ' || *p == '\t')) ++p;
    const char* cmd_s = p;
    while (p < end && *p != ' ' && *p != '\t') ++p;
    const size_t cmd_len = static_cast<size_t>(p - cmd_s);
    if (!detail::token_equals(cmd_s, cmd_len, "BGEN") &&
        !detail::token_equals(cmd_s, cmd_len, "BGENB") &&
        !detail::token_equals(cmd_s, cmd_len, "BGEND")) {
        return out;
    }
    out.is_bgen_cmd = true;

    while (p < end && (*p == ' ' || *p == '\t')) ++p;
    if (p >= end || !std::isdigit(static_cast<unsigned char>(*p))) {
        return out;
    }
    char* slot_end = nullptr;
    const long parsed_slot = std::strtol(p, &slot_end, 10);
    if (slot_end == p || parsed_slot < 0 || parsed_slot >= n_slots) {
        return out;
    }
    out.slot = static_cast<int>(parsed_slot);
    p = slot_end;

    // Skip <max_new> token, then inspect key=value options.
    while (p < end && (*p == ' ' || *p == '\t')) ++p;
    while (p < end && *p != ' ' && *p != '\t') ++p;

    while (p < end) {
        while (p < end && (*p == ' ' || *p == '\t')) ++p;
        if (p >= end) break;
        const char* tok_s = p;
        while (p < end && *p != ' ' && *p != '\t') ++p;
        const size_t tok_len = static_cast<size_t>(p - tok_s);
        // Stop scanning at the first non key=value token (avoids O(N) scan over ASCII prompt IDs).
        if (std::memchr(tok_s, '=', tok_len) == nullptr) break;
        if (detail::token_equals(tok_s, tok_len, "slot_read=1")) {
            out.has_slot_read = true;
        } else if (detail::token_equals(tok_s, tok_len, "piggyback=1")) {
            out.has_piggyback = true;
        } else if (detail::token_starts_with(tok_s, tok_len, "img=") ||
                   detail::token_starts_with(tok_s, tok_len, "embd=") ||
                   detail::token_starts_with(tok_s, tok_len, "logprobs=") ||
                   detail::token_starts_with(tok_s, tok_len, "pin=") ||
                   detail::token_starts_with(tok_s, tok_len, "lora_scale=") ||
                   detail::token_starts_with(tok_s, tok_len, "logit_bias=") ||
                   detail::token_starts_with(tok_s, tok_len, "prefill=") ||
                   detail::token_starts_with(tok_s, tok_len, "cvec=") ||
                   detail::token_starts_with(tok_s, tok_len, "loop_passes=") ||
                   detail::token_starts_with(tok_s, tok_len, "stream_only=")) {
            out.has_blocker_opt = true;
        }
    }
    return out;
}

/// Evaluate INV-1..INV-6 fail-closed bypass eligibility before calling `pipe_drain()`.
inline WarmPiggybackDecision evaluate_warm_piggyback_bypass_agx(const WarmPiggybackBypassInput& in) noexcept {
    WarmPiggybackDecision d{};
    d.slot = in.slot;
    if (!in.enabled) { d.reason = "disabled"; return d; }
    if (!in.piped || !in.slot_read_global) { d.reason = "not_piped_slot_read"; return d; }
    if (in.slot < 0 || in.slot >= in.n_slots) { d.reason = "invalid_slot"; return d; }
    if (!in.has_slot_read_opt) { d.reason = "no_slot_read_opt"; return d; }
    if (in.has_blocker_opt) { d.reason = "inv6_blocker_opt"; return d; }
    if (in.pipe_skv_drain || in.pipe_skv_uploads || in.in_prompt_read || in.nan_flush) { d.reason = "inv6_pipeline_busy"; return d; }
    if (in.slot_active || in.slot_partial || in.slot_in_inflight_group) { d.reason = "inv1_slot_busy"; return d; }
    if ((in.slot_commit_pending && !in.slot_commit_ev_done) || in.slot_skv_release_pending) { d.reason = "inv2_slot_commit_pending"; return d; }
    if (in.slot_mtp_busy) { d.reason = "inv2_slot_mtp_busy"; return d; }
    d.bypass_drain = true;
    d.reason = "ok";
    return d;
}

/// Compute prompt rows (`>= 1`) allocated to a piggybacking `rd_on` slot inside a ragged group window.
/// Enforces:
///   - exact turn-checkpoint stop (`sl.rd_ck > sl.p` -> never overshoot `rd_ck`),
///   - exact `#4590` penalty isolation (`pen_n > 0` -> leave final prompt token solo),
///   - compact bucket snapping `{1, 2, 4, 8, 12, 16, 24, 32}` (or exact remaining tail) so
///     `STRATA_BATCH_GRAPH_CAP=64` graph cardinality stays bounded on tight-VRAM GPUs.
inline int compute_piggyback_rd_rows_agx(
    int64_t remaining_tokens_incl_x,
    int64_t max_ctx_room,
    int64_t turn_ck_cap,
    bool has_penalty,
    int spare_group_rows,
    int max_piggyback_rows,
    int drafter_row_cap) noexcept {
    if (remaining_tokens_incl_x <= 0 || spare_group_rows <= 0) return 0;

    int64_t cap = std::min<int64_t>(remaining_tokens_incl_x, std::max<int64_t>(1, max_ctx_room));
    if (has_penalty && remaining_tokens_incl_x > 1) {
        // #4590: leave the final prompt token alone in its own window so prompt tokens never enter
        // the reply's penalty window.
        cap = std::min<int64_t>(cap, remaining_tokens_incl_x - 1);
    }
    if (turn_ck_cap > 0) {
        cap = std::min<int64_t>(cap, turn_ck_cap);
    }
    const int hard_cap = std::min({
        std::max(1, spare_group_rows),
        std::max(1, max_piggyback_rows),
        std::max(1, drafter_row_cap)
    });
    const int raw = static_cast<int>(std::min<int64_t>(cap, static_cast<int64_t>(hard_cap)));
    if (raw <= 1) return std::max(0, raw);

    // If `raw` drains the exact remaining prompt or lands exactly on `turn_ck_cap`, take `raw`
    // directly so the turn completes without an unnecessary extra 1-token round.
    if (raw == cap) return raw;

    // Otherwise snap down to compact graph-cache buckets to keep CUDA graph count minimal.
    static constexpr int kBuckets[] = {32, 24, 16, 12, 8, 4, 2, 1};
    for (int b : kBuckets) {
        if (b <= raw) return b;
    }
    return 1;
}

/// Per-slot non-blocking commit completion event tracker (implemented in `generate_badmit_agx.cpp`).
/// Enables steady-state multi-turn zero-drain reuse once a finished slot's deferred commit events
/// have completed on all `n_pipe` GPU streams (`cudaEventQuery == cudaSuccess`, zero host sync).
void warm_piggyback_record_commit_ev_agx(int slot, int stage_idx, int device, void* stream) noexcept;
void warm_piggyback_record_commit_stage_agx(const int* rows, int S, int stage_idx, int device, void* stream) noexcept;
void warm_piggyback_invalidate_slot_commit_ev_agx(int slot) noexcept;
void warm_piggyback_reset_commit_events_agx() noexcept;
bool warm_piggyback_slot_commit_ready_agx(int slot, int n_pipe) noexcept;

/// Verify slot `b` is ready across ALL pipeline stages `0..n_pipe-1` for zero-drain `slot_read`
/// admission without running elastic VMM growth (`slot_kv_elastic` / `slot_gdn_elastic`),
/// `evict_idle_shared_kv` (`cudaDeviceSynchronize()` while an in-flight `pg` is active on GPU),
/// or racing an in-flight `GroupMtpStageState` wide draft job on slot `b`.
template <typename BSlotSSVec>
inline bool warm_piggyback_sr_ready_agx(
    bool has_ckpt,
    bool req_bias_empty,
    bool slot_kv_elastic,
    bool slot_gdn_elastic,
    bool any_shared_kv,
    int64_t min_free_shared_pages,
    int64_t shared_kv_page_size,
    int64_t n,
    int64_t rd_from,
    int b,
    int n_pipe,
    const BSlotSSVec& bslot_ss,
    bool slot_mtp_wide_busy = false) noexcept {
    if (!req_bias_empty || slot_kv_elastic || slot_gdn_elastic || slot_mtp_wide_busy) {
        return false;
    }
    if (has_ckpt && (any_shared_kv || env().gdn_cow_fork ||
                     (gdn_replay_ssm_or_state16_active_agx() && !gdn_deltalog_split4_enabled_agx()))) {
        return false;
    }
    if (b < 0 || n_pipe <= 0 || static_cast<size_t>(n_pipe) > bslot_ss.size()) return false;
    const int64_t ps = std::max<int64_t>(1, shared_kv_page_size);
    const int64_t delta = std::max<int64_t>(0, n - rd_from);
    const int64_t need_pages = (delta + ps - 1) / ps + 4;
    if (any_shared_kv && min_free_shared_pages < need_pages) return false;
    for (int k = 0; k < n_pipe; ++k) {
        const auto& stage_slots = bslot_ss[static_cast<size_t>(k)];
        if (static_cast<size_t>(b) >= stage_slots.size()) return false;
        const auto* s = stage_slots[static_cast<size_t>(b)].get();
        if (s == nullptr || s->gdn_state == nullptr || s->max_cells < n + 64) return false;
        if (has_ckpt) {
            for (int64_t j = 0; j < s->qsa_alloc; ++j) {
                const auto& qs = s->qsa_states[static_cast<size_t>(s->qsa_ord0 + j)];
                if (qs.shared_kv != nullptr || qs.idx_pooled_shared || qs.idx_pooled_q8 != nullptr) {
                    return false;
                }
            }
        }
        if (any_shared_kv && s->shared_kv != nullptr && s->shared_kv->arena != nullptr &&
            s->shared_kv->arena->free_pages() < need_pages) {
            return false;
        }
    }
    return true;
}

/// Template bridge for `generate.cpp` `pipe_drain()` bypass hook (<=4 lines at call site).
template <typename BSlotVec, typename PGroupVec>
inline bool serve_try_bypass_pipe_drain_warm_agx(
    const std::string& line,
    bool piped,
    bool slot_read_global,
    bool pipe_skv_drain,
    bool pipe_skv_uploads,
    bool in_prompt_read,
    bool nan_flush,
    int n_pipe,
    const BSlotVec& bs,
    const PGroupVec& pg,
    bool (*commit_ready_fn)(int, int) noexcept = nullptr) noexcept {
    const bool cold_nodrain = env().slot_read_cold && env().slot_read_cold_nodrain;
    if (!env().badmit_piggyback_warm && !cold_nodrain) return false;
    const int n_slots = static_cast<int>(bs.size());
    const auto parsed = parse_warm_piggyback_cmd_agx(line, n_slots);
    if (!parsed.is_bgen_cmd || parsed.slot < 0) return false;

    bool in_flight = false;
    for (const auto& G : pg) {
        if (!G.inflight) continue;
        for (int t = 0; t < G.S; ++t) {
            if (G.rows[t] == parsed.slot) {
                in_flight = true;
                break;
            }
        }
        if (in_flight) break;
    }

    const auto& sl = bs[static_cast<size_t>(parsed.slot)];
    WarmPiggybackBypassInput in{};
    in.enabled                 = true;
    in.piped                   = piped;
    in.slot_read_global        = slot_read_global;
    in.pipe_skv_drain          = pipe_skv_drain;
    in.pipe_skv_uploads        = pipe_skv_uploads;
    in.in_prompt_read          = in_prompt_read;
    in.nan_flush               = nan_flush;
    in.slot_active             = sl.active;
    in.slot_partial            = sl.partial;
    in.slot_in_inflight_group  = in_flight;
    in.slot_commit_pending     = sl.commit_pending;
    in.slot_commit_ev_done     = sl.commit_pending && !in_flight && commit_ready_fn != nullptr &&
                                 commit_ready_fn(parsed.slot, n_pipe);
    in.slot_skv_release_pending = sl.shared_kv_release_pending;
    in.has_slot_read_opt       = parsed.has_slot_read || parsed.has_piggyback;
    in.has_blocker_opt         = parsed.has_blocker_opt;
    in.slot                    = parsed.slot;
    in.n_slots                 = n_slots;
    return evaluate_warm_piggyback_bypass_agx(in).bypass_drain;
}

/// Stream-ordered async checkpoint restore for an idle private slot under zero-drain warm piggyback
/// (implemented in `src/agx/program/generate_badmit_agx.cpp`).
/// Eliminates the global `cudaDeviceSynchronize()` stall on active decode peers when `from_ck == true`.
/// Returns: 1 = restored asynchronously on `vk_stream`, 0 = ineligible (caller runs stock sync restore),
/// -1 = hard error (`err` populated).
int warm_piggyback_restore_ckpt_async_agx(
    const strata::core::ConversationCheckpoint& ckpt,
    strata::core::SessionState& ss,
    const strata::core::ModelGeometry& g,
    void* vk_stream,
    std::string& err) noexcept;

}  // namespace strata::agx
