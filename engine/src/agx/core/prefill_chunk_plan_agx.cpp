// src/agx/core/prefill_chunk_plan_agx.cpp - Deterministic prefill chunk planner
// (tail-balanced split + PP4 ramp) and cross-thread unread final-layer skip gate.
//
// Pure C++17 host implementation (zero CUDA runtime dependency). Auto-discovered into
// strata_prefill by engine/cmake/agx_extensions.cmake (`^prefill.*_agx\.cpp$`).

#include "strata/agx/prefill_chunk_plan_agx.hpp"
#include "strata/agx/env_prefill.hpp"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <utility>
#include <vector>

namespace strata::agx {

namespace {

constexpr int64_t kAlignGranularity = 256;
constexpr int64_t kAlignStrip512 = 512;
constexpr int64_t kRuntThreshold = 1024;
constexpr int64_t kRampStep0 = 1024;
constexpr int64_t kRampStep1 = 2048;
constexpr int64_t kRampEndTokens = kRampStep0 + kRampStep1;  // 3072
constexpr int64_t kRampMinCap = 4096;

inline int64_t align_up_256(int64_t x) noexcept {
    if (x <= 0) return 0;
    return ((x + kAlignGranularity - 1) / kAlignGranularity) * kAlignGranularity;
}

inline int64_t align_up_512(int64_t x) noexcept {
    if (x <= 0) return 0;
    return ((x + kAlignStrip512 - 1) / kAlignStrip512) * kAlignStrip512;
}

inline int64_t graph_bucket_snap(int64_t chunk_t) noexcept {
    if (chunk_t >= 2048) return 2048;
    if (chunk_t >= 1024) return 1024;
    return 512;
}

inline bool ramp_preconditions_met(int64_t n, int64_t cap, int n_stages, int64_t min_floor,
                                   int ramp_mode) noexcept {
    if (ramp_mode <= 0 || n_stages < 4 || cap < kRampMinCap) return false;
    if (min_floor > kRampStep0) return false;  // Respect fused-layout / CPU-share floor
    const int64_t min_n = (ramp_mode == 1) ? (2 * kRampEndTokens + kRampMinCap)  // 10,240
                                           : (kRampEndTokens + kRampMinCap);     //  7,168
    return n >= min_n;
}

inline int64_t ramp_dead_zone_fallback_cap(int64_t n, int64_t cap, int n_stages, int64_t min_floor,
                                           int ramp_mode, int64_t pf_cuda_graph) noexcept {
    if (ramp_mode > 0 && n_stages >= 4 && cap >= kRampMinCap && n > kRampStep1 && min_floor <= kRampStep1) {
        return pf_cuda_graph > 0 ? graph_bucket_snap(kRampStep1) : kRampStep1;
    }
    return cap;
}

inline bool env_nonempty(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0';
}

inline bool env_flag_set_nonzero(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
}

struct UnreadL39Entry {
    const void* owner = nullptr;
    int64_t first_needed = 0;
    bool eligible = false;
};

struct UnreadL39Registry {
    std::mutex mu;
    std::vector<UnreadL39Entry> entries;
};

UnreadL39Registry& unread_registry() noexcept {
    static UnreadL39Registry reg;
    return reg;
}

}  // namespace

int64_t resolve_tail_balanced_chunk_agx(int64_t n,
                                        int64_t cap,
                                        int64_t min_floor,
                                        int64_t pf_cuda_graph,
                                        int64_t pf_hc_strip) noexcept {
    if (n <= 0 || cap <= 0 || n <= cap) return cap;
    const int64_t eff_floor = prefill_stage_eff_floor_agx(min_floor, pf_hc_strip);
    const int64_t scaled_knee = align_up_256((cap * 3) / 4);
    const int64_t knee = std::max<int64_t>(eff_floor, scaled_knee);
    if (cap < knee) return cap;

    const int64_t k = (n + cap - 1) / cap;
    if (k <= 1) return cap;
    const int64_t rem = n - (k - 1) * cap;
    // Runt rule: only reshape when the final remainder is strictly below 1,024 tokens.
    if (rem >= kRuntThreshold) return cap;

    const int64_t raw = (n + k - 1) / k;
    const int64_t c_prime = (pf_hc_strip == 512) ? align_up_512(raw) : align_up_256(raw);
    if (c_prime >= cap || c_prime < knee) return cap;
    // Under pf_cuda_graph > 0, only {512, 1024, 2048} graph buckets are capturable; reject non-buckets.
    if (pf_cuda_graph > 0 && graph_bucket_snap(c_prime) != c_prime) return cap;

    // Enforce new_tail >= eff_floor so reshaped tails never drop below live stream_all_min().
    const int64_t new_tail = n - (k - 1) * c_prime;
    if (new_tail < eff_floor) return cap;
    return c_prime;
}

std::vector<int64_t> plan_prefill_chunks_agx(int64_t n,
                                             int64_t cap,
                                             int n_stages,
                                             int64_t min_floor,
                                             bool tail_balance,
                                             int ramp_mode,
                                             int64_t pf_cuda_graph,
                                             int64_t pf_hc_strip) {
    std::vector<int64_t> out;
    if (n <= 0 || cap <= 0) return out;

    const bool do_ramp = ramp_preconditions_met(n, cap, n_stages, min_floor, ramp_mode);
    if (!do_ramp) {
        const int64_t dz_cap = ramp_dead_zone_fallback_cap(n, cap, n_stages, min_floor, ramp_mode, pf_cuda_graph);
        const int64_t eff_c = (dz_cap < cap)
                                  ? dz_cap
                                  : (tail_balance ? resolve_tail_balanced_chunk_agx(n, cap, min_floor, pf_cuda_graph, pf_hc_strip) : cap);
        const int64_t step = std::max<int64_t>(1, eff_c);
        out.reserve(static_cast<size_t>((n + step - 1) / step));
        for (int64_t pos = 0; pos < n; pos += step) {
            out.push_back(std::min<int64_t>(step, n - pos));
        }
        return out;
    }

    const bool sym_head = (ramp_mode == 1);
    const int64_t head_toks = sym_head ? kRampEndTokens : 0;
    const int64_t tail_toks = kRampEndTokens;
    const int64_t body_n = n - head_toks - tail_toks;
    const int64_t body_c = tail_balance
                               ? resolve_tail_balanced_chunk_agx(body_n, cap, min_floor, pf_cuda_graph, pf_hc_strip)
                               : cap;

    const int64_t body_full = body_n / body_c;
    const int64_t body_rem = body_n % body_c;

    out.reserve(static_cast<size_t>(body_full + 6));
    if (sym_head) {
        out.push_back(kRampStep0);
        out.push_back(kRampStep1);
    }
    for (int64_t i = 0; i < body_full; ++i) {
        out.push_back(body_c);
    }

    // Emit transition + tail ramp monotonically without creating any < 1,024-token runt chunk.
    if (body_rem == 0) {
        out.push_back(kRampStep1);
        out.push_back(kRampStep0);
    } else if (body_rem < kRuntThreshold) {
        // Merge the tiny runt into the 2,048 transition chunk (2049..3071 <= 4096 <= cap).
        out.push_back(kRampStep1 + body_rem);
        out.push_back(kRampStep0);
    } else if (body_rem < kRampStep1) {
        // Keep the tail monotonically non-increasing: 4096 -> 2048 -> [1024..2047] -> 1024.
        out.push_back(kRampStep1);
        out.push_back(body_rem);
        out.push_back(kRampStep0);
    } else {
        // Already monotonically non-increasing: 4096 -> [2048..cap-1] -> 2048 -> 1024.
        out.push_back(body_rem);
        out.push_back(kRampStep1);
        out.push_back(kRampStep0);
    }
    return out;
}

int64_t prefill_chunk_step_t_pure_agx(int64_t c0,
                                      int64_t n,
                                      int64_t cap,
                                      int n_stages,
                                      bool is_downstream,
                                      int64_t min_floor,
                                      bool tail_balance,
                                      int ramp_mode,
                                      int64_t pf_cuda_graph,
                                      int64_t pf_hc_strip) noexcept {
    const int64_t rem = n - c0;
    if (rem <= 0 || cap <= 0) return 0;
    const int64_t fallback = std::min<int64_t>(cap, rem);
    if (is_downstream || !ramp_preconditions_met(n, cap, n_stages, min_floor, ramp_mode)) {
        if (!is_downstream) {
            const int64_t dz_cap = ramp_dead_zone_fallback_cap(n, cap, n_stages, min_floor, ramp_mode, pf_cuda_graph);
            if (dz_cap < cap) return std::min<int64_t>(dz_cap, rem);
        }
        return fallback;
    }

    // O(1) exact lookup matching plan_prefill_chunks_agx() without heap allocation on hot loop.
    const bool sym_head = (ramp_mode == 1);
    const int64_t head_toks = sym_head ? kRampEndTokens : 0;
    if (sym_head) {
        if (c0 == 0) return kRampStep0;
        if (c0 == kRampStep0) return kRampStep1;
    }

    const int64_t body_n = n - head_toks - kRampEndTokens;
    const int64_t body_c = tail_balance
                               ? resolve_tail_balanced_chunk_agx(body_n, cap, min_floor, pf_cuda_graph, pf_hc_strip)
                               : cap;
    const int64_t body_full = body_n / body_c;
    const int64_t body_rem = body_n % body_c;
    const int64_t body_full_end = head_toks + body_full * body_c;

    if (c0 >= head_toks && c0 < body_full_end && ((c0 - head_toks) % body_c) == 0) {
        return body_c;
    }

    // Tail transition zone starting at body_full_end:
    int64_t tail_chunks[3] = {0, 0, 0};
    int n_tail = 0;
    if (body_rem == 0) {
        tail_chunks[0] = kRampStep1;
        tail_chunks[1] = kRampStep0;
        n_tail = 2;
    } else if (body_rem < kRuntThreshold) {
        tail_chunks[0] = kRampStep1 + body_rem;
        tail_chunks[1] = kRampStep0;
        n_tail = 2;
    } else if (body_rem < kRampStep1) {
        tail_chunks[0] = kRampStep1;
        tail_chunks[1] = body_rem;
        tail_chunks[2] = kRampStep0;
        n_tail = 3;
    } else {
        tail_chunks[0] = body_rem;
        tail_chunks[1] = kRampStep1;
        tail_chunks[2] = kRampStep0;
        n_tail = 3;
    }

    int64_t cursor = body_full_end;
    for (int i = 0; i < n_tail; ++i) {
        if (c0 == cursor) return tail_chunks[i];
        cursor += tail_chunks[i];
    }

    // Off-grid caller (defensive fallback): never overrun buffer `cap` or `rem`.
    return fallback;
}

bool prefill_ramp_chunks_active_agx() noexcept {
    return prefill_env().pp4_ramp_chunks > 0;
}

bool prefill_ramp_chunks_will_activate_agx(int64_t n,
                                           int64_t cap,
                                           int n_stages,
                                           int64_t min_floor) noexcept {
    return ramp_preconditions_met(n, cap, n_stages, min_floor, prefill_env().pp4_ramp_chunks);
}

int64_t prefill_plan_chunk_cap_agx(int64_t n,
                                   int64_t full_t,
                                   int64_t cap,
                                   int64_t base_plan,
                                   int n_stages,
                                   int64_t min_floor) noexcept {
    const auto& pe = prefill_env();
    const int64_t eff_cap = (base_plan > 0) ? base_plan : cap;
    if (pe.pp4_ramp_chunks > 0) {
        if (ramp_preconditions_met(n, eff_cap, n_stages, min_floor, pe.pp4_ramp_chunks)) {
            return eff_cap < full_t ? eff_cap : 0;
        }
        const int64_t dz_cap = ramp_dead_zone_fallback_cap(n, eff_cap, n_stages, min_floor, pe.pp4_ramp_chunks, pe.pf_cuda_graph);
        if (dz_cap < eff_cap) return dz_cap;
    }

    int64_t cur = eff_cap;
    if (pe.prefill_stage_micro_chunk) {
        const int64_t mc = resolve_stage_micro_chunk_agx(
            n, cur, n_stages, min_floor, pe.pf_cuda_graph, pe.pf_hc_strip);
        if (mc < cur) {
            static std::atomic<bool> logged_mc{false};
            if (!logged_mc.exchange(true, std::memory_order_relaxed)) {
                std::fprintf(stderr,
                             "[strata-agx] prefill_stage_micro_chunk: active (n=%lld, cap=%lld -> C=%lld, stages=%d, floor=%lld)\n",
                             static_cast<long long>(n), static_cast<long long>(cur),
                             static_cast<long long>(mc), n_stages, static_cast<long long>(min_floor));
            }
            cur = mc;
        }
    }
    if (pe.prefill_tail_balance) {
        const int64_t tb = resolve_tail_balanced_chunk_agx(
            n, cur, min_floor, pe.pf_cuda_graph, pe.pf_hc_strip);
        if (tb < cur) {
            static std::atomic<bool> logged{false};
            if (!logged.exchange(true, std::memory_order_relaxed)) {
                std::fprintf(stderr,
                             "[strata-agx] prefill_tail_balance: active (n=%lld, cap=%lld -> C=%lld, stages=%d)\n",
                             static_cast<long long>(n), static_cast<long long>(cur),
                             static_cast<long long>(tb), n_stages);
            }
            cur = tb;
        }
    }
    return (cur < eff_cap) ? cur : base_plan;
}

int64_t prefill_resolve_run_chunk_agx(int64_t C,
                                      int64_t n,
                                      int n_stages,
                                      int64_t min_floor) noexcept {
    const auto& pe = prefill_env();
    if (pe.pp4_ramp_chunks > 0) {
        if (ramp_preconditions_met(n, C, n_stages, min_floor, pe.pp4_ramp_chunks)) {
            return C;
        }
        const int64_t dz_cap = ramp_dead_zone_fallback_cap(n, C, n_stages, min_floor, pe.pp4_ramp_chunks, pe.pf_cuda_graph);
        if (dz_cap < C) return dz_cap;
    }

    int64_t cur = C;
    if (pe.prefill_stage_micro_chunk) {
        const int64_t mc = resolve_stage_micro_chunk_agx(
            n, cur, n_stages, min_floor, pe.pf_cuda_graph, pe.pf_hc_strip);
        if (mc < cur) {
            static std::atomic<bool> logged_mc{false};
            if (!logged_mc.exchange(true, std::memory_order_relaxed)) {
                std::fprintf(stderr,
                             "[strata-agx] prefill_stage_micro_chunk: active (n=%lld, cap=%lld -> C=%lld, stages=%d, floor=%lld)\n",
                             static_cast<long long>(n), static_cast<long long>(cur),
                             static_cast<long long>(mc), n_stages, static_cast<long long>(min_floor));
            }
            cur = mc;
        }
    }
    if (pe.prefill_tail_balance) {
        const int64_t tb = resolve_tail_balanced_chunk_agx(
            n, cur, min_floor, pe.pf_cuda_graph, pe.pf_hc_strip);
        if (tb < cur) {
            static std::atomic<bool> logged{false};
            if (!logged.exchange(true, std::memory_order_relaxed)) {
                std::fprintf(stderr,
                             "[strata-agx] prefill_tail_balance: active (n=%lld, cap=%lld -> C=%lld, stages=%d)\n",
                             static_cast<long long>(n), static_cast<long long>(cur),
                             static_cast<long long>(tb), n_stages);
            }
            cur = tb;
        }
    }
    return cur;
}

int64_t prefill_plan_step_t_agx(int64_t c0,
                                int64_t n,
                                int64_t cap,
                                int n_stages,
                                bool is_downstream,
                                int64_t min_floor) noexcept {
    const auto& pe = prefill_env();
    const int64_t t = prefill_chunk_step_t_pure_agx(c0, n, cap, n_stages, is_downstream, min_floor,
                                                    pe.prefill_tail_balance, pe.pp4_ramp_chunks,
                                                    pe.pf_cuda_graph, pe.pf_hc_strip);
    if (!is_downstream && c0 == 0 && pe.pp4_ramp_chunks > 0 &&
        ramp_preconditions_met(n, cap, n_stages, min_floor, pe.pp4_ramp_chunks)) {
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true, std::memory_order_relaxed)) {
            const auto seq = plan_prefill_chunks_agx(n, cap, n_stages, min_floor,
                                                     pe.prefill_tail_balance, pe.pp4_ramp_chunks,
                                                     pe.pf_cuda_graph, pe.pf_hc_strip);
            std::fprintf(stderr,
                         "[strata-agx] pp4_ramp_chunks: active (mode=%d, n=%lld, cap=%lld, stages=%d, chunks=%zu, first=%lld)\n",
                         pe.pp4_ramp_chunks, static_cast<long long>(n), static_cast<long long>(cap),
                         n_stages, seq.size(), static_cast<long long>(t));
        }
    }
    return t;
}

bool prefill_use_persistent_hand_worker_agx() noexcept {
    const auto& pe = prefill_env();
    return pe.pp4_micro_chunk_val > 0 || pe.pp4_dynamic_shrink > 0 ||
           pe.pp4_ramp_chunks > 0 || pe.prefill_tail_balance ||
           pe.prefill_stage_micro_chunk;
}

// =================================================================================================
// Cross-Thread Unread Final-Layer (Layer 39) Pruning Scope (`STRATA_PF_SKIP_UNREAD_L39=1`)
// =================================================================================================

ScopedPrefillUnreadL39::ScopedPrefillUnreadL39(const void* last_stage_pf,
                                               int64_t first_needed,
                                               bool eligible) noexcept
    : owner_(last_stage_pf) {
    if (owner_ == nullptr) return;
    auto& reg = unread_registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    for (auto& e : reg.entries) {
        if (e.owner == owner_) {
            had_prev_ = true;
            prev_first_needed_ = e.first_needed;
            prev_eligible_ = e.eligible;
            e.first_needed = first_needed;
            e.eligible = eligible;
            active_ = true;
            return;
        }
    }
    reg.entries.push_back(UnreadL39Entry{owner_, first_needed, eligible});
    active_ = true;
}

ScopedPrefillUnreadL39::~ScopedPrefillUnreadL39() noexcept {
    if (!active_ || owner_ == nullptr) return;
    auto& reg = unread_registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    for (size_t i = 0; i < reg.entries.size(); ++i) {
        if (reg.entries[i].owner == owner_) {
            if (had_prev_) {
                reg.entries[i].first_needed = prev_first_needed_;
                reg.entries[i].eligible = prev_eligible_;
            } else {
                reg.entries.erase(reg.entries.begin() + static_cast<std::ptrdiff_t>(i));
            }
            return;
        }
    }
}

bool prefill_lookup_unread_l39_agx(const void* pf_ptr, int64_t& first_needed_out) noexcept {
    if (pf_ptr == nullptr) return false;
    auto& reg = unread_registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    for (const auto& e : reg.entries) {
        if (e.owner == pf_ptr) {
            if (!e.eligible) return false;
            first_needed_out = e.first_needed;
            return true;
        }
    }
    return false;
}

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
                                 bool has_loop) noexcept {
    if (!prefill_env().pf_skip_unread_l39) return false;
    if (T <= 0 || p0 < 0) return false;
    // Only the final stage ending at layer 39 of a verified 40-layer QSA-terminal model.
    if (has_next_stage || n_layers != 40 || stage_le != n_layers || !is_last_layer_qsa) return false;
    // Fail closed if any residual tap, KVA oracle/approx, route observer, control vector, or loop is active.
    if (has_taps || has_kva || has_routes || has_cvec || has_loop) return false;
    // Fail closed if any residual/QSA/routing debug dump or override env var is active.
    if (env_nonempty("STRATA_PREFILL_DUMP_R") ||
        env_nonempty("STRATA_PREFILL_DUMP_R_ALL") ||
        env_nonempty("STRATA_QSA_DUMP") ||
        env_nonempty("STRATA_DBG_NAN") ||
        env_nonempty("STRATA_DBG_FEAT") ||
        env_nonempty("STRATA_DBG_ROUTE_OVERRIDE") ||
        env_flag_set_nonzero("STRATA_I8_COUNT")) {
        return false;
    }

    int64_t first_needed = 0;
    if (!has_on_chunk) {
        // No downstream stage, no taps, no dumps, and no on_chunk callback -> final residuals are 100% unread.
        first_needed = INT64_MAX;
    } else {
        // on_chunk is registered (e.g., serve mode): require an explicit ScopedPrefillUnreadL39 bound.
        if (!prefill_lookup_unread_l39_agx(pf_ptr, first_needed)) return false;
    }

    if (first_needed <= 0) return false;
    if (first_needed < INT64_MAX && p0 + T > first_needed) return false;

    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr,
                     "[strata-agx] pf_skip_unread_l39: active (p0=%lld, T=%lld, first_needed=%lld)\n",
                     static_cast<long long>(p0), static_cast<long long>(T),
                     static_cast<long long>(first_needed));
    }
    return true;
}

}  // namespace strata::agx
