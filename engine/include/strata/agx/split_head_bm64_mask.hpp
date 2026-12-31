#pragma once
// include/strata/agx/split_head_bm64_mask.hpp - Zero-DRAM Split-Head BM=64 Per-Row Penalties &
// Post-</think> Packed XGrammar Bitmask Contract + Bit-Exact CPU Reference / Top-64 Host Sampler.
//
// Opt-in via `STRATA_SPLIT_HEAD_BM64_GRAMMAR_MASK=1` (default 0, paired with
// `STRATA_SPLIT_HEAD_BM64_TOPK64=1`). Pure C++20 header with zero CUDA header dependencies so
// offline CPU unit tests and sidecar host code share identical contracts and arithmetic.

#include "strata/agx/cuda_dispatch.hpp"
#include "strata/kernels/sampler.hpp"

#include <cstdlib>
#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace strata::agx {

inline constexpr int kBm64DefaultVocab = 248320;
inline constexpr int kBm64SubParts = 8;
inline constexpr int kBm64TilesPerSub = 8;
inline constexpr int kBm64SubSpan = 512;
inline constexpr int kBm64TileM = 64;

inline constexpr uint32_t bm64_bitmask_words_for_vocab(int vocab) noexcept {
    return vocab > 0 ? static_cast<uint32_t>((vocab + 31) / 32) : 0u;
}

/// 128-byte cache-line-aligned row stride in `uint32_t` words for GPU XGrammar-2 bitmask slabs
/// (e.g. `7,760 -> 7,776` words = `31,104 B/row` for `V = 248,320`, guaranteeing 8B `uint2` alignment
/// and zero cross-row L1/L2 cache-line false sharing across `B <= 64` concurrent rows).
inline constexpr uint32_t bm64_bitmask_stride_words(int vocab) noexcept {
    const uint32_t w = bm64_bitmask_words_for_vocab(vocab);
    return (w + 31u) & ~31u;
}

inline constexpr size_t bm64_bitmask_bytes_for_vocab(int vocab) noexcept {
    return static_cast<size_t>(bm64_bitmask_words_for_vocab(vocab)) * sizeof(uint32_t);
}

static_assert(bm64_bitmask_words_for_vocab(kBm64DefaultVocab) == 7760u,
              "248,320 vocab must pack into exactly 7,760 uint32_t words");
static_assert(bm64_bitmask_stride_words(kBm64DefaultVocab) == 7776u,
              "248,320 vocab 128B-padded stride must be exactly 7,776 uint32_t words (31,104 B)");
static_assert(bm64_bitmask_bytes_for_vocab(kBm64DefaultVocab) == 31040u,
              "248,320 vocab bitmask must be exactly 31,040 bytes per active masked row");

/// Strict 0-ULP eligibility gate for Zero-DRAM Top-64 finish (solo & batch):
///   - Rejects `logit_bias != nullptr` (dense full-vocab bias).
///   - Greedy (`greedy` or `temperature <= 0`) is ALWAYS 0-ULP exact regardless of `top_k`.
///   - Sampled (`!greedy && temperature > 0`) is strictly 0-ULP exact ONLY when `1 <= top_k <= 64`;
///     `top_k > 64` or `top_k <= 0` declines cleanly to full-vocab logits so softmax truncation never drifts.
inline bool bm64_sampling_top64_exact_eligible(const strata::kernels::SamplerParams& sp) noexcept {
    if (sp.logit_bias != nullptr) return false;
    const bool sampled = !sp.greedy && !strata::kernels::sampler_temperature_greedy(sp.temperature);
    if (!sampled) return true;
    return sp.top_k >= 1 && sp.top_k <= cuda::kTopk64MaxK;
}

/// Opt-in Zero-Sync In-Graph BM64 Top-64 Sampler (`STRATA_SPLIT_HEAD_BM64_GRAPH_SAMPLE=1`, default 0).
/// Zero `env.hpp` edits: fuses `split_head_topk64_sample_gpu` directly inside the Stage-3 CUDA Graph
/// using pre-staged `d_sample_params` (`skip_row=1` on greedy rows), eliminating post-graph H2D upload,
/// extra kernel launch, and blocking `cudaStreamSynchronize` in `Verifier::sample_rows`!
inline bool bm64_graph_sample_enabled_agx() noexcept {
    const char* v = std::getenv("STRATA_SPLIT_HEAD_BM64_GRAPH_SAMPLE");
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

inline constexpr cuda::Topk64SampleRowParams bm64_make_skip_sample_row_params() noexcept {
    cuda::Topk64SampleRowParams rp{};
    rp.greedy = 1u;
    rp.skip_row = 1u;
    return rp;
}

inline constexpr bool bm64_should_fuse_graph_sample(bool graph_sample_env,
                                                    bool use_flash,
                                                    bool has_sample_bufs) noexcept {
    return graph_sample_env && !use_flash && has_sample_bufs;
}

/// Grammar masking lifecycle phase for one verify-window row.
/// Bitmask pointers are activated STRICTLY when `phase == kPostThinkMask`; both
/// `kUnconstrained` and `kInThink` force a NULL device bitmask pointer (zero overhead).
enum class Bm64GrammarPhase : uint8_t {
    kUnconstrained = 0,
    kInThink = 1,
    kPostThinkMask = 2,
};

/// Zero-dependency POD multi-row per-slot grammar bitmask view for batched speculative verify
/// (`rows = [0,0,0,1,1,2]` where occurrence `occ = 0,1,2` of slot `s` carries its own mask row).
struct Bm64BatchSlotMaskView {
    const uint32_t* rows_ptr         = nullptr;  ///< Contiguous [num_rows, stride] bitmask slab
    int32_t         num_rows         = 0;        ///< 0 = unconstrained or inside <think>
    int64_t         words_per_row    = 0;        ///< Valid uint32_t words/row (<= vocab_words)
    int64_t         row_stride_words = 0;        ///< 0 -> defaults to words_per_row
};

/// Resolve per-verify-row bitmask pointers from either multi-row `slot_mask_views` (zero-copy MKN/MQB)
/// or legacy single-row `slot_tmasks`. Tracks per-slot occurrence count `slot_occ[s]++` and FAILS CLOSED
/// (returns false) whenever a masked slot has `occ >= num_rows` (preventing stale row-0 mask reuse on
/// speculative draft rows). Outputs `any_mask_out` and `max_copy_words_out`.
inline bool resolve_bm64_batch_row_masks(
    const int* rows, int S, int n_slots,
    const uint32_t* const* slot_tmasks, int64_t slot_tmask_words,
    const Bm64BatchSlotMaskView* slot_mask_views,
    const uint32_t** row_mask_ptrs_out, bool& any_mask_out, int64_t& max_copy_words_out) noexcept {
    any_mask_out = false;
    max_copy_words_out = 0;
    if (rows == nullptr || row_mask_ptrs_out == nullptr || S < 1 || n_slots < 1) return false;
    int occ_stack[64]{};
    std::vector<int> occ_heap;
    int* occ_ptr = occ_stack;
    if (n_slots > 64) {
        occ_heap.assign(static_cast<size_t>(n_slots), 0);
        occ_ptr = occ_heap.data();
    }
    for (int t = 0; t < S; ++t) {
        row_mask_ptrs_out[t] = nullptr;
        const int s = rows[t];
        if (s < 0 || s >= n_slots) return false;
        const int occ = occ_ptr[s]++;
        if (slot_mask_views != nullptr && slot_mask_views[s].rows_ptr != nullptr && slot_mask_views[s].num_rows > 0) {
            const auto& v = slot_mask_views[s];
            if (v.words_per_row <= 0 || occ >= v.num_rows) return false;
            const int64_t stride = (v.row_stride_words > 0) ? v.row_stride_words : v.words_per_row;
            if (stride < v.words_per_row) return false;
            row_mask_ptrs_out[t] = v.rows_ptr + static_cast<int64_t>(occ) * stride;
            any_mask_out = true;
            if (v.words_per_row > max_copy_words_out) max_copy_words_out = v.words_per_row;
        } else if (slot_tmasks != nullptr && slot_tmask_words > 0 && slot_tmasks[s] != nullptr) {
            // Legacy single-row slot_tmasks[s] covers only occurrence 0; fail closed on multi-row masked slot.
            if (occ >= 1) return false;
            row_mask_ptrs_out[t] = slot_tmasks[s];
            any_mask_out = true;
            if (slot_tmask_words > max_copy_words_out) max_copy_words_out = slot_tmask_words;
        }
    }
    return true;
}

/// Lossless packing status for one row's sparse penalty table.
enum class Bm64PenaltyPackStatus : uint8_t {
    kNoOp = 0,      // Exact no-op fast path (repeat==1.0 && freq==0.0 && present==0.0, or empty tail)
    kActive = 1,    // Losslessly packed into Topk64PenaltyRow (1..kTopk64MaxPenEntries unique tokens)
    kOverflow = 2,  // Exceeds sparse capacity or invalid non-finite/non-positive repeat -> fail-closed fallback
};

struct Bm64PenaltyParams {
    int   penalty_last_n = 0;
    float penalty_repeat = 1.0f;
    float penalty_freq = 0.0f;
    float penalty_present = 0.0f;
};

inline bool bm64_penalty_is_noop(const Bm64PenaltyParams& p) noexcept {
    return p.penalty_last_n <= 0 ||
           (p.penalty_repeat == 1.0f && p.penalty_freq == 0.0f && p.penalty_present == 0.0f);
}

inline bool bm64_penalty_is_noop(int penalty_last_n, float penalty_repeat,
                                 float penalty_freq, float penalty_present) noexcept {
    return penalty_last_n <= 0 ||
           (penalty_repeat == 1.0f && penalty_freq == 0.0f && penalty_present == 0.0f);
}

inline uint32_t bm64_f32_to_u32(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

inline float bm64_u32_to_f32(uint32_t u) noexcept {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline float bm64_neg_inf() noexcept {
    return bm64_u32_to_f32(0xff800000u);
}

inline bool bm64_is_nonfinite_raw(float v) noexcept {
    return (bm64_f32_to_u32(v) & 0x7f800000u) == 0x7f800000u;
}

inline bool bm64_is_dropped_logit(float v) noexcept {
    const uint32_t u = bm64_f32_to_u32(v);
    return ((u & 0x7fffffffu) > 0x7f800000u) || (u == 0xff800000u);
}

inline bool bm64_bitmask_allows(const uint32_t* words, uint32_t n_words, int32_t tok_id) noexcept {
    if (words == nullptr) return true;
    if (tok_id < 0) return false;
    const uint32_t w = static_cast<uint32_t>(tok_id) >> 5;
    if (w >= n_words) return false;
    return ((words[w] >> (static_cast<uint32_t>(tok_id) & 31u)) & 1u) != 0u;
}

inline int bm64_bitmask_count_allowed(const uint32_t* words, uint32_t n_words, int n_vocab) noexcept {
    if (n_vocab <= 0) return 0;
    if (words == nullptr) return n_vocab;
    int count = 0;
    const int full_words = std::min<int>(n_vocab >> 5, static_cast<int>(n_words));
    for (int w = 0; w < full_words; ++w) {
        uint32_t x = words[w];
        while (x != 0u) {
            x &= (x - 1u);
            ++count;
        }
    }
    const int tail_start = full_words << 5;
    for (int v = tail_start; v < n_vocab; ++v) {
        if (bm64_bitmask_allows(words, n_words, v)) ++count;
    }
    return count;
}

/// Exact transcription of `sampler.cu:apply_penalties` & `split_head_bm64_agx.cu:topk64_apply_penalties`,
/// preserving the exact `repeat_penalty == 1.0f` no-op fast path (no divide/multiply when 1.0f)
/// and FMA contraction of `(float)count * freq + present` matching `nvcc` `--fmad=true` on `sampler.cu`.
inline float bm64_apply_penalties_exact(float logit, int count,
                                        float penalty_repeat, float penalty_freq,
                                        float penalty_present) noexcept {
    if (count <= 0) return logit;
    if (penalty_repeat != 1.0f) {
        if (logit <= 0.0f) logit *= penalty_repeat;
        else               logit /= penalty_repeat;
    }
    const float pen_delta = std::fma(static_cast<float>(count), penalty_freq, penalty_present);
    logit -= pen_delta;
    return logit;
}

/// Lossless packer for one verify row's tail history into `cuda::Topk64PenaltyRow`.
/// Distinguishes `kNoOp` (exact fast path), `kActive` (losslessly packed), and `kOverflow` (fail-closed).
inline Bm64PenaltyPackStatus pack_bm64_penalty_row_exact(
    const int32_t* history, int history_len,
    int penalty_last_n, float penalty_repeat, float penalty_freq, float penalty_present,
    int full_n_vocab, cuda::Topk64PenaltyRow& out) noexcept {
    out.n_entries = 0;
    out.penalty_repeat = penalty_repeat;
    out.penalty_freq = penalty_freq;
    out.penalty_present = penalty_present;

    if (bm64_penalty_is_noop(penalty_last_n, penalty_repeat, penalty_freq, penalty_present)) {
        return Bm64PenaltyPackStatus::kNoOp;
    }
    if (!std::isfinite(penalty_repeat) || !(penalty_repeat > 0.0f) ||
        !std::isfinite(penalty_freq) || !std::isfinite(penalty_present)) {
        return Bm64PenaltyPackStatus::kOverflow;
    }
    if (history == nullptr || history_len <= 0) {
        return Bm64PenaltyPackStatus::kNoOp;
    }

    const int hlen = penalty_last_n < history_len ? penalty_last_n : history_len;
    const int32_t* hrow = history + (history_len - hlen);
    int n = 0;
    for (int i = 0; i < hlen; ++i) {
        const int32_t v = hrow[i];
        if (v < 0 || (full_n_vocab > 0 && v >= full_n_vocab)) continue;
        int found = -1;
        for (int e = 0; e < n; ++e) {
            if (out.tok_id[e] == v) {
                found = e;
                break;
            }
        }
        if (found >= 0) {
            if (out.count[found] == 0xFFFFu) {
                out.n_entries = 0;
                return Bm64PenaltyPackStatus::kOverflow;
            }
            out.count[found] = static_cast<uint16_t>(out.count[found] + 1u);
        } else if (n < cuda::kTopk64MaxPenEntries) {
            out.tok_id[n] = v;
            out.count[n] = 1u;
            ++n;
        } else {
            out.n_entries = 0;
            return Bm64PenaltyPackStatus::kOverflow;
        }
    }
    out.n_entries = n;
    return n > 0 ? Bm64PenaltyPackStatus::kActive : Bm64PenaltyPackStatus::kNoOp;
}

/// Build per-verify-row speculative penalty table (`T = 1..64`) matching `penalty_rows` /
/// `slot_penalty_rows` semantics: row `t` belonging to slot `s = row_slots ? row_slots[t] : 0`
/// sees `tails[s]` followed by all `window_tokens[u]` for `u <= t` in the same slot `s`.
/// Returns `true` iff every row packed cleanly (`kNoOp` or `kActive`), or `false` on overflow (fail-closed).
inline bool pack_bm64_verify_window_penalties(
    int T, const int* row_slots, const int32_t* window_tokens,
    int n_slots, const int32_t* const* tails, const int64_t* tail_lens,
    const Bm64PenaltyParams* slot_params, int full_n_vocab,
    cuda::Topk64PenaltyTable& table) noexcept {
    table.active_mask = 0ull;
    table._pad0 = 0ull;
    if (T < 1 || T > cuda::kTopk64MaxPenRows || n_slots < 1 || slot_params == nullptr) return false;

    int32_t stack_scratch[256];
    std::vector<int32_t> heap_scratch;
    for (int t = 0; t < T; ++t) {
        const int s = (row_slots != nullptr) ? row_slots[t] : 0;
        if (s < 0 || s >= n_slots) return false;
        const Bm64PenaltyParams& p = slot_params[s];
        table.rows[t].n_entries = 0;
        table.rows[t].penalty_repeat = p.penalty_repeat;
        table.rows[t].penalty_freq = p.penalty_freq;
        table.rows[t].penalty_present = p.penalty_present;

        if (bm64_penalty_is_noop(p)) continue;
        if (!std::isfinite(p.penalty_repeat) || !(p.penalty_repeat > 0.0f) ||
            !std::isfinite(p.penalty_freq) || !std::isfinite(p.penalty_present)) {
            table.active_mask = 0ull;
            return false;
        }

        const int32_t* tail = (tails != nullptr) ? tails[s] : nullptr;
        const int64_t n_tail = (tail != nullptr && tail_lens != nullptr && tail_lens[s] > 0) ? tail_lens[s] : 0;
        int64_t in_win = 0;
        if (window_tokens != nullptr) {
            for (int u = 0; u <= t; ++u) {
                const int su = (row_slots != nullptr) ? row_slots[u] : 0;
                if (su == s) ++in_win;
            }
        }
        const int64_t avail = n_tail + in_win;
        const int take = static_cast<int>(std::min<int64_t>(p.penalty_last_n, avail));
        if (take <= 0) continue;

        int32_t* scratch_ptr = stack_scratch;
        if (take > 256) {
            heap_scratch.resize(static_cast<size_t>(take));
            scratch_ptr = heap_scratch.data();
        }
        for (int j = 0; j < take; ++j) {
            const int64_t idx = avail - take + j;
            if (idx < n_tail) {
                scratch_ptr[j] = tail[idx];
            } else {
                const int64_t k_win = idx - n_tail;
                int64_t seen = 0;
                int32_t tok = -1;
                for (int u = 0; u <= t; ++u) {
                    const int su = (row_slots != nullptr) ? row_slots[u] : 0;
                    if (su == s) {
                        if (seen == k_win) { tok = window_tokens[u]; break; }
                        ++seen;
                    }
                }
                scratch_ptr[j] = tok;
            }
        }

        const Bm64PenaltyPackStatus st = pack_bm64_penalty_row_exact(
            scratch_ptr, take, p.penalty_last_n,
            p.penalty_repeat, p.penalty_freq, p.penalty_present,
            full_n_vocab, table.rows[t]);
        if (st == Bm64PenaltyPackStatus::kOverflow) {
            table.active_mask = 0ull;
            return false;
        }
        if (st == Bm64PenaltyPackStatus::kActive) {
            table.active_mask |= (1ull << t);
        }
    }
    return true;
}

/// Strictly post-</think> grammar bitmask row binding.
/// Guarantees NULL pointer and cleared active bit whenever `phase != kPostThinkMask`
/// (inside `<think>...</think>` or unconstrained -> zero overhead and zero corruption).
inline void pack_bm64_grammar_row_mask(cuda::Topk64GrammarMaskTable& table, int row,
                                       Bm64GrammarPhase phase, const uint32_t* bitmask_ptr,
                                       uint32_t mask_words) noexcept {
    if (row < 0 || row >= cuda::kTopk64MaxMaskRows) return;
    if (phase == Bm64GrammarPhase::kPostThinkMask && bitmask_ptr != nullptr && mask_words > 0u) {
        if (table.mask_words == 0u) {
            table.mask_words = mask_words;
        } else if (mask_words != table.mask_words) {
            table.row_bitmask[row] = nullptr;
            table.active_mask &= ~(1ull << row);
            return;
        }
        table.row_bitmask[row] = bitmask_ptr;
        table.active_mask |= (1ull << row);
    } else {
        table.row_bitmask[row] = nullptr;
        table.active_mask &= ~(1ull << row);
    }
}

// =================================================================================================
// Exact Host Top-64 Sampler Tail (Matches `sampler.cu` Philox / Gumbel / top_p / min_p / temp)
// =================================================================================================

struct Bm64SampleResult {
    int32_t token = 0;
    int     valid_count = 0;
    bool    all_masked = false;
};

namespace detail {

inline void philox4x32_round_host(uint32_t& c0, uint32_t& c1, uint32_t& c2, uint32_t& c3,
                                  uint32_t k0, uint32_t k1) noexcept {
    const uint64_t p0 = static_cast<uint64_t>(0x9E3779B9u) * static_cast<uint64_t>(c0);
    const uint64_t p1 = static_cast<uint64_t>(0xBB67AE85u) * static_cast<uint64_t>(c2);
    const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
    const uint32_t lo0 = static_cast<uint32_t>(p0);
    const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
    const uint32_t lo1 = static_cast<uint32_t>(p1);
    const uint32_t n0 = hi1 ^ c1 ^ k0;
    const uint32_t n1 = lo1;
    const uint32_t n2 = hi0 ^ c3 ^ k1;
    const uint32_t n3 = lo0;
    c0 = n0; c1 = n1; c2 = n2; c3 = n3;
}

inline float philox_uniform_host(uint64_t seed, uint64_t counter) noexcept {
    uint32_t c0 = static_cast<uint32_t>(counter);
    uint32_t c1 = static_cast<uint32_t>(counter >> 32);
    uint32_t c2 = static_cast<uint32_t>(seed);
    uint32_t c3 = static_cast<uint32_t>(seed >> 32);
    for (int i = 0; i < 10; ++i) {
        philox4x32_round_host(c0, c1, c2, c3, static_cast<uint32_t>(i), 0u);
    }
    return static_cast<float>(c0 >> 8) * (1.0f / 16777216.0f);
}

inline double gumbel_exp_host(uint64_t seed, uint64_t counter, uint32_t token) noexcept {
    uint64_t z = seed ^ (counter * 0x9E3779B97F4A7C15ull) ^ (static_cast<uint64_t>(token) * 0xD1B54A32D192ED03ull);
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    const double u = (static_cast<double>(z >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    return -std::log(u);
}

inline int sampled_k_host(int top_k, int n_vocab) noexcept {
    const int k = (top_k > 0 && top_k < cuda::kTopk64MaxK) ? top_k : cuda::kTopk64MaxK;
    return k > n_vocab ? n_vocab : k;
}

}  // namespace detail

/// Sample one token directly from the sorted, already-penalized, already-grammar-masked Top-64 list
/// produced by `split_head_bm64_agx.cu`.
/// - When `all_masked` or zero valid candidates exist (`ids[0] >= sentinel_id`): returns deterministic
///   `{token = fallback_token, valid_count = 0, all_masked = true}` with zero NaN/garbage.
/// - When `1 <= valid_count < sampled_k`: restricts sampling support strictly to `[0, valid_count)`
///   so inverse-CDF rounding can NEVER pick a masked-out token.
inline Bm64SampleResult bm64_sample_from_topk64_host(
    const int32_t* top_ids, const float* top_vals, int k_stride, int sentinel_id,
    int full_n_vocab, const strata::kernels::SamplerParams& p, uint64_t draw_counter,
    bool force_all_masked = false, int32_t fallback_token = 0) noexcept {
    Bm64SampleResult res{};
    res.token = fallback_token;
    if (force_all_masked || top_ids == nullptr || top_vals == nullptr || k_stride < 1 || full_n_vocab <= 0) {
        res.all_masked = true;
        return res;
    }
    int valid = 0;
    const int lim = std::min(k_stride, cuda::kTopk64MaxK);
    for (int i = 0; i < lim; ++i) {
        if (top_ids[i] < 0 || top_ids[i] >= sentinel_id || bm64_is_dropped_logit(top_vals[i])) break;
        ++valid;
    }
    res.valid_count = valid;
    if (valid == 0) {
        res.all_masked = true;
        return res;
    }
    if (p.greedy || strata::kernels::sampler_temperature_greedy(p.temperature)) {
        res.token = top_ids[0];
        return res;
    }

    const int k_req = detail::sampled_k_host(p.top_k, full_n_vocab);
    const int k = std::min(k_req, valid);
    int n_keep = k;
    const float mx = top_vals[0];

    if (p.top_p < 1.0f && k > 1) {
        double ex[cuda::kTopk64MaxK];
        double sum = 0.0;
        for (int i = 0; i < k; ++i) {
            ex[i] = std::exp(static_cast<double>(top_vals[i]) - static_cast<double>(mx));
            sum += ex[i];
        }
        int cut = k;
        if (sum > 0.0) {
            double cum = 0.0;
            for (int i = 0; i < k; ++i) {
                cum += ex[i] / sum;
                if (cum >= static_cast<double>(p.top_p)) {
                    cut = i + 1;
                    break;
                }
            }
        }
        const int min_keep = std::max(1, p.min_keep);
        if (cut < min_keep) cut = std::min(min_keep, k);
        n_keep = cut;
    }

    if (p.min_p > 0.0f && n_keep > 1) {
        const float thresh = top_vals[0] + std::log(p.min_p);
        for (int i = 0; i < n_keep; ++i) {
            if (top_vals[i] < thresh) {
                n_keep = std::max(1, i);
                break;
            }
        }
    }

    const float inv_t = 1.0f / p.temperature;
    auto scaled = [&](int i) noexcept { return top_vals[i] * inv_t; };
    float smx = scaled(0);
    for (int i = 1; i < n_keep; ++i) smx = std::max(smx, scaled(i));
    double ex[cuda::kTopk64MaxK];
    double sum = 0.0;
    for (int i = 0; i < n_keep; ++i) {
        ex[i] = std::exp(static_cast<double>(scaled(i)) - static_cast<double>(smx));
        sum += ex[i];
    }
    int32_t pick = top_ids[n_keep - 1];
    if (!(sum > 0.0) || !std::isfinite(sum)) {
        res.token = top_ids[0];
        return res;
    }
    if (p.gumbel) {
        double best = -1.0;
        for (int i = 0; i < n_keep; ++i) {
            const double r = (ex[i] / sum) / detail::gumbel_exp_host(p.seed, draw_counter, static_cast<uint32_t>(top_ids[i]));
            if (r > best) {
                best = r;
                pick = top_ids[i];
            }
        }
    } else {
        const float u = detail::philox_uniform_host(p.seed, draw_counter);
        double cum = 0.0;
        for (int i = 0; i < n_keep; ++i) {
            cum += ex[i] / sum;
            if (static_cast<double>(u) < cum) {
                pick = top_ids[i];
                break;
            }
        }
    }
    res.token = pick;
    return res;
}

// =================================================================================================
// Bit-Exact CPU Reference Mirror of `split_head_bm64_agx.cu` + Independent Full-Vocab Oracle
// =================================================================================================

namespace bm64_ref {

struct CandPair {
    int32_t id = INT_MAX;
    float   val = -std::numeric_limits<float>::infinity();
};

inline bool topk64_better(float av, int32_t ai, float bv, int32_t bi) noexcept {
    return (av > bv) || ((av == bv) && (ai < bi));
}

struct PipelineResult {
    std::vector<int32_t>  out_ids;         // [T * k_stride]
    std::vector<float>    out_vals;        // [T * k_stride]
    std::vector<int32_t>  argmax;          // [T]
    std::vector<uint32_t> all_masked;      // [T] (1u iff 0 finite grammar-valid candidates)
    std::vector<uint32_t> nonfinite_row;   // [T] (1u iff any raw logit in vocab was NaN/+Inf/-Inf)
};

/// Exact CPU execution of the `split_head_bm64_agx.cu` algorithm:
///   - Two vocab halves `[0, split_rows0)` and `[split_rows0, split_rows0 + split_rows1)`
///   - Chunks of `HT <= 16` (`T = 1..64`)
///   - Per-CTA `512`-row sub-blocks (`8 x BM=64` tiles) with `512`-bit SMEM penalty bitmap
///   - Raw non-finite detection FIRST -> post-</think> grammar bitmask -> per-row penalties
///   - Exact Warp Bitonic Top-64 tail-skip + merge -> 8-way submerge -> 2-half merge_final
inline PipelineResult run_bm64_split_head_cpu(
    const float* raw_logits, int T, int split_rows0, int split_rows1, int k_stride,
    const cuda::Topk64PenaltyTable* pen_table,
    const cuda::Topk64GrammarMaskTable* grammar_table) {
    const int full_v = split_rows0 + split_rows1;
    const int sentinel_id = full_v;
    PipelineResult res{};
    res.out_ids.assign(static_cast<size_t>(T) * static_cast<size_t>(k_stride), sentinel_id);
    res.out_vals.assign(static_cast<size_t>(T) * static_cast<size_t>(k_stride), bm64_neg_inf());
    res.argmax.assign(static_cast<size_t>(T), 0);
    res.all_masked.assign(static_cast<size_t>(T), 0u);
    res.nonfinite_row.assign(static_cast<size_t>(T), 0u);

    auto run_half = [&](int h0, int HT, int half_rows, int vocab_offset,
                        std::vector<CandPair>& cand_half, std::vector<uint32_t>& nf_half) {
        const int nb_half = (half_rows + cuda::kTopk64BlockSpan - 1) / cuda::kTopk64BlockSpan;
        std::vector<CandPair> sub_cand(
            static_cast<size_t>(HT) * static_cast<size_t>(nb_half) *
            static_cast<size_t>(kBm64SubParts) * static_cast<size_t>(k_stride),
            CandPair{sentinel_id, bm64_neg_inf()});
        cand_half.assign(
            static_cast<size_t>(HT) * static_cast<size_t>(nb_half) * static_cast<size_t>(k_stride),
            CandPair{sentinel_id, bm64_neg_inf()});
        nf_half.assign(static_cast<size_t>(HT) * static_cast<size_t>(cuda::kTopk64NonfiniteBlocks), 0u);

        for (int blk = 0; blk < nb_half; ++blk) {
            for (int sub_p = 0; sub_p < kBm64SubParts; ++sub_p) {
                const int sub_start = blk * cuda::kTopk64BlockSpan + sub_p * kBm64SubSpan;
                if (sub_start >= half_rows) continue;
                const int sub_start_global = vocab_offset + sub_start;

                // Mirror `topk64_load_pen_bitmap`: build per-row 512-bit SMEM membership bitmap for this sub-block.
                uint32_t pen_bits[cuda::kTopk64MaxT][16]{};
                uint32_t pen_hit_mask = 0u;
                if (pen_table != nullptr && pen_table->active_mask != 0ull) {
                    for (int t = 0; t < HT; ++t) {
                        const int ridx = h0 + t;
                        if (ridx < 0 || ridx >= cuda::kTopk64MaxPenRows ||
                            ((pen_table->active_mask >> ridx) & 1ull) == 0ull) {
                            continue;
                        }
                        const cuda::Topk64PenaltyRow& pr = pen_table->rows[ridx];
                        const int n = std::min(pr.n_entries, cuda::kTopk64MaxPenEntries);
                        bool hit = false;
                        for (int e = 0; e < n; ++e) {
                            const int tok = pr.tok_id[e];
                            if (tok >= sub_start_global && (tok - sub_start_global) < kBm64SubSpan) {
                                const int loc = tok - sub_start_global;
                                pen_bits[t][loc >> 5] |= (1u << (loc & 31));
                                hit = true;
                            }
                        }
                        if (hit) pen_hit_mask |= (1u << t);
                    }
                }

                for (int t = 0; t < HT; ++t) {
                    const int ridx = h0 + t;
                    const float* row_raw = raw_logits + static_cast<size_t>(ridx) * static_cast<size_t>(full_v) +
                                           static_cast<size_t>(vocab_offset);
                    const cuda::Topk64PenaltyRow* pen_r =
                        (pen_table != nullptr && ((pen_hit_mask >> t) & 1u)) ? &pen_table->rows[ridx] : nullptr;
                    const uint32_t* gm_row = nullptr;
                    uint32_t gm_words = 0u;
                    if (grammar_table != nullptr && ridx >= 0 && ridx < cuda::kTopk64MaxMaskRows &&
                        ((grammar_table->active_mask >> ridx) & 1ull) != 0ull) {
                        gm_row = grammar_table->row_bitmask[ridx];
                        gm_words = grammar_table->mask_words;
                    }

                    std::array<CandPair, cuda::kTopk64MaxK> s_topk{};
                    for (auto& c : s_topk) c = CandPair{sentinel_id, bm64_neg_inf()};
                    uint32_t nf_acc = 0u;

                    for (int mt = 0; mt < kBm64TilesPerSub; ++mt) {
                        const int m0 = sub_start + mt * kBm64TileM;
                        if (m0 >= half_rows) break;

                        std::array<CandPair, kBm64TileM> tile{};
                        for (int lane = 0; lane < 32; ++lane) {
                            const int rs[2] = {m0 + lane, m0 + lane + 32};
                            for (int p = 0; p < 2; ++p) {
                                const int r = rs[p];
                                const bool ok = r < half_rows;
                                float v = ok ? row_raw[r] : bm64_neg_inf();

                                // 1. Raw IEEE-754 non-finite check FIRST (before masking/penalties).
                                if (ok && bm64_is_nonfinite_raw(v)) nf_acc = 1u;

                                // 2. In-CTA post-</think> XGrammar bitmask check.
                                bool allow = ok;
                                if (gm_row != nullptr) {
                                    const uint32_t gid = static_cast<uint32_t>(vocab_offset + r);
                                    const uint32_t widx = gid >> 5;
                                    allow = allow && (widx < gm_words) &&
                                            (((gm_row[widx] >> (gid & 31u)) & 1u) != 0u);
                                    if (!allow) v = bm64_neg_inf();
                                }

                                // 3. In-CTA 512-bit penalty bitmap + sparse lookup (allowed tokens only).
                                if (pen_r != nullptr && allow) {
                                    const uint32_t bw = pen_bits[t][mt * 2 + p];
                                    if ((bw >> lane) & 1u) {
                                        const int gid = vocab_offset + r;
                                        int cnt = 0;
                                        const int n_pen = std::min(pen_r->n_entries, cuda::kTopk64MaxPenEntries);
                                        for (int e = 0; e < n_pen; ++e) {
                                            if (pen_r->tok_id[e] == gid) {
                                                cnt = static_cast<int>(pen_r->count[e]);
                                                break;
                                            }
                                        }
                                        v = bm64_apply_penalties_exact(v, cnt, pen_r->penalty_repeat,
                                                                       pen_r->penalty_freq, pen_r->penalty_present);
                                    }
                                }

                                // 4. Drop masked / NaN / -Inf to (sentinel_id, -inf).
                                const bool drop = !allow || bm64_is_dropped_logit(v);
                                tile[static_cast<size_t>(p * 32 + lane)] =
                                    drop ? CandPair{sentinel_id, bm64_neg_inf()}
                                         : CandPair{vocab_offset + r, v};
                            }
                        }

                        if (mt == 0) {
                            std::sort(tile.begin(), tile.end(), [](const CandPair& a, const CandPair& b) {
                                return topk64_better(a.val, a.id, b.val, b.id);
                            });
                            s_topk = tile;
                        } else {
                            const CandPair tail = s_topk[63];
                            bool any_beat = false;
                            for (const auto& c : tile) {
                                if (topk64_better(c.val, c.id, tail.val, tail.id)) {
                                    any_beat = true;
                                    break;
                                }
                            }
                            if (!any_beat) continue;

                            // Exact bitonic-merge equivalent: sort tile ascending, elementwise max with s_topk, sort descending.
                            std::sort(tile.begin(), tile.end(), [](const CandPair& a, const CandPair& b) {
                                return topk64_better(b.val, b.id, a.val, a.id);
                            });
                            for (int i = 0; i < 64; ++i) {
                                if (topk64_better(tile[static_cast<size_t>(i)].val, tile[static_cast<size_t>(i)].id,
                                                  s_topk[static_cast<size_t>(i)].val, s_topk[static_cast<size_t>(i)].id)) {
                                    s_topk[static_cast<size_t>(i)] = tile[static_cast<size_t>(i)];
                                }
                            }
                            std::sort(s_topk.begin(), s_topk.end(), [](const CandPair& a, const CandPair& b) {
                                return topk64_better(a.val, a.id, b.val, b.id);
                            });
                        }
                    }

                    const size_t dst_off =
                        (static_cast<size_t>(t * nb_half + blk) * static_cast<size_t>(kBm64SubParts) +
                         static_cast<size_t>(sub_p)) * static_cast<size_t>(k_stride);
                    for (int r = 0; r < k_stride; ++r) {
                        sub_cand[dst_off + static_cast<size_t>(r)] = s_topk[static_cast<size_t>(r)];
                    }
                    if (nf_acc != 0u) {
                        nf_half[static_cast<size_t>(t) * static_cast<size_t>(cuda::kTopk64NonfiniteBlocks) +
                                static_cast<size_t>(blk & (cuda::kTopk64NonfiniteBlocks - 1))] = 1u;
                    }
                }
            }
        }

        // 8-way submerge per (blk, t)
        for (int t = 0; t < HT; ++t) {
            for (int blk = 0; blk < nb_half; ++blk) {
                const int blk_rows = std::min(cuda::kTopk64BlockSpan, half_rows - blk * cuda::kTopk64BlockSpan);
                const int n_sub = (blk_rows + kBm64SubSpan - 1) >> 9;
                const size_t base = static_cast<size_t>(t * nb_half + blk) *
                                    static_cast<size_t>(kBm64SubParts * k_stride);
                const size_t dst = static_cast<size_t>(t * nb_half + blk) * static_cast<size_t>(k_stride);
                int pos[kBm64SubParts]{};
                for (int r = 0; r < k_stride; ++r) {
                    CandPair best{sentinel_id, bm64_neg_inf()};
                    int best_s = -1;
                    for (int s = 0; s < n_sub; ++s) {
                        if (pos[s] >= k_stride) continue;
                        const CandPair c = sub_cand[base + static_cast<size_t>(s) * static_cast<size_t>(k_stride) +
                                                    static_cast<size_t>(pos[s])];
                        if (topk64_better(c.val, c.id, best.val, best.id)) {
                            best = c;
                            best_s = s;
                        }
                    }
                    cand_half[dst + static_cast<size_t>(r)] = best;
                    if (best.id < sentinel_id && best_s >= 0) ++pos[best_s];
                }
            }
        }
    };

    const int nb0 = (split_rows0 + cuda::kTopk64BlockSpan - 1) / cuda::kTopk64BlockSpan;
    const int nb1 = (split_rows1 + cuda::kTopk64BlockSpan - 1) / cuda::kTopk64BlockSpan;

    for (int h0 = 0; h0 < T; h0 += cuda::kTopk64MaxT) {
        const int HT = std::min(T - h0, cuda::kTopk64MaxT);
        std::vector<CandPair> cand0, cand1;
        std::vector<uint32_t> nf0, nf1;
        run_half(h0, HT, split_rows0, 0, cand0, nf0);
        if (split_rows1 > 0) run_half(h0, HT, split_rows1, split_rows0, cand1, nf1);

        // Final 2-half merge per row
        for (int t = 0; t < HT; ++t) {
            const int ridx = h0 + t;
            uint32_t nf_row = 0u;
            for (int b = 0; b < cuda::kTopk64NonfiniteBlocks; ++b) {
                const size_t idx = static_cast<size_t>(t) * static_cast<size_t>(cuda::kTopk64NonfiniteBlocks) +
                                   static_cast<size_t>(b);
                if (nf0[idx] != 0u || (!nf1.empty() && nf1[idx] != 0u)) {
                    nf_row = 1u;
                    break;
                }
            }
            res.nonfinite_row[static_cast<size_t>(ridx)] = nf_row;

            const int n_tot = nb0 + (split_rows1 > 0 ? nb1 : 0);
            std::vector<int> pos(static_cast<size_t>(n_tot), 0);
            auto read_elem = [&](int l, int p) -> CandPair {
                if (l < nb0) {
                    return cand0[static_cast<size_t>(t * nb0 + l) * static_cast<size_t>(k_stride) + static_cast<size_t>(p)];
                }
                return cand1[static_cast<size_t>(t * nb1 + (l - nb0)) * static_cast<size_t>(k_stride) + static_cast<size_t>(p)];
            };

            for (int r = 0; r < k_stride; ++r) {
                CandPair best{sentinel_id, bm64_neg_inf()};
                int best_l = -1;
                for (int l = 0; l < n_tot; ++l) {
                    if (pos[static_cast<size_t>(l)] >= k_stride) continue;
                    const CandPair c = read_elem(l, pos[static_cast<size_t>(l)]);
                    if (topk64_better(c.val, c.id, best.val, best.id)) {
                        best = c;
                        best_l = l;
                    }
                }
                res.out_ids[static_cast<size_t>(ridx) * static_cast<size_t>(k_stride) + static_cast<size_t>(r)] = best.id;
                res.out_vals[static_cast<size_t>(ridx) * static_cast<size_t>(k_stride) + static_cast<size_t>(r)] = best.val;
                if (best.id < sentinel_id && best_l >= 0) ++pos[static_cast<size_t>(best_l)];
            }
            const int32_t top0 = res.out_ids[static_cast<size_t>(ridx) * static_cast<size_t>(k_stride)];
            const bool all_m = (top0 >= sentinel_id);
            res.all_masked[static_cast<size_t>(ridx)] = all_m ? 1u : 0u;
            res.argmax[static_cast<size_t>(ridx)] = all_m ? 0 : top0;
        }
    }
    return res;
}

/// Independent naive full-vocab DRAM-materialization oracle: materializes the full `[T, full_v]`
/// FP32 matrix, checks raw non-finites, applies grammar bitmask (`-INFINITY`), applies exact
/// `sampler.cu` per-row penalties from raw per-row histories, and selects exact Top-K.
inline PipelineResult run_naive_full_vocab_oracle_cpu(
    const float* raw_logits, int T, int full_v, int k_stride,
    const std::vector<std::vector<int32_t>>& row_histories,
    const std::vector<Bm64PenaltyParams>& row_pen_params,
    const std::vector<Bm64GrammarPhase>& row_phases,
    const std::vector<const uint32_t*>& row_bitmasks,
    uint32_t mask_words) {
    const int sentinel_id = full_v;
    PipelineResult res{};
    res.out_ids.assign(static_cast<size_t>(T) * static_cast<size_t>(k_stride), sentinel_id);
    res.out_vals.assign(static_cast<size_t>(T) * static_cast<size_t>(k_stride), bm64_neg_inf());
    res.argmax.assign(static_cast<size_t>(T), 0);
    res.all_masked.assign(static_cast<size_t>(T), 0u);
    res.nonfinite_row.assign(static_cast<size_t>(T), 0u);

    std::vector<CandPair> row_cands(static_cast<size_t>(full_v));
    for (int t = 0; t < T; ++t) {
        const float* src = raw_logits + static_cast<size_t>(t) * static_cast<size_t>(full_v);
        const Bm64PenaltyParams pp = (t < static_cast<int>(row_pen_params.size())) ? row_pen_params[static_cast<size_t>(t)] : Bm64PenaltyParams{};
        const Bm64GrammarPhase ph = (t < static_cast<int>(row_phases.size())) ? row_phases[static_cast<size_t>(t)] : Bm64GrammarPhase::kUnconstrained;
        const uint32_t* gm = (ph == Bm64GrammarPhase::kPostThinkMask && t < static_cast<int>(row_bitmasks.size()))
                                 ? row_bitmasks[static_cast<size_t>(t)]
                                 : nullptr;

        // Build exact count table from the last `penalty_last_n` entries of `row_histories[t]`.
        std::vector<int> counts;
        const bool pen_on = !bm64_penalty_is_noop(pp) && t < static_cast<int>(row_histories.size()) &&
                            !row_histories[static_cast<size_t>(t)].empty();
        if (pen_on) {
            counts.assign(static_cast<size_t>(full_v), 0);
            const auto& h = row_histories[static_cast<size_t>(t)];
            const int take = std::min<int>(pp.penalty_last_n, static_cast<int>(h.size()));
            for (int i = static_cast<int>(h.size()) - take; i < static_cast<int>(h.size()); ++i) {
                const int32_t tok = h[static_cast<size_t>(i)];
                if (tok >= 0 && tok < full_v) ++counts[static_cast<size_t>(tok)];
            }
        }

        uint32_t nf = 0u;
        for (int v = 0; v < full_v; ++v) {
            float lg = src[v];
            if (bm64_is_nonfinite_raw(lg)) nf = 1u;
            const bool allow = (gm == nullptr) || bm64_bitmask_allows(gm, mask_words, v);
            if (!allow) {
                row_cands[static_cast<size_t>(v)] = CandPair{sentinel_id, bm64_neg_inf()};
                continue;
            }
            if (pen_on && counts[static_cast<size_t>(v)] > 0) {
                lg = bm64_apply_penalties_exact(lg, counts[static_cast<size_t>(v)],
                                                pp.penalty_repeat, pp.penalty_freq, pp.penalty_present);
            }
            if (bm64_is_dropped_logit(lg)) {
                row_cands[static_cast<size_t>(v)] = CandPair{sentinel_id, bm64_neg_inf()};
            } else {
                row_cands[static_cast<size_t>(v)] = CandPair{v, lg};
            }
        }
        res.nonfinite_row[static_cast<size_t>(t)] = nf;

        const int k = std::min(k_stride, full_v);
        std::partial_sort(row_cands.begin(), row_cands.begin() + k, row_cands.end(),
                          [](const CandPair& a, const CandPair& b) {
                              return topk64_better(a.val, a.id, b.val, b.id);
                          });
        for (int r = 0; r < k; ++r) {
            res.out_ids[static_cast<size_t>(t) * static_cast<size_t>(k_stride) + static_cast<size_t>(r)] =
                row_cands[static_cast<size_t>(r)].id;
            res.out_vals[static_cast<size_t>(t) * static_cast<size_t>(k_stride) + static_cast<size_t>(r)] =
                row_cands[static_cast<size_t>(r)].val;
        }
        const int32_t top0 = res.out_ids[static_cast<size_t>(t) * static_cast<size_t>(k_stride)];
        const bool all_m = (top0 >= sentinel_id);
        res.all_masked[static_cast<size_t>(t)] = all_m ? 1u : 0u;
        res.argmax[static_cast<size_t>(t)] = all_m ? 0 : top0;
    }
    return res;
}

}  // namespace bm64_ref
}  // namespace strata::agx
