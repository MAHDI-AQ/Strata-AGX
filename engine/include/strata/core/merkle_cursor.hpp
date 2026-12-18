#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__AVX2__)
#include <immintrin.h>
#endif
#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace strata::core {

namespace merkle_detail {

inline unsigned ctz32(uint32_t mask) noexcept {
#if defined(_MSC_VER)
    unsigned long idx = 0;
    _BitScanForward(&idx, mask);
    return static_cast<unsigned>(idx);
#else
    return static_cast<unsigned>(__builtin_ctz(mask));
#endif
}

inline size_t mismatch_i32_scalar(const int32_t* a, const int32_t* b, size_t n) noexcept {
    for (size_t i = 0; i < n; ++i) {
        if (a[i] != b[i]) return i;
    }
    return n;
}

inline size_t mismatch_i32_i64_scalar(const int32_t* a, const int64_t* b, size_t n) noexcept {
    for (size_t i = 0; i < n; ++i) {
        if (static_cast<int64_t>(a[i]) != b[i]) return i;
    }
    return n;
}

#if defined(__AVX2__) || (defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDACC__))
#if !defined(__AVX2__)
__attribute__((target("avx2")))
#endif
inline size_t mismatch_i32_avx2(const int32_t* a, const int32_t* b, size_t n) noexcept {
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
        const __m256i c0 = _mm256_cmpeq_epi32(a0, b0);

        const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 8));
        const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i + 8));
        const __m256i c1 = _mm256_cmpeq_epi32(a1, b1);

        const __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 16));
        const __m256i b2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i + 16));
        const __m256i c2 = _mm256_cmpeq_epi32(a2, b2);

        const __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 24));
        const __m256i b3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i + 24));
        const __m256i c3 = _mm256_cmpeq_epi32(a3, b3);

        const __m256i all = _mm256_and_si256(_mm256_and_si256(c0, c1), _mm256_and_si256(c2, c3));
        if (_mm256_movemask_epi8(all) != -1) {
            const uint32_t m0 = static_cast<uint32_t>(~_mm256_movemask_epi8(c0));
            if (m0 != 0) return i + (static_cast<unsigned>(__builtin_ctz(m0)) >> 2);
            const uint32_t m1 = static_cast<uint32_t>(~_mm256_movemask_epi8(c1));
            if (m1 != 0) return i + 8 + (static_cast<unsigned>(__builtin_ctz(m1)) >> 2);
            const uint32_t m2 = static_cast<uint32_t>(~_mm256_movemask_epi8(c2));
            if (m2 != 0) return i + 16 + (static_cast<unsigned>(__builtin_ctz(m2)) >> 2);
            const uint32_t m3 = static_cast<uint32_t>(~_mm256_movemask_epi8(c3));
            return i + 24 + (static_cast<unsigned>(__builtin_ctz(m3)) >> 2);
        }
    }
    for (; i + 8 <= n; i += 8) {
        const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        const __m256i bv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
        const uint32_t diff = static_cast<uint32_t>(~_mm256_movemask_epi8(_mm256_cmpeq_epi32(av, bv)));
        if (diff != 0) return i + (static_cast<unsigned>(__builtin_ctz(diff)) >> 2);
    }
    for (; i < n; ++i) {
        if (a[i] != b[i]) return i;
    }
    return n;
}

#if !defined(__AVX2__)
__attribute__((target("avx2")))
#endif
inline size_t mismatch_i32_i64_avx2(const int32_t* a, const int64_t* b, size_t n) noexcept {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m128i a_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i));
        const __m128i a_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i + 4));
        const __m256i a64_0 = _mm256_cvtepi32_epi64(a_lo);
        const __m256i a64_1 = _mm256_cvtepi32_epi64(a_hi);
        const __m256i b64_0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
        const __m256i b64_1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i + 4));
        const __m256i c0 = _mm256_cmpeq_epi64(a64_0, b64_0);
        const __m256i c1 = _mm256_cmpeq_epi64(a64_1, b64_1);
        const __m256i both = _mm256_and_si256(c0, c1);
        if (_mm256_movemask_epi8(both) != -1) {
            const uint32_t m0 = static_cast<uint32_t>(~_mm256_movemask_epi8(c0));
            if (m0 != 0) return i + (static_cast<unsigned>(__builtin_ctz(m0)) >> 3);
            const uint32_t m1 = static_cast<uint32_t>(~_mm256_movemask_epi8(c1));
            return i + 4 + (static_cast<unsigned>(__builtin_ctz(m1)) >> 3);
        }
    }
    for (; i < n; ++i) {
        if (static_cast<int64_t>(a[i]) != b[i]) return i;
    }
    return n;
}
#endif

inline bool runtime_avx2_available() noexcept {
#if defined(__AVX2__)
    return true;
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDACC__)
    static const bool ok = [] {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2") != 0;
    }();
    return ok;
#else
    return false;
#endif
}

}  // namespace merkle_detail

/// Exact longest-common-prefix (first mismatch index) between two int32 token arrays.
/// Dispatches to 4x-unrolled 256-bit AVX2 SIMD (~25-33 us for 512K tokens = 2 MiB) when
/// AVX2 is available at compile time or runtime (x86_64 GCC/Clang), with portable scalar
/// fallback for non-AVX2 / Windows / ARM64 CI. Zero hash-collision risk.
inline size_t merkle_cursor_mismatch_i32(const int32_t* a, const int32_t* b, size_t n) noexcept {
    if (a == nullptr || b == nullptr || n == 0) return 0;
#if defined(__AVX2__)
    return merkle_detail::mismatch_i32_avx2(a, b, n);
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDACC__)
    if (merkle_detail::runtime_avx2_available()) {
        return merkle_detail::mismatch_i32_avx2(a, b, n);
    }
    return merkle_detail::mismatch_i32_scalar(a, b, n);
#else
    return merkle_detail::mismatch_i32_scalar(a, b, n);
#endif
}

/// Exact longest-common-prefix between an int32 cached token array and an int64 prompt token array.
inline size_t merkle_cursor_mismatch_i32_i64(const int32_t* a, const int64_t* b, size_t n) noexcept {
    if (a == nullptr || b == nullptr || n == 0) return 0;
#if defined(__AVX2__)
    return merkle_detail::mismatch_i32_i64_avx2(a, b, n);
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDACC__)
    if (merkle_detail::runtime_avx2_available()) {
        return merkle_detail::mismatch_i32_i64_avx2(a, b, n);
    }
    return merkle_detail::mismatch_i32_i64_scalar(a, b, n);
#else
    return merkle_detail::mismatch_i32_i64_scalar(a, b, n);
#endif
}

inline bool merkle_cursor_equal_i32(const int32_t* a, const int32_t* b, size_t n) noexcept {
    return merkle_cursor_mismatch_i32(a, b, n) == n;
}

inline bool merkle_cursor_equal_i32_i64(const int32_t* a, const int64_t* b, size_t n) noexcept {
    return merkle_cursor_mismatch_i32_i64(a, b, n) == n;
}

struct MerkleCursorMatch {
    size_t lcp_tokens = 0;       ///< Exact longest-common-prefix length in tokens
    size_t valid_k_chunks = 0;   ///< Number of complete matching chunks of size `chunk_tokens`
    size_t aligned_tokens = 0;   ///< valid_k_chunks * chunk_tokens
    bool exact_prefix = false;   ///< True iff every token up to min(cached_n, req_n) matched
};

/// Exact MerkleCursor: zero-collision AVX2/scalar prefix & fork detector for slot/cache/BADMIT matching.
class MerkleCursor {
public:
    explicit MerkleCursor(size_t chunk_tokens = 2048) noexcept
        : chunk_tokens_(chunk_tokens > 0 ? chunk_tokens : 2048) {}

    size_t chunk_tokens() const noexcept { return chunk_tokens_; }

    MerkleCursorMatch compare(const int32_t* cached, size_t cached_n,
                              const int32_t* req, size_t req_n) const noexcept {
        const size_t lim = std::min(cached_n, req_n);
        const size_t lcp = merkle_cursor_mismatch_i32(cached, req, lim);
        MerkleCursorMatch out;
        out.lcp_tokens = lcp;
        out.valid_k_chunks = lcp / chunk_tokens_;
        out.aligned_tokens = out.valid_k_chunks * chunk_tokens_;
        out.exact_prefix = (lcp == lim);
        return out;
    }

    MerkleCursorMatch compare(const int32_t* cached, size_t cached_n,
                              const int64_t* req, size_t req_n) const noexcept {
        const size_t lim = std::min(cached_n, req_n);
        const size_t lcp = merkle_cursor_mismatch_i32_i64(cached, req, lim);
        MerkleCursorMatch out;
        out.lcp_tokens = lcp;
        out.valid_k_chunks = lcp / chunk_tokens_;
        out.aligned_tokens = out.valid_k_chunks * chunk_tokens_;
        out.exact_prefix = (lcp == lim);
        return out;
    }

    /// Exact verification of a BADMIT turn_k rewind prefix against slot history or checkpoint tokens.
    static bool verify_badmit_turn_k(const int32_t* slot_ids, size_t slot_n,
                                     const int32_t* ckpt_ids, size_t ckpt_n,
                                     int64_t turn_k) noexcept {
        if (turn_k <= 0 || slot_ids == nullptr || ckpt_ids == nullptr) return false;
        const size_t tk = static_cast<size_t>(turn_k);
        if (tk > slot_n || ckpt_n != tk) return false;
        return merkle_cursor_equal_i32(slot_ids, ckpt_ids, tk);
    }

private:
    size_t chunk_tokens_;
};

/// Prompt-tail 2K floor strictly below `prompt_tokens` (0 if prompt_tokens <= chunk_tokens).
inline int64_t merkle_tail_2k_floor(int64_t prompt_tokens, int64_t chunk_tokens = 2048) noexcept {
    if (chunk_tokens <= 0 || prompt_tokens <= chunk_tokens) return 0;
    return ((prompt_tokens - 1) / chunk_tokens) * chunk_tokens;
}

/// Enhanced Tier-0 anchor predicate: captures BOTH sparse geometric interior heights
/// (16K..128K + reuse boundaries) AND the prompt-tail 2K floor for every non-ephemeral request.
inline bool should_capture_merkle_tier0_ag03(
    int64_t mdone,
    int64_t prompt_tokens,
    uint16_t hits,
    int64_t deepest_hit2_mdone,
    bool follower_due,
    bool is_ephemeral,
    int64_t chunk_tokens = 2048,
    int64_t cold_stride = 16384,
    int64_t cold_max_tokens = 131072) noexcept {
    if (chunk_tokens <= 0 || mdone < chunk_tokens || (mdone % chunk_tokens) != 0) return false;
    if (mdone >= prompt_tokens) return false;
    if (follower_due) return true;
    if (is_ephemeral) return false;
    const int64_t tail_floor = merkle_tail_2k_floor(prompt_tokens, chunk_tokens);
    if (tail_floor >= chunk_tokens && mdone == tail_floor) return true;
    if (hits >= 2 && (mdone == deepest_hit2_mdone || (mdone % cold_stride) == 0)) return true;
    if ((mdone % cold_stride) == 0 && mdone <= cold_max_tokens) return true;
    return false;
}

/// Pure-CPU planner: decide whether a near-tail turn_at cut (< max_tail_tokens before
/// target_end) can be fused into a single sp.run() call with in-stream async anchor capture at turn_at.
inline bool plan_pf_tail_fuse_cut(
    int64_t at,
    int64_t turn_at,
    int64_t target_end,
    int64_t max_tail_tokens = 2048,
    bool fused_bufs = false,
    int64_t stream_all_min = 0,
    int64_t tail_room = 0) noexcept {
    if (turn_at <= at || target_end <= turn_at) return false;
    const int64_t tail = target_end - turn_at;
    if (tail <= 0 || tail >= max_tail_tokens) return false;
    if (fused_bufs) {
        auto fused_ok = [&](int64_t t) noexcept -> bool {
            return t <= 0 || t >= stream_all_min || t <= tail_room;
        };
        if (!fused_ok(tail)) return false;
    }
    return true;
}

/// Depth-gated active-decode micro-chunk selector:
/// When `active_1k_kv_min > 0` and `cur_kv_pos < active_1k_kv_min` (and `!want_yield`), keep
/// 2048-token chunks even under active decode (1-tile MoE preemption keeps ITL < 25 ms), and step
/// down to `active_micro_cfg` (e.g. 1024) only once `cur_kv_pos >= active_1k_kv_min`.
inline int64_t resolve_depth_gated_active_micro_chunk(
    int64_t cur_kv_pos,
    int64_t n_rem,
    int64_t base_C,
    int64_t micro_cfg,
    int64_t active_micro_cfg,
    int active_decodes,
    bool want_yield,
    int64_t active_1k_kv_min) noexcept {
    if (base_C <= 0 || n_rem < 2048) return base_C;
    int64_t target = 0;
    const bool allow_1k = want_yield || (active_1k_kv_min <= 0) || (cur_kv_pos >= active_1k_kv_min);
    if ((active_decodes >= 4 || want_yield) && allow_1k) {
        target = active_micro_cfg >= 512
            ? active_micro_cfg
            : (micro_cfg >= 512 ? std::min<int64_t>(micro_cfg, 1024) : int64_t(1024));
    } else if (micro_cfg >= 512) {
        target = micro_cfg;
    } else if (active_micro_cfg >= 512) {
        target = std::min<int64_t>(base_C, int64_t(2048));
    }
    if (target < 512) return base_C;
    target = (target / 256) * 256;
    if (target < 512 || target >= base_C) return base_C;
    return std::min(base_C, target);
}

}  // namespace strata::core
