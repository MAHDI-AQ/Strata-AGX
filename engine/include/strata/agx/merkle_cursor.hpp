#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <string_view>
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
            if (m0 != 0) return i + (ctz32(m0) >> 2);
            const uint32_t m1 = static_cast<uint32_t>(~_mm256_movemask_epi8(c1));
            if (m1 != 0) return i + 8 + (ctz32(m1) >> 2);
            const uint32_t m2 = static_cast<uint32_t>(~_mm256_movemask_epi8(c2));
            if (m2 != 0) return i + 16 + (ctz32(m2) >> 2);
            const uint32_t m3 = static_cast<uint32_t>(~_mm256_movemask_epi8(c3));
            return i + 24 + (ctz32(m3) >> 2);
        }
    }
    for (; i + 8 <= n; i += 8) {
        const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        const __m256i bv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
        const uint32_t diff = static_cast<uint32_t>(~_mm256_movemask_epi8(_mm256_cmpeq_epi32(av, bv)));
        if (diff != 0) return i + (ctz32(diff) >> 2);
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
            if (m0 != 0) return i + (ctz32(m0) >> 3);
            const uint32_t m1 = static_cast<uint32_t>(~_mm256_movemask_epi8(c1));
            return i + 4 + (ctz32(m1) >> 3);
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

/// Fixed-capacity thread-safe MerklePrefixRing with strictly READ-ONLY `lookup()`.
/// Read-only resume invariant: on BGEND resumes, callers MUST invoke `lookup()` (const, zero mutations,
/// zero snapshot allocations). `observe()` is called strictly at completed commit boundaries.
class MerklePrefixRing {
public:
    struct Entry {
        uint64_t tag = 0;
        std::vector<int32_t> tokens;
    };

    struct LookupResult {
        bool hit = false;
        uint64_t tag = 0;
        MerkleCursorMatch match{};
    };

    explicit MerklePrefixRing(size_t capacity = 64, size_t chunk_tokens = 2048) noexcept
        : capacity_(capacity > 0 ? capacity : 1), cursor_(chunk_tokens) {}

    /// Record a completed commit prefix into the bounded ring (never call from BGEND resume!).
    void observe(const int32_t* tokens, size_t n, uint64_t tag) {
        if (tokens == nullptr || n == 0) return;
        std::lock_guard<std::mutex> lk(mu_);
        for (auto& e : entries_) {
            if (e.tag == tag && e.tokens.size() == n && merkle_cursor_equal_i32(e.tokens.data(), tokens, n)) {
                observe_count_.fetch_add(1, std::memory_order_relaxed);
                return;
            }
        }
        if (entries_.size() >= capacity_) entries_.pop_front();
        Entry e;
        e.tag = tag;
        e.tokens.assign(tokens, tokens + n);
        entries_.push_back(std::move(e));
        observe_count_.fetch_add(1, std::memory_order_relaxed);
    }

    /// Strictly READ-ONLY prefix lookup (safe for BGEND resumes: zero mutation, zero snapshots).
    LookupResult lookup(const int32_t* req_tokens, size_t req_n) const noexcept {
        lookup_count_.fetch_add(1, std::memory_order_relaxed);
        LookupResult best;
        if (req_tokens == nullptr || req_n == 0) return best;
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto& e : entries_) {
            const auto m = cursor_.compare(e.tokens.data(), e.tokens.size(), req_tokens, req_n);
            if (m.aligned_tokens > best.match.aligned_tokens ||
                (m.aligned_tokens == best.match.aligned_tokens && m.lcp_tokens > best.match.lcp_tokens)) {
                best.hit = (m.lcp_tokens > 0);
                best.tag = e.tag;
                best.match = m;
            }
        }
        return best;
    }

    /// Strictly READ-ONLY prefix lookup for int64 prompt buffers (zero allocations, zero mutation).
    LookupResult lookup_i64(const int64_t* req_tokens, size_t req_n) const noexcept {
        lookup_count_.fetch_add(1, std::memory_order_relaxed);
        LookupResult best;
        if (req_tokens == nullptr || req_n == 0) return best;
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto& e : entries_) {
            const auto m = cursor_.compare(e.tokens.data(), e.tokens.size(), req_tokens, req_n);
            if (m.aligned_tokens > best.match.aligned_tokens ||
                (m.aligned_tokens == best.match.aligned_tokens && m.lcp_tokens > best.match.lcp_tokens)) {
                best.hit = (m.lcp_tokens > 0);
                best.tag = e.tag;
                best.match = m;
            }
        }
        return best;
    }

    void clear() noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        entries_.clear();
    }

    void reset_counters_for_tests() noexcept {
        observe_count_.store(0, std::memory_order_relaxed);
        lookup_count_.store(0, std::memory_order_relaxed);
    }

    size_t size() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return entries_.size();
    }
    size_t capacity() const noexcept { return capacity_; }
    uint64_t observe_count() const noexcept { return observe_count_.load(std::memory_order_relaxed); }
    uint64_t lookup_count() const noexcept { return lookup_count_.load(std::memory_order_relaxed); }

private:
    size_t capacity_;
    MerkleCursor cursor_;
    mutable std::mutex mu_;
    std::deque<Entry> entries_;
    std::atomic<uint64_t> observe_count_{0};
    mutable std::atomic<uint64_t> lookup_count_{0};
};

/// Bounded byte-budget index for SharedKv Tier-0 prefix anchors (bounded host-RAM guard).
/// Wired into `conv_floor_evict_agx()` so host RAM floors always reclaim unpinned Tier-0 entries.
class SharedKvTier0Index {
public:
    static constexpr size_t kMaxRecentEvictedKeys = 64u;
    struct Entry {
        std::string key;
        size_t bytes = 0;
        uint64_t stamp = 0;
        bool pinned = false;
    };

    explicit SharedKvTier0Index(size_t max_bytes = (size_t(256) << 20)) noexcept
        : max_bytes_(max_bytes) {}

    void set_max_bytes(size_t max_bytes) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        max_bytes_ = max_bytes;
        evict_to_budget_locked(nullptr);
    }

    /// Insert or refresh a Tier-0 entry, evicting oldest unpinned entries if over `max_bytes_`.
    bool insert(const std::string& key, size_t bytes, bool pinned = false,
                const std::function<void(const std::string&, size_t)>& on_evict = {}) {
        if (key.empty() || bytes == 0) return false;
        std::vector<std::pair<std::string, size_t>> evicted;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (max_bytes_ > 0 && bytes > max_bytes_) return false;
            for (auto it = entries_.begin(); it != entries_.end(); ++it) {
                if (it->key == key) {
                    used_bytes_ -= it->bytes;
                    entries_.erase(it);
                    break;
                }
            }
            entries_.push_back(Entry{key, bytes, ++clock_, pinned});
            used_bytes_ += bytes;
            evict_to_budget_locked(&evicted);
        }
        if (on_evict) {
            for (const auto& kv : evicted) on_evict(kv.first, kv.second);
        }
        return true;
    }

    /// Evict oldest unpinned entries until at least `target_free_bytes` have been reclaimed.
    size_t evict_for_floor(size_t target_free_bytes,
                           const std::function<void(const std::string&, size_t)>& on_evict = {}) {
        std::vector<std::pair<std::string, size_t>> evicted;
        size_t freed = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            while (freed < target_free_bytes) {
                size_t best = entries_.size();
                for (size_t i = 0; i < entries_.size(); ++i) {
                    if (entries_[i].pinned) continue;
                    if (best == entries_.size() || entries_[i].stamp < entries_[best].stamp) best = i;
                }
                if (best == entries_.size()) break;
                freed += entries_[best].bytes;
                used_bytes_ -= entries_[best].bytes;
                evicted_bytes_ += entries_[best].bytes;
                ++evicted_count_;
                record_evicted_key_locked(entries_[best].key);
                evicted.emplace_back(std::move(entries_[best].key), entries_[best].bytes);
                entries_.erase(entries_.begin() + static_cast<std::ptrdiff_t>(best));
            }
        }
        if (on_evict) {
            for (const auto& kv : evicted) on_evict(kv.first, kv.second);
        }
        return freed;
    }

    void set_compat_key(std::string key) {
        std::lock_guard<std::mutex> lk(mu_);
        compat_key_ = std::move(key);
    }

    std::string compat_key() const {
        std::lock_guard<std::mutex> lk(mu_);
        return compat_key_;
    }

    /// Drain recently evicted Tier-0 keys for IPC cache status synchronization (`evicted_keys=`).
    std::vector<std::string> take_recent_evicted_keys() {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<std::string> out(recent_evicted_keys_.begin(), recent_evicted_keys_.end());
        recent_evicted_keys_.clear();
        return out;
    }

    /// Non-destructive peek at recently evicted keys (used by read-only health snapshots/tests).
    std::vector<std::string> peek_recent_evicted_keys() const {
        std::lock_guard<std::mutex> lk(mu_);
        return std::vector<std::string>(recent_evicted_keys_.begin(), recent_evicted_keys_.end());
    }

    /// Compact 256-byte (2,048-bit, k=4 SHA-256 probe) Bloom filter shared identically across C++ and Python.
    struct CacheDigestBloom256 {
        static constexpr size_t kBytes = 256u;
        static constexpr uint32_t kBits = 2048u;
        static constexpr uint32_t kProbes = 4u;
        std::array<uint8_t, kBytes> bits{};

        static std::array<uint8_t, 32> sha256_key(const uint8_t* data, size_t len) noexcept {
            static constexpr uint32_t kK[64] = {
                0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
                0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
                0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
                0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
                0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
                0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
                0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
                0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
            };
            uint32_t h[8] = {
                0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
            };
            auto rotr = [](uint32_t x, unsigned n) noexcept -> uint32_t { return (x >> n) | (x << (32u - n)); };
            auto compress = [&](const uint8_t blk[64]) noexcept {
                uint32_t w[64];
                for (int i = 0; i < 16; ++i) {
                    w[i] = (uint32_t(blk[i * 4]) << 24) | (uint32_t(blk[i * 4 + 1]) << 16) |
                           (uint32_t(blk[i * 4 + 2]) << 8) | uint32_t(blk[i * 4 + 3]);
                }
                for (int i = 16; i < 64; ++i) {
                    const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
                    const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
                    w[i] = w[i - 16] + s0 + w[i - 7] + s1;
                }
                uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
                for (int i = 0; i < 64; ++i) {
                    const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
                    const uint32_t ch = (e & f) ^ ((~e) & g);
                    const uint32_t temp1 = hh + S1 + ch + kK[i] + w[i];
                    const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
                    const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
                    const uint32_t temp2 = S0 + maj;
                    hh = g; g = f; f = e; e = d + temp1;
                    d = c; c = b; b = a; a = temp1 + temp2;
                }
                h[0] += a; h[1] += b; h[2] += c; h[3] += d;
                h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
            };
            size_t pos = 0;
            while (pos + 64 <= len) { compress(data + pos); pos += 64; }
            uint8_t tail[128]{};
            const size_t rem = len - pos;
            if (rem > 0) std::memcpy(tail, data + pos, rem);
            tail[rem] = 0x80u;
            const size_t pad_len = (rem < 56) ? 64u : 128u;
            const uint64_t bit_len = static_cast<uint64_t>(len) * 8ULL;
            for (int i = 0; i < 8; ++i) {
                tail[pad_len - 1u - static_cast<size_t>(i)] = static_cast<uint8_t>((bit_len >> (i * 8)) & 0xFFu);
            }
            compress(tail);
            if (pad_len == 128u) compress(tail + 64);
            std::array<uint8_t, 32> out{};
            for (int i = 0; i < 8; ++i) {
                out[static_cast<size_t>(i * 4 + 0)] = static_cast<uint8_t>((h[i] >> 24) & 0xFFu);
                out[static_cast<size_t>(i * 4 + 1)] = static_cast<uint8_t>((h[i] >> 16) & 0xFFu);
                out[static_cast<size_t>(i * 4 + 2)] = static_cast<uint8_t>((h[i] >> 8) & 0xFFu);
                out[static_cast<size_t>(i * 4 + 3)] = static_cast<uint8_t>(h[i] & 0xFFu);
            }
            return out;
        }

        void add(std::string_view key) noexcept {
            if (key.empty()) return;
            const auto d = sha256_key(reinterpret_cast<const uint8_t*>(key.data()), key.size());
            for (uint32_t i = 0; i < kProbes; ++i) {
                const uint32_t bit = (static_cast<uint32_t>(d[i * 2u]) |
                                      (static_cast<uint32_t>(d[i * 2u + 1u]) << 8)) & (kBits - 1u);
                bits[bit >> 3] = static_cast<uint8_t>(bits[bit >> 3] | (1u << (bit & 7u)));
            }
        }

        bool may_contain(std::string_view key) const noexcept {
            if (key.empty()) return false;
            const auto d = sha256_key(reinterpret_cast<const uint8_t*>(key.data()), key.size());
            for (uint32_t i = 0; i < kProbes; ++i) {
                const uint32_t bit = (static_cast<uint32_t>(d[i * 2u]) |
                                      (static_cast<uint32_t>(d[i * 2u + 1u]) << 8)) & (kBits - 1u);
                if ((bits[bit >> 3] & static_cast<uint8_t>(1u << (bit & 7u))) == 0u) return false;
            }
            return true;
        }

        void merge_or(const CacheDigestBloom256& other) noexcept {
            for (size_t i = 0; i < kBytes; ++i) bits[i] = static_cast<uint8_t>(bits[i] | other.bits[i]);
        }

        std::string to_hex() const {
            static constexpr char kHex[] = "0123456789abcdef";
            std::string out(kBytes * 2u, '0');
            for (size_t i = 0; i < kBytes; ++i) {
                out[i * 2u]     = kHex[(bits[i] >> 4) & 0x0Fu];
                out[i * 2u + 1] = kHex[bits[i] & 0x0Fu];
            }
            return out;
        }

        static bool from_hex(std::string_view hex, CacheDigestBloom256& out) noexcept {
            if (hex.size() != kBytes * 2u) return false;
            auto nib = [](char c) noexcept -> int {
                if (c >= '0' && c <= '9') return c - '0';
                if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
                if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
                return -1;
            };
            CacheDigestBloom256 tmp{};
            for (size_t i = 0; i < kBytes; ++i) {
                const int hi = nib(hex[i * 2u]);
                const int lo = nib(hex[i * 2u + 1u]);
                if (hi < 0 || lo < 0) return false;
                tmp.bits[i] = static_cast<uint8_t>((hi << 4) | lo);
            }
            out = tmp;
            return true;
        }
    };

    /// Deterministic content-addressed token-prefix key (`tok_<16-hex>`) for Bloom/eviction tracking.
    static std::string token_prefix_key_hex(const int32_t* ids, size_t n) {
        if (ids == nullptr || n == 0) return {};
        uint64_t h = UINT64_C(14695981039346656037) ^ static_cast<uint64_t>(n);
        auto mix = [&](uint64_t v) noexcept { h ^= v; h *= UINT64_C(1099511628211); };
        const size_t head = n < 64u ? n : 64u;
        for (size_t i = 0; i < head; ++i) mix(static_cast<uint32_t>(ids[i]));
        const size_t tail_start = n > 64u ? (n - 64u) : head;
        if (tail_start > head) {
            const size_t span = tail_start - head;
            const size_t step = span > 64u ? (span / 64u) : 1u;
            for (size_t i = head, p = 0; i < tail_start && p < 64u; i += step, ++p) {
                mix(static_cast<uint32_t>(ids[i]));
            }
        }
        for (size_t i = tail_start; i < n; ++i) mix(static_cast<uint32_t>(ids[i]));
        char buf[32]{};
        std::snprintf(buf, sizeof(buf), "tok_%016llx", static_cast<unsigned long long>(h));
        return std::string(buf);
    }

    /// Register a live L2/L3 cache key into the Bloom digest without byte-cap rejection (for large multi-stage snapshots).
    void register_cache_key(const std::string& key) {
        if (key.empty()) return;
        std::lock_guard<std::mutex> lk(mu_);
        for (auto it = live_cache_keys_.begin(); it != live_cache_keys_.end(); ++it) {
            if (*it == key) {
                live_cache_keys_.erase(it);
                break;
            }
        }
        if (live_cache_keys_.size() >= kMaxLiveCacheKeys) {
            record_evicted_key_locked(live_cache_keys_.front());
            live_cache_keys_.pop_front();
        }
        live_cache_keys_.push_back(key);
        ++clock_;
    }

    /// Remove a live L2/L3 cache key from the Bloom digest and optionally record it in `evicted_keys`.
    bool evict_cache_key(const std::string& key, bool record_eviction = true) {
        if (key.empty()) return false;
        std::lock_guard<std::mutex> lk(mu_);
        bool removed = false;
        for (auto it = live_cache_keys_.begin(); it != live_cache_keys_.end(); ++it) {
            if (*it == key) {
                live_cache_keys_.erase(it);
                removed = true;
                break;
            }
        }
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            if (it->key == key) {
                used_bytes_ -= it->bytes;
                entries_.erase(it);
                removed = true;
                break;
            }
        }
        if (removed || record_eviction) {
            if (record_eviction) {
                ++evicted_count_;
                record_evicted_key_locked(key);
            }
            ++clock_;
        }
        return removed;
    }

    /// Build fresh 256 B Bloom filter strictly over currently live entries (zero stale evicted bits).
    CacheDigestBloom256 compute_bloom256() const {
        std::lock_guard<std::mutex> lk(mu_);
        CacheDigestBloom256 bloom{};
        for (const auto& e : entries_) bloom.add(e.key);
        for (const auto& k : live_cache_keys_) bloom.add(k);
        return bloom;
    }

    std::string bloom256_hex() const { return compute_bloom256().to_hex(); }

    uint64_t epoch() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return clock_;
    }

    void clear() noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        entries_.clear();
        live_cache_keys_.clear();
        recent_evicted_keys_.clear();
        used_bytes_ = 0;
        ++clock_;
    }

    size_t max_bytes() const noexcept { std::lock_guard<std::mutex> lk(mu_); return max_bytes_; }
    size_t used_bytes() const noexcept { std::lock_guard<std::mutex> lk(mu_); return used_bytes_; }
    size_t size() const noexcept { std::lock_guard<std::mutex> lk(mu_); return entries_.size(); }
    size_t live_cache_key_count() const noexcept { std::lock_guard<std::mutex> lk(mu_); return live_cache_keys_.size(); }
    uint64_t evicted_count() const noexcept { std::lock_guard<std::mutex> lk(mu_); return evicted_count_; }
    size_t evicted_bytes() const noexcept { std::lock_guard<std::mutex> lk(mu_); return evicted_bytes_; }

private:
    static constexpr size_t kMaxLiveCacheKeys = 2048u;
    void record_evicted_key_locked(const std::string& key) {
        if (key.empty()) return;
        if (recent_evicted_keys_.size() >= kMaxRecentEvictedKeys) {
            recent_evicted_keys_.pop_front();
        }
        recent_evicted_keys_.push_back(key);
    }

    void evict_to_budget_locked(std::vector<std::pair<std::string, size_t>>* out) {
        if (max_bytes_ == 0) return;
        while (used_bytes_ > max_bytes_) {
            size_t best = entries_.size();
            for (size_t i = 0; i < entries_.size(); ++i) {
                if (entries_[i].pinned) continue;
                if (best == entries_.size() || entries_[i].stamp < entries_[best].stamp) best = i;
            }
            if (best == entries_.size()) break;
            used_bytes_ -= entries_[best].bytes;
            evicted_bytes_ += entries_[best].bytes;
            ++evicted_count_;
            record_evicted_key_locked(entries_[best].key);
            if (out) out->emplace_back(entries_[best].key, entries_[best].bytes);
            entries_.erase(entries_.begin() + static_cast<std::ptrdiff_t>(best));
        }
    }

    size_t max_bytes_;
    size_t used_bytes_ = 0;
    uint64_t clock_ = 0;
    uint64_t evicted_count_ = 0;
    size_t evicted_bytes_ = 0;
    mutable std::mutex mu_;
    std::vector<Entry> entries_;
    std::deque<std::string> live_cache_keys_;
    std::deque<std::string> recent_evicted_keys_;
    std::string compat_key_;
};

}  // namespace strata::core
