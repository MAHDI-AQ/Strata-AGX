// include/strata/agx/core/ple_vram_cache.hpp - Stage-0 O(1) Hot VRAM + UVA Hybrid PLE Cache (A-15).
#pragma once

#include "strata/kernels/ngram.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::kernels {

struct PleWeights;
struct PleOut;
struct BatchStepMeta;
class PleTable;
struct PleConsts;

void ple_block_projected_meta(const float* projected_key, const float* projected_value, const float* hidden,
                              int row_t, const BatchStepMeta* meta, float* const* slot_hists,
                              const PleWeights& w, PleOut& out, void* scratch, void* stream);
void ple_history_advance_meta(int row_t, const BatchStepMeta* meta, float* const* slot_hists,
                              const float* normalized, void* stream);
void ple_hist_snap_meta(int row_t, const BatchStepMeta* meta, float* const* slot_hists,
                        float* hist_snap, int64_t hs, void* stream);

/// STRATA_PLE_COMPACT: `rows` raw Q8_0 PLE rows (PleTable::gather_raw_q8_0, PLE_ROW_BYTES_Q8_0 each) to PLE_HEAD_DIM
/// floats each, bitwise identical to strata::dequantize_q8_0, on `stream`.
void ple_q8_0_dequant(const uint8_t* raw, int64_t rows, float* out, void* stream);

/// STRATA_PLE_COMPACT: `rows` raw BF16 PLE rows (PleTable::gather_raw_bf16, PLE_ROW_BYTES_BF16 each) to PLE_HEAD_DIM
/// floats each, bitwise identical to bf16_dequant_row (the top half of a float32: a shift, no rounding), on `stream`.
void ple_bf16_dequant(const uint8_t* raw, int64_t rows, float* out, void* stream);

#ifdef STRATA_AGX_EXT
// =================================================================================================
// Opt-in Stage-0 O(1) Bijective 4-Way Quotient-Tag Hot VRAM + UVA Hybrid PLE Cache (default OFF)
// =================================================================================================

inline constexpr uint8_t  kPleVramEmptyTag    = 0xFFu;
inline constexpr uint32_t kPleVramEmptyTag4   = 0xFFFFFFFFu;
inline constexpr uint32_t kPleVramWays        = 4u;
inline constexpr uint32_t kPleVramMissRingCap = 65536u;       // power-of-2 ring (256 KiB pinned host)
inline constexpr uint32_t kPleVramMissEmpty   = 0xFFFFFFFFu;
inline constexpr uint32_t kPleVramPromoteMax  = 256u;         // max distinct-set rows per inter-batch install
inline constexpr uint32_t kPleVramBloomBits   = 1u << 25;     // 4 MiB host TinyLFU/Bloom filter for trigrams

enum class PleVramFormat : uint8_t {
    BF16 = 0,
    Q8_0 = 1,
};

inline constexpr uint32_t ple_vram_row_stride_host(PleVramFormat fmt) noexcept {
    return (fmt == PleVramFormat::BF16) ? static_cast<uint32_t>(PLE_ROW_BYTES_BF16)
                                        : static_cast<uint32_t>(PLE_ROW_BYTES_Q8_0);
}

inline constexpr uint32_t ple_vram_row_stride_dev(PleVramFormat fmt) noexcept {
    return (fmt == PleVramFormat::BF16)
               ? static_cast<uint32_t>(PLE_ROW_BYTES_BF16)
               : ((static_cast<uint32_t>(PLE_ROW_BYTES_Q8_0) + 15u) & ~15u);
}

/// Bijection proof: every row_id in [0, n_rows) maps uniquely to (set, tag) with tag in [0, 254],
/// strictly reserving 0xFF as the empty-way sentinel with zero false positives.
inline constexpr bool ple_vram_bijective_ok(uint64_t n_rows, uint32_t log2_sets) noexcept {
    if (n_rows == 0 || log2_sets == 0 || log2_sets >= 31u) return false;
    return ((n_rows - 1ull) >> log2_sets) < static_cast<uint64_t>(kPleVramEmptyTag);
}

/// Choose the largest power-of-two N_sets = 2^k whose 4-way VRAM data pool fits within `budget_mib`
/// MiB and satisfies the exact bijection invariant against `n_rows`. Returns 0 when disabled or invalid.
inline uint32_t ple_vram_select_log2_sets(uint64_t budget_mib, PleVramFormat fmt, uint64_t n_rows) noexcept {
    if (budget_mib == 0 || n_rows == 0) return 0u;
    const uint64_t budget_bytes = budget_mib * (1024ull * 1024ull);
    const uint64_t rb_dev = static_cast<uint64_t>(ple_vram_row_stride_dev(fmt));
    uint32_t best = 0u;
    for (uint32_t k = 1u; k <= 26u; ++k) {
        const uint64_t slots = static_cast<uint64_t>(kPleVramWays) << k;
        if (slots > budget_bytes / rb_dev) break;
        if (ple_vram_bijective_ok(n_rows, k)) best = k;
    }
    return best;
}

inline constexpr uint32_t ple_vram_set(uint32_t row_id, uint32_t set_mask) noexcept {
    return row_id & set_mask;
}

inline constexpr uint8_t ple_vram_tag(uint32_t row_id, uint32_t log2_sets) noexcept {
    return static_cast<uint8_t>((row_id >> log2_sets) & 0xFFu);
}

inline constexpr uint32_t ple_vram_reconstruct_row(uint32_t set, uint8_t tag, uint32_t log2_sets) noexcept {
    return (static_cast<uint32_t>(tag) << log2_sets) | set;
}

/// Borrow-free 4-byte SWAR match: returns the matching way index 0..3, or -1 on miss.
inline int ple_vram_find_way(uint32_t tag4, uint8_t tag) noexcept {
    const uint32_t x = tag4 ^ (static_cast<uint32_t>(tag) * 0x01010101u);
    const uint32_t nz = ((x & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) | x;
    const uint32_t eq = ~nz & 0x80808080u;
    if (eq == 0u) return -1;
    if (eq & 0x00000080u) return 0;
    if (eq & 0x00008000u) return 1;
    if (eq & 0x00800000u) return 2;
    return 3;
}

inline constexpr uint32_t ple_vram_set_way_tag(uint32_t tag4, uint32_t way, uint8_t tag) noexcept {
    const uint32_t shift = (way & 3u) << 3;
    return (tag4 & ~(0xFFu << shift)) | (static_cast<uint32_t>(tag) << shift);
}

/// Fixed-address GPU descriptor passed by value into captured CUDA graph kernels.
struct PleVramCacheDev {
    const uint32_t* tag4 = nullptr;          // [N_sets], 4 packed uint8 quotient tags (0xFF = empty), L2-resident
    const uint8_t*  vram_pool = nullptr;     // [4 * N_sets * rb_dev], GDDR6X hot rows
    const uint8_t*  host_uva_ple = nullptr;  // [n_rows * rb_host], cudaHostRegisterMapped host RAM
    uint32_t*       miss_ring = nullptr;     // [kPleVramMissRingCap], mapped pinned host ring (optional)
    uint32_t*       miss_head = nullptr;     // [1], GPU-VRAM monotonic atomic counter (zero PCIe atomics!)
    uint32_t        set_mask = 0;            // N_sets - 1
    uint32_t        log2_sets = 0;           // e.g. 21, 22, or 23
    uint64_t        n_rows = 0;              // e.g. 160,003,584
    uint32_t        rb_dev = 0;              // PLE_HEAD_DIM*2 (BF16: 256/320) or align16(Q8_0: 144/176)
    uint32_t        rb_host = 0;             // PLE_HEAD_DIM*2 (BF16: 256/320) or packed Q8_0 (136/170)
    PleVramFormat   fmt = PleVramFormat::BF16;
};

struct PleVramPromoteItem {
    uint32_t row_id = 0;
    uint32_t set = 0;
    uint8_t  way = 0;
    uint32_t new_tag4 = kPleVramEmptyTag4;
};

/// Pure host-side 4-way set-associative directory with 2-bit CLOCK replacement, bigram protection
/// (heads 0..7 start at clock=3), and 1-bit TinyLFU/Bloom scan filter for cold trigrams (heads 8..15).
class PleVramCacheDir {
public:
    bool init(uint32_t log2_sets, uint64_t n_rows, uint64_t bigram_end, uint32_t bloom_bits = kPleVramBloomBits) {
        if (!ple_vram_bijective_ok(n_rows, log2_sets)) return false;
        if (bloom_bits < 64u || (bloom_bits & (bloom_bits - 1u)) != 0u) return false;
        log2_sets_ = log2_sets;
        n_sets_ = 1u << log2_sets;
        set_mask_ = n_sets_ - 1u;
        n_rows_ = n_rows;
        bigram_end_ = bigram_end;
        bloom_mask_ = bloom_bits - 1u;
        tag4_.assign(n_sets_, kPleVramEmptyTag4);
        clock_bits_.assign(n_sets_, 0u);
        hand_.assign(n_sets_, 0u);
        bloom_.assign(bloom_bits >> 6, 0ull);
        bloom_inserts_ = 0;
        resident_count_ = 0;
        promotions_ = 0;
        evictions_ = 0;
        bloom_rejects_ = 0;
        return true;
    }

    bool ready() const noexcept { return n_sets_ > 0u; }
    uint32_t log2_sets() const noexcept { return log2_sets_; }
    uint32_t n_sets() const noexcept { return n_sets_; }
    uint32_t set_mask() const noexcept { return set_mask_; }
    uint64_t n_rows() const noexcept { return n_rows_; }
    uint64_t resident_count() const noexcept { return resident_count_; }
    uint64_t promotions() const noexcept { return promotions_; }
    uint64_t evictions() const noexcept { return evictions_; }
    uint64_t bloom_rejects() const noexcept { return bloom_rejects_; }
    const uint32_t* tag4_data() const noexcept { return tag4_.data(); }

    int lookup(uint32_t row_id) const noexcept {
        if (!ready() || static_cast<uint64_t>(row_id) >= n_rows_) return -1;
        const uint32_t set = ple_vram_set(row_id, set_mask_);
        const uint8_t tag = ple_vram_tag(row_id, log2_sets_);
        return ple_vram_find_way(tag4_[set], tag);
    }

    bool consider_miss(uint32_t row_id, PleVramPromoteItem& out, bool force_admit = false) noexcept {
        if (!ready() || static_cast<uint64_t>(row_id) >= n_rows_) return false;
        const uint32_t set = ple_vram_set(row_id, set_mask_);
        const uint8_t tag = ple_vram_tag(row_id, log2_sets_);
        const uint32_t cur_t4 = tag4_[set];
        const int hit_way = ple_vram_find_way(cur_t4, tag);
        if (hit_way >= 0) {
            const uint8_t c = get_clock(set, static_cast<uint32_t>(hit_way));
            if (c < 3u) set_clock(set, static_cast<uint32_t>(hit_way), static_cast<uint8_t>(c + 1u));
            return false;
        }
        const bool is_bigram = static_cast<uint64_t>(row_id) < bigram_end_;
        const uint8_t init_clk = is_bigram ? 3u : 1u;
        const int empty_way = ple_vram_find_way(cur_t4, kPleVramEmptyTag);
        uint32_t victim_way = 0u;
        if (empty_way >= 0) {
            victim_way = static_cast<uint32_t>(empty_way);
            ++resident_count_;
        } else {
            if (!is_bigram && !force_admit && !bloom_test_and_set(row_id)) {
                ++bloom_rejects_;
                return false;
            }
            uint32_t h = hand_[set] & 3u;
            for (uint32_t step = 0u; step < 16u; ++step) {
                const uint8_t c = get_clock(set, h);
                if (c == 0u) {
                    victim_way = h;
                    hand_[set] = static_cast<uint8_t>((h + 1u) & 3u);
                    break;
                }
                set_clock(set, h, static_cast<uint8_t>(c - 1u));
                h = (h + 1u) & 3u;
            }
            ++evictions_;
        }
        const uint32_t next_t4 = ple_vram_set_way_tag(cur_t4, victim_way, tag);
        tag4_[set] = next_t4;
        set_clock(set, victim_way, init_clk);
        ++promotions_;
        out.row_id = row_id;
        out.set = set;
        out.way = static_cast<uint8_t>(victim_way);
        out.new_tag4 = next_t4;
        return true;
    }

    /// Pack up to `max_items` promotions with strictly distinct `set` indices so parallel GPU
    /// blocks in `ple_install_promoted_kernel` never race on `d_tag4[set]`.
    void pack_promote_batch(const uint32_t* candidates, size_t n_cand,
                            std::vector<PleVramPromoteItem>& out,
                            size_t max_items = kPleVramPromoteMax,
                            bool force_admit = false) {
        out.clear();
        if (!ready() || candidates == nullptr || n_cand == 0 || max_items == 0) return;
        const size_t cap = std::min<size_t>(max_items, kPleVramPromoteMax);
        uint32_t used_sets[kPleVramPromoteMax];
        size_t n_used = 0;
        for (size_t i = 0; i < n_cand && out.size() < cap; ++i) {
            const uint32_t r = candidates[i];
            if (static_cast<uint64_t>(r) >= n_rows_) continue;
            const uint32_t s = ple_vram_set(r, set_mask_);
            bool dup_set = false;
            for (size_t j = 0; j < n_used; ++j) {
                if (used_sets[j] == s) { dup_set = true; break; }
            }
            if (dup_set) continue;
            PleVramPromoteItem item{};
            if (consider_miss(r, item, force_admit)) {
                used_sets[n_used++] = s;
                out.push_back(item);
            }
        }
    }

private:
    uint8_t get_clock(uint32_t set, uint32_t way) const noexcept {
        return static_cast<uint8_t>((clock_bits_[set] >> ((way & 3u) << 1)) & 3u);
    }

    void set_clock(uint32_t set, uint32_t way, uint8_t val) noexcept {
        const uint32_t shift = (way & 3u) << 1;
        clock_bits_[set] = static_cast<uint8_t>((clock_bits_[set] & ~(3u << shift)) | ((val & 3u) << shift));
    }

    bool bloom_test_and_set(uint32_t row_id) noexcept {
        // Periodic decay when saturating 50% of filter bits keeps scan resistance fresh across long runs.
        if (bloom_inserts_ >= (static_cast<uint64_t>(bloom_mask_) + 1ull) / 2ull) {
            std::fill(bloom_.begin(), bloom_.end(), 0ull);
            bloom_inserts_ = 0;
        }
        uint64_t h1 = static_cast<uint64_t>(row_id) * 0x9E3779B97F4A7C15ull;
        h1 ^= h1 >> 30;
        h1 *= 0xBF58476D1CE4E5B9ull;
        h1 ^= h1 >> 27;
        uint64_t h2 = (h1 ^ 0x94D049BB133111EBull) * 0x2545F4914F6CDD1Dull;
        h2 ^= h2 >> 31;
        const uint32_t b1 = static_cast<uint32_t>(h1) & bloom_mask_;
        const uint32_t b2 = static_cast<uint32_t>(h2) & bloom_mask_;
        const uint64_t m1 = 1ull << (b1 & 63u);
        const uint64_t m2 = 1ull << (b2 & 63u);
        const bool hit = ((bloom_[b1 >> 6] & m1) != 0ull) && ((bloom_[b2 >> 6] & m2) != 0ull);
        if (!hit) {
            bloom_[b1 >> 6] |= m1;
            bloom_[b2 >> 6] |= m2;
            ++bloom_inserts_;
        }
        return hit;
    }

    uint32_t log2_sets_ = 0;
    uint32_t n_sets_ = 0;
    uint32_t set_mask_ = 0;
    uint64_t n_rows_ = 0;
    uint64_t bigram_end_ = 0;
    uint32_t bloom_mask_ = 0;
    uint64_t bloom_inserts_ = 0;
    uint64_t resident_count_ = 0;
    uint64_t promotions_ = 0;
    uint64_t evictions_ = 0;
    uint64_t bloom_rejects_ = 0;
    std::vector<uint32_t> tag4_;
    std::vector<uint8_t> clock_bits_;
    std::vector<uint8_t> hand_;
    std::vector<uint64_t> bloom_;
};

#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL)
/// Single-pass CUDA-graph-capturable O(1) VRAM-hit / host-UVA-miss gather + FP32 dequant kernel.
void ple_gather_hybrid_vram_uva(const uint32_t* row_ids, int64_t n_total_rows,
                                const PleVramCacheDev& cache, float* out_fp32, void* stream);

/// Stream-ordered inter-batch install of promoted rows into `d_vram_pool` and `d_tag4`.
void ple_install_promoted(const uint8_t* d_prom_rows, const uint32_t* d_prom_set,
                          const uint8_t* d_prom_way, const uint32_t* d_prom_tag4,
                          uint8_t* d_vram_pool, uint32_t* d_tag4,
                          uint32_t rb_dev, uint32_t count, void* stream);

/// Stage-0 Hot VRAM + UVA PLE Cache controller with off-hot-path async promotion thread
/// and strict Anti-Xid teardown (joins promoter & cudaHostUnregister before host unmap).
class PleVramCache {
public:
    PleVramCache();
    ~PleVramCache();
    PleVramCache(const PleVramCache&) = delete;
    PleVramCache& operator=(const PleVramCache&) = delete;

    bool init(PleTable& table, int device, uint64_t budget_mib, const PleConsts& consts,
              std::string& err, uint64_t vram_headroom_bytes = 512ull << 20);
    /// Initialize against a raw caller-owned host buffer (for standalone parity & stress tests).
    /// `raw_ptr` must remain mapped until `shutdown()` returns.
    bool init_raw_for_test(const uint8_t* raw_ptr, uint64_t n_rows, PleVramFormat fmt, int device,
                           uint32_t log2_sets, uint64_t bigram_end, std::string& err,
                           bool register_uva = true);
    void shutdown();

    bool active() const noexcept;
    const PleVramCacheDev& dev() const noexcept;

    /// Stream-ordered inter-batch check: queues pending promoted batch on `stream` (outside graph
    /// capture!) and wakes the background promoter thread without ever blocking the caller.
    void maybe_install_promoted(void* stream);

    /// Deterministic synchronous promotion helper (for boot pre-warm and parity tests).
    bool promote_rows_sync(const uint32_t* row_ids, size_t count, void* stream,
                           std::string& err, bool force_admit = true);

    uint32_t log2_sets() const noexcept;
    uint64_t cached_capacity_rows() const noexcept;
    uint64_t pool_bytes() const noexcept;
    uint64_t tag_bytes() const noexcept;
    PleVramFormat format() const noexcept;
    uint64_t promoted_rows() const noexcept;
    uint64_t total_misses_observed() const noexcept;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};
#endif
#endif

}  // namespace strata::kernels

