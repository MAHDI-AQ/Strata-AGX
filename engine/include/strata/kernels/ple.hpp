// include/strata/kernels/ple.hpp - P2.S4: the PLE block's GPU half (`build_ple`, qwen4exp.cpp L1206-1293).
//
// One token, sixteen gathered rows of 160 -> a residual-stack update:
//
//     key       = grouped_norm(ple_key   @ emb)          hc_dim, per-stream RMS then a [n_embd,hc] gamma
//     query     = grouped_norm(hidden,   ple_norm_query)
//     value     = ple_value @ emb                        n_embd
//     s[c]      = sum_d(key[c]*query[c]) / sqrt(n_embd)
//     gate[c]   = sigmoid(sign(s) * sqrt(max(|s|, 1e-6)))     signed square root, then sigmoid
//     gated[c]  = value * gate[c]                        value broadcast over the hc streams
//     normalized= grouped_norm(gated, ple_norm_conv)     <-- THE CONV INPUT
//     conv      = sum_k kW[k][c] * padded[hist + t - (kern-1-k)*dil][c]
//     out       = hidden + gated + silu(conv)
//
// **`normalized` IS THE CONV INPUT, AND `ref/ngram.py` SAYS OTHERWISE.**  Its `ple_block` docstring calls
// `terms` "the padded gated values", but the source pads `normalized` - the grouped_norm of the gated values,
// not the gated values themselves - and `ple_layer_xcheck.cpp` L107-112 builds it that way from ggml.  The
// reference computes `normalized` and then ignores it, passing `terms` in from the caller, so its own code
// does not contradict its docstring and nothing catches it.  This header takes the HISTORY OF NORMALIZED
// ROWS, which is what the state actually is.
//
// WHERE THE WEIGHTS LIVE, and the two different layouts in play.  `ple_conv1d.weight` has manifest shape
// [4, 10240] with ne0 = 4 fast, so ggml's flat index is `k + 4*c`; `ref/ngram.py`'s `kernel` is a (4, 10240)
// numpy array whose flat index is `k*10240 + c`.  They are transposes, and the source's own view
// (`ggml_view_2d(tWc, 1, hc_dim, nb[1], k*nb[0])`) confirms which is meant.  `ple_key` and `ple_value` are
// [2560, n] with ne0 = 2560 fast, which IS the reference's row-major orientation.
#pragma once

#include <cstdint>
#ifdef STRATA_Q4_OPT
#include "strata/kernels/ngram.hpp"
#include <algorithm>
#include <cstddef>
#include <cstring>
#include <string>
#include <vector>
#endif

namespace strata::kernels {
struct BatchStepMeta;

/// Opt in to pinned CUDA BF16/F32 MMVF for the PLE value projection only (default false).
/// Configure before session capture; captured graphs retain their selected projection kernels.
void ple_set_native_bf16(bool enabled);
bool ple_native_bf16_enabled();

/// Opt in to pinned CUDA postprojection norms, gate, convolution and residual
/// arithmetic (default false). Set before capture; existing graphs keep their
/// selected kernels. Independent of the key/value projection options.
void ple_set_native_postops(bool enabled);
bool ple_native_postops_enabled();

/// Weights of the single PLE layer (`ple.layers = [1]`).  `blk.1.*` in the pack.
///
///   key_codes / key_scales   `ple_key.weight`   S2, [n_embd, hc_dim], code_bias -1, group 64.
///                            The pack stores `scales_fp16: true`, and every S-form kernel in this project
///                            (including `s2_gemv_q8`) takes scales as F32 - so the LOADER widens them once,
///                            as it already must for the experts.  Recorded because "the manifest says fp16"
///                            and "the kernel wants float" is a silent 2x-read if nobody says which wins.
///   value_bf16               `ple_value.weight` BF16 as raw bits, [n_embd, n_embd]
///   norm_key/query/conv      F32 [hc_dim], NO (1+w) folding - `ref/gdn.py` records the same for `ssm_norm`
///   conv1d_f16               `ple_conv1d.weight` F16, GGML-NATIVE `kW[k + kern*c]`
struct PleWeights {
    const uint8_t* key_codes = nullptr;    // hc_dim * (n_embd/4) bytes
    const float* key_scales = nullptr;     // hc_dim * (n_embd/64) floats
    const uint16_t* value_bf16 = nullptr;  // n_embd * n_embd
    const float* norm_key = nullptr;       // hc_dim
    const float* norm_query = nullptr;     // hc_dim
    const float* norm_conv = nullptr;      // hc_dim
    const uint16_t* conv1d_f16 = nullptr;  // PLE_CONV_KERNEL * hc_dim, flat index k + 4*c

    /// Optional unchanged GGUF Q2_0 [2560,10240] key projection. Nonnull data
    /// requires type 42 and caller-owned native_q8_1_bytes(2560) device scratch,
    /// disjoint from the PLE workspace, inputs, weights and exported outputs.
    /// Use an explicit ordered stream and retain both buffers through graph
    /// execution. Null data preserves the canonical key projection.
    const void* key_native_data = nullptr;
    int key_native_type = -1;
    void* key_native_q8_1 = nullptr;
    /// Plan v0.3 P6: the IQ model files keep `ple_key` in BF16 ([n_embd, hc_dim], `w[o*n_embd+i]`); when set it
    /// replaces both key paths above.
    const uint16_t* key_bf16 = nullptr;
    /// S25 (STRATA_PLE_BATCH=1): the key (hc_dim) and value (n_embd) projections of `emb`, already computed by the
    /// caller for a window's rows at once (the same kernels' multi-row forms); ple_block then copies them instead of
    /// running its own GEMVs
    const float* pre_key = nullptr;
    const float* pre_value = nullptr;
};

/// Everything the block produces, in the order `ple_layer_xcheck`'s oracle writes it.  Any pointer may be
/// null; the caller that only wants the result passes nothing else.  Having the intermediates is what makes
/// the parity test able to say WHICH stage diverged instead of only that the sum did.
/// Every nonnull output region, including result, must be disjoint from the block's entire scratch region.
/// result may alias hidden. The block rejects scratch/output overlap before launching any work.
struct PleOut {
    float* key = nullptr;         // hc_dim
    float* value = nullptr;       // n_embd
    float* gate = nullptr;        // hc
    float* gated = nullptr;       // hc_dim
    float* normalized = nullptr;  // hc_dim
    float* conv = nullptr;        // hc_dim
    float* result = nullptr;      // hc_dim
};

/// One token.  `emb` is the 2560-wide gathered n-gram embedding, `hidden` the hc_dim residual stack, and
/// `hist_rows` the NG_HIST previous NORMALIZED rows, oldest first (the caller owns that cache).
///
/// `hist_rows` IS ROW-FASTEST: `hist_rows[row + NG_HIST*channel]`.  That is not a choice - it is
/// `ggml_reshape_3d(state, d_conv-1, conv_channels, n_seqs)`, so ne0 = the history row varies fastest, and
/// `ple_layer_xcheck.cpp` L79-83 records the transposed reading failing ggml's own assert.
///
/// The block does NOT write back to the history: the caller keeps ownership of its state and this stays a
/// pure function of its inputs, which is what makes the chunked-versus-single-shot property testable.
/// Bytes the caller must hand `ple_block` as its workspace: five `hc_dim` buffers (key, query, norm,
/// gated, conv), one `n_embd` (value) and one `hc` (gate), plus the Q8 activation image and the BF16
/// embedding copy.  **THE WORKSPACE IS THE CALLER'S BECAUSE THIS FUNCTION IS CAPTURED**: it used to
/// `cudaMalloc` three times and `cudaStreamSynchronize` once per call, and inside a graph both are errors -
/// `ple_block: scratch: operation not permitted when stream is capturing`.  Same defect, same fix as
/// `shared_expert`.
uint64_t ple_block_scratch_bytes();

void ple_block(const float* emb, const float* hidden, const float* hist_rows, const PleWeights& w,
               PleOut& out, void* scratch, void* stream);

void ple_block_projected(const float* projected_key, const float* projected_value, const float* hidden,
                         const float* hist_rows, const PleWeights& w, PleOut& out, void* scratch, void* stream);

/// Advance the row-fastest normalized history by one token: hist[r,c] = old_hist[r+1,c], then append
/// normalized[c] at row NG_HIST-1. One thread owns each channel, making the in-place shift well-defined.
/// hist and normalized must be nonnull, disjoint device regions of NG_HIST*NG_HC_DIM and NG_HC_DIM floats.
/// Async on stream, allocation-free and capture-safe. Throws on null or overlapping regions.
void ple_history_advance(float* hist, const float* normalized, void* stream);

/// Whether the CUDA path is available.  The host hash and the table read work without it; the block does not.
bool ple_block_available();

/// STRATA_PLE_COMPACT: `rows` raw IQ4_NL PLE rows (PleTable::gather_raw_iq4nl, PLE_ROW_BYTES each) to 160 floats each,
/// the floats iq4nl_dequant_row writes (d times the code's value, one multiply), on `stream`.
void ple_iq4nl_dequant(const uint8_t* raw, int64_t rows, float* out, void* stream);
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

#ifdef STRATA_Q4_OPT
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
