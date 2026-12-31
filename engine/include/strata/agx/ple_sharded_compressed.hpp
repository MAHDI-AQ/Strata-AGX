#pragma once
// include/strata/agx/ple_sharded_compressed.hpp - 4-GPU Sharded Compressed VRAM-Resident PLE Cache.
//
// Opt-in via `STRATA_PLE_VRAM_COMPACT=1|2` (default 0 = upstream/BF16 baseline untouched):
//   - mode 0 (Off):      Uncompressed BF16 (2.0000 B/elem, 256 B/row @ head_dim=128).
//   - mode 1 (Q8_0):     Block-32 per-row Q8_0 (1.0625 B/elem, 136 B/row @ head_dim=128 -> 1.88x capacity).
//   - mode 2 (Int4-LUT): Block-32 asymmetric Normal-4-bit (NF4) LUT with sign-adaptive MSE-optimal fp16
//                        scales (0.5625 B/elem, 72 B/row @ head_dim=128 -> 3.56x capacity).
//
// Sharding & Safety Design:
//   - Exact non-power-of-two 4-way set-associative directory using Granlund-Montgomery fast unsigned
//     division (`PleFastDiv32`) so arbitrary VRAM budgets (e.g. 514 MiB/GPU = 2,056 MiB across 4 GPUs)
//     achieve full 1.88x / 3.52-3.56x row capacity with zero power-of-two cliff and exact 8-bit
//     quotient-tag bijection (`(local_n_rows - 1) / n_sets < 0xFF`).
//   - Hash/modulo-partitioned across active P2P-reachable GPUs strictly honoring `STRATA_P2P_HOP_MASK`
//     and `STRATA_PEER_NO_P2P`, with fail-closed local-shard + host-UVA fallback when peer BAR1-P2P
//     is unavailable (zero remote dereference on non-P2P GPUs, zero Xid 31).
//   - Pure standard C++20 header (zero `<cuda_runtime.h>` dependency) so host unit tests, CPU reference
//     emulation, and non-CUDA targets compile cleanly.

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace strata::agx {

inline constexpr uint32_t kPleCompactMaxShards   = 8u;
inline constexpr uint32_t kPleCompactWays        = 4u;
inline constexpr uint8_t  kPleCompactEmptyTag    = 0xFFu;
inline constexpr uint32_t kPleCompactEmptyTag4   = 0xFFFFFFFFu;
inline constexpr uint32_t kPleCompactMissRingCap = 65536u;
inline constexpr uint32_t kPleCompactMissEmpty   = 0xFFFFFFFFu;
inline constexpr uint32_t kPleCompactPromoteMax  = 256u;
inline constexpr uint32_t kPleCompactBloomBits   = 1u << 25;  // 4 MiB TinyLFU scan-resistance filter
inline constexpr uint64_t kPleCompactDefaultMib  = 2056ull;   // Default 4-GPU budget (~514 MiB/GPU)

enum class PleCompactMode : uint8_t {
    Off     = 0,  // Default: disabled (baseline BF16 VRAM cache or host gather untouched)
    Q8_0    = 1,  // Block-32 Q8_0 packed [qs[hd], d_f16[hd/32]] -> 136 B @ hd=128 (1.0625 B/elem, 1.88x)
    Int4Lut = 2,  // Block-32 asymmetric NF4 LUT [qs[hd/2], d_f16[hd/32]] -> 72 B @ hd=128 (0.5625 B/elem, 3.56x)
};

enum class PleHostTableFormat : uint8_t {
    BF16        = 0,
    GGML_Q8_0   = 1,
    GGML_IQ4_NL = 2,
};

// =================================================================================================
// 1. Opt-In Environment Switch (`STRATA_PLE_VRAM_COMPACT`, default = 0)
// =================================================================================================

namespace detail {

inline PleCompactMode parse_ple_vram_compact_env() noexcept {
    const char* v = std::getenv("STRATA_PLE_VRAM_COMPACT");
    if (v == nullptr || v[0] == '\0') return PleCompactMode::Off;
    if ((v[0] == '0' && v[1] == '\0') || std::strcmp(v, "off") == 0 || std::strcmp(v, "OFF") == 0 ||
        std::strcmp(v, "false") == 0 || std::strcmp(v, "FALSE") == 0) {
        return PleCompactMode::Off;
    }
    if ((v[0] == '1' && v[1] == '\0') || std::strcmp(v, "q8") == 0 || std::strcmp(v, "Q8") == 0 ||
        std::strcmp(v, "q8_0") == 0 || std::strcmp(v, "Q8_0") == 0) {
        return PleCompactMode::Q8_0;
    }
    if ((v[0] == '2' && v[1] == '\0') || std::strcmp(v, "int4") == 0 || std::strcmp(v, "INT4") == 0 ||
        std::strcmp(v, "nf4") == 0 || std::strcmp(v, "NF4") == 0 ||
        std::strcmp(v, "int4_lut") == 0 || std::strcmp(v, "INT4_LUT") == 0) {
        return PleCompactMode::Int4Lut;
    }
    const int parsed = std::atoi(v);
    if (parsed == 1) return PleCompactMode::Q8_0;
    if (parsed == 2) return PleCompactMode::Int4Lut;
    return PleCompactMode::Off;
}

inline std::atomic<int>& ple_compact_mode_cache() noexcept {
    static std::atomic<int> cached{-1};
    return cached;
}

}  // namespace detail

/// Cached opt-in mode from `STRATA_PLE_VRAM_COMPACT` (default 0 = Off). Zero hot-path getenv calls.
inline PleCompactMode ple_vram_compact_mode() noexcept {
    int cur = detail::ple_compact_mode_cache().load(std::memory_order_acquire);
    if (cur < 0) {
        cur = static_cast<int>(detail::parse_ple_vram_compact_env());
        detail::ple_compact_mode_cache().store(cur, std::memory_order_release);
    }
    return static_cast<PleCompactMode>(cur);
}

inline bool ple_vram_compact_enabled() noexcept {
    return ple_vram_compact_mode() != PleCompactMode::Off;
}

inline void reset_ple_vram_compact_for_tests() noexcept {
    const int cur = static_cast<int>(detail::parse_ple_vram_compact_env());
    detail::ple_compact_mode_cache().store(cur, std::memory_order_release);
}

inline const char* ple_compact_mode_name(PleCompactMode mode) noexcept {
    switch (mode) {
        case PleCompactMode::Q8_0:    return "Q8_0";
        case PleCompactMode::Int4Lut: return "Int4-LUT";
        default:                      return "BF16";
    }
}

// =================================================================================================
// 2. Exact Row Layout, Alignment & Capacity Geometry
// =================================================================================================

inline constexpr uint32_t ple_compact_align4(uint32_t v) noexcept {
    return (v + 3u) & ~3u;
}

/// Payload bytes (`qs`) placed at byte offset 0 of every compressed VRAM row (always >= 4B aligned;
/// 8B aligned for `head_dim == 128`).
inline constexpr uint32_t ple_compact_qs_bytes(PleCompactMode mode, uint32_t head_dim) noexcept {
    switch (mode) {
        case PleCompactMode::Q8_0:    return head_dim;
        case PleCompactMode::Int4Lut: return head_dim >> 1;
        default:                      return head_dim << 1;
    }
}

/// Scale array bytes (`fp16 d[head_dim / 32]`) placed right after `qs`, padded to 4B only when
/// `n_blocks` is odd (e.g. `head_dim=160` -> 10B -> 12B; for `head_dim=128`, 8B with 0B pad).
inline constexpr uint32_t ple_compact_scale_bytes(PleCompactMode mode, uint32_t head_dim) noexcept {
    if (mode == PleCompactMode::Off) return 0u;
    const uint32_t nblk = head_dim >> 5;
    return ple_compact_align4(nblk * 2u);
}

/// Total device row stride in bytes:
///   - `head_dim = 128`: BF16 = 256 B (2.0000 B/e), Q8_0 = 136 B (1.0625 B/e), Int4-LUT = 72 B (0.5625 B/e).
///   - `head_dim = 160`: BF16 = 320 B (2.0000 B/e), Q8_0 = 172 B (1.0750 B/e), Int4-LUT = 92 B (0.5750 B/e).
inline constexpr uint32_t ple_compact_row_stride_dev(PleCompactMode mode, uint32_t head_dim) noexcept {
    return ple_compact_align4(ple_compact_qs_bytes(mode, head_dim) + ple_compact_scale_bytes(mode, head_dim));
}

inline constexpr uint32_t ple_host_row_stride(PleHostTableFormat fmt, uint32_t head_dim) noexcept {
    switch (fmt) {
        case PleHostTableFormat::GGML_Q8_0:   return (head_dim >> 5) * 34u;
        case PleHostTableFormat::GGML_IQ4_NL: return (head_dim >> 5) * 18u;
        default:                              return head_dim << 1;
    }
}

inline constexpr double ple_compact_bytes_per_elem(PleCompactMode mode, uint32_t head_dim) noexcept {
    return head_dim > 0u
               ? static_cast<double>(ple_compact_row_stride_dev(mode, head_dim)) / static_cast<double>(head_dim)
               : 0.0;
}

inline constexpr double ple_compact_payload_multiplier(PleCompactMode mode, uint32_t head_dim) noexcept {
    const uint32_t rb = ple_compact_row_stride_dev(mode, head_dim);
    return rb > 0u ? static_cast<double>(head_dim * 2u) / static_cast<double>(rb) : 0.0;
}

// =================================================================================================
// 3. Granlund-Montgomery Exact 32-Bit Fast Division & Non-Power-of-Two Bijective Set Sizing
// =================================================================================================

struct PleFastDiv32 {
    uint32_t d  = 1u;
    uint32_t m  = 0u;
    uint32_t sh = 0u;
};

/// Build exact Granlund-Montgomery unsigned division constants for any `d >= 2` (and trivial `d == 1`).
/// Exact for every 32-bit unsigned dividend `x in [0, 0xFFFFFFFF]` and every `d in [1, 2^30]`.
inline constexpr PleFastDiv32 ple_make_fast_div32(uint32_t d) noexcept {
    PleFastDiv32 fd{};
    if (d <= 1u) {
        fd.d = 1u;
        fd.m = 0u;
        fd.sh = 0u;
        return fd;
    }
    fd.d = d;
    uint32_t l = 0u;
    uint32_t p = 1u;
    while (p < d && l < 31u) {
        p <<= 1u;
        ++l;
    }
    if ((d & (d - 1u)) == 0u) {
        // Power of two: d == 2^l (l >= 1). Formula (0 + (x >> 1)) >> (l - 1) == x >> l.
        fd.m = 0u;
        fd.sh = l - 1u;
        return fd;
    }
    // Non-power-of-two: 2^(l-1) < d < 2^l, l <= 30 -> (32 + l) <= 62 (fits in uint64_t).
    const uint64_t one = 1ull;
    const uint64_t m_full = ((one << (32u + l)) + static_cast<uint64_t>(d - 1u)) / static_cast<uint64_t>(d);
    fd.m = static_cast<uint32_t>(m_full - (one << 32u));
    fd.sh = l - 1u;
    return fd;
}

inline constexpr void ple_fast_divmod32(uint32_t x, const PleFastDiv32& fd,
                                        uint32_t& q_out, uint32_t& r_out) noexcept {
    if (fd.d <= 1u) {
        q_out = x;
        r_out = 0u;
        return;
    }
    const uint32_t t = static_cast<uint32_t>((static_cast<uint64_t>(fd.m) * static_cast<uint64_t>(x)) >> 32u);
    const uint32_t q = (t + ((x - t) >> 1u)) >> fd.sh;
    q_out = q;
    r_out = x - q * fd.d;
}

/// Exact bijection check: quotient `local_row / n_sets` must be strictly `< 0xFF` (`0xFF` reserved empty).
inline constexpr bool ple_compact_bijective_ok(uint64_t local_n_rows, uint32_t n_sets) noexcept {
    if (local_n_rows == 0ull || n_sets == 0u) return false;
    return ((local_n_rows - 1ull) / static_cast<uint64_t>(n_sets)) < static_cast<uint64_t>(kPleCompactEmptyTag);
}

/// Select the maximum number of 4-way sets fitting strictly inside `budget_bytes` (including BOTH
/// `4 * rb_dev` data slots AND `4 B` `tag4` directory per set) while guaranteeing 8-bit tag bijection.
inline uint32_t ple_compact_select_n_sets(uint64_t budget_bytes, PleCompactMode mode,
                                          uint32_t head_dim, uint64_t local_n_rows) noexcept {
    if (budget_bytes == 0ull || head_dim == 0u || (head_dim & 31u) != 0u || local_n_rows == 0ull) return 0u;
    const uint64_t rb_dev = static_cast<uint64_t>(ple_compact_row_stride_dev(mode, head_dim));
    const uint64_t bytes_per_set = static_cast<uint64_t>(kPleCompactWays) * rb_dev + sizeof(uint32_t);
    uint64_t n_sets = budget_bytes / bytes_per_set;
    if (n_sets > (1ull << 29)) n_sets = (1ull << 29);
    if (n_sets == 0ull) return 0u;
    const uint32_t ns32 = static_cast<uint32_t>(n_sets);
    return ple_compact_bijective_ok(local_n_rows, ns32) ? ns32 : 0u;
}

inline int ple_compact_find_way(uint32_t tag4, uint8_t tag) noexcept {
    const uint32_t x  = tag4 ^ (static_cast<uint32_t>(tag) * 0x01010101u);
    const uint32_t nz = ((x & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) | x;
    const uint32_t eq = ~nz & 0x80808080u;
    if (eq == 0u) return -1;
    if (eq & 0x00000080u) return 0;
    if (eq & 0x00008000u) return 1;
    if (eq & 0x00800000u) return 2;
    return 3;
}

inline constexpr uint32_t ple_compact_set_way_tag(uint32_t tag4, uint32_t way, uint8_t tag) noexcept {
    const uint32_t shift = (way & 3u) << 3u;
    return (tag4 & ~(0xFFu << shift)) | (static_cast<uint32_t>(tag) << shift);
}

/// Resolve per-GPU budget (MiB) without inflating compressed budgets to BF16's 1024 MiB floor.
inline uint64_t ple_compact_resolve_per_gpu_mib(uint64_t total_cache_mib, uint64_t explicit_per_gpu_mib,
                                                int n_active_shards, bool distributed) noexcept {
    if (explicit_per_gpu_mib > 0ull) return explicit_per_gpu_mib;
    const uint64_t eff_total = (total_cache_mib > 0ull) ? total_cache_mib : kPleCompactDefaultMib;
    if (!distributed || n_active_shards <= 1) return eff_total;
    const uint64_t ns = static_cast<uint64_t>(n_active_shards);
    return (eff_total + ns - 1ull) / ns;
}

// =================================================================================================
// 4. IEEE-754 Half/BF16 Codec + Q8_0 & Asymmetric Normal-4-bit (NF4) LUT Quantizers/Dequantizers
// =================================================================================================

/// Dettmers asymmetric Normal-4-bit (NF4) quantile codebook in [-1.0, +1.0]:
///   - 7 negative quantiles (codes 0..6)
///   - Exact 0.0 (code 7)
///   - 8 positive quantiles (codes 8..15)
/// Pairing with a signed fp16 block scale `d` (choosing +d vs -d per 32-element block at promotion
/// time) unlocks both 7-neg/8-pos and 8-neg/7-pos asymmetry at zero extra metadata bytes.
inline constexpr float kPleInt4Lut[16] = {
    -1.00000000f, -0.69619280f, -0.52507305f, -0.39491749f,
    -0.28444138f, -0.18477343f, -0.09105004f,  0.00000000f,
     0.07958030f,  0.16093020f,  0.24611230f,  0.33791524f,
     0.44070983f,  0.56261700f,  0.72295684f,  1.00000000f,
};

inline constexpr int8_t kPleIq4NlCodebook[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

inline float ple_bf16_to_f32(uint16_t h) noexcept {
    const uint32_t bits = static_cast<uint32_t>(h) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline uint16_t ple_f32_to_bf16(float f) noexcept {
    uint32_t i = 0u;
    std::memcpy(&i, &f, sizeof(i));
    if ((i & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((i >> 16u) | 64u);
    i = (i + ((i >> 16u) & 1u) + 0x7FFFu) & 0xFFFF0000u;
    return static_cast<uint16_t>(i >> 16u);
}

/// Exact IEEE-754 binary16 -> binary32 conversion (bitwise identical to CUDA `__half2float`).
inline float ple_f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16u;
    const uint32_t exp  = (h >> 10u) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 127u - 14u;
            while ((m & 0x0400u) == 0u) {
                m <<= 1u;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (e << 23u) | (m << 13u);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13u);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23u) | (mant << 13u);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

/// Exact IEEE-754 binary32 -> binary16 round-to-nearest-even (clamping finite overflow to +/-65504).
inline uint16_t ple_f32_to_f16(float f) noexcept {
    uint32_t bits = 0u;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint16_t sign = static_cast<uint16_t>((bits >> 16u) & 0x8000u);
    const uint32_t absb = bits & 0x7FFFFFFFu;
    if (absb >= 0x7F800000u) {
        if (absb > 0x7F800000u) return static_cast<uint16_t>(sign | 0x7E00u);
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (absb >= 0x477FE000u) {
        // Clamp finite values past fp16 max to 65504.0f (0x7BFF) rather than Inf.
        return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    const int32_t exp = static_cast<int32_t>(absb >> 23u) - 127 + 15;
    uint32_t mant = absb & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return sign;
        mant |= 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        const uint32_t round_bit = 1u << (shift - 1u);
        const uint32_t sticky = mant & (round_bit - 1u);
        uint32_t res = mant >> shift;
        if ((mant & round_bit) && (sticky || (res & 1u))) ++res;
        return static_cast<uint16_t>(sign | res);
    }
    const uint32_t round_bit = 0x00001000u;
    const uint32_t sticky = mant & 0x00000FFFu;
    uint32_t res = mant >> 13u;
    if ((mant & round_bit) && (sticky || (res & 1u))) {
        ++res;
        if (res == 0x0400u) {
            res = 0u;
            const int32_t next_exp = exp + 1;
            if (next_exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
            return static_cast<uint16_t>(sign | (static_cast<uint32_t>(next_exp) << 10u));
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10u) | res);
}

/// Quantize one PLE row (`head_dim` FP32 values, multiple of 32) into compact split-header Q8_0:
///   bytes [0 .. head_dim)                  : `int8_t qs[head_dim]` (4B/8B aligned)
///   bytes [head_dim .. head_dim + 2*nblk)  : `uint16_t d_f16[nblk]` (IEEE-754 fp16 block scales)
inline void ple_quantize_row_q8_0(const float* src, uint32_t head_dim, uint8_t* dst) noexcept {
    const uint32_t nblk = head_dim >> 5u;
    int8_t* qs = reinterpret_cast<int8_t*>(dst);
    uint8_t* sc_bytes = dst + head_dim;
    const uint32_t sc_pad = ple_compact_scale_bytes(PleCompactMode::Q8_0, head_dim) - nblk * 2u;
    if (sc_pad > 0u) std::memset(sc_bytes + nblk * 2u, 0, sc_pad);

    for (uint32_t b = 0u; b < nblk; ++b) {
        const float* x = src + b * 32u;
        float amax = 0.0f;
        for (uint32_t j = 0u; j < 32u; ++j) {
            const float ax = std::fabs(x[j]);
            if (ax > amax) amax = ax;
        }
        const uint16_t d_h = ple_f32_to_f16(amax / 127.0f);
        const float d_eff = ple_f16_to_f32(d_h);
        const float inv_d = (d_eff > 0.0f) ? (1.0f / d_eff) : 0.0f;
        std::memcpy(sc_bytes + b * 2u, &d_h, sizeof(uint16_t));
        int8_t* qblk = qs + b * 32u;
        for (uint32_t j = 0u; j < 32u; ++j) {
            const float scaled = x[j] * inv_d;
            const long qv = std::lrintf(scaled);
            const int clamped = (qv < -127l) ? -127 : ((qv > 127l) ? 127 : static_cast<int>(qv));
            qblk[j] = static_cast<int8_t>(clamped);
        }
    }
}

/// Reference dequantizer for compact split-header Q8_0 (0-ULP bitwise identical to CUDA kernel).
inline void ple_dequantize_row_q8_0(const uint8_t* src, uint32_t head_dim, float* dst) noexcept {
    const uint32_t nblk = head_dim >> 5u;
    const int8_t* qs = reinterpret_cast<const int8_t*>(src);
    const uint8_t* sc_bytes = src + head_dim;
    for (uint32_t b = 0u; b < nblk; ++b) {
        uint16_t d_h = 0u;
        std::memcpy(&d_h, sc_bytes + b * 2u, sizeof(uint16_t));
        const float d = ple_f16_to_f32(d_h);
        const int8_t* qblk = qs + b * 32u;
        float* y = dst + b * 32u;
        for (uint32_t j = 0u; j < 32u; ++j) {
            y[j] = static_cast<float>(qblk[j]) * d;
        }
    }
}

namespace detail {

inline uint8_t ple_nf4_nearest_code(float u) noexcept {
    // 16-entry sorted kPleInt4Lut -> exact 4-step branchless binary search on midpoints.
    uint8_t best = 0u;
    float best_err = std::fabs(u - kPleInt4Lut[0]);
    for (uint8_t k = 1u; k < 16u; ++k) {
        const float err = std::fabs(u - kPleInt4Lut[k]);
        if (err < best_err) {
            best_err = err;
            best = k;
        }
    }
    return best;
}

}  // namespace detail

/// Quantize one PLE row (`head_dim` FP32 values, multiple of 32) into compact Int4-LUT (NF4):
///   bytes [0 .. head_dim/2)                  : packed 4-bit nibbles (elem 2i low, elem 2i+1 high)
///   bytes [head_dim/2 .. head_dim/2 + 2*nblk): signed IEEE-754 fp16 block scales `d_f16[nblk]`
/// Runs off-hot-path during promotion: evaluates both polarities (+d and -d) with 2 iterations of
/// closed-form Lloyd-Max MSE-optimal scale refinement (`d* = (x . c) / (c . c)`) per 32-elem block.
inline void ple_quantize_row_int4_lut(const float* src, uint32_t head_dim, uint8_t* dst) noexcept {
    const uint32_t nblk = head_dim >> 5u;
    const uint32_t qs_bytes = head_dim >> 1u;
    uint8_t* qs = dst;
    uint8_t* sc_bytes = dst + qs_bytes;
    const uint32_t sc_pad = ple_compact_scale_bytes(PleCompactMode::Int4Lut, head_dim) - nblk * 2u;
    if (sc_pad > 0u) std::memset(sc_bytes + nblk * 2u, 0, sc_pad);

    for (uint32_t b = 0u; b < nblk; ++b) {
        const float* x = src + b * 32u;
        float amax = 0.0f;
        for (uint32_t j = 0u; j < 32u; ++j) {
            const float ax = std::fabs(x[j]);
            if (ax > amax) amax = ax;
        }
        if (amax == 0.0f) {
            const uint16_t zero_h = 0u;
            std::memcpy(sc_bytes + b * 2u, &zero_h, sizeof(uint16_t));
            // Code 7 is exact 0.0 in kPleInt4Lut -> 0x77 packs two zeros per byte.
            std::memset(qs + b * 16u, 0x77, 16u);
            continue;
        }

        uint16_t best_dh = 0u;
        uint8_t best_codes[32]{};
        double best_mse = std::numeric_limits<double>::infinity();

        // Try both scale polarities (+1 and -1) and two initial scale seeds (1.0*amax and 0.85*amax)
        // so single-outlier blocks don't crush the remaining 31 elements into center bins.
        constexpr float kInitSeeds[2] = {1.0f, 0.85f};
        for (int sgn = 0; sgn < 2; ++sgn) {
            const float sign_mul = (sgn == 0) ? 1.0f : -1.0f;
            for (int si = 0; si < 2; ++si) {
                float d = sign_mul * amax * kInitSeeds[si];
                uint8_t codes[32]{};
                for (int iter = 0; iter < 3; ++iter) {
                    const float inv_d = (d != 0.0f) ? (1.0f / d) : 0.0f;
                    double num = 0.0;
                    double den = 0.0;
                    for (uint32_t j = 0u; j < 32u; ++j) {
                        const uint8_t c = detail::ple_nf4_nearest_code(x[j] * inv_d);
                        codes[j] = c;
                        const double lv = static_cast<double>(kPleInt4Lut[c]);
                        num += static_cast<double>(x[j]) * lv;
                        den += lv * lv;
                    }
                    if (den > 1e-18) {
                        const float d_opt = static_cast<float>(num / den);
                        if (std::isfinite(d_opt) && std::fabs(d_opt) > 1e-12f) d = d_opt;
                    }
                }
                const uint16_t dh = ple_f32_to_f16(d);
                const float d_eff = ple_f16_to_f32(dh);
                const float inv_eff = (d_eff != 0.0f) ? (1.0f / d_eff) : 0.0f;
                double mse = 0.0;
                for (uint32_t j = 0u; j < 32u; ++j) {
                    const uint8_t c = (inv_eff != 0.0f) ? detail::ple_nf4_nearest_code(x[j] * inv_eff) : 7u;
                    codes[j] = c;
                    const double err = static_cast<double>(x[j]) - static_cast<double>(kPleInt4Lut[c] * d_eff);
                    mse += err * err;
                }
                if (mse < best_mse) {
                    best_mse = mse;
                    best_dh = dh;
                    std::memcpy(best_codes, codes, 32u);
                }
            }
        }

        std::memcpy(sc_bytes + b * 2u, &best_dh, sizeof(uint16_t));
        uint8_t* qblk = qs + b * 16u;
        for (uint32_t j = 0u; j < 16u; ++j) {
            qblk[j] = static_cast<uint8_t>((best_codes[2u * j] & 0x0Fu) | ((best_codes[2u * j + 1u] & 0x0Fu) << 4u));
        }
    }
}

/// Reference dequantizer for compact Int4-LUT (NF4) (0-ULP bitwise identical to CUDA kernel).
inline void ple_dequantize_row_int4_lut(const uint8_t* src, uint32_t head_dim, float* dst) noexcept {
    const uint32_t nblk = head_dim >> 5u;
    const uint8_t* sc_bytes = src + (head_dim >> 1u);
    for (uint32_t b = 0u; b < nblk; ++b) {
        uint16_t d_h = 0u;
        std::memcpy(&d_h, sc_bytes + b * 2u, sizeof(uint16_t));
        const float d = ple_f16_to_f32(d_h);
        const uint8_t* qblk = src + b * 16u;
        float* y = dst + b * 32u;
        for (uint32_t j = 0u; j < 16u; ++j) {
            const uint8_t byte = qblk[j];
            y[2u * j]      = kPleInt4Lut[byte & 0x0Fu] * d;
            y[2u * j + 1u] = kPleInt4Lut[byte >> 4u] * d;
        }
    }
}

/// Decode one host UVA row (`BF16`, `GGML Q8_0`, or `GGML IQ4_NL`) to FP32.
inline void ple_decode_host_row_f32(const uint8_t* host_row, PleHostTableFormat fmt,
                                    uint32_t head_dim, float* out_f32) noexcept {
    if (fmt == PleHostTableFormat::BF16) {
        for (uint32_t j = 0u; j < head_dim; ++j) {
            uint16_t bf = 0u;
            std::memcpy(&bf, host_row + static_cast<size_t>(j) * 2u, sizeof(uint16_t));
            out_f32[j] = ple_bf16_to_f32(bf);
        }
        return;
    }
    const uint32_t nblk = head_dim >> 5u;
    if (fmt == PleHostTableFormat::GGML_Q8_0) {
        for (uint32_t b = 0u; b < nblk; ++b) {
            const uint8_t* blk = host_row + static_cast<size_t>(b) * 34u;
            uint16_t d_h = 0u;
            std::memcpy(&d_h, blk, sizeof(uint16_t));
            const float d = ple_f16_to_f32(d_h);
            for (uint32_t j = 0u; j < 32u; ++j) {
                out_f32[b * 32u + j] = static_cast<float>(static_cast<int8_t>(blk[2u + j])) * d;
            }
        }
        return;
    }
    // GGML_IQ4_NL (split-half nibble order: j and j + 16)
    for (uint32_t b = 0u; b < nblk; ++b) {
        const uint8_t* blk = host_row + static_cast<size_t>(b) * 18u;
        uint16_t d_h = 0u;
        std::memcpy(&d_h, blk, sizeof(uint16_t));
        const float d = ple_f16_to_f32(d_h);
        const uint8_t* qs = blk + 2u;
        for (uint32_t j = 0u; j < 16u; ++j) {
            out_f32[b * 32u + j]       = d * static_cast<float>(kPleIq4NlCodebook[qs[j] & 0x0Fu]);
            out_f32[b * 32u + j + 16u] = d * static_cast<float>(kPleIq4NlCodebook[qs[j] >> 4u]);
        }
    }
}

/// Encode one host table row directly into compact VRAM pool row bytes (`BF16`, `Q8_0`, or `Int4-LUT`).
inline void ple_encode_host_row_to_compact(const uint8_t* host_row, PleHostTableFormat host_fmt,
                                           PleCompactMode vram_mode, uint32_t head_dim,
                                           uint8_t* dst_compact) noexcept {
    if (vram_mode == PleCompactMode::Off) {
        if (host_fmt == PleHostTableFormat::BF16) {
            std::memcpy(dst_compact, host_row, static_cast<size_t>(head_dim) * 2u);
            return;
        }
    }
    // Stack buffer covers head_dim up to 512 cleanly without heap allocation.
    float tmp[512];
    std::vector<float> heap_tmp;
    float* fbuf = tmp;
    if (head_dim > 512u) {
        heap_tmp.resize(head_dim);
        fbuf = heap_tmp.data();
    }
    ple_decode_host_row_f32(host_row, host_fmt, head_dim, fbuf);
    if (vram_mode == PleCompactMode::Q8_0) {
        ple_quantize_row_q8_0(fbuf, head_dim, dst_compact);
    } else if (vram_mode == PleCompactMode::Int4Lut) {
        ple_quantize_row_int4_lut(fbuf, head_dim, dst_compact);
    } else {
        for (uint32_t j = 0u; j < head_dim; ++j) {
            const uint16_t bf = ple_f32_to_bf16(fbuf[j]);
            std::memcpy(dst_compact + static_cast<size_t>(j) * 2u, &bf, sizeof(uint16_t));
        }
    }
}

// =================================================================================================
// 5. 4-GPU BAR1-P2P Hop-Mask Policy & Sharded Routing Planner (Host-Testable Without GPUs)
// =================================================================================================

/// Exact `STRATA_P2P_HOP_MASK` pair check matching `StageHopRegistry::pair_allowed_by_mask`:
///   - `peer_no_p2p`: blocks all peers unconditionally.
///   - `mask == 0` (when set): blocks all peers (fail-closed local-shard only).
///   - Adjacent hop `k`: requires bit `k`.
///   - Stage 0 <-> Last stage (`n_stages >= 3`): requires bit 3 (`0x8`, GroupMtp hop).
///   - Non-adjacent interior pair `i <-> j`: requires every hop bit in `[min(i,j), max(i,j))`.
///   - Example on 4 GPUs `{0,1,2,3}` from primary `0`:
///     - `mask=0x0` -> `{0}` (1 local shard; GPUs 1,2,3 fail-closed)
///     - `mask=0x3` -> `{0,1,2}` (3 BAR1-P2P shards; chipset GPU3 fail-closed)
///     - `mask=0xF` -> `{0,1,2,3}` (all 4 BAR1-P2P shards active)
inline bool ple_hop_mask_allows_pair(const std::vector<int>& ordered_stage_devs,
                                     int src_dev, int dst_dev,
                                     bool p2p_hop_mask_set, uint32_t p2p_hop_mask,
                                     bool peer_no_p2p,
                                     bool allow_when_unset = true) noexcept {
    if (src_dev < 0 || dst_dev < 0) return false;
    if (src_dev == dst_dev) return true;
    if (peer_no_p2p) return false;
    if (!p2p_hop_mask_set) return allow_when_unset;
    if (p2p_hop_mask == 0u) return false;

    int i_src = -1;
    int i_dst = -1;
    for (size_t i = 0; i < ordered_stage_devs.size(); ++i) {
        if (ordered_stage_devs[i] == src_dev && i_src < 0) i_src = static_cast<int>(i);
        if (ordered_stage_devs[i] == dst_dev && i_dst < 0) i_dst = static_cast<int>(i);
    }
    if (i_src < 0 || i_dst < 0 || i_src == i_dst) return false;
    const int lo = std::min(i_src, i_dst);
    const int hi = std::max(i_src, i_dst);
    if (ordered_stage_devs.size() >= 3u && lo == 0 && hi == static_cast<int>(ordered_stage_devs.size()) - 1) {
        return (p2p_hop_mask & (1u << 3u)) != 0u;
    }
    for (int h = lo; h < hi; ++h) {
        if (h >= 32 || (p2p_hop_mask & (1u << static_cast<uint32_t>(h))) == 0u) return false;
    }
    return true;
}

struct PleShardedRoutePlan {
    int                primary_device = 0;
    PleCompactMode     mode = PleCompactMode::Off;
    uint32_t           head_dim = 128u;
    uint32_t           rb_dev = 256u;
    uint64_t           n_rows = 0ull;
    std::vector<int>   active_shards;      // Shard 0 is always primary_device; shards 1..S-1 are P2P peers
    std::vector<int>   blocked_devices;    // Non-P2P GPUs safely excluded (zero Xid 31)
    uint32_t           n_shards = 0u;
    uint8_t            shard_pow2 = 0u;
    PleFastDiv32       shard_div{};
    uint64_t           local_n_rows = 0ull;
    uint32_t           n_sets_per_shard = 0u;
    PleFastDiv32       set_div{};
    uint64_t           slots_per_shard = 0ull;
    uint64_t           total_slots = 0ull;
    uint64_t           pool_bytes_per_shard = 0ull;
    uint64_t           tag_bytes_per_shard = 0ull;
    uint64_t           vram_bytes_per_shard = 0ull;
    uint64_t           total_vram_bytes = 0ull;
    double             table_coverage_frac = 0.0;
    double             capacity_vs_bf16 = 0.0;
    bool               bijective_ok = false;
};

/// Plan 4-GPU sharded compressed PLE topology with strict fail-closed non-P2P filtering.
template <typename CanPeerFn>
inline PleShardedRoutePlan plan_ple_sharded_topology(
    const std::vector<int>& stage_devices,
    int primary_ple_device,
    uint64_t total_budget_mib,
    uint64_t explicit_per_gpu_mib,
    bool distributed,
    PleCompactMode mode,
    uint32_t head_dim,
    uint64_t n_rows,
    bool p2p_hop_mask_set,
    uint32_t p2p_hop_mask,
    bool peer_no_p2p,
    CanPeerFn&& can_peer_fn) {
    PleShardedRoutePlan plan{};
    plan.primary_device = primary_ple_device;
    plan.mode = mode;
    plan.head_dim = head_dim;
    plan.rb_dev = ple_compact_row_stride_dev(mode, head_dim);
    plan.n_rows = n_rows;

    std::vector<int> ordered;
    ordered.push_back(primary_ple_device);
    for (int d : stage_devices) {
        if (d >= 0 && std::find(ordered.begin(), ordered.end(), d) == ordered.end()) {
            ordered.push_back(d);
        }
    }
    if (ordered.size() > kPleCompactMaxShards) ordered.resize(kPleCompactMaxShards);

    plan.active_shards.push_back(primary_ple_device);
    if (distributed) {
        for (size_t i = 1; i < ordered.size(); ++i) {
            const int peer = ordered[i];
            const bool mask_ok = ple_hop_mask_allows_pair(
                ordered, primary_ple_device, peer, p2p_hop_mask_set, p2p_hop_mask, peer_no_p2p);
            if (mask_ok && can_peer_fn(primary_ple_device, peer)) {
                plan.active_shards.push_back(peer);
            } else {
                plan.blocked_devices.push_back(peer);
            }
        }
    } else {
        for (size_t i = 1; i < ordered.size(); ++i) {
            plan.blocked_devices.push_back(ordered[i]);
        }
    }

    plan.n_shards = static_cast<uint32_t>(plan.active_shards.size());
    plan.shard_div = ple_make_fast_div32(plan.n_shards);
    plan.shard_pow2 = 0u;
    if (plan.n_shards > 1u && (plan.n_shards & (plan.n_shards - 1u)) == 0u) {
        uint8_t p = 0u;
        for (uint32_t v = plan.n_shards; v > 1u; v >>= 1u) ++p;
        plan.shard_pow2 = p;
    }

    const uint64_t per_gpu_mib = ple_compact_resolve_per_gpu_mib(
        total_budget_mib, explicit_per_gpu_mib, static_cast<int>(plan.n_shards), distributed);
    const uint64_t per_gpu_bytes = per_gpu_mib * (1024ull * 1024ull);

    plan.local_n_rows = (n_rows + static_cast<uint64_t>(plan.n_shards) - 1ull) / static_cast<uint64_t>(plan.n_shards);
    plan.n_sets_per_shard = ple_compact_select_n_sets(per_gpu_bytes, mode, head_dim, plan.local_n_rows);
    plan.bijective_ok = (plan.n_sets_per_shard > 0u);
    if (!plan.bijective_ok) return plan;

    plan.set_div = ple_make_fast_div32(plan.n_sets_per_shard);
    plan.slots_per_shard = static_cast<uint64_t>(kPleCompactWays) * static_cast<uint64_t>(plan.n_sets_per_shard);
    plan.total_slots = plan.slots_per_shard * static_cast<uint64_t>(plan.n_shards);
    plan.pool_bytes_per_shard = plan.slots_per_shard * static_cast<uint64_t>(plan.rb_dev);
    plan.tag_bytes_per_shard = static_cast<uint64_t>(plan.n_sets_per_shard) * sizeof(uint32_t);
    plan.vram_bytes_per_shard = plan.pool_bytes_per_shard + plan.tag_bytes_per_shard;
    plan.total_vram_bytes = plan.vram_bytes_per_shard * static_cast<uint64_t>(plan.n_shards);
    plan.table_coverage_frac = n_rows > 0ull ? static_cast<double>(plan.total_slots) / static_cast<double>(n_rows) : 0.0;

    // Compare total slots vs BF16 inside the identical per-GPU VRAM budget.
    const uint64_t bf16_set_bytes = static_cast<uint64_t>(kPleCompactWays) * static_cast<uint64_t>(head_dim * 2u) + sizeof(uint32_t);
    const uint64_t bf16_slots = (per_gpu_bytes / bf16_set_bytes) * static_cast<uint64_t>(kPleCompactWays) * static_cast<uint64_t>(plan.n_shards);
    plan.capacity_vs_bf16 = bf16_slots > 0ull ? static_cast<double>(plan.total_slots) / static_cast<double>(bf16_slots) : 0.0;
    return plan;
}

/// Deterministic O(1) row-to-shard router (matches CUDA kernel bit-for-bit).
inline constexpr void ple_sharded_route_row(uint32_t global_row, uint32_t n_shards, uint8_t shard_pow2,
                                            const PleFastDiv32& shard_div,
                                            uint32_t& shard_out, uint32_t& local_row_out) noexcept {
    if (n_shards <= 1u) {
        shard_out = 0u;
        local_row_out = global_row;
    } else if (shard_pow2 > 0u) {
        shard_out = global_row & ((1u << shard_pow2) - 1u);
        local_row_out = global_row >> shard_pow2;
    } else {
        ple_fast_divmod32(global_row, shard_div, local_row_out, shard_out);
    }
}

// =================================================================================================
// 6. Non-Power-of-Two 4-Way Set-Associative Host Shard Directory (CLOCK + Bigram Priority + Bloom)
// =================================================================================================

struct PleCompactPromoteItem {
    uint32_t global_row_id = 0u;
    uint32_t local_row_id  = 0u;
    uint32_t shard         = 0u;
    uint32_t set           = 0u;
    uint8_t  way           = 0u;
    uint32_t new_tag4      = kPleCompactEmptyTag4;
};

class PleCompactShardDir {
public:
    bool init(uint32_t n_sets, uint64_t local_n_rows, uint64_t local_bigram_end,
              uint32_t bloom_bits = kPleCompactBloomBits) {
        if (!ple_compact_bijective_ok(local_n_rows, n_sets)) return false;
        n_sets_ = n_sets;
        set_div_ = ple_make_fast_div32(n_sets);
        local_n_rows_ = local_n_rows;
        local_bigram_end_ = local_bigram_end;
        // Force bloom_bits to a power of 2 >= 64.
        uint32_t bb = 64u;
        while (bb < bloom_bits && bb < (1u << 28u)) bb <<= 1u;
        bloom_mask_ = bb - 1u;
        tag4_.assign(n_sets_, kPleCompactEmptyTag4);
        clock_bits_.assign(n_sets_, 0u);
        hand_.assign(n_sets_, 0u);
        bloom_.assign((static_cast<size_t>(bloom_mask_) + 64u) >> 6u, 0ull);
        bloom_inserts_ = 0ull;
        resident_count_ = 0ull;
        hits_ = 0ull;
        misses_ = 0ull;
        promotions_ = 0ull;
        evictions_ = 0ull;
        return true;
    }

    bool ready() const noexcept { return n_sets_ > 0u && !tag4_.empty(); }
    uint32_t n_sets() const noexcept { return n_sets_; }
    const PleFastDiv32& set_div() const noexcept { return set_div_; }
    const uint32_t* tag4_data() const noexcept { return tag4_.data(); }
    uint64_t resident_count() const noexcept { return resident_count_; }
    uint64_t hits() const noexcept { return hits_; }
    uint64_t misses() const noexcept { return misses_; }
    uint64_t promotions() const noexcept { return promotions_; }
    uint64_t evictions() const noexcept { return evictions_; }

    void decompose(uint32_t local_row, uint32_t& set_out, uint8_t& tag_out) const noexcept {
        uint32_t q = 0u, r = 0u;
        ple_fast_divmod32(local_row, set_div_, q, r);
        set_out = r;
        tag_out = static_cast<uint8_t>(q & 0xFFu);
    }

    int lookup_way(uint32_t local_row) const noexcept {
        if (!ready() || static_cast<uint64_t>(local_row) >= local_n_rows_) return -1;
        uint32_t s = 0u;
        uint8_t t = 0u;
        decompose(local_row, s, t);
        return ple_compact_find_way(tag4_[s], t);
    }

    /// Touch or admit a row (`consider_miss`); returns true iff a promotion item should be installed.
    bool consider_miss(uint32_t global_row, uint32_t local_row, uint32_t shard,
                       PleCompactPromoteItem& out, bool force_admit = false) noexcept {
        if (!ready() || static_cast<uint64_t>(local_row) >= local_n_rows_) return false;
        uint32_t s = 0u;
        uint8_t t = 0u;
        decompose(local_row, s, t);
        const uint32_t cur_t4 = tag4_[s];
        const int hit_way = ple_compact_find_way(cur_t4, t);
        if (hit_way >= 0) {
            ++hits_;
            const uint8_t c = get_clock(s, static_cast<uint32_t>(hit_way));
            if (c < 3u) set_clock(s, static_cast<uint32_t>(hit_way), static_cast<uint8_t>(c + 1u));
            return false;
        }
        ++misses_;
        const bool is_hot_bigram = static_cast<uint64_t>(local_row) < local_bigram_end_;
        const int empty_way = ple_compact_find_way(cur_t4, kPleCompactEmptyTag);
        // Only apply TinyLFU Bloom admission gate when the 4-way set is full (eviction protection).
        // Empty ways fill immediately with clock=0 (first victim if hotter rows arrive) so cold VRAM
        // slots are never left idle while warming up.
        if (empty_way < 0 && !force_admit && !is_hot_bigram && !bloom_test_and_set(local_row)) {
            return false;
        }
        const uint8_t init_clk = is_hot_bigram ? 3u : ((empty_way >= 0 && !force_admit) ? 0u : 1u);
        uint32_t victim_way = 0u;
        if (empty_way >= 0) {
            victim_way = static_cast<uint32_t>(empty_way);
            ++resident_count_;
        } else {
            uint32_t h = hand_[s] & 3u;
            for (int iter = 0; iter < 16; ++iter) {
                const uint8_t c = get_clock(s, h);
                if (c == 0u) {
                    victim_way = h;
                    hand_[s] = static_cast<uint8_t>((h + 1u) & 3u);
                    break;
                }
                set_clock(s, h, static_cast<uint8_t>(c - 1u));
                h = (h + 1u) & 3u;
            }
            ++evictions_;
        }
        const uint32_t next_t4 = ple_compact_set_way_tag(cur_t4, victim_way, t);
        tag4_[s] = next_t4;
        set_clock(s, victim_way, init_clk);
        ++promotions_;
        out.global_row_id = global_row;
        out.local_row_id = local_row;
        out.shard = shard;
        out.set = s;
        out.way = static_cast<uint8_t>(victim_way);
        out.new_tag4 = next_t4;
        return true;
    }

private:
    uint8_t get_clock(uint32_t set, uint32_t way) const noexcept {
        return static_cast<uint8_t>((clock_bits_[set] >> ((way & 3u) << 1u)) & 3u);
    }
    void set_clock(uint32_t set, uint32_t way, uint8_t val) noexcept {
        const uint32_t shift = (way & 3u) << 1u;
        clock_bits_[set] = static_cast<uint8_t>((clock_bits_[set] & ~(3u << shift)) | ((val & 3u) << shift));
    }
    bool bloom_test_and_set(uint32_t row_id) noexcept {
        if (bloom_inserts_ >= (static_cast<uint64_t>(bloom_mask_) + 1ull) / 2ull) {
            std::fill(bloom_.begin(), bloom_.end(), 0ull);
            bloom_inserts_ = 0ull;
        }
        uint64_t h1 = static_cast<uint64_t>(row_id) * 0x9E3779B97F4A7C15ull;
        h1 ^= h1 >> 30u;
        h1 *= 0xBF58476D1CE4E5B9ull;
        h1 ^= h1 >> 27u;
        uint64_t h2 = (h1 ^ 0x94D049BB133111EBull) * 0x2545F4914F6CDD1Dull;
        h2 ^= h2 >> 31u;
        const uint32_t b1 = static_cast<uint32_t>(h1) & bloom_mask_;
        const uint32_t b2 = static_cast<uint32_t>(h2) & bloom_mask_;
        const uint64_t m1 = 1ull << (b1 & 63u);
        const uint64_t m2 = 1ull << (b2 & 63u);
        const bool hit = ((bloom_[b1 >> 6u] & m1) != 0ull) && ((bloom_[b2 >> 6u] & m2) != 0ull);
        if (!hit) {
            bloom_[b1 >> 6u] |= m1;
            bloom_[b2 >> 6u] |= m2;
            ++bloom_inserts_;
        }
        return hit;
    }

    uint32_t n_sets_ = 0u;
    PleFastDiv32 set_div_{};
    uint64_t local_n_rows_ = 0ull;
    uint64_t local_bigram_end_ = 0ull;
    uint32_t bloom_mask_ = 0u;
    uint64_t bloom_inserts_ = 0ull;
    uint64_t resident_count_ = 0ull;
    uint64_t hits_ = 0ull;
    uint64_t misses_ = 0ull;
    uint64_t promotions_ = 0ull;
    uint64_t evictions_ = 0ull;
    std::vector<uint32_t> tag4_;
    std::vector<uint8_t>  clock_bits_;
    std::vector<uint8_t>  hand_;
    std::vector<uint64_t> bloom_;
};

// =================================================================================================
// 7. CUDA Device Descriptor, Reference CPU Gather Emulation & Runtime Sidecar API
// =================================================================================================

namespace cuda {

struct PleShardedShardDev {
    const uint32_t* tag4         = nullptr;  // [n_sets] packed 4x uint8 quotient tags (0xFF = empty)
    const uint8_t*  vram_pool    = nullptr;  // [4 * n_sets * rb_dev] compressed rows on this GPU
    uint32_t        n_sets       = 0u;       // exact set count (non-pow2 supported via div_mul/div_sh)
    uint32_t        div_mul      = 0u;       // Granlund-Montgomery multiplier for n_sets
    uint32_t        div_sh       = 0u;       // Granlund-Montgomery shift for n_sets
    int             device       = -1;       // CUDA device ID owning this shard
    uint8_t         p2p_readable = 0u;       // 1 iff executing GPU may read directly (local or BAR1-P2P)
    uint8_t         _pad[3]      = {};
};

struct PleShardedDevDesc {
    const uint8_t*    host_uva_ple  = nullptr;  // [n_rows * rb_host] UVA fallback table
    uint32_t*         miss_ring     = nullptr;  // [65536] mapped pinned host miss ring (optional)
    uint32_t*         miss_head     = nullptr;  // [1] GPU-VRAM monotonic atomic counter
    uint64_t          n_rows        = 0ull;
    uint32_t          rb_dev        = 0u;       // 256 (BF16), 136 (Q8_0), 72 (Int4-LUT) @ head_dim=128
    uint32_t          rb_host       = 0u;       // host row bytes matching host_fmt
    uint32_t          head_dim      = 128u;     // PLE_HEAD_DIM (128 q4_lite, 160 flash_next)
    uint32_t          shard_div_mul = 0u;       // Granlund-Montgomery multiplier for n_shards
    uint32_t          shard_div_sh  = 0u;       // Granlund-Montgomery shift for n_shards
    uint8_t           vram_mode     = 0u;       // 0=BF16, 1=Q8_0, 2=Int4-LUT
    uint8_t           host_fmt      = 0u;       // 0=BF16, 1=GGML_Q8_0, 2=GGML_IQ4_NL
    uint8_t           n_shards      = 1u;       // 1..8 active shards
    uint8_t           shard_pow2    = 0u;       // log2(n_shards) if power of two > 1, else 0
    PleShardedShardDev shards[kPleCompactMaxShards] = {};
};

/// Vectorized 0-reg-spill Q8_0 sharded gather + dequant kernel dispatch (CUDA-Graph-capture safe).
void ple_gather_q8_0_sharded_agx(const uint32_t* row_ids, int64_t n_total_rows,
                                 const PleShardedDevDesc& cache, float* out_fp32, void* stream) noexcept;

/// Vectorized 0-reg-spill Int4-LUT (NF4) sharded gather + dequant kernel dispatch (CUDA-Graph-capture safe).
void ple_gather_int4_sharded_agx(const uint32_t* row_ids, int64_t n_total_rows,
                                 const PleShardedDevDesc& cache, float* out_fp32, void* stream) noexcept;

/// Mode-dispatching wrapper selecting Q8_0 (mode=1) or Int4-LUT (mode=2) sharded gather kernel.
void ple_gather_sharded_compressed_agx(const uint32_t* row_ids, int64_t n_total_rows,
                                       const PleShardedDevDesc& cache, float* out_fp32, void* stream) noexcept;

/// Vectorized promoter install kernel (supports 136B Q8_0 and 72B Int4-LUT rows, __threadfence_system
/// visibility before tag4 publish for safe BAR1-P2P reads).
void ple_install_promoted_compact_agx(const uint8_t* d_prom_rows, const uint32_t* d_prom_set,
                                      const uint8_t* d_prom_way, const uint32_t* d_prom_tag4,
                                      uint8_t* d_vram_pool, uint32_t* d_tag4,
                                      uint32_t rb_dev, uint32_t count, void* stream) noexcept;

}  // namespace cuda

/// Exact host-side CPU emulation of `ple_gather_{q8_0,int4}_sharded_agx_kernel`:
/// verifies routing, SWAR quotient lookup, non-P2P fail-closed fallback (never touching non-P2P shard
/// pointers), OOB zero-fill, and 0-ULP dequant parity offline without GPUs.
struct PleShardedCpuGatherStats {
    uint64_t vram_hits          = 0ull;
    uint64_t uva_misses         = 0ull;
    uint64_t non_p2p_fallbacks  = 0ull;
    uint64_t oob_rows           = 0ull;
    uint64_t shard_hits[kPleCompactMaxShards] = {};
};

inline void ple_gather_sharded_compressed_cpu_ref(
    const uint32_t* row_ids, int64_t n_total_rows,
    const cuda::PleShardedDevDesc& c, float* out_fp32,
    PleShardedCpuGatherStats* stats = nullptr) noexcept {
    if (stats) *stats = PleShardedCpuGatherStats{};
    if (n_total_rows <= 0 || row_ids == nullptr || out_fp32 == nullptr || c.head_dim == 0u) return;

    const PleFastDiv32 sdiv{c.n_shards, c.shard_div_mul, c.shard_div_sh};
    const PleCompactMode mode = static_cast<PleCompactMode>(c.vram_mode);
    const PleHostTableFormat hfmt = static_cast<PleHostTableFormat>(c.host_fmt);

    for (int64_t idx = 0; idx < n_total_rows; ++idx) {
        const uint32_t r = row_ids[idx];
        float* dst = out_fp32 + static_cast<size_t>(idx) * static_cast<size_t>(c.head_dim);
        if (static_cast<uint64_t>(r) >= c.n_rows) {
            std::memset(dst, 0, static_cast<size_t>(c.head_dim) * sizeof(float));
            if (stats) ++stats->oob_rows;
            continue;
        }
        uint32_t shard = 0u, local_r = r;
        ple_sharded_route_row(r, c.n_shards, c.shard_pow2, sdiv, shard, local_r);
        const auto& sd = c.shards[shard < kPleCompactMaxShards ? shard : 0u];
        bool hit = false;
        const uint8_t* src_vram = nullptr;
        if (sd.p2p_readable != 0u && sd.tag4 != nullptr && sd.vram_pool != nullptr && sd.n_sets > 0u) {
            const PleFastDiv32 dset{sd.n_sets, sd.div_mul, sd.div_sh};
            uint32_t q = 0u, set = 0u;
            ple_fast_divmod32(local_r, dset, q, set);
            const uint8_t tag = static_cast<uint8_t>(q & 0xFFu);
            const int way = ple_compact_find_way(sd.tag4[set], tag);
            if (way >= 0) {
                const size_t slot = (static_cast<size_t>(set) << 2u) | static_cast<size_t>(way);
                src_vram = sd.vram_pool + slot * static_cast<size_t>(c.rb_dev);
                hit = true;
            }
        } else {
            if (stats) ++stats->non_p2p_fallbacks;
        }

        if (hit && src_vram != nullptr) {
            if (stats) {
                ++stats->vram_hits;
                if (shard < kPleCompactMaxShards) ++stats->shard_hits[shard];
            }
            if (mode == PleCompactMode::Q8_0) {
                ple_dequantize_row_q8_0(src_vram, c.head_dim, dst);
            } else if (mode == PleCompactMode::Int4Lut) {
                ple_dequantize_row_int4_lut(src_vram, c.head_dim, dst);
            } else {
                ple_decode_host_row_f32(src_vram, PleHostTableFormat::BF16, c.head_dim, dst);
            }
        } else {
            if (stats) ++stats->uva_misses;
            const uint8_t* hrow = c.host_uva_ple + static_cast<size_t>(r) * static_cast<size_t>(c.rb_host);
            ple_decode_host_row_f32(hrow, hfmt, c.head_dim, dst);
            if (sd.p2p_readable != 0u && c.miss_head != nullptr && c.miss_ring != nullptr) {
                const uint32_t pos = ((*c.miss_head)++) & (kPleCompactMissRingCap - 1u);
                c.miss_ring[pos] = r;
            }
        }
    }
}

/// Distributed 4-GPU Sharded Compressed VRAM-Resident PLE Cache runtime controller.
/// Implemented in `engine/src/agx/cuda/ple_sharded_compressed_agx.cu` with strict Anti-Xid
/// `OnDevice(d)` `cudaDeviceSynchronize()` teardown and CUDA-Graph-capture safety.
class ShardedCompressedPleCache {
public:
    ShardedCompressedPleCache();
    ~ShardedCompressedPleCache();
    ShardedCompressedPleCache(const ShardedCompressedPleCache&) = delete;
    ShardedCompressedPleCache& operator=(const ShardedCompressedPleCache&) = delete;

    struct InitOptions {
        std::vector<int>   stage_devices;
        int                primary_ple_device = 0;
        uint64_t           total_budget_mib = kPleCompactDefaultMib;
        uint64_t           explicit_per_gpu_mib = 0ull;
        bool               distributed = true;
        uint64_t           ple_raw_dev_bytes = 0ull;
        uint64_t           min_free_headroom_bytes = uint64_t(768) << 20u;
        uint32_t           head_dim = 128u;
        uint64_t           bigram_end = 0ull;
        const uint8_t*     host_raw_table = nullptr;
        uint64_t           n_rows = 0ull;
        PleHostTableFormat host_fmt = PleHostTableFormat::BF16;
        PleCompactMode     compact_mode = PleCompactMode::Q8_0;
    };

    bool init(const InitOptions& opts, std::string& err);
    void shutdown();

    bool active() const noexcept;
    PleCompactMode mode() const noexcept;
    const cuda::PleShardedDevDesc& dev_desc() const noexcept;
    int shard_count() const noexcept;
    uint64_t total_slots() const noexcept;
    uint64_t total_vram_bytes() const noexcept;
    uint64_t per_gpu_vram_bytes(int device) const noexcept;

    /// Inter-batch install of quantized promoted rows (capture-safe no-op during CUDA graph capture).
    void maybe_install_promoted(void* primary_stream) noexcept;

    /// Synchronously quantize & install initial hot rows across active shards at boot.
    size_t prewarm_rows(const uint32_t* row_ids, size_t n_rows_in, void* stream);

    std::string telemetry_summary() const;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

// ---- Thin runtime sidecar hooks invoked by native_head_ple_agx.cpp & verify_agx.cpp ----
bool ple_compact_boot_init_agx(const std::vector<int>& stage_devices, int primary_ple_dev,
                               const uint8_t* host_raw_table, uint64_t n_rows, uint32_t head_dim,
                               uint64_t bigram_end, int64_t prefill_chunk,
                               PleHostTableFormat host_fmt,
                               std::string& summary, std::string& err);
void ple_compact_shutdown_agx() noexcept;
bool ple_compact_active_agx() noexcept;
bool ple_compact_gather_agx(const uint32_t* d_row_ids, int64_t n_total_rows,
                            float* d_ple_out, void* stream) noexcept;
void ple_compact_maybe_install_agx(void* primary_stream) noexcept;

}  // namespace strata::agx
