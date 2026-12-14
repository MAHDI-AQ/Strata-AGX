#pragma once
// Phase 1A GDN State Compression (STRATA_GDN_PARK_BF16_LZ4, opt-in default 0, under STRATA_Q4_OPT):
// - Keeps conv4 (2.8125 MiB) EXACT FP32 always.
// - Mode 1 (BF16 + Exp-Split LZ4):
//     * FP32 -> BF16 via stateless Philox-4x32-10 Stochastic Rounding (SR) for mutable leaves
//       (seeded by session_hash, turn_seq, layer_id, elem_idx -> unbiased E[SR(x)] = x, prevents RNE decay-stall),
//       or RNE for write-once immutable base_cache_.
//     * Exponent-Split (#909 audit fix):
//         exp8        = (bf16 >> 7) & 0xFF
//         sign1_mant7 = ((bf16 >> 8) & 0x80) | (bf16 & 0x7F)
//       Then LZ4-fast block compress each plane.
// - Mode 2 (Lossless FP32 Exp-Split + LZ4, ~43 MiB):
//     * Automatic KL=0.0 fallback if drift is detected, if STRATA_GDN_PARK_BF16_LZ4=2, or if requested.
// - Hard-bans Block-FP8 (STRATA_GDN_PARK_FP8=0 permanently).
// - Tracks mutation_gen so unmutated cold leaves are NEVER re-quantized.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace strata::core {

enum class GdnCompressMode : uint8_t {
    None            = 0,  // Raw FP32 (default when STRATA_GDN_PARK_BF16_LZ4=0)
    Bf16ExpSplitLz4 = 1,  // BF16 (Philox SR or RNE) + Exp-Split (exp8 || sign1_mant7) + LZ4; conv4 exact FP32
    Fp32ExpSplitLz4 = 2,  // Lossless FP32 4-plane Exp-Split + LZ4 (KL=0.0 fallback, ~43 MiB, fits in 48 MiB slot)
};

/// Returns configured GDN park compression mode (0=off, 1=BF16+Exp-Split LZ4, 2=Lossless FP32 Exp-Split LZ4).
/// Enforces permanent ban on STRATA_GDN_PARK_FP8 (always refused).
inline GdnCompressMode gdn_park_compress_mode() {
    static const bool fp8_warned = [] {
        const char* fp8 = std::getenv("STRATA_GDN_PARK_FP8");
        if (fp8 != nullptr && fp8[0] != '\0' && fp8[0] != '0') {
            std::fprintf(stderr, "strata: STRATA_GDN_PARK_FP8 is permanently banned (outlier-row needle erasure); ignoring\n");
            return true;
        }
        return false;
    }();
    (void) fp8_warned;
#ifdef STRATA_Q4_OPT
    static const GdnCompressMode mode = [] {
        const char* v = std::getenv("STRATA_GDN_PARK_BF16_LZ4");
        if (!v || !*v || v[0] == '0') return GdnCompressMode::None;
        if (v[0] == '2' && v[1] == '\0') return GdnCompressMode::Fp32ExpSplitLz4;
        if (v[0] == '1' && v[1] == '\0') return GdnCompressMode::Bf16ExpSplitLz4;
        return GdnCompressMode::None;
    }();
    return mode;
#else
    return GdnCompressMode::None;
#endif
}

inline bool gdn_park_fp8_is_banned() noexcept { return true; }

namespace gdn_detail {

// ---- Self-contained RFC-compatible LZ4 block compressor & decompressor (zero external deps) ----

inline size_t lz4_compress_bound(size_t src_size) noexcept {
    return src_size + (src_size / 255) + 16;
}

inline uint32_t load_u32_le(const uint8_t* p) noexcept {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline void store_u16_le(uint8_t* p, uint16_t v) noexcept {
    std::memcpy(p, &v, sizeof(v));
}

inline uint16_t load_u16_le(const uint8_t* p) noexcept {
    uint16_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline size_t lz4_compress_block(const uint8_t* src, size_t src_size, uint8_t* dst, size_t dst_cap) noexcept {
    if (src_size == 0) return 0;
    if (dst_cap < lz4_compress_bound(src_size)) return 0;

    constexpr int kHashLog = 14;
    constexpr size_t kHashSize = size_t(1) << kHashLog;
    constexpr size_t kMinMatch = 4;
    constexpr size_t kMfLimit = 12;
    constexpr size_t kLastLiterals = 5;
    constexpr uint32_t kHashMul = 2654435761u;

    std::vector<uint32_t> table(kHashSize, 0);

    const uint8_t* ip = src;
    const uint8_t* anchor = src;
    const uint8_t* const iend = src + src_size;
    const uint8_t* const mflimit = (src_size > kMfLimit) ? (iend - kMfLimit) : src;
    const uint8_t* const matchlimit = (src_size > kLastLiterals) ? (iend - kLastLiterals) : src;

    uint8_t* op = dst;
    uint8_t* const oend = dst + dst_cap;

    auto write_len = [&](size_t len) -> bool {
        while (len >= 255) {
            if (op >= oend) return false;
            *op++ = 255;
            len -= 255;
        }
        if (op >= oend) return false;
        *op++ = static_cast<uint8_t>(len);
        return true;
    };

    if (src_size > kMfLimit) {
        const uint32_t h0 = (load_u32_le(ip) * kHashMul) >> (32 - kHashLog);
        table[h0] = 0;
        ++ip;

        while (ip < mflimit) {
            const uint8_t* match = nullptr;
            size_t step = 1;
            size_t search_miss = 64;
            for (;;) {
                const uint32_t h = (load_u32_le(ip) * kHashMul) >> (32 - kHashLog);
                const uint32_t ref_off = table[h];
                const uint32_t cur_off = static_cast<uint32_t>(ip - src);
                table[h] = cur_off;
                if (cur_off > ref_off && (cur_off - ref_off) <= 65535u &&
                    load_u32_le(src + ref_off) == load_u32_le(ip)) {
                    match = src + ref_off;
                    break;
                }
                ip += step;
                if (ip >= mflimit) break;
                step = (search_miss++ >> 6);
            }
            if (ip >= mflimit || match == nullptr) break;

            // Emit literals [anchor .. ip)
            const size_t lit_len = static_cast<size_t>(ip - anchor);
            if (op >= oend) return 0;
            uint8_t* const token = op++;
            if (lit_len >= 15) {
                *token = 0xF0u;
                if (!write_len(lit_len - 15)) return 0;
            } else {
                *token = static_cast<uint8_t>(lit_len << 4);
            }
            if (static_cast<size_t>(oend - op) < lit_len + 2) return 0;
            if (lit_len) std::memcpy(op, anchor, lit_len);
            op += lit_len;

            // Emit match offset + extended match length
            const uint16_t offset = static_cast<uint16_t>(ip - match);
            store_u16_le(op, offset);
            op += 2;

            ip += kMinMatch;
            match += kMinMatch;
            const uint8_t* const match_start = ip;
            while (ip < matchlimit && *ip == *match) {
                ++ip;
                ++match;
            }
            const size_t ml = static_cast<size_t>(ip - match_start);
            if (ml >= 15) {
                *token |= 0x0Fu;
                if (!write_len(ml - 15)) return 0;
            } else {
                *token |= static_cast<uint8_t>(ml);
            }
            anchor = ip;
        }
    }

    // Emit final literals [anchor .. iend)
    const size_t last_lit = static_cast<size_t>(iend - anchor);
    if (op >= oend) return 0;
    if (last_lit >= 15) {
        *op++ = 0xF0u;
        if (!write_len(last_lit - 15)) return 0;
    } else {
        *op++ = static_cast<uint8_t>(last_lit << 4);
    }
    if (static_cast<size_t>(oend - op) < last_lit) return 0;
    if (last_lit) std::memcpy(op, anchor, last_lit);
    op += last_lit;
    return static_cast<size_t>(op - dst);
}

inline bool lz4_decompress_block(const uint8_t* src, size_t src_size, uint8_t* dst, size_t dst_size) noexcept {
    if (dst_size == 0) return src_size == 0;
    const uint8_t* ip = src;
    const uint8_t* const iend = src + src_size;
    uint8_t* op = dst;
    uint8_t* const oend = dst + dst_size;

    while (ip < iend) {
        const uint8_t token = *ip++;
        size_t lit_len = static_cast<size_t>(token >> 4);
        if (lit_len == 15) {
            uint8_t s = 0;
            do {
                if (ip >= iend) return false;
                s = *ip++;
                lit_len += s;
            } while (s == 255);
        }
        if (static_cast<size_t>(iend - ip) < lit_len || static_cast<size_t>(oend - op) < lit_len) return false;
        if (lit_len) std::memcpy(op, ip, lit_len);
        ip += lit_len;
        op += lit_len;

        if (ip >= iend) break;  // Final literal run ends the block

        if (static_cast<size_t>(iend - ip) < 2) return false;
        const uint16_t offset = load_u16_le(ip);
        ip += 2;
        if (offset == 0 || static_cast<size_t>(op - dst) < offset) return false;

        size_t match_len = static_cast<size_t>(token & 0x0Fu) + 4;
        if ((token & 0x0Fu) == 15) {
            uint8_t s = 0;
            do {
                if (ip >= iend) return false;
                s = *ip++;
                match_len += s;
            } while (s == 255);
        }
        if (static_cast<size_t>(oend - op) < match_len) return false;

        const uint8_t* match = op - offset;
        if (offset >= match_len) {
            std::memcpy(op, match, match_len);
            op += match_len;
        } else {
            for (size_t i = 0; i < match_len; ++i) op[i] = match[i];
            op += match_len;
        }
    }
    return op == oend;
}

// ---- Stateless Philox-4x32-10 PRNG for unbiased Stochastic Rounding (SR) ----

inline std::array<uint32_t, 4> philox4x32_10(std::array<uint32_t, 4> ctr, std::array<uint32_t, 2> key) noexcept {
    constexpr uint32_t kM0 = 0xD2511F53u;
    constexpr uint32_t kM1 = 0xCD9E8D57u;
    constexpr uint32_t kW0 = 0x9E3779B9u;
    constexpr uint32_t kW1 = 0xBB67AE85u;
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0 = uint64_t(kM0) * uint64_t(ctr[0]);
        const uint64_t p1 = uint64_t(kM1) * uint64_t(ctr[2]);
        const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        const uint32_t lo0 = static_cast<uint32_t>(p0);
        const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        const uint32_t lo1 = static_cast<uint32_t>(p1);
        ctr = {hi1 ^ ctr[1] ^ key[0], lo1, hi0 ^ ctr[3] ^ key[1], lo0};
        key[0] += kW0;
        key[1] += kW1;
    }
    return ctr;
}

inline uint16_t fp32_to_bf16_rne(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t exp = u & 0x7F800000u;
    if (exp == 0x7F800000u) {
        // NaN or Inf: preserve payload, quiet NaN if mantissa non-zero
        return static_cast<uint16_t>((u >> 16) | ((u & 0x007FFFFFu) ? 0x0040u : 0u));
    }
    const uint32_t rounding_bias = 0x00007FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

inline uint16_t fp32_to_bf16_sr(float f, uint16_t rand16) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t exp = u & 0x7F800000u;
    if (exp == 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | ((u & 0x007FFFFFu) ? 0x0040u : 0u));
    }
    // Preserve exact zero (+0 / -0) without injecting spurious subnormal noise
    if ((u & 0x7FFFFFFFu) == 0u) return static_cast<uint16_t>(u >> 16);
    // Add 16-bit uniform random bits to lower 16 bits of FP32 mantissa; carry into bit 16
    // produces exact unbiased stochastic rounding: E[bf16_sr(x)] == x!
    const uint32_t sum = u + uint32_t(rand16);
    // Guard against overflow from max finite normal into Inf
    if ((sum & 0x7F800000u) == 0x7F800000u) {
        return static_cast<uint16_t>((u & 0x80000000u) ? 0xFF7Fu : 0x7F7Fu);
    }
    return static_cast<uint16_t>(sum >> 16);
}

inline float bf16_to_fp32(uint16_t b) noexcept {
    const uint32_t u = uint32_t(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline void append_u8(std::vector<uint8_t>& out, uint8_t v) { out.push_back(v); }
inline void append_u32(std::vector<uint8_t>& out, uint32_t v) {
    const size_t pos = out.size();
    out.resize(pos + 4);
    std::memcpy(out.data() + pos, &v, 4);
}
inline void append_u64(std::vector<uint8_t>& out, uint64_t v) {
    const size_t pos = out.size();
    out.resize(pos + 8);
    std::memcpy(out.data() + pos, &v, 8);
}

inline bool read_u8(const uint8_t* p, size_t n, size_t& off, uint8_t& v) noexcept {
    if (off + 1 > n) return false;
    v = p[off++];
    return true;
}
inline bool read_u32(const uint8_t* p, size_t n, size_t& off, uint32_t& v) noexcept {
    if (off + 4 > n) return false;
    std::memcpy(&v, p + off, 4);
    off += 4;
    return true;
}
inline bool read_u64(const uint8_t* p, size_t n, size_t& off, uint64_t& v) noexcept {
    if (off + 8 > n) return false;
    std::memcpy(&v, p + off, 8);
    off += 8;
    return true;
}

inline void compress_plane_append(const std::vector<uint8_t>& plane, std::vector<uint8_t>& out, std::vector<uint8_t>& scratch) {
    const size_t raw_n = plane.size();
    if (raw_n == 0) {
        append_u8(out, 0);
        append_u32(out, 0);
        return;
    }
    const size_t bound = lz4_compress_bound(raw_n);
    if (scratch.size() < bound) scratch.resize(bound);
    const size_t comp_n = lz4_compress_block(plane.data(), raw_n, scratch.data(), scratch.size());
    if (comp_n > 0 && comp_n < raw_n) {
        append_u8(out, 1);  // LZ4 compressed
        append_u32(out, static_cast<uint32_t>(comp_n));
        out.insert(out.end(), scratch.data(), scratch.data() + comp_n);
    } else {
        append_u8(out, 0);  // Raw fallback (incompressible)
        append_u32(out, static_cast<uint32_t>(raw_n));
        out.insert(out.end(), plane.begin(), plane.end());
    }
}

inline bool decompress_plane(const uint8_t* src, size_t src_n, size_t& off, uint8_t* dst, size_t dst_n) noexcept {
    uint8_t codec = 0;
    uint32_t stored = 0;
    if (!read_u8(src, src_n, off, codec) || !read_u32(src, src_n, off, stored)) return false;
    if (off + stored > src_n) return false;
    const uint8_t* ptr = src + off;
    off += stored;
    if (dst_n == 0) return stored == 0;
    if (codec == 0) {
        if (stored != dst_n) return false;
        std::memcpy(dst, ptr, dst_n);
        return true;
    }
    if (codec == 1) {
        return lz4_decompress_block(ptr, stored, dst, dst_n);
    }
    return false;
}

}  // namespace gdn_detail

struct GdnCompressParams {
    GdnCompressMode mode = GdnCompressMode::Bf16ExpSplitLz4;
    bool use_stochastic_rounding = true;  // true for mutable leaves (Philox SR); false for write-once base_cache_ (RNE)
    uint64_t session_hash = 0;
    uint64_t turn_seq = 0;
    uint32_t layer_offset = 0;
    size_t max_output_bytes = 0;          // 0 = unbounded; if exceeded in BF16 mode, returns false or triggers fallback
};

struct GdnCompressedBlob {
    static constexpr uint32_t kMagic = 0x314E4447u;  // "GDN1"
    GdnCompressMode mode = GdnCompressMode::None;
    uint32_t n_layers = 0;
    uint64_t s_floats_per_layer = 0;
    uint64_t conv_floats_per_layer = 0;
    uint64_t mutation_gen = 0;  // Tracks GPU compute mutations so unmutated cold leaves are never re-quantized
    std::vector<uint8_t> data;

    bool empty() const noexcept { return data.empty(); }
    size_t bytes() const noexcept { return data.size(); }
};

/// Compress GDN state buffer laid out as `n_layers` contiguous rows, each row containing:
///   [s_floats_per_layer FP32 recurrence S] followed by [conv_floats_per_layer FP32 conv4].
/// `conv4` is ALWAYS stored bit-exact FP32 (never quantized).
inline bool gdn_compress_state(const float* gdn_fp32, size_t n_layers, size_t s_floats_per_layer,
                               size_t conv_floats_per_layer, const GdnCompressParams& params,
                               GdnCompressedBlob& out, std::string& error) {
    out = {};
    const size_t row_floats = s_floats_per_layer + conv_floats_per_layer;
    const size_t total_s = n_layers * s_floats_per_layer;
    const size_t total_conv = n_layers * conv_floats_per_layer;
    if ((total_s + total_conv) > 0 && gdn_fp32 == nullptr) {
        error = "gdn_compress_state: null input pointer";
        return false;
    }

    GdnCompressMode mode = params.mode;
    if (mode == GdnCompressMode::None) {
        // Raw FP32 passthrough
        out.mode = GdnCompressMode::None;
        out.n_layers = static_cast<uint32_t>(n_layers);
        out.s_floats_per_layer = s_floats_per_layer;
        out.conv_floats_per_layer = conv_floats_per_layer;
        out.data.clear();
        gdn_detail::append_u32(out.data, GdnCompressedBlob::kMagic);
        gdn_detail::append_u8(out.data, static_cast<uint8_t>(mode));
        gdn_detail::append_u8(out.data, 0);
        gdn_detail::append_u32(out.data, static_cast<uint32_t>(n_layers));
        gdn_detail::append_u64(out.data, s_floats_per_layer);
        gdn_detail::append_u64(out.data, conv_floats_per_layer);
        const size_t raw_bytes = n_layers * row_floats * sizeof(float);
        const size_t off = out.data.size();
        out.data.resize(off + raw_bytes);
        if (raw_bytes) std::memcpy(out.data.data() + off, gdn_fp32, raw_bytes);
        return true;
    }

    out.mode = mode;
    out.n_layers = static_cast<uint32_t>(n_layers);
    out.s_floats_per_layer = s_floats_per_layer;
    out.conv_floats_per_layer = conv_floats_per_layer;
    out.data.clear();
    out.data.reserve((total_s * (mode == GdnCompressMode::Bf16ExpSplitLz4 ? 2 : 4)) + total_conv * 4 + 256);

    gdn_detail::append_u32(out.data, GdnCompressedBlob::kMagic);
    gdn_detail::append_u8(out.data, static_cast<uint8_t>(mode));
    gdn_detail::append_u8(out.data, params.use_stochastic_rounding ? 1 : 0);
    gdn_detail::append_u32(out.data, static_cast<uint32_t>(n_layers));
    gdn_detail::append_u64(out.data, s_floats_per_layer);
    gdn_detail::append_u64(out.data, conv_floats_per_layer);

    std::vector<uint8_t> scratch;

    if (mode == GdnCompressMode::Bf16ExpSplitLz4) {
        // Plane 0: exp8 = (bf16 >> 7) & 0xFF
        // Plane 1: sign1_mant7 = ((bf16 >> 8) & 0x80) | (bf16 & 0x7F)
        std::vector<uint8_t> p_exp8(total_s);
        std::vector<uint8_t> p_sm7(total_s);
        const std::array<uint32_t, 2> key = {
            static_cast<uint32_t>(params.session_hash),
            static_cast<uint32_t>(params.session_hash >> 32) ^ static_cast<uint32_t>(params.turn_seq * 0x9E3779B1u)
        };
        const uint32_t turn_lo = static_cast<uint32_t>(params.turn_seq);
        const uint32_t turn_hi = static_cast<uint32_t>(params.turn_seq >> 32);

        size_t dst_idx = 0;
        for (size_t l = 0; l < n_layers; ++l) {
            const float* s_row = gdn_fp32 + l * row_floats;
            const uint32_t lid = params.layer_offset + static_cast<uint32_t>(l);
            if (params.use_stochastic_rounding) {
                size_t i = 0;
                for (; i + 8 <= s_floats_per_layer; i += 8) {
                    const auto r = gdn_detail::philox4x32_10(
                        {static_cast<uint32_t>(i >> 3), lid, turn_lo, turn_hi}, key);
                    const uint16_t rnd[8] = {
                        static_cast<uint16_t>(r[0] & 0xFFFFu), static_cast<uint16_t>(r[0] >> 16),
                        static_cast<uint16_t>(r[1] & 0xFFFFu), static_cast<uint16_t>(r[1] >> 16),
                        static_cast<uint16_t>(r[2] & 0xFFFFu), static_cast<uint16_t>(r[2] >> 16),
                        static_cast<uint16_t>(r[3] & 0xFFFFu), static_cast<uint16_t>(r[3] >> 16),
                    };
                    for (int k = 0; k < 8; ++k) {
                        const uint16_t b = gdn_detail::fp32_to_bf16_sr(s_row[i + k], rnd[k]);
                        p_exp8[dst_idx] = static_cast<uint8_t>((b >> 7) & 0xFFu);
                        p_sm7[dst_idx]  = static_cast<uint8_t>(((b >> 8) & 0x80u) | (b & 0x7Fu));
                        ++dst_idx;
                    }
                }
                if (i < s_floats_per_layer) {
                    const auto r = gdn_detail::philox4x32_10(
                        {static_cast<uint32_t>(i >> 3), lid, turn_lo, turn_hi}, key);
                    const uint16_t rnd[8] = {
                        static_cast<uint16_t>(r[0] & 0xFFFFu), static_cast<uint16_t>(r[0] >> 16),
                        static_cast<uint16_t>(r[1] & 0xFFFFu), static_cast<uint16_t>(r[1] >> 16),
                        static_cast<uint16_t>(r[2] & 0xFFFFu), static_cast<uint16_t>(r[2] >> 16),
                        static_cast<uint16_t>(r[3] & 0xFFFFu), static_cast<uint16_t>(r[3] >> 16),
                    };
                    for (size_t k = 0; i < s_floats_per_layer; ++i, ++k) {
                        const uint16_t b = gdn_detail::fp32_to_bf16_sr(s_row[i], rnd[k]);
                        p_exp8[dst_idx] = static_cast<uint8_t>((b >> 7) & 0xFFu);
                        p_sm7[dst_idx]  = static_cast<uint8_t>(((b >> 8) & 0x80u) | (b & 0x7Fu));
                        ++dst_idx;
                    }
                }
            } else {
                for (size_t i = 0; i < s_floats_per_layer; ++i) {
                    const uint16_t b = gdn_detail::fp32_to_bf16_rne(s_row[i]);
                    p_exp8[dst_idx] = static_cast<uint8_t>((b >> 7) & 0xFFu);
                    p_sm7[dst_idx]  = static_cast<uint8_t>(((b >> 8) & 0x80u) | (b & 0x7Fu));
                    ++dst_idx;
                }
            }
        }
        gdn_detail::compress_plane_append(p_exp8, out.data, scratch);
        gdn_detail::compress_plane_append(p_sm7, out.data, scratch);
    } else if (mode == GdnCompressMode::Fp32ExpSplitLz4) {
        // Lossless 4-plane FP32 Exp-Split + LZ4 (KL = 0.0 bit-identical roundtrip)
        std::vector<uint8_t> p0(total_s), p1(total_s), p2(total_s), p3(total_s);
        size_t dst_idx = 0;
        for (size_t l = 0; l < n_layers; ++l) {
            const float* s_row = gdn_fp32 + l * row_floats;
            for (size_t i = 0; i < s_floats_per_layer; ++i) {
                uint32_t u = 0;
                std::memcpy(&u, &s_row[i], sizeof(u));
                p0[dst_idx] = static_cast<uint8_t>((u >> 23) & 0xFFu);
                p1[dst_idx] = static_cast<uint8_t>(((u >> 24) & 0x80u) | ((u >> 16) & 0x7Fu));
                p2[dst_idx] = static_cast<uint8_t>((u >> 8) & 0xFFu);
                p3[dst_idx] = static_cast<uint8_t>(u & 0xFFu);
                ++dst_idx;
            }
        }
        gdn_detail::compress_plane_append(p0, out.data, scratch);
        gdn_detail::compress_plane_append(p1, out.data, scratch);
        gdn_detail::compress_plane_append(p2, out.data, scratch);
        gdn_detail::compress_plane_append(p3, out.data, scratch);
    } else {
        error = "gdn_compress_state: unsupported mode";
        return false;
    }

    // Always compress conv4 as lossless 4-plane FP32 Exp-Split + LZ4 (exact bit-for-bit FP32 preservation).
    {
        std::vector<uint8_t> c0(total_conv), c1(total_conv), c2(total_conv), c3(total_conv);
        size_t dst_idx = 0;
        for (size_t l = 0; l < n_layers; ++l) {
            const float* c_row = gdn_fp32 + l * row_floats + s_floats_per_layer;
            for (size_t i = 0; i < conv_floats_per_layer; ++i) {
                uint32_t u = 0;
                std::memcpy(&u, &c_row[i], sizeof(u));
                c0[dst_idx] = static_cast<uint8_t>((u >> 23) & 0xFFu);
                c1[dst_idx] = static_cast<uint8_t>(((u >> 24) & 0x80u) | ((u >> 16) & 0x7Fu));
                c2[dst_idx] = static_cast<uint8_t>((u >> 8) & 0xFFu);
                c3[dst_idx] = static_cast<uint8_t>(u & 0xFFu);
                ++dst_idx;
            }
        }
        gdn_detail::compress_plane_append(c0, out.data, scratch);
        gdn_detail::compress_plane_append(c1, out.data, scratch);
        gdn_detail::compress_plane_append(c2, out.data, scratch);
        gdn_detail::compress_plane_append(c3, out.data, scratch);
    }

    if (params.max_output_bytes > 0 && out.data.size() > params.max_output_bytes) {
        error = "gdn_compress_state: compressed output exceeds slot budget";
        return false;
    }
    return true;
}

/// Decompress GDN blob back into contiguous FP32 layout [n_layers * (s_floats + conv_floats)].
inline bool gdn_decompress_state(const uint8_t* src, size_t src_bytes, std::vector<float>& out_fp32,
                                 GdnCompressMode* out_mode, std::string& error) {
    size_t off = 0;
    uint32_t magic = 0, n_layers = 0;
    uint8_t mode_u8 = 0, sr_u8 = 0;
    uint64_t s_per = 0, c_per = 0;
    if (!gdn_detail::read_u32(src, src_bytes, off, magic) || magic != GdnCompressedBlob::kMagic ||
        !gdn_detail::read_u8(src, src_bytes, off, mode_u8) ||
        !gdn_detail::read_u8(src, src_bytes, off, sr_u8) ||
        !gdn_detail::read_u32(src, src_bytes, off, n_layers) ||
        !gdn_detail::read_u64(src, src_bytes, off, s_per) ||
        !gdn_detail::read_u64(src, src_bytes, off, c_per)) {
        error = "gdn_decompress_state: truncated or bad header";
        return false;
    }
    (void) sr_u8;
    const auto mode = static_cast<GdnCompressMode>(mode_u8);
    if (out_mode) *out_mode = mode;

    const size_t row_floats = static_cast<size_t>(s_per + c_per);
    const size_t total_floats = static_cast<size_t>(n_layers) * row_floats;
    const size_t total_s = static_cast<size_t>(n_layers) * static_cast<size_t>(s_per);
    const size_t total_c = static_cast<size_t>(n_layers) * static_cast<size_t>(c_per);
    out_fp32.resize(total_floats);

    if (mode == GdnCompressMode::None) {
        const size_t raw_bytes = total_floats * sizeof(float);
        if (off + raw_bytes != src_bytes) {
            error = "gdn_decompress_state: raw size mismatch";
            return false;
        }
        if (raw_bytes) std::memcpy(out_fp32.data(), src + off, raw_bytes);
        return true;
    }

    if (mode == GdnCompressMode::Bf16ExpSplitLz4) {
        std::vector<uint8_t> p_exp8(total_s), p_sm7(total_s);
        if (!gdn_detail::decompress_plane(src, src_bytes, off, p_exp8.data(), total_s) ||
            !gdn_detail::decompress_plane(src, src_bytes, off, p_sm7.data(), total_s)) {
            error = "gdn_decompress_state: BF16 S plane decompress failed";
            return false;
        }
        size_t idx = 0;
        for (size_t l = 0; l < n_layers; ++l) {
            float* s_row = out_fp32.data() + l * row_floats;
            for (size_t i = 0; i < s_per; ++i, ++idx) {
                const uint16_t b = static_cast<uint16_t>(
                    ((uint16_t(p_sm7[idx]) & 0x80u) << 8) |
                    (uint16_t(p_exp8[idx]) << 7) |
                    (uint16_t(p_sm7[idx]) & 0x7Fu));
                s_row[i] = gdn_detail::bf16_to_fp32(b);
            }
        }
    } else if (mode == GdnCompressMode::Fp32ExpSplitLz4) {
        std::vector<uint8_t> p0(total_s), p1(total_s), p2(total_s), p3(total_s);
        if (!gdn_detail::decompress_plane(src, src_bytes, off, p0.data(), total_s) ||
            !gdn_detail::decompress_plane(src, src_bytes, off, p1.data(), total_s) ||
            !gdn_detail::decompress_plane(src, src_bytes, off, p2.data(), total_s) ||
            !gdn_detail::decompress_plane(src, src_bytes, off, p3.data(), total_s)) {
            error = "gdn_decompress_state: FP32 S plane decompress failed";
            return false;
        }
        size_t idx = 0;
        for (size_t l = 0; l < n_layers; ++l) {
            float* s_row = out_fp32.data() + l * row_floats;
            for (size_t i = 0; i < s_per; ++i, ++idx) {
                const uint32_t u =
                    ((uint32_t(p1[idx]) & 0x80u) << 24) |
                    (uint32_t(p0[idx]) << 23) |
                    ((uint32_t(p1[idx]) & 0x7Fu) << 16) |
                    (uint32_t(p2[idx]) << 8) |
                    uint32_t(p3[idx]);
                std::memcpy(&s_row[i], &u, sizeof(float));
            }
        }
    } else {
        error = "gdn_decompress_state: unknown mode";
        return false;
    }

    // Lossless FP32 conv4 restore
    std::vector<uint8_t> c0(total_c), c1(total_c), c2(total_c), c3(total_c);
    if (!gdn_detail::decompress_plane(src, src_bytes, off, c0.data(), total_c) ||
        !gdn_detail::decompress_plane(src, src_bytes, off, c1.data(), total_c) ||
        !gdn_detail::decompress_plane(src, src_bytes, off, c2.data(), total_c) ||
        !gdn_detail::decompress_plane(src, src_bytes, off, c3.data(), total_c)) {
        error = "gdn_decompress_state: FP32 conv4 plane decompress failed";
        return false;
    }
    size_t idx = 0;
    for (size_t l = 0; l < n_layers; ++l) {
        float* c_row = out_fp32.data() + l * row_floats + s_per;
        for (size_t i = 0; i < c_per; ++i, ++idx) {
            const uint32_t u =
                ((uint32_t(c1[idx]) & 0x80u) << 24) |
                (uint32_t(c0[idx]) << 23) |
                ((uint32_t(c1[idx]) & 0x7Fu) << 16) |
                (uint32_t(c2[idx]) << 8) |
                uint32_t(c3[idx]);
            std::memcpy(&c_row[i], &u, sizeof(float));
        }
    }
    return true;
}

/// Auto-fallback helper: compress with BF16+Exp-Split LZ4; if `force_lossless` is true or BF16 fails/exceeds budget,
/// automatically fall back to lossless FP32 Exp-Split + LZ4 (~43 MiB, fits in 48 MiB ping-pong slot).
inline bool gdn_compress_with_auto_fallback(const float* gdn_fp32, size_t n_layers, size_t s_floats_per_layer,
                                            size_t conv_floats_per_layer, const GdnCompressParams& params,
                                            bool force_lossless, GdnCompressedBlob& out, std::string& error) {
    GdnCompressParams p = params;
    if (force_lossless) {
        p.mode = GdnCompressMode::Fp32ExpSplitLz4;
        return gdn_compress_state(gdn_fp32, n_layers, s_floats_per_layer, conv_floats_per_layer, p, out, error);
    }
    if (gdn_compress_state(gdn_fp32, n_layers, s_floats_per_layer, conv_floats_per_layer, p, out, error)) {
        return true;
    }
    if (p.mode == GdnCompressMode::Bf16ExpSplitLz4) {
        p.mode = GdnCompressMode::Fp32ExpSplitLz4;
        std::string fallback_err;
        if (gdn_compress_state(gdn_fp32, n_layers, s_floats_per_layer, conv_floats_per_layer, p, out, fallback_err)) {
            error.clear();
            return true;
        }
        error += "; lossless fallback failed: " + fallback_err;
    }
    return false;
}

}  // namespace strata::core
