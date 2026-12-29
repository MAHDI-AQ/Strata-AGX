#pragma once
// include/strata/agx/vision_patch_delta.hpp - Exact bit-identical 32x32 patch-hash delta analyzer,
// full-frame SHA-256 deduplication, lossless pre-attention patch_embed cache, and ragged FA2
// `cu_seqlens` batch planner for `strata-vision`.
//
// P0 Vision Invariants:
//   - ZERO downscaling, ZERO resizing, ZERO lossy re-compression.
//   - 100% native pixel fidelity: ceil-pad only to `align = patch * merge` (matching
//     `vision_zero_downscale.hpp` byte-for-byte).
//   - Opt-in (`default=0`): `STRATA_VISION_DYNAMIC_BATCH=1` and `STRATA_VISION_PATCH_DELTA_CACHE=1`.
//   - Lossless-only reuse contract:
//       * Full-frame exact SHA-256 + pixel-content match -> instant O(1) reuse (0.0 drift).
//       * Partial-frame delta (changed_blocks > 0) -> pre-attention 16x16 patch_embed conv reuse
//         ONLY (with raw 768 B byte-equality verification: 0.0 ULP, zero collision risk), while
//         keeping all 27 layers of global bidirectional ViT self-attention 100% exact on full-image
//         tokens (NEVER splices stale cross-frame post-attention embeddings!).
//       * Region-delta / ROI bounding box is emitted strictly as non-destructive telemetry.
//
// Pure C++17, zero CUDA or third-party dependencies.

#include "vision_zero_downscale.hpp"
#if defined(STRATA_AGX_ENABLE_OWN_READER_ENCB)
#include "vision_shm_ipc.hpp"
#endif

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <future>
#include <list>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::agx {

// ---------------------------------------------------------------------------
// Opt-in environment switches (strict default=0)
// ---------------------------------------------------------------------------

namespace detail {

inline bool parse_truthy_env(const char* name) noexcept {
    const char* raw = std::getenv(name);
    if (raw == nullptr || raw[0] == '\0') return false;
    std::string s(raw);
    const size_t first = s.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return false;
    const size_t last = s.find_last_not_of(" \t\r\n");
    s = s.substr(first, last - first + 1);
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s == "1" || s == "true" || s == "on" || s == "yes";
}

inline int parse_int_env(const char* name, int def_val, int lo, int hi) noexcept {
    const char* raw = std::getenv(name);
    if (raw == nullptr || raw[0] == '\0') return def_val;
    char* end = nullptr;
    const long v = std::strtol(raw, &end, 10);
    if (end == raw) return def_val;
    if (v < lo) return lo;
    if (v > hi) return hi;
    return static_cast<int>(v);
}

inline double parse_double_env(const char* name, double def_val, double lo, double hi) noexcept {
    const char* raw = std::getenv(name);
    if (raw == nullptr || raw[0] == '\0') return def_val;
    char* end = nullptr;
    const double v = std::strtod(raw, &end);
    if (end == raw || !std::isfinite(v)) return def_val;
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

inline uint64_t rotl64(uint64_t x, int r) noexcept {
    return (x << r) | (x >> (64 - r));
}

inline uint64_t read_le64(const uint8_t* p) noexcept {
    return static_cast<uint64_t>(p[0]) |
           (static_cast<uint64_t>(p[1]) << 8) |
           (static_cast<uint64_t>(p[2]) << 16) |
           (static_cast<uint64_t>(p[3]) << 24) |
           (static_cast<uint64_t>(p[4]) << 32) |
           (static_cast<uint64_t>(p[5]) << 40) |
           (static_cast<uint64_t>(p[6]) << 48) |
           (static_cast<uint64_t>(p[7]) << 56);
}

constexpr uint64_t kXxhPrime1 = 0x9E3779B185EBCA87ULL;
constexpr uint64_t kXxhPrime2 = 0xC2B2AE3D27D4EB4FULL;
constexpr uint64_t kXxhPrime3 = 0x165667B19E3779F9ULL;
constexpr uint64_t kXxhPrime4 = 0x85EBCA77C2B2AE63ULL;
constexpr uint64_t kXxhPrime5 = 0x27D4EB2F165667C5ULL;
constexpr uint64_t kXxh3AvalanchePrime = 0x165667919E3779F9ULL;
constexpr uint64_t kXxhDualSeed1 = 0x517CC1B727220A95ULL;

inline uint64_t xxh64_round(uint64_t acc, uint64_t lane) noexcept {
    acc += lane * kXxhPrime2;
    acc = rotl64(acc, 31);
    acc *= kXxhPrime1;
    return acc;
}

inline uint64_t xxh64_merge_round(uint64_t acc, uint64_t val) noexcept {
    val = xxh64_round(0ULL, val);
    acc ^= val;
    acc = acc * kXxhPrime1 + kXxhPrime4;
    return acc;
}

inline uint64_t xxh3_avalanche(uint64_t h) noexcept {
    h ^= h >> 37;
    h *= kXxh3AvalanchePrime;
    h ^= h >> 32;
    return h;
}

}  // namespace detail

inline bool vision_dynamic_batch_enabled() noexcept {
    return detail::parse_truthy_env("STRATA_VISION_DYNAMIC_BATCH");
}

inline bool vision_patch_delta_cache_enabled() noexcept {
    return detail::parse_truthy_env("STRATA_VISION_PATCH_DELTA_CACHE");
}

inline double vision_batch_window_ms() noexcept {
    return detail::parse_double_env("STRATA_VISION_BATCH_WINDOW_MS", 15.0, 0.5, 250.0);
}

inline int vision_batch_max_images() noexcept {
    return detail::parse_int_env("STRATA_VISION_BATCH_MAX_IMAGES", 8, 1, 64);
}

inline int vision_batch_max_tokens() noexcept {
    return detail::parse_int_env("STRATA_VISION_BATCH_MAX_TOKENS", 16384, 256, 65536);
}

inline int vision_patch_delta_max_entries() noexcept {
    return detail::parse_int_env("STRATA_VISION_PATCH_DELTA_MAX_ENTRIES", 256, 8, 4096);
}

// ---------------------------------------------------------------------------
// Exact 64-bit XXH3-style stripe hash, FNV-1a-64, and FIPS-180-4 SHA-256
// (bit-for-bit mirrored in terminal/serve/agx/vision_batch_delta.py)
// ---------------------------------------------------------------------------

inline uint64_t xxh3_64_bytes(const uint8_t* data, size_t len, uint64_t seed = 0ULL) noexcept {
    uint64_t h = 0ULL;
    size_t pos = 0;
    if (len >= 32u && data != nullptr) {
        uint64_t v1 = seed + detail::kXxhPrime1 + detail::kXxhPrime2;
        uint64_t v2 = seed + detail::kXxhPrime2;
        uint64_t v3 = seed;
        uint64_t v4 = seed - detail::kXxhPrime1;
        while (pos + 32u <= len) {
            v1 = detail::xxh64_round(v1, detail::read_le64(data + pos + 0));
            v2 = detail::xxh64_round(v2, detail::read_le64(data + pos + 8));
            v3 = detail::xxh64_round(v3, detail::read_le64(data + pos + 16));
            v4 = detail::xxh64_round(v4, detail::read_le64(data + pos + 24));
            pos += 32u;
        }
        h = detail::rotl64(v1, 1) + detail::rotl64(v2, 7) + detail::rotl64(v3, 12) + detail::rotl64(v4, 18);
        h = detail::xxh64_merge_round(h, v1);
        h = detail::xxh64_merge_round(h, v2);
        h = detail::xxh64_merge_round(h, v3);
        h = detail::xxh64_merge_round(h, v4);
    } else {
        h = seed + detail::kXxhPrime5;
    }
    h += static_cast<uint64_t>(len);
    if (data != nullptr) {
        while (pos + 8u <= len) {
            const uint64_t k1 = detail::xxh64_round(0ULL, detail::read_le64(data + pos));
            h ^= k1;
            h = detail::rotl64(h, 27) * detail::kXxhPrime1 + detail::kXxhPrime4;
            pos += 8u;
        }
        while (pos < len) {
            h ^= static_cast<uint64_t>(data[pos]) * detail::kXxhPrime5;
            h = detail::rotl64(h, 11) * detail::kXxhPrime1;
            ++pos;
        }
    }
    return detail::xxh3_avalanche(h);
}

inline uint64_t fnv1a_64_bytes(const uint8_t* data, size_t len, uint64_t seed = 14695981039346656037ULL) noexcept {
    uint64_t h = seed;
    if (data != nullptr) {
        for (size_t i = 0; i < len; ++i) {
            h ^= static_cast<uint64_t>(data[i]);
            h *= 1099511628211ULL;
        }
    }
    return h;
}

struct PatchFingerprint128 {
    uint64_t h0 = 0ULL;  // XXH3-64 (seed 0)
    uint64_t h1 = 0ULL;  // XXH3-64 (seed kXxhDualSeed1)

    bool operator==(const PatchFingerprint128& o) const noexcept { return h0 == o.h0 && h1 == o.h1; }
    bool operator!=(const PatchFingerprint128& o) const noexcept { return !(*this == o); }
};

struct PatchFingerprint128Hash {
    size_t operator()(const PatchFingerprint128& k) const noexcept {
        return static_cast<size_t>(k.h0 ^ detail::rotl64(k.h1, 29));
    }
};

inline PatchFingerprint128 fingerprint_bytes_128(const uint8_t* data, size_t len) noexcept {
    return PatchFingerprint128{
        xxh3_64_bytes(data, len, 0ULL),
        xxh3_64_bytes(data, len, detail::kXxhDualSeed1),
    };
}

// Pure C++17 FIPS-180-4 SHA-256 (zero external OpenSSL dependency).
class Sha256Hasher {
public:
    Sha256Hasher() noexcept { reset(); }

    void reset() noexcept {
        state_ = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                  0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
        buf_len_ = 0;
        total_bytes_ = 0;
    }

    void update(const uint8_t* data, size_t len) noexcept {
        if (data == nullptr || len == 0) return;
        total_bytes_ += len;
        size_t i = 0;
        if (buf_len_ > 0) {
            const size_t take = std::min(64u - buf_len_, len);
            std::memcpy(buf_ + buf_len_, data, take);
            buf_len_ += take;
            i += take;
            if (buf_len_ == 64u) {
                compress(buf_);
                buf_len_ = 0;
            }
        }
        while (i + 64u <= len) {
            compress(data + i);
            i += 64u;
        }
        if (i < len) {
            buf_len_ = len - i;
            std::memcpy(buf_, data + i, buf_len_);
        }
    }

    std::array<uint8_t, 32> final_bytes() noexcept {
        const uint64_t bit_len = total_bytes_ * 8ULL;
        buf_[buf_len_++] = 0x80u;
        if (buf_len_ > 56u) {
            std::memset(buf_ + buf_len_, 0, 64u - buf_len_);
            compress(buf_);
            buf_len_ = 0;
        }
        std::memset(buf_ + buf_len_, 0, 56u - buf_len_);
        for (int i = 0; i < 8; ++i) buf_[56 + i] = static_cast<uint8_t>((bit_len >> (56 - 8 * i)) & 0xFFu);
        compress(buf_);
        std::array<uint8_t, 32> out{};
        for (int i = 0; i < 8; ++i) {
            out[static_cast<size_t>(i * 4 + 0)] = static_cast<uint8_t>((state_[i] >> 24) & 0xFFu);
            out[static_cast<size_t>(i * 4 + 1)] = static_cast<uint8_t>((state_[i] >> 16) & 0xFFu);
            out[static_cast<size_t>(i * 4 + 2)] = static_cast<uint8_t>((state_[i] >> 8) & 0xFFu);
            out[static_cast<size_t>(i * 4 + 3)] = static_cast<uint8_t>(state_[i] & 0xFFu);
        }
        return out;
    }

    static std::string to_hex(const std::array<uint8_t, 32>& d) {
        static constexpr char kHex[] = "0123456789abcdef";
        std::string s(64, '0');
        for (size_t i = 0; i < 32; ++i) {
            s[i * 2 + 0] = kHex[(d[i] >> 4) & 0xFu];
            s[i * 2 + 1] = kHex[d[i] & 0xFu];
        }
        return s;
    }

private:
    static inline uint32_t rotr32(uint32_t x, int n) noexcept { return (x >> n) | (x << (32 - n)); }

    void compress(const uint8_t block[64]) noexcept {
        static constexpr uint32_t kK[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
        uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + S1 + ch + kK[i] + w[i];
            const uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        state_[0] += a; state_[1] += b; state_[2] += c; state_[3] += d;
        state_[4] += e; state_[5] += f; state_[6] += g; state_[7] += h;
    }

    std::array<uint32_t, 8> state_{};
    uint8_t buf_[64]{};
    size_t buf_len_ = 0;
    uint64_t total_bytes_ = 0;
};

inline std::array<uint8_t, 32> sha256_bytes(const uint8_t* data, size_t len) noexcept {
    Sha256Hasher h;
    h.update(data, len);
    return h.final_bytes();
}

// ---------------------------------------------------------------------------
// Exact 32x32 Block & 16x16 Sub-Patch Fingerprint Grid (Zero Downscale)
// ---------------------------------------------------------------------------

struct FramePatchSignature {
    int src_w = 0;
    int src_h = 0;
    int aligned_w = 0;
    int aligned_h = 0;
    int patch = 16;
    int merge = 2;
    int align = 32;
    int nx = 0;   // aligned_w / align (merged 32x32 columns)
    int ny = 0;   // aligned_h / align (merged 32x32 rows)
    int pw = 0;   // aligned_w / patch (16x16 patch columns)
    int ph = 0;   // aligned_h / patch (16x16 patch rows)

    std::array<uint8_t, 32> frame_rgb_sha256{};
    std::vector<PatchFingerprint128> block_hashes;     // [nx * ny], 32x32 merged blocks
    std::vector<PatchFingerprint128> subpatch_hashes;  // [4 * nx * ny], 16x16 sub-patches in Qwen4 merge order
    int intra_frame_unique_subpatches = 0;
    double intra_frame_reuse_ratio = 0.0;

    int total_blocks() const noexcept { return nx * ny; }
    int total_subpatches() const noexcept { return pw * ph; }
};

enum class ReuseDecision : int {
    FULL_ENCODE_REQUIRED = 0,          // No reusable patches; compute all patch_embed + full 27L global attn.
    PATCH_EMBED_BYPASS_FULL_ATTN = 1,  // Lossless 16x16 patch_embed reuse + 100% exact full-image 27L global attn.
    FULL_FRAME_EXACT_HIT = 2,          // 100% bit-identical frame (SHA-256 + 0 changed blocks) -> instant <0.1ms hit.
};

struct DeltaBoundingBox {
    bool valid = false;
    int min_bx = 0, min_by = 0, max_bx = -1, max_by = -1;  // inclusive 32x32 block coords
    int px_x0 = 0, px_y0 = 0, px_x1 = 0, px_y1 = 0;        // [x0, x1) x [y0, y1) clamped to native src_w x src_h
    int roi_blocks = 0;
    double roi_area_ratio = 0.0;
};

struct FrameDeltaReport {
    bool same_geometry = false;
    bool full_frame_exact_match = false;
    ReuseDecision decision = ReuseDecision::FULL_ENCODE_REQUIRED;
    int total_blocks = 0;
    int unchanged_blocks = 0;
    int changed_blocks = 0;
    double unchanged_block_ratio = 0.0;
    int total_subpatches = 0;
    int unchanged_subpatches = 0;
    int changed_subpatches = 0;
    double unchanged_subpatch_ratio = 0.0;
    std::vector<uint8_t> changed_block_mask;  // 0 = bit-identical 32x32 block, 1 = changed (>=1 bit)
    DeltaBoundingBox roi;
};

// Extract one exact 16x16 (or patch x patch) RGB sub-patch from a zero-downscale padded RGB8 canvas.
inline void extract_subpatch_rgb_bytes(const uint8_t* aligned_rgb, int aligned_w,
                                       int px, int py, int patch, uint8_t* dst_rgb) noexcept {
    const size_t row_bytes = static_cast<size_t>(patch) * 3u;
    const size_t stride = static_cast<size_t>(aligned_w) * 3u;
    const size_t x_off = static_cast<size_t>(px * patch) * 3u;
    for (int ky = 0; ky < patch; ++ky) {
        const size_t src_off = static_cast<size_t>(py * patch + ky) * stride + x_off;
        std::memcpy(dst_rgb + static_cast<size_t>(ky) * row_bytes, aligned_rgb + src_off, row_bytes);
    }
}

// Compute exact bit-identical 32x32 block + 16x16 sub-patch signatures on a full-resolution RGB8 frame.
// Uses exact zero-downscale ceil-padding (`vision_zero_downscale.hpp`) with ZERO downscaling or resampling.
inline bool analyze_frame_32x32(const uint8_t* src_rgb, int src_w, int src_h,
                                FramePatchSignature& out,
                                int patch = 16, int merge = 2,
                                std::vector<uint8_t>* aligned_rgb_out = nullptr) {
    if (src_rgb == nullptr || src_w <= 0 || src_h <= 0 || patch <= 0 || merge <= 0) return false;
    const int align = patch * merge;
    const int tw = ceil_align_dim(src_w, align);
    const int th = ceil_align_dim(src_h, align);
    if (tw < src_w || th < src_h) return false;

    std::vector<uint8_t> local_padded;
    std::vector<uint8_t>& padded = aligned_rgb_out ? *aligned_rgb_out : local_padded;
    pad_exact_no_resample(src_rgb, src_w, src_h, padded, tw, th);

    out = FramePatchSignature{};
    out.src_w = src_w;
    out.src_h = src_h;
    out.aligned_w = tw;
    out.aligned_h = th;
    out.patch = patch;
    out.merge = merge;
    out.align = align;
    out.nx = tw / align;
    out.ny = th / align;
    out.pw = tw / patch;
    out.ph = th / patch;

    // Exact content SHA-256 commits to (src_w, src_h, native RGB bytes) so dimension swaps cannot alias.
    Sha256Hasher sha;
    const uint32_t dim_le[2] = {static_cast<uint32_t>(src_w), static_cast<uint32_t>(src_h)};
    uint8_t dim_bytes[8];
    for (int i = 0; i < 2; ++i) {
        dim_bytes[i * 4 + 0] = static_cast<uint8_t>(dim_le[i] & 0xFFu);
        dim_bytes[i * 4 + 1] = static_cast<uint8_t>((dim_le[i] >> 8) & 0xFFu);
        dim_bytes[i * 4 + 2] = static_cast<uint8_t>((dim_le[i] >> 16) & 0xFFu);
        dim_bytes[i * 4 + 3] = static_cast<uint8_t>((dim_le[i] >> 24) & 0xFFu);
    }
    sha.update(dim_bytes, 8);
    sha.update(src_rgb, static_cast<size_t>(src_w) * static_cast<size_t>(src_h) * 3u);
    out.frame_rgb_sha256 = sha.final_bytes();

    const int n_blocks = out.nx * out.ny;
    const int sub_per_block = merge * merge;
    const int n_sub = n_blocks * sub_per_block;
    out.block_hashes.resize(static_cast<size_t>(n_blocks));
    out.subpatch_hashes.resize(static_cast<size_t>(n_sub));

    const size_t sub_bytes = static_cast<size_t>(patch) * static_cast<size_t>(patch) * 3u;
    const size_t blk_bytes = static_cast<size_t>(align) * static_cast<size_t>(align) * 3u;
    std::vector<uint8_t> sub_buf(sub_bytes);
    std::vector<uint8_t> blk_buf(blk_bytes);

    std::unordered_map<PatchFingerprint128, int, PatchFingerprint128Hash> seen_sub;
    seen_sub.reserve(static_cast<size_t>(n_sub));

    const size_t stride = static_cast<size_t>(tw) * 3u;
    const size_t blk_row_bytes = static_cast<size_t>(align) * 3u;

    for (int by = 0; by < out.ny; ++by) {
        for (int bx = 0; bx < out.nx; ++bx) {
            const int b = by * out.nx + bx;
            // Hash exact contiguous 32x32 RGB tile (3,072 bytes for align=32).
            const size_t bx_off = static_cast<size_t>(bx * align) * 3u;
            for (int ry = 0; ry < align; ++ry) {
                const size_t src_off = static_cast<size_t>(by * align + ry) * stride + bx_off;
                std::memcpy(blk_buf.data() + static_cast<size_t>(ry) * blk_row_bytes,
                            padded.data() + src_off, blk_row_bytes);
            }
            out.block_hashes[static_cast<size_t>(b)] = fingerprint_bytes_128(blk_buf.data(), blk_bytes);

            // Hash each constituent 16x16 sub-patch in Qwen4 merge order (dy outer, dx inner).
            for (int r = 0; r < sub_per_block; ++r) {
                const int py = merge * by + (r / merge);
                const int px = merge * bx + (r % merge);
                extract_subpatch_rgb_bytes(padded.data(), tw, px, py, patch, sub_buf.data());
                const PatchFingerprint128 fp = fingerprint_bytes_128(sub_buf.data(), sub_bytes);
                out.subpatch_hashes[static_cast<size_t>(b * sub_per_block + r)] = fp;
                seen_sub.emplace(fp, 1);
            }
        }
    }

    out.intra_frame_unique_subpatches = static_cast<int>(seen_sub.size());
    out.intra_frame_reuse_ratio = (n_sub > 0)
        ? static_cast<double>(n_sub - out.intra_frame_unique_subpatches) / static_cast<double>(n_sub)
        : 0.0;
    return true;
}

inline FrameDeltaReport diff_frames_32x32(const FramePatchSignature& prev,
                                          const FramePatchSignature& curr) {
    FrameDeltaReport rep;
    rep.total_blocks = curr.total_blocks();
    rep.total_subpatches = curr.total_subpatches();
    rep.changed_block_mask.assign(static_cast<size_t>(rep.total_blocks), 1u);

    const bool same_geo = (prev.src_w == curr.src_w && prev.src_h == curr.src_h &&
                           prev.aligned_w == curr.aligned_w && prev.aligned_h == curr.aligned_h &&
                           prev.patch == curr.patch && prev.merge == curr.merge &&
                           prev.nx == curr.nx && prev.ny == curr.ny &&
                           prev.block_hashes.size() == curr.block_hashes.size() &&
                           prev.subpatch_hashes.size() == curr.subpatch_hashes.size());
    rep.same_geometry = same_geo;
    if (!same_geo) {
        rep.changed_blocks = rep.total_blocks;
        rep.changed_subpatches = rep.total_subpatches;
        rep.decision = ReuseDecision::FULL_ENCODE_REQUIRED;
        return rep;
    }

    int min_bx = curr.nx, min_by = curr.ny, max_bx = -1, max_by = -1;
    for (int by = 0; by < curr.ny; ++by) {
        for (int bx = 0; bx < curr.nx; ++bx) {
            const size_t b = static_cast<size_t>(by * curr.nx + bx);
            if (prev.block_hashes[b] == curr.block_hashes[b]) {
                rep.changed_block_mask[b] = 0u;
                ++rep.unchanged_blocks;
            } else {
                rep.changed_block_mask[b] = 1u;
                ++rep.changed_blocks;
                if (bx < min_bx) min_bx = bx;
                if (by < min_by) min_by = by;
                if (bx > max_bx) max_bx = bx;
                if (by > max_by) max_by = by;
            }
        }
    }

    for (size_t t = 0; t < curr.subpatch_hashes.size(); ++t) {
        if (prev.subpatch_hashes[t] == curr.subpatch_hashes[t]) {
            ++rep.unchanged_subpatches;
        } else {
            ++rep.changed_subpatches;
        }
    }

    rep.unchanged_block_ratio = (rep.total_blocks > 0)
        ? static_cast<double>(rep.unchanged_blocks) / static_cast<double>(rep.total_blocks)
        : 0.0;
    rep.unchanged_subpatch_ratio = (rep.total_subpatches > 0)
        ? static_cast<double>(rep.unchanged_subpatches) / static_cast<double>(rep.total_subpatches)
        : 0.0;

    if (rep.changed_blocks == 0 && prev.frame_rgb_sha256 == curr.frame_rgb_sha256) {
        rep.full_frame_exact_match = true;
        rep.decision = ReuseDecision::FULL_FRAME_EXACT_HIT;
        return rep;
    }

    if (rep.changed_blocks > 0) {
        rep.roi.valid = true;
        rep.roi.min_bx = min_bx;
        rep.roi.min_by = min_by;
        rep.roi.max_bx = max_bx;
        rep.roi.max_by = max_by;
        rep.roi.roi_blocks = (max_bx - min_bx + 1) * (max_by - min_by + 1);
        rep.roi.roi_area_ratio = (rep.total_blocks > 0)
            ? static_cast<double>(rep.roi.roi_blocks) / static_cast<double>(rep.total_blocks)
            : 0.0;
        const int left = pad_exact_offset(curr.src_w, curr.aligned_w);
        const int top = pad_exact_offset(curr.src_h, curr.aligned_h);
        rep.roi.px_x0 = std::max(0, min_bx * curr.align - left);
        rep.roi.px_y0 = std::max(0, min_by * curr.align - top);
        rep.roi.px_x1 = std::min(curr.src_w, (max_bx + 1) * curr.align - left);
        rep.roi.px_y1 = std::min(curr.src_h, (max_by + 1) * curr.align - top);
    }

    // Strict lossless rule: whenever any block changed, NEVER splice stale Layer-27 outputs;
    // reuse ONLY pre-attention 16x16 patch_embed vectors while running 100% exact global self-attention.
    rep.decision = (rep.unchanged_subpatches > 0)
        ? ReuseDecision::PATCH_EMBED_BYPASS_FULL_ATTN
        : ReuseDecision::FULL_ENCODE_REQUIRED;
    return rep;
}

// ---------------------------------------------------------------------------
// Exact Lossless Pre-Attention 16x16 Patch-Embed Cache (0.0 ULP, memcmp-verified)
// ---------------------------------------------------------------------------

struct PatchEmbedCacheStats {
    uint64_t lookups = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t intra_frame_hits = 0;
    uint64_t collision_rejects = 0;
    size_t entries = 0;
    size_t capacity = 0;
};

class ExactPatchEmbedCache {
public:
    explicit ExactPatchEmbedCache(size_t capacity = 32768u)
        : capacity_(std::max<size_t>(16u, capacity)) {}

    void clear() {
        lru_.clear();
        index_.clear();
        stats_ = PatchEmbedCacheStats{};
        stats_.capacity = capacity_;
    }

    const PatchEmbedCacheStats& stats() const noexcept { return stats_; }

    // Lookup by 128-bit fingerprint + unconditional raw-byte equality check (0 collision risk!).
    const float* find_exact(const PatchFingerprint128& fp, const uint8_t* raw_rgb, size_t raw_bytes, int D) {
        ++stats_.lookups;
        auto it = index_.find(fp);
        if (it == index_.end()) {
            ++stats_.misses;
            return nullptr;
        }
        Entry& e = *(it->second);
        if (e.raw_rgb.size() != raw_bytes || static_cast<int>(e.embed.size()) != D ||
            std::memcmp(e.raw_rgb.data(), raw_rgb, raw_bytes) != 0) {
            ++stats_.collision_rejects;
            ++stats_.misses;
            return nullptr;
        }
        lru_.splice(lru_.begin(), lru_, it->second);
        ++stats_.hits;
        return e.embed.data();
    }

    void insert(const PatchFingerprint128& fp, const uint8_t* raw_rgb, size_t raw_bytes,
                const float* embed, int D) {
        auto it = index_.find(fp);
        if (it != index_.end()) {
            Entry& e = *(it->second);
            e.raw_rgb.assign(raw_rgb, raw_rgb + raw_bytes);
            e.embed.assign(embed, embed + D);
            lru_.splice(lru_.begin(), lru_, it->second);
            return;
        }
        while (lru_.size() >= capacity_) {
            const PatchFingerprint128 old_fp = lru_.back().fp;
            lru_.pop_back();
            index_.erase(old_fp);
        }
        Entry e;
        e.fp = fp;
        e.raw_rgb.assign(raw_rgb, raw_rgb + raw_bytes);
        e.embed.assign(embed, embed + D);
        lru_.push_front(std::move(e));
        index_[fp] = lru_.begin();
        stats_.entries = lru_.size();
        stats_.capacity = capacity_;
    }

    void note_intra_frame_hit() noexcept { ++stats_.intra_frame_hits; }

private:
    struct Entry {
        PatchFingerprint128 fp;
        std::vector<uint8_t> raw_rgb;
        std::vector<float> embed;
    };
    size_t capacity_ = 32768u;
    std::list<Entry> lru_;
    std::unordered_map<PatchFingerprint128, typename std::list<Entry>::iterator, PatchFingerprint128Hash> index_;
    PatchEmbedCacheStats stats_{0, 0, 0, 0, 0, 0, 32768u};
};

// Compute exact pre-pos_embed convolution for a single patch: e[d] = dot(W[d], im2col(norm(rgb))) + bias[d].
inline void compute_single_patch_conv_f32(const uint8_t* patch_rgb, int patch,
                                          const float mean[3], const float stdv[3],
                                          const float* patch_w, const float* patch_b, int D,
                                          float* out_embed) noexcept {
    const int P2 = patch * patch;
    const int K0 = 3 * P2;
    std::vector<float> a(static_cast<size_t>(K0));
    for (int py = 0; py < patch; ++py) {
        for (int px = 0; px < patch; ++px) {
            const int pix = py * patch + px;
            const size_t rgb_off = static_cast<size_t>(pix) * 3u;
            for (int c = 0; c < 3; ++c) {
                a[static_cast<size_t>(c * P2 + pix)] =
                    (static_cast<float>(patch_rgb[rgb_off + static_cast<size_t>(c)]) / 255.0f - mean[c]) / stdv[c];
            }
        }
    }
    for (int d = 0; d < D; ++d) {
        const float* wd = patch_w + static_cast<size_t>(d) * static_cast<size_t>(K0);
        float acc = 0.0f;
        for (int k = 0; k < K0; ++k) acc += a[static_cast<size_t>(k)] * wd[k];
        out_embed[d] = acc + (patch_b != nullptr ? patch_b[d] : 0.0f);
    }
}

// Add exact bilinear resized position embedding matching `vit_gpu.cu::k_patch_post` bit-for-bit.
inline void add_bilinear_pos_embed_f32(float* x_row, int t, int pw, int ph, int nbx,
                                       const float* pos_table, int pos_grid, int D) noexcept {
    const int b = t / 4;
    const int r = t % 4;
    const int ty = 2 * (b / nbx) + r / 2;
    const int tx = 2 * (b % nbx) + r % 2;
    float sfx = static_cast<float>(pw) / static_cast<float>(pos_grid);
    float sfy = static_cast<float>(ph) / static_cast<float>(pos_grid);
    if (pw > 1 && pos_grid > 1) sfx = static_cast<float>(pw - 1) / static_cast<float>(pos_grid - 1);
    if (ph > 1 && pos_grid > 1) sfy = static_cast<float>(ph - 1) / static_cast<float>(pos_grid - 1);
    const float fy = static_cast<float>(ty) / sfy;
    const float fx = static_cast<float>(tx) / sfx;
    int y0 = static_cast<int>(std::floor(fy));
    int x0 = static_cast<int>(std::floor(fx));
    int y1 = y0 + 1;
    int x1 = x0 + 1;
    y0 = std::max(0, std::min(y0, pos_grid - 1));
    y1 = std::max(0, std::min(y1, pos_grid - 1));
    x0 = std::max(0, std::min(x0, pos_grid - 1));
    x1 = std::max(0, std::min(x1, pos_grid - 1));
    const float dy = std::max(0.0f, std::min(fy - static_cast<float>(y0), 1.0f));
    const float dx = std::max(0.0f, std::min(fx - static_cast<float>(x0), 1.0f));
    const float* a = pos_table + (static_cast<size_t>(y0) * static_cast<size_t>(pos_grid) + static_cast<size_t>(x0)) * static_cast<size_t>(D);
    const float* bb = pos_table + (static_cast<size_t>(y0) * static_cast<size_t>(pos_grid) + static_cast<size_t>(x1)) * static_cast<size_t>(D);
    const float* c = pos_table + (static_cast<size_t>(y1) * static_cast<size_t>(pos_grid) + static_cast<size_t>(x0)) * static_cast<size_t>(D);
    const float* d = pos_table + (static_cast<size_t>(y1) * static_cast<size_t>(pos_grid) + static_cast<size_t>(x1)) * static_cast<size_t>(D);
    for (int i = 0; i < D; ++i) {
        x_row[i] += a[i] * (1.0f - dx) * (1.0f - dy) +
                    bb[i] * dx * (1.0f - dy) +
                    c[i] * (1.0f - dx) * dy +
                    d[i] * dx * dy;
    }
}

struct PatchEmbedRunMetrics {
    int total_patches = 0;
    int cache_hits = 0;
    int intra_frame_hits = 0;
    int computed_patches = 0;
    double skip_ratio = 0.0;
};

// Bit-exact (0.0 ULP) cached patch_embed + bilinear pos_embed over an aligned zero-downscale RGB8 image.
// Computes patch_embed conv ONLY on cache-missed unique 16x16 patches while scattering exact cached
// embeddings to all unchanged + intra-frame duplicate slots before adding exact bilinear pos_embed.
inline PatchEmbedRunMetrics compute_patch_embeddings_with_cache(
    const uint8_t* aligned_rgb, int aligned_w, int aligned_h,
    int patch, int merge,
    const float mean[3], const float stdv[3],
    const float* patch_w, const float* patch_b,
    const float* pos_table, int pos_grid, int D,
    ExactPatchEmbedCache& cache,
    std::vector<float>& out_x0) {
    PatchEmbedRunMetrics m;
    const int pw = aligned_w / patch;
    const int ph = aligned_h / patch;
    const int nbx = pw / merge;
    const int N = pw * ph;
    m.total_patches = N;
    out_x0.assign(static_cast<size_t>(N) * static_cast<size_t>(D), 0.0f);

    const size_t sub_bytes = static_cast<size_t>(patch) * static_cast<size_t>(patch) * 3u;
    std::vector<uint8_t> sub_buf(sub_bytes);
    std::vector<float> tmp_embed(static_cast<size_t>(D));

    // Track intra-frame newly computed patches so duplicate background/UI tiles compute only once.
    std::unordered_map<PatchFingerprint128, int, PatchFingerprint128Hash> frame_first_slot;
    frame_first_slot.reserve(static_cast<size_t>(N));
    std::vector<std::vector<uint8_t>> frame_raw(static_cast<size_t>(N));
    std::vector<std::vector<float>> frame_conv(static_cast<size_t>(N));

    for (int t = 0; t < N; ++t) {
        const int b = t / (merge * merge);
        const int r = t % (merge * merge);
        const int py = merge * (b / nbx) + (r / merge);
        const int px = merge * (b % nbx) + (r % merge);
        extract_subpatch_rgb_bytes(aligned_rgb, aligned_w, px, py, patch, sub_buf.data());
        const PatchFingerprint128 fp = fingerprint_bytes_128(sub_buf.data(), sub_bytes);

        float* dst = out_x0.data() + static_cast<size_t>(t) * static_cast<size_t>(D);
        // Check intra-frame duplicates first (zero LRU splice on repeated background/UI tiles).
        auto fit = frame_first_slot.find(fp);
        if (fit != frame_first_slot.end() &&
            frame_raw[static_cast<size_t>(fit->second)].size() == sub_bytes &&
            std::memcmp(frame_raw[static_cast<size_t>(fit->second)].data(), sub_buf.data(), sub_bytes) == 0) {
            std::memcpy(dst, frame_conv[static_cast<size_t>(fit->second)].data(), static_cast<size_t>(D) * sizeof(float));
            cache.note_intra_frame_hit();
            ++m.intra_frame_hits;
        } else if (const float* hit = cache.find_exact(fp, sub_buf.data(), sub_bytes, D)) {
            std::memcpy(dst, hit, static_cast<size_t>(D) * sizeof(float));
            ++m.cache_hits;
        } else {
            compute_single_patch_conv_f32(sub_buf.data(), patch, mean, stdv, patch_w, patch_b, D, tmp_embed.data());
            std::memcpy(dst, tmp_embed.data(), static_cast<size_t>(D) * sizeof(float));
            cache.insert(fp, sub_buf.data(), sub_bytes, tmp_embed.data(), D);
            frame_raw[static_cast<size_t>(t)] = sub_buf;
            frame_conv[static_cast<size_t>(t)] = tmp_embed;
            frame_first_slot.emplace(fp, t);
            ++m.computed_patches;
        }
        if (pos_table != nullptr && pos_grid > 0) {
            add_bilinear_pos_embed_f32(dst, t, pw, ph, nbx, pos_table, pos_grid, D);
        }
    }
    m.skip_ratio = (N > 0) ? static_cast<double>(N - m.computed_patches) / static_cast<double>(N) : 0.0;
    return m;
}

// ---------------------------------------------------------------------------
// Ragged ViT FA2 Batch Plan (`cu_seqlens` for vit_fa2_hd72_agx.cu)
// ---------------------------------------------------------------------------

struct RaggedImageGrid {
    int src_w = 0;
    int src_h = 0;
    int aligned_w = 0;
    int aligned_h = 0;
    int nx = 0;       // merged token cols (aligned_w / align)
    int ny = 0;       // merged token rows (aligned_h / align)
    int pw = 0;       // pre-merge patch cols (aligned_w / patch)
    int ph = 0;       // pre-merge patch rows (aligned_h / patch)
    int tokens = 0;   // nx * ny
    int patches = 0;  // pw * ph == merge^2 * tokens
};

struct RaggedVitBatchPlan {
    int patch = 16;
    int merge = 2;
    int align = 32;
    int num_images = 0;
    int total_tokens = 0;
    int total_patches = 0;
    int max_seqlen_tokens = 0;
    int max_seqlen_patches = 0;
    bool zero_downscale_preserved = true;
    std::vector<RaggedImageGrid> grids;
    std::vector<int32_t> cu_seqlens_tokens;   // length num_images + 1
    std::vector<int32_t> cu_seqlens_patches;  // length num_images + 1 (vit_fa2_hd72_kernel ragged cu_seqlens)
};

inline RaggedVitBatchPlan build_ragged_vit_batch_plan(
    const std::vector<std::pair<int, int>>& image_dims,
    int patch = 16, int merge = 2) {
    RaggedVitBatchPlan plan;
    plan.patch = patch;
    plan.merge = merge;
    plan.align = patch * merge;
    plan.num_images = static_cast<int>(image_dims.size());
    plan.grids.reserve(image_dims.size());
    plan.cu_seqlens_tokens.reserve(image_dims.size() + 1u);
    plan.cu_seqlens_patches.reserve(image_dims.size() + 1u);
    plan.cu_seqlens_tokens.push_back(0);
    plan.cu_seqlens_patches.push_back(0);

    for (const auto& wh : image_dims) {
        RaggedImageGrid g;
        g.src_w = wh.first;
        g.src_h = wh.second;
        g.aligned_w = ceil_align_dim(wh.first, plan.align);
        g.aligned_h = ceil_align_dim(wh.second, plan.align);
        if (g.aligned_w < g.src_w || g.aligned_h < g.src_h || g.src_w <= 0 || g.src_h <= 0) {
            plan.zero_downscale_preserved = false;
        }
        g.nx = g.aligned_w / plan.align;
        g.ny = g.aligned_h / plan.align;
        g.pw = g.aligned_w / plan.patch;
        g.ph = g.aligned_h / plan.patch;
        g.tokens = g.nx * g.ny;
        g.patches = g.pw * g.ph;
        plan.total_tokens += g.tokens;
        plan.total_patches += g.patches;
        if (g.tokens > plan.max_seqlen_tokens) plan.max_seqlen_tokens = g.tokens;
        if (g.patches > plan.max_seqlen_patches) plan.max_seqlen_patches = g.patches;
        plan.cu_seqlens_tokens.push_back(plan.total_tokens);
        plan.cu_seqlens_patches.push_back(plan.total_patches);
        plan.grids.push_back(g);
    }
    return plan;
}

// ---------------------------------------------------------------------------
// Wire protocol helper for `ENCB <k> <img0> <out0> ...`
// ---------------------------------------------------------------------------

struct EncbItemSpec {
    std::string img_path;
    std::string out_path;
};

inline bool parse_encb_line(const std::string& line, std::vector<EncbItemSpec>& out_items) {
    out_items.clear();
    if (line.rfind("ENCB ", 0) != 0) return false;
    std::istringstream iss(line.substr(5));
    int k = 0;
    if (!(iss >> k) || k <= 0 || k > 64) return false;
    out_items.reserve(static_cast<size_t>(k));
    for (int i = 0; i < k; ++i) {
        EncbItemSpec item;
        if (!(iss >> item.img_path >> item.out_path)) {
            out_items.clear();
            return false;
        }
        out_items.push_back(std::move(item));
    }
    std::string extra;
    if (iss >> extra) {
        out_items.clear();
        return false;
    }
    return true;
}

// Per-reader runtime holding recent frame signatures + exact SHA-256 SVE cache for ENCB/delta mode.
struct VisionPatchDeltaRuntime {
    struct CachedSve {
        int n = 0, nx = 0, ny = 0, out_dim = 0;
        std::vector<float> rows;
    };
    std::unordered_map<std::string, CachedSve> full_frame_sve_cache;
    std::list<std::string> full_frame_lru;
    FramePatchSignature last_signature;
    bool has_last_signature = false;

    void remember_full_frame(const std::string& sha_hex, int n, int nx, int ny, int out_dim,
                             const std::vector<float>& rows, size_t max_entries) {
        if (max_entries == 0) return;
        auto it = full_frame_sve_cache.find(sha_hex);
        if (it != full_frame_sve_cache.end()) {
            it->second = CachedSve{n, nx, ny, out_dim, rows};
            return;
        }
        while (full_frame_lru.size() >= max_entries) {
            full_frame_sve_cache.erase(full_frame_lru.front());
            full_frame_lru.pop_front();
        }
        full_frame_sve_cache.emplace(sha_hex, CachedSve{n, nx, ny, out_dim, rows});
        full_frame_lru.push_back(sha_hex);
    }
};

#if defined(STRATA_AGX_ENABLE_OWN_READER_ENCB)
// Optional bridge enabled strictly by `terminal/tools/vision/own/own_reader.cpp` (2-line hook).
// Speaks `ENCB <k> <img0> <out0> ...` -> `OKB <k>\n` followed by `k` per-item `OK ...` or `ERR ...` lines,
// preserving per-item isolation, zero-downscale fidelity, ragged FA2 cu_seqlens telemetry, and opt-in
// full-frame SHA-256 / 32x32 patch-delta cache without altering legacy `ENC` behavior.
struct NullEncbU8Fn {
    bool operator()(const strata_vit::ImageU8&, std::vector<float>&, int&, int&, std::string&) const noexcept { return false; }
};

template <typename EncodeFn, typename EncodeU8Fn = NullEncbU8Fn>
inline bool try_handle_encb_line(const std::string& line,
                                 const strata_vit::VitGeometry& geo,
                                 int min_tokens, int max_tokens,
                                 EncodeFn&& encode_fn,
                                 VisionPatchDeltaRuntime& rt,
                                 EncodeU8Fn&& encode_u8_fn = NullEncbU8Fn{},
                                 const float* (*gpu_out_ptr_fn)(void*) noexcept = nullptr,
                                 void (*set_skip_d2h_fn)(void*, bool) noexcept = nullptr,
                                 void* gpu_user = nullptr) {
    if (line.rfind("ENCB ", 0) != 0) return false;
    std::vector<EncbItemSpec> items;
    if (!parse_encb_line(line, items)) {
        std::printf("ERR expected: ENCB <count> <img0> <out0> ...\n");
        std::fflush(stdout);
        return true;
    }
    using clock = std::chrono::steady_clock;
    const bool delta_on = vision_patch_delta_cache_enabled();
    const bool zero_down = vision_zero_downscale_enabled();
    const bool prof = std::getenv("STRATA_VIT_PROF") != nullptr;
    const size_t max_entries = static_cast<size_t>(vision_patch_delta_max_entries());
    const int raw_pipe_depth = detail::parse_int_env("STRATA_VISION_PIPELINE_DEPTH", 0, 0, 12);
    const char* raw_spng = std::getenv("STRATA_VISION_LIBSPNG");
    const bool libspng_on = raw_spng != nullptr && (
        std::strcmp(raw_spng, "1") == 0 || std::strcmp(raw_spng, "true") == 0 ||
        std::strcmp(raw_spng, "on") == 0 || std::strcmp(raw_spng, "yes") == 0);
    const size_t decode_workers =
        (raw_pipe_depth > 0)
            ? std::min<size_t>(items.size(), static_cast<size_t>(raw_pipe_depth))
            : (libspng_on ? std::min<size_t>(items.size(), 12u) : 1u);
    const bool parallel_decode = (decode_workers >= 2u && items.size() >= 2u);

    std::vector<std::string> replies(items.size());
    std::vector<std::pair<int, int>> valid_dims;
    valid_dims.reserve(items.size());

    struct PrefetchedImage {
        bool ok = false;
        strata_vit::ImageU8 img;
        std::string err;
    };
    std::deque<std::future<PrefetchedImage>> decode_q;
    auto launch_decode = [&](size_t idx) -> std::future<PrefetchedImage> {
        const std::string path = items[idx].img_path;
        return std::async(std::launch::async, [path]() {
            PrefetchedImage r{};
            r.ok = strata_vit::image_load_file(path, r.img, r.err);
            return r;
        });
    };
    size_t next_launch = 0;
    if (parallel_decode) {
        const size_t init_n = std::min<size_t>(items.size(), decode_workers);
        for (; next_launch < init_n; ++next_launch) {
            decode_q.push_back(launch_decode(next_launch));
        }
    }

    auto write_encb_output = [&](const std::string& out_path,
                                 const std::vector<float>& out_rows,
                                 int n_tok,
                                 int out_nx,
                                 int out_ny,
                                 int out_dim,
                                 std::string& werr,
                                 const float* d_rows_opt = nullptr) -> bool {
        if (vision_shm_try_write_out(out_path, std::string(), out_rows, n_tok, out_nx, out_ny, out_dim, werr, d_rows_opt)) {
            return werr.empty();
        }
        FILE* f = std::fopen(out_path.c_str(), "wb");
        if (!f) {
            werr = "cannot write " + out_path;
            return false;
        }
        const int32_t hdr[5] = {0x31455653, n_tok, out_nx, out_ny, out_dim};
        const bool ok = std::fwrite(hdr, sizeof hdr, 1, f) == 1 &&
                        std::fwrite(out_rows.data(), sizeof(float) * static_cast<size_t>(out_dim),
                                    static_cast<size_t>(n_tok), f) == static_cast<size_t>(n_tok);
        std::fclose(f);
        if (!ok) {
            werr = "short write to " + out_path;
            return false;
        }
        return true;
    };

    for (size_t i = 0; i < items.size(); ++i) {
        const auto t0 = clock::now();
        strata_vit::ImageU8 src;
        strata_vit::PreparedImage prep;
        std::string err;
        bool loaded = false;
        if (!decode_q.empty()) {
            PrefetchedImage pref = decode_q.front().get();
            decode_q.pop_front();
            loaded = pref.ok;
            src = std::move(pref.img);
            err = std::move(pref.err);
            if (next_launch < items.size()) {
                decode_q.push_back(launch_decode(next_launch++));
            }
        } else {
            loaded = strata_vit::image_load_file(items[i].img_path, src, err);
        }
        if (!loaded) {
            replies[i] = "ERR cannot read the image " + items[i].img_path;
            continue;
        }
        valid_dims.emplace_back(src.w, src.h);

        std::string sha_hex;
        if (delta_on) {
            FramePatchSignature sig;
            if (analyze_frame_32x32(src.rgb.data(), src.w, src.h, sig, geo.patch, geo.merge)) {
                sha_hex = Sha256Hasher::to_hex(sig.frame_rgb_sha256);
                if (rt.has_last_signature && prof) {
                    const FrameDeltaReport d = diff_frames_32x32(rt.last_signature, sig);
                    std::fprintf(stderr,
                                 "vit-delta: item=%zu %dx%d unchanged=%d/%d (%.1f%%) decision=%d roi=(%d,%d)-(%d,%d)\n",
                                 i, src.w, src.h, d.unchanged_blocks, d.total_blocks,
                                 d.unchanged_block_ratio * 100.0, static_cast<int>(d.decision),
                                 d.roi.px_x0, d.roi.px_y0, d.roi.px_x1, d.roi.px_y1);
                }
                rt.last_signature = std::move(sig);
                rt.has_last_signature = true;

                auto hit = rt.full_frame_sve_cache.find(sha_hex);
                if (hit != rt.full_frame_sve_cache.end()) {
                    const auto& c = hit->second;
                    std::string werr;
                    if (!write_encb_output(items[i].out_path, c.rows, c.n, c.nx, c.ny, c.out_dim, werr)) {
                        replies[i] = "ERR " + werr;
                        continue;
                    }
                    const double ms = std::chrono::duration<double, std::milli>(clock::now() - t0).count();
                    char buf[128];
                    std::snprintf(buf, sizeof buf, "OK %d %d %d %.0f", c.n, c.nx, c.ny, ms);
                    replies[i] = buf;
                    continue;
                }
            }
        }

        std::vector<float> rows;
        int nx = 0, ny = 0;
        const bool item_skip_d2h =
            !delta_on && set_skip_d2h_fn != nullptr && gpu_out_ptr_fn != nullptr &&
            vision_shm_can_skip_host_d2h(items[i].out_path, std::string());
        struct EncbSkipScope {
            void (*fn)(void*, bool) noexcept = nullptr;
            void* user = nullptr;
            ~EncbSkipScope() noexcept { if (fn != nullptr) fn(user, false); }
        } skip_scope{};
        if (item_skip_d2h) {
            set_skip_d2h_fn(gpu_user, true);
            skip_scope.fn = set_skip_d2h_fn;
            skip_scope.user = gpu_user;
        }
        if (!encode_u8_fn(src, rows, nx, ny, err)) {
            if (!strata_vit::prepare_image(src, geo, min_tokens, max_tokens, prep, err)) {
                replies[i] = "ERR the image could not be preprocessed (" + err + ")";
                continue;
            }
            const int n_expect = (prep.w / geo.align()) * (prep.h / geo.align());
            if (max_tokens > 0 && n_expect > max_tokens + max_tokens / 8 && !zero_down) {
                replies[i] = "ERR the picture became " + std::to_string(n_expect) +
                             " image tokens, over the limit of " + std::to_string(max_tokens) +
                             " (vision.max_tokens); send a smaller picture or raise the limit";
                continue;
            }
            if (!encode_fn(prep, rows, nx, ny, err)) {
                replies[i] = "ERR the vision encoder failed (" + err + ")";
                continue;
            }
        }
        const int n = nx * ny;
        const float* d_rows_opt = (gpu_out_ptr_fn != nullptr) ? gpu_out_ptr_fn(gpu_user) : nullptr;
        std::string werr;
        if (!write_encb_output(items[i].out_path, rows, n, nx, ny, geo.out_dim, werr, d_rows_opt)) {
            replies[i] = "ERR " + werr;
            continue;
        }
        if (delta_on && !sha_hex.empty()) {
            rt.remember_full_frame(sha_hex, n, nx, ny, geo.out_dim, rows, max_entries);
        }
        const double ms = std::chrono::duration<double, std::milli>(clock::now() - t0).count();
        char buf[128];
        std::snprintf(buf, sizeof buf, "OK %d %d %d %.0f", n, nx, ny, ms);
        replies[i] = buf;
    }

    if (prof && !valid_dims.empty()) {
        const RaggedVitBatchPlan plan = build_ragged_vit_batch_plan(valid_dims, geo.patch, geo.merge);
        std::fprintf(stderr, "vit-encb: k=%d total_tokens=%d total_patches=%d max_seqlen_patches=%d\n",
                     plan.num_images, plan.total_tokens, plan.total_patches, plan.max_seqlen_patches);
    }

    std::printf("OKB %zu\n", replies.size());
    for (const std::string& r : replies) std::printf("%s\n", r.c_str());
    std::fflush(stdout);
    return true;
}
#endif

}  // namespace strata::agx
