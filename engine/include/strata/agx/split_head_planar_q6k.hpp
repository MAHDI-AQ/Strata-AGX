#pragma once
// include/strata/agx/split_head_planar_q6k.hpp - In-Place 16-Row Block-Planar Q6_K (hi4/lo2)
// Geometry, MMA-Paired Bit Layout, Exact CPU Pack/Unpack, and Directed-Rounding Outward-Enclosure
// Reference Math (`STRATA_SPLIT_HEAD_PLANAR_Q6K=1`, default 0).
//
// Pure C++20 header (zero CUDA runtime header dependencies) so offline CPU unit tests and GPU
// kernels share identical byte offsets, bit packing, and soundness invariants.
//
// Layout invariant (+0.00 MiB extra VRAM):
//   - Standard AoS Q6_K row (K = nsb * 256, nsb = K / 256): nsb * 210 B (1,680 B for K = 2,048).
//   - Each 16-row tile (tile = r >> 4, lr = r & 15) occupies 16 * nsb * 210 B = 26,880 B (K = 2,048),
//     partitioned into 4 128B-aligned planes:
//       * Plane 0 `hi4` (q >> 2, 4b): [0               .. 16*nsb*128)  (1,024 B/row, 128 B/sb)
//       * Plane 1 `sc`  (int8_t[16]): [16*nsb*128      .. 16*nsb*144)  (  128 B/row,  16 B/sb)
//       * Plane 2 `d`   (fp16):       [16*nsb*144      .. 16*nsb*146)  (   16 B/row,   2 B/sb)
//       * Plane 3 `lo2` (q & 3, 2b):  [16*nsb*146      .. 16*nsb*210)  (  512 B/row,  64 B/sb)
//   - Trailing rows (r >= n_full_tiles * 16 when rows % 16 != 0) occupy 1 * nsb * 210 B per row at
//     the tail base using identical per-row plane offsets [0, nsb*128, nsb*144, nsb*146].
//   - Inside each (row, sb), half16=0 (sub=2*b) and half16=1 (sub=2*b+1) are MMA-paired side by side
//     per (b=0..7, tig=0..3):
//       * hi4_pair[b*4 + tig] (uint32_t): low 16b = 4 nibbles half16=0, high 16b = 4 nibbles half16=1
//       * lo2_pair[b*4 + tig] (uint16_t): low  8b = 4x2b half16=0,      high  8b = 4x2b half16=1

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace strata::agx {

inline constexpr int kPlanarQ6kTileRows       = 16;
inline constexpr int kPlanarQ6kAosBlockBytes  = 210;
inline constexpr int kPlanarQ6kHi4SbBytes     = 128;   // 32 x uint32_t per superblock (256 weights * 4b)
inline constexpr int kPlanarQ6kScSbBytes      = 16;    // 16 x int8_t per superblock
inline constexpr int kPlanarQ6kDSbBytes       = 2;     // 1 x uint16_t fp16 per superblock
inline constexpr int kPlanarQ6kLo2SbBytes     = 64;    // 32 x uint16_t per superblock (256 weights * 2b)
inline constexpr int kPlanarQ6kMaxNsb         = 8;     // Supports K <= 2,048 in 26,880 B static SMEM

static_assert(kPlanarQ6kHi4SbBytes + kPlanarQ6kScSbBytes + kPlanarQ6kDSbBytes + kPlanarQ6kLo2SbBytes ==
                  kPlanarQ6kAosBlockBytes,
              "Planar Q6_K planes must preserve exact +0.00 MiB total byte footprint");

inline constexpr size_t planar_q6k_row_bytes(int n_in) noexcept {
    return static_cast<size_t>(n_in / 256) * static_cast<size_t>(kPlanarQ6kAosBlockBytes);
}

inline constexpr size_t planar_q6k_tile16_bytes(int n_in) noexcept {
    return static_cast<size_t>(kPlanarQ6kTileRows) * planar_q6k_row_bytes(n_in);
}

inline constexpr size_t planar_q6k_tile_hi4_off(int nsb) noexcept {
    (void) nsb;
    return 0u;
}
inline constexpr size_t planar_q6k_tile_sc_off(int nsb) noexcept {
    return static_cast<size_t>(kPlanarQ6kTileRows) * static_cast<size_t>(nsb) * kPlanarQ6kHi4SbBytes;
}
inline constexpr size_t planar_q6k_tile_d_off(int nsb) noexcept {
    return planar_q6k_tile_sc_off(nsb) +
           static_cast<size_t>(kPlanarQ6kTileRows) * static_cast<size_t>(nsb) * kPlanarQ6kScSbBytes;
}
inline constexpr size_t planar_q6k_tile_lo2_off(int nsb) noexcept {
    return planar_q6k_tile_d_off(nsb) +
           static_cast<size_t>(kPlanarQ6kTileRows) * static_cast<size_t>(nsb) * kPlanarQ6kDSbBytes;
}

inline constexpr size_t planar_q6k_tail_hi4_off(int nsb) noexcept {
    (void) nsb;
    return 0u;
}
inline constexpr size_t planar_q6k_tail_sc_off(int nsb) noexcept {
    return static_cast<size_t>(nsb) * kPlanarQ6kHi4SbBytes;
}
inline constexpr size_t planar_q6k_tail_d_off(int nsb) noexcept {
    return planar_q6k_tail_sc_off(nsb) + static_cast<size_t>(nsb) * kPlanarQ6kScSbBytes;
}
inline constexpr size_t planar_q6k_tail_lo2_off(int nsb) noexcept {
    return planar_q6k_tail_d_off(nsb) + static_cast<size_t>(nsb) * kPlanarQ6kDSbBytes;
}

static_assert(planar_q6k_tile16_bytes(2048) == 26880u, "K=2048 16-row tile must be exactly 26,880 B");
static_assert(planar_q6k_tile_sc_off(8) == 16384u, "K=2048 tile sc offset must be 16,384 B");
static_assert(planar_q6k_tile_d_off(8) == 18432u, "K=2048 tile d offset must be 18,432 B");
static_assert(planar_q6k_tile_lo2_off(8) == 18688u, "K=2048 tile lo2 offset must be 18,688 B");
static_assert(planar_q6k_tail_sc_off(8) == 1024u && planar_q6k_tail_d_off(8) == 1152u &&
                  planar_q6k_tail_lo2_off(8) == 1168u,
              "K=2048 tail-row plane offsets must be [0, 1024, 1152, 1168]");

/// Geometry gate for in-place planar Q6_K repack (supports K <= 2,048, K % 256 == 0;
/// odd tail rows additionally require 16B-aligned row_bytes, e.g. K == 2,048 -> 1,680 B).
inline constexpr bool planar_q6k_geometry_supported(int ggml_type, int n_in, int rows) noexcept {
    if (ggml_type != 14 || n_in < 256 || (n_in % 256) != 0 || (n_in / 256) > kPlanarQ6kMaxNsb || rows <= 0) {
        return false;
    }
    if ((rows % kPlanarQ6kTileRows) != 0 && (planar_q6k_row_bytes(n_in) % 16u) != 0u) {
        return false;
    }
    return true;
}

/// Pure IEEE-754 binary16 -> binary32 conversion (zero CUDA header dependency).
inline float planar_q6k_fp16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

/// Extract one 6-bit unsigned Q6_K quant `q` in [0..63] from AoS 210 B block `blk`
/// at `(n in 0..1, qid in 0..3, half16 in 0..1, idx16 in 0..15)`.
inline uint8_t planar_q6k_extract_aos_q6(const uint8_t* blk, int n, int qid, int half16, int idx16) noexcept {
    const int l = half16 * 16 + idx16;
    const uint8_t qh_byte = blk[128 + 32 * n + l];
    const uint8_t ql_byte = blk[64 * n + (qid & 1) * 32 + l];
    const uint8_t lo4 = (qid < 2) ? static_cast<uint8_t>(ql_byte & 0x0Fu)
                                  : static_cast<uint8_t>((ql_byte >> 4) & 0x0Fu);
    const uint8_t hi2 = static_cast<uint8_t>((qh_byte >> (2 * qid)) & 0x03u);
    return static_cast<uint8_t>(lo4 | (hi2 << 4));
}

/// Pack one AoS 210 B Q6_K superblock into MMA-paired planar slices:
///   - `hi4_dst[32]` (`uint32_t`): index `b*4 + tig`, low 16b = half16=0, high 16b = half16=1
///   - `sc_dst[16]`  (`int8_t`)
///   - `*d_dst`      (`uint16_t` fp16)
///   - `lo2_dst[32]` (`uint16_t`): index `b*4 + tig`, low 8b = half16=0, high 8b = half16=1
inline void planar_q6k_pack_sb_cpu(const uint8_t* aos_blk, uint8_t* hi4_dst_bytes,
                                   int8_t* sc_dst, uint16_t* d_dst, uint8_t* lo2_dst_bytes) noexcept {
    std::memcpy(sc_dst, aos_blk + 192, 16);
    std::memcpy(d_dst, aos_blk + 208, 2);
    for (int n = 0; n < 2; ++n) {
        for (int qid = 0; qid < 4; ++qid) {
            const int b = 4 * n + qid;
            for (int tig = 0; tig < 4; ++tig) {
                uint32_t h0 = 0u, h1 = 0u;
                uint16_t l0 = 0u, l1 = 0u;
                for (int i = 0; i < 4; ++i) {
                    const uint8_t q0 = planar_q6k_extract_aos_q6(aos_blk, n, qid, 0, tig * 4 + i);
                    const uint8_t q1 = planar_q6k_extract_aos_q6(aos_blk, n, qid, 1, tig * 4 + i);
                    h0 |= static_cast<uint32_t>((q0 >> 2) & 0x0Fu) << (4 * i);
                    h1 |= static_cast<uint32_t>((q1 >> 2) & 0x0Fu) << (4 * i);
                    l0 |= static_cast<uint16_t>(q0 & 0x03u) << (2 * i);
                    l1 |= static_cast<uint16_t>(q1 & 0x03u) << (2 * i);
                }
                const uint32_t hp = h0 | (h1 << 16);
                const uint16_t lp = static_cast<uint16_t>(l0 | (l1 << 8));
                std::memcpy(hi4_dst_bytes + static_cast<size_t>(b * 4 + tig) * 4u, &hp, 4);
                std::memcpy(lo2_dst_bytes + static_cast<size_t>(b * 4 + tig) * 2u, &lp, 2);
            }
        }
    }
}

/// Unpack one MMA-paired planar Q6_K superblock back into an exact 210 B GGUF AoS Q6_K block
/// (`memcmp == 0` bit-identical round-trip).
inline void planar_q6k_unpack_sb_cpu(const uint8_t* hi4_src_bytes, const int8_t* sc_src,
                                     uint16_t d_src, const uint8_t* lo2_src_bytes, uint8_t* aos_blk) noexcept {
    std::memset(aos_blk, 0, kPlanarQ6kAosBlockBytes);
    std::memcpy(aos_blk + 192, sc_src, 16);
    std::memcpy(aos_blk + 208, &d_src, 2);
    for (int n = 0; n < 2; ++n) {
        for (int qid = 0; qid < 4; ++qid) {
            const int b = 4 * n + qid;
            for (int tig = 0; tig < 4; ++tig) {
                uint32_t hp = 0u;
                uint16_t lp = 0u;
                std::memcpy(&hp, hi4_src_bytes + static_cast<size_t>(b * 4 + tig) * 4u, 4);
                std::memcpy(&lp, lo2_src_bytes + static_cast<size_t>(b * 4 + tig) * 2u, 2);
                for (int half16 = 0; half16 < 2; ++half16) {
                    const uint32_t h16 = (half16 == 0) ? (hp & 0xFFFFu) : (hp >> 16);
                    const uint32_t l8  = (half16 == 0) ? (lp & 0xFFu) : (lp >> 8);
                    for (int i = 0; i < 4; ++i) {
                        const uint8_t hi4 = static_cast<uint8_t>((h16 >> (4 * i)) & 0x0Fu);
                        const uint8_t lo2 = static_cast<uint8_t>((l8 >> (2 * i)) & 0x03u);
                        const uint8_t q6  = static_cast<uint8_t>((hi4 << 2) | lo2);
                        const uint8_t ql4 = static_cast<uint8_t>(q6 & 0x0Fu);
                        const uint8_t qh2 = static_cast<uint8_t>((q6 >> 4) & 0x03u);
                        const int l = half16 * 16 + tig * 4 + i;
                        const int ql_idx = 64 * n + (qid & 1) * 32 + l;
                        const int qh_idx = 128 + 32 * n + l;
                        aos_blk[ql_idx] |= (qid < 2) ? ql4 : static_cast<uint8_t>(ql4 << 4);
                        aos_blk[qh_idx] |= static_cast<uint8_t>(qh2 << (2 * qid));
                    }
                }
            }
        }
    }
}

/// In-place CPU repack of `[rows, nsb * 210]` AoS Q6_K weights into 16-row block-planar layout
/// (+ exact per-row planar layout for trailing `rows % 16` rows). Returns true iff any `d` scale
/// was non-finite.
inline bool planar_q6k_repack_inplace_cpu(uint8_t* weights, int n_in, int rows) {
    const int nsb = n_in / 256;
    const size_t rb = planar_q6k_row_bytes(n_in);
    const int n_tiles = rows / kPlanarQ6kTileRows;
    const size_t tile_b = planar_q6k_tile16_bytes(n_in);
    bool any_nf = false;

    std::vector<uint8_t> tmp(tile_b);
    for (int t = 0; t < n_tiles; ++t) {
        uint8_t* base = weights + static_cast<size_t>(t) * tile_b;
        std::memcpy(tmp.data(), base, tile_b);
        uint8_t* p_hi4 = base + planar_q6k_tile_hi4_off(nsb);
        uint8_t* p_sc  = base + planar_q6k_tile_sc_off(nsb);
        uint8_t* p_d   = base + planar_q6k_tile_d_off(nsb);
        uint8_t* p_lo2 = base + planar_q6k_tile_lo2_off(nsb);
        for (int lr = 0; lr < kPlanarQ6kTileRows; ++lr) {
            const uint8_t* src_row = tmp.data() + static_cast<size_t>(lr) * rb;
            for (int sb = 0; sb < nsb; ++sb) {
                uint16_t d_bits = 0u;
                planar_q6k_pack_sb_cpu(
                    src_row + static_cast<size_t>(sb) * kPlanarQ6kAosBlockBytes,
                    p_hi4 + (static_cast<size_t>(lr) * nsb + sb) * kPlanarQ6kHi4SbBytes,
                    reinterpret_cast<int8_t*>(p_sc + (static_cast<size_t>(lr) * nsb + sb) * kPlanarQ6kScSbBytes),
                    &d_bits,
                    p_lo2 + (static_cast<size_t>(lr) * nsb + sb) * kPlanarQ6kLo2SbBytes);
                std::memcpy(p_d + (static_cast<size_t>(lr) * nsb + sb) * kPlanarQ6kDSbBytes, &d_bits, 2);
                if (!std::isfinite(planar_q6k_fp16_to_f32(d_bits))) any_nf = true;
            }
        }
    }

    std::vector<uint8_t> rtmp(rb);
    for (int r = n_tiles * kPlanarQ6kTileRows; r < rows; ++r) {
        uint8_t* base = weights + static_cast<size_t>(r) * rb;
        std::memcpy(rtmp.data(), base, rb);
        uint8_t* p_hi4 = base + planar_q6k_tail_hi4_off(nsb);
        uint8_t* p_sc  = base + planar_q6k_tail_sc_off(nsb);
        uint8_t* p_d   = base + planar_q6k_tail_d_off(nsb);
        uint8_t* p_lo2 = base + planar_q6k_tail_lo2_off(nsb);
        for (int sb = 0; sb < nsb; ++sb) {
            uint16_t d_bits = 0u;
            planar_q6k_pack_sb_cpu(
                rtmp.data() + static_cast<size_t>(sb) * kPlanarQ6kAosBlockBytes,
                p_hi4 + static_cast<size_t>(sb) * kPlanarQ6kHi4SbBytes,
                reinterpret_cast<int8_t*>(p_sc + static_cast<size_t>(sb) * kPlanarQ6kScSbBytes),
                &d_bits,
                p_lo2 + static_cast<size_t>(sb) * kPlanarQ6kLo2SbBytes);
            std::memcpy(p_d + static_cast<size_t>(sb) * kPlanarQ6kDSbBytes, &d_bits, 2);
            if (!std::isfinite(planar_q6k_fp16_to_f32(d_bits))) any_nf = true;
        }
    }
    return any_nf;
}

/// Gather one row `row_idx` from planar Q6_K storage back into exact AoS GGUF `Q6_K` bytes.
inline void planar_q6k_unpack_row_cpu(const uint8_t* planar_w, int n_in, int total_rows,
                                      int row_idx, uint8_t* aos_row_dst) noexcept {
    const int nsb = n_in / 256;
    const size_t rb = planar_q6k_row_bytes(n_in);
    const int n_tiles = total_rows / kPlanarQ6kTileRows;
    const int full_rows = n_tiles * kPlanarQ6kTileRows;
    const uint8_t* p_hi4 = nullptr;
    const uint8_t* p_sc = nullptr;
    const uint8_t* p_d = nullptr;
    const uint8_t* p_lo2 = nullptr;
    if (row_idx < full_rows) {
        const int tile = row_idx / kPlanarQ6kTileRows;
        const int lr   = row_idx % kPlanarQ6kTileRows;
        const uint8_t* base = planar_w + static_cast<size_t>(tile) * planar_q6k_tile16_bytes(n_in);
        p_hi4 = base + planar_q6k_tile_hi4_off(nsb) + static_cast<size_t>(lr) * nsb * kPlanarQ6kHi4SbBytes;
        p_sc  = base + planar_q6k_tile_sc_off(nsb)  + static_cast<size_t>(lr) * nsb * kPlanarQ6kScSbBytes;
        p_d   = base + planar_q6k_tile_d_off(nsb)   + static_cast<size_t>(lr) * nsb * kPlanarQ6kDSbBytes;
        p_lo2 = base + planar_q6k_tile_lo2_off(nsb) + static_cast<size_t>(lr) * nsb * kPlanarQ6kLo2SbBytes;
    } else {
        const uint8_t* base = planar_w + static_cast<size_t>(row_idx) * rb;
        p_hi4 = base + planar_q6k_tail_hi4_off(nsb);
        p_sc  = base + planar_q6k_tail_sc_off(nsb);
        p_d   = base + planar_q6k_tail_d_off(nsb);
        p_lo2 = base + planar_q6k_tail_lo2_off(nsb);
    }
    for (int sb = 0; sb < nsb; ++sb) {
        uint16_t d_bits = 0u;
        std::memcpy(&d_bits, p_d + static_cast<size_t>(sb) * kPlanarQ6kDSbBytes, 2);
        planar_q6k_unpack_sb_cpu(
            p_hi4 + static_cast<size_t>(sb) * kPlanarQ6kHi4SbBytes,
            reinterpret_cast<const int8_t*>(p_sc + static_cast<size_t>(sb) * kPlanarQ6kScSbBytes),
            d_bits,
            p_lo2 + static_cast<size_t>(sb) * kPlanarQ6kLo2SbBytes,
            aos_row_dst + static_cast<size_t>(sb) * kPlanarQ6kAosBlockBytes);
    }
}

/// CPU Form B exact-dot & outward-enclosure reference for one planar Q6_K row against a Q8_1 vector
/// (`xq_i8[n_in]`, `dx[n_in/32]`). Verifies `lo <= y_exact <= hi` (with 1.002x + 1e-6 safety margin).
struct PlanarQ6kRowBoundRef {
    float y_exact = 0.0f;   // Exact (chunk, n, half16, qid) FMA order matching bm64_eval_q6k_nrange
    float c_form_b = 0.0f;  // Form B center using hi4 plane only
    float m_bound = 0.0f;   // Upper bound on |y - c| from |dw| * |dx| * 1.5 * sum|xq|
    float lo = 0.0f;        // Sound lower enclosure
    float hi = 0.0f;        // Sound upper enclosure
    bool  nonfinite = false;
};

inline PlanarQ6kRowBoundRef planar_q6k_eval_row_ref_cpu(const uint8_t* planar_w, int n_in, int total_rows,
                                                        int row_idx, const int8_t* xq_i8, const float* dx_blk) noexcept {
    PlanarQ6kRowBoundRef out{};
    const int nsb = n_in / 256;
    const size_t rb = planar_q6k_row_bytes(n_in);
    const int n_tiles = total_rows / kPlanarQ6kTileRows;
    const int full_rows = n_tiles * kPlanarQ6kTileRows;
    const uint8_t* p_hi4 = nullptr;
    const uint8_t* p_sc = nullptr;
    const uint8_t* p_d = nullptr;
    const uint8_t* p_lo2 = nullptr;
    if (row_idx < full_rows) {
        const int tile = row_idx / kPlanarQ6kTileRows;
        const int lr   = row_idx % kPlanarQ6kTileRows;
        const uint8_t* base = planar_w + static_cast<size_t>(tile) * planar_q6k_tile16_bytes(n_in);
        p_hi4 = base + planar_q6k_tile_hi4_off(nsb) + static_cast<size_t>(lr) * nsb * kPlanarQ6kHi4SbBytes;
        p_sc  = base + planar_q6k_tile_sc_off(nsb)  + static_cast<size_t>(lr) * nsb * kPlanarQ6kScSbBytes;
        p_d   = base + planar_q6k_tile_d_off(nsb)   + static_cast<size_t>(lr) * nsb * kPlanarQ6kDSbBytes;
        p_lo2 = base + planar_q6k_tile_lo2_off(nsb) + static_cast<size_t>(lr) * nsb * kPlanarQ6kLo2SbBytes;
    } else {
        const uint8_t* base = planar_w + static_cast<size_t>(row_idx) * rb;
        p_hi4 = base + planar_q6k_tail_hi4_off(nsb);
        p_sc  = base + planar_q6k_tail_sc_off(nsb);
        p_d   = base + planar_q6k_tail_d_off(nsb);
        p_lo2 = base + planar_q6k_tail_lo2_off(nsb);
    }

    float y_acc = 0.0f;
    float c_acc = 0.0f;
    float m_acc = 0.0f;
    for (int sb = 0; sb < nsb; ++sb) {
        uint16_t d_bits = 0u;
        std::memcpy(&d_bits, p_d + static_cast<size_t>(sb) * kPlanarQ6kDSbBytes, 2);
        const float d_sb = planar_q6k_fp16_to_f32(d_bits);
        const uint8_t* hi4_sb = p_hi4 + static_cast<size_t>(sb) * kPlanarQ6kHi4SbBytes;
        const auto*    sc_sb  = reinterpret_cast<const int8_t*>(p_sc + static_cast<size_t>(sb) * kPlanarQ6kScSbBytes);
        const uint8_t* lo2_sb = p_lo2 + static_cast<size_t>(sb) * kPlanarQ6kLo2SbBytes;

        for (int n = 0; n < 2; ++n) {
            for (int half16 = 0; half16 < 2; ++half16) {
                for (int qid = 0; qid < 4; ++qid) {
                    const int b = 4 * n + qid;
                    const int sub = 2 * b + half16;
                    const float dw = d_sb * static_cast<float>(sc_sb[sub]);
                    const float dx = dx_blk[sb * 8 + b];
                    int dot_exact = 0;
                    int dot_h4 = 0;
                    int q_sum = 0;
                    int a_sum = 0;
                    for (int tig = 0; tig < 4; ++tig) {
                        uint32_t hp = 0u;
                        uint16_t lp = 0u;
                        std::memcpy(&hp, hi4_sb + static_cast<size_t>(b * 4 + tig) * 4u, 4);
                        std::memcpy(&lp, lo2_sb + static_cast<size_t>(b * 4 + tig) * 2u, 2);
                        const uint32_t h16 = (half16 == 0) ? (hp & 0xFFFFu) : (hp >> 16);
                        const uint32_t l8  = (half16 == 0) ? (lp & 0xFFu) : (lp >> 8);
                        for (int i = 0; i < 4; ++i) {
                            const int hi4 = static_cast<int>((h16 >> (4 * i)) & 0x0Fu);
                            const int lo2 = static_cast<int>((l8 >> (2 * i)) & 0x03u);
                            const int q_s = ((hi4 << 2) | lo2) - 32;
                            const int h4s = hi4 - 8;
                            const int xi  = static_cast<int>(xq_i8[(sb * 8 + b) * 32 + half16 * 16 + tig * 4 + i]);
                            dot_exact += q_s * xi;
                            dot_h4    += h4s * xi;
                            q_sum     += xi;
                            a_sum     += (xi < 0) ? -xi : xi;   // Widen BEFORE abs (safe for int8_t(-128)!)
                        }
                    }
                    const float sd = dw * dx;
                    y_acc = std::fma(sd, static_cast<float>(dot_exact), y_acc);
                    const float xs16 = (1.5f * dx) * static_cast<float>(q_sum);
                    const float xa16 = (1.5f * std::fabs(dx)) * static_cast<float>(a_sum);
                    c_acc = std::fma(sd, static_cast<float>(dot_h4 << 2), std::fma(dw, xs16, c_acc));
                    m_acc = std::fma(std::fabs(dw), xa16, m_acc);
                }
            }
        }
    }
    out.y_exact = y_acc;
    out.c_form_b = c_acc;
    out.m_bound = m_acc;
    if (!std::isfinite(c_acc) || !std::isfinite(m_acc)) {
        out.nonfinite = true;
        out.lo = -std::numeric_limits<float>::infinity();
        out.hi = +std::numeric_limits<float>::infinity();
    } else {
        const float m_safe = std::nextafter(std::fma(m_acc, 1.002f, 1e-6f), std::numeric_limits<float>::infinity());
        out.lo = std::nextafter(c_acc - m_safe, -std::numeric_limits<float>::infinity());
        out.hi = std::nextafter(c_acc + m_safe, +std::numeric_limits<float>::infinity());
    }
    return out;
}

}  // namespace strata::agx
