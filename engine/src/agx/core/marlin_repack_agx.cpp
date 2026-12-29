// src/agx/core/marlin_repack_agx.cpp - CPU bit-exact invertible repacker, unpacker,
// `pack-trunk40 v2` container codec, and exact warp-lane `mma.m16n8k32` CPU simulator.

#include "strata/agx/marlin_repack_agx.hpp"
#include "strata/quant/fp16.hpp"

#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_C
#include "strata/quant/strata-quant-common.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace strata::agx {
namespace {

constexpr uint32_t kMagicI = 0x4B400000u;
constexpr float    kMagicF = 12582912.0f;

inline float dotf_magic_cpu(int32_t d_raw) noexcept {
    uint32_t u = static_cast<uint32_t>(d_raw);
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f - kMagicF;
}

inline uint32_t load_u32_le(const uint8_t* p) noexcept {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline void store_u32_le(uint8_t* p, uint32_t v) noexcept {
    std::memcpy(p, &v, sizeof(v));
}

inline uint16_t load_u16_le(const uint8_t* p) noexcept {
    uint16_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline void store_u16_le(uint8_t* p, uint16_t v) noexcept {
    std::memcpy(p, &v, sizeof(v));
}

inline void decode_q4k_scale_min(const uint8_t scales[12], int ib, uint8_t& sc, uint8_t& mn) noexcept {
    if (ib < 4) {
        sc = static_cast<uint8_t>(scales[ib] & 63u);
        mn = static_cast<uint8_t>(scales[ib + 4] & 63u);
    } else {
        sc = static_cast<uint8_t>((scales[ib + 4] & 0x0Fu) | ((scales[ib - 4] >> 6) << 4));
        mn = static_cast<uint8_t>((scales[ib + 4] >> 4) | ((scales[ib] >> 6) << 4));
    }
}

inline void encode_q4k_scales_from_arrays(const uint8_t sc[8], const uint8_t mn[8], uint8_t scales[12]) noexcept {
    for (int i = 0; i < 4; ++i) {
        scales[i]     = static_cast<uint8_t>((sc[i] & 63u) | ((sc[i + 4] & 0x30u) << 2));
        scales[i + 4] = static_cast<uint8_t>((mn[i] & 63u) | ((mn[i + 4] & 0x30u) << 2));
        scales[i + 8] = static_cast<uint8_t>((sc[i + 4] & 0x0Fu) | ((mn[i + 4] & 0x0Fu) << 4));
    }
}

// Pack 4 raw bytes {b0, b1, b2, b3} of IQ4_XS (each byte holds lo=elem[k], hi=elem[k+16])
// into bits[15:0] = {lo0, lo1, lo2, lo3}, bits[31:16] = {hi0, hi1, hi2, hi3}.
inline uint32_t iq4xs_pack_lane_word(const uint8_t raw4[4]) noexcept {
    const uint32_t lo = static_cast<uint32_t>(raw4[0] & 0x0Fu) |
                        (static_cast<uint32_t>(raw4[1] & 0x0Fu) << 4) |
                        (static_cast<uint32_t>(raw4[2] & 0x0Fu) << 8) |
                        (static_cast<uint32_t>(raw4[3] & 0x0Fu) << 12);
    const uint32_t hi = static_cast<uint32_t>(raw4[0] >> 4) |
                        (static_cast<uint32_t>(raw4[1] >> 4) << 4) |
                        (static_cast<uint32_t>(raw4[2] >> 4) << 8) |
                        (static_cast<uint32_t>(raw4[3] >> 4) << 12);
    return lo | (hi << 16);
}

inline void iq4xs_unpack_lane_word(uint32_t w, uint8_t out4[4]) noexcept {
    const uint32_t lo = w & 0xFFFFu;
    const uint32_t hi = w >> 16;
    for (int k = 0; k < 4; ++k) {
        const uint8_t ln = static_cast<uint8_t>((lo >> (4 * k)) & 0x0Fu);
        const uint8_t hn = static_cast<uint8_t>((hi >> (4 * k)) & 0x0Fu);
        out4[k] = static_cast<uint8_t>(ln | (hn << 4));
    }
}

inline uint32_t byte_perm_cpu(uint32_t a, uint32_t b, uint32_t sel) noexcept {
    const uint8_t bytes[8] = {
        static_cast<uint8_t>(a & 0xFFu),
        static_cast<uint8_t>((a >> 8) & 0xFFu),
        static_cast<uint8_t>((a >> 16) & 0xFFu),
        static_cast<uint8_t>((a >> 24) & 0xFFu),
        static_cast<uint8_t>(b & 0xFFu),
        static_cast<uint8_t>((b >> 8) & 0xFFu),
        static_cast<uint8_t>((b >> 16) & 0xFFu),
        static_cast<uint8_t>((b >> 24) & 0xFFu),
    };
    uint32_t out = 0u;
    for (int i = 0; i < 4; ++i) {
        const uint32_t s = (sel >> (4 * i)) & 0x0Fu;
        const uint8_t v = bytes[s & 7u];
        const uint8_t r = (s & 8u) ? ((v & 0x80u) ? 0xFFu : 0x00u) : v;
        out |= static_cast<uint32_t>(r) << (8 * i);
    }
    return out;
}

inline void iq4xs_unpack_b0_b1_cpu(uint32_t w, uint32_t& b0, uint32_t& b1) noexcept {
    constexpr uint32_t kKv0 = 0xBFAD9881u;  // {-127, -104, -83, -65}
    constexpr uint32_t kKv1 = 0xF6EADDCFu;  // { -49,  -35, -22, -10}
    constexpr uint32_t kKv2 = 0x26190D01u;  // {  +1,  +13, +25, +38}
    constexpr uint32_t kKv3 = 0x71594535u;  // { +53,  +69, +89,+113}
    const uint32_t idx01 = w & 0x77777777u;
    const uint32_t sel01 = ((w >> 1) & 0x44444444u) | 0x32103210u;
    const uint32_t lv0 = byte_perm_cpu(kKv0, kKv1, idx01);
    const uint32_t hv0 = byte_perm_cpu(kKv2, kKv3, idx01);
    b0 = byte_perm_cpu(lv0, hv0, sel01);
    const uint32_t idx1 = idx01 >> 16;
    const uint32_t sel1 = sel01 >> 16;
    const uint32_t lv1 = byte_perm_cpu(kKv0, kKv1, idx1);
    const uint32_t hv1 = byte_perm_cpu(kKv2, kKv3, idx1);
    b1 = byte_perm_cpu(lv1, hv1, sel1);
}

inline uint32_t iq3s_signed4_cpu(uint32_t g, uint32_t sg4) noexcept {
    uint32_t out = 0u;
    for (int j = 0; j < 4; ++j) {
        const int8_t mag = static_cast<int8_t>((g >> (8 * j)) & 0xFFu);
        const int8_t val = ((sg4 >> j) & 1u) ? static_cast<int8_t>(-mag) : mag;
        out |= static_cast<uint32_t>(static_cast<uint8_t>(val)) << (8 * j);
    }
    return out;
}

// Exact warp-level software emulation of `mma.sync.aligned.m16n8k32.row.col.s32.s8.{u8,s8}.s32`
// seeded with C = kMagicI. Takes 32 lanes of A[4] and B[2], produces 32 lanes of D[4].
template <bool B_UNSIGNED>
inline void mma_m16n8k32_warp_sim(const uint32_t a_warp[32][4],
                                  const uint32_t b_warp[32][2],
                                  int32_t d_warp[32][4]) noexcept {
    int8_t  A[16][32];
    int16_t B[8][32];  // stored as [n][k] for fast dot
    for (int l = 0; l < 32; ++l) {
        const int g = l >> 2;
        const int t = l & 3;
        for (int j = 0; j < 4; ++j) {
            A[g][4 * t + j]          = static_cast<int8_t>((a_warp[l][0] >> (8 * j)) & 0xFFu);
            A[g + 8][4 * t + j]      = static_cast<int8_t>((a_warp[l][1] >> (8 * j)) & 0xFFu);
            A[g][16 + 4 * t + j]     = static_cast<int8_t>((a_warp[l][2] >> (8 * j)) & 0xFFu);
            A[g + 8][16 + 4 * t + j] = static_cast<int8_t>((a_warp[l][3] >> (8 * j)) & 0xFFu);
            if constexpr (B_UNSIGNED) {
                B[g][4 * t + j]      = static_cast<int16_t>((b_warp[l][0] >> (8 * j)) & 0xFFu);
                B[g][16 + 4 * t + j] = static_cast<int16_t>((b_warp[l][1] >> (8 * j)) & 0xFFu);
            } else {
                B[g][4 * t + j]      = static_cast<int16_t>(static_cast<int8_t>((b_warp[l][0] >> (8 * j)) & 0xFFu));
                B[g][16 + 4 * t + j] = static_cast<int16_t>(static_cast<int8_t>((b_warp[l][1] >> (8 * j)) & 0xFFu));
            }
        }
    }
    int32_t C[16][8];
    for (int m = 0; m < 16; ++m) {
        for (int n = 0; n < 8; ++n) {
            int32_t sum = 0;
            for (int k = 0; k < 32; ++k) {
                sum += static_cast<int32_t>(A[m][k]) * static_cast<int32_t>(B[n][k]);
            }
            C[m][n] = static_cast<int32_t>(kMagicI) + sum;
        }
    }
    for (int l = 0; l < 32; ++l) {
        const int g = l >> 2;
        const int t = l & 3;
        d_warp[l][0] = C[g][2 * t + 0];
        d_warp[l][1] = C[g][2 * t + 1];
        d_warp[l][2] = C[g + 8][2 * t + 0];
        d_warp[l][3] = C[g + 8][2 * t + 1];
    }
}

}  // namespace

uint64_t marlin_fnv1a64(const void* data, size_t bytes) noexcept {
    constexpr uint64_t kOffset = 14695981039346656037ull;
    constexpr uint64_t kPrime  = 1099511628211ull;
    uint64_t h = kOffset;
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < bytes; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= kPrime;
    }
    return h;
}

// =================================================================================================
// Q4_K Repack / Inverse Unpack (100% Bit-Exact Invertible)
// =================================================================================================

bool repack_q4_k_to_marlin_v2(const void* src_q4k, MarlinTileQ4K* dst_tiles,
                              int64_t n_rows, int64_t n_cols) noexcept {
    if (!src_q4k || !dst_tiles || n_rows <= 0 || n_cols <= 0) return false;
    if ((n_rows % kMarlinTileN) != 0 || (n_cols % kMarlinTileK) != 0) return false;

    const auto* src = static_cast<const uint8_t*>(src_q4k);
    const int64_t n_tiles = n_rows / kMarlinTileN;
    const int64_t k_tiles = n_cols / kMarlinTileK;
    const size_t row_stride = static_cast<size_t>(k_tiles) * sizeof(block_q4_K);

    for (int64_t nt = 0; nt < n_tiles; ++nt) {
        for (int64_t kt = 0; kt < k_tiles; ++kt) {
            MarlinTileQ4K& tile = dst_tiles[static_cast<size_t>(nt * k_tiles + kt)];
            std::memset(&tile, 0, sizeof(tile));

            const uint8_t* blks[16];
            for (int r = 0; r < 16; ++r) {
                blks[r] = src + static_cast<size_t>(nt * 16 + r) * row_stride +
                          static_cast<size_t>(kt) * sizeof(block_q4_K);
            }

            // Pack dm_pairs & sm_pairs indexed by neuron pair p = ni*4 + t -> (n_a, n_b).
            for (int ni = 0; ni < 2; ++ni) {
                for (int t = 0; t < 4; ++t) {
                    const int p = ni * 4 + t;
                    const int na = ni * 8 + 2 * t + 0;
                    const int nb = ni * 8 + 2 * t + 1;
                    tile.dm_pairs[p][0] = load_u32_le(blks[na]);
                    tile.dm_pairs[p][1] = load_u32_le(blks[nb]);

                    for (int j64 = 0; j64 < 4; ++j64) {
                        uint8_t sc0a, mn0a, sc1a, mn1a;
                        uint8_t sc0b, mn0b, sc1b, mn1b;
                        decode_q4k_scale_min(blks[na] + 4, 2 * j64 + 0, sc0a, mn0a);
                        decode_q4k_scale_min(blks[na] + 4, 2 * j64 + 1, sc1a, mn1a);
                        decode_q4k_scale_min(blks[nb] + 4, 2 * j64 + 0, sc0b, mn0b);
                        decode_q4k_scale_min(blks[nb] + 4, 2 * j64 + 1, sc1b, mn1b);
                        tile.sm_pairs[j64][p][0] =
                            static_cast<uint32_t>(sc0a) | (static_cast<uint32_t>(mn0a) << 8) |
                            (static_cast<uint32_t>(sc1a) << 16) | (static_cast<uint32_t>(mn1a) << 24);
                        tile.sm_pairs[j64][p][1] =
                            static_cast<uint32_t>(sc0b) | (static_cast<uint32_t>(mn0b) << 8) |
                            (static_cast<uint32_t>(sc1b) << 16) | (static_cast<uint32_t>(mn1b) << 24);
                    }
                }
            }

            // Pack qs directly in warp-lane mma.m16n8k32 B-operand order (4 aligned u32/lane).
            for (int j64 = 0; j64 < 4; ++j64) {
                for (int lane = 0; lane < 32; ++lane) {
                    const int g = lane >> 2;
                    const int t = lane & 3;
                    const uint8_t* q0 = blks[g] + 16 + 32 * j64;
                    const uint8_t* q1 = blks[8 + g] + 16 + 32 * j64;
                    tile.qs[j64][lane][0] = load_u32_le(q0 + 4 * t);
                    tile.qs[j64][lane][1] = load_u32_le(q0 + 16 + 4 * t);
                    tile.qs[j64][lane][2] = load_u32_le(q1 + 4 * t);
                    tile.qs[j64][lane][3] = load_u32_le(q1 + 16 + 4 * t);
                }
            }
        }
    }
    return true;
}

bool unpack_marlin_v2_to_q4_k(const MarlinTileQ4K* src_tiles, void* dst_q4k,
                              int64_t n_rows, int64_t n_cols) noexcept {
    if (!src_tiles || !dst_q4k || n_rows <= 0 || n_cols <= 0) return false;
    if ((n_rows % kMarlinTileN) != 0 || (n_cols % kMarlinTileK) != 0) return false;

    auto* dst = static_cast<uint8_t*>(dst_q4k);
    const int64_t n_tiles = n_rows / kMarlinTileN;
    const int64_t k_tiles = n_cols / kMarlinTileK;
    const size_t row_stride = static_cast<size_t>(k_tiles) * sizeof(block_q4_K);

    for (int64_t nt = 0; nt < n_tiles; ++nt) {
        for (int64_t kt = 0; kt < k_tiles; ++kt) {
            const MarlinTileQ4K& tile = src_tiles[static_cast<size_t>(nt * k_tiles + kt)];

            uint8_t* blks[16];
            for (int r = 0; r < 16; ++r) {
                blks[r] = dst + static_cast<size_t>(nt * 16 + r) * row_stride +
                          static_cast<size_t>(kt) * sizeof(block_q4_K);
            }

            for (int ni = 0; ni < 2; ++ni) {
                for (int t = 0; t < 4; ++t) {
                    const int p = ni * 4 + t;
                    const int na = ni * 8 + 2 * t + 0;
                    const int nb = ni * 8 + 2 * t + 1;
                    store_u32_le(blks[na], tile.dm_pairs[p][0]);
                    store_u32_le(blks[nb], tile.dm_pairs[p][1]);

                    uint8_t sca[8], mna[8], scb[8], mnb[8];
                    for (int j64 = 0; j64 < 4; ++j64) {
                        const uint32_t pa = tile.sm_pairs[j64][p][0];
                        const uint32_t pb = tile.sm_pairs[j64][p][1];
                        sca[2 * j64 + 0] = static_cast<uint8_t>(pa & 0x3Fu);
                        mna[2 * j64 + 0] = static_cast<uint8_t>((pa >> 8) & 0x3Fu);
                        sca[2 * j64 + 1] = static_cast<uint8_t>((pa >> 16) & 0x3Fu);
                        mna[2 * j64 + 1] = static_cast<uint8_t>((pa >> 24) & 0x3Fu);
                        scb[2 * j64 + 0] = static_cast<uint8_t>(pb & 0x3Fu);
                        mnb[2 * j64 + 0] = static_cast<uint8_t>((pb >> 8) & 0x3Fu);
                        scb[2 * j64 + 1] = static_cast<uint8_t>((pb >> 16) & 0x3Fu);
                        mnb[2 * j64 + 1] = static_cast<uint8_t>((pb >> 24) & 0x3Fu);
                    }
                    encode_q4k_scales_from_arrays(sca, mna, blks[na] + 4);
                    encode_q4k_scales_from_arrays(scb, mnb, blks[nb] + 4);
                }
            }

            for (int j64 = 0; j64 < 4; ++j64) {
                for (int lane = 0; lane < 32; ++lane) {
                    const int g = lane >> 2;
                    const int t = lane & 3;
                    uint8_t* q0 = blks[g] + 16 + 32 * j64;
                    uint8_t* q1 = blks[8 + g] + 16 + 32 * j64;
                    store_u32_le(q0 + 4 * t,      tile.qs[j64][lane][0]);
                    store_u32_le(q0 + 16 + 4 * t, tile.qs[j64][lane][1]);
                    store_u32_le(q1 + 4 * t,      tile.qs[j64][lane][2]);
                    store_u32_le(q1 + 16 + 4 * t, tile.qs[j64][lane][3]);
                }
            }
        }
    }
    return true;
}

// =================================================================================================
// IQ4_XS Repack / Inverse Unpack (100% Bit-Exact Invertible)
// =================================================================================================

bool repack_iq4_xs_to_marlin_v2(const void* src_iq4xs, MarlinTileIQ4XS* dst_tiles,
                                int64_t n_rows, int64_t n_cols) noexcept {
    if (!src_iq4xs || !dst_tiles || n_rows <= 0 || n_cols <= 0) return false;
    if ((n_rows % kMarlinTileN) != 0 || (n_cols % kMarlinTileK) != 0) return false;

    const auto* src = static_cast<const uint8_t*>(src_iq4xs);
    const int64_t n_tiles = n_rows / kMarlinTileN;
    const int64_t k_tiles = n_cols / kMarlinTileK;
    const size_t row_stride = static_cast<size_t>(k_tiles) * sizeof(block_iq4_xs);

    for (int64_t nt = 0; nt < n_tiles; ++nt) {
        for (int64_t kt = 0; kt < k_tiles; ++kt) {
            MarlinTileIQ4XS& tile = dst_tiles[static_cast<size_t>(nt * k_tiles + kt)];
            std::memset(&tile, 0, sizeof(tile));

            const uint8_t* blks[16];
            for (int r = 0; r < 16; ++r) {
                blks[r] = src + static_cast<size_t>(nt * 16 + r) * row_stride +
                          static_cast<size_t>(kt) * sizeof(block_iq4_xs);
            }

            for (int ni = 0; ni < 2; ++ni) {
                for (int t = 0; t < 4; ++t) {
                    const int p = ni * 4 + t;
                    const int na = ni * 8 + 2 * t + 0;
                    const int nb = ni * 8 + 2 * t + 1;
                    const uint16_t da = load_u16_le(blks[na]);
                    const uint16_t db = load_u16_le(blks[nb]);
                    tile.d_pairs[p] = static_cast<uint32_t>(da) | (static_cast<uint32_t>(db) << 16);

                    const uint16_t sha = load_u16_le(blks[na] + 2);
                    const uint16_t shb = load_u16_le(blks[nb] + 2);
                    const uint8_t* sla = blks[na] + 4;
                    const uint8_t* slb = blks[nb] + 4;

                    for (int j64 = 0; j64 < 4; ++j64) {
                        const int ib0 = 2 * j64 + 0;
                        const int ib1 = 2 * j64 + 1;
                        const int8_t l0a = static_cast<int8_t>(
                            (((sla[ib0 >> 1] >> (4 * (ib0 & 1))) & 0x0Fu) | (((sha >> (2 * ib0)) & 3u) << 4)) - 32);
                        const int8_t l0b = static_cast<int8_t>(
                            (((slb[ib0 >> 1] >> (4 * (ib0 & 1))) & 0x0Fu) | (((shb >> (2 * ib0)) & 3u) << 4)) - 32);
                        const int8_t l1a = static_cast<int8_t>(
                            (((sla[ib1 >> 1] >> (4 * (ib1 & 1))) & 0x0Fu) | (((sha >> (2 * ib1)) & 3u) << 4)) - 32);
                        const int8_t l1b = static_cast<int8_t>(
                            (((slb[ib1 >> 1] >> (4 * (ib1 & 1))) & 0x0Fu) | (((shb >> (2 * ib1)) & 3u) << 4)) - 32);
                        tile.ls_pairs[j64][p] =
                            static_cast<uint32_t>(static_cast<uint8_t>(l0a)) |
                            (static_cast<uint32_t>(static_cast<uint8_t>(l0b)) << 8) |
                            (static_cast<uint32_t>(static_cast<uint8_t>(l1a)) << 16) |
                            (static_cast<uint32_t>(static_cast<uint8_t>(l1b)) << 24);
                    }
                }
            }

            for (int j64 = 0; j64 < 4; ++j64) {
                const int ib0 = 2 * j64 + 0;
                const int ib1 = 2 * j64 + 1;
                for (int lane = 0; lane < 32; ++lane) {
                    const int g = lane >> 2;
                    const int t = lane & 3;
                    tile.qs[j64][lane][0] = iq4xs_pack_lane_word(blks[g]     + 8 + 16 * ib0 + 4 * t);
                    tile.qs[j64][lane][1] = iq4xs_pack_lane_word(blks[8 + g] + 8 + 16 * ib0 + 4 * t);
                    tile.qs[j64][lane][2] = iq4xs_pack_lane_word(blks[g]     + 8 + 16 * ib1 + 4 * t);
                    tile.qs[j64][lane][3] = iq4xs_pack_lane_word(blks[8 + g] + 8 + 16 * ib1 + 4 * t);
                }
            }
        }
    }
    return true;
}

bool unpack_marlin_v2_to_iq4_xs(const MarlinTileIQ4XS* src_tiles, void* dst_iq4xs,
                                int64_t n_rows, int64_t n_cols) noexcept {
    if (!src_tiles || !dst_iq4xs || n_rows <= 0 || n_cols <= 0) return false;
    if ((n_rows % kMarlinTileN) != 0 || (n_cols % kMarlinTileK) != 0) return false;

    auto* dst = static_cast<uint8_t*>(dst_iq4xs);
    const int64_t n_tiles = n_rows / kMarlinTileN;
    const int64_t k_tiles = n_cols / kMarlinTileK;
    const size_t row_stride = static_cast<size_t>(k_tiles) * sizeof(block_iq4_xs);

    for (int64_t nt = 0; nt < n_tiles; ++nt) {
        for (int64_t kt = 0; kt < k_tiles; ++kt) {
            const MarlinTileIQ4XS& tile = src_tiles[static_cast<size_t>(nt * k_tiles + kt)];

            uint8_t* blks[16];
            for (int r = 0; r < 16; ++r) {
                blks[r] = dst + static_cast<size_t>(nt * 16 + r) * row_stride +
                          static_cast<size_t>(kt) * sizeof(block_iq4_xs);
                std::memset(blks[r], 0, sizeof(block_iq4_xs));
            }

            for (int ni = 0; ni < 2; ++ni) {
                for (int t = 0; t < 4; ++t) {
                    const int p = ni * 4 + t;
                    const int na = ni * 8 + 2 * t + 0;
                    const int nb = ni * 8 + 2 * t + 1;
                    store_u16_le(blks[na], static_cast<uint16_t>(tile.d_pairs[p] & 0xFFFFu));
                    store_u16_le(blks[nb], static_cast<uint16_t>(tile.d_pairs[p] >> 16));

                    uint16_t sha = 0u, shb = 0u;
                    uint8_t sla[4] = {0, 0, 0, 0};
                    uint8_t slb[4] = {0, 0, 0, 0};
                    for (int j64 = 0; j64 < 4; ++j64) {
                        const uint32_t ls = tile.ls_pairs[j64][p];
                        const uint32_t r0a = static_cast<uint32_t>(static_cast<int>(static_cast<int8_t>(ls & 0xFFu)) + 32) & 0x3Fu;
                        const uint32_t r0b = static_cast<uint32_t>(static_cast<int>(static_cast<int8_t>((ls >> 8) & 0xFFu)) + 32) & 0x3Fu;
                        const uint32_t r1a = static_cast<uint32_t>(static_cast<int>(static_cast<int8_t>((ls >> 16) & 0xFFu)) + 32) & 0x3Fu;
                        const uint32_t r1b = static_cast<uint32_t>(static_cast<int>(static_cast<int8_t>(ls >> 24)) + 32) & 0x3Fu;
                        const int ib0 = 2 * j64 + 0;
                        const int ib1 = 2 * j64 + 1;
                        sla[j64] = static_cast<uint8_t>((r0a & 0x0Fu) | ((r1a & 0x0Fu) << 4));
                        slb[j64] = static_cast<uint8_t>((r0b & 0x0Fu) | ((r1b & 0x0Fu) << 4));
                        sha |= static_cast<uint16_t>(((r0a >> 4) & 3u) << (2 * ib0));
                        sha |= static_cast<uint16_t>(((r1a >> 4) & 3u) << (2 * ib1));
                        shb |= static_cast<uint16_t>(((r0b >> 4) & 3u) << (2 * ib0));
                        shb |= static_cast<uint16_t>(((r1b >> 4) & 3u) << (2 * ib1));
                    }
                    store_u16_le(blks[na] + 2, sha);
                    store_u16_le(blks[nb] + 2, shb);
                    std::memcpy(blks[na] + 4, sla, 4);
                    std::memcpy(blks[nb] + 4, slb, 4);
                }
            }

            for (int j64 = 0; j64 < 4; ++j64) {
                const int ib0 = 2 * j64 + 0;
                const int ib1 = 2 * j64 + 1;
                for (int lane = 0; lane < 32; ++lane) {
                    const int g = lane >> 2;
                    const int t = lane & 3;
                    iq4xs_unpack_lane_word(tile.qs[j64][lane][0], blks[g]     + 8 + 16 * ib0 + 4 * t);
                    iq4xs_unpack_lane_word(tile.qs[j64][lane][1], blks[8 + g] + 8 + 16 * ib0 + 4 * t);
                    iq4xs_unpack_lane_word(tile.qs[j64][lane][2], blks[g]     + 8 + 16 * ib1 + 4 * t);
                    iq4xs_unpack_lane_word(tile.qs[j64][lane][3], blks[8 + g] + 8 + 16 * ib1 + 4 * t);
                }
            }
        }
    }
    return true;
}

// =================================================================================================
// IQ3_S Repack / Inverse Unpack (100% Bit-Exact Invertible)
// =================================================================================================

bool repack_iq3_s_to_marlin_v2(const void* src_iq3s, MarlinTileIQ3S* dst_tiles,
                               int64_t n_rows, int64_t n_cols) noexcept {
    if (!src_iq3s || !dst_tiles || n_rows <= 0 || n_cols <= 0) return false;
    if ((n_rows % kMarlinTileN) != 0 || (n_cols % kMarlinTileK) != 0) return false;

    const auto* src = static_cast<const uint8_t*>(src_iq3s);
    const int64_t n_tiles = n_rows / kMarlinTileN;
    const int64_t k_tiles = n_cols / kMarlinTileK;
    const size_t row_stride = static_cast<size_t>(k_tiles) * sizeof(block_iq3_s);

    auto pack_iq3s_word = [](const uint8_t* blk, int ib, int t) -> uint32_t {
        const uint8_t* qs    = blk + 2;
        const uint8_t* qh    = blk + 66;
        const uint8_t* signs = blk + 74;
        const int q0 = t;
        const int q1 = 4 + t;
        const uint32_t g0 = static_cast<uint32_t>(qs[8 * ib + q0]) |
                            ((static_cast<uint32_t>(qh[ib] >> q0) & 1u) << 8);
        const uint32_t g1 = static_cast<uint32_t>(qs[8 * ib + q1]) |
                            ((static_cast<uint32_t>(qh[ib] >> q1) & 1u) << 8);
        const uint8_t sb0 = signs[4 * ib + (q0 >> 1)];
        const uint8_t sb1 = signs[4 * ib + (q1 >> 1)];
        const uint32_t sg0 = (q0 & 1) ? static_cast<uint32_t>(sb0 >> 4) : static_cast<uint32_t>(sb0 & 0x0Fu);
        const uint32_t sg1 = (q1 & 1) ? static_cast<uint32_t>(sb1 >> 4) : static_cast<uint32_t>(sb1 & 0x0Fu);
        return (g0 & 0x1FFu) | ((sg0 & 0x0Fu) << 9) |
               ((g1 & 0x1FFu) << 16) | ((sg1 & 0x0Fu) << 25);
    };

    for (int64_t nt = 0; nt < n_tiles; ++nt) {
        for (int64_t kt = 0; kt < k_tiles; ++kt) {
            MarlinTileIQ3S& tile = dst_tiles[static_cast<size_t>(nt * k_tiles + kt)];
            std::memset(&tile, 0, sizeof(tile));

            const uint8_t* blks[16];
            for (int r = 0; r < 16; ++r) {
                blks[r] = src + static_cast<size_t>(nt * 16 + r) * row_stride +
                          static_cast<size_t>(kt) * sizeof(block_iq3_s);
            }

            for (int ni = 0; ni < 2; ++ni) {
                for (int t = 0; t < 4; ++t) {
                    const int p = ni * 4 + t;
                    const int na = ni * 8 + 2 * t + 0;
                    const int nb = ni * 8 + 2 * t + 1;
                    tile.d_pairs[p] = static_cast<uint32_t>(load_u16_le(blks[na])) |
                                      (static_cast<uint32_t>(load_u16_le(blks[nb])) << 16);
                    for (int j64 = 0; j64 < 4; ++j64) {
                        const uint8_t sca = blks[na][106 + j64];
                        const uint8_t scb = blks[nb][106 + j64];
                        const uint32_t s0a = ((static_cast<uint32_t>(sca & 0x0Fu)) << 1) | 1u;
                        const uint32_t s0b = ((static_cast<uint32_t>(scb & 0x0Fu)) << 1) | 1u;
                        const uint32_t s1a = ((static_cast<uint32_t>(sca >> 4)) << 1) | 1u;
                        const uint32_t s1b = ((static_cast<uint32_t>(scb >> 4)) << 1) | 1u;
                        tile.sc5_pairs[j64][p] = s0a | (s0b << 8) | (s1a << 16) | (s1b << 24);
                    }
                }
            }

            for (int j64 = 0; j64 < 4; ++j64) {
                const int ib0 = 2 * j64 + 0;
                const int ib1 = 2 * j64 + 1;
                for (int lane = 0; lane < 32; ++lane) {
                    const int g = lane >> 2;
                    const int t = lane & 3;
                    tile.qs[j64][lane][0] = pack_iq3s_word(blks[g],     ib0, t);
                    tile.qs[j64][lane][1] = pack_iq3s_word(blks[8 + g], ib0, t);
                    tile.qs[j64][lane][2] = pack_iq3s_word(blks[g],     ib1, t);
                    tile.qs[j64][lane][3] = pack_iq3s_word(blks[8 + g], ib1, t);
                }
            }
        }
    }
    return true;
}

bool unpack_marlin_v2_to_iq3_s(const MarlinTileIQ3S* src_tiles, void* dst_iq3s,
                               int64_t n_rows, int64_t n_cols) noexcept {
    if (!src_tiles || !dst_iq3s || n_rows <= 0 || n_cols <= 0) return false;
    if ((n_rows % kMarlinTileN) != 0 || (n_cols % kMarlinTileK) != 0) return false;

    auto* dst = static_cast<uint8_t*>(dst_iq3s);
    const int64_t n_tiles = n_rows / kMarlinTileN;
    const int64_t k_tiles = n_cols / kMarlinTileK;
    const size_t row_stride = static_cast<size_t>(k_tiles) * sizeof(block_iq3_s);

    auto unpack_iq3s_word = [](uint32_t w, uint8_t* blk, int ib, int t) {
        uint8_t* qs    = blk + 2;
        uint8_t* qh    = blk + 66;
        uint8_t* signs = blk + 74;
        const int q0 = t;
        const int q1 = 4 + t;
        const uint32_t g0  = w & 0x1FFu;
        const uint32_t sg0 = (w >> 9) & 0x0Fu;
        const uint32_t g1  = (w >> 16) & 0x1FFu;
        const uint32_t sg1 = (w >> 25) & 0x0Fu;
        qs[8 * ib + q0] = static_cast<uint8_t>(g0 & 0xFFu);
        qs[8 * ib + q1] = static_cast<uint8_t>(g1 & 0xFFu);
        if (g0 & 0x100u) qh[ib] |= static_cast<uint8_t>(1u << q0);
        if (g1 & 0x100u) qh[ib] |= static_cast<uint8_t>(1u << q1);
        if (q0 & 1) signs[4 * ib + (q0 >> 1)] |= static_cast<uint8_t>(sg0 << 4);
        else        signs[4 * ib + (q0 >> 1)] |= static_cast<uint8_t>(sg0);
        if (q1 & 1) signs[4 * ib + (q1 >> 1)] |= static_cast<uint8_t>(sg1 << 4);
        else        signs[4 * ib + (q1 >> 1)] |= static_cast<uint8_t>(sg1);
    };

    for (int64_t nt = 0; nt < n_tiles; ++nt) {
        for (int64_t kt = 0; kt < k_tiles; ++kt) {
            const MarlinTileIQ3S& tile = src_tiles[static_cast<size_t>(nt * k_tiles + kt)];

            uint8_t* blks[16];
            for (int r = 0; r < 16; ++r) {
                blks[r] = dst + static_cast<size_t>(nt * 16 + r) * row_stride +
                          static_cast<size_t>(kt) * sizeof(block_iq3_s);
                std::memset(blks[r], 0, sizeof(block_iq3_s));
            }

            for (int ni = 0; ni < 2; ++ni) {
                for (int t = 0; t < 4; ++t) {
                    const int p = ni * 4 + t;
                    const int na = ni * 8 + 2 * t + 0;
                    const int nb = ni * 8 + 2 * t + 1;
                    store_u16_le(blks[na], static_cast<uint16_t>(tile.d_pairs[p] & 0xFFFFu));
                    store_u16_le(blks[nb], static_cast<uint16_t>(tile.d_pairs[p] >> 16));
                    for (int j64 = 0; j64 < 4; ++j64) {
                        const uint32_t sc = tile.sc5_pairs[j64][p];
                        const uint8_t s0a = static_cast<uint8_t>(((sc & 0xFFu) >> 1) & 0x0Fu);
                        const uint8_t s0b = static_cast<uint8_t>((((sc >> 8) & 0xFFu) >> 1) & 0x0Fu);
                        const uint8_t s1a = static_cast<uint8_t>((((sc >> 16) & 0xFFu) >> 1) & 0x0Fu);
                        const uint8_t s1b = static_cast<uint8_t>(((sc >> 24) >> 1) & 0x0Fu);
                        blks[na][106 + j64] = static_cast<uint8_t>(s0a | (s1a << 4));
                        blks[nb][106 + j64] = static_cast<uint8_t>(s0b | (s1b << 4));
                    }
                }
            }

            for (int j64 = 0; j64 < 4; ++j64) {
                const int ib0 = 2 * j64 + 0;
                const int ib1 = 2 * j64 + 1;
                for (int lane = 0; lane < 32; ++lane) {
                    const int g = lane >> 2;
                    const int t = lane & 3;
                    unpack_iq3s_word(tile.qs[j64][lane][0], blks[g],     ib0, t);
                    unpack_iq3s_word(tile.qs[j64][lane][1], blks[8 + g], ib0, t);
                    unpack_iq3s_word(tile.qs[j64][lane][2], blks[g],     ib1, t);
                    unpack_iq3s_word(tile.qs[j64][lane][3], blks[8 + g], ib1, t);
                }
            }
        }
    }
    return true;
}

// =================================================================================================
// Self-Describing `pack-trunk40 v2` Container Codec
// =================================================================================================

bool pack_trunk40_v2_encode(int quant_type, const void* src_raw, int64_t n_rows, int64_t n_cols,
                            std::vector<uint8_t>& out_blob, std::string* err) {
    if (!marlin_v2_type_supported(quant_type)) {
        if (err) *err = "unsupported quant_type for pack-trunk40 v2";
        return false;
    }
    if (!src_raw || n_rows <= 0 || n_cols <= 0 || (n_rows % kMarlinTileN) != 0 || (n_cols % kMarlinTileK) != 0) {
        if (err) *err = "invalid dimensions (require N % 16 == 0 and K % 256 == 0)";
        return false;
    }

    const size_t raw_bytes = marlin_v2_raw_bytes(quant_type, n_rows, n_cols);
    const size_t payload_bytes = marlin_v2_payload_bytes(quant_type, n_rows, n_cols);
    constexpr size_t kMaxSize = ~static_cast<size_t>(0u);
    if (raw_bytes == 0u || payload_bytes == 0u || payload_bytes > kMaxSize - sizeof(MarlinPackV2Header)) {
        if (err) *err = "matrix dimensions overflow payload byte count";
        return false;
    }
    out_blob.assign(sizeof(MarlinPackV2Header) + payload_bytes, 0u);

    MarlinPackV2Header hdr{};
    std::memcpy(hdr.magic, kMarlinPackV2Magic, sizeof(hdr.magic));
    hdr.version       = static_cast<uint16_t>(kMarlinPackV2Version);
    hdr.quant_type    = static_cast<uint16_t>(quant_type);
    hdr.tile_n        = static_cast<uint16_t>(kMarlinTileN);
    hdr.tile_k        = static_cast<uint16_t>(kMarlinTileK);
    hdr.tile_bytes    = static_cast<uint32_t>(marlin_v2_tile_bytes(quant_type));
    hdr.flags         = kMarlinFlagTileN16K256 |
                        (quant_type == kMarlinTypeQ4K ? kMarlinFlagQ4KU8HiX16
                         : quant_type == kMarlinTypeIQ4XS ? kMarlinFlagSignedLs8
                         : kMarlinFlagIq3sBitpack26);
    hdr.n_rows        = n_rows;
    hdr.n_cols        = n_cols;
    hdr.payload_bytes = static_cast<uint64_t>(payload_bytes);
    hdr.src_fnv1a64   = marlin_fnv1a64(src_raw, raw_bytes);

    void* payload = out_blob.data() + sizeof(MarlinPackV2Header);
    bool ok = false;
    if (quant_type == kMarlinTypeQ4K) {
        ok = repack_q4_k_to_marlin_v2(src_raw, static_cast<MarlinTileQ4K*>(payload), n_rows, n_cols);
    } else if (quant_type == kMarlinTypeIQ4XS) {
        ok = repack_iq4_xs_to_marlin_v2(src_raw, static_cast<MarlinTileIQ4XS*>(payload), n_rows, n_cols);
    } else if (quant_type == kMarlinTypeIQ3S) {
        ok = repack_iq3_s_to_marlin_v2(src_raw, static_cast<MarlinTileIQ3S*>(payload), n_rows, n_cols);
    }
    if (!ok) {
        if (err) *err = "tile repack failed";
        return false;
    }
    hdr.payload_fnv1a64 = marlin_fnv1a64(payload, payload_bytes);
    std::memcpy(out_blob.data(), &hdr, sizeof(hdr));
    return true;
}

bool pack_trunk40_v2_validate(const void* blob, size_t blob_bytes, MarlinPackV2Header* out_hdr,
                              std::string* err) noexcept {
    if (!blob || blob_bytes < sizeof(MarlinPackV2Header)) {
        if (err) *err = "blob smaller than 64-byte MarlinPackV2Header";
        return false;
    }
    MarlinPackV2Header hdr{};
    std::memcpy(&hdr, blob, sizeof(hdr));
    if (std::memcmp(hdr.magic, kMarlinPackV2Magic, sizeof(hdr.magic)) != 0) {
        if (err) *err = "bad pack-trunk40 v2 magic";
        return false;
    }
    if (hdr.version != static_cast<uint16_t>(kMarlinPackV2Version)) {
        if (err) *err = "unsupported pack-trunk40 version";
        return false;
    }
    const int qt = static_cast<int>(hdr.quant_type);
    if (!marlin_v2_type_supported(qt)) {
        if (err) *err = "unsupported quant_type in header";
        return false;
    }
    if (hdr.tile_n != static_cast<uint16_t>(kMarlinTileN) ||
        hdr.tile_k != static_cast<uint16_t>(kMarlinTileK) ||
        hdr.tile_bytes != static_cast<uint32_t>(marlin_v2_tile_bytes(qt))) {
        if (err) *err = "tile geometry mismatch in header";
        return false;
    }
    const size_t expected = marlin_v2_payload_bytes(qt, hdr.n_rows, hdr.n_cols);
    const size_t expected_raw = marlin_v2_raw_bytes(qt, hdr.n_rows, hdr.n_cols);
    constexpr size_t kMaxSize = ~static_cast<size_t>(0u);
    if (expected == 0u || expected_raw == 0u || expected > kMaxSize - sizeof(MarlinPackV2Header) ||
        hdr.payload_bytes != static_cast<uint64_t>(expected) ||
        blob_bytes - sizeof(MarlinPackV2Header) != expected) {
        if (err) *err = "payload byte count mismatch";
        return false;
    }
    const uint8_t* payload = static_cast<const uint8_t*>(blob) + sizeof(MarlinPackV2Header);
    if (marlin_fnv1a64(payload, expected) != hdr.payload_fnv1a64) {
        if (err) *err = "FNV-1a checksum mismatch on packed Marlin payload";
        return false;
    }
    if (out_hdr) *out_hdr = hdr;
    return true;
}

bool pack_trunk40_v2_decode(const void* blob, size_t blob_bytes, std::vector<uint8_t>& out_raw,
                            MarlinPackV2Header* out_hdr, std::string* err) {
    MarlinPackV2Header hdr{};
    if (!pack_trunk40_v2_validate(blob, blob_bytes, &hdr, err)) return false;
    const int qt = static_cast<int>(hdr.quant_type);
    const size_t raw_bytes = marlin_v2_raw_bytes(qt, hdr.n_rows, hdr.n_cols);
    if (raw_bytes == 0u) {
        if (err) *err = "raw weight byte count overflow";
        return false;
    }
    out_raw.assign(raw_bytes, 0u);
    const void* payload = static_cast<const uint8_t*>(blob) + sizeof(MarlinPackV2Header);
    bool ok = false;
    if (qt == kMarlinTypeQ4K) {
        ok = unpack_marlin_v2_to_q4_k(static_cast<const MarlinTileQ4K*>(payload), out_raw.data(), hdr.n_rows, hdr.n_cols);
    } else if (qt == kMarlinTypeIQ4XS) {
        ok = unpack_marlin_v2_to_iq4_xs(static_cast<const MarlinTileIQ4XS*>(payload), out_raw.data(), hdr.n_rows, hdr.n_cols);
    } else if (qt == kMarlinTypeIQ3S) {
        ok = unpack_marlin_v2_to_iq3_s(static_cast<const MarlinTileIQ3S*>(payload), out_raw.data(), hdr.n_rows, hdr.n_cols);
    }
    if (!ok) {
        if (err) *err = "tile unpack failed";
        return false;
    }
    const uint64_t got_hash = marlin_fnv1a64(out_raw.data(), out_raw.size());
    if (got_hash != hdr.src_fnv1a64) {
        if (err) *err = "FNV-1a checksum mismatch on decoded raw weights";
        return false;
    }
    if (out_hdr) *out_hdr = hdr;
    return true;
}

// =================================================================================================
// Offline CPU Reference Quantizer, Exact Raw-Quant Reference, & Warp-Lane MMA Simulator
// =================================================================================================

bool marlin_quantize_act_f32_to_q8_1_cpu(const float* x_f32, MarlinActQ81Block64* dst_q8,
                                         int64_t M, int64_t K) noexcept {
    if (!x_f32 || !dst_q8 || M <= 0 || K <= 0 || (K % 64) != 0) return false;
    const int64_t nblk = K / 64;
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t b = 0; b < nblk; ++b) {
            const float* src = x_f32 + m * K + b * 64;
            MarlinActQ81Block64& out = dst_q8[m * nblk + b];
            for (int h = 0; h < 2; ++h) {
                float amax = 0.0f;
                for (int k = 0; k < 32; ++k) {
                    const float v = std::isfinite(src[h * 32 + k]) ? src[h * 32 + k] : 0.0f;
                    amax = std::max(amax, std::fabs(v));
                }
                const float inv = (amax > 0.0f && std::isfinite(amax)) ? (127.0f / amax) : 0.0f;
                int32_t sum_q = 0;
                for (int k = 0; k < 32; ++k) {
                    const float v = std::isfinite(src[h * 32 + k]) ? src[h * 32 + k] : 0.0f;
                    const int q = (inv != 0.0f)
                        ? std::clamp(static_cast<int>(std::nearbyint(v * inv)), -127, 127)
                        : 0;
                    out.qs[h * 32 + k] = static_cast<int8_t>(q);
                    sum_q += q;
                }
                if (h == 0) {
                    out.d0 = std::isfinite(amax) ? (amax / 127.0f) : 0.0f;
                    out.s0 = static_cast<float>(sum_q);
                } else {
                    out.d1 = std::isfinite(amax) ? (amax / 127.0f) : 0.0f;
                    out.s1 = static_cast<float>(sum_q);
                }
            }
        }
    }
    return true;
}

bool marlin_raw_quant_gemm_q8_1_cpu_ref(int quant_type, const MarlinActQ81Block64* act_q8,
                                        const void* raw_weights, float* out_f32,
                                        int64_t M, int64_t N, int64_t K) noexcept {
    if (!marlin_v2_type_supported(quant_type) || !act_q8 || !raw_weights || !out_f32) return false;
    if (M <= 0 || N <= 0 || K <= 0 || (K % 256) != 0) return false;

    const auto* wraw = static_cast<const uint8_t*>(raw_weights);
    const int64_t nsb = K / 256;
    const int64_t nblk64 = K / 64;
    const size_t blk_bytes = marlin_v2_raw_block_bytes(quant_type);
    const size_t row_bytes = static_cast<size_t>(nsb) * blk_bytes;

    for (int64_t m = 0; m < M; ++m) {
        const MarlinActQ81Block64* arow = act_q8 + m * nblk64;
        for (int64_t n = 0; n < N; ++n) {
            const uint8_t* wrow = wraw + static_cast<size_t>(n) * row_bytes;
            float acc = 0.0f;

            for (int64_t sb = 0; sb < nsb; ++sb) {
                const uint8_t* bp = wrow + static_cast<size_t>(sb) * blk_bytes;
                if (quant_type == kMarlinTypeQ4K) {
                    const float d    = strata::quant::fp16_to_fp32(load_u16_le(bp));
                    const float dmin = strata::quant::fp16_to_fp32(load_u16_le(bp + 2));
                    const uint8_t* qs = bp + 16;
                    for (int j64 = 0; j64 < 4; ++j64) {
                        const MarlinActQ81Block64& ab = arow[sb * 4 + j64];
                        uint8_t sc0, mn0, sc1, mn1;
                        decode_q4k_scale_min(bp + 4, 2 * j64 + 0, sc0, mn0);
                        decode_q4k_scale_min(bp + 4, 2 * j64 + 1, sc1, mn1);
                        int32_t dot0 = 0, dot1 = 0;
                        for (int k = 0; k < 32; ++k) {
                            const uint8_t qbyte = qs[32 * j64 + k];
                            dot0 += static_cast<int32_t>(ab.qs[k])      * static_cast<int32_t>(qbyte & 0x0Fu);
                            dot1 += static_cast<int32_t>(ab.qs[32 + k]) * static_cast<int32_t>(qbyte >> 4);
                        }
                        const float sa0 = d * static_cast<float>(sc0);
                        const float ma0 = -(dmin * static_cast<float>(mn0));
                        const float sa1 = d * static_cast<float>(sc1);
                        const float ma1 = -(dmin * static_cast<float>(mn1));
                        // L431-safe contraction order matching CUDA kernels identically.
                        acc = std::fma(ab.d0, std::fma(sa0, static_cast<float>(dot0), ma0 * ab.s0), acc);
                        acc = std::fma(ab.d1, std::fma(sa1, static_cast<float>(dot1), ma1 * ab.s1), acc);
                    }
                } else if (quant_type == kMarlinTypeIQ4XS) {
                    const float d = strata::quant::fp16_to_fp32(load_u16_le(bp));
                    const uint16_t sh = load_u16_le(bp + 2);
                    const uint8_t* sl = bp + 4;
                    const uint8_t* qs = bp + 8;
                    for (int j64 = 0; j64 < 4; ++j64) {
                        const MarlinActQ81Block64& ab = arow[sb * 4 + j64];
                        for (int h = 0; h < 2; ++h) {
                            const int ib = 2 * j64 + h;
                            const int ls = static_cast<int>(((sl[ib >> 1] >> (4 * (ib & 1))) & 0x0Fu) |
                                                            (((sh >> (2 * ib)) & 3u) << 4)) - 32;
                            int32_t dot = 0;
                            for (int k = 0; k < 16; ++k) {
                                const uint8_t qb = qs[16 * ib + k];
                                dot += static_cast<int32_t>(ab.qs[h * 32 + k])      * static_cast<int32_t>(kvalues_iq4nl[qb & 0x0Fu]);
                                dot += static_cast<int32_t>(ab.qs[h * 32 + 16 + k]) * static_cast<int32_t>(kvalues_iq4nl[qb >> 4]);
                            }
                            const float dx = (h == 0) ? ab.d0 : ab.d1;
                            const float sw = d * static_cast<float>(ls);
                            acc = std::fma(sw * dx, static_cast<float>(dot), acc);
                        }
                    }
                } else if (quant_type == kMarlinTypeIQ3S) {
                    const float d = strata::quant::fp16_to_fp32(load_u16_le(bp));
                    const uint8_t* qs    = bp + 2;
                    const uint8_t* qh    = bp + 66;
                    const uint8_t* signs = bp + 74;
                    for (int j64 = 0; j64 < 4; ++j64) {
                        const MarlinActQ81Block64& ab = arow[sb * 4 + j64];
                        const uint8_t scb = bp[106 + j64];
                        for (int h = 0; h < 2; ++h) {
                            const int ib = 2 * j64 + h;
                            const int sc5 = (((h == 0 ? (scb & 0x0Fu) : (scb >> 4)) << 1) | 1);
                            int32_t dot = 0;
                            for (int q = 0; q < 8; ++q) {
                                const uint32_t g_idx = static_cast<uint32_t>(qs[8 * ib + q]) |
                                                       ((static_cast<uint32_t>(qh[ib] >> q) & 1u) << 8);
                                const uint32_t gv = iq3s_grid[g_idx];
                                const uint8_t sb_byte = signs[4 * ib + (q >> 1)];
                                const uint32_t sg4 = (q & 1) ? static_cast<uint32_t>(sb_byte >> 4)
                                                             : static_cast<uint32_t>(sb_byte & 0x0Fu);
                                for (int j = 0; j < 4; ++j) {
                                    const int8_t mag = static_cast<int8_t>((gv >> (8 * j)) & 0xFFu);
                                    const int8_t wv  = ((sg4 >> j) & 1u) ? static_cast<int8_t>(-mag) : mag;
                                    dot += static_cast<int32_t>(ab.qs[h * 32 + 4 * q + j]) * static_cast<int32_t>(wv);
                                }
                            }
                            const float dx = (h == 0) ? ab.d0 : ab.d1;
                            const float sw = d * static_cast<float>(sc5);
                            acc = std::fma(sw * dx, static_cast<float>(dot), acc);
                        }
                    }
                }
            }
            out_f32[m * N + n] = acc;
        }
    }
    return true;
}

bool marlin_v2_gemm_q8_1_cpu_sim(int quant_type, const MarlinActQ81Block64* act_q8,
                                 const void* marlin_tiles, float* out_f32,
                                 int64_t M, int64_t N, int64_t K) noexcept {
    if (!marlin_v2_type_supported(quant_type) || !act_q8 || !marlin_tiles || !out_f32) return false;
    if (M <= 0 || N <= 0 || K <= 0 || (N % kMarlinTileN) != 0 || (K % kMarlinTileK) != 0) return false;

    const int64_t n_tiles = N / kMarlinTileN;
    const int64_t k_tiles = K / kMarlinTileK;
    const int64_t nblk64  = K / 64;
    const int64_t m_tiles = (M + 15) / 16;

    for (int64_t mt = 0; mt < m_tiles; ++mt) {
        const int64_t m0 = mt * 16;
        for (int64_t nt = 0; nt < n_tiles; ++nt) {
            const int64_t n0 = nt * 16;
            // Per-lane accumulators for ni in {0, 1}, 4 outputs per lane matching mma.m16n8k32.
            float acc[32][2][4];
            std::memset(acc, 0, sizeof(acc));

            for (int64_t kt = 0; kt < k_tiles; ++kt) {
                for (int j64 = 0; j64 < 4; ++j64) {
                    const int64_t b64 = kt * 4 + j64;

                    // Load A fragments for h=0 and h=1 across all 32 warp lanes.
                    uint32_t a_warp[2][32][4];
                    float dx_row[2][16];
                    float sm_row[2][16];
                    for (int r = 0; r < 16; ++r) {
                        const int64_t gr = m0 + r;
                        if (gr < M) {
                            const MarlinActQ81Block64& ab = act_q8[gr * nblk64 + b64];
                            dx_row[0][r] = ab.d0;
                            dx_row[1][r] = ab.d1;
                            sm_row[0][r] = ab.s0;
                            sm_row[1][r] = ab.s1;
                        } else {
                            dx_row[0][r] = dx_row[1][r] = 0.0f;
                            sm_row[0][r] = sm_row[1][r] = 0.0f;
                        }
                    }
                    for (int h = 0; h < 2; ++h) {
                        for (int l = 0; l < 32; ++l) {
                            const int g = l >> 2;
                            const int t = l & 3;
                            const int64_t r0 = m0 + g;
                            const int64_t r1 = m0 + g + 8;
                            auto pack4 = [&](int64_t r, int k_off) -> uint32_t {
                                if (r >= M) return 0u;
                                const int8_t* p = act_q8[r * nblk64 + b64].qs + h * 32 + k_off;
                                return static_cast<uint32_t>(static_cast<uint8_t>(p[0])) |
                                       (static_cast<uint32_t>(static_cast<uint8_t>(p[1])) << 8) |
                                       (static_cast<uint32_t>(static_cast<uint8_t>(p[2])) << 16) |
                                       (static_cast<uint32_t>(static_cast<uint8_t>(p[3])) << 24);
                            };
                            a_warp[h][l][0] = pack4(r0, 4 * t);
                            a_warp[h][l][1] = pack4(r1, 4 * t);
                            a_warp[h][l][2] = pack4(r0, 16 + 4 * t);
                            a_warp[h][l][3] = pack4(r1, 16 + 4 * t);
                        }
                    }

                    if (quant_type == kMarlinTypeQ4K) {
                        const auto& tile = static_cast<const MarlinTileQ4K*>(marlin_tiles)[nt * k_tiles + kt];
                        for (int h = 0; h < 2; ++h) {
                            const uint32_t mask = (h == 0) ? 0x0F0F0F0Fu : 0xF0F0F0F0u;
                            for (int ni = 0; ni < 2; ++ni) {
                                uint32_t b_warp[32][2];
                                for (int l = 0; l < 32; ++l) {
                                    // Exact lop3.b32-only unpack (ZERO shifts, ZERO PRMT!).
                                    b_warp[l][0] = tile.qs[j64][l][2 * ni + 0] & mask;
                                    b_warp[l][1] = tile.qs[j64][l][2 * ni + 1] & mask;
                                }
                                int32_t d_warp[32][4];
                                mma_m16n8k32_warp_sim<true>(a_warp[h], b_warp, d_warp);
                                for (int l = 0; l < 32; ++l) {
                                    const int g = l >> 2;
                                    const int t = l & 3;
                                    const int p = ni * 4 + t;
                                    const uint32_t dma = tile.dm_pairs[p][0];
                                    const uint32_t dmb = tile.dm_pairs[p][1];
                                    const float da_base = strata::quant::fp16_to_fp32(static_cast<uint16_t>(dma & 0xFFFFu));
                                    const float db_base = strata::quant::fp16_to_fp32(static_cast<uint16_t>(dmb & 0xFFFFu));
                                    const float da = (h == 0) ? da_base : (da_base * 0.0625f);
                                    const float db = (h == 0) ? db_base : (db_base * 0.0625f);
                                    const float dmina = strata::quant::fp16_to_fp32(static_cast<uint16_t>(dma >> 16));
                                    const float dminb = strata::quant::fp16_to_fp32(static_cast<uint16_t>(dmb >> 16));
                                    const uint32_t sma = tile.sm_pairs[j64][p][0];
                                    const uint32_t smb = tile.sm_pairs[j64][p][1];
                                    const uint32_t sca = (h == 0) ? (sma & 0xFFu) : ((sma >> 16) & 0xFFu);
                                    const uint32_t mna = (h == 0) ? ((sma >> 8) & 0xFFu) : (sma >> 24);
                                    const uint32_t scb = (h == 0) ? (smb & 0xFFu) : ((smb >> 16) & 0xFFu);
                                    const uint32_t mnb = (h == 0) ? ((smb >> 8) & 0xFFu) : (smb >> 24);
                                    const float sa = da * static_cast<float>(sca);
                                    const float ma = -(dmina * static_cast<float>(mna));
                                    const float sb = db * static_cast<float>(scb);
                                    const float mb = -(dminb * static_cast<float>(mnb));
                                    const float dx0 = dx_row[h][g];
                                    const float dx1 = dx_row[h][g + 8];
                                    const float sm0 = sm_row[h][g];
                                    const float sm1 = sm_row[h][g + 8];
                                    acc[l][ni][0] = std::fma(dx0, std::fma(sa, dotf_magic_cpu(d_warp[l][0]), ma * sm0), acc[l][ni][0]);
                                    acc[l][ni][1] = std::fma(dx0, std::fma(sb, dotf_magic_cpu(d_warp[l][1]), mb * sm0), acc[l][ni][1]);
                                    acc[l][ni][2] = std::fma(dx1, std::fma(sa, dotf_magic_cpu(d_warp[l][2]), ma * sm1), acc[l][ni][2]);
                                    acc[l][ni][3] = std::fma(dx1, std::fma(sb, dotf_magic_cpu(d_warp[l][3]), mb * sm1), acc[l][ni][3]);
                                }
                            }
                        }
                    } else if (quant_type == kMarlinTypeIQ4XS) {
                        const auto& tile = static_cast<const MarlinTileIQ4XS*>(marlin_tiles)[nt * k_tiles + kt];
                        for (int h = 0; h < 2; ++h) {
                            for (int ni = 0; ni < 2; ++ni) {
                                uint32_t b_warp[32][2];
                                for (int l = 0; l < 32; ++l) {
                                    iq4xs_unpack_b0_b1_cpu(tile.qs[j64][l][2 * h + ni], b_warp[l][0], b_warp[l][1]);
                                }
                                int32_t d_warp[32][4];
                                mma_m16n8k32_warp_sim<false>(a_warp[h], b_warp, d_warp);
                                for (int l = 0; l < 32; ++l) {
                                    const int g = l >> 2;
                                    const int t = l & 3;
                                    const int p = ni * 4 + t;
                                    const float da = strata::quant::fp16_to_fp32(static_cast<uint16_t>(tile.d_pairs[p] & 0xFFFFu));
                                    const float db = strata::quant::fp16_to_fp32(static_cast<uint16_t>(tile.d_pairs[p] >> 16));
                                    const uint32_t ls = tile.ls_pairs[j64][p];
                                    const int8_t lsa = static_cast<int8_t>((ls >> (16 * h + 0)) & 0xFFu);
                                    const int8_t lsb = static_cast<int8_t>((ls >> (16 * h + 8)) & 0xFFu);
                                    const float sa = da * static_cast<float>(lsa);
                                    const float sb = db * static_cast<float>(lsb);
                                    const float dx0 = dx_row[h][g];
                                    const float dx1 = dx_row[h][g + 8];
                                    acc[l][ni][0] = std::fma(sa * dx0, dotf_magic_cpu(d_warp[l][0]), acc[l][ni][0]);
                                    acc[l][ni][1] = std::fma(sb * dx0, dotf_magic_cpu(d_warp[l][1]), acc[l][ni][1]);
                                    acc[l][ni][2] = std::fma(sa * dx1, dotf_magic_cpu(d_warp[l][2]), acc[l][ni][2]);
                                    acc[l][ni][3] = std::fma(sb * dx1, dotf_magic_cpu(d_warp[l][3]), acc[l][ni][3]);
                                }
                            }
                        }
                    } else if (quant_type == kMarlinTypeIQ3S) {
                        const auto& tile = static_cast<const MarlinTileIQ3S*>(marlin_tiles)[nt * k_tiles + kt];
                        for (int h = 0; h < 2; ++h) {
                            for (int ni = 0; ni < 2; ++ni) {
                                uint32_t b_warp[32][2];
                                for (int l = 0; l < 32; ++l) {
                                    const uint32_t w = tile.qs[j64][l][2 * h + ni];
                                    b_warp[l][0] = iq3s_signed4_cpu(iq3s_grid[w & 0x1FFu], (w >> 9) & 0x0Fu);
                                    b_warp[l][1] = iq3s_signed4_cpu(iq3s_grid[(w >> 16) & 0x1FFu], (w >> 25) & 0x0Fu);
                                }
                                int32_t d_warp[32][4];
                                mma_m16n8k32_warp_sim<false>(a_warp[h], b_warp, d_warp);
                                for (int l = 0; l < 32; ++l) {
                                    const int g = l >> 2;
                                    const int t = l & 3;
                                    const int p = ni * 4 + t;
                                    const float da = strata::quant::fp16_to_fp32(static_cast<uint16_t>(tile.d_pairs[p] & 0xFFFFu));
                                    const float db = strata::quant::fp16_to_fp32(static_cast<uint16_t>(tile.d_pairs[p] >> 16));
                                    const uint32_t sc = tile.sc5_pairs[j64][p];
                                    const uint32_t sca = (sc >> (16 * h + 0)) & 0xFFu;
                                    const uint32_t scb = (sc >> (16 * h + 8)) & 0xFFu;
                                    const float sa = da * static_cast<float>(sca);
                                    const float sb = db * static_cast<float>(scb);
                                    const float dx0 = dx_row[h][g];
                                    const float dx1 = dx_row[h][g + 8];
                                    acc[l][ni][0] = std::fma(sa * dx0, dotf_magic_cpu(d_warp[l][0]), acc[l][ni][0]);
                                    acc[l][ni][1] = std::fma(sb * dx0, dotf_magic_cpu(d_warp[l][1]), acc[l][ni][1]);
                                    acc[l][ni][2] = std::fma(sa * dx1, dotf_magic_cpu(d_warp[l][2]), acc[l][ni][2]);
                                    acc[l][ni][3] = std::fma(sb * dx1, dotf_magic_cpu(d_warp[l][3]), acc[l][ni][3]);
                                }
                            }
                        }
                    }
                }
            }

            // Write out [m0..m0+15, n0..n0+15].
            for (int l = 0; l < 32; ++l) {
                const int g = l >> 2;
                const int t = l & 3;
                const int64_t r0 = m0 + g;
                const int64_t r1 = m0 + g + 8;
                for (int ni = 0; ni < 2; ++ni) {
                    const int64_t c0 = n0 + ni * 8 + 2 * t;
                    if (r0 < M) {
                        out_f32[r0 * N + c0 + 0] = acc[l][ni][0];
                        out_f32[r0 * N + c0 + 1] = acc[l][ni][1];
                    }
                    if (r1 < M) {
                        out_f32[r1 * N + c0 + 0] = acc[l][ni][2];
                        out_f32[r1 * N + c0 + 1] = acc[l][ni][3];
                    }
                }
            }
        }
    }
    return true;
}

}  // namespace strata::agx
