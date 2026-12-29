#pragma once
// include/strata/agx/cuda/moe_prefill_iq_math.hpp - Header-only CPU reference math for
// signed-IQ 2-CTA/SM INT8 TC MoE prefill (IQ3_S, IQ3_XXS, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_M).
//
// Mirrors the exact PRMT codebook packing, branchless signed8_nz negation, IQ1_M {-9,-7,-1,+1,+7,+9}
// LUT encoding, canonical 80 B/64-elem Q8_1 quantization, per-32 / per-16 integer dot contraction,
// SwiGLU, FWHT-128 down_rot rotation, and DM16 FP16 clamping implemented in moe_prefill_iq_i8_2cta_agx.cu.

#include "strata/quant/types.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace strata::agx::iq_ref {

constexpr int T_IQ2_XXS = static_cast<int>(strata::quant::Type::IQ2_XXS);
constexpr int T_IQ2_XS  = static_cast<int>(strata::quant::Type::IQ2_XS);
constexpr int T_IQ2_S   = static_cast<int>(strata::quant::Type::IQ2_S);
constexpr int T_IQ3_XXS = static_cast<int>(strata::quant::Type::IQ3_XXS);
constexpr int T_IQ3_S   = static_cast<int>(strata::quant::Type::IQ3_S);
constexpr int T_IQ1_M   = static_cast<int>(strata::quant::Type::IQ1_M);
constexpr int T_IQ4_XS  = static_cast<int>(strata::quant::Type::IQ4_XS);
constexpr int T_Q4_K    = static_cast<int>(strata::quant::Type::Q4_K);

constexpr int kActBlockBytes = 80;

inline constexpr bool is_signed_iq(int t) noexcept {
    return t == T_IQ3_S || t == T_IQ3_XXS || t == T_IQ2_XXS ||
           t == T_IQ2_XS || t == T_IQ2_S || t == T_IQ1_M;
}

inline constexpr bool iq_is_per16(int t) noexcept {
    return t == T_IQ2_XS || t == T_IQ2_S || t == T_IQ1_M;
}

inline constexpr int iq_ast_stages(int t) noexcept {
    return iq_is_per16(t) ? 2 : 3;
}

inline constexpr size_t iq_block_bytes(int t) noexcept {
    return t == T_IQ3_S ? 110u : t == T_IQ3_XXS ? 98u : t == T_IQ2_S ? 82u
         : t == T_IQ2_XS ? 74u : t == T_IQ2_XXS ? 66u : t == T_IQ1_M ? 56u
         : t == T_IQ4_XS ? 136u : t == T_Q4_K ? 144u : 0u;
}

inline constexpr size_t iq_packed_grid_bytes(int t) noexcept {
    return t == T_IQ3_XXS ? 512u : t == T_IQ3_S ? 1024u : t == T_IQ2_XXS ? 1024u
         : t == T_IQ2_XS ? 2048u : t == T_IQ2_S ? 4096u : t == T_IQ1_M ? 4096u : 0u;
}

inline constexpr size_t iq_tr128_smem_bytes(int t) noexcept {
    constexpr size_t wt_b = 2u * 128u * 64u;
    const size_t fsc_b = 2u * 128u * (iq_is_per16(t) ? 4u : 2u) * sizeof(float);
    const size_t ast = static_cast<size_t>(iq_ast_stages(t));
    const size_t aq_b = ast * 128u * 64u;
    const size_t am_b = ast * 128u * 8u;
    const size_t grid_b = iq_packed_grid_bytes(t);
    constexpr size_t ps_b = 512u * sizeof(int32_t);
    const size_t extra_b = iq_is_per16(t) ? (128u * sizeof(int32_t) + 16u) : 0u;
    return wt_b + fsc_b + aq_b + am_b + grid_b + ps_b + extra_b;
}

// IEEE-754 binary16 <-> float32 exact bit conversions (zero CUDA header dependency).
inline float fp16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0u) { m <<= 1; --e; }
            m &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, 4);
    return out;
}

inline uint16_t f32_to_fp16_bits(float v) noexcept {
    if (!std::isfinite(v)) return 0u;
    v = std::max(-65504.0f, std::min(65504.0f, v));
    uint32_t bits = 0;
    std::memcpy(&bits, &v, 4);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        const int shift = 14 - exp;
        const uint32_t rb = (1u << (shift - 1)) - 1u + ((mant >> shift) & 1u);
        return static_cast<uint16_t>(sign | ((mant + rb) >> shift));
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    const uint32_t rb = 0x00000FFFu + ((mant >> 13) & 1u);
    mant += rb;
    if (mant & 0x00800000u) { mant = 0; ++exp; if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu); }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

// Host equivalent of PTX __byte_perm(a, b, sel).
inline uint32_t host_byte_perm(uint32_t a, uint32_t b, uint32_t sel) noexcept {
    uint32_t out = 0;
    for (int i = 0; i < 4; ++i) {
        const uint32_t s = (sel >> (4 * i)) & 7u;
        const uint32_t src = (s < 4u) ? a : b;
        const uint32_t byte = (src >> (8u * (s & 3u))) & 0xFFu;
        out |= byte << (8 * i);
    }
    return out;
}

inline uint32_t host_popc(uint32_t x) noexcept {
    uint32_t c = 0;
    while (x) { x &= (x - 1u); ++c; }
    return c;
}

// Exact host mirror of device signed8_nz & signed8_nz_parity.
inline void host_signed8_nz(uint32_t gx, uint32_t gy, uint32_t sb, uint32_t& qx, uint32_t& qy) noexcept {
    const uint32_t c0 = ((sb & 0x0Fu) * 0x00204081u) & 0x01010101u;
    const uint32_t c1 = (((sb >> 4) & 0x0Fu) * 0x00204081u) & 0x01010101u;
    const uint32_t m0 = c0 * 0xFFu;
    const uint32_t m1 = c1 * 0xFFu;
    qx = (gx ^ m0) + c0;
    qy = (gy ^ m1) + c1;
}

inline void host_signed8_nz_parity(uint32_t gx, uint32_t gy, uint32_t sg7, uint32_t& qx, uint32_t& qy) noexcept {
    uint32_t b = sg7 & 0x7Fu;
    b |= (host_popc(b) & 1u) << 7;
    host_signed8_nz(gx, gy, b, qx, qy);
}

inline uint32_t host_iq2bit_byte_to_prmt_sel(uint32_t b) noexcept {
    const uint32_t t0 = (b & 0x0Fu) | ((b & 0xF0u) << 4);
    return (t0 & 0x0303u) | ((t0 & 0x0C0Cu) << 2);
}

// Pack a host codebook into the exact PRMT-compressed SMEM representation used on GPU.
inline std::vector<uint16_t> pack_iq3s_grid_prmt(const uint32_t* grid512) {
    std::vector<uint16_t> out(512);
    for (int i = 0; i < 512; ++i) {
        const uint32_t v = grid512[i];
        out[i] = static_cast<uint16_t>(((v >> 1) & 7u) | (((v >> 9) & 7u) << 4)
                                     | (((v >> 17) & 7u) << 8) | (((v >> 25) & 7u) << 12));
    }
    return out;
}

inline std::vector<uint16_t> pack_iq3xxs_grid_prmt(const uint32_t* grid256) {
    std::vector<uint16_t> out(256);
    for (int i = 0; i < 256; ++i) {
        const uint32_t v = grid256[i];
        out[i] = static_cast<uint16_t>(((v >> 3) & 7u) | (((v >> 11) & 7u) << 4)
                                     | (((v >> 19) & 7u) << 8) | (((v >> 27) & 7u) << 12));
    }
    return out;
}

inline std::vector<uint32_t> pack_iq2_grid_prmt(const uint64_t* grid, size_t n) {
    std::vector<uint32_t> out(n);
    for (size_t i = 0; i < n; ++i) {
        const uint32_t vx = static_cast<uint32_t>(grid[i] & 0xFFFFFFFFull);
        const uint32_t vy = static_cast<uint32_t>(grid[i] >> 32);
        const uint32_t s0 = ((vx >> 4) & 3u) | (((vx >> 12) & 3u) << 4)
                          | (((vx >> 20) & 3u) << 8) | (((vx >> 28) & 3u) << 12);
        const uint32_t s1 = ((vy >> 4) & 3u) | (((vy >> 12) & 3u) << 4)
                          | (((vy >> 20) & 3u) << 8) | (((vy >> 28) & 3u) << 12);
        out[i] = s0 | (s1 << 16);
    }
    return out;
}

// Pack CPU iq1s_grid (uint64_t: 8 signed bytes in {-1, 0, +1}) into the exact 2-bit SMEM table
// equivalent to GPU's iq1s_grid_gpu packing (elem j -> (grid[j] + 1) in {0, 1, 2}).
inline std::vector<uint16_t> pack_iq1m_grid_from_cpu64(const uint64_t* grid2048) {
    std::vector<uint16_t> out(2048);
    for (int i = 0; i < 2048; ++i) {
        uint8_t b0 = 0, b1 = 0;
        for (int j = 0; j < 4; ++j) {
            const int8_t v0 = static_cast<int8_t>((grid2048[i] >> (8 * j)) & 0xFFu);
            const int8_t v1 = static_cast<int8_t>((grid2048[i] >> (8 * (4 + j))) & 0xFFu);
            b0 |= static_cast<uint8_t>((static_cast<uint32_t>(v0 + 1) & 3u) << (2 * j));
            b1 |= static_cast<uint8_t>((static_cast<uint32_t>(v1 + 1) & 3u) << (2 * j));
        }
        out[i] = static_cast<uint16_t>(b0 | (static_cast<uint16_t>(b1) << 8));
    }
    return out;
}

struct PackedIqTables {
    std::vector<uint16_t> iq3s;
    std::vector<uint16_t> iq3xxs;
    std::vector<uint32_t> iq2xxs;
    std::vector<uint32_t> iq2xs;
    std::vector<uint32_t> iq2s;
    std::vector<uint16_t> iq1m;
};

inline uint32_t host_ld16(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8);
}

inline uint32_t host_ld32(const uint8_t* p) noexcept {
    return host_ld16(p) | (host_ld16(p + 2) << 16);
}

// Decode one 32-element sub-block ib (0..7) of a 256-element signed-IQ super-block using the
// EXACT PRMT + signed8_nz + scale math of iq_signed_i8tc_tr128_kernel.
inline void decode_iq_subblock32_kernel_exact(int wt, const uint8_t* bp, int ib,
                                              const PackedIqTables& tab,
                                              int8_t q_out[32], float& sc0_out, float& sc1_out) noexcept {
    uint32_t q[8] = {};
    if (wt == T_IQ3_S) {
        constexpr uint32_t kLut0 = 0x07050301u, kLut1 = 0x0F0D0B09u;
        const uint32_t a = host_ld32(bp + 2 + 8 * ib);
        const uint32_t b = host_ld32(bp + 6 + 8 * ib);
        const uint32_t sg = host_ld32(bp + 74 + 4 * ib);
        const uint32_t d16 = host_ld16(bp);
        const uint32_t qh = bp[66 + ib];
        const uint32_t sc4 = (bp[106 + (ib >> 1)] >> (4 * (ib & 1))) & 0xFu;
        host_signed8_nz(host_byte_perm(kLut0, kLut1, tab.iq3s[(a & 255u) | ((qh << 8) & 256u)]),
                        host_byte_perm(kLut0, kLut1, tab.iq3s[((a >> 8) & 255u) | ((qh << 7) & 256u)]),
                        sg & 0xFFu, q[0], q[1]);
        host_signed8_nz(host_byte_perm(kLut0, kLut1, tab.iq3s[((a >> 16) & 255u) | ((qh << 6) & 256u)]),
                        host_byte_perm(kLut0, kLut1, tab.iq3s[(a >> 24) | ((qh << 5) & 256u)]),
                        (sg >> 8) & 0xFFu, q[2], q[3]);
        host_signed8_nz(host_byte_perm(kLut0, kLut1, tab.iq3s[(b & 255u) | ((qh << 4) & 256u)]),
                        host_byte_perm(kLut0, kLut1, tab.iq3s[((b >> 8) & 255u) | ((qh << 3) & 256u)]),
                        (sg >> 16) & 0xFFu, q[4], q[5]);
        host_signed8_nz(host_byte_perm(kLut0, kLut1, tab.iq3s[((b >> 16) & 255u) | ((qh << 2) & 256u)]),
                        host_byte_perm(kLut0, kLut1, tab.iq3s[(b >> 24) | ((qh << 1) & 256u)]),
                        sg >> 24, q[6], q[7]);
        sc0_out = sc1_out = fp16_bits_to_f32(static_cast<uint16_t>(d16)) * static_cast<float>((sc4 << 1) | 1u);
    } else if (wt == T_IQ3_XXS) {
        constexpr uint32_t kLut0 = 0x1C140C04u, kLut1 = 0x3E342C24u;
        const uint32_t a = host_ld32(bp + 2 + 8 * ib);
        const uint32_t b = host_ld32(bp + 6 + 8 * ib);
        const uint32_t aux = host_ld32(bp + 66 + 4 * ib);
        const uint32_t d16 = host_ld16(bp);
        host_signed8_nz_parity(host_byte_perm(kLut0, kLut1, tab.iq3xxs[a & 255u]),
                               host_byte_perm(kLut0, kLut1, tab.iq3xxs[(a >> 8) & 255u]), aux, q[0], q[1]);
        host_signed8_nz_parity(host_byte_perm(kLut0, kLut1, tab.iq3xxs[(a >> 16) & 255u]),
                               host_byte_perm(kLut0, kLut1, tab.iq3xxs[a >> 24]), aux >> 7, q[2], q[3]);
        host_signed8_nz_parity(host_byte_perm(kLut0, kLut1, tab.iq3xxs[b & 255u]),
                               host_byte_perm(kLut0, kLut1, tab.iq3xxs[(b >> 8) & 255u]), aux >> 14, q[4], q[5]);
        host_signed8_nz_parity(host_byte_perm(kLut0, kLut1, tab.iq3xxs[(b >> 16) & 255u]),
                               host_byte_perm(kLut0, kLut1, tab.iq3xxs[b >> 24]), aux >> 21, q[6], q[7]);
        sc0_out = sc1_out = fp16_bits_to_f32(static_cast<uint16_t>(d16)) * 0.25f * static_cast<float>((aux >> 27) | 1u);
    } else if (wt == T_IQ2_XXS) {
        constexpr uint32_t kLut = 0x002B1908u;
        const uint32_t a = host_ld32(bp + 2 + 8 * ib);
        const uint32_t aux = host_ld32(bp + 6 + 8 * ib);
        const uint32_t d16 = host_ld16(bp);
        const uint32_t p0 = tab.iq2xxs[a & 255u];
        const uint32_t p1 = tab.iq2xxs[(a >> 8) & 255u];
        const uint32_t p2 = tab.iq2xxs[(a >> 16) & 255u];
        const uint32_t p3 = tab.iq2xxs[a >> 24];
        host_signed8_nz_parity(host_byte_perm(kLut, 0u, p0), host_byte_perm(kLut, 0u, p0 >> 16), aux, q[0], q[1]);
        host_signed8_nz_parity(host_byte_perm(kLut, 0u, p1), host_byte_perm(kLut, 0u, p1 >> 16), aux >> 7, q[2], q[3]);
        host_signed8_nz_parity(host_byte_perm(kLut, 0u, p2), host_byte_perm(kLut, 0u, p2 >> 16), aux >> 14, q[4], q[5]);
        host_signed8_nz_parity(host_byte_perm(kLut, 0u, p3), host_byte_perm(kLut, 0u, p3 >> 16), aux >> 21, q[6], q[7]);
        sc0_out = sc1_out = fp16_bits_to_f32(static_cast<uint16_t>(d16)) * 0.125f * static_cast<float>((aux >> 27) | 1u);
    } else if (wt == T_IQ2_XS) {
        constexpr uint32_t kLut = 0x002B1908u;
        const uint32_t a = host_ld32(bp + 2 + 8 * ib);
        const uint32_t b = host_ld32(bp + 6 + 8 * ib);
        const uint32_t c0 = a & 0xFFFFu, c1 = a >> 16, c2 = b & 0xFFFFu, c3 = b >> 16;
        const uint32_t p0 = tab.iq2xs[c0 & 511u], p1 = tab.iq2xs[c1 & 511u];
        const uint32_t p2 = tab.iq2xs[c2 & 511u], p3 = tab.iq2xs[c3 & 511u];
        host_signed8_nz_parity(host_byte_perm(kLut, 0u, p0), host_byte_perm(kLut, 0u, p0 >> 16), c0 >> 9, q[0], q[1]);
        host_signed8_nz_parity(host_byte_perm(kLut, 0u, p1), host_byte_perm(kLut, 0u, p1 >> 16), c1 >> 9, q[2], q[3]);
        host_signed8_nz_parity(host_byte_perm(kLut, 0u, p2), host_byte_perm(kLut, 0u, p2 >> 16), c2 >> 9, q[4], q[5]);
        host_signed8_nz_parity(host_byte_perm(kLut, 0u, p3), host_byte_perm(kLut, 0u, p3 >> 16), c3 >> 9, q[6], q[7]);
        const float d_sb = fp16_bits_to_f32(static_cast<uint16_t>(host_ld16(bp))) * 0.125f;
        const uint32_t scb = bp[66 + ib];
        sc0_out = d_sb * static_cast<float>(((scb & 15u) << 1) | 1u);
        sc1_out = d_sb * static_cast<float>((((scb >> 4) & 15u) << 1) | 1u);
    } else if (wt == T_IQ2_S) {
        constexpr uint32_t kLut = 0x002B1908u;
        const uint32_t a = host_ld32(bp + 2 + 4 * ib);
        const uint32_t sg = host_ld32(bp + 34 + 4 * ib);
        const uint32_t qh = bp[66 + ib];
        const uint32_t scb = bp[74 + ib];
        const uint32_t p0 = tab.iq2s[(a & 255u) | ((qh << 8) & 0x300u)];
        const uint32_t p1 = tab.iq2s[((a >> 8) & 255u) | ((qh << 6) & 0x300u)];
        const uint32_t p2 = tab.iq2s[((a >> 16) & 255u) | ((qh << 4) & 0x300u)];
        const uint32_t p3 = tab.iq2s[(a >> 24) | ((qh << 2) & 0x300u)];
        host_signed8_nz(host_byte_perm(kLut, 0u, p0), host_byte_perm(kLut, 0u, p0 >> 16), sg & 0xFFu, q[0], q[1]);
        host_signed8_nz(host_byte_perm(kLut, 0u, p1), host_byte_perm(kLut, 0u, p1 >> 16), (sg >> 8) & 0xFFu, q[2], q[3]);
        host_signed8_nz(host_byte_perm(kLut, 0u, p2), host_byte_perm(kLut, 0u, p2 >> 16), (sg >> 16) & 0xFFu, q[4], q[5]);
        host_signed8_nz(host_byte_perm(kLut, 0u, p3), host_byte_perm(kLut, 0u, p3 >> 16), sg >> 24, q[6], q[7]);
        const float d_sb = fp16_bits_to_f32(static_cast<uint16_t>(host_ld16(bp))) * 0.125f;
        sc0_out = d_sb * static_cast<float>(((scb & 15u) << 1) | 1u);
        sc1_out = d_sb * static_cast<float>((((scb >> 4) & 15u) << 1) | 1u);
    } else if (wt == T_IQ1_M) {
        constexpr uint32_t kPosLut = 0x000901F9u;
        constexpr uint32_t kNegLut = 0x0007FFF7u;
        const uint32_t a = host_ld32(bp + 4 * ib);
        const uint32_t b = host_ld16(bp + 32 + 2 * ib);
        const uint32_t s01 = host_ld32(bp + 48);
        const uint32_t s23 = host_ld32(bp + 52);
        auto dec8 = [&](uint32_t qs_b, uint32_t qh4, uint32_t& o0, uint32_t& o1) {
            const uint32_t p16 = tab.iq1m[qs_b | ((qh4 & 7u) << 8)];
            const uint32_t lut = (qh4 & 8u) ? kNegLut : kPosLut;
            o0 = host_byte_perm(lut, 0u, host_iq2bit_byte_to_prmt_sel(p16 & 0xFFu));
            o1 = host_byte_perm(lut, 0u, host_iq2bit_byte_to_prmt_sel(p16 >> 8));
        };
        dec8(a & 0xFFu, b & 0xFu, q[0], q[1]);
        dec8((a >> 8) & 0xFFu, (b >> 4) & 0xFu, q[2], q[3]);
        dec8((a >> 16) & 0xFFu, (b >> 8) & 0xFu, q[4], q[5]);
        dec8(a >> 24, (b >> 12) & 0xFu, q[6], q[7]);
        const uint32_t d16 = ((s01 >> 12) & 0x000Fu) | ((s01 >> 24) & 0x00F0u)
                           | ((s23 >> 4) & 0x0F00u) | ((s23 >> 16) & 0xF000u);
        const uint32_t sc_word = (ib < 4) ? s01 : s23;
        const uint32_t sc_ib = (sc_word >> (16 * ((ib >> 1) & 1))) & 0xFFFFu;
        const uint32_t tmp6 = (sc_ib >> (6 * (ib & 1))) & 0x3Fu;
        const float d_sb = fp16_bits_to_f32(static_cast<uint16_t>(d16)) * 0.125f;
        sc0_out = d_sb * static_cast<float>(((tmp6 & 7u) << 1) | 1u);
        sc1_out = d_sb * static_cast<float>((((tmp6 >> 3) & 7u) << 1) | 1u);
    }
    std::memcpy(q_out, q, 32);
}

// Quantize float row [K] (K % 64 == 0) into canonical 80 B/64-elem Q8_1 blocks.
inline void quantize_row_nat80(const float* src, int K, uint8_t* dst) noexcept {
    const int nblk = K / 64;
    for (int b = 0; b < nblk; ++b) {
        uint8_t* out = dst + static_cast<size_t>(b) * kActBlockBytes;
        float d[2] = {0.0f, 0.0f};
        float s[2] = {0.0f, 0.0f};
        for (int h = 0; h < 2; ++h) {
            float am = 0.0f;
            for (int j = 0; j < 32; ++j) {
                const float v = std::isfinite(src[b * 64 + h * 32 + j]) ? src[b * 64 + h * 32 + j] : 0.0f;
                am = std::max(am, std::fabs(v));
            }
            const float inv = (am > 0.0f && std::isfinite(am)) ? (127.0f / am) : 0.0f;
            d[h] = std::isfinite(am) ? (am / 127.0f) : 0.0f;
            int sum = 0;
            for (int j = 0; j < 32; ++j) {
                const float v = std::isfinite(src[b * 64 + h * 32 + j]) ? src[b * 64 + h * 32 + j] : 0.0f;
                const int qi = (inv != 0.0f) ? std::max(-127, std::min(127, static_cast<int>(std::lrintf(v * inv)))) : 0;
                out[h * 32 + j] = static_cast<uint8_t>(static_cast<int8_t>(qi));
                sum += qi;
            }
            s[h] = static_cast<float>(sum);
        }
        std::memcpy(out + 64, &d[0], 4);
        std::memcpy(out + 68, &d[1], 4);
        std::memcpy(out + 72, &s[0], 4);
        std::memcpy(out + 76, &s[1], 4);
    }
}

// Exact host FWHT-128 block transform (matches fwht128_warp_agx and moe_fused_iq.cu fwht128_warp).
inline void fwht128_blocks_host(float* x, int cols, const float* signs) noexcept {
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    for (int base = 0; base < cols; base += 128) {
        if (signs != nullptr) {
            for (int i = 0; i < 128; ++i) x[base + i] *= signs[base + i];
        }
        for (int len = 1; len < 128; len <<= 1) {
            for (int i = 0; i < 128; i += 2 * len) {
                for (int j = 0; j < len; ++j) {
                    const float a = x[base + i + j];
                    const float b = x[base + i + j + len];
                    x[base + i + j] = a + b;
                    x[base + i + j + len] = a - b;
                }
            }
        }
        for (int i = 0; i < 128; ++i) x[base + i] *= kInvSqrt128;
    }
}

// Exact integer-TC dot product of one signed-IQ row against one canonical 80 B/64-elem Q8_1 activation row.
inline float iq_row_dot_nat80_kernel_exact(int wt, const uint8_t* wrow, const uint8_t* act_nat80,
                                           int K, const PackedIqTables& tab) noexcept {
    const size_t bs = iq_block_bytes(wt);
    const int nsb = K / 256;
    const bool per16 = iq_is_per16(wt);
    float acc = 0.0f;
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* bp = wrow + static_cast<size_t>(sb) * bs;
        for (int ib = 0; ib < 8; ++ib) {
            int8_t wq[32];
            float sc0 = 0.0f, sc1 = 0.0f;
            decode_iq_subblock32_kernel_exact(wt, bp, ib, tab, wq, sc0, sc1);
            const int stage = sb * 4 + (ib >> 1);
            const int half = ib & 1;
            const uint8_t* ablk = act_nat80 + static_cast<size_t>(stage) * kActBlockBytes;
            const int8_t* aq = reinterpret_cast<const int8_t*>(ablk + half * 32);
            float dx = 0.0f;
            std::memcpy(&dx, ablk + 64 + half * 4, 4);
            if (!per16) {
                int32_t dot = 0;
                for (int j = 0; j < 32; ++j) dot += static_cast<int32_t>(wq[j]) * static_cast<int32_t>(aq[j]);
                acc = std::fmaf(sc0 * dx, static_cast<float>(dot), acc);
            } else {
                int32_t d0 = 0, d1 = 0;
                for (int j = 0; j < 16; ++j) d0 += static_cast<int32_t>(wq[j]) * static_cast<int32_t>(aq[j]);
                for (int j = 16; j < 32; ++j) d1 += static_cast<int32_t>(wq[j]) * static_cast<int32_t>(aq[j]);
                acc = std::fmaf(dx, std::fmaf(sc1, static_cast<float>(d1), sc0 * static_cast<float>(d0)), acc);
            }
        }
    }
    return acc;
}

}  // namespace strata::agx::iq_ref
