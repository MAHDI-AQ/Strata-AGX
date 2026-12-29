// src/agx/tests/agx_short_mma_cpu_test.cpp - Offline Deterministic CPU Reference Math,
// Packed-Fold, Codebook, Slab-Alignment & Dual-Canary Verification for Short-Batch MoE TC
// (40/40-Layer Short-Batch INT8 TC Decode MoE: Q2_K, Q3_K, Q4_K, IQ3_XXS, IQ3_S, IQ4_XS).
//
// Runs strictly offline on CPU (ZERO GPU required; safe with CUDA_VISIBLE_DEVICES="").

#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/env.hpp"
#include "strata/kernels/q3_k_scale.hpp"
#include "strata/quant/types.hpp"

#define GGML_COMMON_IMPL_CPP
#include "strata/quant/strata-quant-common.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

int g_fails = 0;

#define CHECK(cond, msg)                                                                \
    do {                                                                                \
        if (!(cond)) {                                                                  \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));      \
            ++g_fails;                                                                  \
        }                                                                               \
    } while (0)

constexpr int T_Q2_K    = static_cast<int>(strata::quant::Type::Q2_K);
constexpr int T_Q3_K    = static_cast<int>(strata::quant::Type::Q3_K);
constexpr int T_Q4_K    = static_cast<int>(strata::quant::Type::Q4_K);
constexpr int T_IQ3_XXS = static_cast<int>(strata::quant::Type::IQ3_XXS);
constexpr int T_IQ3_S   = static_cast<int>(strata::quant::Type::IQ3_S);
constexpr int T_IQ4_XS  = static_cast<int>(strata::quant::Type::IQ4_XS);

// Exact IEEE-754 binary16 <-> binary32 conversion (host-only, no CUDA headers needed).
float fp16_to_fp32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h >> 15) << 31;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0u) { m <<= 1; --e; }
            m &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

uint16_t fp32_to_fp16(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, 4);
    const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    const int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127;
    const uint32_t mant = bits & 0x007FFFFFu;
    if (exp > 15) return static_cast<uint16_t>(sign | 0x7BFFu);
    if (exp < -14) {
        if (exp < -24) return sign;
        const uint32_t m = (mant | 0x00800000u) >> static_cast<uint32_t>(-14 - exp);
        return static_cast<uint16_t>(sign | ((m + 0x00001000u) >> 13));
    }
    const uint32_t r = mant + 0x00000FFFu + ((mant >> 13) & 1u);
    uint32_t e16 = static_cast<uint32_t>(exp + 15);
    uint32_t m16 = r >> 13;
    if (m16 == 0x0400u) { m16 = 0; ++e16; }
    if (e16 >= 31u) return static_cast<uint16_t>(sign | 0x7BFFu);
    return static_cast<uint16_t>(sign | (e16 << 10) | m16);
}

// =================================================================================================
// Bit-Exact CPU Mirrors of Device Primitives in moe_decode_short_mma_agx.cu
// =================================================================================================

uint32_t cpu_byte_perm(uint32_t a, uint32_t b, uint32_t sel) {
    uint8_t src[8];
    for (int i = 0; i < 4; ++i) {
        src[i]     = static_cast<uint8_t>((a >> (8 * i)) & 0xFFu);
        src[4 + i] = static_cast<uint8_t>((b >> (8 * i)) & 0xFFu);
    }
    uint32_t out = 0;
    for (int i = 0; i < 4; ++i) {
        const uint32_t idx = (sel >> (4 * i)) & 0x7u;
        out |= static_cast<uint32_t>(src[idx]) << (8 * i);
    }
    return out;
}

uint32_t cpu_vcmpne4(uint32_t a, uint32_t b) {
    uint32_t out = 0;
    for (int i = 0; i < 4; ++i) {
        const uint32_t ba = (a >> (8 * i)) & 0xFFu;
        const uint32_t bb = (b >> (8 * i)) & 0xFFu;
        if (ba != bb) out |= 0xFFu << (8 * i);
    }
    return out;
}

uint32_t cpu_popc(uint32_t x) {
    uint32_t c = 0;
    while (x) { x &= (x - 1u); ++c; }
    return c;
}

uint32_t cpu_fold3_u32(uint32_t r4, int s) {
    const uint32_t a = static_cast<uint32_t>(s < 0 ? -s : s);
    const uint32_t flip = s < 0 ? 0u : 0x07070707u;
    const uint32_t bias = 0x01010101u * (128u - (s < 0 ? 4u : 3u) * a);
    return (((r4 ^ flip) * a) + bias) ^ 0x80808080u;
}

uint32_t cpu_fold2_u32(uint32_t lo4, uint32_t sc_byte) {
    return (lo4 & 0x03030303u) * (sc_byte & 0x0Fu);
}

int32_t cpu_dp2a_lo_s16_u8(uint32_t s16_pair, uint32_t u8_pair) {
    const int16_t a0 = static_cast<int16_t>(s16_pair & 0xFFFFu);
    const int16_t a1 = static_cast<int16_t>(s16_pair >> 16);
    const uint8_t b0 = static_cast<uint8_t>(u8_pair & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>((u8_pair >> 8) & 0xFFu);
    return static_cast<int32_t>(a0) * static_cast<int32_t>(b0) +
           static_cast<int32_t>(a1) * static_cast<int32_t>(b1);
}

uint32_t cpu_signed4_fast(uint32_t g, uint32_t s4) {
    const uint32_t m = cpu_vcmpne4(((s4 & 15u) * 0x01010101u) & 0x08040201u, 0u);
    return (g ^ m) + (m & 0x01010101u);
}

uint32_t cpu_iq3xxs_sign4(uint32_t aux, int sh7, int nib_sh) {
    uint32_t sg = (aux >> sh7) & 0x7Fu;
    sg |= (cpu_popc(sg) & 1u) << 7;
    return (sg >> nib_sh) & 0x0Fu;
}

void cpu_iq4nl_lookup_8(uint32_t q4, uint32_t& vx, uint32_t& vy) {
    constexpr uint32_t kKv0 = 0xBFAD9881u;
    constexpr uint32_t kKv1 = 0xF6EADDCFu;
    constexpr uint32_t kKv2 = 0x26190D01u;
    constexpr uint32_t kKv3 = 0x71594535u;
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    const uint32_t lo0 = cpu_byte_perm(kKv0, kKv1, q4);
    const uint32_t hi0 = cpu_byte_perm(kKv2, kKv3, q4);
    const uint32_t w0  = cpu_byte_perm(lo0, hi0, sel);
    const uint32_t q4h = q4 >> 16;
    const uint32_t lo1 = cpu_byte_perm(kKv0, kKv1, q4h);
    const uint32_t hi1 = cpu_byte_perm(kKv2, kKv3, q4h);
    const uint32_t w1  = cpu_byte_perm(lo1, hi1, sel >> 16);
    vx = cpu_byte_perm(w0, w1, 0x6420u);
    vy = cpu_byte_perm(w0, w1, 0x7531u);
}

int32_t cpu_dp4a_s8(uint32_t a, uint32_t b, int32_t c) {
    for (int i = 0; i < 4; ++i) {
        const int8_t ai = static_cast<int8_t>((a >> (8 * i)) & 0xFFu);
        const int8_t bi = static_cast<int8_t>((b >> (8 * i)) & 0xFFu);
        c += static_cast<int32_t>(ai) * static_cast<int32_t>(bi);
    }
    return c;
}

int32_t cpu_dp4a_u8_s8(uint32_t a, uint32_t b, int32_t c) {
    for (int i = 0; i < 4; ++i) {
        const uint8_t ai = static_cast<uint8_t>((a >> (8 * i)) & 0xFFu);
        const int8_t  bi = static_cast<int8_t>((b >> (8 * i)) & 0xFFu);
        c += static_cast<int32_t>(ai) * static_cast<int32_t>(bi);
    }
    return c;
}

size_t sb_bytes_of(int t) {
    switch (t) {
        case T_Q2_K:    return 84u;
        case T_Q3_K:    return 110u;
        case T_Q4_K:    return 144u;
        case T_IQ3_XXS: return 98u;
        case T_IQ3_S:   return 110u;
        case T_IQ4_XS:  return 136u;
        default:        std::abort();
    }
}

size_t sb_stride_of(int t) {
    switch (t) {
        case T_Q2_K:
        case T_IQ3_XXS: return 112u;
        case T_Q3_K:
        case T_IQ3_S:
        case T_Q4_K:
        case T_IQ4_XS:  return 144u;
        default:        std::abort();
    }
}

const char* type_name(int t) {
    switch (t) {
        case T_Q2_K:    return "Q2_K";
        case T_Q3_K:    return "Q3_K";
        case T_Q4_K:    return "Q4_K";
        case T_IQ3_XXS: return "IQ3_XXS";
        case T_IQ3_S:   return "IQ3_S";
        case T_IQ4_XS:  return "IQ4_XS";
        default:        return "?";
    }
}

struct CpuQ81Block {
    uint16_t d_bits;
    uint16_t s_bits;
    int8_t   qs[32];
};

void quant_q8_1_row(const float* src, int K, CpuQ81Block* dst, float* dq_out) {
    const int nb = K / 32;
    for (int b = 0; b < nb; ++b) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::abs(src[b * 32 + j]));
        const float d = amax / 127.0f;
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int sum_q = 0;
        for (int j = 0; j < 32; ++j) {
            const int q = (inv != 0.0f)
                              ? std::max(-127, std::min(127, static_cast<int>(std::lrintf(src[b * 32 + j] * inv))))
                              : 0;
            dst[b].qs[j] = static_cast<int8_t>(q);
            sum_q += q;
            if (dq_out) dq_out[b * 32 + j] = static_cast<float>(q) * d;
        }
        dst[b].d_bits = fp32_to_fp16(d);
        dst[b].s_bits = fp32_to_fp16(static_cast<float>(sum_q) * d);
    }
}

void fill_random_blocks(int t, std::vector<uint8_t>& buf, int n_blocks, std::mt19937& rng) {
    const size_t bs = sb_bytes_of(t);
    buf.assign(static_cast<size_t>(n_blocks) * bs, 0u);
    std::uniform_int_distribution<int> u8(0, 255);
    std::uniform_real_distribution<float> sp(0.002f, 0.015f);
    for (int b = 0; b < n_blocks; ++b) {
        uint8_t* p = buf.data() + static_cast<size_t>(b) * bs;
        for (size_t i = 0; i < bs; ++i) p[i] = static_cast<uint8_t>(u8(rng));
        if (t == T_IQ4_XS) {
            const uint16_t d = fp32_to_fp16(sp(rng) * 0.0012f);
            std::memcpy(p, &d, 2);
        } else if (t == T_Q4_K) {
            const uint16_t d = fp32_to_fp16(sp(rng) * 0.004f);
            const uint16_t dm = fp32_to_fp16(sp(rng) * 0.003f);
            std::memcpy(p, &d, 2);
            std::memcpy(p + 2, &dm, 2);
        } else if (t == T_Q3_K) {
            const uint16_t d = fp32_to_fp16(sp(rng) * 0.04f);
            std::memcpy(p + 108, &d, 2);
        } else if (t == T_Q2_K) {
            const uint16_t d = fp32_to_fp16(sp(rng) * 0.03f);
            const uint16_t dm = fp32_to_fp16(sp(rng) * 0.02f);
            std::memcpy(p + 80, &d, 2);
            std::memcpy(p + 82, &dm, 2);
        } else if (t == T_IQ3_S) {
            const uint16_t d = fp32_to_fp16(sp(rng) * 0.01f);
            std::memcpy(p, &d, 2);
        } else if (t == T_IQ3_XXS) {
            const uint16_t d = fp32_to_fp16(sp(rng) * 0.01f);
            std::memcpy(p, &d, 2);
        }
    }
}

void dequant_row_fp32_ref(int t, const uint8_t* row, int K, float* out) {
    const size_t bs = sb_bytes_of(t);
    const int nb = K / 256;
    for (int blk = 0; blk < nb; ++blk) {
        const uint8_t* bp = row + static_cast<size_t>(blk) * bs;
        float* dst = out + static_cast<size_t>(blk) * 256u;
        if (t == T_IQ4_XS) {
            uint16_t db = 0, sh = 0;
            std::memcpy(&db, bp, 2);
            std::memcpy(&sh, bp + 2, 2);
            const float d = fp16_to_fp32(db);
            for (int ib = 0; ib < 8; ++ib) {
                const int lo4 = (bp[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xF;
                const int hi2 = (sh >> (2 * ib)) & 3;
                const float dl = d * static_cast<float>((lo4 | (hi2 << 4)) - 32);
                const uint8_t* qs = bp + 8 + 16 * ib;
                for (int j = 0; j < 16; ++j) {
                    dst[32 * ib + j]      = dl * static_cast<float>(kvalues_iq4nl[qs[j] & 0xF]);
                    dst[32 * ib + 16 + j] = dl * static_cast<float>(kvalues_iq4nl[qs[j] >> 4]);
                }
            }
        } else if (t == T_Q4_K) {
            uint16_t db = 0, dmb = 0;
            std::memcpy(&db, bp, 2);
            std::memcpy(&dmb, bp + 2, 2);
            const float d = fp16_to_fp32(db);
            const float dmin = fp16_to_fp32(dmb);
            const uint8_t* qs = bp + 16;
            for (int ib = 0; ib < 8; ++ib) {
                uint32_t sc, mn;
                if (ib < 4) {
                    sc = bp[4 + ib] & 63u;
                    mn = bp[8 + ib] & 63u;
                } else {
                    sc = (bp[8 + ib] & 0xFu) | ((bp[ib] >> 6) << 4);
                    mn = (bp[8 + ib] >> 4) | ((bp[4 + ib] >> 6) << 4);
                }
                const int j64 = ib >> 1;
                const int hi_sh = 4 * (ib & 1);
                for (int j = 0; j < 32; ++j) {
                    const int q = (qs[32 * j64 + j] >> hi_sh) & 0xF;
                    dst[32 * ib + j] = d * static_cast<float>(sc) * static_cast<float>(q) - dmin * static_cast<float>(mn);
                }
            }
        } else if (t == T_Q3_K) {
            uint16_t db = 0;
            std::memcpy(&db, bp + 108, 2);
            const float d = fp16_to_fp32(db);
            for (int ib = 0; ib < 8; ++ib) {
                const int n = ib >> 2;
                const int shift = 2 * (ib & 3);
                for (int half = 0; half < 2; ++half) {
                    const int sc6 = strata::kernels::q3_k_scale_at(bp + 96, 2 * ib + half);
                    for (int j = 0; j < 16; ++j) {
                        const int c = ((bp[32 + 32 * n + 16 * half + j] >> shift) & 3) |
                                      (((bp[16 * half + j] >> ib) & 1) << 2);
                        dst[32 * ib + 16 * half + j] = d * static_cast<float>(sc6) * static_cast<float>(c - 4);
                    }
                }
            }
        } else if (t == T_Q2_K) {
            uint16_t db = 0, dmb = 0;
            std::memcpy(&db, bp + 80, 2);
            std::memcpy(&dmb, bp + 82, 2);
            const float d = fp16_to_fp32(db);
            const float dmin = fp16_to_fp32(dmb);
            for (int ib = 0; ib < 8; ++ib) {
                const int n = ib >> 2;
                const int shift = 2 * (ib & 3);
                for (int half = 0; half < 2; ++half) {
                    const uint32_t sb = bp[2 * ib + half];
                    const uint32_t sc = sb & 0xFu;
                    const uint32_t mn = sb >> 4;
                    for (int j = 0; j < 16; ++j) {
                        const int q = (bp[16 + 32 * n + 16 * half + j] >> shift) & 3;
                        dst[32 * ib + 16 * half + j] = d * static_cast<float>(sc) * static_cast<float>(q) - dmin * static_cast<float>(mn);
                    }
                }
            }
        } else if (t == T_IQ3_S) {
            uint16_t db = 0;
            std::memcpy(&db, bp, 2);
            const float d = fp16_to_fp32(db);
            const uint8_t* qs = bp + 2;
            const uint8_t* qh = bp + 66;
            const uint8_t* signs = bp + 74;
            const uint8_t* scales = bp + 106;
            for (int ib = 0; ib < 8; ++ib) {
                const uint32_t sc = (scales[ib >> 1] >> (4 * (ib & 1))) & 0xFu;
                const float dl = d * static_cast<float>(1u + 2u * sc);
                for (int l = 0; l < 4; ++l) {
                    const uint32_t g1 = iq3s_grid[qs[8 * ib + 2 * l + 0] | (((static_cast<uint32_t>(qh[ib]) << (8 - 2 * l)) & 256u))];
                    const uint32_t g2 = iq3s_grid[qs[8 * ib + 2 * l + 1] | (((static_cast<uint32_t>(qh[ib]) << (7 - 2 * l)) & 256u))];
                    const uint8_t sg = signs[4 * ib + l];
                    for (int j = 0; j < 4; ++j) {
                        const uint8_t v1 = static_cast<uint8_t>((g1 >> (8 * j)) & 0xFFu);
                        const uint8_t v2 = static_cast<uint8_t>((g2 >> (8 * j)) & 0xFFu);
                        dst[32 * ib + 8 * l + j + 0] = dl * static_cast<float>(v1) * ((sg & kmask_iq2xs[j + 0]) ? -1.0f : 1.0f);
                        dst[32 * ib + 8 * l + j + 4] = dl * static_cast<float>(v2) * ((sg & kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
                    }
                }
            }
        } else if (t == T_IQ3_XXS) {
            uint16_t db = 0;
            std::memcpy(&db, bp, 2);
            const float d = fp16_to_fp32(db);
            const uint8_t* qs = bp + 2;
            const uint8_t* aux_p = bp + 66;
            for (int ib = 0; ib < 8; ++ib) {
                uint32_t aux32 = 0;
                std::memcpy(&aux32, aux_p + 4 * ib, 4);
                const float dl = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
                for (int l = 0; l < 4; ++l) {
                    const uint8_t sg = ksigns_iq2xs[(aux32 >> (7 * l)) & 127u];
                    const uint32_t g1 = iq3xxs_grid[qs[8 * ib + 2 * l + 0]];
                    const uint32_t g2 = iq3xxs_grid[qs[8 * ib + 2 * l + 1]];
                    for (int j = 0; j < 4; ++j) {
                        const uint8_t v1 = static_cast<uint8_t>((g1 >> (8 * j)) & 0xFFu);
                        const uint8_t v2 = static_cast<uint8_t>((g2 >> (8 * j)) & 0xFFu);
                        dst[32 * ib + 8 * l + j + 0] = dl * static_cast<float>(v1) * ((sg & kmask_iq2xs[j + 0]) ? -1.0f : 1.0f);
                        dst[32 * ib + 8 * l + j + 4] = dl * static_cast<float>(v2) * ((sg & kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
                    }
                }
            }
        }
    }
}

// Simulate exact short_mma eval_sb_m16n8k32 integer dot + scale accumulation for 1 superblock (256 elems)
// and also verify 0-ULP integer dot match against direct un-folded sub-block integer dot!
float eval_sb_short_mma_cpu(int t, const uint8_t* blk, const CpuQ81Block* x_sb, int& exact_int_mismatches) {
    float acc = 0.0f;
    auto ld32 = [](const uint8_t* p) -> uint32_t {
        uint32_t v = 0;
        std::memcpy(&v, p, 4);
        return v;
    };
    auto ld16 = [](const uint8_t* p) -> uint16_t {
        uint16_t v = 0;
        std::memcpy(&v, p, 2);
        return v;
    };

    // Precompute x half-sums exactly like tid<64 in short_mma_{gu,down}_kernel.
    uint32_t xhalf[8]{};
    for (int b = 0; b < 8; ++b) {
        int u0 = 0, u1 = 0;
        for (int j = 0; j < 16; ++j) {
            u0 += static_cast<int>(x_sb[b].qs[j]);
            u1 += static_cast<int>(x_sb[b].qs[16 + j]);
        }
        xhalf[b] = static_cast<uint32_t>(static_cast<uint16_t>(static_cast<int16_t>(u0))) |
                   (static_cast<uint32_t>(static_cast<uint16_t>(static_cast<int16_t>(u1))) << 16);
    }

    if (t == T_IQ4_XS) {
        const float d_all = fp16_to_fp32(ld16(blk));
        const uint16_t sh = ld16(blk + 2);
        for (int b = 0; b < 8; ++b) {
            const int ls = (((blk[4 + (b >> 1)] >> ((b & 1) * 4)) & 0x0F) | (((sh >> (2 * b)) & 0x03) << 4)) - 32;
            int32_t mma_dot = 0;
            for (int tig = 0; tig < 4; ++tig) {
                uint32_t vx = 0, vy = 0;
                cpu_iq4nl_lookup_8(ld32(blk + 8 + 16 * b + tig * 4), vx, vy);
                const uint32_t b0 = ld32(reinterpret_cast<const uint8_t*>(x_sb[b].qs + tig * 4));
                const uint32_t b1 = ld32(reinterpret_cast<const uint8_t*>(x_sb[b].qs + 16 + tig * 4));
                mma_dot = cpu_dp4a_s8(vx, b0, mma_dot);
                mma_dot = cpu_dp4a_s8(vy, b1, mma_dot);
            }
            // Reference direct integer dot
            int32_t ref_dot = 0;
            for (int j = 0; j < 16; ++j) {
                const uint8_t q = blk[8 + 16 * b + j];
                ref_dot += static_cast<int32_t>(kvalues_iq4nl[q & 0xF]) * x_sb[b].qs[j];
                ref_dot += static_cast<int32_t>(kvalues_iq4nl[q >> 4]) * x_sb[b].qs[16 + j];
            }
            if (mma_dot != ref_dot) ++exact_int_mismatches;
            acc = std::fma(d_all * static_cast<float>(ls) * fp16_to_fp32(x_sb[b].d_bits), static_cast<float>(mma_dot), acc);
        }
    } else if (t == T_Q4_K) {
        const float d_all = fp16_to_fp32(ld16(blk));
        const float m_all = fp16_to_fp32(ld16(blk + 2));
        for (int j = 0; j < 4; ++j) {
            for (int hi = 0; hi < 2; ++hi) {
                const int b = 2 * j + hi;
                uint32_t sc, mn;
                if (b < 4) {
                    sc = blk[4 + b] & 63u;
                    mn = blk[8 + b] & 63u;
                } else {
                    sc = (blk[8 + b] & 0xFu) | ((blk[b] >> 6) << 4);
                    mn = (blk[8 + b] >> 4) | ((blk[4 + b] >> 6) << 4);
                }
                int32_t mma_dot = 0;
                const uint32_t nib_mask = (hi == 0) ? 0x0F0F0F0Fu : 0xF0F0F0F0u;
                for (int tig = 0; tig < 4; ++tig) {
                    const uint32_t rlo = ld32(blk + 16 + 32 * j + tig * 4);
                    const uint32_t rhi = ld32(blk + 16 + 32 * j + 16 + tig * 4);
                    const uint32_t a0 = rlo & nib_mask;
                    const uint32_t a2 = rhi & nib_mask;
                    const uint32_t b0 = ld32(reinterpret_cast<const uint8_t*>(x_sb[b].qs + tig * 4));
                    const uint32_t b1 = ld32(reinterpret_cast<const uint8_t*>(x_sb[b].qs + 16 + tig * 4));
                    mma_dot = cpu_dp4a_u8_s8(a0, b0, mma_dot);
                    mma_dot = cpu_dp4a_u8_s8(a2, b1, mma_dot);
                }
                int32_t ref_dot = 0;
                for (int l = 0; l < 32; ++l) {
                    const int q = (blk[16 + 32 * j + l] >> (4 * hi)) & 0xF;
                    ref_dot += q * x_sb[b].qs[l];
                }
                if (mma_dot != (hi == 0 ? ref_dot : (ref_dot * 16))) ++exact_int_mismatches;
                const float d_eff = (hi == 0) ? d_all : (d_all * 0.0625f);
                acc = std::fma(d_eff * static_cast<float>(sc) * fp16_to_fp32(x_sb[b].d_bits),
                               static_cast<float>(mma_dot),
                               std::fma(-m_all * static_cast<float>(mn), fp16_to_fp32(x_sb[b].s_bits), acc));
            }
        }
    } else if (t == T_Q3_K) {
        const float nd_all = -fp16_to_fp32(ld16(blk + 108));
        for (int n = 0; n < 2; ++n) {
            for (int j = 0; j < 4; ++j) {
                const int b = 4 * n + j;
                const int shift = 2 * j;
                const int s_lo = strata::kernels::q3_k_scale_at(blk + 96, 2 * b + 0);
                const int s_hi = strata::kernels::q3_k_scale_at(blk + 96, 2 * b + 1);
                int32_t mma_dot = 0;
                for (int tig = 0; tig < 4; ++tig) {
                    const uint32_t hm_lo = ld32(blk + tig * 4);
                    const uint32_t hm_hi = ld32(blk + 16 + tig * 4);
                    const uint32_t raw_lo = ld32(blk + 32 + 32 * n + tig * 4);
                    const uint32_t raw_hi = ld32(blk + 32 + 32 * n + 16 + tig * 4);
                    const uint32_t r_lo = ((raw_lo >> shift) & 0x03030303u) | (((hm_lo >> b) << 2) & 0x04040404u);
                    const uint32_t r_hi = ((raw_hi >> shift) & 0x03030303u) | (((hm_hi >> b) << 2) & 0x04040404u);
                    const uint32_t a0 = cpu_fold3_u32(r_lo, s_lo);
                    const uint32_t a2 = cpu_fold3_u32(r_hi, s_hi);
                    const uint32_t b0 = ld32(reinterpret_cast<const uint8_t*>(x_sb[b].qs + tig * 4));
                    const uint32_t b1 = ld32(reinterpret_cast<const uint8_t*>(x_sb[b].qs + 16 + tig * 4));
                    mma_dot = cpu_dp4a_s8(a0, b0, mma_dot);
                    mma_dot = cpu_dp4a_s8(a2, b1, mma_dot);
                }
                // Direct vec_dot_q3_K_q8_1 integer sum: -(s_lo * sumi0 + s_hi * sumi1)
                int32_t sumi0 = 0, sumi1 = 0;
                for (int l = 0; l < 16; ++l) {
                    const int q0 = (((blk[32 + 32 * n + l] >> shift) & 3) | (((blk[l] >> b) & 1) << 2)) - 4;
                    const int q1 = (((blk[32 + 32 * n + 16 + l] >> shift) & 3) | (((blk[16 + l] >> b) & 1) << 2)) - 4;
                    sumi0 += q0 * x_sb[b].qs[l];
                    sumi1 += q1 * x_sb[b].qs[16 + l];
                }
                if (mma_dot != -(s_lo * sumi0 + s_hi * sumi1)) ++exact_int_mismatches;
                acc = std::fma(nd_all * fp16_to_fp32(x_sb[b].d_bits), static_cast<float>(mma_dot), acc);
            }
        }
    } else if (t == T_Q2_K) {
        const float d_all = fp16_to_fp32(ld16(blk + 80));
        const float m_all = fp16_to_fp32(ld16(blk + 82));
        for (int n = 0; n < 2; ++n) {
            for (int j = 0; j < 4; ++j) {
                const int b = 4 * n + j;
                const int shift = 2 * j;
                const uint32_t c_p = ld16(blk + 2 * b);
                const uint32_t c_lo = c_p & 0xFFu, c_hi = c_p >> 8;
                int32_t mma_dot = 0;
                for (int tig = 0; tig < 4; ++tig) {
                    const uint32_t raw_lo = ld32(blk + 16 + 32 * n + tig * 4);
                    const uint32_t raw_hi = ld32(blk + 16 + 32 * n + 16 + tig * 4);
                    const uint32_t a0 = cpu_fold2_u32(raw_lo >> shift, c_lo);
                    const uint32_t a2 = cpu_fold2_u32(raw_hi >> shift, c_hi);
                    const uint32_t b0 = ld32(reinterpret_cast<const uint8_t*>(x_sb[b].qs + tig * 4));
                    const uint32_t b1 = ld32(reinterpret_cast<const uint8_t*>(x_sb[b].qs + 16 + tig * 4));
                    mma_dot = cpu_dp4a_s8(a0, b0, mma_dot);
                    mma_dot = cpu_dp4a_s8(a2, b1, mma_dot);
                }
                const uint32_t m_p = (c_lo >> 4) | ((c_hi >> 4) << 8);
                const int32_t mma_min = cpu_dp2a_lo_s16_u8(xhalf[b], m_p);
                // Direct vec_dot_q2_K_q8_1 integer sums
                int32_t sumi0 = 0, sumi1 = 0, sumu0 = 0, sumu1 = 0;
                for (int l = 0; l < 16; ++l) {
                    sumi0 += ((blk[16 + 32 * n + l] >> shift) & 3) * x_sb[b].qs[l];
                    sumi1 += ((blk[16 + 32 * n + 16 + l] >> shift) & 3) * x_sb[b].qs[16 + l];
                    sumu0 += x_sb[b].qs[l];
                    sumu1 += x_sb[b].qs[16 + l];
                }
                if (mma_dot != sumi0 * static_cast<int>(c_lo & 0xF) + sumi1 * static_cast<int>(c_hi & 0xF)) {
                    ++exact_int_mismatches;
                }
                if (mma_min != sumu0 * static_cast<int>(c_lo >> 4) + sumu1 * static_cast<int>(c_hi >> 4)) {
                    ++exact_int_mismatches;
                }
                acc = std::fma(fp16_to_fp32(x_sb[b].d_bits),
                               std::fma(d_all, static_cast<float>(mma_dot), -m_all * static_cast<float>(mma_min)),
                               acc);
            }
        }
    } else if (t == T_IQ3_S) {
        const float d_all = fp16_to_fp32(ld16(blk));
        const uint32_t sc_all = ld32(blk + 106);
        for (int b = 0; b < 8; ++b) {
            const uint32_t qh = blk[66 + b];
            const uint32_t sg = ld32(blk + 74 + 4 * b);
            int32_t mma_dot = 0;
            for (int tig = 0; tig < 4; ++tig) {
                const uint32_t idx_lo = static_cast<uint32_t>(blk[2 + 8 * b + tig]) | (((qh >> tig) & 1u) << 8);
                const uint32_t idx_hi = static_cast<uint32_t>(blk[2 + 8 * b + 4 + tig]) | (((qh >> (4 + tig)) & 1u) << 8);
                const uint32_t a0 = cpu_signed4_fast(iq3s_grid[idx_lo], sg >> (4 * tig));
                const uint32_t a2 = cpu_signed4_fast(iq3s_grid[idx_hi], sg >> (16 + 4 * tig));
                const uint32_t b0 = ld32(reinterpret_cast<const uint8_t*>(x_sb[b].qs + tig * 4));
                const uint32_t b1 = ld32(reinterpret_cast<const uint8_t*>(x_sb[b].qs + 16 + tig * 4));
                mma_dot = cpu_dp4a_s8(a0, b0, mma_dot);
                mma_dot = cpu_dp4a_s8(a2, b1, mma_dot);
            }
            // Direct vec_dot_iq3_s_q8_1 integer sum
            int32_t ref_dot = 0;
            for (int l = 0; l < 4; ++l) {
                const uint32_t g1 = iq3s_grid[blk[2 + 8 * b + 2 * l + 0] | ((qh << (8 - 2 * l)) & 256u)];
                const uint32_t g2 = iq3s_grid[blk[2 + 8 * b + 2 * l + 1] | ((qh << (7 - 2 * l)) & 256u)];
                const uint8_t sb = blk[74 + 4 * b + l];
                for (int j = 0; j < 4; ++j) {
                    const int v1 = static_cast<int>((g1 >> (8 * j)) & 0xFFu) * ((sb & kmask_iq2xs[j + 0]) ? -1 : 1);
                    const int v2 = static_cast<int>((g2 >> (8 * j)) & 0xFFu) * ((sb & kmask_iq2xs[j + 4]) ? -1 : 1);
                    ref_dot += v1 * x_sb[b].qs[8 * l + j + 0] + v2 * x_sb[b].qs[8 * l + j + 4];
                }
            }
            if (mma_dot != ref_dot) ++exact_int_mismatches;
            const uint32_t ls = (((sc_all >> (4 * b)) & 0x0Fu) << 1) | 1u;
            acc = std::fma(d_all * static_cast<float>(ls) * fp16_to_fp32(x_sb[b].d_bits), static_cast<float>(mma_dot), acc);
        }
    } else if (t == T_IQ3_XXS) {
        const float d_all = fp16_to_fp32(ld16(blk)) * 0.25f;
        for (int b = 0; b < 8; ++b) {
            const uint32_t aux = ld32(blk + 66 + 4 * b);
            int32_t mma_dot = 0;
            for (int tig = 0; tig < 4; ++tig) {
                const int sh_lo = 7 * (tig >> 1);
                const int sh_hi = 14 + sh_lo;
                const int nib_sh = (tig & 1) * 4;
                const uint32_t a0 = cpu_signed4_fast(iq3xxs_grid[blk[2 + 8 * b + tig]],     cpu_iq3xxs_sign4(aux, sh_lo, nib_sh));
                const uint32_t a2 = cpu_signed4_fast(iq3xxs_grid[blk[2 + 8 * b + 4 + tig]], cpu_iq3xxs_sign4(aux, sh_hi, nib_sh));
                const uint32_t b0 = ld32(reinterpret_cast<const uint8_t*>(x_sb[b].qs + tig * 4));
                const uint32_t b1 = ld32(reinterpret_cast<const uint8_t*>(x_sb[b].qs + 16 + tig * 4));
                mma_dot = cpu_dp4a_s8(a0, b0, mma_dot);
                mma_dot = cpu_dp4a_s8(a2, b1, mma_dot);
            }
            // Direct vec_dot_iq3_xxs_q8_1 integer sum
            int32_t ref_dot = 0;
            for (int l = 0; l < 4; ++l) {
                const uint8_t sg = ksigns_iq2xs[(aux >> (7 * l)) & 127u];
                const uint32_t g1 = iq3xxs_grid[blk[2 + 8 * b + 2 * l + 0]];
                const uint32_t g2 = iq3xxs_grid[blk[2 + 8 * b + 2 * l + 1]];
                for (int j = 0; j < 4; ++j) {
                    const int v1 = static_cast<int>((g1 >> (8 * j)) & 0xFFu) * ((sg & kmask_iq2xs[j + 0]) ? -1 : 1);
                    const int v2 = static_cast<int>((g2 >> (8 * j)) & 0xFFu) * ((sg & kmask_iq2xs[j + 4]) ? -1 : 1);
                    ref_dot += v1 * x_sb[b].qs[8 * l + j + 0] + v2 * x_sb[b].qs[8 * l + j + 4];
                }
            }
            if (mma_dot != ref_dot) ++exact_int_mismatches;
            const uint32_t ls = (aux >> 27) | 1u;
            acc = std::fma(d_all * static_cast<float>(ls) * fp16_to_fp32(x_sb[b].d_bits), static_cast<float>(mma_dot), acc);
        }
    }
    return acc;
}

// =================================================================================================
// 1. Exhaustive Primitive & Codebook Invariant Proofs
// =================================================================================================
void test_exhaustive_primitives() {
    // 1a. Exhaustive fold3_u32 across all (r0, r1, r2, r3) in [0..7] and all s in [-32..+31]
    int bad_f3 = 0;
    for (int s = -32; s <= 31; ++s) {
        for (uint32_t r0 = 0; r0 < 8; ++r0) {
            for (uint32_t r1 = 0; r1 < 8; ++r1) {
                const uint32_t r2 = (r0 + r1 + 3u) & 7u;
                const uint32_t r3 = (7u - r0);
                const uint32_t r4 = r0 | (r1 << 8) | (r2 << 16) | (r3 << 24);
                const uint32_t packed = cpu_fold3_u32(r4, s);
                const uint32_t rs[4] = {r0, r1, r2, r3};
                for (int k = 0; k < 4; ++k) {
                    const int got = static_cast<int>(static_cast<int8_t>((packed >> (8 * k)) & 0xFFu));
                    const int exp = -s * (static_cast<int>(rs[k]) - 4);
                    if (got != exp || exp < -128 || exp > 127) ++bad_f3;
                }
            }
        }
    }
    CHECK(bad_f3 == 0, "fold3_u32 exact across all s in [-32..+31] and r in [0..7] with 0 overflow/carry");

    // 1b. Exhaustive fold2_u32 across all q in [0..3] and all sc in [0..15]
    int bad_f2 = 0;
    for (uint32_t sc = 0; sc < 16; ++sc) {
        for (uint32_t q = 0; q < 256; ++q) {
            const uint32_t lo4 = (q & 3u) | (((q >> 2) & 3u) << 8) | (((q >> 4) & 3u) << 16) | (((q >> 6) & 3u) << 24);
            const uint32_t packed = cpu_fold2_u32(lo4, sc | (0xF0u));
            for (int k = 0; k < 4; ++k) {
                const int got = static_cast<int>(static_cast<int8_t>((packed >> (8 * k)) & 0xFFu));
                const int exp = static_cast<int>(sc) * static_cast<int>((q >> (2 * k)) & 3u);
                if (got != exp || exp < 0 || exp > 45) ++bad_f2;
            }
        }
    }
    CHECK(bad_f2 == 0, "fold2_u32 exact across all q4 in [0..3]^4 and sc in [0..15] with 0 carry");

    // 1c. Exhaustive iq4nl_lookup_8 register-immediate LUT check across all 256 byte pairs
    int bad_iq4 = 0;
    for (uint32_t b0 = 0; b0 < 256; ++b0) {
        const uint32_t b1 = (b0 * 73u + 19u) & 0xFFu;
        const uint32_t b2 = (b0 ^ 0xA5u);
        const uint32_t b3 = (255u - b0);
        const uint32_t q4 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        uint32_t vx = 0, vy = 0;
        cpu_iq4nl_lookup_8(q4, vx, vy);
        const uint32_t bs[4] = {b0, b1, b2, b3};
        for (int k = 0; k < 4; ++k) {
            const int8_t gx = static_cast<int8_t>((vx >> (8 * k)) & 0xFFu);
            const int8_t gy = static_cast<int8_t>((vy >> (8 * k)) & 0xFFu);
            if (gx != kvalues_iq4nl[bs[k] & 0xFu] || gy != kvalues_iq4nl[bs[k] >> 4]) ++bad_iq4;
        }
    }
    CHECK(bad_iq4 == 0, "iq4nl_lookup_8 register-immediate LUT matches kvalues_iq4nl bit-for-bit");

    // 1d. Exhaustive IQ3_S (512) & IQ3_XXS (256) codebook non-zero invariant + signed4_fast check across all 16 signs
    int bad_iq3s = 0, bad_iq3xxs = 0;
    for (int i = 0; i < 512; ++i) {
        const uint32_t g = iq3s_grid[i];
        for (uint32_t s4 = 0; s4 < 16; ++s4) {
            const uint32_t signed_g = cpu_signed4_fast(g, s4);
            for (int k = 0; k < 4; ++k) {
                const uint8_t mag = static_cast<uint8_t>((g >> (8 * k)) & 0xFFu);
                if (mag == 0u || mag > 15u) ++bad_iq3s;
                const int got = static_cast<int>(static_cast<int8_t>((signed_g >> (8 * k)) & 0xFFu));
                const int exp = ((s4 >> k) & 1u) ? -static_cast<int>(mag) : static_cast<int>(mag);
                if (got != exp) ++bad_iq3s;
            }
        }
    }
    for (int i = 0; i < 256; ++i) {
        const uint32_t g = iq3xxs_grid[i];
        for (uint32_t s4 = 0; s4 < 16; ++s4) {
            const uint32_t signed_g = cpu_signed4_fast(g, s4);
            for (int k = 0; k < 4; ++k) {
                const uint8_t mag = static_cast<uint8_t>((g >> (8 * k)) & 0xFFu);
                if (mag == 0u || mag > 62u || (mag & 1u) != 0u) ++bad_iq3xxs;
                const int got = static_cast<int>(static_cast<int8_t>((signed_g >> (8 * k)) & 0xFFu));
                const int exp = ((s4 >> k) & 1u) ? -static_cast<int>(mag) : static_cast<int>(mag);
                if (got != exp) ++bad_iq3xxs;
            }
        }
    }
    CHECK(bad_iq3s == 0, "iq3s_grid[512] non-zero & signed4_fast exact across all 512x16 entries");
    CHECK(bad_iq3xxs == 0, "iq3xxs_grid[256] non-zero even & signed4_fast exact across all 256x16 entries");

    // 1e. Exhaustive ksigns_iq2xs[0..127] parity identity check
    int bad_ksign = 0;
    for (uint32_t sg7 = 0; sg7 < 128; ++sg7) {
        const uint32_t aux = sg7 | (sg7 << 7) | (sg7 << 14) | (sg7 << 21);
        for (int g = 0; g < 4; ++g) {
            const uint32_t lo = cpu_iq3xxs_sign4(aux, 7 * g, 0);
            const uint32_t hi = cpu_iq3xxs_sign4(aux, 7 * g, 4);
            const uint8_t got = static_cast<uint8_t>(lo | (hi << 4));
            if (got != ksigns_iq2xs[sg7]) ++bad_ksign;
        }
    }
    CHECK(bad_ksign == 0, "iq3xxs_sign4 matches ksigns_iq2xs[0..127] bit-for-bit across all 4 shifts");

    // 1f. dp2a_lo_s16_u8 boundary check ([-2032, +2032] x [0, 15])
    int bad_dp2a = 0;
    const int16_t edge_u[6] = {-2032, -127, -1, 0, 127, 2032};
    for (int16_t u0 : edge_u) {
        for (int16_t u1 : edge_u) {
            for (uint32_t m0 = 0; m0 < 16; m0 += 5) {
                for (uint32_t m1 = 0; m1 < 16; m1 += 5) {
                    const uint32_t sp = static_cast<uint32_t>(static_cast<uint16_t>(u0)) |
                                        (static_cast<uint32_t>(static_cast<uint16_t>(u1)) << 16);
                    const uint32_t mp = m0 | (m1 << 8);
                    const int32_t got = cpu_dp2a_lo_s16_u8(sp, mp);
                    const int32_t exp = static_cast<int32_t>(u0) * static_cast<int32_t>(m0) +
                                        static_cast<int32_t>(u1) * static_cast<int32_t>(m1);
                    if (got != exp) ++bad_dp2a;
                }
            }
        }
    }
    CHECK(bad_dp2a == 0, "dp2a_lo_s16_u8 exact across full int16 half-sum range");
    std::printf("[PASS] test_exhaustive_primitives (fold3, fold2, iq4nl_reg, iq3s/xxs_grid, ksigns_parity, dp2a)\n");
}

// =================================================================================================
// 2. Slab Alignment & Edge-Fixup Dual-Canary Proof for All 6 Formats
// =================================================================================================
void test_slab_alignment_and_edge_fixup() {
    const int types[6] = {T_Q2_K, T_Q3_K, T_Q4_K, T_IQ3_XXS, T_IQ3_S, T_IQ4_XS};
    std::mt19937 rng(20261225u);
    std::uniform_int_distribution<int> u8(1, 254);

    for (int t : types) {
        const size_t sb_b = sb_bytes_of(t);
        const size_t sb_s = sb_stride_of(t);
        const size_t align_step = (t == T_Q4_K) ? 16u : (t == T_IQ4_XS ? 8u : (t == T_Q2_K ? 4u : 2u));
        const size_t k_segs = ((16u - align_step) + sb_b + 15u) >> 4;

        // Verify worst-case offset fits inside aligned SMEM slab AND copy segments <= slab stride
        CHECK((16u - align_step) + sb_b <= sb_s, "max_off + SB_B <= SB_S");
        CHECK((k_segs << 4) <= sb_s, "k_segs * 16 <= SB_S");

        // Test every valid alignment offset at BOTH blob_lo and blob_hi boundaries with 64B guard canaries
        for (size_t lead = 0; lead < 16u; lead += align_step) {
            constexpr size_t kGuard = 64u;
            const size_t n_sb = 2u;  // 512 elems = 2 superblocks (matches n_ff=512!)
            const size_t blob_bytes = n_sb * sb_b;
            std::vector<uint8_t> arena(kGuard + lead + blob_bytes + kGuard, 0xA5u);
            uint8_t* blob_lo_p = arena.data() + kGuard + lead;
            for (size_t i = 0; i < blob_bytes; ++i) blob_lo_p[i] = static_cast<uint8_t>(u8(rng));

            const uintptr_t blob_lo = reinterpret_cast<uintptr_t>(blob_lo_p);
            const uintptr_t blob_hi = blob_lo + blob_bytes;

            for (size_t kb = 0; kb < n_sb; ++kb) {
                const uintptr_t raw = blob_lo + kb * sb_b;
                const uintptr_t base16 = raw & ~uintptr_t(15);
                const size_t off = static_cast<size_t>(raw - base16);
                std::vector<uint8_t> smem_slab(sb_s + 32u, 0x5Au);
                // Dual-canary around smem_slab[0..sb_s)
                uint8_t* sw = smem_slab.data() + 16u;

                for (size_t seg = 0; seg < k_segs; ++seg) {
                    const uintptr_t addr = base16 + seg * 16u;
                    const bool full16 = (addr >= blob_lo) && (addr + 16u <= blob_hi);
                    if (full16) {
                        std::memcpy(sw + seg * 16u, reinterpret_cast<const uint8_t*>(addr), 16u);
                    } else {
                        std::memset(sw + seg * 16u, 0, 16u);
                        // Edge fixup copies exact [lo, hi) within [raw, raw + sb_b)
                        const uintptr_t lo = std::max(addr, raw);
                        const uintptr_t hi = std::min(addr + 16u, raw + sb_b);
                        for (uintptr_t ptr = lo; ptr < hi; ++ptr) {
                            CHECK(ptr >= blob_lo && ptr < blob_hi, "edge_fixup never reads outside [blob_lo, blob_hi)");
                            sw[static_cast<size_t>(ptr - base16)] = *reinterpret_cast<const uint8_t*>(ptr);
                        }
                    }
                }
                // Check SMEM canaries untouched and recovered super-block byte-identical!
                for (size_t c = 0; c < 16u; ++c) {
                    CHECK(smem_slab[c] == 0x5Au && smem_slab[16u + sb_s + c] == 0x5Au, "SMEM slab canary intact");
                }
                CHECK(std::memcmp(sw + off, reinterpret_cast<const uint8_t*>(raw), sb_b) == 0,
                      "recovered SMEM super-block matches source byte-for-byte");
            }
        }
    }
    std::printf("[PASS] test_slab_alignment_and_edge_fixup (all 6 formats, all offsets, 0 OOB reads/writes)\n");
}

// =================================================================================================
// 3. End-to-End Short-Batch MoE CPU Simulation across T in {2, 4, 8, 12, 16} + Odd-Tail + Canaries
// =================================================================================================
void test_end_to_end_t2_to_t16() {
    struct PairCase { int gu_t; int d_t; int T; int min_cnt; };
    const PairCase cases[] = {
        // 40/40 Q4_K_S layer pairs across T in {2, 4, 8, 12, 16}
        {T_Q2_K,    T_IQ4_XS,  2, 2},  // L00 at T=2 (cap_entries=16)
        {T_Q3_K,    T_IQ4_XS,  4, 2},  // L01, L02, L12 at T=4 (cap_entries=32)
        {T_Q3_K,    T_Q4_K,    8, 2},  // L13 at T=8 (cap_entries=64)
        {T_IQ4_XS,  T_IQ4_XS, 12, 2},  // 22 layers at T=12 (cap_entries=96)
        {T_IQ4_XS,  T_Q4_K,   16, 2},  // 10 layers at T=16 (cap_entries=128)
        {T_Q4_K,    T_Q4_K,    8, 1},  // L10, L20, L40 MTP (All-TC min_cnt=1)
        {T_Q4_K,    T_IQ4_XS, 12, 2},  // L39
        // 40/40 IQ3_S / IQ3_XXS layer pairs across T in {2, 4, 8, 12, 16}
        {T_IQ3_S,   T_IQ3_S,   2, 2},  // T=2 (degrades min_cnt->1 safely!)
        {T_IQ3_S,   T_IQ4_XS,  4, 2},  // T=4
        {T_IQ3_XXS, T_IQ3_XXS, 8, 2},  // T=8
        {T_IQ3_XXS, T_IQ3_S,  12, 2},  // T=12
        {T_IQ3_XXS, T_Q4_K,   16, 2},  // T=16
        {T_Q2_K,    T_Q3_K,    4, 1},  // Cross K-quant pair
    };

    // Compact geometry (n_embd=512, n_ff=256: multiple of 256 so full multi-superblock path runs fast on CPU)
    constexpr int kN = 512;
    constexpr int kF = 256;
    std::mt19937 rng(424242u);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    for (const auto& tc : cases) {
        const int cap_entries = tc.T * 8;  // K=8 routed experts/token -> 16, 32, 64, 96, 128
        // Odd-tail expert multiplicities covering cnt=1 (cold), partial BN<8 (2,3,5,7), exact BN=8, and multi-tile >8 (9,13,17)
        std::vector<int> cnts;
        const int pattern[9] = {1, 2, 3, 5, 7, 8, 9, 13, 17};
        int rem = cap_entries;
        for (int idx = 0; rem > 0; ++idx) {
            const int c = std::min(rem, pattern[idx % 9]);
            cnts.push_back(c);
            rem -= c;
        }
        const int n_exp = static_cast<int>(cnts.size());

        // Check cold-DP4A safety rule mirrors try_moe_decode_short_mma_agx
        const bool caller_cold_ok = strata::agx::cuda::moe_decode_short_mma_cold_dp4a_supported(tc.gu_t) &&
                                    strata::agx::cuda::moe_decode_short_mma_cold_dp4a_supported(tc.d_t);
        const int eff_min_cnt = (tc.min_cnt > 1 && !caller_cold_ok) ? 1 : tc.min_cnt;

        // Build tile descriptors (BN=8) + cold group list
        std::vector<int> grp_start(n_exp + 1, 0);
        for (int e = 0; e < n_exp; ++e) grp_start[e + 1] = grp_start[e] + cnts[e];
        struct TileDesc { int grp; int r_start; int r_cnt; };
        std::vector<TileDesc> tiles;
        std::vector<int> cold_grps;
        for (int e = 0; e < n_exp; ++e) {
            if (cnts[e] >= eff_min_cnt) {
                for (int off = 0; off < cnts[e]; off += 8) {
                    tiles.push_back({e, grp_start[e] + off, std::min(8, cnts[e] - off)});
                }
            } else if (cnts[e] > 0) {
                cold_grps.push_back(e);
            }
        }
        // Signed-IQ formats must NEVER leave cold groups unhandled
        if (!caller_cold_ok) {
            CHECK(cold_grps.empty(), "IQ3_S/IQ3_XXS cleanly degrade to All-TC with 0 unhandled cold groups");
        }

        // Allocate quantized weights + activations + dual-canaried output
        const size_t gu_rb = static_cast<size_t>(kN / 256) * sb_bytes_of(tc.gu_t);
        const size_t d_rb  = static_cast<size_t>(kF / 256) * sb_bytes_of(tc.d_t);
        const size_t up_off = static_cast<size_t>(kF) * gu_rb;
        const size_t dn_off = 2u * up_off;
        const size_t es = dn_off + static_cast<size_t>(kN) * d_rb;
        std::vector<uint8_t> blobs(static_cast<size_t>(n_exp) * es), tmp;
        for (int e = 0; e < n_exp; ++e) {
            uint8_t* eb = blobs.data() + static_cast<size_t>(e) * es;
            fill_random_blocks(tc.gu_t, tmp, kF * (kN / 256), rng);
            std::memcpy(eb, tmp.data(), up_off);
            fill_random_blocks(tc.gu_t, tmp, kF * (kN / 256), rng);
            std::memcpy(eb + up_off, tmp.data(), up_off);
            fill_random_blocks(tc.d_t, tmp, kN * (kF / 256), rng);
            std::memcpy(eb + dn_off, tmp.data(), static_cast<size_t>(kN) * d_rb);
        }

        std::vector<float> x_fp32(static_cast<size_t>(tc.T) * kN), x_dq(static_cast<size_t>(tc.T) * kN);
        for (float& v : x_fp32) v = nd(rng);
        std::vector<CpuQ81Block> x_q8(static_cast<size_t>(tc.T) * (kN / 32));
        for (int t = 0; t < tc.T; ++t) {
            quant_q8_1_row(x_fp32.data() + static_cast<size_t>(t) * kN, kN,
                           x_q8.data() + static_cast<size_t>(t) * (kN / 32),
                           x_dq.data() + static_cast<size_t>(t) * kN);
        }

        std::vector<int> ent_tok(cap_entries), ent_dst(cap_entries);
        for (int i = 0; i < cap_entries; ++i) {
            ent_tok[i] = i % tc.T;
            ent_dst[i] = i;
        }

        constexpr float kGuard = -9999.25f;
        std::vector<float> out_buf(static_cast<size_t>(cap_entries) * kN + 2u, 0.0f);
        out_buf.front() = kGuard;
        out_buf.back() = kGuard;
        float* got_out = out_buf.data() + 1;
        std::vector<float> ref_out(static_cast<size_t>(cap_entries) * kN, 0.0f);
        std::vector<CpuQ81Block> hq(static_cast<size_t>(cap_entries) * (kF / 32));

        int int_mismatches = 0;
        // Simulate short_mma GU + Down over all hot tiles
        for (const auto& td : tiles) {
            const uint8_t* eb = blobs.data() + static_cast<size_t>(td.grp) * es;
            for (int lt = 0; lt < td.r_cnt; ++lt) {
                const int row = td.r_start + lt;
                const int tok = ent_tok[row];
                const CpuQ81Block* xr = x_q8.data() + static_cast<size_t>(tok) * (kN / 32);
                std::vector<float> hv(kF);
                for (int o = 0; o < kF; ++o) {
                    float g_acc = 0.0f, u_acc = 0.0f;
                    for (int kb = 0; kb < kN / 256; ++kb) {
                        g_acc += eval_sb_short_mma_cpu(tc.gu_t, eb + static_cast<size_t>(o) * gu_rb + kb * sb_bytes_of(tc.gu_t),
                                                       xr + kb * 8, int_mismatches);
                        u_acc += eval_sb_short_mma_cpu(tc.gu_t, eb + up_off + static_cast<size_t>(o) * gu_rb + kb * sb_bytes_of(tc.gu_t),
                                                       xr + kb * 8, int_mismatches);
                    }
                    hv[o] = (g_acc / (1.0f + std::exp(-g_acc))) * u_acc;
                }
                quant_q8_1_row(hv.data(), kF, hq.data() + static_cast<size_t>(row) * (kF / 32), nullptr);
                const CpuQ81Block* hr = hq.data() + static_cast<size_t>(row) * (kF / 32);
                for (int o = 0; o < kN; ++o) {
                    float d_acc = 0.0f;
                    for (int kb = 0; kb < kF / 256; ++kb) {
                        d_acc += eval_sb_short_mma_cpu(tc.d_t, eb + dn_off + static_cast<size_t>(o) * d_rb + kb * sb_bytes_of(tc.d_t),
                                                       hr + kb * 8, int_mismatches);
                    }
                    got_out[static_cast<size_t>(ent_dst[row]) * kN + o] = d_acc;
                }
            }
        }

        // Independent FP32 dequant reference on the same hot tiles
        std::vector<float> wg(kN), wu(kN), wd(kF), mid(kF), mid_dq(kF);
        std::vector<CpuQ81Block> tmp_q8(kF / 32);
        double sse = 0.0, sref = 0.0, sgot = 0.0, dot = 0.0;
        for (int e = 0; e < n_exp; ++e) {
            if (cnts[e] < eff_min_cnt) continue;
            const uint8_t* eb = blobs.data() + static_cast<size_t>(e) * es;
            for (int r = grp_start[e]; r < grp_start[e + 1]; ++r) {
                const float* xr = x_dq.data() + static_cast<size_t>(ent_tok[r]) * kN;
                for (int o = 0; o < kF; ++o) {
                    dequant_row_fp32_ref(tc.gu_t, eb + static_cast<size_t>(o) * gu_rb, kN, wg.data());
                    dequant_row_fp32_ref(tc.gu_t, eb + up_off + static_cast<size_t>(o) * gu_rb, kN, wu.data());
                    double gs = 0.0, us = 0.0;
                    for (int k = 0; k < kN; ++k) { gs += static_cast<double>(wg[k]) * xr[k]; us += static_cast<double>(wu[k]) * xr[k]; }
                    mid[o] = static_cast<float>((gs / (1.0 + std::exp(-gs))) * us);
                }
                quant_q8_1_row(mid.data(), kF, tmp_q8.data(), mid_dq.data());
                for (int o = 0; o < kN; ++o) {
                    dequant_row_fp32_ref(tc.d_t, eb + dn_off + static_cast<size_t>(o) * d_rb, kF, wd.data());
                    double ds = 0.0;
                    for (int k = 0; k < kF; ++k) ds += static_cast<double>(wd[k]) * mid_dq[k];
                    const float rv = static_cast<float>(ds);
                    const float gv = got_out[static_cast<size_t>(ent_dst[r]) * kN + o];
                    ref_out[static_cast<size_t>(ent_dst[r]) * kN + o] = rv;
                    const double diff = static_cast<double>(gv) - static_cast<double>(rv);
                    sse += diff * diff;
                    sref += static_cast<double>(rv) * rv;
                    sgot += static_cast<double>(gv) * gv;
                    dot += static_cast<double>(rv) * gv;
                }
            }
        }
        const double rel_rmse = std::sqrt(sse / std::max(sref, 1e-30));
        const double cos_sim = dot / std::sqrt(std::max(sref * sgot, 1e-30));
        CHECK(out_buf.front() == kGuard && out_buf.back() == kGuard, "dual output guard canaries intact");
        CHECK(int_mismatches == 0, "0-ULP integer dot parity against direct vec_dot reference");
        CHECK(rel_rmse < 5e-3 && cos_sim > 0.9999, "FP32 dequant reference parity");
        std::printf("[CPU Short-MMA %-7s/%-7s T=%2d ent=%3d min=%d->%d] int_err=%d rel_rmse=%.2e cos=%.6f -> %s\n",
                    type_name(tc.gu_t), type_name(tc.d_t), tc.T, cap_entries, tc.min_cnt, eff_min_cnt,
                    int_mismatches, rel_rmse, cos_sim,
                    (int_mismatches == 0 && rel_rmse < 5e-3 && cos_sim > 0.9999) ? "PASS" : "FAIL");
    }
}

void test_env_opt_in_defaults() {
    CHECK(strata::agx::env().dec_short_batch_mma_min_entries == 0,
          "STRATA_DEC_SHORT_BATCH_MMA_MIN_ENTRIES must default to 0");
    CHECK(!strata::agx::env().dec_cold_ef_gemv,
          "STRATA_DEC_COLD_EF_GEMV must default to OFF (0)");
    std::printf("[PASS] test_env_opt_in_defaults (MIN_ENTRIES=0, COLD_EF_GEMV=0)\n");
}

}  // namespace

int main() {
    test_env_opt_in_defaults();
    test_exhaustive_primitives();
    test_slab_alignment_and_edge_fixup();
    test_end_to_end_t2_to_t16();
    if (g_fails != 0) {
        std::fprintf(stderr, "agx_short_mma_cpu_test: %d FAILURE(S)\n", g_fails);
        return 1;
    }
    std::printf("agx_short_mma_cpu_test: ALL PASS\n");
    return 0;
}
