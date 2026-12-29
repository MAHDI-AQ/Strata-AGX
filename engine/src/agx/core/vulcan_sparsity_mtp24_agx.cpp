// src/agx/core/vulcan_sparsity_mtp24_agx.cpp - Host 2:4 Structured Sparsity Packers (Wanda &
// Magnitude with Post-Prune Scale Re-Fit), W24C Calibration I/O, Exact CPU References, and
// blk.40 MTP Tensor Eligibility Policy (`STRATA_MTP_24_SPARSE=1|2`, default=0).

#include "strata/agx/vulcan_sparsity_mtp24.hpp"
#include "strata/agx/env.hpp"
#include "strata/quant/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

namespace strata::agx {

namespace {

constexpr uint32_t kW24cMagic   = 0x43343257u;  // "W24C" little-endian
constexpr uint32_t kW24cVersion = 1u;

inline int8_t clamp_i8(float v) noexcept {
    const int q = static_cast<int>(std::nearbyint(v));
    if (q > 127) return 127;
    if (q < -127) return -127;
    return static_cast<int8_t>(q);
}

inline int8_t clamp_s4_sym(float v) noexcept {
    const int q = static_cast<int>(std::nearbyint(v));
    if (q > 7) return 7;
    if (q < -7) return -7;
    return static_cast<int8_t>(q);
}

inline int8_t sext4(uint32_t nib) noexcept {
    const uint32_t v = nib & 0xFu;
    return static_cast<int8_t>((v & 8u) ? (v | 0xFFFFFFF0u) : v);
}

struct Q8_1BlockView {
    uint16_t d_f16;
    uint16_t s_f16;
    int8_t   qs[32];
};
static_assert(sizeof(Q8_1BlockView) == strata::quant::kBlockQ8_1, "Q8_1BlockView must be 36 B");

}  // namespace

uint32_t vulcan_mtp24_tier_mask() noexcept {
    const char* v = std::getenv("STRATA_MTP_24_TIER_MASK");
    if (v == nullptr || v[0] == '\0') return kMtp24Tier1Primary;
    const unsigned long m = std::strtoul(v, nullptr, 0);
    return static_cast<uint32_t>(m & 0xFu);
}

VulcanSparseFmt vulcan_mtp24_choose_fmt(const char* tensor_name, int ggml_type,
                                        int n_out, int n_in,
                                        uint32_t tier_mask, bool prefer_w4a8) noexcept {
    if (tensor_name == nullptr || n_out <= 0 || n_in <= 0) return VulcanSparseFmt::kNone;
    if ((n_out % 16) != 0) return VulcanSparseFmt::kNone;

    // Tier-3: ALWAYS protect dense (high KV/routing sensitivity)
    if (std::strstr(tensor_name, "k_proj") != nullptr ||
        std::strstr(tensor_name, "v_proj") != nullptr ||
        std::strcmp(tensor_name, "mlp.gate.weight") == 0) {
        return VulcanSparseFmt::kNone;
    }

    const bool is_tier1 =
        (std::strstr(tensor_name, "q_proj") != nullptr) ||
        (std::strstr(tensor_name, "o_proj") != nullptr) ||
        (std::strstr(tensor_name, "shared_expert.gate_proj") != nullptr) ||
        (std::strstr(tensor_name, "shared_expert.up_proj") != nullptr);
    const bool is_tier2 =
        (std::strstr(tensor_name, "fc_embedding") != nullptr) ||
        (std::strstr(tensor_name, "fc_hidden") != nullptr) ||
        (std::strstr(tensor_name, "shared_expert.down_proj") != nullptr);
    const bool is_dhead =
        (std::strstr(tensor_name, "dhead") != nullptr) ||
        (std::strstr(tensor_name, "output.weight") != nullptr);
    const bool is_hc_bf16 =
        (std::strstr(tensor_name, "hyper_connection") != nullptr) &&
        (std::strstr(tensor_name, "input_mix_weight") != nullptr);

    const bool eligible_tier =
        (is_tier1 && (tier_mask & kMtp24Tier1Primary)) ||
        (is_tier2 && (tier_mask & kMtp24Tier2Bridges)) ||
        (is_dhead && (tier_mask & kMtp24TierDraftHead)) ||
        (is_hc_bf16 && (tier_mask & kMtp24TierHcBf16));
    if (!eligible_tier) return VulcanSparseFmt::kNone;

    constexpr int kQ4_0 = static_cast<int>(strata::quant::Type::Q4_0);
    constexpr int kQ8_0 = static_cast<int>(strata::quant::Type::Q8_0);
    constexpr int kQ4_K = static_cast<int>(strata::quant::Type::Q4_K);
    constexpr int kQ6_K = static_cast<int>(strata::quant::Type::Q6_K);
    constexpr int kBF16 = static_cast<int>(strata::quant::Type::BF16);

    // Hard bpw rule: NEVER expand 4.50 bpw (Q4_0 / Q4_K) to 5.50 bpw INT8 2:4 or 10 bpw FP16 2:4!
    if (ggml_type == kQ4_0 || ggml_type == kQ4_K) {
        if ((n_in % 64) != 0) return VulcanSparseFmt::kNone;
        return VulcanSparseFmt::kW4A8_24_K32;  // 3.50 bpw strictly < 4.50 bpw (-22.2% DRAM!)
    }
    if (ggml_type == kQ8_0 || ggml_type == kQ6_K) {
        if ((n_in % 64) != 0) return VulcanSparseFmt::kNone;
        return prefer_w4a8 ? VulcanSparseFmt::kW4A8_24_K32 : VulcanSparseFmt::kInt8_24_K32;
    }
    if (ggml_type == kBF16) {
        if ((n_in % 32) != 0) return VulcanSparseFmt::kNone;
        return VulcanSparseFmt::kBf16_24_K32;  // 9.00 bpw strictly < 16.0 bpw (-43.75% DRAM!)
    }
    return VulcanSparseFmt::kNone;
}

bool vulcan_wanda_calib_save(const std::string& path, const VulcanWandaCalibTable& tbl, std::string& err) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) {
        err = "vulcan w24c: cannot open for write: " + path;
        return false;
    }
    const uint32_t magic = kW24cMagic;
    const uint32_t ver = kW24cVersion;
    const uint32_t cnt = static_cast<uint32_t>(tbl.entries.size());
    f.write(reinterpret_cast<const char*>(&magic), 4);
    f.write(reinterpret_cast<const char*>(&ver), 4);
    f.write(reinterpret_cast<const char*>(&cnt), 4);
    for (const auto& e : tbl.entries) {
        if (e.x_rms.size() != static_cast<size_t>(e.k_in)) {
            err = "vulcan w24c: entry k_in mismatch";
            return false;
        }
        f.write(reinterpret_cast<const char*>(&e.name_hash), 8);
        f.write(reinterpret_cast<const char*>(&e.k_in), 4);
        f.write(reinterpret_cast<const char*>(e.x_rms.data()), static_cast<std::streamsize>(e.k_in * sizeof(float)));
    }
    if (!f.good()) {
        err = "vulcan w24c: write error: " + path;
        return false;
    }
    return true;
}

bool vulcan_wanda_calib_load(const std::string& path, VulcanWandaCalibTable& out, std::string& err) {
    out.entries.clear();
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "vulcan w24c: cannot open for read: " + path;
        return false;
    }
    uint32_t magic = 0, ver = 0, cnt = 0;
    f.read(reinterpret_cast<char*>(&magic), 4);
    f.read(reinterpret_cast<char*>(&ver), 4);
    f.read(reinterpret_cast<char*>(&cnt), 4);
    if (!f.good() || magic != kW24cMagic || ver != kW24cVersion || cnt > 4096u) {
        err = "vulcan w24c: invalid header in " + path;
        return false;
    }
    out.entries.reserve(cnt);
    for (uint32_t i = 0; i < cnt; ++i) {
        VulcanWandaCalibEntry e{};
        f.read(reinterpret_cast<char*>(&e.name_hash), 8);
        f.read(reinterpret_cast<char*>(&e.k_in), 4);
        if (!f.good() || e.k_in == 0u || e.k_in > 131072u) {
            err = "vulcan w24c: corrupt entry in " + path;
            out.entries.clear();
            return false;
        }
        e.x_rms.resize(e.k_in);
        f.read(reinterpret_cast<char*>(e.x_rms.data()), static_cast<std::streamsize>(e.k_in * sizeof(float)));
        if (!f.good()) {
            err = "vulcan w24c: truncated payload in " + path;
            out.entries.clear();
            return false;
        }
        out.entries.push_back(std::move(e));
    }
    return true;
}

bool vulcan_pack_int8_24_k32_host(const float* w_f32, const float* x_rms, int n_out, int n_in,
                                  std::vector<VulcanSpInt8K32Tile>& out_tiles) {
    if (w_f32 == nullptr || n_out <= 0 || n_in <= 0 || (n_out % 16) != 0 || (n_in % 64) != 0) return false;
    const int n_mt = n_out / 16;
    const int n_kt = n_in / 64;
    out_tiles.assign(static_cast<size_t>(n_mt) * static_cast<size_t>(n_kt), VulcanSpInt8K32Tile{});

    for (int mt = 0; mt < n_mt; ++mt) {
        for (int kt = 0; kt < n_kt; ++kt) {
            auto& tile = out_tiles[static_cast<size_t>(mt) * n_kt + kt];
            for (int r = 0; r < 16; ++r) {
                const float* row = w_f32 + static_cast<size_t>(mt * 16 + r) * n_in + kt * 64;
                const int gid = r & 7;
                const int r_hi = r >> 3;  // 0 or 1
                uint16_t sc16[2] = {0u, 0u};

                for (int kh = 0; kh < 2; ++kh) {
                    const float* grp = row + kh * 32;
                    const float* xr = (x_rms != nullptr) ? (x_rms + kt * 64 + kh * 32) : nullptr;
                    float kept[16];
                    uint32_t e_word = 0u;
                    float amax = 0.0f;

                    for (int g = 0; g < 8; ++g) {
                        int i0 = 0, i1 = 1;
                        uint8_t nib = 0x4u;
                        vulcan_select_24_group(grp + g * 4, xr ? (xr + g * 4) : nullptr, i0, i1, nib);
                        const float v0 = std::isfinite(grp[g * 4 + i0]) ? grp[g * 4 + i0] : 0.0f;
                        const float v1 = std::isfinite(grp[g * 4 + i1]) ? grp[g * 4 + i1] : 0.0f;
                        kept[g * 2 + 0] = v0;
                        kept[g * 2 + 1] = v1;
                        amax = std::max(amax, std::max(std::fabs(v0), std::fabs(v1)));
                        e_word |= static_cast<uint32_t>(nib) << (g * 4);
                    }
                    // Post-prune scale re-fit strictly over surviving 50% weights!
                    const float sc = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
                    const float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
                    sc16[kh] = vulcan_host_f32_to_f16(sc);

                    const int e_lane = gid * 4 + r_hi + (kh * 2);
                    tile.meta[e_lane] = e_word;

                    const int reg = r_hi + (kh * 2);
                    for (int tid = 0; tid < 4; ++tid) {
                        uint32_t w4 = 0u;
                        for (int b = 0; b < 4; ++b) {
                            const int8_t q = clamp_i8(kept[tid * 4 + b] * inv);
                            w4 |= static_cast<uint32_t>(static_cast<uint8_t>(q)) << (b * 8);
                        }
                        tile.comp[gid * 4 + tid][reg] = w4;
                    }
                }
                tile.scales_h2[r] = static_cast<uint32_t>(sc16[0]) | (static_cast<uint32_t>(sc16[1]) << 16);
            }
        }
    }
    return true;
}

bool vulcan_pack_int8_24_k64_host(const float* w_f32, const float* x_rms, int n_out, int n_in,
                                  std::vector<VulcanSpInt8K64Tile>& out_tiles) {
    if (w_f32 == nullptr || n_out <= 0 || n_in <= 0 || (n_out % 16) != 0 || (n_in % 64) != 0) return false;
    const int n_mt = n_out / 16;
    const int n_kt = n_in / 64;
    out_tiles.assign(static_cast<size_t>(n_mt) * static_cast<size_t>(n_kt), VulcanSpInt8K64Tile{});

    for (int mt = 0; mt < n_mt; ++mt) {
        for (int kt = 0; kt < n_kt; ++kt) {
            auto& tile = out_tiles[static_cast<size_t>(mt) * n_kt + kt];
            for (int r = 0; r < 16; ++r) {
                const float* row = w_f32 + static_cast<size_t>(mt * 16 + r) * n_in + kt * 64;
                const float* xr = (x_rms != nullptr) ? (x_rms + kt * 64) : nullptr;
                const int gid = r & 7;
                const int r_hi = r >> 3;
                float kept[32];
                uint32_t e_word[2] = {0u, 0u};
                float amax = 0.0f;

                for (int g = 0; g < 16; ++g) {
                    int i0 = 0, i1 = 1;
                    uint8_t nib = 0x4u;
                    vulcan_select_24_group(row + g * 4, xr ? (xr + g * 4) : nullptr, i0, i1, nib);
                    const float v0 = std::isfinite(row[g * 4 + i0]) ? row[g * 4 + i0] : 0.0f;
                    const float v1 = std::isfinite(row[g * 4 + i1]) ? row[g * 4 + i1] : 0.0f;
                    kept[g * 2 + 0] = v0;
                    kept[g * 2 + 1] = v1;
                    amax = std::max(amax, std::max(std::fabs(v0), std::fabs(v1)));
                    e_word[g >> 3] |= static_cast<uint32_t>(nib) << ((g & 7) * 4);
                }
                const float sc = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
                const float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
                tile.scales_h[r] = vulcan_host_f32_to_f16(sc);
                tile.meta[gid * 4 + r_hi + 0] = e_word[0];
                tile.meta[gid * 4 + r_hi + 2] = e_word[1];

                for (int kh = 0; kh < 2; ++kh) {
                    const int reg = r_hi + (kh * 2);
                    for (int tid = 0; tid < 4; ++tid) {
                        uint32_t w4 = 0u;
                        for (int b = 0; b < 4; ++b) {
                            const int8_t q = clamp_i8(kept[kh * 16 + tid * 4 + b] * inv);
                            w4 |= static_cast<uint32_t>(static_cast<uint8_t>(q)) << (b * 8);
                        }
                        tile.comp[gid * 4 + tid][reg] = w4;
                    }
                }
            }
        }
    }
    return true;
}

bool vulcan_pack_w4a8_24_k32_host(const float* w_f32, const float* x_rms, int n_out, int n_in,
                                  std::vector<VulcanSpW4A8K32Tile>& out_tiles) {
    if (w_f32 == nullptr || n_out <= 0 || n_in <= 0 || (n_out % 16) != 0 || (n_in % 64) != 0) return false;
    const int n_mt = n_out / 16;
    const int n_kt = n_in / 64;
    out_tiles.assign(static_cast<size_t>(n_mt) * static_cast<size_t>(n_kt), VulcanSpW4A8K32Tile{});

    for (int mt = 0; mt < n_mt; ++mt) {
        for (int kt = 0; kt < n_kt; ++kt) {
            auto& tile = out_tiles[static_cast<size_t>(mt) * n_kt + kt];
            for (int r = 0; r < 16; ++r) {
                const float* row = w_f32 + static_cast<size_t>(mt * 16 + r) * n_in + kt * 64;
                const int gid = r & 7;
                const int r_hi = r >> 3;  // 0 -> even nibbles (0,2,4,6), 1 -> odd nibbles (1,3,5,7)
                uint16_t sc16[2] = {0u, 0u};

                for (int kh = 0; kh < 2; ++kh) {
                    const float* grp = row + kh * 32;
                    const float* xr = (x_rms != nullptr) ? (x_rms + kt * 64 + kh * 32) : nullptr;
                    float kept[16];
                    uint32_t e_word = 0u;
                    float amax = 0.0f;

                    for (int g = 0; g < 8; ++g) {
                        int i0 = 0, i1 = 1;
                        uint8_t nib = 0x4u;
                        vulcan_select_24_group(grp + g * 4, xr ? (xr + g * 4) : nullptr, i0, i1, nib);
                        const float v0 = std::isfinite(grp[g * 4 + i0]) ? grp[g * 4 + i0] : 0.0f;
                        const float v1 = std::isfinite(grp[g * 4 + i1]) ? grp[g * 4 + i1] : 0.0f;
                        kept[g * 2 + 0] = v0;
                        kept[g * 2 + 1] = v1;
                        amax = std::max(amax, std::max(std::fabs(v0), std::fabs(v1)));
                        e_word |= static_cast<uint32_t>(nib) << (g * 4);
                    }
                    const float sc = (amax > 1e-30f) ? (amax / 7.0f) : 0.0f;
                    const float inv = (amax > 1e-30f) ? (7.0f / amax) : 0.0f;
                    sc16[kh] = vulcan_host_f32_to_f16(sc);

                    tile.meta[gid * 4 + r_hi + (kh * 2)] = e_word;
                    for (int tid = 0; tid < 4; ++tid) {
                        uint32_t& dst = tile.comp4[gid * 4 + tid][kh];
                        for (int b = 0; b < 4; ++b) {
                            const uint32_t q4 = static_cast<uint32_t>(clamp_s4_sym(kept[tid * 4 + b] * inv)) & 0xFu;
                            const int shift = b * 8 + (r_hi * 4);
                            dst |= (q4 << shift);
                        }
                    }
                }
                tile.scales_h2[r] = static_cast<uint32_t>(sc16[0]) | (static_cast<uint32_t>(sc16[1]) << 16);
            }
        }
    }
    return true;
}

bool vulcan_pack_bf16_24_k32_host(const float* w_f32, const float* x_rms, int n_out, int n_in,
                                  std::vector<VulcanSpBf16K32TileCompact>& out_tiles) {
    if (w_f32 == nullptr || n_out <= 0 || n_in <= 0 || (n_out % 16) != 0 || (n_in % 32) != 0) return false;
    const int n_mt = n_out / 16;
    const int n_kt = n_in / 32;
    out_tiles.assign(static_cast<size_t>(n_mt) * static_cast<size_t>(n_kt), VulcanSpBf16K32TileCompact{});

    for (int mt = 0; mt < n_mt; ++mt) {
        for (int kt = 0; kt < n_kt; ++kt) {
            auto& tile = out_tiles[static_cast<size_t>(mt) * n_kt + kt];
            for (int r = 0; r < 16; ++r) {
                const float* row = w_f32 + static_cast<size_t>(mt * 16 + r) * n_in + kt * 32;
                const float* xr = (x_rms != nullptr) ? (x_rms + kt * 32) : nullptr;
                const int gid = r & 7;
                const int r_hi = r >> 3;

                for (int kh = 0; kh < 2; ++kh) {
                    uint16_t e16 = 0u;
                    const int reg = r_hi + (kh * 2);
                    for (int tid = 0; tid < 4; ++tid) {
                        const int g = kh * 4 + tid;
                        int i0 = 0, i1 = 1;
                        uint8_t nib = 0x4u;
                        vulcan_select_24_group(row + g * 4, xr ? (xr + g * 4) : nullptr, i0, i1, nib);
                        const uint16_t b0 = vulcan_host_f32_to_bf16(std::isfinite(row[g * 4 + i0]) ? row[g * 4 + i0] : 0.0f);
                        const uint16_t b1 = vulcan_host_f32_to_bf16(std::isfinite(row[g * 4 + i1]) ? row[g * 4 + i1] : 0.0f);
                        tile.comp_bf16[gid * 4 + tid][reg] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
                        e16 |= static_cast<uint16_t>(nib) << (tid * 4);
                    }
                    uint32_t& mslot = tile.meta[gid * 2 + kh];
                    if (r_hi == 0) mslot = (mslot & 0xFFFF0000u) | static_cast<uint32_t>(e16);
                    else           mslot = (mslot & 0x0000FFFFu) | (static_cast<uint32_t>(e16) << 16);
                }
            }
        }
    }
    return true;
}

void vulcan_ref_gemm_int8_24_k32(const VulcanSpInt8K32Tile* tiles, const void* x_q8_1,
                                 float* y_f32, int n_out, int n_in, int ncols) {
    const auto* xb = reinterpret_cast<const Q8_1BlockView*>(x_q8_1);
    const int n_blk = n_in / 32;
    const int n_mt = n_out / 16;
    const int n_kt = n_in / 64;
    for (int c = 0; c < ncols; ++c) {
        for (int mt = 0; mt < n_mt; ++mt) {
            for (int r = 0; r < 16; ++r) {
                const int gid = r & 7;
                const int r_hi = r >> 3;
                float acc = 0.0f;
                for (int kt = 0; kt < n_kt; ++kt) {
                    const auto& tile = tiles[static_cast<size_t>(mt) * n_kt + kt];
                    const uint16_t sw16[2] = {
                        static_cast<uint16_t>(tile.scales_h2[r] & 0xFFFFu),
                        static_cast<uint16_t>(tile.scales_h2[r] >> 16)
                    };
                    for (int kh = 0; kh < 2; ++kh) {
                        const auto& b = xb[static_cast<size_t>(c) * n_blk + kt * 2 + kh];
                        const float dx = vulcan_host_f16_to_f32(b.d_f16);
                        const float sw = vulcan_host_f16_to_f32(sw16[kh]);
                        const uint32_t e = tile.meta[gid * 4 + r_hi + kh * 2];
                        const int reg = r_hi + kh * 2;
                        int32_t dot = 0;
                        for (int tid = 0; tid < 4; ++tid) {
                            const uint32_t w4 = tile.comp[gid * 4 + tid][reg];
                            for (int p = 0; p < 2; ++p) {
                                const int g = tid * 2 + p;
                                const uint32_t nib = (e >> (g * 4)) & 0xFu;
                                const int i0 = static_cast<int>(nib & 3u);
                                const int i1 = static_cast<int>((nib >> 2) & 3u);
                                const int8_t v0 = static_cast<int8_t>((w4 >> ((p * 2 + 0) * 8)) & 0xFFu);
                                const int8_t v1 = static_cast<int8_t>((w4 >> ((p * 2 + 1) * 8)) & 0xFFu);
                                dot += static_cast<int32_t>(v0) * static_cast<int32_t>(b.qs[g * 4 + i0]);
                                dot += static_cast<int32_t>(v1) * static_cast<int32_t>(b.qs[g * 4 + i1]);
                            }
                        }
                        acc = std::fma(static_cast<float>(dot), sw * dx, acc);
                    }
                }
                y_f32[static_cast<size_t>(c) * n_out + mt * 16 + r] = acc;
            }
        }
    }
}

void vulcan_ref_gemm_int8_24_k64(const VulcanSpInt8K64Tile* tiles, const void* x_q8_1,
                                 float* y_f32, int n_out, int n_in, int ncols) {
    const auto* xb = reinterpret_cast<const Q8_1BlockView*>(x_q8_1);
    const int n_blk = n_in / 32;
    const int n_mt = n_out / 16;
    const int n_kt = n_in / 64;
    for (int c = 0; c < ncols; ++c) {
        for (int mt = 0; mt < n_mt; ++mt) {
            for (int r = 0; r < 16; ++r) {
                const int gid = r & 7;
                const int r_hi = r >> 3;
                float acc = 0.0f;
                for (int kt = 0; kt < n_kt; ++kt) {
                    const auto& tile = tiles[static_cast<size_t>(mt) * n_kt + kt];
                    const auto& b0 = xb[static_cast<size_t>(c) * n_blk + kt * 2 + 0];
                    const auto& b1 = xb[static_cast<size_t>(c) * n_blk + kt * 2 + 1];
                    const float dx0 = vulcan_host_f16_to_f32(b0.d_f16);
                    const float dx1 = vulcan_host_f16_to_f32(b1.d_f16);
                    const float dx64 = std::max(dx0, dx1);
                    const float r0 = (dx64 > 1e-30f) ? (dx0 / dx64) : 0.0f;
                    const float r1 = (dx64 > 1e-30f) ? (dx1 / dx64) : 0.0f;
                    int8_t x64[64];
                    for (int i = 0; i < 32; ++i) {
                        x64[i]      = (dx0 == dx64) ? b0.qs[i] : clamp_i8(static_cast<float>(b0.qs[i]) * r0);
                        x64[32 + i] = (dx1 == dx64) ? b1.qs[i] : clamp_i8(static_cast<float>(b1.qs[i]) * r1);
                    }
                    const float sw = vulcan_host_f16_to_f32(tile.scales_h[r]);
                    int32_t dot = 0;
                    for (int kh = 0; kh < 2; ++kh) {
                        const uint32_t e = tile.meta[gid * 4 + r_hi + kh * 2];
                        const int reg = r_hi + kh * 2;
                        for (int tid = 0; tid < 4; ++tid) {
                            const uint32_t w4 = tile.comp[gid * 4 + tid][reg];
                            for (int p = 0; p < 2; ++p) {
                                const int g = tid * 2 + p;
                                const uint32_t nib = (e >> (g * 4)) & 0xFu;
                                const int i0 = static_cast<int>(nib & 3u);
                                const int i1 = static_cast<int>((nib >> 2) & 3u);
                                const int8_t v0 = static_cast<int8_t>((w4 >> ((p * 2 + 0) * 8)) & 0xFFu);
                                const int8_t v1 = static_cast<int8_t>((w4 >> ((p * 2 + 1) * 8)) & 0xFFu);
                                dot += static_cast<int32_t>(v0) * static_cast<int32_t>(x64[kh * 32 + g * 4 + i0]);
                                dot += static_cast<int32_t>(v1) * static_cast<int32_t>(x64[kh * 32 + g * 4 + i1]);
                            }
                        }
                    }
                    acc = std::fma(static_cast<float>(dot), sw * dx64, acc);
                }
                y_f32[static_cast<size_t>(c) * n_out + mt * 16 + r] = acc;
            }
        }
    }
}

void vulcan_ref_gemm_w4a8_24_k32(const VulcanSpW4A8K32Tile* tiles, const void* x_q8_1,
                                 float* y_f32, int n_out, int n_in, int ncols) {
    const auto* xb = reinterpret_cast<const Q8_1BlockView*>(x_q8_1);
    const int n_blk = n_in / 32;
    const int n_mt = n_out / 16;
    const int n_kt = n_in / 64;
    for (int c = 0; c < ncols; ++c) {
        for (int mt = 0; mt < n_mt; ++mt) {
            for (int r = 0; r < 16; ++r) {
                const int gid = r & 7;
                const int r_hi = r >> 3;
                float acc = 0.0f;
                for (int kt = 0; kt < n_kt; ++kt) {
                    const auto& tile = tiles[static_cast<size_t>(mt) * n_kt + kt];
                    const uint16_t sw16[2] = {
                        static_cast<uint16_t>(tile.scales_h2[r] & 0xFFFFu),
                        static_cast<uint16_t>(tile.scales_h2[r] >> 16)
                    };
                    for (int kh = 0; kh < 2; ++kh) {
                        const auto& b = xb[static_cast<size_t>(c) * n_blk + kt * 2 + kh];
                        const float dx = vulcan_host_f16_to_f32(b.d_f16);
                        const float sw = vulcan_host_f16_to_f32(sw16[kh]);
                        const uint32_t e = tile.meta[gid * 4 + r_hi + kh * 2];
                        int32_t dot = 0;
                        for (int tid = 0; tid < 4; ++tid) {
                            const uint32_t p8 = tile.comp4[gid * 4 + tid][kh];
                            for (int p = 0; p < 2; ++p) {
                                const int g = tid * 2 + p;
                                const uint32_t nib = (e >> (g * 4)) & 0xFu;
                                const int i0 = static_cast<int>(nib & 3u);
                                const int i1 = static_cast<int>((nib >> 2) & 3u);
                                const int8_t v0 = sext4(p8 >> ((p * 2 + 0) * 8 + r_hi * 4));
                                const int8_t v1 = sext4(p8 >> ((p * 2 + 1) * 8 + r_hi * 4));
                                dot += static_cast<int32_t>(v0) * static_cast<int32_t>(b.qs[g * 4 + i0]);
                                dot += static_cast<int32_t>(v1) * static_cast<int32_t>(b.qs[g * 4 + i1]);
                            }
                        }
                        acc = std::fma(static_cast<float>(dot), sw * dx, acc);
                    }
                }
                y_f32[static_cast<size_t>(c) * n_out + mt * 16 + r] = acc;
            }
        }
    }
}

void vulcan_ref_gemm_bf16_24_k32(const VulcanSpBf16K32TileCompact* tiles, const uint16_t* x_bf16,
                                 float* y_f32, int n_out, int n_in, int ncols) {
    const int n_mt = n_out / 16;
    const int n_kt = n_in / 32;
    for (int c = 0; c < ncols; ++c) {
        const uint16_t* xc = x_bf16 + static_cast<size_t>(c) * n_in;
        for (int mt = 0; mt < n_mt; ++mt) {
            for (int r = 0; r < 16; ++r) {
                const int gid = r & 7;
                const int r_hi = r >> 3;
                float acc = 0.0f;
                for (int kt = 0; kt < n_kt; ++kt) {
                    const auto& tile = tiles[static_cast<size_t>(mt) * n_kt + kt];
                    for (int kh = 0; kh < 2; ++kh) {
                        const uint32_t mword = tile.meta[gid * 2 + kh];
                        const uint16_t e16 = static_cast<uint16_t>((r_hi == 0) ? (mword & 0xFFFFu) : (mword >> 16));
                        const int reg = r_hi + kh * 2;
                        for (int tid = 0; tid < 4; ++tid) {
                            const uint32_t w2 = tile.comp_bf16[gid * 4 + tid][reg];
                            const float v0 = vulcan_host_bf16_to_f32(static_cast<uint16_t>(w2 & 0xFFFFu));
                            const float v1 = vulcan_host_bf16_to_f32(static_cast<uint16_t>(w2 >> 16));
                            const uint32_t nib = (e16 >> (tid * 4)) & 0xFu;
                            const int i0 = static_cast<int>(nib & 3u);
                            const int i1 = static_cast<int>((nib >> 2) & 3u);
                            const int kbase = kt * 32 + kh * 16 + tid * 4;
                            acc += v0 * vulcan_host_bf16_to_f32(xc[kbase + i0]);
                            acc += v1 * vulcan_host_bf16_to_f32(xc[kbase + i1]);
                        }
                    }
                }
                y_f32[static_cast<size_t>(c) * n_out + mt * 16 + r] = acc;
            }
        }
    }
}

}  // namespace strata::agx
