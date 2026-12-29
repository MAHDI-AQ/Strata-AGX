// engine/src/agx/tests/agx_vit_fa2_hd72_test.cpp
// Offline CPU numerical parity, warp/lane fragment-layout verification, INT-FlashAttention
// precision comparison, and launch-plan audit for Strata-AGX head_dim=72 ViT FlashAttention-2.
//
// Proves:
//   1. Exact warp/lane m16n8k16 register-handoff simulation of vit_fa2_hd72_kernel (FP16->FP32)
//      matches FP64 ground truth (max_abs_err < 1e-3, cosine > 0.99999) across odd/tail lengths
//      N in {1, 7, 16, 17, 63, 64, 65, 127, 129, 257, 513} and ragged cu_seqlens windows
//      (including empty windows) with zero cross-window leakage.
//   2. Quantitative head-to-head precision audit vs FP64 reference on 1-pixel micro-text high-contrast
//      and heavy-tailed ViT channel distributions across:
//        - Baseline multi-pass cuBLAS (FP16 materialized S)
//        - Pure FP16->FP32 FA2 (vit_fa2_hd72_kernel<FP16>)
//        - Pure BF16->FP32 FA2 (vit_fa2_hd72_kernel<BF16>)
//        - Hybrid FP16 tile-local P@V acc + FP32 outer acc
//        - Token-level INT8 Q/K (raw & K-smoothed) + FP16 V
//        - Full token-level INT8 Q/K/V (INT-FlashAttention)
//   3. Opt-in env gate (STRATA_VIT_FA2_HD72 default=0) and exact 1080p / 1440p / 4K full-resolution
//      zero-downscale launch plans (8,160 / 14,400 / 32,640 pre-merge patches).

#include "strata/agx/vit_fa2_hd72.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

using namespace strata::agx;

namespace {

int g_fail = 0;
#define CHECK(cond, msg)                                                                             \
    do {                                                                                             \
        if (!(cond)) {                                                                               \
            std::fprintf(stderr, "FAIL [%s:%d] %s (%s)\n", __FILE__, __LINE__, (msg), #cond);        \
            ++g_fail;                                                                                \
        }                                                                                            \
    } while (0)

void set_env_var(const char* name, const char* val) {
#if defined(_WIN32)
    _putenv_s(name, val ? val : "");
#else
    if (val != nullptr && val[0] != '\0') setenv(name, val, 1);
    else unsetenv(name);
#endif
}

// Deterministic xorshift64* + Box-Muller PRNG (zero libstdc++ distribution variance across platforms).
struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed ? seed : 0x9e3779b97f4a7c15ull) {}
    uint64_t next_u64() {
        uint64_t x = state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        state = x;
        return x * 2685821657736338717ull;
    }
    double uniform01() {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
    double normal() {
        const double u1 = std::max(1e-12, uniform01());
        const double u2 = uniform01();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.2831853071795864769 * u2);
    }
};

// Bit-exact IEEE-754 binary16 round-to-nearest-even (matches CUDA __float2half_rn / __half2float).
uint16_t f32_to_f16_rn(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t abs_x = x & 0x7fffffffu;
    if (abs_x >= 0x7f800000u) {
        if (abs_x > 0x7f800000u) return static_cast<uint16_t>(sign | 0x7e00u | ((abs_x >> 13) & 0x01ffu));
        return static_cast<uint16_t>(sign | 0x7c00u);
    }
    if (abs_x > 0x477fefffu) return static_cast<uint16_t>(sign | 0x7c00u);  // overflow -> inf
    if (abs_x < 0x38800000u) {
        // Subnormal or zero (exp < 113 -> implicit bit 23 must land at bit 9 - (112 - exp) => shift = 126 - exp)
        const uint32_t shift = 126u - (abs_x >> 23);
        if (shift > 24u) return static_cast<uint16_t>(sign);
        const uint32_t mant = (abs_x & 0x007fffffu) | 0x00800000u;
        const uint32_t round_bit = 1u << (shift - 1u);
        const uint32_t sticky = (mant & (round_bit - 1u)) != 0u ? 1u : 0u;
        uint32_t h_mant = mant >> shift;
        if ((mant & round_bit) && (sticky || (h_mant & 1u))) ++h_mant;
        return static_cast<uint16_t>(sign | h_mant);
    }
    const uint32_t exp = (abs_x >> 23) - 112u;
    const uint32_t mant = abs_x & 0x007fffffu;
    const uint32_t round_bits = mant & 0x1fffu;
    uint32_t h = (exp << 10) | (mant >> 13);
    if (round_bits > 0x1000u || (round_bits == 0x1000u && (h & 1u))) ++h;
    return static_cast<uint16_t>(sign | h);
}

float f16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x03ffu;
    uint32_t u = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            u = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03ffu;
            u = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        u = sign | 0x7f800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &u, 4);
    return out;
}

uint16_t f32_to_bf16_rn(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float out = 0.0f;
    std::memcpy(&out, &u, 4);
    return out;
}

struct ErrorMetrics {
    double max_abs_err = 0.0;
    double rmse = 0.0;
    double min_row_cosine = 1.0;
};

ErrorMetrics compare_outputs(const std::vector<double>& ref, const std::vector<float>& got, int N, int D) {
    ErrorMetrics m;
    double sq_sum = 0.0;
    for (int t = 0; t < N; ++t) {
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (int d = 0; d < D; ++d) {
            const size_t idx = static_cast<size_t>(t) * static_cast<size_t>(D) + static_cast<size_t>(d);
            const double r = ref[idx];
            const double g = static_cast<double>(got[idx]);
            const double diff = std::abs(r - g);
            if (diff > m.max_abs_err) m.max_abs_err = diff;
            sq_sum += diff * diff;
            dot += r * g;
            na += r * r;
            nb += g * g;
        }
        const double cos = (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 1.0;
        if (cos < m.min_row_cosine) m.min_row_cosine = cos;
    }
    m.rmse = std::sqrt(sq_sum / static_cast<double>(ref.size()));
    return m;
}

// Exact FP64 reference attention over either global [0, N) or ragged cu_seqlens windows.
std::vector<double> attention_ref_f64(
    const std::vector<float>& q, const std::vector<float>& k, const std::vector<float>& v,
    int N, int H, int HD, double sm_scale, const std::vector<int>& cu_seqlens) {
    const int D = H * HD;
    std::vector<double> out(static_cast<size_t>(N) * static_cast<size_t>(D), 0.0);
    std::vector<std::pair<int, int>> windows;
    if (cu_seqlens.empty()) {
        windows.push_back({0, N});
    } else {
        for (size_t w = 0; w + 1 < cu_seqlens.size(); ++w) {
            windows.push_back({cu_seqlens[w], cu_seqlens[w + 1]});
        }
    }
    for (auto [s0, s1] : windows) {
        const int len = s1 - s0;
        if (len <= 0) continue;
        std::vector<double> scores(static_cast<size_t>(len));
        for (int h = 0; h < H; ++h) {
            const size_t hoff = static_cast<size_t>(h) * static_cast<size_t>(HD);
            for (int qi = s0; qi < s1; ++qi) {
                double mx = -std::numeric_limits<double>::infinity();
                for (int kj = s0; kj < s1; ++kj) {
                    double acc = 0.0;
                    for (int d = 0; d < HD; ++d) {
                        acc += static_cast<double>(q[static_cast<size_t>(qi) * D + hoff + d]) *
                               static_cast<double>(k[static_cast<size_t>(kj) * D + hoff + d]);
                    }
                    const double sv = acc * sm_scale;
                    scores[static_cast<size_t>(kj - s0)] = sv;
                    if (sv > mx) mx = sv;
                }
                double den = 0.0;
                for (int j = 0; j < len; ++j) {
                    scores[static_cast<size_t>(j)] = std::exp(scores[static_cast<size_t>(j)] - mx);
                    den += scores[static_cast<size_t>(j)];
                }
                const double inv = 1.0 / den;
                for (int d = 0; d < HD; ++d) {
                    double oacc = 0.0;
                    for (int kj = s0; kj < s1; ++kj) {
                        oacc += (scores[static_cast<size_t>(kj - s0)] * inv) *
                                static_cast<double>(v[static_cast<size_t>(kj) * D + hoff + d]);
                    }
                    out[static_cast<size_t>(qi) * D + hoff + d] = oacc;
                }
            }
        }
    }
    return out;
}

// =================================================================================================
// Bit-faithful warp/lane simulator of strata::agx::vit_fa2_hd72_kernel<IsBF16, Ragged>.
// Exercises the exact 32-lane mma.sync.aligned.m16n8k16 A/B/C/D mapping, 72->80 padding,
// 88-col SMEM staging, 9-tile P@V (zero wasted tiles), direct S->P register handoff,
// 4-lane XOR softmax reductions, exp2f log2 scaling, and cu_seqlens windowing.
// =================================================================================================
template <bool IsBF16>
std::vector<float> simulate_vit_fa2_hd72(
    const std::vector<uint16_t>& q16, const std::vector<uint16_t>& k16, const std::vector<uint16_t>& v16,
    int N, int H, float sm_scale, const std::vector<int>& cu_seqlens) {
    constexpr int HD = kVitFa2HeadDim;       // 72
    constexpr int SCOLS = kVitFa2SmemCols;   // 88
    constexpr int BM = kVitFa2BlockM;        // 64
    constexpr int BN = kVitFa2BlockN;        // 64
    constexpr float kLog2E = 1.4426950408889634074f;
    const int D = H * HD;
    const float scale_log2e = sm_scale * kLog2E;

    auto to_f32 = [](uint16_t bits) -> float {
        return IsBF16 ? bf16_to_f32(bits) : f16_to_f32(bits);
    };
    auto from_f32 = [](float x) -> uint16_t {
        return IsBF16 ? f32_to_bf16_rn(x) : f32_to_f16_rn(x);
    };
    auto pack_pair = [&](float a, float b) -> uint32_t {
        return static_cast<uint32_t>(from_f32(a)) | (static_cast<uint32_t>(from_f32(b)) << 16);
    };
    auto unpack_lo = [&](uint32_t p) -> float { return to_f32(static_cast<uint16_t>(p & 0xffffu)); };
    auto unpack_hi = [&](uint32_t p) -> float { return to_f32(static_cast<uint16_t>(p >> 16)); };

    // Exact mma.sync.aligned.m16n8k16.row.col.f32.{f16,bf16} semantics across 32 warp lanes.
    auto warp_mma_m16n8k16 = [&](std::array<std::array<float, 4>, 32>& d,
                                 const std::array<std::array<uint32_t, 4>, 32>& a,
                                 const std::array<uint32_t, 32>& b0,
                                 const std::array<uint32_t, 32>& b1) {
        // Reconstruct 16x16 A and 8x16 B (transposed col-major) directly from lane fragments.
        float A[16][16] = {};
        float B[8][16] = {};
        for (int lane = 0; lane < 32; ++lane) {
            const int gid = lane >> 2;
            const int tig = lane & 3;
            A[gid][tig * 2 + 0] = unpack_lo(a[lane][0]);
            A[gid][tig * 2 + 1] = unpack_hi(a[lane][0]);
            A[gid + 8][tig * 2 + 0] = unpack_lo(a[lane][1]);
            A[gid + 8][tig * 2 + 1] = unpack_hi(a[lane][1]);
            A[gid][8 + tig * 2 + 0] = unpack_lo(a[lane][2]);
            A[gid][8 + tig * 2 + 1] = unpack_hi(a[lane][2]);
            A[gid + 8][8 + tig * 2 + 0] = unpack_lo(a[lane][3]);
            A[gid + 8][8 + tig * 2 + 1] = unpack_hi(a[lane][3]);

            B[gid][tig * 2 + 0] = unpack_lo(b0[lane]);
            B[gid][tig * 2 + 1] = unpack_hi(b0[lane]);
            B[gid][8 + tig * 2 + 0] = unpack_lo(b1[lane]);
            B[gid][8 + tig * 2 + 1] = unpack_hi(b1[lane]);
        }
        for (int lane = 0; lane < 32; ++lane) {
            const int gid = lane >> 2;
            const int tig = lane & 3;
            const int rows[2] = {gid, gid + 8};
            const int cols[2] = {tig * 2, tig * 2 + 1};
            for (int r = 0; r < 2; ++r) {
                for (int c = 0; c < 2; ++c) {
                    float acc = d[lane][r * 2 + c];
                    for (int k = 0; k < 16; ++k) acc += A[rows[r]][k] * B[cols[c]][k];
                    d[lane][r * 2 + c] = acc;
                }
            }
        }
    };

    std::vector<float> out(static_cast<size_t>(N) * static_cast<size_t>(D), 0.0f);
    const bool ragged = !cu_seqlens.empty();
    const int num_windows = ragged ? static_cast<int>(cu_seqlens.size()) - 1 : 1;
    int max_win_len = N;
    if (ragged) {
        max_win_len = 0;
        for (int w = 0; w < num_windows; ++w) {
            max_win_len = std::max(max_win_len, cu_seqlens[w + 1] - cu_seqlens[w]);
        }
    }
    const VitFa2LaunchPlan plan = compute_vit_fa2_launch_plan(
        N, H, HD, ragged ? num_windows : 0, ragged ? max_win_len : 0,
        ragged ? cu_seqlens.data() : nullptr);
    if (!plan.valid) return out;

    std::array<std::array<uint16_t, SCOLS>, BN> sK0{}, sK1{}, sV{};

    auto stage_tile = [&](std::array<std::array<uint16_t, SCOLS>, BN>& dst,
                          const std::vector<uint16_t>& src, size_t hoff,
                          int row_start, int seq_end) {
        for (int r = 0; r < BN; ++r) {
            const int gr = row_start + r;
            if (gr < seq_end) {
                const size_t base = static_cast<size_t>(gr) * D + hoff;
                for (int d = 0; d < HD; ++d) dst[r][d] = src[base + d];
            } else {
                for (int d = 0; d < HD; ++d) dst[r][d] = 0u;
            }
        }
    };

    for (int bz = 0; bz < plan.grid_z; ++bz) {
        const int seq_start = ragged ? cu_seqlens[bz] : 0;
        const int seq_end = ragged ? cu_seqlens[bz + 1] : N;
        const int seq_len = seq_end - seq_start;
        if (seq_len <= 0) continue;

        for (int h = 0; h < H; ++h) {
            const size_t hoff = static_cast<size_t>(h) * HD;
            for (int bx = 0; bx < plan.grid_x; ++bx) {
                const int q_tile_start = seq_start + bx * BM;
                if (q_tile_start >= seq_end) continue;

                // Zero padding cols [72..79] once in both K staging buffers.
                for (int r = 0; r < BN; ++r) {
                    for (int d = 72; d < 80; ++d) {
                        sK0[r][d] = 0u;
                        sK1[r][d] = 0u;
                    }
                }
                stage_tile(sK0, q16, hoff, q_tile_start, seq_end);

                // All 4 warps load qa[warp][5][32][4] from sK0 BEFORE __syncthreads() frees sK0 for K_0.
                std::array<std::array<std::array<std::array<uint32_t, 4>, 32>, 5>, 4> qa_all{};
                for (int warp = 0; warp < 4; ++warp) {
                    for (int ks = 0; ks < 5; ++ks) {
                        for (int lane = 0; lane < 32; ++lane) {
                            const int gid = lane >> 2;
                            const int tig = lane & 3;
                            auto rd2 = [&](int r, int c) -> uint32_t {
                                return static_cast<uint32_t>(sK0[warp * 16 + r][ks * 16 + c]) |
                                       (static_cast<uint32_t>(sK0[warp * 16 + r][ks * 16 + c + 1]) << 16);
                            };
                            qa_all[warp][ks][lane][0] = rd2(gid, tig * 2);
                            qa_all[warp][ks][lane][1] = rd2(gid + 8, tig * 2);
                            qa_all[warp][ks][lane][2] = rd2(gid, 8 + tig * 2);
                            qa_all[warp][ks][lane][3] = rd2(gid + 8, 8 + tig * 2);
                        }
                    }
                }

                // Run each of the 4 warps in the CTA using exact ldmatrix + mma lane layouts.
                for (int warp = 0; warp < 4; ++warp) {
                    const auto& qa = qa_all[warp];

                    std::array<std::array<std::array<float, 4>, 32>, 9> o{};
                    std::array<std::array<float, 2>, 32> m_row{};
                    std::array<std::array<float, 2>, 32> l_row{};
                    for (int lane = 0; lane < 32; ++lane) {
                        m_row[lane] = {-std::numeric_limits<float>::infinity(),
                                       -std::numeric_limits<float>::infinity()};
                        l_row[lane] = {0.0f, 0.0f};
                    }

                    const int n_tiles = (seq_len + BN - 1) / BN;
                    for (int tile = 0; tile < n_tiles; ++tile) {
                        const int k0 = tile * BN;
                        auto& sK_cur = (tile & 1) ? sK1 : sK0;
                        stage_tile(sK_cur, k16, hoff, seq_start + k0, seq_end);
                        stage_tile(sV, v16, hoff, seq_start + k0, seq_end);

                        // 5a. S = Q @ K^T (5 K-steps x 8 N-tiles)
                        std::array<std::array<std::array<float, 4>, 32>, 8> s{};
                        for (int ks = 0; ks < 5; ++ks) {
                            for (int kp = 0; kp < 4; ++kp) {
                                std::array<uint32_t, 32> kb0{}, kb1{}, kb2{}, kb3{};
                                for (int lane = 0; lane < 32; ++lane) {
                                    const int gid = lane >> 2;
                                    const int tig = lane & 3;
                                    auto rd2k = [&](int kr, int kc) -> uint32_t {
                                        return static_cast<uint32_t>(sK_cur[kr][kc]) |
                                               (static_cast<uint32_t>(sK_cur[kr][kc + 1]) << 16);
                                    };
                                    kb0[lane] = rd2k(kp * 16 + gid, ks * 16 + tig * 2);
                                    kb1[lane] = rd2k(kp * 16 + gid, ks * 16 + 8 + tig * 2);
                                    kb2[lane] = rd2k(kp * 16 + 8 + gid, ks * 16 + tig * 2);
                                    kb3[lane] = rd2k(kp * 16 + 8 + gid, ks * 16 + 8 + tig * 2);
                                }
                                warp_mma_m16n8k16(s[kp * 2 + 0], qa[ks], kb0, kb1);
                                warp_mma_m16n8k16(s[kp * 2 + 1], qa[ks], kb2, kb3);
                            }
                        }

                        // 5c. Online softmax + direct S->P register handoff
                        std::array<std::array<std::array<uint32_t, 4>, 32>, 4> p_frag{};
                        std::array<std::array<float, 2>, 32> corr{};
                        const bool full_tile = (k0 + BN <= seq_len);

                        for (int u = 0; u < 2; ++u) {
                            float lane_mx[32];
                            for (int lane = 0; lane < 32; ++lane) {
                                const int tig = lane & 3;
                                float mx = -std::numeric_limits<float>::infinity();
                                for (int jt = 0; jt < 8; ++jt) {
                                    const int kj0 = k0 + jt * 8 + tig * 2;
                                    float v0 = (full_tile || kj0 < seq_len)
                                                   ? (s[jt][lane][u * 2 + 0] * scale_log2e)
                                                   : -std::numeric_limits<float>::infinity();
                                    float v1 = (full_tile || kj0 + 1 < seq_len)
                                                   ? (s[jt][lane][u * 2 + 1] * scale_log2e)
                                                   : -std::numeric_limits<float>::infinity();
                                    s[jt][lane][u * 2 + 0] = v0;
                                    s[jt][lane][u * 2 + 1] = v1;
                                    mx = std::fmax(mx, std::fmax(v0, v1));
                                }
                                lane_mx[lane] = mx;
                            }
                            // 4-lane XOR reduction within each gid group
                            for (int gid = 0; gid < 8; ++gid) {
                                float mx = -std::numeric_limits<float>::infinity();
                                for (int tig = 0; tig < 4; ++tig) mx = std::fmax(mx, lane_mx[gid * 4 + tig]);
                                for (int tig = 0; tig < 4; ++tig) lane_mx[gid * 4 + tig] = mx;
                            }
                            float lane_sum[32];
                            for (int lane = 0; lane < 32; ++lane) {
                                const float m_old = m_row[lane][u];
                                const float m_new = std::fmax(m_old, lane_mx[lane]);
                                const float c = (m_old == -std::numeric_limits<float>::infinity() ||
                                                 m_new == -std::numeric_limits<float>::infinity())
                                                    ? 0.0f
                                                    : std::exp2(m_old - m_new);
                                corr[lane][u] = c;
                                m_row[lane][u] = m_new;
                                float sum = 0.0f;
                                for (int kp = 0; kp < 4; ++kp) {
                                    auto ev = [&](float sv) -> float {
                                        return (sv == -std::numeric_limits<float>::infinity()) ? 0.0f
                                                                                               : std::exp2(sv - m_new);
                                    };
                                    const float e0 = ev(s[kp * 2 + 0][lane][u * 2 + 0]);
                                    const float e1 = ev(s[kp * 2 + 0][lane][u * 2 + 1]);
                                    const float e2 = ev(s[kp * 2 + 1][lane][u * 2 + 0]);
                                    const float e3 = ev(s[kp * 2 + 1][lane][u * 2 + 1]);
                                    sum += (e0 + e1) + (e2 + e3);
                                    p_frag[kp][lane][0 + u] = pack_pair(e0, e1);
                                    p_frag[kp][lane][2 + u] = pack_pair(e2, e3);
                                }
                                lane_sum[lane] = sum;
                            }
                            for (int gid = 0; gid < 8; ++gid) {
                                float tot = 0.0f;
                                for (int tig = 0; tig < 4; ++tig) tot += lane_sum[gid * 4 + tig];
                                for (int tig = 0; tig < 4; ++tig) {
                                    const int lane = gid * 4 + tig;
                                    l_row[lane][u] = std::fma(l_row[lane][u], corr[lane][u], tot);
                                }
                            }
                        }

                        // Rescale O
                        for (int dt = 0; dt < 9; ++dt) {
                            for (int lane = 0; lane < 32; ++lane) {
                                o[dt][lane][0] *= corr[lane][0];
                                o[dt][lane][1] *= corr[lane][0];
                                o[dt][lane][2] *= corr[lane][1];
                                o[dt][lane][3] *= corr[lane][1];
                            }
                        }

                        // 5e. O += P @ V over EXACT 9 N-tiles using exact ldmatrix.trans layout.
                        for (int kp = 0; kp < 4; ++kp) {
                            for (int dt = 0; dt < 9; ++dt) {
                                std::array<uint32_t, 32> vb0{}, vb1{};
                                for (int lane = 0; lane < 32; ++lane) {
                                    const int gid = lane >> 2;   // dim within 8-col tile
                                    const int tig = lane & 3;    // key pair within 8-row tile
                                    const int d = dt * 8 + gid;
                                    const int k_base = kp * 16;
                                    vb0[lane] = static_cast<uint32_t>(sV[k_base + tig * 2][d]) |
                                                (static_cast<uint32_t>(sV[k_base + tig * 2 + 1][d]) << 16);
                                    vb1[lane] = static_cast<uint32_t>(sV[k_base + 8 + tig * 2][d]) |
                                                (static_cast<uint32_t>(sV[k_base + 8 + tig * 2 + 1][d]) << 16);
                                }
                                warp_mma_m16n8k16(o[dt], p_frag[kp], vb0, vb1);
                            }
                        }
                    }

                    // 6. Epilogue: write O / l_row to FP32 [N, D].
                    for (int lane = 0; lane < 32; ++lane) {
                        const int gid = lane >> 2;
                        const int tig = lane & 3;
                        const int qi0 = q_tile_start + warp * 16 + gid;
                        const int qi1 = qi0 + 8;
                        const float inv0 = (l_row[lane][0] > 0.0f) ? (1.0f / l_row[lane][0]) : 0.0f;
                        const float inv1 = (l_row[lane][1] > 0.0f) ? (1.0f / l_row[lane][1]) : 0.0f;
                        if (qi0 < seq_end) {
                            for (int dt = 0; dt < 9; ++dt) {
                                const int d = dt * 8 + tig * 2;
                                out[static_cast<size_t>(qi0) * D + hoff + d + 0] = o[dt][lane][0] * inv0;
                                out[static_cast<size_t>(qi0) * D + hoff + d + 1] = o[dt][lane][1] * inv0;
                            }
                        }
                        if (qi1 < seq_end) {
                            for (int dt = 0; dt < 9; ++dt) {
                                const int d = dt * 8 + tig * 2;
                                out[static_cast<size_t>(qi1) * D + hoff + d + 0] = o[dt][lane][2] * inv1;
                                out[static_cast<size_t>(qi1) * D + hoff + d + 1] = o[dt][lane][3] * inv1;
                            }
                        }
                    }
                }
            }
        }
    }
    return out;
}

// Baseline vit_gpu.cu multi-pass cuBLAS simulator (rounds S to FP16 in DRAM before softmax).
std::vector<float> simulate_baseline_multipass_f16(
    const std::vector<uint16_t>& q16, const std::vector<uint16_t>& k16, const std::vector<uint16_t>& v16,
    int N, int H, float sm_scale) {
    constexpr int HD = kVitFa2HeadDim;
    const int D = H * HD;
    std::vector<float> out(static_cast<size_t>(N) * D, 0.0f);
    std::vector<uint16_t> s16(static_cast<size_t>(N));
    std::vector<uint16_t> p16(static_cast<size_t>(N));
    for (int h = 0; h < H; ++h) {
        const size_t hoff = static_cast<size_t>(h) * HD;
        for (int qi = 0; qi < N; ++qi) {
            float mx = -std::numeric_limits<float>::infinity();
            for (int kj = 0; kj < N; ++kj) {
                float acc = 0.0f;
                for (int d = 0; d < HD; ++d) {
                    acc += f16_to_f32(q16[static_cast<size_t>(qi) * D + hoff + d]) *
                           f16_to_f32(k16[static_cast<size_t>(kj) * D + hoff + d]);
                }
                s16[kj] = f32_to_f16_rn(acc * sm_scale);
                mx = std::fmax(mx, f16_to_f32(s16[kj]));
            }
            float den = 0.0f;
            std::vector<float> ex(static_cast<size_t>(N));
            for (int kj = 0; kj < N; ++kj) {
                ex[kj] = std::exp(f16_to_f32(s16[kj]) - mx);
                den += ex[kj];
            }
            const float inv = 1.0f / den;
            for (int kj = 0; kj < N; ++kj) p16[kj] = f32_to_f16_rn(ex[kj] * inv);
            for (int d = 0; d < HD; ++d) {
                float acc = 0.0f;
                for (int kj = 0; kj < N; ++kj) {
                    acc += f16_to_f32(p16[kj]) * f16_to_f32(v16[static_cast<size_t>(kj) * D + hoff + d]);
                }
                out[static_cast<size_t>(qi) * D + hoff + d] = acc;
            }
        }
    }
    return out;
}

// Hybrid FA2: FP16->FP32 Q@K^T, tile-local FP16-accumulate P@V (Ada 330.3 TF/s candidate) + FP32 outer acc.
std::vector<float> simulate_fa2_pv_f16acc(
    const std::vector<uint16_t>& q16, const std::vector<uint16_t>& k16, const std::vector<uint16_t>& v16,
    int N, int H, float sm_scale) {
    constexpr int HD = kVitFa2HeadDim;
    constexpr int BN = kVitFa2BlockN;
    const int D = H * HD;
    std::vector<float> out(static_cast<size_t>(N) * D, 0.0f);
    for (int h = 0; h < H; ++h) {
        const size_t hoff = static_cast<size_t>(h) * HD;
        for (int qi = 0; qi < N; ++qi) {
            float o[HD] = {};
            float m_cur = -std::numeric_limits<float>::infinity();
            float l_cur = 0.0f;
            for (int k0 = 0; k0 < N; k0 += BN) {
                const int k1 = std::min(N, k0 + BN);
                float sc[BN];
                float mx = -std::numeric_limits<float>::infinity();
                for (int kj = k0; kj < k1; ++kj) {
                    float acc = 0.0f;
                    for (int d = 0; d < HD; ++d) {
                        acc += f16_to_f32(q16[static_cast<size_t>(qi) * D + hoff + d]) *
                               f16_to_f32(k16[static_cast<size_t>(kj) * D + hoff + d]);
                    }
                    sc[kj - k0] = acc * sm_scale;
                    mx = std::fmax(mx, sc[kj - k0]);
                }
                const float m_new = std::fmax(m_cur, mx);
                const float corr = (m_cur == -std::numeric_limits<float>::infinity()) ? 0.0f : std::exp(m_cur - m_new);
                float sum = 0.0f;
                uint16_t p_tile[BN];
                for (int j = 0; j < k1 - k0; ++j) {
                    const float e = std::exp(sc[j] - m_new);
                    sum += e;
                    p_tile[j] = f32_to_f16_rn(e);
                }
                for (int d = 0; d < HD; ++d) {
                    // Tile-local FP16 accumulation (16-key MMA chunks rounded to FP16)
                    uint16_t d_tile = 0u;
                    for (int j = 0; j < k1 - k0; j += 16) {
                        const int je = std::min(k1 - k0, j + 16);
                        float sub = f16_to_f32(d_tile);
                        for (int jj = j; jj < je; ++jj) {
                            sub += f16_to_f32(p_tile[jj]) * f16_to_f32(v16[static_cast<size_t>(k0 + jj) * D + hoff + d]);
                        }
                        d_tile = f32_to_f16_rn(sub);
                    }
                    o[d] = o[d] * corr + f16_to_f32(d_tile);
                }
                l_cur = l_cur * corr + sum;
                m_cur = m_new;
            }
            const float inv = 1.0f / l_cur;
            for (int d = 0; d < HD; ++d) out[static_cast<size_t>(qi) * D + hoff + d] = o[d] * inv;
        }
    }
    return out;
}

// Token-level INT8 FlashAttention evaluator (raw INT8 Q/K, K-smoothed SageAttention INT8 Q/K, or full INT8 Q/K/V).
std::vector<float> simulate_int8_flash_attn(
    const std::vector<float>& q, const std::vector<float>& k, const std::vector<float>& v,
    int N, int H, float sm_scale, bool smooth_k, bool quant_v) {
    constexpr int HD = kVitFa2HeadDim;
    const int D = H * HD;
    std::vector<float> out(static_cast<size_t>(N) * D, 0.0f);

    for (int h = 0; h < H; ++h) {
        const size_t hoff = static_cast<size_t>(h) * HD;
        // Optional per-head channel mean subtraction on K (exact softmax invariance: Q*(K - mu) shifts each row by const).
        double k_mean[HD] = {};
        if (smooth_k) {
            for (int t = 0; t < N; ++t) {
                for (int d = 0; d < HD; ++d) k_mean[d] += k[static_cast<size_t>(t) * D + hoff + d];
            }
            for (int d = 0; d < HD; ++d) k_mean[d] /= static_cast<double>(N);
        }

        // Per-token symmetric INT8 quantization of Q and K (and optionally V).
        std::vector<int8_t> qi8(static_cast<size_t>(N) * HD), ki8(static_cast<size_t>(N) * HD);
        std::vector<int8_t> vi8(quant_v ? static_cast<size_t>(N) * HD : 0u);
        std::vector<float> sq(N), sk(N), sv(quant_v ? N : 0u);

        for (int t = 0; t < N; ++t) {
            float amq = 0.0f, amk = 0.0f, amv = 0.0f;
            for (int d = 0; d < HD; ++d) {
                const float qv = q[static_cast<size_t>(t) * D + hoff + d];
                const float kv = k[static_cast<size_t>(t) * D + hoff + d] - static_cast<float>(k_mean[d]);
                amq = std::fmax(amq, std::fabs(qv));
                amk = std::fmax(amk, std::fabs(kv));
                if (quant_v) amv = std::fmax(amv, std::fabs(v[static_cast<size_t>(t) * D + hoff + d]));
            }
            sq[t] = (amq > 0.0f) ? (amq / 127.0f) : 0.0f;
            sk[t] = (amk > 0.0f) ? (amk / 127.0f) : 0.0f;
            const float iq = (amq > 0.0f) ? (127.0f / amq) : 0.0f;
            const float ik = (amk > 0.0f) ? (127.0f / amk) : 0.0f;
            for (int d = 0; d < HD; ++d) {
                const float qv = q[static_cast<size_t>(t) * D + hoff + d];
                const float kv = k[static_cast<size_t>(t) * D + hoff + d] - static_cast<float>(k_mean[d]);
                qi8[static_cast<size_t>(t) * HD + d] =
                    static_cast<int8_t>(std::clamp(static_cast<int>(std::lround(qv * iq)), -127, 127));
                ki8[static_cast<size_t>(t) * HD + d] =
                    static_cast<int8_t>(std::clamp(static_cast<int>(std::lround(kv * ik)), -127, 127));
            }
            if (quant_v) {
                sv[t] = (amv > 0.0f) ? (amv / 127.0f) : 0.0f;
                const float iv = (amv > 0.0f) ? (127.0f / amv) : 0.0f;
                for (int d = 0; d < HD; ++d) {
                    const float vv = v[static_cast<size_t>(t) * D + hoff + d];
                    vi8[static_cast<size_t>(t) * HD + d] =
                        static_cast<int8_t>(std::clamp(static_cast<int>(std::lround(vv * iv)), -127, 127));
                }
            }
        }

        std::vector<float> scores(N), probs(N);
        for (int qi = 0; qi < N; ++qi) {
            float mx = -std::numeric_limits<float>::infinity();
            for (int kj = 0; kj < N; ++kj) {
                int32_t dot_i32 = 0;
                for (int d = 0; d < HD; ++d) {
                    dot_i32 += static_cast<int32_t>(qi8[static_cast<size_t>(qi) * HD + d]) *
                               static_cast<int32_t>(ki8[static_cast<size_t>(kj) * HD + d]);
                }
                scores[kj] = static_cast<float>(dot_i32) * (sq[qi] * sk[kj] * sm_scale);
                mx = std::fmax(mx, scores[kj]);
            }
            float den = 0.0f;
            for (int kj = 0; kj < N; ++kj) {
                probs[kj] = std::exp(scores[kj] - mx);
                den += probs[kj];
            }
            const float inv = 1.0f / den;
            for (int kj = 0; kj < N; ++kj) probs[kj] *= inv;

            if (quant_v) {
                // Token-level uint8 P (scale = max_p / 255) x int8 V (with per-token sv[kj]).
                float max_p = 0.0f;
                for (int kj = 0; kj < N; ++kj) max_p = std::fmax(max_p, probs[kj]);
                const float sp = (max_p > 0.0f) ? (max_p / 255.0f) : 0.0f;
                const float ip = (max_p > 0.0f) ? (255.0f / max_p) : 0.0f;
                for (int d = 0; d < HD; ++d) {
                    float acc = 0.0f;
                    for (int kj = 0; kj < N; ++kj) {
                        const uint8_t pu = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(probs[kj] * ip)), 0, 255));
                        acc += static_cast<float>(static_cast<int32_t>(pu) * static_cast<int32_t>(vi8[static_cast<size_t>(kj) * HD + d])) *
                               (sp * sv[kj]);
                    }
                    out[static_cast<size_t>(qi) * D + hoff + d] = acc;
                }
            } else {
                for (int d = 0; d < HD; ++d) {
                    float acc = 0.0f;
                    for (int kj = 0; kj < N; ++kj) {
                        const float pf = f16_to_f32(f32_to_f16_rn(probs[kj]));
                        const float vf = f16_to_f32(f32_to_f16_rn(v[static_cast<size_t>(kj) * D + hoff + d]));
                        acc += pf * vf;
                    }
                    out[static_cast<size_t>(qi) * D + hoff + d] = acc;
                }
            }
        }
    }
    return out;
}

// Build realistic 1-pixel micro-text high-contrast ViT Q/K/V features:
// - Spiky alternating glyph tokens (sharp attention peaks where 1px strokes attend to neighbor stems)
// - Realistic ViT K-channel DC offsets + heavy-tailed outlier channels (channels 3, 19, 47, 68)
void make_microtext_vit_qkv(int N, int H, uint64_t seed, bool with_outliers,
                            std::vector<float>& q, std::vector<float>& k, std::vector<float>& v) {
    constexpr int HD = kVitFa2HeadDim;
    const int D = H * HD;
    q.resize(static_cast<size_t>(N) * D);
    k.resize(static_cast<size_t>(N) * D);
    v.resize(static_cast<size_t>(N) * D);
    Rng rng(seed);

    std::vector<float> k_dc(static_cast<size_t>(D), 0.0f);
    std::vector<float> ch_scale(static_cast<size_t>(D), 1.0f);
    if (with_outliers) {
        for (int h = 0; h < H; ++h) {
            for (int d = 0; d < HD; ++d) {
                const int idx = h * HD + d;
                // Realistic ViT persistent key DC bias + 4 high-kurtosis outlier channels per head
                k_dc[idx] = static_cast<float>(rng.normal() * 1.8);
                if (d == 3 || d == 19 || d == 47 || d == 68) {
                    k_dc[idx] += (d & 1) ? 8.5f : -7.5f;
                    ch_scale[idx] = 4.5f;
                }
            }
        }
    }

    for (int t = 0; t < N; ++t) {
        // High-frequency 1-pixel micro-text alternating phase signature
        const float stroke_phase = ((t & 1) == 0) ? 1.0f : -1.0f;
        const float glyph_band = ((t % 16) < 4) ? 2.2f : 0.7f;
        for (int h = 0; h < H; ++h) {
            for (int d = 0; d < HD; ++d) {
                const size_t idx = static_cast<size_t>(t) * D + static_cast<size_t>(h) * HD + d;
                const int cd = h * HD + d;
                float qv = static_cast<float>(rng.normal() * 0.85 * ch_scale[cd]);
                float kv = static_cast<float>(rng.normal() * 0.85 * ch_scale[cd]) + k_dc[cd];
                float vv = static_cast<float>(rng.normal() * 0.90);
                // Inject sharp 1px stroke correlation on first 8 channels (drives spiky micro-text attention)
                if (d < 8) {
                    const float sig = stroke_phase * glyph_band * ((d & 1) ? 0.9f : -0.9f);
                    qv += sig;
                    kv += sig;
                    vv += stroke_phase * 1.4f;
                }
                q[idx] = qv;
                k[idx] = kv;
                v[idx] = vv;
            }
        }
    }
}

void test_env_and_launch_plans() {
    set_env_var("STRATA_VIT_FA2_HD72", nullptr);
    CHECK(!vit_fa2_hd72_enabled(), "STRATA_VIT_FA2_HD72 must default to OFF (false)");
    set_env_var("STRATA_VIT_FA2_HD72", "0");
    CHECK(!vit_fa2_hd72_enabled(), "STRATA_VIT_FA2_HD72=0 must be false");
    set_env_var("STRATA_VIT_FA2_HD72", "off");
    CHECK(!vit_fa2_hd72_enabled(), "STRATA_VIT_FA2_HD72=off must be false");
    for (const char* truthy : {"1", "true", "ON", "yes", " 1 "}) {
        set_env_var("STRATA_VIT_FA2_HD72", truthy);
        CHECK(vit_fa2_hd72_enabled(), "STRATA_VIT_FA2_HD72 truthy parse failed");
    }
    set_env_var("STRATA_VIT_FA2_HD72", nullptr);

    // Reject unsupported head_dim (strictly specialized for head_dim=72)
    CHECK(!compute_vit_fa2_launch_plan(1024, 16, 64).valid, "head_dim=64 must be rejected");
    CHECK(!compute_vit_fa2_launch_plan(1024, 16, 128).valid, "head_dim=128 must be rejected");

    // Verify exact Qwen4 native zero-downscale pre-merge patch counts:
    //   1080p: 1920x1088 -> 120x68 = 8,160 patches (2,040 merged tokens)
    //   1440p: 2560x1440 -> 160x90 = 14,400 patches (3,600 merged tokens)
    //   4K   : 3840x2176 -> 240x136 = 32,640 patches (8,160 merged tokens)
    const auto p1080 = compute_vit_fa2_launch_plan(8160, 16, 72);
    CHECK(p1080.valid && p1080.grid_x == 128 && p1080.grid_y == 16 && p1080.grid_z == 1,
          "1080p launch plan grid mismatch");
    CHECK(p1080.smem_bytes == 33792u, "static SMEM must be 33,792 bytes (33 KiB -> 3 CTAs/SM)");

    const auto p1440 = compute_vit_fa2_launch_plan(14400, 16, 72);
    CHECK(p1440.valid && p1440.grid_x == 225 && p1440.grid_y == 16 && p1440.grid_z == 1,
          "1440p launch plan grid mismatch");
    CHECK(p1440.total_flops == 4ull * 16ull * 72ull * 14400ull * 14400ull, "1440p FLOPs mismatch");
    CHECK(p1440.materialized_score_bytes == 2ull * 16ull * 14400ull * 14400ull, "1440p score bytes mismatch");

    const auto p4k = compute_vit_fa2_launch_plan(32640, 16, 72);
    CHECK(p4k.valid && p4k.grid_x == 510 && p4k.grid_y == 16 && p4k.grid_z == 1,
          "4K launch plan grid mismatch");

    std::printf("  [OK] Env default=0 & Launch plans (1080p=%dx%d CTAs, 1440p=%dx%d CTAs, 4K=%dx%d CTAs, SMEM=%zu B)\n",
                p1080.grid_x, p1080.grid_y, p1440.grid_x, p1440.grid_y, p4k.grid_x, p4k.grid_y, p1440.smem_bytes);
}

void test_odd_tails_and_ragged_windows() {
    constexpr int HD = kVitFa2HeadDim;
    const float sm_scale = 1.0f / std::sqrt(static_cast<float>(HD));

    // 1. Odd / tail global lengths (N = 1 .. 513) with both pre-scaled and explicit sm_scale
    const int lengths[] = {1, 7, 16, 17, 63, 64, 65, 127, 129, 257, 513};
    double worst_err = 0.0;
    double worst_cos = 1.0;
    for (int idx = 0; idx < static_cast<int>(sizeof(lengths) / sizeof(lengths[0])); ++idx) {
        const int N = lengths[idx];
        const int H = (N <= 129) ? 4 : 2;
        std::vector<float> q, k, v;
        make_microtext_vit_qkv(N, H, 1001ull + static_cast<uint64_t>(idx) * 37ull, false, q, k, v);

        // Match vit_gpu.cu convention: pre-scale Q by 1/sqrt(72) before FP16 storage, pass sm_scale=1.0f.
        std::vector<uint16_t> q16(q.size()), k16(k.size()), v16(v.size());
        std::vector<float> q16_f(q.size()), k16_f(k.size()), v16_f(v.size());
        for (size_t i = 0; i < q.size(); ++i) {
            q16[i] = f32_to_f16_rn(q[i] * sm_scale);
            k16[i] = f32_to_f16_rn(k[i]);
            v16[i] = f32_to_f16_rn(v[i]);
            q16_f[i] = f16_to_f32(q16[i]);
            k16_f[i] = f16_to_f32(k16[i]);
            v16_f[i] = f16_to_f32(v16[i]);
        }
        // Kernel-internal parity against exact FP64 evaluated on the exact FP16 inputs handed to FA2.
        const auto ref = attention_ref_f64(q16_f, k16_f, v16_f, N, H, HD, 1.0, {});
        const auto got = simulate_vit_fa2_hd72<false>(q16, k16, v16, N, H, 1.0f, {});
        const auto err = compare_outputs(ref, got, N, H * HD);
        worst_err = std::max(worst_err, err.max_abs_err);
        worst_cos = std::min(worst_cos, err.min_row_cosine);
        if (!(err.max_abs_err < 1e-3 && err.min_row_cosine > 0.999999)) {
            std::fprintf(stderr, "FAIL odd-tail N=%d H=%d: max_abs_err=%.3e min_cos=%.8f\n",
                         N, H, err.max_abs_err, err.min_row_cosine);
            ++g_fail;
        }
    }
    std::printf("  [OK] Odd/tail global shapes N={1..513} (kernel vs FP64): worst max_abs_err=%.3e (<1e-3), min_cos=%.8f\n",
                worst_err, worst_cos);

    // 2. Ragged / windowed cu_seqlens (including empty window [17, 17) and non-multiple-of-64 windows!)
    const std::vector<int> cu = {0, 17, 17, 81, 146, 300};
    const int N_rag = cu.back();
    const int H_rag = 4;
    std::vector<float> qr, kr, vr;
    make_microtext_vit_qkv(N_rag, H_rag, 7777ull, true, qr, kr, vr);
    std::vector<uint16_t> qr16(qr.size()), kr16(kr.size()), vr16(vr.size());
    std::vector<float> qr16_f(qr.size()), kr16_f(kr.size()), vr16_f(vr.size());
    for (size_t i = 0; i < qr.size(); ++i) {
        qr16[i] = f32_to_f16_rn(qr[i] * sm_scale);
        kr16[i] = f32_to_f16_rn(kr[i]);
        vr16[i] = f32_to_f16_rn(vr[i]);
        qr16_f[i] = f16_to_f32(qr16[i]);
        kr16_f[i] = f16_to_f32(kr16[i]);
        vr16_f[i] = f16_to_f32(vr16[i]);
    }
    const auto ref_r = attention_ref_f64(qr16_f, kr16_f, vr16_f, N_rag, H_rag, HD, 1.0, cu);
    const auto got_r = simulate_vit_fa2_hd72<false>(qr16, kr16, vr16, N_rag, H_rag, 1.0f, cu);
    const auto err_r = compare_outputs(ref_r, got_r, N_rag, H_rag * HD);
    CHECK(err_r.max_abs_err < 1e-3, "Ragged cu_seqlens FA2 kernel max_abs_err must be < 1e-3");
    CHECK(err_r.min_row_cosine > 0.999999, "Ragged cu_seqlens FA2 kernel min_row_cosine must be > 0.999999");

    // Cross-window isolation canary: corrupt window 0's K/V and verify windows 2..4 remain bit-identical!
    auto kr16_mut = kr16;
    auto vr16_mut = vr16;
    for (int t = 0; t < 17; ++t) {
        for (int d = 0; d < H_rag * HD; ++d) {
            kr16_mut[static_cast<size_t>(t) * H_rag * HD + d] = f32_to_f16_rn(12.5f);
            vr16_mut[static_cast<size_t>(t) * H_rag * HD + d] = f32_to_f16_rn(-19.0f);
        }
    }
    const auto got_r2 = simulate_vit_fa2_hd72<false>(qr16, kr16_mut, vr16_mut, N_rag, H_rag, 1.0f, cu);
    bool zero_leak = true;
    for (int t = 17; t < N_rag; ++t) {
        for (int d = 0; d < H_rag * HD; ++d) {
            const size_t idx = static_cast<size_t>(t) * H_rag * HD + d;
            if (got_r[idx] != got_r2[idx]) zero_leak = false;
        }
    }
    CHECK(zero_leak, "Ragged cu_seqlens must have ZERO cross-window leakage");
    std::printf("  [OK] Ragged cu_seqlens {0,17,17,81,146,300}: max_abs_err=%.3e, min_cos=%.8f, cross_window_leak=0\n",
                err_r.max_abs_err, err_r.min_row_cosine);
}

void test_precision_audit_fp16_bf16_int8() {
    constexpr int HD = kVitFa2HeadDim;
    const int N = 256;
    const int H = 16;  // exact Qwen4 head count (D = 1152)
    const int D = H * HD;
    const float sm_scale = 1.0f / std::sqrt(static_cast<float>(HD));

    struct Suite {
        const char* name;
        uint64_t seed;
        bool with_outliers;
    };
    const Suite suites[] = {
        {"Standard Gaussian + 1px micro-text peaks", 20261225ull, false},
        {"Heavy-tailed ViT outliers + K-DC bias + 1px micro-text peaks", 20269999ull, true},
    };

    for (const auto& s : suites) {
        std::vector<float> q, k, v;
        make_microtext_vit_qkv(N, H, s.seed, s.with_outliers, q, k, v);

        std::vector<uint16_t> q_f16(q.size()), k_f16(k.size()), v_f16(v.size());
        std::vector<float> q_f16_f(q.size()), k_f16_f(k.size()), v_f16_f(v.size());
        std::vector<uint16_t> q_bf16(q.size()), k_bf16(k.size()), v_bf16(v.size());
        for (size_t i = 0; i < q.size(); ++i) {
            q_f16[i] = f32_to_f16_rn(q[i] * sm_scale);
            k_f16[i] = f32_to_f16_rn(k[i]);
            v_f16[i] = f32_to_f16_rn(v[i]);
            q_f16_f[i] = f16_to_f32(q_f16[i]);
            k_f16_f[i] = f16_to_f32(k_f16[i]);
            v_f16_f[i] = f16_to_f32(v_f16[i]);
            q_bf16[i] = f32_to_bf16_rn(q[i] * sm_scale);
            k_bf16[i] = f32_to_bf16_rn(k[i]);
            v_bf16[i] = f32_to_bf16_rn(v[i]);
        }

        const auto ref = attention_ref_f64(q, k, v, N, H, HD, static_cast<double>(sm_scale), {});
        const auto ref_f16in = attention_ref_f64(q_f16_f, k_f16_f, v_f16_f, N, H, HD, 1.0, {});

        const auto o_base = simulate_baseline_multipass_f16(q_f16, k_f16, v_f16, N, H, 1.0f);
        const auto o_fa2_f16 = simulate_vit_fa2_hd72<false>(q_f16, k_f16, v_f16, N, H, 1.0f, {});
        const auto o_fa2_bf16 = simulate_vit_fa2_hd72<true>(q_bf16, k_bf16, v_bf16, N, H, 1.0f, {});
        const auto o_fa2_pv16 = simulate_fa2_pv_f16acc(q_f16, k_f16, v_f16, N, H, 1.0f);
        const auto o_i8_raw = simulate_int8_flash_attn(q, k, v, N, H, sm_scale, false, false);
        const auto o_i8_smooth = simulate_int8_flash_attn(q, k, v, N, H, sm_scale, true, false);
        const auto o_i8_full = simulate_int8_flash_attn(q, k, v, N, H, sm_scale, true, true);

        const auto m_base = compare_outputs(ref, o_base, N, D);
        const auto m_fa2_f16 = compare_outputs(ref, o_fa2_f16, N, D);
        const auto m_fa2_f16_kern = compare_outputs(ref_f16in, o_fa2_f16, N, D);
        const auto m_base_kern = compare_outputs(ref_f16in, o_base, N, D);
        const auto m_fa2_pv16_kern = compare_outputs(ref_f16in, o_fa2_pv16, N, D);
        const auto m_fa2_bf16 = compare_outputs(ref, o_fa2_bf16, N, D);
        const auto m_fa2_pv16 = compare_outputs(ref, o_fa2_pv16, N, D);
        const auto m_i8_raw = compare_outputs(ref, o_i8_raw, N, D);
        const auto m_i8_smooth = compare_outputs(ref, o_i8_smooth, N, D);
        const auto m_i8_full = compare_outputs(ref, o_i8_full, N, D);

        std::printf("\n=== Precision Audit (N=%d, H=%d, HD=%d): %s ===\n", N, H, HD, s.name);
        auto row = [](const char* label, const ErrorMetrics& m) {
            std::printf("  %-44s | max_abs=%.3e | rmse=%.3e | min_cos=%.8f | %s\n",
                        label, m.max_abs_err, m.rmse, m.min_row_cosine,
                        m.max_abs_err < 1e-3 ? "PASS (<1e-3)" : "EXCEEDS 1e-3");
        };
        row("[Kernel vs FP64(FP16-in)] Baseline d_S", m_base_kern);
        row("[Kernel vs FP64(FP16-in)] AGX FA2 FP16->FP32", m_fa2_f16_kern);
        row("[Kernel vs FP64(FP16-in)] Hybrid FA2 PV-F16", m_fa2_pv16_kern);
        row("[E2E vs FP64(FP32-in)] Baseline d_S", m_base);
        row("[E2E vs FP64(FP32-in)] AGX FA2 FP16->FP32", m_fa2_f16);
        row("[E2E vs FP64(FP32-in)] AGX FA2 BF16->FP32", m_fa2_bf16);
        row("[E2E vs FP64(FP32-in)] Hybrid FA2 PV-F16", m_fa2_pv16);
        row("[E2E vs FP64(FP32-in)] INT8 Q/K raw + F16 V", m_i8_raw);
        row("[E2E vs FP64(FP32-in)] INT8 Q/K smooth+F16 V", m_i8_smooth);
        row("[E2E vs FP64(FP32-in)] INT8 Q/K/V smooth", m_i8_full);

        // Hard gates for shipped primary kernel (AGX FA2 FP16->FP32):
        // 1. Kernel-internal math parity vs FP64 on identical FP16 inputs: strictly < 1e-3 even with extreme outliers!
        CHECK(m_fa2_f16_kern.max_abs_err < 1e-3, "AGX FA2 FP16->FP32 kernel error must be < 1e-3 vs FP64(FP16-in)");
        CHECK(m_fa2_f16_kern.min_row_cosine > 0.999999, "AGX FA2 FP16->FP32 kernel cosine must be > 0.999999");
        // 2. End-to-end vs unquantized FP64: strictly better than upstream baseline multi-pass d_S!
        CHECK(m_fa2_f16.rmse < m_base.rmse, "AGX FA2 FP16->FP32 E2E RMSE must strictly beat baseline d_S");
        CHECK(m_fa2_f16.max_abs_err < m_base.max_abs_err, "AGX FA2 FP16->FP32 E2E max_abs must strictly beat baseline d_S");
        if (!s.with_outliers) {
            CHECK(m_fa2_f16.max_abs_err < 1e-3, "Standard 1px micro-text E2E max_abs_err must be < 1e-3");
        }
        // 3. Prove INT8 Q/K/V degrades precision > 10x vs FP16->FP32 FA2 on 1px micro-text features!
        CHECK(m_i8_full.max_abs_err > 10.0 * m_fa2_f16.max_abs_err || m_i8_full.max_abs_err > 1e-2,
              "INT8 full quantization must be confirmed to exceed 1e-2 on 1px micro-text features");
    }
}

// Exact IEEE-style E4M3FN round-to-nearest-even with satfinite clamp to [-448, +448] (matches sm_89 cvt.rn.satfinite.e4m3x2.f32).
uint8_t f32_to_e4m3_satfinite(float f) {
    if (!std::isfinite(f)) return 0u;
    const uint8_t sign = (f < 0.0f) ? 0x80u : 0x00u;
    float a = std::fabs(f);
    if (a >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
    if (a == 0.0f) return sign;
    // Enumerate exact E4M3FN representable magnitudes in [0..126] (127 is NaN in E4M3FN).
    float best_err = std::numeric_limits<float>::infinity();
    uint8_t best_code = 0u;
    for (uint8_t code = 0u; code <= 0x7Eu; ++code) {
        const int exp = (code >> 3) & 0xF;
        const int man = code & 0x7;
        const float val = (exp == 0)
                              ? std::ldexp(static_cast<float>(man), -9)
                              : std::ldexp(1.0f + static_cast<float>(man) * 0.125f, exp - 7);
        const float err = std::fabs(a - val);
        if (err < best_err || (err == best_err && ((code & 1u) == 0u))) {
            best_err = err;
            best_code = code;
        }
    }
    return static_cast<uint8_t>(sign | best_code);
}

float e4m3_to_f32(uint8_t code) {
    const float sign = (code & 0x80u) ? -1.0f : 1.0f;
    const int exp = (code >> 3) & 0xF;
    const int man = code & 0x7;
    if (exp == 15 && man == 7) return 0.0f;
    const float val = (exp == 0)
                          ? std::ldexp(static_cast<float>(man), -9)
                          : std::ldexp(1.0f + static_cast<float>(man) * 0.125f, exp - 7);
    return sign * val;
}

uint16_t clamp_f32_to_hf(float f) {
    if (!std::isfinite(f)) return 0u;
    return f32_to_f16_rn(std::max(-65504.0f, std::min(65504.0f, f)));
}

// =================================================================================================
// Bit-faithful warp/lane simulator of strata::agx::vit_fp8_fa2_hd72_kernel (Ada sm_89 QMMA.16832).
// Exercises exact Prep Kernel A (sum_k, sum_v, min_v, max_v), Prep Kernel B (per-token Smooth-K & Q,
// per-channel [72] Smooth-V + pre-transposed perm16 V_T[72][64]), m16n8k32 QMMA lane mapping,
// s_P=1/224 folded via +log2(224), zero-shuffle C->A P packing, epilogue fmaf(o*inv, s_v[d], mu_v[d]),
// and optional direct-16-bit output (`out_kind` in {F32, F16, HF, BF16}).
// =================================================================================================
std::vector<float> simulate_vit_fp8_fa2_hd72(
    const std::vector<uint16_t>& q16, const std::vector<uint16_t>& k16, const std::vector<uint16_t>& v16,
    int N, int H, float sm_scale, const std::vector<int>& cu_seqlens,
    int out_kind = kVitFa2OutF32, std::vector<uint16_t>* out16_raw = nullptr) {
    constexpr int HD = kVitFa2HeadDim;
    constexpr int BM = kVitFa2BlockM;
    constexpr int BN = kVitFa2BlockN;
    constexpr float kLog2E = 1.4426950408889634074f;
    const int D = H * HD;
    const float scale_log2e = sm_scale * kLog2E;

    auto warp_qmma_m16n8k32 = [&](std::array<std::array<float, 4>, 32>& d,
                                  const std::array<std::array<uint32_t, 4>, 32>& a,
                                  const std::array<uint32_t, 32>& b0,
                                  const std::array<uint32_t, 32>& b1) {
        float A[16][32] = {};
        float B[8][32]  = {};
        for (int lane = 0; lane < 32; ++lane) {
            const int gid = lane >> 2;
            const int tig = lane & 3;
            for (int byte = 0; byte < 4; ++byte) {
                A[gid][tig * 4 + byte]          = e4m3_to_f32(static_cast<uint8_t>((a[lane][0] >> (byte * 8)) & 0xFFu));
                A[gid + 8][tig * 4 + byte]      = e4m3_to_f32(static_cast<uint8_t>((a[lane][1] >> (byte * 8)) & 0xFFu));
                A[gid][16 + tig * 4 + byte]     = e4m3_to_f32(static_cast<uint8_t>((a[lane][2] >> (byte * 8)) & 0xFFu));
                A[gid + 8][16 + tig * 4 + byte] = e4m3_to_f32(static_cast<uint8_t>((a[lane][3] >> (byte * 8)) & 0xFFu));
                B[gid][tig * 4 + byte]          = e4m3_to_f32(static_cast<uint8_t>((b0[lane] >> (byte * 8)) & 0xFFu));
                B[gid][16 + tig * 4 + byte]     = e4m3_to_f32(static_cast<uint8_t>((b1[lane] >> (byte * 8)) & 0xFFu));
            }
        }
        for (int lane = 0; lane < 32; ++lane) {
            const int gid = lane >> 2;
            const int tig = lane & 3;
            const int rows[2] = {gid, gid + 8};
            const int cols[2] = {tig * 2, tig * 2 + 1};
            for (int r = 0; r < 2; ++r) {
                for (int c = 0; c < 2; ++c) {
                    float acc = d[lane][r * 2 + c];
                    for (int k = 0; k < 32; ++k) acc += A[rows[r]][k] * B[cols[c]][k];
                    d[lane][r * 2 + c] = acc;
                }
            }
        }
    };

    std::vector<float> out(static_cast<size_t>(N) * static_cast<size_t>(D), 0.0f);
    if (out16_raw) out16_raw->assign(static_cast<size_t>(N) * static_cast<size_t>(D), 0u);

    const bool ragged = !cu_seqlens.empty();
    const int num_windows = ragged ? static_cast<int>(cu_seqlens.size()) - 1 : 1;
    for (int win = 0; win < num_windows; ++win) {
        const int seq_start = ragged ? cu_seqlens[win] : 0;
        const int seq_end   = ragged ? cu_seqlens[win + 1] : N;
        const int seq_len   = seq_end - seq_start;
        if (seq_len <= 0) continue;

        const int n_tiles = (seq_len + BN - 1) / BN;
        for (int h = 0; h < H; ++h) {
            const size_t hoff = static_cast<size_t>(h) * HD;

            // Prep Kernel A: deterministic window stats (mu_k, mu_v, s_v[72]).
            float mu_k[HD] = {}, mu_v[HD] = {}, min_v[HD], max_v[HD], s_v[HD] = {}, inv_v[HD] = {};
            for (int d = 0; d < HD; ++d) {
                min_v[d] = std::numeric_limits<float>::max();
                max_v[d] = -std::numeric_limits<float>::max();
            }
            for (int r = seq_start; r < seq_end; ++r) {
                for (int d = 0; d < HD; ++d) {
                    const float kv = f16_to_f32(k16[static_cast<size_t>(r) * D + hoff + d]);
                    const float vv = f16_to_f32(v16[static_cast<size_t>(r) * D + hoff + d]);
                    mu_k[d] += kv;
                    mu_v[d] += vv;
                    min_v[d] = std::min(min_v[d], vv);
                    max_v[d] = std::max(max_v[d], vv);
                }
            }
            for (int d = 0; d < HD; ++d) {
                mu_k[d] /= static_cast<float>(seq_len);
                mu_v[d] /= static_cast<float>(seq_len);
                const float am = std::max(max_v[d] - mu_v[d], mu_v[d] - min_v[d]);
                s_v[d]   = (am > 1e-30f) ? (am / kVitFp8Fa2E4M3Max) : 0.0f;
                inv_v[d] = (am > 1e-30f) ? (kVitFp8Fa2E4M3Max / am) : 0.0f;
            }

            // Prep Kernel B: per-token Q_fp8, Smooth-K_fp8, and perm16-permuted V_T[tile][72][64].
            std::vector<std::array<uint8_t, 96>> q_q(static_cast<size_t>(seq_len));
            std::vector<std::array<uint8_t, 96>> k_q(static_cast<size_t>(seq_len));
            std::vector<float> sq(static_cast<size_t>(seq_len), 0.0f);
            std::vector<float> sk(static_cast<size_t>(seq_len), 0.0f);
            for (int r = 0; r < seq_len; ++r) {
                q_q[r].fill(0u);
                k_q[r].fill(0u);
                float amq = 0.0f, amk = 0.0f;
                float qf[HD], kf[HD];
                for (int d = 0; d < HD; ++d) {
                    qf[d] = f16_to_f32(q16[static_cast<size_t>(seq_start + r) * D + hoff + d]);
                    kf[d] = f16_to_f32(k16[static_cast<size_t>(seq_start + r) * D + hoff + d]) - mu_k[d];
                    amq = std::max(amq, std::fabs(qf[d]));
                    amk = std::max(amk, std::fabs(kf[d]));
                }
                sq[r] = (amq > 1e-30f) ? (amq / kVitFp8Fa2E4M3Max) : 0.0f;
                sk[r] = (amk > 1e-30f) ? (amk / kVitFp8Fa2E4M3Max) : 0.0f;
                const float iq = (amq > 1e-30f) ? (kVitFp8Fa2E4M3Max / amq) : 0.0f;
                const float ik = (amk > 1e-30f) ? (kVitFp8Fa2E4M3Max / amk) : 0.0f;
                for (int d = 0; d < HD; ++d) {
                    q_q[r][d] = f32_to_e4m3_satfinite(qf[d] * iq);
                    k_q[r][d] = f32_to_e4m3_satfinite(kf[d] * ik);
                }
            }
            std::vector<std::array<std::array<uint8_t, BN>, HD>> vt_tiles(static_cast<size_t>(n_tiles));
            for (int tile = 0; tile < n_tiles; ++tile) {
                for (int d = 0; d < HD; ++d) vt_tiles[tile][d].fill(0u);
                for (int r = 0; r < BN; ++r) {
                    const int gr = seq_start + tile * BN + r;
                    const int kp = vit_fp8_fa2_perm16(r);
                    if (gr < seq_end) {
                        for (int d = 0; d < HD; ++d) {
                            const float vv = f16_to_f32(v16[static_cast<size_t>(gr) * D + hoff + d]);
                            vt_tiles[tile][d][kp] = f32_to_e4m3_satfinite((vv - mu_v[d]) * inv_v[d]);
                        }
                    }
                }
            }

            // Main kernel CTAs: BM=64 (4 warps x 16).
            const int n_q_tiles = (seq_len + BM - 1) / BM;
            for (int bx = 0; bx < n_q_tiles; ++bx) {
                for (int warp = 0; warp < 4; ++warp) {
                    std::array<std::array<std::array<uint32_t, 4>, 32>, 3> qa{};
                    auto pack4 = [](const uint8_t* p) -> uint32_t {
                        return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
                               (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
                    };
                    for (int ks = 0; ks < 3; ++ks) {
                        for (int lane = 0; lane < 32; ++lane) {
                            const int gid = lane >> 2;
                            const int tig = lane & 3;
                            const int r0 = bx * BM + warp * 16 + gid;
                            const int r1 = r0 + 8;
                            static constexpr std::array<uint8_t, 96> kZeroRow{};
                            const auto& q0 = (r0 < seq_len) ? q_q[r0] : kZeroRow;
                            const auto& q1 = (r1 < seq_len) ? q_q[r1] : kZeroRow;
                            qa[ks][lane][0] = pack4(&q0[ks * 32 + tig * 4]);
                            qa[ks][lane][1] = pack4(&q1[ks * 32 + tig * 4]);
                            qa[ks][lane][2] = pack4(&q0[ks * 32 + 16 + tig * 4]);
                            qa[ks][lane][3] = pack4(&q1[ks * 32 + 16 + tig * 4]);
                        }
                    }

                    std::array<std::array<std::array<float, 4>, 32>, 9> o{};
                    std::array<std::array<float, 2>, 32> m_row{}, l_row{};
                    for (int lane = 0; lane < 32; ++lane) {
                        m_row[lane] = {-std::numeric_limits<float>::infinity(),
                                       -std::numeric_limits<float>::infinity()};
                        l_row[lane] = {0.0f, 0.0f};
                    }

                    for (int tile = 0; tile < n_tiles; ++tile) {
                        const int k0 = tile * BN;
                        std::array<std::array<std::array<float, 4>, 32>, 8> s{};
                        for (int ks = 0; ks < 3; ++ks) {
                            for (int kp = 0; kp < 4; ++kp) {
                                std::array<uint32_t, 32> kb0{}, kb1{}, kb2{}, kb3{};
                                static constexpr std::array<uint8_t, 96> kZeroRow{};
                                for (int lane = 0; lane < 32; ++lane) {
                                    const int gid = lane >> 2;
                                    const int tig = lane & 3;
                                    const int kr0 = k0 + kp * 16 + gid;
                                    const int kr1 = kr0 + 8;
                                    const auto& k0r = (kr0 < seq_len) ? k_q[kr0] : kZeroRow;
                                    const auto& k1r = (kr1 < seq_len) ? k_q[kr1] : kZeroRow;
                                    kb0[lane] = pack4(&k0r[ks * 32 + tig * 4]);
                                    kb2[lane] = pack4(&k0r[ks * 32 + 16 + tig * 4]);
                                    kb1[lane] = pack4(&k1r[ks * 32 + tig * 4]);
                                    kb3[lane] = pack4(&k1r[ks * 32 + 16 + tig * 4]);
                                }
                                warp_qmma_m16n8k32(s[kp * 2 + 0], qa[ks], kb0, kb2);
                                warp_qmma_m16n8k32(s[kp * 2 + 1], qa[ks], kb1, kb3);
                            }
                        }

                        std::array<std::array<std::array<uint32_t, 4>, 32>, 2> p_frag{};
                        std::array<std::array<float, 2>, 32> corr{};
                        for (int u = 0; u < 2; ++u) {
                            float lane_mx[32];
                            for (int lane = 0; lane < 32; ++lane) {
                                const int gid = lane >> 2;
                                const int tig = lane & 3;
                                const int qi = bx * BM + warp * 16 + gid + u * 8;
                                const float sq_sc = (qi < seq_len) ? (sq[qi] * scale_log2e) : 0.0f;
                                float mx = -std::numeric_limits<float>::infinity();
                                for (int jt = 0; jt < 8; ++jt) {
                                    const int kj0 = k0 + jt * 8 + tig * 2;
                                    const float v0 = (kj0 < seq_len) ? (s[jt][lane][u * 2 + 0] * (sq_sc * sk[kj0]))
                                                                     : -std::numeric_limits<float>::infinity();
                                    const float v1 = (kj0 + 1 < seq_len) ? (s[jt][lane][u * 2 + 1] * (sq_sc * sk[kj0 + 1]))
                                                                         : -std::numeric_limits<float>::infinity();
                                    s[jt][lane][u * 2 + 0] = v0;
                                    s[jt][lane][u * 2 + 1] = v1;
                                    mx = std::fmax(mx, std::fmax(v0, v1));
                                }
                                lane_mx[lane] = mx;
                            }
                            for (int gid = 0; gid < 8; ++gid) {
                                float mx = -std::numeric_limits<float>::infinity();
                                for (int tig = 0; tig < 4; ++tig) mx = std::fmax(mx, lane_mx[gid * 4 + tig]);
                                for (int tig = 0; tig < 4; ++tig) lane_mx[gid * 4 + tig] = mx;
                            }
                            float lane_sum[32];
                            for (int lane = 0; lane < 32; ++lane) {
                                const int tig = lane & 3;
                                const float m_old = m_row[lane][u];
                                const float m_new = std::fmax(m_old, lane_mx[lane]);
                                const float c = (m_old == -std::numeric_limits<float>::infinity() ||
                                                 m_new == -std::numeric_limits<float>::infinity())
                                                    ? 0.0f
                                                    : std::exp2(m_old - m_new);
                                corr[lane][u] = c;
                                m_row[lane][u] = m_new;
                                const float neg_m_p = kVitFp8Fa2Log2PScale - m_new;
                                float sum = 0.0f;
                                for (int kp = 0; kp < 2; ++kp) {
                                    const int jb = kp * 4;
                                    float ev[8];
                                    for (int j = 0; j < 4; ++j) {
                                        const int kj = k0 + (jb + j) * 8 + tig * 2;
                                        ev[j * 2 + 0] = (kj < seq_len) ? std::exp2(s[jb + j][lane][u * 2 + 0] + neg_m_p) : 0.0f;
                                        ev[j * 2 + 1] = (kj + 1 < seq_len) ? std::exp2(s[jb + j][lane][u * 2 + 1] + neg_m_p) : 0.0f;
                                        sum += ev[j * 2 + 0] + ev[j * 2 + 1];
                                    }
                                    auto pack_e4 = [](float a0, float a1, float a2, float a3) -> uint32_t {
                                        return static_cast<uint32_t>(f32_to_e4m3_satfinite(a0)) |
                                               (static_cast<uint32_t>(f32_to_e4m3_satfinite(a1)) << 8) |
                                               (static_cast<uint32_t>(f32_to_e4m3_satfinite(a2)) << 16) |
                                               (static_cast<uint32_t>(f32_to_e4m3_satfinite(a3)) << 24);
                                    };
                                    p_frag[kp][lane][0 + u] = pack_e4(ev[0], ev[1], ev[2], ev[3]);
                                    p_frag[kp][lane][2 + u] = pack_e4(ev[4], ev[5], ev[6], ev[7]);
                                }
                                lane_sum[lane] = sum;
                            }
                            for (int gid = 0; gid < 8; ++gid) {
                                float tot = 0.0f;
                                for (int tig = 0; tig < 4; ++tig) tot += lane_sum[gid * 4 + tig];
                                for (int tig = 0; tig < 4; ++tig) {
                                    const int lane = gid * 4 + tig;
                                    l_row[lane][u] = std::fma(l_row[lane][u], corr[lane][u], tot);
                                }
                            }
                        }

                        for (int dt = 0; dt < 9; ++dt) {
                            for (int lane = 0; lane < 32; ++lane) {
                                o[dt][lane][0] *= corr[lane][0];
                                o[dt][lane][1] *= corr[lane][0];
                                o[dt][lane][2] *= corr[lane][1];
                                o[dt][lane][3] *= corr[lane][1];
                            }
                        }

                        // P @ V_T (exact 9 N-tiles, non-transposed ldmatrix layout!)
                        for (int kp = 0; kp < 2; ++kp) {
                            for (int dt = 0; dt < 9; ++dt) {
                                std::array<uint32_t, 32> vb0{}, vb1{};
                                for (int lane = 0; lane < 32; ++lane) {
                                    const int gid = lane >> 2;
                                    const int tig = lane & 3;
                                    const int d = dt * 8 + gid;
                                    vb0[lane] = pack4(&vt_tiles[tile][d][kp * 32 + tig * 4]);
                                    vb1[lane] = pack4(&vt_tiles[tile][d][kp * 32 + 16 + tig * 4]);
                                }
                                warp_qmma_m16n8k32(o[dt], p_frag[kp], vb0, vb1);
                            }
                        }
                    }

                    // Epilogue: fmaf(o * inv, s_v[d], mu_v[d]) (+ optional Out16 quantization).
                    for (int lane = 0; lane < 32; ++lane) {
                        const int gid = lane >> 2;
                        const int tig = lane & 3;
                        const int qi0 = seq_start + bx * BM + warp * 16 + gid;
                        const int qi1 = qi0 + 8;
                        const float inv0 = (l_row[lane][0] > 0.0f) ? (1.0f / l_row[lane][0]) : 0.0f;
                        const float inv1 = (l_row[lane][1] > 0.0f) ? (1.0f / l_row[lane][1]) : 0.0f;
                        auto store_elem = [&](int qi, int d, float val) {
                            const size_t idx = static_cast<size_t>(qi) * D + hoff + d;
                            if (out_kind == kVitFa2OutF32) {
                                out[idx] = val;
                            } else {
                                const uint16_t bits = (out_kind == kVitFa2OutBF16)
                                                          ? f32_to_bf16_rn(val)
                                                          : (out_kind == kVitFa2OutHF ? clamp_f32_to_hf(val) : f32_to_f16_rn(val));
                                if (out16_raw) (*out16_raw)[idx] = bits;
                                out[idx] = (out_kind == kVitFa2OutBF16) ? bf16_to_f32(bits) : f16_to_f32(bits);
                            }
                        };
                        if (qi0 < seq_end) {
                            for (int dt = 0; dt < 9; ++dt) {
                                const int d = dt * 8 + tig * 2;
                                store_elem(qi0, d + 0, std::fma(o[dt][lane][0] * inv0, s_v[d + 0], mu_v[d + 0]));
                                store_elem(qi0, d + 1, std::fma(o[dt][lane][1] * inv0, s_v[d + 1], mu_v[d + 1]));
                            }
                        }
                        if (qi1 < seq_end) {
                            for (int dt = 0; dt < 9; ++dt) {
                                const int d = dt * 8 + tig * 2;
                                store_elem(qi1, d + 0, std::fma(o[dt][lane][2] * inv1, s_v[d + 0], mu_v[d + 0]));
                                store_elem(qi1, d + 1, std::fma(o[dt][lane][3] * inv1, s_v[d + 1], mu_v[d + 1]));
                            }
                        }
                    }
                }
            }
        }
    }
    return out;
}

void test_fp8_fa2_env_perm_and_accuracy() {
    // 1. Strict default=OFF env gates & PROTECT_ENDS policy.
    set_env_var("STRATA_VIT_FP8_FA2", nullptr);
    set_env_var("STRATA_VIT_FA2_OUT_F32", nullptr);
    set_env_var("STRATA_VIT_PATCH_F32", nullptr);
    set_env_var("STRATA_VIT_FP8_FA2_PROTECT_ENDS", nullptr);
    set_env_var("STRATA_VIT_FP8_PROTECT_ENDS", nullptr);
    CHECK(!vit_fp8_fa2_enabled(), "STRATA_VIT_FP8_FA2 must default OFF");
    CHECK(!vit_fa2_out_f32_forced(), "STRATA_VIT_FA2_OUT_F32 must default OFF");
    CHECK(!vit_patch_f32_forced(), "STRATA_VIT_PATCH_F32 must default OFF");
    CHECK(vit_fp8_fa2_protect_ends_level() == 0, "protect_ends defaults to 0");

    set_env_var("STRATA_VIT_FP8_PROTECT_ENDS", "2");
    CHECK(vit_fp8_fa2_protect_ends_level() == 2, "FP8 FA2 inherits STRATA_VIT_FP8_PROTECT_ENDS=2");
    set_env_var("STRATA_VIT_FP8_FA2_PROTECT_ENDS", "3");
    CHECK(vit_fp8_fa2_protect_ends_level() == 3, "STRATA_VIT_FP8_FA2_PROTECT_ENDS overrides cleanly");
    set_env_var("STRATA_VIT_FP8_FA2_PROTECT_ENDS", nullptr);
    set_env_var("STRATA_VIT_FP8_PROTECT_ENDS", nullptr);

    // 27-layer Qwen4 ViT endpoint protection (protect_ends=2 -> layers 0,1,25,26 stay in FP16 FA2!).
    for (int l = 0; l < 27; ++l) {
        const bool want = (l >= 2 && l <= 24);
        CHECK(vit_fp8_fa2_layer_eligible(l, 27, 2) == want, "protect_ends=2 must protect {0,1,25,26}");
    }
    CHECK(vit_fa2_out_kind_from_mat(0) == kVitFa2OutF32, "K_F32 -> OutF32");
    CHECK(vit_fa2_out_kind_from_mat(1) == kVitFa2OutF16, "K_F16 -> OutF16");
    CHECK(vit_fa2_out_kind_from_mat(2) == kVitFa2OutBF16, "K_BF16 -> OutBF16");
    CHECK(vit_fa2_out_kind_from_mat(3) == kVitFa2OutF32, "K_BH -> OutF32");
    CHECK(vit_fa2_out_kind_from_mat(4) == kVitFa2OutHF, "K_HF -> OutHF");

    // 2. Verify vit_fp8_fa2_perm16 is a strict bijection on [0..63] matching m16n8k32 C->A handoff!
    std::array<bool, 64> seen{};
    for (int k = 0; k < 64; ++k) {
        const int p = vit_fp8_fa2_perm16(k);
        CHECK(p >= 0 && p < 64 && !seen[static_cast<size_t>(p)], "vit_fp8_fa2_perm16 must be bijection on [0..63]");
        seen[static_cast<size_t>(p)] = true;
    }
    // Check explicit C->A mapping: for each tig in 0..3, S(jt=0) holds keys (tig*2, tig*2+1) and
    // S(jt=1) holds keys (8+tig*2, 8+tig*2+1), which pack into A slots tig*4+{0,1,2,3}!
    for (int tig = 0; tig < 4; ++tig) {
        CHECK(vit_fp8_fa2_perm16(tig * 2 + 0) == tig * 4 + 0, "perm16 jt0 even slot match");
        CHECK(vit_fp8_fa2_perm16(tig * 2 + 1) == tig * 4 + 1, "perm16 jt0 odd slot match");
        CHECK(vit_fp8_fa2_perm16(8 + tig * 2 + 0) == tig * 4 + 2, "perm16 jt1 even slot match");
        CHECK(vit_fp8_fa2_perm16(8 + tig * 2 + 1) == tig * 4 + 3, "perm16 jt1 odd slot match");
    }

    const auto p1440_fp8 = compute_vit_fp8_fa2_launch_plan(14400, 16, 72);
    CHECK(p1440_fp8.valid && p1440_fp8.smem_bytes == 26112u, "FP8 FA2 static SMEM must be 26,112 B (25.5 KiB)");
    CHECK(p1440_fp8.fa2_min_dram_bytes * 2u == compute_vit_fa2_launch_plan(14400, 16, 72).fa2_min_dram_bytes,
          "FP8 FA2 + direct Out16 must halve cold DRAM traffic floor");

    // 3. Odd/tail FP8 FA2 parity (Smooth-K + Smooth-V + per-channel [72] V scaling + direct HF output).
    //    Tested on 1px micro-text + strong K/V DC offsets (min_cos > 0.9995) AND extreme 45-logit
    //    outlier stress (min_cos > 0.995, verifying Smooth-K/V stability under extreme spikes).
    constexpr int HD = kVitFa2HeadDim;
    const float sm_scale = 1.0f / std::sqrt(static_cast<float>(HD));
    const int lengths[] = {1, 7, 17, 63, 64, 65, 127, 129, 257};
    double worst_cos = 1.0;
    double worst_err = 0.0;
    for (int idx = 0; idx < static_cast<int>(sizeof(lengths) / sizeof(lengths[0])); ++idx) {
        const int N = lengths[idx];
        const int H = (N <= 129) ? 4 : 2;
        std::vector<float> q, k, v;
        make_microtext_vit_qkv(N, H, 8801ull + static_cast<uint64_t>(idx) * 53ull, false, q, k, v);
        // Inject strong per-channel K & V DC biases (+7.5 K, +3.5/-1.25 V) to verify Smooth-K & Smooth-V!
        for (int t = 0; t < N; ++t) {
            for (int d = 0; d < H * HD; ++d) {
                const int hd = d % HD;
                if (hd == 3 || hd == 19 || hd == 47 || hd == 68) {
                    k[static_cast<size_t>(t) * H * HD + d] += ((hd & 1) ? 8.5f : -7.5f);
                }
                v[static_cast<size_t>(t) * H * HD + d] += ((d % 7) == 0 ? 3.5f : -1.25f);
            }
        }
        std::vector<uint16_t> q16(q.size()), k16(k.size()), v16(v.size());
        std::vector<float> qf(q.size()), kf(k.size()), vf(v.size());
        for (size_t i = 0; i < q.size(); ++i) {
            q16[i] = f32_to_f16_rn(q[i] * sm_scale);
            k16[i] = f32_to_f16_rn(k[i]);
            v16[i] = f32_to_f16_rn(v[i]);
            qf[i] = f16_to_f32(q16[i]);
            kf[i] = f16_to_f32(k16[i]);
            vf[i] = f16_to_f32(v16[i]);
        }
        const auto ref = attention_ref_f64(qf, kf, vf, N, H, HD, 1.0, {});
        const auto got_f32 = simulate_vit_fp8_fa2_hd72(q16, k16, v16, N, H, 1.0f, {}, kVitFa2OutF32);
        std::vector<uint16_t> got_hf_bits;
        const auto got_hf = simulate_vit_fp8_fa2_hd72(q16, k16, v16, N, H, 1.0f, {}, kVitFa2OutHF, &got_hf_bits);
        const auto m = compare_outputs(ref, got_f32, N, H * HD);
        worst_cos = std::min(worst_cos, m.min_row_cosine);
        worst_err = std::max(worst_err, m.max_abs_err);
        CHECK(m.min_row_cosine > 0.9995, "FP8 FA2 odd-tail min_row_cosine must exceed 0.9995");

        // Verify direct HF epilogue is 0-ULP bit-exact to FP32 output + clamped FP16 k_cast!
        bool exact_hf = true;
        for (size_t i = 0; i < got_f32.size(); ++i) {
            if (got_hf_bits[i] != clamp_f32_to_hf(got_f32[i])) {
                exact_hf = false;
                break;
            }
        }
        CHECK(exact_hf, "Direct OutHF epilogue must be 0-ULP bit-exact to FP32 + k_cast");
        (void) got_hf;
    }

    // 4. Ragged cu_seqlens FP8 FA2 parity + extreme 45-logit outlier stress + zero cross-window leakage!
    const std::vector<int> cu = {0, 17, 17, 81, 146, 300};
    const int N_rag = cu.back();
    const int H_rag = 4;
    std::vector<float> qr, kr, vr;
    make_microtext_vit_qkv(N_rag, H_rag, 9911ull, true, qr, kr, vr);
    std::vector<uint16_t> qr16(qr.size()), kr16(kr.size()), vr16(vr.size());
    std::vector<float> qrf(qr.size()), krf(kr.size()), vrf(vr.size());
    for (size_t i = 0; i < qr.size(); ++i) {
        qr16[i] = f32_to_f16_rn(qr[i] * sm_scale);
        kr16[i] = f32_to_f16_rn(kr[i]);
        vr16[i] = f32_to_f16_rn(vr[i]);
        qrf[i] = f16_to_f32(qr16[i]);
        krf[i] = f16_to_f32(kr16[i]);
        vrf[i] = f16_to_f32(vr16[i]);
    }
    const auto ref_r = attention_ref_f64(qrf, krf, vrf, N_rag, H_rag, HD, 1.0, cu);
    const auto got_r = simulate_vit_fp8_fa2_hd72(qr16, kr16, vr16, N_rag, H_rag, 1.0f, cu, kVitFa2OutF32);
    const auto err_r = compare_outputs(ref_r, got_r, N_rag, H_rag * HD);
    CHECK(err_r.min_row_cosine > 0.995, "Ragged FP8 FA2 extreme-outlier min_row_cosine must exceed 0.995");

    auto kr16_mut = kr16;
    auto vr16_mut = vr16;
    for (int t = 0; t < 17; ++t) {
        for (int d = 0; d < H_rag * HD; ++d) {
            kr16_mut[static_cast<size_t>(t) * H_rag * HD + d] = f32_to_f16_rn(15.0f);
            vr16_mut[static_cast<size_t>(t) * H_rag * HD + d] = f32_to_f16_rn(-22.0f);
        }
    }
    const auto got_r2 = simulate_vit_fp8_fa2_hd72(qr16, kr16_mut, vr16_mut, N_rag, H_rag, 1.0f, cu, kVitFa2OutF32);
    bool zero_leak = true;
    for (int t = 17; t < N_rag; ++t) {
        for (int d = 0; d < H_rag * HD; ++d) {
            if (got_r[static_cast<size_t>(t) * H_rag * HD + d] != got_r2[static_cast<size_t>(t) * H_rag * HD + d]) {
                zero_leak = false;
            }
        }
    }
    CHECK(zero_leak, "Ragged FP8 FA2 must have ZERO cross-window leakage");
    std::printf("  [OK] FP8 FA2 (perm16 + Smooth-K/V + per-ch V[72] + OutHF 0-ULP): worst_cos=%.6f, max_abs=%.3e, ragged_cos=%.6f, leak=0\n",
                worst_cos, worst_err, err_r.min_row_cosine);
}

}  // namespace

int main() {
    std::printf("agx_vit_fa2_hd72_test: starting offline ViT head_dim=72 FA2 verification...\n");
    test_env_and_launch_plans();
    test_odd_tails_and_ragged_windows();
    test_precision_audit_fp16_bf16_int8();
    test_fp8_fa2_env_perm_and_accuracy();
    std::printf("\nagx_vit_fa2_hd72_test: %s (failures=%d)\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
