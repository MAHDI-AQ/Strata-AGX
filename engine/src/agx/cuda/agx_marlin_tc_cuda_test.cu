// src/agx/cuda/agx_marlin_tc_cuda_test.cu - Standalone CUDA Parity, Dual-Canary,
// Compute-Sanitizer & Microbenchmark Suite for Marlin Pre-Swizzled TC (BM=64/BM=128 Prefill,
// Swap-AB Decode, M=1 Coalesced Split-K GEMV), Short-Batch Decode MoE TC (+ Cold-EF GEMV),
// and 2-CTA/SM INT8 TC Prefill on NVIDIA sm_86 & sm_89.
//
// Modes:
//   (default)             Full odd-tail + dual-canary correctness & KL/cosine parity gate (0-error sanitizer safe)
//   --runtime-only        Runtime prefill/decode + Weight-Once 0-ULP + Q4_K cancellation parity gate
//   --parity-cell3        Focused Weight-Once 0-ULP + Q4_K subnormal/cancellation parity gate (fast sanitizer target)
//   --bench               Cold-L2 CUDA-event microbenchmarks (TOPS / GB/s / % SOL vs queried device limits)
//   --bench-decode-cell3  Cold-L2 6-path head-to-head decode MoE benchmark on Zipfian T=12/18/24
//   --ncu-short-mma       Single-launch Short-MMA Q3_K/IQ4_XS + Q2_K/Q4_K pass for NCU profiling
//   --ncu-2cta            Single-launch 2-CTA Q4_K/Q4_K + Q5_K/Q5_K pass for NCU profiling

#include "strata/agx/cuda/moe_prefill_types.hpp"
#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/env.hpp"
#include "strata/agx/env_prefill.hpp"
#include "strata/agx/marlin_repack_agx.hpp"
#include "strata/agx/marlin_runtime_agx.hpp"
#include "strata/agx/moe_kqp_marlin_env.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/q3_k_scale.hpp"
#include "strata/quant/fp16.hpp"
#include "strata/quant/types.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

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

using namespace strata::agx;
using namespace strata::agx::cuda;

constexpr int kEmbd = static_cast<int>(strata::core::kCompiledGeometry.n_embd);  // 2048
constexpr int kFF   = static_cast<int>(strata::core::kCompiledGeometry.n_ff);    // 512

constexpr int T_Q2_K   = static_cast<int>(strata::quant::Type::Q2_K);    // 10
constexpr int T_Q3_K   = static_cast<int>(strata::quant::Type::Q3_K);    // 11
constexpr int T_Q4_K   = static_cast<int>(strata::quant::Type::Q4_K);    // 12
constexpr int T_Q5_K   = static_cast<int>(strata::quant::Type::Q5_K);    // 13
constexpr int T_IQ3_S  = static_cast<int>(strata::quant::Type::IQ3_S);   // 21
constexpr int T_IQ4_XS = static_cast<int>(strata::quant::Type::IQ4_XS);  // 23

#define CK(expr) do {                                                                 \
    cudaError_t _e = (expr);                                                          \
    if (_e != cudaSuccess) {                                                          \
        std::fprintf(stderr, "CUDA FAIL [%s:%d]: %s (%s)\n",                          \
                     __FILE__, __LINE__, #expr, cudaGetErrorString(_e));              \
        std::exit(2);                                                                 \
    }                                                                                 \
} while (0)

void set_env_portable(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value != nullptr ? value : "");
#else
    if (value != nullptr) setenv(name, value, 1);
    else unsetenv(name);
#endif
}

void unset_env_portable(const char* name) {
    set_env_portable(name, nullptr);
}

const char* type_name(int t) {
    switch (t) {
        case T_Q2_K:   return "Q2_K";
        case T_Q3_K:   return "Q3_K";
        case T_Q4_K:   return "Q4_K";
        case T_Q5_K:   return "Q5_K";
        case T_IQ3_S:  return "IQ3_S";
        case T_IQ4_XS: return "IQ4_XS";
        default:       return "?";
    }
}

size_t raw_block_bytes(int t) {
    switch (t) {
        case T_Q2_K:   return 84u;   // block_q2_K
        case T_Q3_K:   return 110u;  // block_q3_K
        case T_Q4_K:   return 144u;  // block_q4_K
        case T_Q5_K:   return 176u;  // block_q5_K
        case T_IQ3_S:  return 110u;  // block_iq3_s
        case T_IQ4_XS: return 136u;  // block_iq4_xs
        default:       return 0u;
    }
}

uint16_t f32_to_fp16_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int exp = static_cast<int>((u >> 23) & 0xFFu) - 127 + 15;
    const uint32_t man = u & 0x7FFFFFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    const uint32_t r = man + 0x00000FFFu + ((man >> 13) & 1u);
    uint32_t e16 = static_cast<uint32_t>(exp);
    uint32_t m16 = r >> 13;
    if (m16 == 0x0400u) { m16 = 0u; ++e16; }
    if (e16 >= 31u) return static_cast<uint16_t>(sign | 0x7BFFu);
    return static_cast<uint16_t>(sign | (e16 << 10) | m16);
}

std::vector<uint8_t> make_random_raw_blocks(int t, int64_t n_blocks, uint32_t seed) {
    const size_t bs = raw_block_bytes(t);
    std::vector<uint8_t> buf(static_cast<size_t>(n_blocks) * bs, 0u);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> u8(0, 255);
    std::uniform_real_distribution<float> fsc(0.002f, 0.025f);
    for (int64_t b = 0; b < n_blocks; ++b) {
        uint8_t* p = buf.data() + static_cast<size_t>(b) * bs;
        for (size_t i = 0; i < bs; ++i) p[i] = static_cast<uint8_t>(u8(rng));
        if (t == T_Q4_K || t == T_Q5_K) {
            const uint16_t d = f32_to_fp16_bits(fsc(rng) * 0.4f);
            const uint16_t dm = f32_to_fp16_bits(fsc(rng) * 0.25f);
            std::memcpy(p, &d, 2);
            std::memcpy(p + 2, &dm, 2);
        } else if (t == T_IQ4_XS) {
            const uint16_t d = f32_to_fp16_bits(fsc(rng) * 0.08f);
            std::memcpy(p, &d, 2);
        } else if (t == T_IQ3_S) {
            const uint16_t d = f32_to_fp16_bits(fsc(rng) * 0.5f);
            std::memcpy(p, &d, 2);
        } else if (t == T_Q3_K) {
            const uint16_t d = f32_to_fp16_bits(fsc(rng) * 0.6f);
            std::memcpy(p + 108, &d, 2);
        } else if (t == T_Q2_K) {
            const uint16_t d = f32_to_fp16_bits(fsc(rng) * 0.5f);
            const uint16_t dm = f32_to_fp16_bits(fsc(rng) * 0.3f);
            std::memcpy(p + 80, &d, 2);
            std::memcpy(p + 82, &dm, 2);
        }
    }
    return buf;
}

struct Metrics {
    double max_abs = 0.0;
    double rel_rmse = 0.0;
    double cos_sim = 1.0;
    double kl_sym = 0.0;
    uint32_t max_ulp = 0u;
    int nonfinite = 0;
};

uint32_t ulp_diff(float a, float b) {
    if (!std::isfinite(a) || !std::isfinite(b)) return 0xFFFFFFFFu;
    if (a == 0.0f && b == 0.0f) return 0u;
    uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, 4);
    std::memcpy(&ub, &b, 4);
    auto ord = [](uint32_t u) -> uint32_t {
        return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
    };
    const uint32_t oa = ord(ua), ob = ord(ub);
    return (oa >= ob) ? (oa - ob) : (ob - oa);
}

Metrics compare_outputs(const float* got, const float* ref, int64_t rows, int64_t cols) {
    Metrics m{};
    double sse = 0.0, sref = 0.0, sgot = 0.0, dot = 0.0;
    const int64_t n = rows * cols;
    for (int64_t i = 0; i < n; ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            ++m.nonfinite;
            continue;
        }
        const double g = static_cast<double>(got[i]);
        const double r = static_cast<double>(ref[i]);
        const double d = g - r;
        m.max_abs = std::max(m.max_abs, std::fabs(d));
        sse += d * d;
        sref += r * r;
        sgot += g * g;
        dot += g * r;
        m.max_ulp = std::max(m.max_ulp, ulp_diff(got[i], ref[i]));
    }
    m.rel_rmse = std::sqrt(sse / std::max(sref, 1e-30));
    m.cos_sim = dot / std::sqrt(std::max(sref * sgot, 1e-30));

    // Row-wise softmax KL divergence proxy (temperature-normalized by row std).
    double kl_sum = 0.0;
    int kl_rows = 0;
    for (int64_t r = 0; r < rows; ++r) {
        double max_r = -1e30, max_g = -1e30, ss = 0.0;
        for (int64_t c = 0; c < cols; ++c) {
            const double vr = ref[r * cols + c];
            const double vg = got[r * cols + c];
            max_r = std::max(max_r, vr);
            max_g = std::max(max_g, vg);
            ss += vr * vr;
        }
        const double inv_t = 1.0 / std::max(std::sqrt(ss / static_cast<double>(cols)), 1e-6);
        double zr = 0.0, zg = 0.0;
        for (int64_t c = 0; c < cols; ++c) {
            zr += std::exp((ref[r * cols + c] - max_r) * inv_t);
            zg += std::exp((got[r * cols + c] - max_g) * inv_t);
        }
        double kl = 0.0;
        for (int64_t c = 0; c < cols; ++c) {
            const double pr = std::exp((ref[r * cols + c] - max_r) * inv_t) / zr;
            const double pg = std::exp((got[r * cols + c] - max_g) * inv_t) / zg;
            if (pr > 1e-12 && pg > 1e-12) kl += pr * std::log(pr / pg);
        }
        kl_sum += std::max(0.0, kl);
        ++kl_rows;
    }
    m.kl_sym = (kl_rows > 0) ? (kl_sum / static_cast<double>(kl_rows)) : 0.0;
    return m;
}

// Dual-canary device buffer wrapper (4 KiB pre + 4 KiB post sentinel guards).
struct CanaryBuf {
    static constexpr size_t kGuardBytes = 4096u;
    static constexpr uint32_t kPre = 0xDEADBEEFu;
    static constexpr uint32_t kPost = 0xCAFEBABEu;
    uint8_t* raw = nullptr;
    size_t payload_bytes = 0u;

    void alloc(size_t bytes) {
        free_buf();
        payload_bytes = (bytes + 15u) & ~size_t(15u);
        CK(cudaMalloc(&raw, payload_bytes + 2u * kGuardBytes));
        std::vector<uint32_t> pre(kGuardBytes / 4u, kPre);
        std::vector<uint32_t> post(kGuardBytes / 4u, kPost);
        CK(cudaMemcpy(raw, pre.data(), kGuardBytes, cudaMemcpyHostToDevice));
        CK(cudaMemset(raw + kGuardBytes, 0, payload_bytes));
        CK(cudaMemcpy(raw + kGuardBytes + payload_bytes, post.data(), kGuardBytes, cudaMemcpyHostToDevice));
    }

    uint8_t* ptr() const { return raw + kGuardBytes; }

    bool check_canaries() const {
        std::vector<uint32_t> chk(kGuardBytes / 4u, 0u);
        CK(cudaMemcpy(chk.data(), raw, kGuardBytes, cudaMemcpyDeviceToHost));
        for (uint32_t v : chk) if (v != kPre) return false;
        CK(cudaMemcpy(chk.data(), raw + kGuardBytes + payload_bytes, kGuardBytes, cudaMemcpyDeviceToHost));
        for (uint32_t v : chk) if (v != kPost) return false;
        return true;
    }

    void free_buf() {
        if (raw) { CK(cudaFree(raw)); raw = nullptr; }
        payload_bytes = 0u;
    }
    ~CanaryBuf() { free_buf(); }
};

void dequant_row_fp32(int t, const uint8_t* row, int K, float* out) {
    const size_t bs = raw_block_bytes(t);
    const int nb = K / 256;
    for (int blk = 0; blk < nb; ++blk) {
        const uint8_t* bp = row + static_cast<size_t>(blk) * bs;
        float* dst = out + static_cast<size_t>(blk) * 256u;
        if (t == T_IQ4_XS) {
            uint16_t db = 0, sh = 0;
            std::memcpy(&db, bp, 2); std::memcpy(&sh, bp + 2, 2);
            const float d = strata::quant::fp16_to_fp32(db);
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
            std::memcpy(&db, bp, 2); std::memcpy(&dmb, bp + 2, 2);
            const float d = strata::quant::fp16_to_fp32(db);
            const float dmin = strata::quant::fp16_to_fp32(dmb);
            const uint8_t* qs = bp + 16;
            for (int ib = 0; ib < 8; ++ib) {
                uint32_t sc, mn;
                if (ib < 4) { sc = bp[4 + ib] & 63u; mn = bp[8 + ib] & 63u; }
                else {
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
        } else if (t == T_Q5_K) {
            uint16_t db = 0, dmb = 0;
            std::memcpy(&db, bp, 2); std::memcpy(&dmb, bp + 2, 2);
            const float d = strata::quant::fp16_to_fp32(db);
            const float dmin = strata::quant::fp16_to_fp32(dmb);
            const uint8_t* qh = bp + 16;
            const uint8_t* qs = bp + 48;
            for (int ib = 0; ib < 8; ++ib) {
                uint32_t sc, mn;
                if (ib < 4) { sc = bp[4 + ib] & 63u; mn = bp[8 + ib] & 63u; }
                else {
                    sc = (bp[8 + ib] & 0xFu) | ((bp[ib] >> 6) << 4);
                    mn = (bp[8 + ib] >> 4) | ((bp[4 + ib] >> 6) << 4);
                }
                const int j64 = ib >> 1;
                const int hi_sh = 4 * (ib & 1);
                for (int j = 0; j < 32; ++j) {
                    const int ql = (qs[32 * j64 + j] >> hi_sh) & 0xF;
                    const int qh_b = ((qh[j] >> ib) & 1) << 4;
                    dst[32 * ib + j] = d * static_cast<float>(sc) * static_cast<float>(ql | qh_b) - dmin * static_cast<float>(mn);
                }
            }
        } else if (t == T_Q3_K) {
            uint16_t db = 0;
            std::memcpy(&db, bp + 108, 2);
            const float d = strata::quant::fp16_to_fp32(db);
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
            std::memcpy(&db, bp + 80, 2); std::memcpy(&dmb, bp + 82, 2);
            const float d = strata::quant::fp16_to_fp32(db);
            const float dmin = strata::quant::fp16_to_fp32(dmb);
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
            const float d = strata::quant::fp16_to_fp32(db);
            const uint8_t* qs = bp + 2;
            const uint8_t* qh = bp + 66;
            const uint8_t* signs = bp + 74;
            const uint8_t* scales = bp + 106;
            for (int ib = 0; ib < 8; ++ib) {
                const uint32_t sc = (scales[ib >> 1] >> (4 * (ib & 1))) & 0xFu;
                const float dl = d * static_cast<float>(1u + 2u * sc);
                for (int l = 0; l < 4; ++l) {
                    const uint32_t g1 = iq3s_grid[qs[8 * ib + 2 * l + 0] | ((static_cast<uint32_t>(qh[ib]) << (8 - 2 * l)) & 256u)];
                    const uint32_t g2 = iq3s_grid[qs[8 * ib + 2 * l + 1] | ((static_cast<uint32_t>(qh[ib]) << (7 - 2 * l)) & 256u)];
                    const uint8_t sg = signs[4 * ib + l];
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

struct HostQ81Block36 {
    uint16_t d_bits;
    uint16_t s_bits;
    int8_t   qs[32];
};
static_assert(sizeof(HostQ81Block36) == 36, "block_q8_1 size invariant");

void quant_q8_1_36_host(const float* src, int rows, int cols,
                        std::vector<HostQ81Block36>& dst, std::vector<float>& dq_out) {
    const int nb = cols / 32;
    dst.resize(static_cast<size_t>(rows) * nb);
    dq_out.resize(static_cast<size_t>(rows) * cols);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nb; ++b) {
            const float* xr = src + static_cast<size_t>(r) * cols + b * 32;
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(xr[j]));
            const float d = amax / 127.0f;
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int sum_q = 0;
            HostQ81Block36& blk = dst[static_cast<size_t>(r) * nb + b];
            for (int j = 0; j < 32; ++j) {
                const int q = (inv != 0.0f) ? std::max(-127, std::min(127, static_cast<int>(std::lrintf(xr[j] * inv)))) : 0;
                blk.qs[j] = static_cast<int8_t>(q);
                sum_q += q;
                dq_out[static_cast<size_t>(r) * cols + b * 32 + j] = static_cast<float>(q) * d;
            }
            blk.d_bits = f32_to_fp16_bits(d);
            blk.s_bits = f32_to_fp16_bits(static_cast<float>(sum_q) * d);
        }
    }
}

// =================================================================================================
// 1. Marlin GPU Repack + Prefill (BM=64 & BM=128) + Decode (M=1 GEMV, M=2..8 Swap-AB, M=16) Parity
// =================================================================================================
bool test_marlin_gpu_parity() {
    bool all_ok = true;
    const int types[3] = {kMarlinTypeQ4K, kMarlinTypeIQ4XS, kMarlinTypeIQ3S};

    // 1a. GPU repack bit-exactness vs CPU repack
    for (int qt : types) {
        const int64_t N = 144;  // odd multiple of 16 (not multiple of 64/128)
        const int64_t K = 512;
        auto raw = make_random_raw_blocks(qt, N * (K / 256), 100u + static_cast<uint32_t>(qt));
        const size_t pay_b = marlin_v2_payload_bytes(qt, N, K);
        std::vector<uint8_t> cpu_tiles(pay_b, 0u);
        bool ok_cpu = false;
        if (qt == kMarlinTypeQ4K) ok_cpu = repack_q4_k_to_marlin_v2(raw.data(), reinterpret_cast<MarlinTileQ4K*>(cpu_tiles.data()), N, K);
        else if (qt == kMarlinTypeIQ4XS) ok_cpu = repack_iq4_xs_to_marlin_v2(raw.data(), reinterpret_cast<MarlinTileIQ4XS*>(cpu_tiles.data()), N, K);
        else ok_cpu = repack_iq3_s_to_marlin_v2(raw.data(), reinterpret_cast<MarlinTileIQ3S*>(cpu_tiles.data()), N, K);

        uint8_t* d_raw = nullptr;
        CK(cudaMalloc(&d_raw, raw.size()));
        CK(cudaMemcpy(d_raw, raw.data(), raw.size(), cudaMemcpyHostToDevice));
        CanaryBuf d_tiles;
        d_tiles.alloc(pay_b);

        const bool ok_gpu = marlin_repack_gpu_agx(qt, d_raw, d_tiles.ptr(), N, K, nullptr, true);
        CK(cudaDeviceSynchronize());
        std::vector<uint8_t> gpu_tiles(pay_b, 0u);
        CK(cudaMemcpy(gpu_tiles.data(), d_tiles.ptr(), pay_b, cudaMemcpyDeviceToHost));
        const bool match = ok_cpu && ok_gpu && d_tiles.check_canaries() &&
                           (std::memcmp(cpu_tiles.data(), gpu_tiles.data(), pay_b) == 0);
        std::printf("[Marlin GPU Repack %-6s %lldx%lld] bit_exact=%d canaries=%d -> %s\n",
                    type_name(qt), static_cast<long long>(N), static_cast<long long>(K),
                    match ? 1 : 0, d_tiles.check_canaries() ? 1 : 0, match ? "PASS" : "FAIL");
        CK(cudaFree(d_raw));
        all_ok = all_ok && match;
    }

    // 1b. Prefill parity: BM=64 (M=19, M=64) & BM=128 (M=137, M=256)
    struct PrefillCase { int qt; int64_t M; int64_t N; int64_t K; const char* tag; };
    const PrefillCase pf_cases[] = {
        {kMarlinTypeQ4K,    19,  128,  512, "BM64 odd M=19"},
        {kMarlinTypeQ4K,    64, 1024, 2048, "BM64 Qwen4 GU"},
        {kMarlinTypeQ4K,   137,  256,  512, "BM128 odd M=137"},
        {kMarlinTypeQ4K,   256,  512, 1024, "BM128 M=256"},
        {kMarlinTypeIQ4XS,  19,  128,  512, "BM64 odd M=19"},
        {kMarlinTypeIQ4XS,  64, 1024, 2048, "BM64 Qwen4 GU"},
        {kMarlinTypeIQ4XS, 137,  256,  512, "BM128 odd M=137"},
        {kMarlinTypeIQ3S,   19,  128,  512, "BM128 odd M=19"},
        {kMarlinTypeIQ3S,  137,  256,  512, "BM128 odd M=137"},
    };
    for (const auto& c : pf_cases) {
        auto raw = make_random_raw_blocks(c.qt, c.N * (c.K / 256), 200u + static_cast<uint32_t>(c.M * 17 + c.qt));
        std::mt19937 rng(300u + static_cast<uint32_t>(c.M + c.N + c.qt));
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> h_x(static_cast<size_t>(c.M * c.K));
        for (size_t i = 0; i < h_x.size(); ++i) {
            h_x[i] = nd(rng) * ((i % 97u == 0u) ? 15.0f : 1.0f);
        }
        std::vector<MarlinActQ81Block64> h_act(static_cast<size_t>(c.M * (c.K / 64)));
        marlin_quantize_act_f32_to_q8_1_cpu(h_x.data(), h_act.data(), c.M, c.K);

        std::vector<float> y_ref(static_cast<size_t>(c.M * c.N), 0.0f);
        marlin_raw_quant_gemm_q8_1_cpu_ref(c.qt, h_act.data(), raw.data(), y_ref.data(), c.M, c.N, c.K);

        uint8_t* d_raw = nullptr;
        void* d_act = nullptr;
        CK(cudaMalloc(&d_raw, raw.size()));
        CK(cudaMalloc(&d_act, h_act.size() * sizeof(MarlinActQ81Block64)));
        CK(cudaMemcpy(d_raw, raw.data(), raw.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_act, h_act.data(), h_act.size() * sizeof(MarlinActQ81Block64), cudaMemcpyHostToDevice));

        CanaryBuf d_tiles, d_out;
        d_tiles.alloc(marlin_v2_payload_bytes(c.qt, c.N, c.K));
        d_out.alloc(static_cast<size_t>(c.M * c.N) * sizeof(float));

        const bool ok_rp = marlin_repack_gpu_agx(c.qt, d_raw, d_tiles.ptr(), c.N, c.K, nullptr, true);
        const bool ok_gm = try_marlin_tc_gemm_prefill_agx(
            c.qt, d_act, d_tiles.ptr(), reinterpret_cast<float*>(d_out.ptr()), c.M, c.N, c.K, nullptr, true);
        CK(cudaDeviceSynchronize());

        std::vector<float> y_got(static_cast<size_t>(c.M * c.N), 0.0f);
        CK(cudaMemcpy(y_got.data(), d_out.ptr(), y_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        const Metrics pm = compare_outputs(y_got.data(), y_ref.data(), c.M, c.N);
        const bool pass = ok_rp && ok_gm && d_tiles.check_canaries() && d_out.check_canaries() &&
                          pm.nonfinite == 0 && pm.rel_rmse < 1e-5 && pm.cos_sim > 0.999999 && pm.kl_sym <= 1e-4;
        std::printf("[Marlin Prefill %-6s %-16s %3lldx%4lldx%4lld] rel_rmse=%.2e cos=%.7f kl=%.2e max_ulp=%u -> %s\n",
                    type_name(c.qt), c.tag, static_cast<long long>(c.M), static_cast<long long>(c.N),
                    static_cast<long long>(c.K), pm.rel_rmse, pm.cos_sim, pm.kl_sym, pm.max_ulp,
                    pass ? "PASS" : "FAIL");
        CK(cudaFree(d_raw));
        CK(cudaFree(d_act));
        all_ok = all_ok && pass;
    }

    // 1c. Decode parity: M=1 GEMV (incl. odd N=144), M=2,4,7,8 Swap-AB, M=13,16,19 BM=16
    struct DecodeCase { int qt; int64_t M; int64_t N; int64_t K; const char* tag; };
    const DecodeCase dec_cases[] = {
        {kMarlinTypeQ4K,     1,  144,  512, "M1 GEMV odd N"},
        {kMarlinTypeQ4K,     1,  512, 2048, "M1 GEMV Qwen4 GU"},
        {kMarlinTypeQ4K,     1, 2048,  512, "M1 GEMV Qwen4 DN"},
        {kMarlinTypeQ4K,     2,  128,  512, "SwapAB M=2"},
        {kMarlinTypeQ4K,     4,  512, 2048, "SwapAB M=4"},
        {kMarlinTypeQ4K,     7,  256,  512, "SwapAB odd M=7"},
        {kMarlinTypeQ4K,     8, 2048,  512, "SwapAB M=8"},
        {kMarlinTypeQ4K,    13,  256,  512, "BM16 odd M=13"},
        {kMarlinTypeQ4K,    16,  512, 2048, "BM16 M=16"},
        {kMarlinTypeIQ4XS,   1,  144,  512, "M1 GEMV odd N"},
        {kMarlinTypeIQ4XS,   1,  512, 2048, "M1 GEMV Qwen4 GU"},
        {kMarlinTypeIQ4XS,   1, 2048,  512, "M1 GEMV Qwen4 DN"},
        {kMarlinTypeIQ4XS,   2,  128,  512, "SwapAB M=2"},
        {kMarlinTypeIQ4XS,   4,  512, 2048, "SwapAB M=4"},
        {kMarlinTypeIQ4XS,   7,  256,  512, "SwapAB odd M=7"},
        {kMarlinTypeIQ4XS,   8, 2048,  512, "SwapAB M=8"},
        {kMarlinTypeIQ4XS,  16,  512, 2048, "BM16 M=16"},
        {kMarlinTypeIQ4XS,  19,  256,  512, "BM16 odd M=19"},
    };
    for (const auto& c : dec_cases) {
        auto raw = make_random_raw_blocks(c.qt, c.N * (c.K / 256), 500u + static_cast<uint32_t>(c.M * 29 + c.N + c.qt));
        std::mt19937 rng(600u + static_cast<uint32_t>(c.M * 13 + c.qt));
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> h_x(static_cast<size_t>(c.M * c.K));
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = nd(rng);
        std::vector<MarlinActQ81Block64> h_act(static_cast<size_t>(c.M * (c.K / 64)));
        marlin_quantize_act_f32_to_q8_1_cpu(h_x.data(), h_act.data(), c.M, c.K);

        std::vector<float> y_ref(static_cast<size_t>(c.M * c.N), 0.0f);
        marlin_raw_quant_gemm_q8_1_cpu_ref(c.qt, h_act.data(), raw.data(), y_ref.data(), c.M, c.N, c.K);

        uint8_t* d_raw = nullptr;
        void* d_act = nullptr;
        CK(cudaMalloc(&d_raw, raw.size()));
        CK(cudaMalloc(&d_act, h_act.size() * sizeof(MarlinActQ81Block64)));
        CK(cudaMemcpy(d_raw, raw.data(), raw.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_act, h_act.data(), h_act.size() * sizeof(MarlinActQ81Block64), cudaMemcpyHostToDevice));

        CanaryBuf d_tiles, d_out;
        d_tiles.alloc(marlin_v2_payload_bytes(c.qt, c.N, c.K));
        d_out.alloc(static_cast<size_t>(c.M * c.N) * sizeof(float));

        const bool ok_rp = marlin_repack_gpu_agx(c.qt, d_raw, d_tiles.ptr(), c.N, c.K, nullptr, true);
        const bool ok_gm = try_marlin_tc_gemm_decode_agx(
            c.qt, d_act, d_tiles.ptr(), reinterpret_cast<float*>(d_out.ptr()), c.M, c.N, c.K, nullptr, true);
        CK(cudaDeviceSynchronize());

        std::vector<float> y_got(static_cast<size_t>(c.M * c.N), 0.0f);
        CK(cudaMemcpy(y_got.data(), d_out.ptr(), y_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        const Metrics pm = compare_outputs(y_got.data(), y_ref.data(), c.M, c.N);
        // M=1 split-K sums 4 warp partials -> tiny FP32 reassociation (<1e-5 rel_rmse); Swap-AB/BM16 exact (<1e-5).
        const bool pass = ok_rp && ok_gm && d_tiles.check_canaries() && d_out.check_canaries() &&
                          pm.nonfinite == 0 && pm.rel_rmse < 1e-5 && pm.cos_sim > 0.999999 && pm.kl_sym <= 1e-4;
        std::printf("[Marlin Decode  %-6s %-16s %3lldx%4lldx%4lld] rel_rmse=%.2e cos=%.7f kl=%.2e max_ulp=%u -> %s\n",
                    type_name(c.qt), c.tag, static_cast<long long>(c.M), static_cast<long long>(c.N),
                    static_cast<long long>(c.K), pm.rel_rmse, pm.cos_sim, pm.kl_sym, pm.max_ulp,
                    pass ? "PASS" : "FAIL");
        CK(cudaFree(d_raw));
        CK(cudaFree(d_act));
        all_ok = all_ok && pass;
    }
    return all_ok;
}

// =================================================================================================
// 2. Short-Batch Decode MoE TC (Q4_K, IQ4_XS, Q3_K, Q2_K, IQ3_S) + MIN_ENTRIES Gate + Cold-EF GEMV
// =================================================================================================
bool test_short_mma_and_cold_ef_parity() {
    bool all_ok = true;
    struct Case { int gu_t; int d_t; int T; bool cold_ef; const char* tag; };
    const Case cases[] = {
        {T_Q4_K,   T_Q4_K,    8, false, "hot/cold Q4K/Q4K"},
        {T_IQ4_XS, T_IQ4_XS,  8, false, "hot/cold IQ4XS/IQ4XS"},
        {T_Q3_K,   T_IQ4_XS,  8, false, "hot/cold Q3K/IQ4XS"},
        {T_Q2_K,   T_IQ4_XS,  4, false, "hot/cold Q2K/IQ4XS"},
        {T_IQ3_S,  T_IQ3_S,   4, false, "all-TC IQ3S/IQ3S"},
        {T_Q4_K,   T_Q4_K,   12, true,  "Cold-EF Q4K/Q4K"},
        {T_IQ4_XS, T_IQ4_XS, 12, true,  "Cold-EF IQ4XS/IQ4XS"},
        {T_IQ4_XS, T_Q4_K,   12, true,  "Cold-EF IQ4XS/Q4K"},
        {T_Q4_K,   T_IQ4_XS, 12, true,  "Cold-EF Q4K/IQ4XS"},
    };

    std::mt19937 rng(9001u);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    for (const auto& c : cases) {
        // Use compact K=512, FF=256 for fast CPU FP32 ref while hitting multi-superblock + unaligned offsets.
        constexpr int N = 512;
        constexpr int F = 256;
        const int n_ent = c.T * 8;
        // Include multiple cnt=1 cold groups + odd hot groups (2, 3, 5, 7, 9).
        const int pat[7] = {1, 1, 2, 1, 3, 5, 7};
        std::vector<int> cnts;
        int rem = n_ent;
        for (int i = 0; rem > 0; ++i) {
            const int v = std::min(rem, pat[i % 7]);
            cnts.push_back(v);
            rem -= v;
        }
        const int n_exp = static_cast<int>(cnts.size());

        const size_t gu_rb = static_cast<size_t>(N / 256) * raw_block_bytes(c.gu_t);
        const size_t d_rb  = static_cast<size_t>(F / 256) * raw_block_bytes(c.d_t);
        const size_t up_off = (static_cast<size_t>(F) * gu_rb + 15u) & ~size_t(15u);
        const size_t dn_off = (up_off + static_cast<size_t>(F) * gu_rb + 15u) & ~size_t(15u);
        const size_t es = (dn_off + static_cast<size_t>(N) * d_rb + 15u) & ~size_t(15u);

        std::vector<uint8_t> h_blobs(static_cast<size_t>(n_exp) * es, 0u);
        for (int e = 0; e < n_exp; ++e) {
            uint8_t* eb = h_blobs.data() + static_cast<size_t>(e) * es;
            auto wg = make_random_raw_blocks(c.gu_t, F * (N / 256), 1100u + e * 3 + c.gu_t);
            auto wu = make_random_raw_blocks(c.gu_t, F * (N / 256), 2100u + e * 3 + c.gu_t);
            auto wd = make_random_raw_blocks(c.d_t,  N * (F / 256), 3100u + e * 3 + c.d_t);
            std::memcpy(eb, wg.data(), wg.size());
            std::memcpy(eb + up_off, wu.data(), wu.size());
            std::memcpy(eb + dn_off, wd.data(), wd.size());
        }

        std::vector<float> h_x(static_cast<size_t>(c.T) * N), h_xdq;
        for (float& v : h_x) v = nd(rng);
        std::vector<HostQ81Block36> h_xq;
        quant_q8_1_36_host(h_x.data(), c.T, N, h_xq, h_xdq);

        std::vector<int32_t> h_gs(n_exp + 1, 0), h_edst(n_ent), h_etok(n_ent);
        for (int e = 0; e < n_exp; ++e) h_gs[e + 1] = h_gs[e] + cnts[e];
        for (int i = 0; i < n_ent; ++i) { h_edst[i] = i; h_etok[i] = i % c.T; }

        const bool caller_cold_ok = moe_decode_short_mma_cold_dp4a_supported(c.gu_t) &&
                                    moe_decode_short_mma_cold_dp4a_supported(c.d_t);
        const bool all_rows_covered = c.cold_ef || !caller_cold_ok;
        const int ref_min_cnt = all_rows_covered ? 1 : 2;

        // CPU FP32 reference
        std::vector<float> ref_out(static_cast<size_t>(n_ent) * N, 0.0f);
        std::vector<float> wr_g(N), wr_u(N), wr_d(F), mid(F), mid_dq;
        std::vector<HostQ81Block36> tmp_hq;
        for (int e = 0; e < n_exp; ++e) {
            if (cnts[e] < ref_min_cnt) continue;
            const uint8_t* eb = h_blobs.data() + static_cast<size_t>(e) * es;
            for (int r = h_gs[e]; r < h_gs[e + 1]; ++r) {
                const float* xr = h_xdq.data() + static_cast<size_t>(h_etok[r]) * N;
                for (int o = 0; o < F; ++o) {
                    dequant_row_fp32(c.gu_t, eb + static_cast<size_t>(o) * gu_rb, N, wr_g.data());
                    dequant_row_fp32(c.gu_t, eb + up_off + static_cast<size_t>(o) * gu_rb, N, wr_u.data());
                    double gv = 0.0, uv = 0.0;
                    for (int k = 0; k < N; ++k) { gv += static_cast<double>(wr_g[k]) * xr[k]; uv += static_cast<double>(wr_u[k]) * xr[k]; }
                    mid[o] = static_cast<float>((gv / (1.0 + std::exp(-gv))) * uv);
                }
                quant_q8_1_36_host(mid.data(), 1, F, tmp_hq, mid_dq);
                for (int o = 0; o < N; ++o) {
                    dequant_row_fp32(c.d_t, eb + dn_off + static_cast<size_t>(o) * d_rb, F, wr_d.data());
                    double dv = 0.0;
                    for (int k = 0; k < F; ++k) dv += static_cast<double>(wr_d[k]) * mid_dq[k];
                    ref_out[static_cast<size_t>(r) * N + o] = static_cast<float>(dv);
                }
            }
        }

        const size_t f_b = static_cast<size_t>(n_ent) * F * sizeof(float);
        const size_t fa_b = (f_b + 255u) & ~size_t(255u);
        const size_t scr_b = 3u * fa_b + static_cast<size_t>(n_ent) * (F / 32) * 36u;
        const size_t out_b = static_cast<size_t>(n_ent) * N * sizeof(float);

        uint8_t* d_blobs = nullptr;
        unsigned long long* d_gptr = nullptr;
        int32_t *d_gs = nullptr, *d_ng = nullptr, *d_edst = nullptr, *d_etok = nullptr;
        void* d_xq = nullptr;
        CK(cudaMalloc(&d_blobs, h_blobs.size()));
        CK(cudaMemcpy(d_blobs, h_blobs.data(), h_blobs.size(), cudaMemcpyHostToDevice));
        std::vector<unsigned long long> h_gptr(n_exp);
        for (int e = 0; e < n_exp; ++e) h_gptr[e] = reinterpret_cast<unsigned long long>(d_blobs + static_cast<size_t>(e) * es);
        CK(cudaMalloc(&d_gptr, h_gptr.size() * 8));
        CK(cudaMalloc(&d_gs, h_gs.size() * 4));
        CK(cudaMalloc(&d_ng, 4));
        CK(cudaMalloc(&d_edst, n_ent * 4));
        CK(cudaMalloc(&d_etok, n_ent * 4));
        CK(cudaMalloc(&d_xq, h_xq.size() * sizeof(HostQ81Block36)));
        CK(cudaMemcpy(d_gptr, h_gptr.data(), h_gptr.size() * 8, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_gs, h_gs.data(), h_gs.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_ng, &n_exp, 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_edst, h_edst.data(), n_ent * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_etok, h_etok.data(), n_ent * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_xq, h_xq.data(), h_xq.size() * sizeof(HostQ81Block36), cudaMemcpyHostToDevice));

        CanaryBuf d_scr, d_out;
        d_scr.alloc(scr_b);
        d_out.alloc(out_b);

        set_env_portable("STRATA_DEC_SHORT_BATCH_MMA", "1");
        set_env_portable("STRATA_DEC_SHORT_BATCH_MMA_MIN_ENTRIES", "0");
        set_env_portable("STRATA_DEC_COLD_EF_GEMV", c.cold_ef ? "1" : "0");
        reset_env_for_tests();

        const int32_t* d_cold_cnt = nullptr;
        const int32_t* d_cold_idx = nullptr;
        MoeDecodeShortMmaArgs ma{};
        ma.gu_type = c.gu_t; ma.d_type = c.d_t; ma.n_embd = N; ma.n_ff = F;
        ma.gu_row_bytes = gu_rb; ma.d_row_bytes = d_rb; ma.up_off = up_off; ma.down_off = dn_off; ma.blob_bytes = es;
        ma.grp_ptr = d_gptr; ma.grp_start = d_gs; ma.n_groups = d_ng; ma.ent_dst = d_edst; ma.ent_tok = d_etok;
        ma.cap_groups = n_exp; ma.cap_entries = n_ent; ma.x_q8_1 = d_xq;
        ma.scratch = d_scr.ptr();
        ma.out = reinterpret_cast<float*>(d_out.ptr());
        ma.hot_cold_ok = true; ma.min_cnt = 2;
        ma.cold_count_out = &d_cold_cnt; ma.cold_idx_out = &d_cold_idx;

        const int rc = try_moe_decode_short_mma_agx(ma);
        CK(cudaDeviceSynchronize());

        const int exp_rc = all_rows_covered ? 1 : 3;
        std::vector<float> got_out(static_cast<size_t>(n_ent) * N, 0.0f);
        CK(cudaMemcpy(got_out.data(), d_out.ptr(), out_b, cudaMemcpyDeviceToHost));
        const Metrics pm = compare_outputs(got_out.data(), ref_out.data(), n_ent, N);

        // Verify MIN_ENTRIES gate returns 0 immediately when cap_entries < MIN_ENTRIES
        set_env_portable("STRATA_DEC_SHORT_BATCH_MMA_MIN_ENTRIES", "256");
        reset_env_for_tests();
        const int rc_gated = try_moe_decode_short_mma_agx(ma);
        set_env_portable("STRATA_DEC_SHORT_BATCH_MMA_MIN_ENTRIES", "0");
        reset_env_for_tests();

        const bool pass = (rc == exp_rc) && (rc_gated == 0) &&
                          d_scr.check_canaries() && d_out.check_canaries() &&
                          pm.nonfinite == 0 && pm.rel_rmse < 5e-3 && pm.cos_sim > 0.9999 && pm.kl_sym <= 1e-4;
        std::printf("[Short-MMA %-21s rc=%d(exp %d) gate=%d] rel_rmse=%.2e cos=%.6f kl=%.2e -> %s\n",
                    c.tag, rc, exp_rc, rc_gated, pm.rel_rmse, pm.cos_sim, pm.kl_sym,
                    pass ? "PASS" : "FAIL");

        CK(cudaFree(d_blobs)); CK(cudaFree(d_gptr)); CK(cudaFree(d_gs)); CK(cudaFree(d_ng));
        CK(cudaFree(d_edst)); CK(cudaFree(d_etok)); CK(cudaFree(d_xq));
        all_ok = all_ok && pass;
    }

    unset_env_portable("STRATA_DEC_SHORT_BATCH_MMA");
    unset_env_portable("STRATA_DEC_SHORT_BATCH_MMA_MIN_ENTRIES");
    unset_env_portable("STRATA_DEC_COLD_EF_GEMV");
    reset_env_for_tests();
    return all_ok;
}

// =================================================================================================
// 3. 2-CTA/SM INT8 TC Prefill Sanity Parity (Q4_K/Q4_K, Q3_K/IQ4_XS, Q5_K/Q4_K)
// =================================================================================================
bool test_2cta_prefill_parity() {
    bool all_ok = true;
    struct Case { int gu_t; int d_t; const char* tag; };
    const Case cases[] = {
        {T_Q4_K, T_Q4_K,   "2-CTA Q4_K/Q4_K"},
        {T_Q3_K, T_IQ4_XS, "2-CTA Q3_K/IQ4_XS"},
        {T_Q5_K, T_Q4_K,   "2-CTA Q5_K/Q4_K"},
    };
    std::mt19937 rng(7777u);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    set_env_portable("STRATA_PF_MOE_I8_2CTA", "1");
    reset_env_for_tests();

    for (const auto& c : cases) {
        const int n_exp = 3;
        const int cnts[3] = {19, 65, 37};
        const int n_rows = 19 + 65 + 37;
        const int T = 40;
        const size_t gu_rb = static_cast<size_t>(kEmbd / 256) * raw_block_bytes(c.gu_t);
        const size_t d_rb  = static_cast<size_t>(kFF / 256) * raw_block_bytes(c.d_t);
        const size_t up_off = static_cast<size_t>(kFF) * gu_rb;
        const size_t dn_off = 2u * up_off;
        const size_t es = dn_off + static_cast<size_t>(kEmbd) * d_rb;

        std::vector<uint8_t> h_blobs(static_cast<size_t>(n_exp) * es, 0u);
        for (int e = 0; e < n_exp; ++e) {
            uint8_t* eb = h_blobs.data() + static_cast<size_t>(e) * es;
            auto wg = make_random_raw_blocks(c.gu_t, kFF * (kEmbd / 256), 4100u + e * 5 + c.gu_t);
            auto wu = make_random_raw_blocks(c.gu_t, kFF * (kEmbd / 256), 5100u + e * 5 + c.gu_t);
            auto wd = make_random_raw_blocks(c.d_t,  kEmbd * (kFF / 256), 6100u + e * 5 + c.d_t);
            std::memcpy(eb, wg.data(), wg.size());
            std::memcpy(eb + up_off, wu.data(), wu.size());
            std::memcpy(eb + dn_off, wd.data(), wd.size());
        }

        std::vector<float> h_x(static_cast<size_t>(T) * kEmbd);
        for (float& v : h_x) v = nd(rng);
        std::vector<MarlinActQ81Block64> h_xa(static_cast<size_t>(T) * (kEmbd / 64));
        marlin_quantize_act_f32_to_q8_1_cpu(h_x.data(), h_xa.data(), T, kEmbd);

        std::vector<int32_t> h_off = {0, cnts[0], cnts[0] + cnts[1], n_rows};
        std::vector<int32_t> h_src(n_rows);
        for (int i = 0; i < n_rows; ++i) h_src[i] = i % T;

        // CPU ref on first 4 rows across all 3 experts (fast exact check)
        std::vector<int> chk_rows = {0, 18, 19, 83, 84, 120};
        std::vector<float> ref_chk(chk_rows.size() * kEmbd, 0.0f);
        std::vector<float> wr_g(kEmbd), wr_u(kEmbd), wr_d(kFF), mid(kFF);
        std::vector<MarlinActQ81Block64> h_mid_q8(kFF / 64);
        for (size_t ri = 0; ri < chk_rows.size(); ++ri) {
            const int r = chk_rows[ri];
            int e = 0;
            while (e + 1 < n_exp && r >= h_off[e + 1]) ++e;
            const uint8_t* eb = h_blobs.data() + static_cast<size_t>(e) * es;
            const MarlinActQ81Block64* x_row = h_xa.data() + static_cast<size_t>(h_src[r]) * (kEmbd / 64);
            std::vector<float> x_dq(kEmbd);
            for (int b = 0; b < kEmbd / 64; ++b) {
                for (int j = 0; j < 32; ++j) {
                    x_dq[b * 64 + j] = static_cast<float>(x_row[b].qs[j]) * x_row[b].d0;
                    x_dq[b * 64 + 32 + j] = static_cast<float>(x_row[b].qs[32 + j]) * x_row[b].d1;
                }
            }
            for (int o = 0; o < kFF; ++o) {
                dequant_row_fp32(c.gu_t, eb + static_cast<size_t>(o) * gu_rb, kEmbd, wr_g.data());
                dequant_row_fp32(c.gu_t, eb + up_off + static_cast<size_t>(o) * gu_rb, kEmbd, wr_u.data());
                double gv = 0.0, uv = 0.0;
                for (int k = 0; k < kEmbd; ++k) { gv += static_cast<double>(wr_g[k]) * x_dq[k]; uv += static_cast<double>(wr_u[k]) * x_dq[k]; }
                mid[o] = static_cast<float>((gv / (1.0 + std::exp(-gv))) * uv);
            }
            marlin_quantize_act_f32_to_q8_1_cpu(mid.data(), h_mid_q8.data(), 1, kFF);
            std::vector<float> h_dq(kFF);
            for (int b = 0; b < kFF / 64; ++b) {
                for (int j = 0; j < 32; ++j) {
                    h_dq[b * 64 + j] = static_cast<float>(h_mid_q8[b].qs[j]) * h_mid_q8[b].d0;
                    h_dq[b * 64 + 32 + j] = static_cast<float>(h_mid_q8[b].qs[32 + j]) * h_mid_q8[b].d1;
                }
            }
            for (int o = 0; o < kEmbd; ++o) {
                dequant_row_fp32(c.d_t, eb + dn_off + static_cast<size_t>(o) * d_rb, kFF, wr_d.data());
                double dv = 0.0;
                for (int k = 0; k < kFF; ++k) dv += static_cast<double>(wr_d[k]) * h_dq[k];
                ref_chk[ri * kEmbd + o] = static_cast<float>(dv);
            }
        }

        uint8_t* d_blobs = nullptr;
        int32_t *d_off = nullptr, *d_src = nullptr;
        void* d_xa = nullptr;
        CK(cudaMalloc(&d_blobs, h_blobs.size()));
        CK(cudaMemcpy(d_blobs, h_blobs.data(), h_blobs.size(), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_off, h_off.size() * 4));
        CK(cudaMalloc(&d_src, h_src.size() * 4));
        CK(cudaMalloc(&d_xa, h_xa.size() * sizeof(MarlinActQ81Block64)));
        CK(cudaMemcpy(d_off, h_off.data(), h_off.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_src, h_src.data(), h_src.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_xa, h_xa.data(), h_xa.size() * sizeof(MarlinActQ81Block64), cudaMemcpyHostToDevice));

        CanaryBuf d_ha, d_dm;
        d_ha.alloc(static_cast<size_t>(n_rows) * (kFF / 64) * 80u);
        d_dm.alloc(static_cast<size_t>(n_rows) * kEmbd * sizeof(float));

        const uint8_t* blob_ptrs[3] = {d_blobs, d_blobs + es, d_blobs + 2 * es};
        AgxMoeNativeArgs args{};
        args.e0 = 0; args.e1 = n_exp; args.blobs = blob_ptrs;
        args.gu_type = c.gu_t; args.d_type = c.d_t;
        args.gu_row = gu_rb; args.d_row = d_rb; args.up_off = up_off; args.down_off = dn_off;
        args.n_expert = n_exp; args.n_rows = n_rows;
        args.off = d_off; args.xa = d_xa; args.src = d_src;
        args.ha = d_ha.ptr(); args.dm = reinterpret_cast<float*>(d_dm.ptr());

        const bool ok = try_moe_prefill_i8_2cta_native(args);
        CK(cudaDeviceSynchronize());

        std::vector<float> got_all(static_cast<size_t>(n_rows) * kEmbd);
        CK(cudaMemcpy(got_all.data(), d_dm.ptr(), got_all.size() * 4, cudaMemcpyDeviceToHost));
        std::vector<float> got_chk(chk_rows.size() * kEmbd);
        for (size_t ri = 0; ri < chk_rows.size(); ++ri) {
            std::memcpy(got_chk.data() + ri * kEmbd, got_all.data() + static_cast<size_t>(chk_rows[ri]) * kEmbd, kEmbd * 4);
        }
        const Metrics pm = compare_outputs(got_chk.data(), ref_chk.data(), static_cast<int64_t>(chk_rows.size()), kEmbd);
        const bool pass = ok && d_ha.check_canaries() && d_dm.check_canaries() &&
                          pm.nonfinite == 0 && pm.rel_rmse < 5e-3 && pm.cos_sim > 0.9999 && pm.kl_sym <= 1e-4;
        std::printf("[%-18s n_rows=%3d] rel_rmse=%.2e cos=%.6f kl=%.2e -> %s\n",
                    c.tag, n_rows, pm.rel_rmse, pm.cos_sim, pm.kl_sym, pass ? "PASS" : "FAIL");
        CK(cudaFree(d_blobs)); CK(cudaFree(d_off)); CK(cudaFree(d_src)); CK(cudaFree(d_xa));
        all_ok = all_ok && pass;
    }

    unset_env_portable("STRATA_PF_MOE_I8_2CTA");
    reset_env_for_tests();
    return all_ok;
}

// =================================================================================================
// 4. Cold-L2 Microbenchmark Suite (`--bench`) & 1-Shot NCU Targets (`--ncu-short-mma`, `--ncu-2cta`)
// =================================================================================================
__global__ void flush_l2_kernel(uint32_t* buf, size_t n_u32) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n_u32; i += stride) buf[i] += 1u;
}

void run_benchmarks() {
    int dev = 0;
    (void) cudaGetDevice(&dev);
    int sm_cnt = 0, clk_khz = 0, mem_khz = 0, bus_bits = 0;
    (void) cudaDeviceGetAttribute(&sm_cnt, cudaDevAttrMultiProcessorCount, dev);
    (void) cudaDeviceGetAttribute(&clk_khz, cudaDevAttrClockRate, dev);
    (void) cudaDeviceGetAttribute(&mem_khz, cudaDevAttrMemoryClockRate, dev);
    (void) cudaDeviceGetAttribute(&bus_bits, cudaDevAttrMemoryBusWidth, dev);
    const double kPeakTops = (sm_cnt > 0 && clk_khz > 0) ? (static_cast<double>(sm_cnt) * static_cast<double>(clk_khz) * 2.048e-6) : 1.0;
    const double kDramSpecGBs = (mem_khz > 0 && bus_bits > 0) ? (static_cast<double>(mem_khz) * static_cast<double>(bus_bits) * 2.5e-7) : 1.0;
    const double kDramP2GBs = kDramSpecGBs;

    // 96 MiB L2 flush buffer (> 72 MiB Ada L2)
    constexpr size_t kFlushBytes = 96u * 1024u * 1024u;
    uint32_t* d_flush = nullptr;
    CK(cudaMalloc(&d_flush, kFlushBytes));
    CK(cudaMemset(d_flush, 0, kFlushBytes));
    auto flush_l2 = [&]() {
        flush_l2_kernel<<<1024, 256>>>(d_flush, kFlushBytes / 4u);
    };

    cudaEvent_t ev0, ev1;
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));

    // ---- PART A0: Single Saturated Dense GEMM Peak TOPS & % SOL (128 SMs fully loaded) ----
    std::printf("\n=== [BENCH 1A] SINGLE SATURATED DENSE GEMM PEAK TOPS (vs %.1f TOPS INT8 TC / %.0f GB/s P2) ===\n",
                kPeakTops, kDramP2GBs);
    std::printf("%-34s | %9s | %8s | %7s | %8s | %7s\n",
                "Kernel / Dense Shape", "Time(ms)", "TOPS", "%TC SOL", "Eff GB/s", "%BW P2");
    std::printf("-----------------------------------+-----------+----------+---------+----------+--------\n");

    struct DenseBench { int qt; int64_t M; int64_t N; int64_t K; const char* lbl; };
    const DenseBench dense_list[] = {
        {kMarlinTypeQ4K,    2048, 2048, 2048, "Marlin Q4_K   BM128 2048x2048x2048"},
        {kMarlinTypeIQ4XS,  2048, 2048, 2048, "Marlin IQ4_XS BM128 2048x2048x2048"},
        {kMarlinTypeIQ3S,   2048, 2048, 2048, "Marlin IQ3_S  BM128 2048x2048x2048"},
        {kMarlinTypeQ4K,     512, 4096, 2048, "Marlin Q4_K   BM128  512x4096x2048"},
        {kMarlinTypeIQ4XS,   512, 4096, 2048, "Marlin IQ4_XS BM128  512x4096x2048"},
    };
    for (const auto& b : dense_list) {
        const size_t tile_b = marlin_v2_payload_bytes(b.qt, b.N, b.K);
        const size_t raw_b  = marlin_v2_raw_bytes(b.qt, b.N, b.K);
        const size_t act_b  = static_cast<size_t>(b.M * (b.K / 64)) * 80u;
        const size_t out_b  = static_cast<size_t>(b.M * b.N) * sizeof(float);
        uint8_t *d_raw = nullptr, *d_tiles = nullptr, *d_act = nullptr;
        float* d_out = nullptr;
        CK(cudaMalloc(&d_raw, raw_b)); CK(cudaMemset(d_raw, 0x33, raw_b));
        CK(cudaMalloc(&d_tiles, tile_b));
        marlin_repack_gpu_agx(b.qt, d_raw, d_tiles, b.N, b.K, nullptr, true);
        CK(cudaMalloc(&d_act, act_b)); CK(cudaMemset(d_act, 0x11, act_b));
        CK(cudaMalloc(&d_out, out_b));
        CK(cudaDeviceSynchronize());
        for (int w = 0; w < 3; ++w) {
            try_marlin_tc_gemm_prefill_agx(b.qt, d_act, d_tiles, d_out, b.M, b.N, b.K, nullptr, true);
        }
        CK(cudaDeviceSynchronize());
        constexpr int kIters = 10;
        double sum_ms = 0.0;
        for (int it = 0; it < kIters; ++it) {
            flush_l2();
            CK(cudaEventRecord(ev0));
            try_marlin_tc_gemm_prefill_agx(b.qt, d_act, d_tiles, d_out, b.M, b.N, b.K, nullptr, true);
            CK(cudaEventRecord(ev1));
            CK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CK(cudaEventElapsedTime(&ms, ev0, ev1));
            sum_ms += ms;
        }
        const double avg_ms = sum_ms / kIters;
        const double ops = 2.0 * static_cast<double>(b.M) * b.N * b.K;
        const double tops = ops / (avg_ms * 1e9);
        const double bw = static_cast<double>(tile_b) / (avg_ms * 1e6);
        std::printf("%-34s | %9.3f | %8.1f | %6.1f%% | %8.1f | %6.1f%%\n",
                    b.lbl, avg_ms, tops, 100.0 * tops / kPeakTops, bw, 100.0 * bw / kDramP2GBs);
        CK(cudaFree(d_raw)); CK(cudaFree(d_tiles)); CK(cudaFree(d_act)); CK(cudaFree(d_out));
    }

    // ---- PART A: Prefill Marlin (BM=64 & BM=128, grid.z=E single launch) vs 2-CTA on Qwen4 MoE Shapes ----
    std::printf("\n=== [BENCH 1B] BATCHED E=32 MOE PREFILL: MARLIN (grid.z=32) vs 2-CTA (vs %.1f TOPS / %.0f GB/s P2) ===\n",
                kPeakTops, kDramP2GBs);
    std::printf("%-30s | %9s | %8s | %7s | %8s | %7s\n",
                "Kernel / Shape (E=32 batched)", "Time(ms)", "TOPS", "%TC SOL", "Eff GB/s", "%BW P2");
    std::printf("-------------------------------+-----------+----------+---------+----------+--------\n");

    struct PfBench { int qt; int64_t M; int64_t N; int64_t K; bool is_gu; const char* lbl; };
    const PfBench pf_list[] = {
        {kMarlinTypeQ4K,    64, 1024, 2048, true,  "Q4_K   M=64  GU 1024x2048"},
        {kMarlinTypeIQ4XS,  64, 1024, 2048, true,  "IQ4_XS M=64  GU 1024x2048"},
        {kMarlinTypeQ4K,    64, 2048,  512, false, "Q4_K   M=64  DN 2048x512 "},
        {kMarlinTypeIQ4XS,  64, 2048,  512, false, "IQ4_XS M=64  DN 2048x512 "},
        {kMarlinTypeQ4K,   128, 1024, 2048, true,  "Q4_K   M=128 GU 1024x2048"},
        {kMarlinTypeIQ4XS, 128, 1024, 2048, true,  "IQ4_XS M=128 GU 1024x2048"},
        {kMarlinTypeQ4K,   256, 1024, 2048, true,  "Q4_K   M=256 GU 1024x2048"},
        {kMarlinTypeIQ4XS, 256, 1024, 2048, true,  "IQ4_XS M=256 GU 1024x2048"},
        {kMarlinTypeQ4K,   256, 2048,  512, false, "Q4_K   M=256 DN 2048x512 "},
        {kMarlinTypeIQ4XS, 256, 2048,  512, false, "IQ4_XS M=256 DN 2048x512 "},
    };

    constexpr int kBenchExperts = 32;  // 32 distinct expert matrices (~40-44 MiB total weights -> << 1 GiB)
    set_env_portable("STRATA_PF_MOE_I8_2CTA", "1");
    reset_env_for_tests();

    for (const auto& b : pf_list) {
        const size_t tile_bytes_1 = marlin_v2_payload_bytes(b.qt, b.N, b.K);
        const size_t raw_bytes_1  = marlin_v2_raw_bytes(b.qt, b.N, b.K);
        const size_t act_bytes_1  = static_cast<size_t>(b.M * (b.K / 64)) * 80u;
        const size_t out_bytes_1  = static_cast<size_t>(b.M * b.N) * sizeof(float);

        // Allocate Marlin buffers (E distinct weight matrices, E distinct act/out slices)
        uint8_t *d_raw = nullptr, *d_tiles = nullptr, *d_act = nullptr;
        float* d_out = nullptr;
        CK(cudaMalloc(&d_raw, raw_bytes_1));
        CK(cudaMemset(d_raw, 0x33, raw_bytes_1));
        CK(cudaMalloc(&d_tiles, tile_bytes_1 * kBenchExperts));
        for (int e = 0; e < kBenchExperts; ++e) {
            marlin_repack_gpu_agx(b.qt, d_raw, d_tiles + e * tile_bytes_1, b.N, b.K, nullptr, true);
        }
        CK(cudaMalloc(&d_act, act_bytes_1 * kBenchExperts));
        CK(cudaMemset(d_act, 0x11, act_bytes_1 * kBenchExperts));
        CK(cudaMalloc(&d_out, out_bytes_1 * kBenchExperts));
        CK(cudaDeviceSynchronize());

        // Warmup Marlin (single batched grid.z=E launch — apples-to-apples vs 2-CTA)
        for (int w = 0; w < 3; ++w) {
            try_marlin_tc_gemm_prefill_batched_agx(b.qt, d_act, d_tiles, d_out,
                                                   b.M, b.N, b.K, kBenchExperts, nullptr, true);
        }
        CK(cudaDeviceSynchronize());

        constexpr int kIters = 10;
        double sum_ms = 0.0;
        for (int it = 0; it < kIters; ++it) {
            flush_l2();
            CK(cudaEventRecord(ev0));
            try_marlin_tc_gemm_prefill_batched_agx(b.qt, d_act, d_tiles, d_out,
                                                   b.M, b.N, b.K, kBenchExperts, nullptr, true);
            CK(cudaEventRecord(ev1));
            CK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CK(cudaEventElapsedTime(&ms, ev0, ev1));
            sum_ms += ms;
        }
        const double marlin_ms = sum_ms / kIters;
        const double ops = 2.0 * static_cast<double>(kBenchExperts) * b.M * b.N * b.K;
        const double marlin_tops = ops / (marlin_ms * 1e9);
        const double marlin_bw = static_cast<double>(tile_bytes_1 * kBenchExperts) / (marlin_ms * 1e6);
        std::printf("Marlin %-23s | %9.3f | %8.1f | %6.1f%% | %8.1f | %6.1f%%\n",
                    b.lbl, marlin_ms, marlin_tops, 100.0 * marlin_tops / kPeakTops,
                    marlin_bw, 100.0 * marlin_bw / kDramP2GBs);

        CK(cudaFree(d_raw)); CK(cudaFree(d_tiles)); CK(cudaFree(d_act)); CK(cudaFree(d_out));

        // Apples-to-apples 2-CTA stage benchmark (E=32 experts, M rows each)
        const size_t gu_rb = static_cast<size_t>(kEmbd / 256) * raw_block_bytes(b.qt);
        const size_t d_rb  = static_cast<size_t>(kFF / 256) * raw_block_bytes(b.qt);
        const size_t up_off = static_cast<size_t>(kFF) * gu_rb;
        const size_t dn_off = 2u * up_off;
        const size_t es = dn_off + static_cast<size_t>(kEmbd) * d_rb;
        const int64_t n_rows = static_cast<int64_t>(kBenchExperts) * b.M;
        uint8_t* d_blobs = nullptr;
        CK(cudaMalloc(&d_blobs, es * kBenchExperts));
        CK(cudaMemset(d_blobs, 0x33, es * kBenchExperts));
        std::vector<const uint8_t*> bptrs(kBenchExperts);
        std::vector<int32_t> h_off(kBenchExperts + 1);
        std::vector<int32_t> h_src(n_rows);
        for (int e = 0; e <= kBenchExperts; ++e) h_off[e] = static_cast<int32_t>(e * b.M);
        for (int e = 0; e < kBenchExperts; ++e) bptrs[e] = d_blobs + e * es;
        for (int64_t r = 0; r < n_rows; ++r) h_src[r] = static_cast<int32_t>(r % b.M);

        int32_t *d_off = nullptr, *d_src = nullptr;
        void *d_xa = nullptr, *d_ha = nullptr;
        float* d_dm = nullptr;
        CK(cudaMalloc(&d_off, h_off.size() * 4));
        CK(cudaMalloc(&d_src, h_src.size() * 4));
        CK(cudaMemcpy(d_off, h_off.data(), h_off.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_src, h_src.data(), h_src.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_xa, static_cast<size_t>(b.M) * (kEmbd / 64) * 80u));
        CK(cudaMemset(d_xa, 0x11, static_cast<size_t>(b.M) * (kEmbd / 64) * 80u));
        CK(cudaMalloc(&d_ha, static_cast<size_t>(n_rows) * (kFF / 64) * 80u));
        CK(cudaMemset(d_ha, 0x11, static_cast<size_t>(n_rows) * (kFF / 64) * 80u));
        CK(cudaMalloc(&d_dm, static_cast<size_t>(n_rows) * kEmbd * sizeof(float)));

        AgxMoeNativeArgs args{};
        args.e0 = 0; args.e1 = kBenchExperts; args.blobs = bptrs.data();
        args.gu_type = b.qt; args.d_type = b.qt;
        args.gu_row = gu_rb; args.d_row = d_rb; args.up_off = up_off; args.down_off = dn_off;
        args.n_expert = kBenchExperts; args.n_rows = n_rows;
        args.off = d_off; args.xa = d_xa; args.src = d_src; args.ha = d_ha; args.dm = d_dm;

        for (int w = 0; w < 3; ++w) {
            if (b.is_gu) try_moe_prefill_kscalar_gu_stage_agx(args);
            else try_moe_prefill_kscalar_down_stage_agx(args, false);
        }
        CK(cudaDeviceSynchronize());

        double sum2_ms = 0.0;
        for (int it = 0; it < kIters; ++it) {
            flush_l2();
            CK(cudaEventRecord(ev0));
            if (b.is_gu) try_moe_prefill_kscalar_gu_stage_agx(args);
            else try_moe_prefill_kscalar_down_stage_agx(args, false);
            CK(cudaEventRecord(ev1));
            CK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CK(cudaEventElapsedTime(&ms, ev0, ev1));
            sum2_ms += ms;
        }
        const double cta2_ms = sum2_ms / kIters;
        const double cta2_tops = ops / (cta2_ms * 1e9);
        const double cta2_bw = static_cast<double>(raw_bytes_1 * kBenchExperts) / (cta2_ms * 1e6);
        std::printf("2-CTA  %-23s | %9.3f | %8.1f | %6.1f%% | %8.1f | %6.1f%%  (Marlin %.2fx)\n",
                    b.lbl, cta2_ms, cta2_tops, 100.0 * cta2_tops / kPeakTops,
                    cta2_bw, 100.0 * cta2_bw / kDramP2GBs, cta2_ms / marlin_ms);

        CK(cudaFree(d_blobs)); CK(cudaFree(d_off)); CK(cudaFree(d_src));
        CK(cudaFree(d_xa)); CK(cudaFree(d_ha)); CK(cudaFree(d_dm));
    }

    // ---- PART A2: Upgraded kscalar v2 (TR=128, E=32 x M=128 = 4096 rows -> 512 tokens/8-experts eq.) ----
    std::printf("\n=== [BENCH 1C] KSCALAR V2 (TR=128, E=32 x M=128 = 4096 rows) PEAK TOPS ===\n");
    std::printf("%-34s | %9s | %8s | %7s | %8s | %7s\n",
                "kscalar v2 Kernel (TR=128)", "Time(ms)", "TOPS", "%TC SOL", "Eff GB/s", "%BW P2");
    std::printf("-----------------------------------+-----------+----------+---------+----------+--------\n");
    {
        struct KsBench { int qt; bool is_gu; const char* lbl; };
        const KsBench ks_list[] = {
            {T_IQ4_XS, true,  "kscalar-v2 IQ4_XS M=128 GU 1024x2048"},
            {T_IQ4_XS, false, "kscalar-v2 IQ4_XS M=128 DN 2048x512 "},
            {T_Q4_K,   true,  "kscalar-v2 Q4_K   M=128 GU 1024x2048"},
            {T_Q4_K,   false, "kscalar-v2 Q4_K   M=128 DN 2048x512 "},
        };
        constexpr int kKsE = 32;
        constexpr int kKsM = 128;
        constexpr int64_t kKsRows = static_cast<int64_t>(kKsE) * kKsM;  // 4096 -> TR=128.
        set_env_portable("STRATA_PF_MOE_I8_2CTA", "1");
        unset_env_portable("STRATA_PF_MOE_HYBRID_DISPATCH");
        reset_env_for_tests();
        reset_moe_kqp_marlin_env_for_tests();
        for (const auto& kb : ks_list) {
            const size_t gu_rb = static_cast<size_t>(kEmbd / 256) * raw_block_bytes(kb.qt);
            const size_t d_rb  = static_cast<size_t>(kFF / 256) * raw_block_bytes(kb.qt);
            const size_t up_off = static_cast<size_t>(kFF) * gu_rb;
            const size_t dn_off = 2u * up_off;
            const size_t es = dn_off + static_cast<size_t>(kEmbd) * d_rb;
            uint8_t* d_blobs = nullptr;
            CK(cudaMalloc(&d_blobs, es * kKsE));
            CK(cudaMemset(d_blobs, 0x33, es * kKsE));
            std::vector<const uint8_t*> bptrs(kKsE);
            std::vector<int32_t> h_off(kKsE + 1), h_src(kKsRows);
            for (int e = 0; e <= kKsE; ++e) h_off[e] = e * kKsM;
            for (int e = 0; e < kKsE; ++e) bptrs[e] = d_blobs + e * es;
            for (int64_t r = 0; r < kKsRows; ++r) h_src[r] = static_cast<int32_t>(r % kKsM);
            int32_t *d_off = nullptr, *d_src = nullptr;
            void *d_xa = nullptr, *d_ha = nullptr;
            float* d_dm = nullptr;
            CK(cudaMalloc(&d_off, h_off.size() * 4));
            CK(cudaMalloc(&d_src, h_src.size() * 4));
            CK(cudaMemcpy(d_off, h_off.data(), h_off.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_src, h_src.data(), h_src.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMalloc(&d_xa, static_cast<size_t>(kKsM) * (kEmbd / 64) * 80u));
            CK(cudaMemset(d_xa, 0x11, static_cast<size_t>(kKsM) * (kEmbd / 64) * 80u));
            CK(cudaMalloc(&d_ha, static_cast<size_t>(kKsRows) * (kFF / 64) * 80u));
            CK(cudaMemset(d_ha, 0x11, static_cast<size_t>(kKsRows) * (kFF / 64) * 80u));
            CK(cudaMalloc(&d_dm, static_cast<size_t>(kKsRows) * kEmbd * sizeof(float)));
            AgxMoeNativeArgs args{};
            args.e0 = 0; args.e1 = kKsE; args.blobs = bptrs.data();
            args.gu_type = kb.qt; args.d_type = kb.qt;
            args.gu_row = gu_rb; args.d_row = d_rb; args.up_off = up_off; args.down_off = dn_off;
            args.n_expert = kKsE; args.n_rows = kKsRows;
            args.off = d_off; args.xa = d_xa; args.src = d_src; args.ha = d_ha; args.dm = d_dm;
            for (int w = 0; w < 3; ++w) {
                if (kb.is_gu) try_moe_prefill_kscalar_gu_stage_agx(args);
                else try_moe_prefill_kscalar_down_stage_agx(args, false);
            }
            CK(cudaDeviceSynchronize());
            constexpr int kIters = 10;
            double sum_ms = 0.0;
            for (int it = 0; it < kIters; ++it) {
                flush_l2();
                CK(cudaEventRecord(ev0));
                if (kb.is_gu) try_moe_prefill_kscalar_gu_stage_agx(args);
                else try_moe_prefill_kscalar_down_stage_agx(args, false);
                CK(cudaEventRecord(ev1));
                CK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CK(cudaEventElapsedTime(&ms, ev0, ev1));
                sum_ms += ms;
            }
            const double avg_ms = sum_ms / kIters;
            const int64_t N_dim = kb.is_gu ? 1024 : 2048;
            const int64_t K_dim = kb.is_gu ? 2048 : 512;
            const double ops = 2.0 * static_cast<double>(kKsE) * kKsM * N_dim * K_dim;
            const double tops = ops / (avg_ms * 1e9);
            const size_t raw_b1 = kb.is_gu ? (2u * kFF * gu_rb) : (kEmbd * d_rb);
            const double bw = static_cast<double>(raw_b1 * kKsE) / (avg_ms * 1e6);
            std::printf("%-34s | %9.3f | %8.1f | %6.1f%% | %8.1f | %6.1f%%\n",
                        kb.lbl, avg_ms, tops, 100.0 * tops / kPeakTops, bw, 100.0 * bw / kDramP2GBs);
            CK(cudaFree(d_blobs)); CK(cudaFree(d_off)); CK(cudaFree(d_src));
            CK(cudaFree(d_xa)); CK(cudaFree(d_ha)); CK(cudaFree(d_dm));
        }
    }

    // ---- PART B: Decode GB/s & % DRAM SOL (Marlin M=1 GEMV, Swap-AB M=4/8, BM=16, Short-MMA, Cold-EF) ----
    std::printf("\n=== [BENCH 2] DECODE BANDWIDTH & %% DRAM SOL (Cold-L2, vs %.0f GB/s P2 / %.0f GB/s Spec) ===\n",
                kDramP2GBs, kDramSpecGBs);
    std::printf("%-36s | %9s | %8s | %7s | %8s\n",
                "Kernel / Regime (E=32 experts)", "Time(ms)", "GB/s", "%P2 SOL", "%Spec");
    std::printf("-------------------------------------+-----------+----------+---------+---------\n");

    struct DecBench { int qt; int64_t M; int64_t N; int64_t K; const char* lbl; };
    const DecBench dec_list[] = {
        {kMarlinTypeQ4K,    1, 1024, 2048, "Marlin M=1 GEMV  Q4_K   1024x2048"},
        {kMarlinTypeIQ4XS,  1, 1024, 2048, "Marlin M=1 GEMV  IQ4_XS 1024x2048"},
        {kMarlinTypeQ4K,    1, 2048,  512, "Marlin M=1 GEMV  Q4_K   2048x512 "},
        {kMarlinTypeIQ4XS,  1, 2048,  512, "Marlin M=1 GEMV  IQ4_XS 2048x512 "},
        {kMarlinTypeQ4K,    4, 1024, 2048, "Marlin SwapAB M4 Q4_K   1024x2048"},
        {kMarlinTypeIQ4XS,  4, 1024, 2048, "Marlin SwapAB M4 IQ4_XS 1024x2048"},
        {kMarlinTypeQ4K,    8, 1024, 2048, "Marlin SwapAB M8 Q4_K   1024x2048"},
        {kMarlinTypeIQ4XS,  8, 1024, 2048, "Marlin SwapAB M8 IQ4_XS 1024x2048"},
        {kMarlinTypeQ4K,    8, 2048,  512, "Marlin SwapAB M8 Q4_K   2048x512 "},
        {kMarlinTypeQ4K,   16, 1024, 2048, "Marlin BM=16 M16 Q4_K   1024x2048"},
    };

    for (const auto& b : dec_list) {
        const size_t tile_bytes_1 = marlin_v2_payload_bytes(b.qt, b.N, b.K);
        const size_t raw_bytes_1  = marlin_v2_raw_bytes(b.qt, b.N, b.K);
        const size_t act_bytes_1  = static_cast<size_t>(b.M * (b.K / 64)) * 80u;
        const size_t out_bytes_1  = static_cast<size_t>(b.M * b.N) * sizeof(float);

        uint8_t *d_raw = nullptr, *d_tiles = nullptr, *d_act = nullptr;
        float* d_out = nullptr;
        CK(cudaMalloc(&d_raw, raw_bytes_1));
        CK(cudaMemset(d_raw, 0x33, raw_bytes_1));
        CK(cudaMalloc(&d_tiles, tile_bytes_1 * kBenchExperts));
        for (int e = 0; e < kBenchExperts; ++e) {
            marlin_repack_gpu_agx(b.qt, d_raw, d_tiles + e * tile_bytes_1, b.N, b.K, nullptr, true);
        }
        CK(cudaMalloc(&d_act, act_bytes_1 * kBenchExperts));
        CK(cudaMemset(d_act, 0x11, act_bytes_1 * kBenchExperts));
        CK(cudaMalloc(&d_out, out_bytes_1 * kBenchExperts));
        CK(cudaDeviceSynchronize());

        for (int w = 0; w < 3; ++w) {
            try_marlin_tc_gemm_decode_batched_agx(b.qt, d_act, d_tiles, d_out,
                                                  b.M, b.N, b.K, kBenchExperts, nullptr, true);
        }
        CK(cudaDeviceSynchronize());

        constexpr int kIters = 15;
        double sum_ms = 0.0;
        for (int it = 0; it < kIters; ++it) {
            flush_l2();
            CK(cudaEventRecord(ev0));
            try_marlin_tc_gemm_decode_batched_agx(b.qt, d_act, d_tiles, d_out,
                                                  b.M, b.N, b.K, kBenchExperts, nullptr, true);
            CK(cudaEventRecord(ev1));
            CK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CK(cudaEventElapsedTime(&ms, ev0, ev1));
            sum_ms += ms;
        }
        const double avg_ms = sum_ms / kIters;
        const double bw = static_cast<double>(tile_bytes_1 * kBenchExperts) / (avg_ms * 1e6);
        std::printf("%-36s | %9.4f | %8.1f | %6.1f%% | %7.1f%%\n",
                    b.lbl, avg_ms, bw, 100.0 * bw / kDramP2GBs, 100.0 * bw / kDramSpecGBs);
        CK(cudaFree(d_raw)); CK(cudaFree(d_tiles)); CK(cudaFree(d_act)); CK(cudaFree(d_out));
    }

    // ---- Short-Batch MMA & Cold-EF GEMV Decode Bandwidth ----
    struct ShortMmaBench { int gu_t; int d_t; int n_exp; int cnt_per_exp; bool cold_ef; const char* lbl; };
    const ShortMmaBench short_mma_list[] = {
        {T_Q3_K,   T_IQ4_XS, 32, 4, false, "Short-MMA       Q3_K/IQ4_XS (c=4) "},
        {T_Q4_K,   T_Q4_K,   32, 4, false, "Short-MMA       Q4_K/Q4_K   (c=4) "},
        {T_IQ4_XS, T_IQ4_XS, 32, 4, false, "Short-MMA       IQ4_XS/IQ4  (c=4) "},
        {T_Q4_K,   T_Q4_K,   32, 1, true,  "Short-MMA ColdF Q4_K/Q4_K   (c=1) "},
        {T_IQ4_XS, T_IQ4_XS, 32, 1, true,  "Short-MMA ColdF IQ4_XS/IQ4  (c=1) "},
    };
    for (const auto& w : short_mma_list) {
        const int n_ent = w.n_exp * w.cnt_per_exp;
        const size_t gu_rb = static_cast<size_t>(kEmbd / 256) * raw_block_bytes(w.gu_t);
        const size_t d_rb  = static_cast<size_t>(kFF / 256) * raw_block_bytes(w.d_t);
        const size_t up_off = (static_cast<size_t>(kFF) * gu_rb + 15u) & ~size_t(15u);
        const size_t dn_off = (up_off + static_cast<size_t>(kFF) * gu_rb + 15u) & ~size_t(15u);
        const size_t es = (dn_off + static_cast<size_t>(kEmbd) * d_rb + 15u) & ~size_t(15u);

        uint8_t* d_blobs = nullptr;
        CK(cudaMalloc(&d_blobs, es * w.n_exp));
        CK(cudaMemset(d_blobs, 0x33, es * w.n_exp));
        std::vector<unsigned long long> h_gptr(w.n_exp);
        std::vector<int32_t> h_gs(w.n_exp + 1), h_edst(n_ent), h_etok(n_ent);
        for (int e = 0; e < w.n_exp; ++e) {
            h_gptr[e] = reinterpret_cast<unsigned long long>(d_blobs + e * es);
            h_gs[e] = e * w.cnt_per_exp;
        }
        h_gs[w.n_exp] = n_ent;
        for (int i = 0; i < n_ent; ++i) { h_edst[i] = i; h_etok[i] = i % 16; }

        unsigned long long* d_gptr = nullptr;
        int32_t *d_gs = nullptr, *d_ng = nullptr, *d_edst = nullptr, *d_etok = nullptr;
        void *d_xq = nullptr, *d_scr = nullptr;
        float* d_out = nullptr;
        const size_t f_b = static_cast<size_t>(n_ent) * kFF * sizeof(float);
        const size_t fa_b = (f_b + 255u) & ~size_t(255u);
        const size_t scr_b = 3u * fa_b + static_cast<size_t>(n_ent) * (kFF / 32) * 36u;
        CK(cudaMalloc(&d_gptr, h_gptr.size() * 8));
        CK(cudaMalloc(&d_gs, h_gs.size() * 4));
        CK(cudaMalloc(&d_ng, 4));
        CK(cudaMalloc(&d_edst, n_ent * 4));
        CK(cudaMalloc(&d_etok, n_ent * 4));
        CK(cudaMalloc(&d_xq, 16u * (kEmbd / 32) * 36u));
        CK(cudaMalloc(&d_scr, scr_b));
        CK(cudaMalloc(&d_out, static_cast<size_t>(n_ent) * kEmbd * sizeof(float)));
        CK(cudaMemcpy(d_gptr, h_gptr.data(), h_gptr.size() * 8, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_gs, h_gs.data(), h_gs.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_ng, &w.n_exp, 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_edst, h_edst.data(), n_ent * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_etok, h_etok.data(), n_ent * 4, cudaMemcpyHostToDevice));
        CK(cudaMemset(d_xq, 0x11, 16u * (kEmbd / 32) * 36u));

        set_env_portable("STRATA_DEC_SHORT_BATCH_MMA", "1");
        set_env_portable("STRATA_DEC_COLD_EF_GEMV", w.cold_ef ? "1" : "0");
        reset_env_for_tests();

        const int32_t* d_cc = nullptr;
        const int32_t* d_ci = nullptr;
        MoeDecodeShortMmaArgs ma{};
        ma.gu_type = w.gu_t; ma.d_type = w.d_t; ma.n_embd = kEmbd; ma.n_ff = kFF;
        ma.gu_row_bytes = gu_rb; ma.d_row_bytes = d_rb; ma.up_off = up_off; ma.down_off = dn_off; ma.blob_bytes = es;
        ma.grp_ptr = d_gptr; ma.grp_start = d_gs; ma.n_groups = d_ng; ma.ent_dst = d_edst; ma.ent_tok = d_etok;
        ma.cap_groups = w.n_exp; ma.cap_entries = n_ent; ma.x_q8_1 = d_xq; ma.scratch = d_scr; ma.out = d_out;
        ma.hot_cold_ok = true; ma.min_cnt = 2; ma.cold_count_out = &d_cc; ma.cold_idx_out = &d_ci;

        for (int warm = 0; warm < 3; ++warm) try_moe_decode_short_mma_agx(ma);
        CK(cudaDeviceSynchronize());

        constexpr int kIters = 15;
        double sum_ms = 0.0;
        for (int it = 0; it < kIters; ++it) {
            flush_l2();
            CK(cudaEventRecord(ev0));
            try_moe_decode_short_mma_agx(ma);
            CK(cudaEventRecord(ev1));
            CK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CK(cudaEventElapsedTime(&ms, ev0, ev1));
            sum_ms += ms;
        }
        const double avg_ms = sum_ms / kIters;
        const double bytes_w = static_cast<double>(w.n_exp) * static_cast<double>(2u * kFF * gu_rb + kEmbd * d_rb);
        const double bw = bytes_w / (avg_ms * 1e6);
        std::printf("%-36s | %9.4f | %8.1f | %6.1f%% | %7.1f%%\n",
                    w.lbl, avg_ms, bw, 100.0 * bw / kDramP2GBs, 100.0 * bw / kDramSpecGBs);

        CK(cudaFree(d_blobs)); CK(cudaFree(d_gptr)); CK(cudaFree(d_gs)); CK(cudaFree(d_ng));
        CK(cudaFree(d_edst)); CK(cudaFree(d_etok)); CK(cudaFree(d_xq)); CK(cudaFree(d_scr)); CK(cudaFree(d_out));
    }

    // ---- PART B2: Live Ragged Decode (Marlin vs Raw native_expert_grouped at T=1, T=5 --spec 4, T=16) ----
    std::printf("\n=== [BENCH 2B] LIVE RAGGED DECODE: MARLIN vs RAW native_expert_grouped (T=1, T=5 --spec 4, T=16) ===\n");
    std::printf("%-38s | %9s | %9s | %8s\n",
                "Regime (Q4_K/Q4_K, N=2048, FF=512)", "Marlin ms", "Raw ms", "Speedup");
    std::printf("---------------------------------------+-----------+-----------+---------\n");
    {
        struct LiveDecCase { int T; int n_exp; int cnt_each; const char* lbl; };
        const LiveDecCase ldc[] = {
            { 1,  8, 1, "T=1  C1      (8 exp x 1  =  8 ent)"},
            { 5, 36, 1, "T=5  --spec4 (36 exp x 1 = 36 ent)"},
            {16, 48, 3, "T=16 B=16    (48 exp x 3 =144 ent)"},
        };
        set_env_portable("STRATA_MARLIN_REPACK", "1");
        reset_env_for_tests();
        reset_moe_kqp_marlin_env_for_tests();
        const size_t raw_gu_rb = static_cast<size_t>(kEmbd / 256) * raw_block_bytes(T_Q4_K);
        const size_t raw_d_rb  = static_cast<size_t>(kFF / 256) * raw_block_bytes(T_Q4_K);
        const size_t raw_up_off = static_cast<size_t>(kFF) * raw_gu_rb;
        const size_t raw_dn_off = 2u * raw_up_off;
        const size_t raw_es = raw_dn_off + static_cast<size_t>(kEmbd) * raw_d_rb;
        const size_t m_up_off = marlin_v2_payload_bytes(T_Q4_K, kFF, kEmbd);
        const size_t m_dn_off = 2u * m_up_off;
        const size_t m_es = m_dn_off + marlin_v2_payload_bytes(T_Q4_K, kEmbd, kFF);
        MarlinLayerSpec sp{};
        sp.on = true; sp.gu_type = T_Q4_K; sp.d_type = T_Q4_K; sp.n_embd = kEmbd; sp.n_ff = kFF;
        marlin_set_layers_agx({sp});
        strata::kernels::NativeExpertLayout L_raw = strata::kernels::native_expert_layout(T_Q4_K, T_Q4_K, kEmbd, kFF);
        strata::kernels::NativeExpertLayout L_marlin = L_raw;
        L_marlin.marlin = true;

        for (const auto& lc : ldc) {
            const int n_ent = lc.n_exp * lc.cnt_each;
            uint8_t *d_raw = nullptr, *d_ms = nullptr;
            CK(cudaMalloc(&d_raw, static_cast<size_t>(lc.n_exp) * raw_es));
            CK(cudaMemset(d_raw, 0x33, static_cast<size_t>(lc.n_exp) * raw_es));
            CK(cudaMalloc(&d_ms, static_cast<size_t>(lc.n_exp) * m_es));
            std::vector<unsigned long long> h_gr(lc.n_exp), h_gm(lc.n_exp);
            std::vector<int32_t> h_gs(lc.n_exp + 1), h_edst(n_ent), h_etok(n_ent);
            for (int e = 0; e < lc.n_exp; ++e) {
                const uint8_t* se = d_raw + static_cast<size_t>(e) * raw_es;
                uint8_t* de = d_ms + static_cast<size_t>(e) * m_es;
                marlin_repack_gpu_agx(T_Q4_K, se, de, kFF, kEmbd, nullptr, true);
                marlin_repack_gpu_agx(T_Q4_K, se + raw_up_off, de + m_up_off, kFF, kEmbd, nullptr, true);
                marlin_repack_gpu_agx(T_Q4_K, se + raw_dn_off, de + m_dn_off, kEmbd, kFF, nullptr, true);
                h_gr[e] = reinterpret_cast<unsigned long long>(se);
                h_gm[e] = reinterpret_cast<unsigned long long>(de);
                h_gs[e] = e * lc.cnt_each;
            }
            h_gs[lc.n_exp] = n_ent;
            for (int i = 0; i < n_ent; ++i) { h_edst[i] = i; h_etok[i] = i % lc.T; }
            unsigned long long *d_gr = nullptr, *d_gm = nullptr;
            int32_t *d_gs = nullptr, *d_ng = nullptr, *d_edst = nullptr, *d_etok = nullptr;
            void *d_xq = nullptr, *d_scr = nullptr;
            float* d_out = nullptr;
            const size_t scr_b = strata::kernels::native_expert_scratch_bytes(n_ent, kFF);
            CK(cudaMalloc(&d_gr, h_gr.size() * 8)); CK(cudaMalloc(&d_gm, h_gm.size() * 8));
            CK(cudaMalloc(&d_gs, h_gs.size() * 4)); CK(cudaMalloc(&d_ng, 4));
            CK(cudaMalloc(&d_edst, n_ent * 4)); CK(cudaMalloc(&d_etok, n_ent * 4));
            CK(cudaMalloc(&d_xq, static_cast<size_t>(lc.T) * (kEmbd / 32) * 36u));
            CK(cudaMalloc(&d_scr, scr_b));
            CK(cudaMalloc(&d_out, static_cast<size_t>(n_ent) * kEmbd * sizeof(float)));
            CK(cudaMemcpy(d_gr, h_gr.data(), h_gr.size() * 8, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_gm, h_gm.data(), h_gm.size() * 8, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_gs, h_gs.data(), h_gs.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_ng, &lc.n_exp, 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_edst, h_edst.data(), n_ent * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_etok, h_etok.data(), n_ent * 4, cudaMemcpyHostToDevice));
            CK(cudaMemset(d_xq, 0x11, static_cast<size_t>(lc.T) * (kEmbd / 32) * 36u));

            for (int w = 0; w < 3; ++w) {
                strata::kernels::native_expert_grouped(L_marlin, d_gm, d_gs, d_ng, d_edst, d_etok, lc.n_exp, n_ent, d_xq, d_scr, d_out, nullptr, 0);
                strata::kernels::native_expert_grouped(L_raw,    d_gr, d_gs, d_ng, d_edst, d_etok, lc.n_exp, n_ent, d_xq, d_scr, d_out, nullptr, 0);
            }
            CK(cudaDeviceSynchronize());
            constexpr int kIters = 15;
            double m_ms = 0.0, r_ms = 0.0;
            for (int it = 0; it < kIters; ++it) {
                flush_l2();
                CK(cudaEventRecord(ev0));
                strata::kernels::native_expert_grouped(L_marlin, d_gm, d_gs, d_ng, d_edst, d_etok, lc.n_exp, n_ent, d_xq, d_scr, d_out, nullptr, 0);
                CK(cudaEventRecord(ev1));
                CK(cudaEventSynchronize(ev1));
                float t0 = 0.0f; CK(cudaEventElapsedTime(&t0, ev0, ev1)); m_ms += t0;
                flush_l2();
                CK(cudaEventRecord(ev0));
                strata::kernels::native_expert_grouped(L_raw, d_gr, d_gs, d_ng, d_edst, d_etok, lc.n_exp, n_ent, d_xq, d_scr, d_out, nullptr, 0);
                CK(cudaEventRecord(ev1));
                CK(cudaEventSynchronize(ev1));
                float t1 = 0.0f; CK(cudaEventElapsedTime(&t1, ev0, ev1)); r_ms += t1;
            }
            m_ms /= kIters; r_ms /= kIters;
            std::printf("%-38s | %9.4f | %9.4f | %7.2fx\n", lc.lbl, m_ms, r_ms, r_ms / m_ms);
            CK(cudaFree(d_raw)); CK(cudaFree(d_ms)); CK(cudaFree(d_gr)); CK(cudaFree(d_gm));
            CK(cudaFree(d_gs)); CK(cudaFree(d_ng)); CK(cudaFree(d_edst)); CK(cudaFree(d_etok));
            CK(cudaFree(d_xq)); CK(cudaFree(d_scr)); CK(cudaFree(d_out));
        }
        marlin_clear_runtime_for_tests_agx();
        unset_env_portable("STRATA_MARLIN_REPACK");
        reset_env_for_tests();
    }

    unset_env_portable("STRATA_DEC_SHORT_BATCH_MMA");
    unset_env_portable("STRATA_DEC_COLD_EF_GEMV");
    unset_env_portable("STRATA_PF_MOE_I8_2CTA");
    reset_env_for_tests();
    CK(cudaEventDestroy(ev0));
    CK(cudaEventDestroy(ev1));
    CK(cudaFree(d_flush));
}

void run_ncu_target(bool is_short_mma) {
    if (is_short_mma) {
        const std::pair<int, int> pairs[2] = {{T_Q3_K, T_IQ4_XS}, {T_Q2_K, T_Q4_K}};
        for (const auto& pr : pairs) {
            const int gu_t = pr.first;
            const int d_t = pr.second;
            const int n_exp = 32, cnt = 4, n_ent = n_exp * cnt;
            const size_t gu_rb = static_cast<size_t>(kEmbd / 256) * raw_block_bytes(gu_t);
            const size_t d_rb  = static_cast<size_t>(kFF / 256) * raw_block_bytes(d_t);
            const size_t up_off = (static_cast<size_t>(kFF) * gu_rb + 15u) & ~size_t(15u);
            const size_t dn_off = (up_off + static_cast<size_t>(kFF) * gu_rb + 15u) & ~size_t(15u);
            const size_t es = (dn_off + static_cast<size_t>(kEmbd) * d_rb + 15u) & ~size_t(15u);

            uint8_t* d_blobs = nullptr;
            CK(cudaMalloc(&d_blobs, es * n_exp));
            CK(cudaMemset(d_blobs, 0x33, es * n_exp));
            std::vector<unsigned long long> h_gptr(n_exp);
            std::vector<int32_t> h_gs(n_exp + 1), h_edst(n_ent), h_etok(n_ent);
            for (int e = 0; e < n_exp; ++e) { h_gptr[e] = reinterpret_cast<unsigned long long>(d_blobs + e * es); h_gs[e] = e * cnt; }
            h_gs[n_exp] = n_ent;
            for (int i = 0; i < n_ent; ++i) { h_edst[i] = i; h_etok[i] = i % 16; }

            unsigned long long* d_gptr = nullptr;
            int32_t *d_gs = nullptr, *d_ng = nullptr, *d_edst = nullptr, *d_etok = nullptr;
            void *d_xq = nullptr, *d_scr = nullptr;
            float* d_out = nullptr;
            const size_t fa_b = (static_cast<size_t>(n_ent) * kFF * 4u + 255u) & ~size_t(255u);
            const size_t scr_b = 3u * fa_b + static_cast<size_t>(n_ent) * (kFF / 32) * 36u;
            CK(cudaMalloc(&d_gptr, h_gptr.size() * 8)); CK(cudaMalloc(&d_gs, h_gs.size() * 4));
            CK(cudaMalloc(&d_ng, 4)); CK(cudaMalloc(&d_edst, n_ent * 4)); CK(cudaMalloc(&d_etok, n_ent * 4));
            CK(cudaMalloc(&d_xq, 16u * (kEmbd / 32) * 36u)); CK(cudaMalloc(&d_scr, scr_b));
            CK(cudaMalloc(&d_out, static_cast<size_t>(n_ent) * kEmbd * 4u));
            CK(cudaMemcpy(d_gptr, h_gptr.data(), h_gptr.size() * 8, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_gs, h_gs.data(), h_gs.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_ng, &n_exp, 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_edst, h_edst.data(), n_ent * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_etok, h_etok.data(), n_ent * 4, cudaMemcpyHostToDevice));
            CK(cudaMemset(d_xq, 0x11, 16u * (kEmbd / 32) * 36u));

            set_env_portable("STRATA_DEC_SHORT_BATCH_MMA", "1");
            reset_env_for_tests();
            const int32_t *d_cc = nullptr, *d_ci = nullptr;
            MoeDecodeShortMmaArgs ma{};
            ma.gu_type = gu_t; ma.d_type = d_t; ma.n_embd = kEmbd; ma.n_ff = kFF;
            ma.gu_row_bytes = gu_rb; ma.d_row_bytes = d_rb; ma.up_off = up_off; ma.down_off = dn_off; ma.blob_bytes = es;
            ma.grp_ptr = d_gptr; ma.grp_start = d_gs; ma.n_groups = d_ng; ma.ent_dst = d_edst; ma.ent_tok = d_etok;
            ma.cap_groups = n_exp; ma.cap_entries = n_ent; ma.x_q8_1 = d_xq; ma.scratch = d_scr; ma.out = d_out;
            ma.hot_cold_ok = true; ma.min_cnt = 2; ma.cold_count_out = &d_cc; ma.cold_idx_out = &d_ci;
            try_moe_decode_short_mma_agx(ma);
            CK(cudaDeviceSynchronize());
            CK(cudaFree(d_blobs)); CK(cudaFree(d_gptr)); CK(cudaFree(d_gs)); CK(cudaFree(d_ng));
            CK(cudaFree(d_edst)); CK(cudaFree(d_etok)); CK(cudaFree(d_xq)); CK(cudaFree(d_scr)); CK(cudaFree(d_out));
        }
    } else {
        const int types[2] = {T_Q4_K, T_Q5_K};
        for (int qt : types) {
            const int n_exp = 32, M_e = 64, n_rows = n_exp * M_e;
            const size_t gu_rb = static_cast<size_t>(kEmbd / 256) * raw_block_bytes(qt);
            const size_t d_rb  = static_cast<size_t>(kFF / 256) * raw_block_bytes(qt);
            const size_t up_off = static_cast<size_t>(kFF) * gu_rb;
            const size_t dn_off = 2u * up_off;
            const size_t es = dn_off + static_cast<size_t>(kEmbd) * d_rb;
            uint8_t* d_blobs = nullptr;
            CK(cudaMalloc(&d_blobs, es * n_exp));
            CK(cudaMemset(d_blobs, 0x33, es * n_exp));
            std::vector<const uint8_t*> bptrs(n_exp);
            std::vector<int32_t> h_off(n_exp + 1), h_src(n_rows);
            for (int e = 0; e <= n_exp; ++e) h_off[e] = e * M_e;
            for (int e = 0; e < n_exp; ++e) bptrs[e] = d_blobs + e * es;
            for (int r = 0; r < n_rows; ++r) h_src[r] = r % M_e;
            int32_t *d_off = nullptr, *d_src = nullptr;
            void *d_xa = nullptr, *d_ha = nullptr;
            float* d_dm = nullptr;
            CK(cudaMalloc(&d_off, h_off.size() * 4)); CK(cudaMalloc(&d_src, h_src.size() * 4));
            CK(cudaMemcpy(d_off, h_off.data(), h_off.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_src, h_src.data(), h_src.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMalloc(&d_xa, static_cast<size_t>(M_e) * (kEmbd / 64) * 80u));
            CK(cudaMemset(d_xa, 0x11, static_cast<size_t>(M_e) * (kEmbd / 64) * 80u));
            CK(cudaMalloc(&d_ha, static_cast<size_t>(n_rows) * (kFF / 64) * 80u));
            CK(cudaMalloc(&d_dm, static_cast<size_t>(n_rows) * kEmbd * 4u));
            set_env_portable("STRATA_PF_MOE_I8_2CTA", "1");
            reset_env_for_tests();
            AgxMoeNativeArgs args{};
            args.e0 = 0; args.e1 = n_exp; args.blobs = bptrs.data();
            args.gu_type = qt; args.d_type = qt;
            args.gu_row = gu_rb; args.d_row = d_rb; args.up_off = up_off; args.down_off = dn_off;
            args.n_expert = n_exp; args.n_rows = n_rows;
            args.off = d_off; args.xa = d_xa; args.src = d_src; args.ha = d_ha; args.dm = d_dm;
            try_moe_prefill_i8_2cta_native(args);
            CK(cudaDeviceSynchronize());
            CK(cudaFree(d_blobs)); CK(cudaFree(d_off)); CK(cudaFree(d_src));
            CK(cudaFree(d_xa)); CK(cudaFree(d_ha)); CK(cudaFree(d_dm));
        }
    }
}

// =================================================================================================
// 4. Live Ragged MoE Marlin Prefill Parity (BM=64 & BM=128, Fused SwiGLU -> 80 B Q8_1 ha[],
//    Down FP32 & DM16 FP16, Empty Experts, Odd Tails, 15x Outliers, Registry Dispatch & Raw Fallthrough)
// =================================================================================================
bool test_marlin_ragged_prefill_parity() {
    bool all_ok = true;
    struct Case {
        int gu_t;
        int d_t;
        bool dm16;
        std::vector<int> cnts;
        const char* tag;
    };
    const Case cases[] = {
        {T_IQ4_XS, T_IQ4_XS, false, {0, 1, 19, 63, 64, 95}, "BM64 IQ4XS/IQ4XS FP32"},
        {T_IQ4_XS, T_Q4_K,   true,  {7, 0, 33, 64, 65},     "BM64 IQ4XS/Q4K   DM16"},
        {T_Q4_K,   T_Q4_K,   false, {0, 129, 65, 193, 17},  "BM128 Q4K/Q4K    FP32"},
        {T_Q4_K,   T_IQ4_XS, true,  {131, 0, 128, 97, 64},  "BM128 Q4K/IQ4XS  DM16"},
    };

    std::mt19937 rng(424242u);
    std::normal_distribution<float> nd(0.0f, 0.55f);

    set_env_portable("STRATA_MARLIN_REPACK", "1");
    set_env_portable("STRATA_PF_MOE_I8_2CTA", "1");
    set_env_portable("STRATA_PF_DM16_MIN_T", "1");
    reset_env_for_tests();
    reset_prefill_env_for_tests();

    int dev = 0;
    CK(cudaGetDevice(&dev));

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const auto& c = cases[ci];
        const int n_exp = static_cast<int>(c.cnts.size());
        std::vector<int32_t> h_off(n_exp + 1, 0);
        for (int e = 0; e < n_exp; ++e) h_off[e + 1] = h_off[e] + c.cnts[e];
        const int n_rows = h_off[n_exp];
        const int T = 73;  // prime token count exercising src[] indirection

        const size_t raw_gu_rb = static_cast<size_t>(kEmbd / 256) * raw_block_bytes(c.gu_t);
        const size_t raw_d_rb  = static_cast<size_t>(kFF / 256) * raw_block_bytes(c.d_t);
        const size_t raw_up_off = static_cast<size_t>(kFF) * raw_gu_rb;
        const size_t raw_dn_off = 2u * raw_up_off;
        const size_t raw_es = raw_dn_off + static_cast<size_t>(kEmbd) * raw_d_rb;

        const size_t m_up_off = marlin_v2_payload_bytes(c.gu_t, kFF, kEmbd);
        const size_t m_dn_off = 2u * m_up_off;
        const size_t m_es = m_dn_off + marlin_v2_payload_bytes(c.d_t, kEmbd, kFF);

        // Verify exact +49,152 B (+48 KiB) & 256-B alignment invariant on q4_lite.
        const bool size_ok = ((m_es - raw_es) == 49152u) && ((m_es & 255u) == 0u);

        std::vector<uint8_t> h_raw_blobs(static_cast<size_t>(n_exp) * raw_es, 0u);
        for (int e = 0; e < n_exp; ++e) {
            uint8_t* eb = h_raw_blobs.data() + static_cast<size_t>(e) * raw_es;
            auto wg = make_random_raw_blocks(c.gu_t, kFF * (kEmbd / 256), 7100u + static_cast<uint32_t>(ci * 31 + e * 3));
            auto wu = make_random_raw_blocks(c.gu_t, kFF * (kEmbd / 256), 8100u + static_cast<uint32_t>(ci * 31 + e * 3));
            auto wd = make_random_raw_blocks(c.d_t,  kEmbd * (kFF / 256), 9100u + static_cast<uint32_t>(ci * 31 + e * 3));
            std::memcpy(eb, wg.data(), wg.size());
            std::memcpy(eb + raw_up_off, wu.data(), wu.size());
            std::memcpy(eb + raw_dn_off, wd.data(), wd.size());
        }

        // Activations with 15x channel outliers (scaled for DM16 so values exercise FP16 precision + saturation)
        const float x_scale = c.dm16 ? 0.15f : 1.0f;
        std::vector<float> h_x(static_cast<size_t>(T) * kEmbd);
        for (size_t i = 0; i < h_x.size(); ++i) {
            h_x[i] = nd(rng) * x_scale * ((i % 131u == 0u) ? 15.0f : 1.0f);
        }
        std::vector<MarlinActQ81Block64> h_xa(static_cast<size_t>(T) * (kEmbd / 64));
        marlin_quantize_act_f32_to_q8_1_cpu(h_x.data(), h_xa.data(), T, kEmbd);

        std::vector<int32_t> h_src(n_rows);
        for (int i = 0; i < n_rows; ++i) h_src[i] = (i * 19 + 7) % T;

        // Spot-check first, boundary (31,32,63,64,127,128), and last rows of every non-empty expert
        std::vector<int> chk_rows;
        for (int e = 0; e < n_exp; ++e) {
            const int r0 = h_off[e], r1 = h_off[e + 1];
            const int cnt = r1 - r0;
            if (cnt <= 0) continue;
            const int probes[] = {0, 31, 32, 63, 64, 127, 128, cnt - 1};
            for (int p : probes) {
                if (p >= 0 && p < cnt) {
                    const int gr = r0 + p;
                    if (std::find(chk_rows.begin(), chk_rows.end(), gr) == chk_rows.end()) chk_rows.push_back(gr);
                }
            }
        }
        std::vector<float> ref_chk(chk_rows.size() * kEmbd, 0.0f);
        std::vector<float> wr_g(kEmbd), wr_u(kEmbd), wr_d(kFF), mid(kFF), x_dq(kEmbd), h_dq(kFF);
        std::vector<MarlinActQ81Block64> h_mid_q8(kFF / 64);
        for (size_t ri = 0; ri < chk_rows.size(); ++ri) {
            const int r = chk_rows[ri];
            int e = 0;
            while (e + 1 < n_exp && r >= h_off[e + 1]) ++e;
            const uint8_t* eb = h_raw_blobs.data() + static_cast<size_t>(e) * raw_es;
            const MarlinActQ81Block64* x_row = h_xa.data() + static_cast<size_t>(h_src[r]) * (kEmbd / 64);
            for (int b = 0; b < kEmbd / 64; ++b) {
                for (int j = 0; j < 32; ++j) {
                    x_dq[b * 64 + j]      = static_cast<float>(x_row[b].qs[j]) * x_row[b].d0;
                    x_dq[b * 64 + 32 + j] = static_cast<float>(x_row[b].qs[32 + j]) * x_row[b].d1;
                }
            }
            for (int o = 0; o < kFF; ++o) {
                dequant_row_fp32(c.gu_t, eb + static_cast<size_t>(o) * raw_gu_rb, kEmbd, wr_g.data());
                dequant_row_fp32(c.gu_t, eb + raw_up_off + static_cast<size_t>(o) * raw_gu_rb, kEmbd, wr_u.data());
                double gv = 0.0, uv = 0.0;
                for (int k = 0; k < kEmbd; ++k) {
                    gv += static_cast<double>(wr_g[k]) * x_dq[k];
                    uv += static_cast<double>(wr_u[k]) * x_dq[k];
                }
                mid[o] = static_cast<float>((gv / (1.0 + std::exp(-gv))) * uv);
            }
            marlin_quantize_act_f32_to_q8_1_cpu(mid.data(), h_mid_q8.data(), 1, kFF);
            for (int b = 0; b < kFF / 64; ++b) {
                for (int j = 0; j < 32; ++j) {
                    h_dq[b * 64 + j]      = static_cast<float>(h_mid_q8[b].qs[j]) * h_mid_q8[b].d0;
                    h_dq[b * 64 + 32 + j] = static_cast<float>(h_mid_q8[b].qs[32 + j]) * h_mid_q8[b].d1;
                }
            }
            for (int o = 0; o < kEmbd; ++o) {
                dequant_row_fp32(c.d_t, eb + raw_dn_off + static_cast<size_t>(o) * raw_d_rb, kFF, wr_d.data());
                double dv = 0.0;
                for (int k = 0; k < kFF; ++k) dv += static_cast<double>(wr_d[k]) * h_dq[k];
                float fv = static_cast<float>(dv);
                if (c.dm16) {
                    const float clamped = std::isfinite(fv) ? std::max(-65504.0f, std::min(65504.0f, fv)) : 0.0f;
                    fv = strata::quant::fp16_to_fp32(f32_to_fp16_bits(clamped));
                }
                ref_chk[ri * kEmbd + o] = fv;
            }
        }

        // Allocate device raw + Marlin slots, repack on GPU, register in MarlinDeviceRegistry
        uint8_t *d_raw = nullptr, *d_mslots = nullptr;
        int32_t *d_off = nullptr, *d_src = nullptr;
        void* d_xa = nullptr;
        CK(cudaMalloc(&d_raw, h_raw_blobs.size()));
        CK(cudaMemcpy(d_raw, h_raw_blobs.data(), h_raw_blobs.size(), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_mslots, static_cast<size_t>(n_exp) * m_es));
        std::vector<const uint8_t*> bptrs(n_exp);
        std::vector<std::pair<uintptr_t, int16_t>> reg_slots;
        for (int e = 0; e < n_exp; ++e) {
            const uint8_t* src_e = d_raw + static_cast<size_t>(e) * raw_es;
            uint8_t* dst_e = d_mslots + static_cast<size_t>(e) * m_es;
            const bool rp_ok =
                marlin_repack_gpu_agx(c.gu_t, src_e, dst_e, kFF, kEmbd, nullptr, true) &&
                marlin_repack_gpu_agx(c.gu_t, src_e + raw_up_off, dst_e + m_up_off, kFF, kEmbd, nullptr, true) &&
                marlin_repack_gpu_agx(c.d_t, src_e + raw_dn_off, dst_e + m_dn_off, kEmbd, kFF, nullptr, true);
            if (!rp_ok) all_ok = false;
            bptrs[e] = dst_e;
            reg_slots.emplace_back(reinterpret_cast<uintptr_t>(dst_e), static_cast<int16_t>(0));
        }
        std::sort(reg_slots.begin(), reg_slots.end());
        MarlinLayerSpec sp{};
        sp.on = true; sp.gu_type = c.gu_t; sp.d_type = c.d_t;
        sp.n_embd = kEmbd; sp.n_ff = kFF;
        sp.raw_bytes = raw_es; sp.raw_up_off = raw_up_off; sp.raw_down_off = raw_dn_off;
        sp.marlin_up_off = m_up_off; sp.marlin_down_off = m_dn_off; sp.slot_bytes = m_es;
        marlin_set_layers_agx({sp});
        marlin_register_device_slots_agx(
            dev, reinterpret_cast<uintptr_t>(d_mslots),
            reinterpret_cast<uintptr_t>(d_mslots) + static_cast<size_t>(n_exp) * m_es, reg_slots);

        CK(cudaMalloc(&d_off, h_off.size() * 4));
        CK(cudaMalloc(&d_src, h_src.size() * 4));
        CK(cudaMalloc(&d_xa, h_xa.size() * sizeof(MarlinActQ81Block64)));
        CK(cudaMemcpy(d_off, h_off.data(), h_off.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_src, h_src.data(), h_src.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_xa, h_xa.data(), h_xa.size() * sizeof(MarlinActQ81Block64), cudaMemcpyHostToDevice));

        CanaryBuf d_ha, d_dm;
        d_ha.alloc(static_cast<size_t>(n_rows) * (kFF / 64) * 80u);
        d_dm.alloc(static_cast<size_t>(n_rows) * kEmbd * sizeof(float));

        bool dm16_used = false;
        AgxMoeNativeArgs args{};
        args.e0 = 0; args.e1 = n_exp; args.blobs = bptrs.data();
        args.gu_type = c.gu_t; args.d_type = c.d_t;
        args.gu_row = raw_gu_rb; args.d_row = raw_d_rb; args.up_off = raw_up_off; args.down_off = raw_dn_off;
        args.n_expert = n_exp; args.n_rows = n_rows;
        args.off = d_off; args.xa = d_xa; args.src = d_src;
        args.ha = d_ha.ptr(); args.dm = reinterpret_cast<float*>(d_dm.ptr());
        args.dm16_want = c.dm16; args.dm16_used = &dm16_used;

        // Dispatch through REAL production entry `try_moe_prefill_i8_2cta_native`!
        const bool ok = try_moe_prefill_i8_2cta_native(args);
        CK(cudaDeviceSynchronize());

        std::vector<float> got_chk(chk_rows.size() * kEmbd, 0.0f);
        if (!c.dm16) {
            std::vector<float> got_all(static_cast<size_t>(n_rows) * kEmbd);
            CK(cudaMemcpy(got_all.data(), d_dm.ptr(), got_all.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (size_t ri = 0; ri < chk_rows.size(); ++ri) {
                std::memcpy(got_chk.data() + ri * kEmbd, got_all.data() + static_cast<size_t>(chk_rows[ri]) * kEmbd, kEmbd * sizeof(float));
            }
        } else {
            std::vector<uint16_t> got_all16(static_cast<size_t>(n_rows) * kEmbd);
            CK(cudaMemcpy(got_all16.data(), d_dm.ptr(), got_all16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            for (size_t ri = 0; ri < chk_rows.size(); ++ri) {
                for (int o = 0; o < kEmbd; ++o) {
                    got_chk[ri * kEmbd + o] = strata::quant::fp16_to_fp32(got_all16[static_cast<size_t>(chk_rows[ri]) * kEmbd + o]);
                }
            }
        }

        const Metrics pm = compare_outputs(got_chk.data(), ref_chk.data(), static_cast<int64_t>(chk_rows.size()), kEmbd);
        const bool reg_hit = (marlin_lookup_ptr_layer_agx(dev, bptrs[0]) == 0) &&
                             (marlin_lookup_ptr_layer_agx(dev, d_raw) == -1);
        const bool pass = ok && size_ok && reg_hit && (dm16_used == c.dm16) &&
                          d_ha.check_canaries() && d_dm.check_canaries() &&
                          pm.nonfinite == 0 && pm.rel_rmse < 5e-3 && pm.cos_sim > 0.9999 && pm.kl_sym <= 1e-4;
        std::printf("[Marlin Ragged Prefill %-22s rows=%3d dm16=%d] rel_rmse=%.2e cos=%.6f kl=%.2e canaries=%d -> %s\n",
                    c.tag, n_rows, dm16_used ? 1 : 0, pm.rel_rmse, pm.cos_sim, pm.kl_sym,
                    (d_ha.check_canaries() && d_dm.check_canaries()) ? 1 : 0, pass ? "PASS" : "FAIL");

        // Also test P0-1 (STRATA_PF_MOE_I8_2CTA=0 + STRATA_MARLIN_REPACK=1 still enables Marlin prefill)
        // AND non-Marlin raw fallthrough while STRATA_MARLIN_REPACK=1 is live (d_raw is unregistered).
        if (ci == 0) {
            set_env_portable("STRATA_PF_MOE_I8_2CTA", "0");
            reset_env_for_tests();
            const bool p01_sup_ok = moe_prefill_i8_2cta_native_supported(T_IQ4_XS, T_Q4_K) &&
                                    !moe_prefill_i8_2cta_native_supported(T_Q3_K, T_IQ4_XS);
            CK(cudaMemset(d_dm.ptr(), 0, static_cast<size_t>(n_rows) * kEmbd * sizeof(float)));
            const bool p01_run_ok = try_moe_prefill_i8_2cta_native(args);
            CK(cudaDeviceSynchronize());
            std::vector<float> p01_all(static_cast<size_t>(n_rows) * kEmbd);
            CK(cudaMemcpy(p01_all.data(), d_dm.ptr(), p01_all.size() * sizeof(float), cudaMemcpyDeviceToHost));
            std::vector<float> p01_chk(chk_rows.size() * kEmbd);
            for (size_t ri = 0; ri < chk_rows.size(); ++ri) {
                std::memcpy(p01_chk.data() + ri * kEmbd, p01_all.data() + static_cast<size_t>(chk_rows[ri]) * kEmbd, kEmbd * sizeof(float));
            }
            const Metrics p01_m = compare_outputs(p01_chk.data(), ref_chk.data(), static_cast<int64_t>(chk_rows.size()), kEmbd);
            const bool p01_pass = p01_sup_ok && p01_run_ok && p01_m.nonfinite == 0 && p01_m.rel_rmse < 5e-3 && p01_m.cos_sim > 0.9999;
            std::printf("[Marlin Prefill P0-1 (2CTA=0 + MARLIN=1)  ] sup=%d rel_rmse=%.2e cos=%.6f -> %s\n",
                        p01_sup_ok ? 1 : 0, p01_m.rel_rmse, p01_m.cos_sim, p01_pass ? "PASS" : "FAIL");
            all_ok = all_ok && p01_pass;
            set_env_portable("STRATA_PF_MOE_I8_2CTA", "1");
            reset_env_for_tests();

            std::vector<const uint8_t*> raw_ptrs(n_exp);
            for (int e = 0; e < n_exp; ++e) raw_ptrs[e] = d_raw + static_cast<size_t>(e) * raw_es;
            args.blobs = raw_ptrs.data();
            args.dm16_want = false;
            const bool ft_ok = try_moe_prefill_i8_2cta_native(args);
            CK(cudaDeviceSynchronize());
            std::vector<float> ft_all(static_cast<size_t>(n_rows) * kEmbd);
            CK(cudaMemcpy(ft_all.data(), d_dm.ptr(), ft_all.size() * sizeof(float), cudaMemcpyDeviceToHost));
            std::vector<float> ft_chk(chk_rows.size() * kEmbd);
            for (size_t ri = 0; ri < chk_rows.size(); ++ri) {
                std::memcpy(ft_chk.data() + ri * kEmbd, ft_all.data() + static_cast<size_t>(chk_rows[ri]) * kEmbd, kEmbd * sizeof(float));
            }
            const Metrics fm = compare_outputs(ft_chk.data(), ref_chk.data(), static_cast<int64_t>(chk_rows.size()), kEmbd);
            const bool ft_pass = ft_ok && fm.nonfinite == 0 && fm.rel_rmse < 5e-3 && fm.cos_sim > 0.9999;
            std::printf("[Marlin Prefill Raw Fallthrough (unreg)   ] rel_rmse=%.2e cos=%.6f -> %s\n",
                        fm.rel_rmse, fm.cos_sim, ft_pass ? "PASS" : "FAIL");
            all_ok = all_ok && ft_pass;
        }

        marlin_clear_runtime_for_tests_agx();
        CK(cudaFree(d_raw)); CK(cudaFree(d_mslots)); CK(cudaFree(d_off)); CK(cudaFree(d_src)); CK(cudaFree(d_xa));
        all_ok = all_ok && pass;
    }

    unset_env_portable("STRATA_MARLIN_REPACK");
    unset_env_portable("STRATA_PF_MOE_I8_2CTA");
    unset_env_portable("STRATA_PF_DM16_MIN_T");
    reset_env_for_tests();
    reset_prefill_env_for_tests();
    return all_ok;
}

// =================================================================================================
// 5. Live Ragged MoE Marlin Decode Parity via Production `native_expert_grouped(L, ...)`:
//    T=1 Direct M=1 GEMV (0 bucket launch) + T=2..32 Mixed Cold(c=1) & Swap-AB Multi-Tile(c=2..25)
//    + Live Raw `L.marlin=false` MTP Isolation + CUDA Graph Capture & Dynamic-Count Replay.
// =================================================================================================
bool test_marlin_ragged_decode_parity() {
    bool all_ok = true;
    struct Case {
        int gu_t;
        int d_t;
        int N;
        int F;
        int T;
        std::vector<int> cnts;
        bool test_graph;
        const char* tag;
    };
    const Case cases[] = {
        {T_Q4_K,   T_Q4_K,   kEmbd, kFF,  1, {1, 1, 1, 1, 1, 1, 1, 1},                 true,  "T=1 Direct M1  Q4K/Q4K 2048x512"},
        {T_IQ4_XS, T_IQ4_XS, kEmbd, kFF,  1, {1, 1, 1, 1, 1, 1, 1, 1},                 false, "T=1 Direct M1  IQ4/IQ4 2048x512"},
        {T_IQ4_XS, T_Q4_K,   kEmbd, kFF,  8, {1, 2, 1, 3, 5, 8, 12, 1, 7, 9, 15},      false, "T=8 Mix+M9..15 IQ4/Q4K 2048x512"},
        {T_Q4_K,   T_IQ4_XS, kEmbd, kFF, 16, {1, 1, 2, 7, 8, 9, 13, 17, 25, 1, 4},     true,  "T=16 M1..25    Q4K/IQ4 2048x512"},
        {T_Q4_K,   T_Q4_K,     512, 256, 32, {1, 3, 8, 11, 16, 19, 24, 32, 1, 2},      false, "T=32 M1..32    Q4K/Q4K  512x256"},
        {T_IQ4_XS, T_IQ4_XS,   512, 256, 12, {1, 1, 2, 4, 6, 9, 14, 21},               false, "T=12 M1..21    IQ4/IQ4  512x256"},
    };

    std::mt19937 rng(515151u);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    set_env_portable("STRATA_MARLIN_REPACK", "1");
    reset_env_for_tests();

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const auto& c = cases[ci];
        const int n_exp = static_cast<int>(c.cnts.size());
        std::vector<int32_t> h_gs(n_exp + 1, 0);
        for (int e = 0; e < n_exp; ++e) h_gs[e + 1] = h_gs[e] + c.cnts[e];
        const int n_ent = h_gs[n_exp];

        const size_t raw_gu_rb = static_cast<size_t>(c.N / 256) * raw_block_bytes(c.gu_t);
        const size_t raw_d_rb  = static_cast<size_t>(c.F / 256) * raw_block_bytes(c.d_t);
        const size_t raw_up_off = static_cast<size_t>(c.F) * raw_gu_rb;
        const size_t raw_dn_off = 2u * raw_up_off;
        const size_t raw_es = raw_dn_off + static_cast<size_t>(c.N) * raw_d_rb;

        const size_t m_up_off = marlin_v2_payload_bytes(c.gu_t, c.F, c.N);
        const size_t m_dn_off = 2u * m_up_off;
        const size_t m_es = m_dn_off + marlin_v2_payload_bytes(c.d_t, c.N, c.F);

        std::vector<uint8_t> h_raw(static_cast<size_t>(n_exp) * raw_es, 0u);
        for (int e = 0; e < n_exp; ++e) {
            uint8_t* eb = h_raw.data() + static_cast<size_t>(e) * raw_es;
            auto wg = make_random_raw_blocks(c.gu_t, c.F * (c.N / 256), 12000u + static_cast<uint32_t>(ci * 47 + e * 3));
            auto wu = make_random_raw_blocks(c.gu_t, c.F * (c.N / 256), 13000u + static_cast<uint32_t>(ci * 47 + e * 3));
            auto wd = make_random_raw_blocks(c.d_t,  c.N * (c.F / 256), 14000u + static_cast<uint32_t>(ci * 47 + e * 3));
            std::memcpy(eb, wg.data(), wg.size());
            std::memcpy(eb + raw_up_off, wu.data(), wu.size());
            std::memcpy(eb + raw_dn_off, wd.data(), wd.size());
        }

        std::vector<float> h_x(static_cast<size_t>(c.T) * c.N), h_xdq;
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = nd(rng) * ((i % 109u == 0u) ? 15.0f : 1.0f);
        std::vector<HostQ81Block36> h_xq;
        quant_q8_1_36_host(h_x.data(), c.T, c.N, h_xq, h_xdq);

        // Permuted ent_dst to verify indirect scatter indexing.
        std::vector<int32_t> h_edst(n_ent), h_etok(n_ent);
        for (int i = 0; i < n_ent; ++i) {
            h_edst[i] = n_ent - 1 - i;
            h_etok[i] = (i * 7 + 3) % c.T;
        }

        // Exact CPU FP64-accumulated reference on a comprehensive subset (all rows for N=512, sampled boundary rows for N=2048)
        std::vector<int> chk_entries;
        for (int e = 0; e < n_exp; ++e) {
            const int r0 = h_gs[e], r1 = h_gs[e + 1];
            const int cnt = r1 - r0;
            if (c.N <= 512) {
                for (int r = r0; r < r1; ++r) chk_entries.push_back(r);
            } else {
                const int probes[] = {0, 1, 7, 8, cnt - 1};
                for (int p : probes) {
                    if (p >= 0 && p < cnt) {
                        const int r = r0 + p;
                        if (std::find(chk_entries.begin(), chk_entries.end(), r) == chk_entries.end()) chk_entries.push_back(r);
                    }
                }
            }
        }
        std::vector<float> ref_chk(chk_entries.size() * c.N, 0.0f);
        std::vector<float> wr_g(c.N), wr_u(c.N), wr_d(c.F), mid(c.F), mid_dq;
        std::vector<HostQ81Block36> tmp_hq;
        for (size_t ri = 0; ri < chk_entries.size(); ++ri) {
            const int r = chk_entries[ri];
            int e = 0;
            while (e + 1 < n_exp && r >= h_gs[e + 1]) ++e;
            const uint8_t* eb = h_raw.data() + static_cast<size_t>(e) * raw_es;
            const float* xr = h_xdq.data() + static_cast<size_t>(h_etok[r]) * c.N;
            for (int o = 0; o < c.F; ++o) {
                dequant_row_fp32(c.gu_t, eb + static_cast<size_t>(o) * raw_gu_rb, c.N, wr_g.data());
                dequant_row_fp32(c.gu_t, eb + raw_up_off + static_cast<size_t>(o) * raw_gu_rb, c.N, wr_u.data());
                double gv = 0.0, uv = 0.0;
                for (int k = 0; k < c.N; ++k) {
                    gv += static_cast<double>(wr_g[k]) * xr[k];
                    uv += static_cast<double>(wr_u[k]) * xr[k];
                }
                mid[o] = static_cast<float>((gv / (1.0 + std::exp(-gv))) * uv);
            }
            quant_q8_1_36_host(mid.data(), 1, c.F, tmp_hq, mid_dq);
            for (int o = 0; o < c.N; ++o) {
                dequant_row_fp32(c.d_t, eb + raw_dn_off + static_cast<size_t>(o) * raw_d_rb, c.F, wr_d.data());
                double dv = 0.0;
                for (int k = 0; k < c.F; ++k) dv += static_cast<double>(wr_d[k]) * mid_dq[k];
                ref_chk[ri * c.N + o] = static_cast<float>(dv);
            }
        }

        // Upload raw blobs AND GPU-repacked Marlin slots
        uint8_t *d_raw = nullptr, *d_mslots = nullptr;
        unsigned long long *d_gptr_raw = nullptr, *d_gptr_m = nullptr;
        int32_t *d_gs = nullptr, *d_ng = nullptr, *d_edst = nullptr, *d_etok = nullptr;
        void* d_xq = nullptr;
        CK(cudaMalloc(&d_raw, h_raw.size()));
        CK(cudaMemcpy(d_raw, h_raw.data(), h_raw.size(), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_mslots, static_cast<size_t>(n_exp) * m_es));

        std::vector<unsigned long long> h_gptr_raw(n_exp), h_gptr_m(n_exp);
        for (int e = 0; e < n_exp; ++e) {
            const uint8_t* src_e = d_raw + static_cast<size_t>(e) * raw_es;
            uint8_t* dst_e = d_mslots + static_cast<size_t>(e) * m_es;
            const bool rp_ok =
                marlin_repack_gpu_agx(c.gu_t, src_e, dst_e, c.F, c.N, nullptr, true) &&
                marlin_repack_gpu_agx(c.gu_t, src_e + raw_up_off, dst_e + m_up_off, c.F, c.N, nullptr, true) &&
                marlin_repack_gpu_agx(c.d_t, src_e + raw_dn_off, dst_e + m_dn_off, c.N, c.F, nullptr, true);
            if (!rp_ok) all_ok = false;
            h_gptr_raw[e] = reinterpret_cast<unsigned long long>(src_e);
            h_gptr_m[e] = reinterpret_cast<unsigned long long>(dst_e);
        }

        CK(cudaMalloc(&d_gptr_raw, h_gptr_raw.size() * 8));
        CK(cudaMalloc(&d_gptr_m, h_gptr_m.size() * 8));
        CK(cudaMalloc(&d_gs, h_gs.size() * 4));
        CK(cudaMalloc(&d_ng, 4));
        CK(cudaMalloc(&d_edst, n_ent * 4));
        CK(cudaMalloc(&d_etok, n_ent * 4));
        CK(cudaMalloc(&d_xq, h_xq.size() * sizeof(HostQ81Block36)));
        CK(cudaMemcpy(d_gptr_raw, h_gptr_raw.data(), h_gptr_raw.size() * 8, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_gptr_m, h_gptr_m.data(), h_gptr_m.size() * 8, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_gs, h_gs.data(), h_gs.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_ng, &n_exp, 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_edst, h_edst.data(), n_ent * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_etok, h_etok.data(), n_ent * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_xq, h_xq.data(), h_xq.size() * sizeof(HostQ81Block36), cudaMemcpyHostToDevice));

        const size_t scr_b = strata::kernels::native_expert_scratch_bytes(n_ent, c.F);
        const size_t out_b = static_cast<size_t>(n_ent) * c.N * sizeof(float);
        CanaryBuf d_scr_m, d_out_m, d_scr_raw, d_out_raw;
        d_scr_m.alloc(scr_b); d_out_m.alloc(out_b);
        d_scr_raw.alloc(scr_b); d_out_raw.alloc(out_b);

        MarlinLayerSpec sp{};
        sp.on = true; sp.gu_type = c.gu_t; sp.d_type = c.d_t; sp.n_embd = c.N; sp.n_ff = c.F;
        marlin_set_layers_agx({sp});

        // 5a. Call REAL production `native_expert_grouped` with L.marlin=true (Marlin) AND L.marlin=false (MTP raw isolation)
        strata::kernels::NativeExpertLayout L_raw = strata::kernels::native_expert_layout(c.gu_t, c.d_t, c.N, c.F);
        strata::kernels::NativeExpertLayout L_marlin = L_raw;
        L_marlin.marlin = true;

        strata::kernels::native_expert_grouped(
            L_marlin, d_gptr_m, d_gs, d_ng, d_edst, d_etok, n_exp, n_ent,
            d_xq, d_scr_m.ptr(), reinterpret_cast<float*>(d_out_m.ptr()), nullptr, 0);
        strata::kernels::native_expert_grouped(
            L_raw, d_gptr_raw, d_gs, d_ng, d_edst, d_etok, n_exp, n_ent,
            d_xq, d_scr_raw.ptr(), reinterpret_cast<float*>(d_out_raw.ptr()), nullptr, 0);
        CK(cudaDeviceSynchronize());

        std::vector<float> got_m_all(static_cast<size_t>(n_ent) * c.N);
        std::vector<float> got_raw_all(static_cast<size_t>(n_ent) * c.N);
        CK(cudaMemcpy(got_m_all.data(), d_out_m.ptr(), out_b, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(got_raw_all.data(), d_out_raw.ptr(), out_b, cudaMemcpyDeviceToHost));

        std::vector<float> got_m_chk(chk_entries.size() * c.N);
        std::vector<float> got_raw_chk(chk_entries.size() * c.N);
        for (size_t ri = 0; ri < chk_entries.size(); ++ri) {
            const int dst_r = h_edst[chk_entries[ri]];
            std::memcpy(got_m_chk.data() + ri * c.N, got_m_all.data() + static_cast<size_t>(dst_r) * c.N, c.N * sizeof(float));
            std::memcpy(got_raw_chk.data() + ri * c.N, got_raw_all.data() + static_cast<size_t>(dst_r) * c.N, c.N * sizeof(float));
        }

        const Metrics pm_cpu = compare_outputs(got_m_chk.data(), ref_chk.data(), static_cast<int64_t>(chk_entries.size()), c.N);
        const Metrics pm_raw = compare_outputs(got_m_all.data(), got_raw_all.data(), n_ent, c.N);
        bool graph_ok = true;

        // 5b. Real CUDA Graph capture + dynamic-count replay verification (proves 100% graph safety)
        if (c.test_graph) {
            cudaStream_t gs_cap = nullptr;
            CK(cudaStreamCreateWithFlags(&gs_cap, cudaStreamNonBlocking));
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CK(cudaMemsetAsync(d_out_m.ptr(), 0, out_b, gs_cap));
            CK(cudaStreamSynchronize(gs_cap));

            CK(cudaStreamBeginCapture(gs_cap, cudaStreamCaptureModeGlobal));
            strata::kernels::native_expert_grouped(
                L_marlin, d_gptr_m, d_gs, d_ng, d_edst, d_etok, n_exp, n_ent,
                d_xq, d_scr_m.ptr(), reinterpret_cast<float*>(d_out_m.ptr()), gs_cap, 0);
            CK(cudaStreamEndCapture(gs_cap, &graph));
            CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

            // Replay #1: exact same inputs -> must be bit-identical to eager launch.
            CK(cudaGraphLaunch(exec, gs_cap));
            CK(cudaStreamSynchronize(gs_cap));
            std::vector<float> got_g1(static_cast<size_t>(n_ent) * c.N);
            CK(cudaMemcpy(got_g1.data(), d_out_m.ptr(), out_b, cudaMemcpyDeviceToHost));
            const bool g1_exact = (std::memcmp(got_g1.data(), got_m_all.data(), out_b) == 0);

            // Replay #2: dynamically reduce active n_groups on device (without recapturing) -> must match eager.
            const int ng_dyn = std::max(1, n_exp - 2);
            const int ent_dyn = h_gs[ng_dyn];
            CK(cudaMemcpyAsync(d_ng, &ng_dyn, 4, cudaMemcpyHostToDevice, gs_cap));
            CK(cudaMemsetAsync(d_out_m.ptr(), 0, out_b, gs_cap));
            CK(cudaGraphLaunch(exec, gs_cap));
            CK(cudaStreamSynchronize(gs_cap));
            std::vector<float> got_g2(static_cast<size_t>(n_ent) * c.N);
            CK(cudaMemcpy(got_g2.data(), d_out_m.ptr(), out_b, cudaMemcpyDeviceToHost));

            CK(cudaMemset(d_out_raw.ptr(), 0, out_b));
            strata::kernels::native_expert_grouped(
                L_raw, d_gptr_raw, d_gs, d_ng, d_edst, d_etok, n_exp, n_ent,
                d_xq, d_scr_raw.ptr(), reinterpret_cast<float*>(d_out_raw.ptr()), nullptr, 0);
            CK(cudaDeviceSynchronize());
            std::vector<float> got_r2(static_cast<size_t>(n_ent) * c.N);
            CK(cudaMemcpy(got_r2.data(), d_out_raw.ptr(), out_b, cudaMemcpyDeviceToHost));
            const Metrics g2_m = compare_outputs(got_g2.data(), got_r2.data(), n_ent, c.N);
            graph_ok = g1_exact && (ent_dyn > 0) && g2_m.nonfinite == 0 &&
                       g2_m.rel_rmse < 5e-3 && g2_m.cos_sim > 0.9999 && g2_m.kl_sym <= 1e-4;

            CK(cudaGraphExecDestroy(exec));
            CK(cudaGraphDestroy(graph));
            CK(cudaStreamDestroy(gs_cap));
        }

        // 5c. P0-4 regression: cap_groups > 1024 (e.g. 1280) must clamp cleanly without fallback/OOB.
        bool cap_ok = true;
        if (ci == 3) {
            CK(cudaMemcpy(d_ng, &n_exp, 4, cudaMemcpyHostToDevice));
            CK(cudaMemset(d_out_m.ptr(), 0, out_b));
            strata::kernels::native_expert_grouped(
                L_marlin, d_gptr_m, d_gs, d_ng, d_edst, d_etok, 1280, n_ent,
                d_xq, d_scr_m.ptr(), reinterpret_cast<float*>(d_out_m.ptr()), nullptr, 0);
            CK(cudaDeviceSynchronize());
            std::vector<float> got_cap(static_cast<size_t>(n_ent) * c.N);
            CK(cudaMemcpy(got_cap.data(), d_out_m.ptr(), out_b, cudaMemcpyDeviceToHost));
            cap_ok = (std::memcmp(got_cap.data(), got_m_all.data(), out_b) == 0) &&
                     d_scr_m.check_canaries() && d_out_m.check_canaries();
            std::printf("[Marlin Decode P0-4 (cap_groups=1280>1024)] exact=%d canaries=%d -> %s\n",
                        (std::memcmp(got_cap.data(), got_m_all.data(), out_b) == 0) ? 1 : 0,
                        (d_scr_m.check_canaries() && d_out_m.check_canaries()) ? 1 : 0,
                        cap_ok ? "PASS" : "FAIL");
        }

        const bool pass = d_scr_m.check_canaries() && d_out_m.check_canaries() &&
                          d_scr_raw.check_canaries() && d_out_raw.check_canaries() &&
                          pm_cpu.nonfinite == 0 && pm_cpu.rel_rmse < 5e-3 && pm_cpu.cos_sim > 0.9999 && pm_cpu.kl_sym <= 1e-4 &&
                          pm_raw.nonfinite == 0 && pm_raw.rel_rmse < 5e-3 && pm_raw.cos_sim > 0.9999 && pm_raw.kl_sym <= 1e-4 &&
                          graph_ok && cap_ok;
        std::printf("[Marlin Ragged Decode  %-31s] vs_cpu=%.2e vs_raw=%.2e kl=%.2e graph=%d -> %s\n",
                    c.tag, pm_cpu.rel_rmse, pm_raw.rel_rmse, pm_raw.kl_sym,
                    c.test_graph ? (graph_ok ? 1 : 0) : -1, pass ? "PASS" : "FAIL");

        marlin_clear_runtime_for_tests_agx();
        CK(cudaFree(d_raw)); CK(cudaFree(d_mslots)); CK(cudaFree(d_gptr_raw)); CK(cudaFree(d_gptr_m));
        CK(cudaFree(d_gs)); CK(cudaFree(d_ng)); CK(cudaFree(d_edst)); CK(cudaFree(d_etok)); CK(cudaFree(d_xq));
        all_ok = all_ok && pass;
    }

    unset_env_portable("STRATA_MARLIN_REPACK");
    reset_env_for_tests();
    return all_ok;
}

// =================================================================================================
// 6. Real-Upstream MoE / KQP / Marlin Differential Parity Suite:
//    6A: Marlin Decode vs REAL GPU `native_expert_grouped` using REAL GPU `quantize_q8_1_rows`
//        (skewed activations where ds.y = fp16(sum(x)) != d8*sum(q), plus ds.y=+9999 poison guard)
//        + realistic FP16 subnormal & negative d + T=5 (--spec 4 M1_direct) & T=16 (SwapAB min_cnt=3)
//    6B: Marlin Prefill e0 > 0 (multi-expert offset + persistent loop) + subnormal/negative d vs kscalar
//    6C: Upgraded kscalar v2 (TR=64 & TR=128) + subnormal/negative d + RO_EF memcmp==0 + Hybrid routing
//    6D: SH9 sm_80+ widening (T=12 & T=16) vs native_expert_grouped + Q8_0 ref, and Decode RO_EF memcmp==0
// =================================================================================================
std::vector<uint8_t> make_realistic_subnormal_blocks(int t, int64_t n_blocks, uint32_t seed) {
    auto buf = make_random_raw_blocks(t, n_blocks, seed);
    const size_t bs = raw_block_bytes(t);
    std::mt19937 rng(seed ^ 0x9E3779B9u);
    std::uniform_int_distribution<int> sub_man(168, 840);  // ±[1.0e-5, 5.1e-5] exact IEEE-754 FP16 subnormals.
    std::uniform_int_distribution<int> coin(0, 1);
    for (int64_t b = 0; b < n_blocks; ++b) {
        if ((b & 1) != 0) continue;  // 50% subnormal/negative, 50% normal
        uint8_t* p = buf.data() + static_cast<size_t>(b) * bs;
        const uint16_t sign = coin(rng) ? 0x8000u : 0x0000u;
        const uint16_t sub_d = static_cast<uint16_t>(sign | static_cast<uint16_t>(sub_man(rng)));
        if (t == T_IQ4_XS) {
            std::memcpy(p, &sub_d, 2);
        } else if (t == T_Q4_K || t == T_Q5_K) {
            const uint16_t sub_dm = static_cast<uint16_t>(static_cast<uint16_t>(sub_man(rng)) & 0x03FFu);
            std::memcpy(p, &sub_d, 2);
            std::memcpy(p + 2, &sub_dm, 2);
        }
    }
    return buf;
}

void make_q8_0_weights_host(int64_t n_rows, int64_t n_cols, uint32_t seed,
                            std::vector<uint8_t>& raw, std::vector<float>& dq) {
    const int64_t nb = n_cols / 32;
    raw.assign(static_cast<size_t>(n_rows * nb) * 34u, 0u);
    dq.assign(static_cast<size_t>(n_rows * n_cols), 0.0f);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> qd(-127, 127);
    std::uniform_real_distribution<float> fsc(0.002f, 0.02f);
    for (int64_t r = 0; r < n_rows; ++r) {
        for (int64_t b = 0; b < nb; ++b) {
            uint8_t* bp = raw.data() + static_cast<size_t>(r * nb + b) * 34u;
            const uint16_t d16 = f32_to_fp16_bits(fsc(rng));
            const float df = strata::quant::fp16_to_fp32(d16);
            std::memcpy(bp, &d16, 2);
            int8_t* qs = reinterpret_cast<int8_t*>(bp + 2);
            for (int j = 0; j < 32; ++j) {
                const int q = qd(rng);
                qs[j] = static_cast<int8_t>(q);
                dq[static_cast<size_t>(r) * n_cols + b * 32 + j] = df * static_cast<float>(q);
            }
        }
    }
}

bool test_moe_kqp_marlin_differential_parity() {
    bool all_ok = true;
    int dev = 0;
    CK(cudaGetDevice(&dev));
    std::mt19937 rng(616161u);
    std::normal_distribution<float> nd(0.35f, 0.70f);  // skewed non-zero mean -> stresses Q4_K sumq vs ds.y.

    // ---- 6A. Marlin Decode vs REAL GPU `native_expert_grouped` with REAL GPU `quantize_q8_1_rows` ----
    {
        struct Case6A {
            int gu_t;
            int d_t;
            int T;
            std::vector<int> cnts;
            const char* tag;
        };
        const Case6A cases[] = {
            {T_Q4_K,   T_Q4_K,    5, {1, 1, 1, 2, 1, 1, 1, 2, 1, 1, 1, 1, 2, 1, 1, 1, 1, 2, 1, 1, 1, 1, 2, 1, 1, 1, 1, 2, 1, 1, 1, 1, 2, 1, 1, 1}, "T=5  M1_direct Q4K/Q4K"},
            {T_IQ4_XS, T_Q4_K,    5, {1, 2, 1, 1, 2, 1, 1, 1, 2, 1, 1, 1, 1, 2, 1, 1, 1, 1, 2, 1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}, "T=5  M1_direct IQ4/Q4K"},
            {T_Q4_K,   T_Q4_K,   16, {1, 2, 3, 4, 7, 9, 13, 16, 2, 1, 5}, "T=16 SwapAB>=3 Q4K/Q4K"},
            {T_Q4_K,   T_IQ4_XS, 16, {1, 2, 3, 5, 8, 11, 15, 2, 1},       "T=16 SwapAB>=3 Q4K/IQ4"},
            {T_IQ4_XS, T_IQ4_XS, 16, {1, 2, 3, 6, 9, 14, 1, 2},           "T=16 SwapAB>=3 IQ4/IQ4"},
        };
        set_env_portable("STRATA_MARLIN_REPACK", "1");
        reset_env_for_tests();
        reset_moe_kqp_marlin_env_for_tests();

        for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
            const auto& c = cases[ci];
            const int n_exp = static_cast<int>(c.cnts.size());
            std::vector<int32_t> h_gs(n_exp + 1, 0);
            for (int e = 0; e < n_exp; ++e) h_gs[e + 1] = h_gs[e] + c.cnts[e];
            const int n_ent = h_gs[n_exp];

            const size_t raw_gu_rb = static_cast<size_t>(kEmbd / 256) * raw_block_bytes(c.gu_t);
            const size_t raw_d_rb  = static_cast<size_t>(kFF / 256) * raw_block_bytes(c.d_t);
            const size_t raw_up_off = static_cast<size_t>(kFF) * raw_gu_rb;
            const size_t raw_dn_off = 2u * raw_up_off;
            const size_t raw_es = raw_dn_off + static_cast<size_t>(kEmbd) * raw_d_rb;
            const size_t m_up_off = marlin_v2_payload_bytes(c.gu_t, kFF, kEmbd);
            const size_t m_dn_off = 2u * m_up_off;
            const size_t m_es = m_dn_off + marlin_v2_payload_bytes(c.d_t, kEmbd, kFF);

            std::vector<uint8_t> h_raw(static_cast<size_t>(n_exp) * raw_es, 0u);
            for (int e = 0; e < n_exp; ++e) {
                uint8_t* eb = h_raw.data() + static_cast<size_t>(e) * raw_es;
                auto wg = make_realistic_subnormal_blocks(c.gu_t, kFF * (kEmbd / 256), 21000u + static_cast<uint32_t>(ci * 53 + e * 3));
                auto wu = make_realistic_subnormal_blocks(c.gu_t, kFF * (kEmbd / 256), 22000u + static_cast<uint32_t>(ci * 53 + e * 3));
                auto wd = make_realistic_subnormal_blocks(c.d_t,  kEmbd * (kFF / 256), 23000u + static_cast<uint32_t>(ci * 53 + e * 3));
                std::memcpy(eb, wg.data(), wg.size());
                std::memcpy(eb + raw_up_off, wu.data(), wu.size());
                std::memcpy(eb + raw_dn_off, wd.data(), wd.size());
            }

            // Quantize skewed FP32 activations with REAL GPU `strata::kernels::quantize_q8_1_rows`!
            std::vector<float> h_xf(static_cast<size_t>(c.T) * kEmbd);
            for (size_t i = 0; i < h_xf.size(); ++i) {
                const float v = nd(rng);
                h_xf[i] = (v > 0.0f ? v : 0.08f * v) * ((i % 97u == 0u) ? 12.0f : 1.0f);  // SwiGLU-skewed.
            }
            float* d_xf = nullptr;
            void* d_xq = nullptr;
            CK(cudaMalloc(&d_xf, h_xf.size() * sizeof(float)));
            CK(cudaMemcpy(d_xf, h_xf.data(), h_xf.size() * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMalloc(&d_xq, static_cast<size_t>(c.T) * (kEmbd / 32) * 36u));
            strata::kernels::quantize_q8_1_rows(d_xf, c.T, kEmbd, d_xq, nullptr);

            std::vector<int32_t> h_edst(n_ent), h_etok(n_ent);
            for (int i = 0; i < n_ent; ++i) {
                h_edst[i] = n_ent - 1 - i;
                h_etok[i] = (i * 5 + 1) % c.T;
            }

            uint8_t *d_raw = nullptr, *d_ms = nullptr;
            unsigned long long *d_gr = nullptr, *d_gm = nullptr;
            int32_t *d_gs = nullptr, *d_ng = nullptr, *d_edst = nullptr, *d_etok = nullptr;
            CK(cudaMalloc(&d_raw, h_raw.size()));
            CK(cudaMemcpy(d_raw, h_raw.data(), h_raw.size(), cudaMemcpyHostToDevice));
            CK(cudaMalloc(&d_ms, static_cast<size_t>(n_exp) * m_es));
            std::vector<unsigned long long> h_gr(n_exp), h_gm(n_exp);
            for (int e = 0; e < n_exp; ++e) {
                const uint8_t* se = d_raw + static_cast<size_t>(e) * raw_es;
                uint8_t* de = d_ms + static_cast<size_t>(e) * m_es;
                if (!marlin_repack_gpu_agx(c.gu_t, se, de, kFF, kEmbd, nullptr, true) ||
                    !marlin_repack_gpu_agx(c.gu_t, se + raw_up_off, de + m_up_off, kFF, kEmbd, nullptr, true) ||
                    !marlin_repack_gpu_agx(c.d_t,  se + raw_dn_off, de + m_dn_off, kEmbd, kFF, nullptr, true)) all_ok = false;
                h_gr[e] = reinterpret_cast<unsigned long long>(se);
                h_gm[e] = reinterpret_cast<unsigned long long>(de);
            }
            CK(cudaMalloc(&d_gr, h_gr.size() * 8)); CK(cudaMalloc(&d_gm, h_gm.size() * 8));
            CK(cudaMalloc(&d_gs, h_gs.size() * 4)); CK(cudaMalloc(&d_ng, 4));
            CK(cudaMalloc(&d_edst, n_ent * 4)); CK(cudaMalloc(&d_etok, n_ent * 4));
            CK(cudaMemcpy(d_gr, h_gr.data(), h_gr.size() * 8, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_gm, h_gm.data(), h_gm.size() * 8, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_gs, h_gs.data(), h_gs.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_ng, &n_exp, 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_edst, h_edst.data(), n_ent * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_etok, h_etok.data(), n_ent * 4, cudaMemcpyHostToDevice));

            const size_t scr_b = strata::kernels::native_expert_scratch_bytes(n_ent, kFF);
            const size_t out_b = static_cast<size_t>(n_ent) * kEmbd * sizeof(float);
            CanaryBuf d_scr_m, d_out_m, d_scr_r, d_out_r;
            d_scr_m.alloc(scr_b); d_out_m.alloc(out_b);
            d_scr_r.alloc(scr_b); d_out_r.alloc(out_b);

            MarlinLayerSpec sp{};
            sp.on = true; sp.gu_type = c.gu_t; sp.d_type = c.d_t; sp.n_embd = kEmbd; sp.n_ff = kFF;
            marlin_set_layers_agx({sp});
            strata::kernels::NativeExpertLayout L_raw = strata::kernels::native_expert_layout(c.gu_t, c.d_t, kEmbd, kFF);
            strata::kernels::NativeExpertLayout L_marlin = L_raw;
            L_marlin.marlin = true;

            strata::kernels::native_expert_grouped(L_marlin, d_gm, d_gs, d_ng, d_edst, d_etok, n_exp, n_ent, d_xq, d_scr_m.ptr(), reinterpret_cast<float*>(d_out_m.ptr()), nullptr, 0);
            strata::kernels::native_expert_grouped(L_raw,    d_gr, d_gs, d_ng, d_edst, d_etok, n_exp, n_ent, d_xq, d_scr_r.ptr(), reinterpret_cast<float*>(d_out_r.ptr()), nullptr, 0);
            CK(cudaDeviceSynchronize());

            std::vector<float> got_m(static_cast<size_t>(n_ent) * kEmbd), got_r(static_cast<size_t>(n_ent) * kEmbd);
            CK(cudaMemcpy(got_m.data(), d_out_m.ptr(), out_b, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(got_r.data(), d_out_r.ptr(), out_b, cudaMemcpyDeviceToHost));
            const Metrics pm = compare_outputs(got_m.data(), got_r.data(), n_ent, kEmbd);

            // Poison ds.y = +9999.0f on all Q8_1 blocks for Q4_K/Q4_K (M1_direct & Swap-AB):
            // guarantees Marlin Q4_K decode NEVER reads ds.y (literal memcmp == 0 vs unpoisoned).
            bool poison_exact = true;
            if (c.gu_t == T_Q4_K && c.d_t == T_Q4_K) {
                const size_t n_q8_blk = static_cast<size_t>(c.T) * (kEmbd / 32);
                std::vector<HostQ81Block36> h_xq_p(n_q8_blk);
                CK(cudaMemcpy(h_xq_p.data(), d_xq, n_q8_blk * sizeof(HostQ81Block36), cudaMemcpyDeviceToHost));
                const uint16_t poison_s = f32_to_fp16_bits(9999.0f);
                for (auto& blk : h_xq_p) blk.s_bits = poison_s;
                CK(cudaMemcpy(d_xq, h_xq_p.data(), n_q8_blk * sizeof(HostQ81Block36), cudaMemcpyHostToDevice));
                CK(cudaMemset(d_out_m.ptr(), 0, out_b));
                strata::kernels::native_expert_grouped(L_marlin, d_gm, d_gs, d_ng, d_edst, d_etok, n_exp, n_ent, d_xq, d_scr_m.ptr(), reinterpret_cast<float*>(d_out_m.ptr()), nullptr, 0);
                CK(cudaDeviceSynchronize());
                std::vector<float> got_p(static_cast<size_t>(n_ent) * kEmbd);
                CK(cudaMemcpy(got_p.data(), d_out_m.ptr(), out_b, cudaMemcpyDeviceToHost));
                poison_exact = (std::memcmp(got_p.data(), got_m.data(), out_b) == 0);
            }

            const bool pass = d_scr_m.check_canaries() && d_out_m.check_canaries() &&
                              d_scr_r.check_canaries() && d_out_r.check_canaries() &&
                              poison_exact &&
                              pm.nonfinite == 0 && pm.rel_rmse <= 5e-4 && pm.cos_sim > 0.99999 && pm.kl_sym <= 1e-4;
            std::printf("[6A Real-Q8_1 Decode %-22s ent=%3d] vs_raw=%.2e cos=%.7f kl=%.2e poison_ok=%d -> %s\n",
                        c.tag, n_ent, pm.rel_rmse, pm.cos_sim, pm.kl_sym, poison_exact ? 1 : 0, pass ? "PASS" : "FAIL");
            all_ok = all_ok && pass;

            marlin_clear_runtime_for_tests_agx();
            CK(cudaFree(d_xf)); CK(cudaFree(d_xq)); CK(cudaFree(d_raw)); CK(cudaFree(d_ms));
            CK(cudaFree(d_gr)); CK(cudaFree(d_gm)); CK(cudaFree(d_gs)); CK(cudaFree(d_ng));
            CK(cudaFree(d_edst)); CK(cudaFree(d_etok));
        }
        unset_env_portable("STRATA_MARLIN_REPACK");
        reset_env_for_tests();
    }

    // ---- 6B. Marlin Prefill e0 > 0 (BADMIT multi-expert offset) + Subnormal/Negative d vs kscalar ----
    {
        set_env_portable("STRATA_MARLIN_REPACK", "1");
        set_env_portable("STRATA_PF_MOE_I8_2CTA", "1");
        set_env_portable("STRATA_PF_DM16_MIN_T", "1");
        unset_env_portable("STRATA_PF_MOE_HYBRID_DISPATCH");
        reset_env_for_tests();
        reset_prefill_env_for_tests();
        reset_moe_kqp_marlin_env_for_tests();

        const int n_exp = 22;
        const int e0 = 2, e1 = 20;
        const std::vector<int> cnts = {13, 29, 0, 65, 129, 37, 11, 19, 43, 7, 64, 15, 31, 0, 23, 55, 17, 66, 9, 41, 12, 8};
        std::vector<int32_t> h_off(n_exp + 1, 0);
        for (int e = 0; e < n_exp; ++e) h_off[e + 1] = h_off[e] + cnts[e];
        const int n_rows = h_off[n_exp];
        const int T = 61;

        for (int dm16_i = 0; dm16_i < 2; ++dm16_i) {
            const bool dm16 = (dm16_i == 1);
            const int gu_t = dm16 ? T_IQ4_XS : T_Q4_K;
            const int d_t  = dm16 ? T_Q4_K   : T_IQ4_XS;
            const size_t raw_gu_rb = static_cast<size_t>(kEmbd / 256) * raw_block_bytes(gu_t);
            const size_t raw_d_rb  = static_cast<size_t>(kFF / 256) * raw_block_bytes(d_t);
            const size_t raw_up_off = static_cast<size_t>(kFF) * raw_gu_rb;
            const size_t raw_dn_off = 2u * raw_up_off;
            const size_t raw_es = raw_dn_off + static_cast<size_t>(kEmbd) * raw_d_rb;
            const size_t m_up_off = marlin_v2_payload_bytes(gu_t, kFF, kEmbd);
            const size_t m_dn_off = 2u * m_up_off;
            const size_t m_es = m_dn_off + marlin_v2_payload_bytes(d_t, kEmbd, kFF);

            std::vector<uint8_t> h_raw(static_cast<size_t>(n_exp) * raw_es, 0u);
            for (int e = 0; e < n_exp; ++e) {
                uint8_t* eb = h_raw.data() + static_cast<size_t>(e) * raw_es;
                auto wg = make_realistic_subnormal_blocks(gu_t, kFF * (kEmbd / 256), 24000u + static_cast<uint32_t>(dm16_i * 31 + e * 3));
                auto wu = make_realistic_subnormal_blocks(gu_t, kFF * (kEmbd / 256), 25000u + static_cast<uint32_t>(dm16_i * 31 + e * 3));
                auto wd = make_realistic_subnormal_blocks(d_t,  kEmbd * (kFF / 256), 26000u + static_cast<uint32_t>(dm16_i * 31 + e * 3));
                std::memcpy(eb, wg.data(), wg.size());
                std::memcpy(eb + raw_up_off, wu.data(), wu.size());
                std::memcpy(eb + raw_dn_off, wd.data(), wd.size());
            }
            std::vector<float> h_x(static_cast<size_t>(T) * kEmbd);
            for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = nd(rng) * (dm16 ? 0.15f : 0.8f);
            std::vector<MarlinActQ81Block64> h_xa(static_cast<size_t>(T) * (kEmbd / 64));
            marlin_quantize_act_f32_to_q8_1_cpu(h_x.data(), h_xa.data(), T, kEmbd);
            std::vector<int32_t> h_src(n_rows);
            for (int i = 0; i < n_rows; ++i) h_src[i] = (i * 11 + 3) % T;

            uint8_t *d_raw = nullptr, *d_ms = nullptr;
            int32_t *d_off = nullptr, *d_src = nullptr;
            void* d_xa = nullptr;
            CK(cudaMalloc(&d_raw, h_raw.size()));
            CK(cudaMemcpy(d_raw, h_raw.data(), h_raw.size(), cudaMemcpyHostToDevice));
            CK(cudaMalloc(&d_ms, static_cast<size_t>(n_exp) * m_es));
            std::vector<const uint8_t*> ptr_m(n_exp), ptr_r(n_exp);
            std::vector<std::pair<uintptr_t, int16_t>> reg_slots;
            for (int e = 0; e < n_exp; ++e) {
                const uint8_t* se = d_raw + static_cast<size_t>(e) * raw_es;
                uint8_t* de = d_ms + static_cast<size_t>(e) * m_es;
                marlin_repack_gpu_agx(gu_t, se, de, kFF, kEmbd, nullptr, true);
                marlin_repack_gpu_agx(gu_t, se + raw_up_off, de + m_up_off, kFF, kEmbd, nullptr, true);
                marlin_repack_gpu_agx(d_t,  se + raw_dn_off, de + m_dn_off, kEmbd, kFF, nullptr, true);
                ptr_m[e] = de; ptr_r[e] = se;
                reg_slots.emplace_back(reinterpret_cast<uintptr_t>(de), static_cast<int16_t>(0));
            }
            std::sort(reg_slots.begin(), reg_slots.end());
            MarlinLayerSpec sp{};
            sp.on = true; sp.gu_type = gu_t; sp.d_type = d_t; sp.n_embd = kEmbd; sp.n_ff = kFF;
            sp.raw_bytes = raw_es; sp.raw_up_off = raw_up_off; sp.raw_down_off = raw_dn_off;
            sp.marlin_up_off = m_up_off; sp.marlin_down_off = m_dn_off; sp.slot_bytes = m_es;
            marlin_set_layers_agx({sp});
            marlin_register_device_slots_agx(dev, reinterpret_cast<uintptr_t>(d_ms),
                                             reinterpret_cast<uintptr_t>(d_ms) + static_cast<size_t>(n_exp) * m_es, reg_slots);

            CK(cudaMalloc(&d_off, h_off.size() * 4)); CK(cudaMalloc(&d_src, h_src.size() * 4));
            CK(cudaMalloc(&d_xa, h_xa.size() * sizeof(MarlinActQ81Block64)));
            CK(cudaMemcpy(d_off, h_off.data(), h_off.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_src, h_src.data(), h_src.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_xa, h_xa.data(), h_xa.size() * sizeof(MarlinActQ81Block64), cudaMemcpyHostToDevice));

            CanaryBuf d_ha_m, d_dm_m, d_ha_r, d_dm_r;
            d_ha_m.alloc(static_cast<size_t>(n_rows) * (kFF / 64) * 80u);
            d_dm_m.alloc(static_cast<size_t>(n_rows) * kEmbd * sizeof(float));
            d_ha_r.alloc(static_cast<size_t>(n_rows) * (kFF / 64) * 80u);
            d_dm_r.alloc(static_cast<size_t>(n_rows) * kEmbd * sizeof(float));

            bool dm16_m = false, dm16_r = false;
            AgxMoeNativeArgs am{};
            am.e0 = e0; am.e1 = e1; am.blobs = ptr_m.data();
            am.gu_type = gu_t; am.d_type = d_t;
            am.gu_row = raw_gu_rb; am.d_row = raw_d_rb; am.up_off = raw_up_off; am.down_off = raw_dn_off;
            am.n_expert = n_exp; am.n_rows = n_rows; am.off = d_off; am.xa = d_xa; am.src = d_src;
            am.ha = d_ha_m.ptr(); am.dm = reinterpret_cast<float*>(d_dm_m.ptr());
            am.dm16_want = dm16; am.dm16_used = &dm16_m;

            AgxMoeNativeArgs ar = am;
            ar.blobs = ptr_r.data(); ar.ha = d_ha_r.ptr(); ar.dm = reinterpret_cast<float*>(d_dm_r.ptr());
            ar.dm16_used = &dm16_r;

            const bool ok_m = try_moe_prefill_i8_2cta_native(am);
            const bool ok_r = try_moe_prefill_i8_2cta_native(ar);
            CK(cudaDeviceSynchronize());

            const int r_begin = h_off[e0], r_end = h_off[e1], r_cnt = r_end - r_begin;
            std::vector<float> got_m(static_cast<size_t>(r_cnt) * kEmbd), got_r(static_cast<size_t>(r_cnt) * kEmbd);
            if (!dm16) {
                std::vector<float> full_m(static_cast<size_t>(n_rows) * kEmbd), full_r(static_cast<size_t>(n_rows) * kEmbd);
                CK(cudaMemcpy(full_m.data(), d_dm_m.ptr(), full_m.size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(full_r.data(), d_dm_r.ptr(), full_r.size() * 4, cudaMemcpyDeviceToHost));
                std::memcpy(got_m.data(), full_m.data() + static_cast<size_t>(r_begin) * kEmbd, got_m.size() * 4);
                std::memcpy(got_r.data(), full_r.data() + static_cast<size_t>(r_begin) * kEmbd, got_r.size() * 4);
            } else {
                std::vector<uint16_t> full_m(static_cast<size_t>(n_rows) * kEmbd), full_r(static_cast<size_t>(n_rows) * kEmbd);
                CK(cudaMemcpy(full_m.data(), d_dm_m.ptr(), full_m.size() * 2, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(full_r.data(), d_dm_r.ptr(), full_r.size() * 2, cudaMemcpyDeviceToHost));
                for (int i = 0; i < r_cnt * kEmbd; ++i) {
                    got_m[i] = strata::quant::fp16_to_fp32(full_m[static_cast<size_t>(r_begin) * kEmbd + i]);
                    got_r[i] = strata::quant::fp16_to_fp32(full_r[static_cast<size_t>(r_begin) * kEmbd + i]);
                }
            }
            const Metrics pm = compare_outputs(got_m.data(), got_r.data(), r_cnt, kEmbd);
            const bool pass = ok_m && ok_r && (dm16_m == dm16) && (dm16_r == dm16) &&
                              d_ha_m.check_canaries() && d_dm_m.check_canaries() &&
                              pm.nonfinite == 0 && pm.rel_rmse <= 5e-4 && pm.cos_sim > 0.99999 && pm.kl_sym <= 1e-4;
            std::printf("[6B Marlin Prefill e0=%d..%d dm16=%d subnorm] vs_kscalar=%.2e cos=%.7f kl=%.2e -> %s\n",
                        e0, e1, dm16 ? 1 : 0, pm.rel_rmse, pm.cos_sim, pm.kl_sym, pass ? "PASS" : "FAIL");
            all_ok = all_ok && pass;

            marlin_clear_runtime_for_tests_agx();
            CK(cudaFree(d_raw)); CK(cudaFree(d_ms)); CK(cudaFree(d_off)); CK(cudaFree(d_src)); CK(cudaFree(d_xa));
        }
        unset_env_portable("STRATA_MARLIN_REPACK");
        unset_env_portable("STRATA_PF_MOE_I8_2CTA");
        unset_env_portable("STRATA_PF_DM16_MIN_T");
        reset_env_for_tests();
        reset_prefill_env_for_tests();
    }

    // ---- 6C. Upgraded kscalar v2 (TR=128 & TR=64, subnormal d, 0-ULP FP32 contraction, RO_EF memcmp==0) + Hybrid Dispatch Routing ----
    {
        auto kscalar_down_exact_fp32_ref = [](int wt, const uint8_t* row_w,
                                              const MarlinActQ81Block64* ha_row, int K) -> float {
            const size_t bs = raw_block_bytes(wt);
            const int ns = K / 64;
            float acc = 0.0f;
            for (int s = 0; s < ns; ++s) {
                const uint8_t* bp = row_w + static_cast<size_t>(s >> 2) * bs;
                const MarlinActQ81Block64& ab = ha_row[s];
                for (int H = 0; H < 2; ++H) {
                    const int ib = 2 * (s & 3) + H;
                    const int8_t* xq = ab.qs + 32 * H;
                    const float dx = (H == 0) ? ab.d0 : ab.d1;
                    if (wt == T_IQ4_XS) {
                        uint16_t db = 0, sh = 0;
                        std::memcpy(&db, bp, 2);
                        std::memcpy(&sh, bp + 2, 2);
                        const float d = strata::quant::fp16_to_fp32(db);
                        const int lo4 = (bp[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xF;
                        const int hi2 = (sh >> (2 * ib)) & 3;
                        const float sa = d * static_cast<float>((lo4 | (hi2 << 4)) - 32);
                        const uint8_t* qs = bp + 8 + 16 * ib;
                        int dot = 0;
                        for (int j = 0; j < 16; ++j) {
                            dot += static_cast<int>(kvalues_iq4nl[qs[j] & 0xF]) * static_cast<int>(xq[j]);
                            dot += static_cast<int>(kvalues_iq4nl[qs[j] >> 4])  * static_cast<int>(xq[16 + j]);
                        }
                        acc = std::fmaf(sa * dx, static_cast<float>(dot), acc);
                    } else if (wt == T_Q3_K) {
                        uint16_t db = 0;
                        std::memcpy(&db, bp + 108, 2);
                        const float d_neg = -strata::quant::fp16_to_fp32(db);
                        const int n = ib >> 2;
                        const int shift = 2 * (ib & 3);
                        const int sc0 = strata::kernels::q3_k_scale_at(bp + 96, 2 * ib + 0);
                        const int sc1 = strata::kernels::q3_k_scale_at(bp + 96, 2 * ib + 1);
                        int dot = 0;
                        for (int j = 0; j < 32; ++j) {
                            const int r4 = ((bp[32 + 32 * n + j] >> shift) & 3) | (((bp[j] >> ib) & 1) << 2);
                            const int sc = (j < 16) ? sc0 : sc1;
                            const int wf = -sc * (r4 - 4);
                            dot += wf * static_cast<int>(xq[j]);
                        }
                        acc = std::fmaf(d_neg * dx, static_cast<float>(dot), acc);
                    } else if (wt == T_Q4_K) {
                        uint16_t db = 0, dmb = 0;
                        std::memcpy(&db, bp, 2);
                        std::memcpy(&dmb, bp + 2, 2);
                        const float d = strata::quant::fp16_to_fp32(db);
                        const float dmin = strata::quant::fp16_to_fp32(dmb);
                        uint32_t sc = 0, mn = 0;
                        if (ib < 4) {
                            sc = bp[4 + ib] & 63u;
                            mn = bp[8 + ib] & 63u;
                        } else {
                            sc = (bp[8 + ib] & 0xFu) | ((bp[ib] >> 6) << 4);
                            mn = (bp[8 + ib] >> 4) | ((bp[4 + ib] >> 6) << 4);
                        }
                        const float sa_x = d * static_cast<float>(sc);
                        const float sa_y = -(dmin * static_cast<float>(mn));
                        const uint8_t* qs = bp + 16 + 32 * (ib >> 1);
                        const int hi_sh = 4 * (ib & 1);
                        int dot = 0;
                        for (int j = 0; j < 32; ++j) {
                            dot += static_cast<int>((qs[j] >> hi_sh) & 0xF) * static_cast<int>(xq[j]);
                        }
                        const float sm = (H == 0) ? ab.s0 : ab.s1;
                        acc = std::fmaf(dx, std::fmaf(sa_x, static_cast<float>(dot), sa_y * sm), acc);
                    } else if (wt == T_Q2_K) {
                        uint16_t db = 0, dmb = 0;
                        std::memcpy(&db, bp + 80, 2);
                        std::memcpy(&dmb, bp + 82, 2);
                        const float dw = strata::quant::fp16_to_fp32(db);
                        const float nm = -strata::quant::fp16_to_fp32(dmb);
                        const int n = ib >> 2;
                        const int shift = 2 * (ib & 3);
                        const int sc0 = bp[2 * ib + 0] & 0xF;
                        const int mn0 = bp[2 * ib + 0] >> 4;
                        const int sc1 = bp[2 * ib + 1] & 0xF;
                        const int mn1 = bp[2 * ib + 1] >> 4;
                        const uint8_t* qp = bp + 16 + 32 * n;
                        int dot = 0, s16_0 = 0, s16_1 = 0;
                        for (int j = 0; j < 16; ++j) {
                            const int q0 = ((qp[j] >> shift) & 3) * sc0;
                            const int q1 = ((qp[16 + j] >> shift) & 3) * sc1;
                            dot += q0 * static_cast<int>(xq[j]) + q1 * static_cast<int>(xq[16 + j]);
                            s16_0 += static_cast<int>(xq[j]);
                            s16_1 += static_cast<int>(xq[16 + j]);
                        }
                        const int ms = s16_0 * mn0 + s16_1 * mn1;
                        acc = std::fmaf(dx, std::fmaf(nm, static_cast<float>(ms), dw * static_cast<float>(dot)), acc);
                    }
                }
            }
            return acc;
        };

        set_env_portable("STRATA_PF_MOE_I8_2CTA", "1");
        unset_env_portable("STRATA_PF_MOE_HYBRID_DISPATCH");
        unset_env_portable("STRATA_MOE_RO_EVICT_FIRST");
        unset_env_portable("STRATA_PF_MOE_TR64");
        reset_env_for_tests();
        reset_moe_kqp_marlin_env_for_tests();

        struct KsCase { int gu_t; int d_t; bool tr64; const char* tag; };
        const KsCase ks_cases[] = {
            {T_IQ4_XS, T_IQ4_XS, false, "kscalar-v2 TR128 IQ4XS/IQ4XS"},
            {T_Q3_K,   T_Q3_K,   false, "kscalar-v2 TR128 Q3_K/Q3_K  "},
            {T_Q4_K,   T_Q4_K,   false, "kscalar-v2 TR128 Q4_K/Q4_K  "},
            {T_IQ4_XS, T_Q4_K,   false, "kscalar-v2 TR128 IQ4XS/Q4_K "},
            {T_Q2_K,   T_IQ4_XS, false, "kscalar-v2 TR128 Q2_K/IQ4XS "},
            {T_Q2_K,   T_Q2_K,   false, "kscalar-v2 TR128 Q2_K/Q2_K  "},
            {T_IQ4_XS, T_IQ4_XS, true,  "kscalar-v2 TR64  IQ4XS/IQ4XS"},
            {T_Q3_K,   T_Q3_K,   true,  "kscalar-v2 TR64  Q3_K/Q3_K  "},
            {T_Q4_K,   T_Q4_K,   true,  "kscalar-v2 TR64  Q4_K/Q4_K  "},
        };

        for (const auto& kc : ks_cases) {
            const int n_exp = 8;
            std::vector<int32_t> h_off(n_exp + 1, 0);
            std::vector<int> chk;
            int T = 140;
            if (!kc.tr64) {
                const int cnt_per_e = 140;  // 8 * 140 = 1120 -> exercises TR=128 kernel.
                for (int e = 0; e <= n_exp; ++e) h_off[e] = e * cnt_per_e;
                chk = {0, 63, 64, 127, 128, 139, 140, 279, 1119};
            } else {
                // Ragged small/odd counts covering TR=64 boundary rows (0, 1, 7, 8, 15, 16, 63, 64, 65).
                const int cnts[8] = {1, 7, 8, 9, 15, 16, 17, 65};
                for (int e = 0; e < n_exp; ++e) h_off[e + 1] = h_off[e] + cnts[e];
                T = 48;
                chk = {0, 1, 7, 8, 15, 16, 24, 39, 55, 72, 73, 136, 137};
            }
            const int n_rows = h_off[n_exp];
            std::vector<int32_t> h_src(n_rows);
            for (int i = 0; i < n_rows; ++i) h_src[i] = i % T;

            if (kc.tr64) set_env_portable("STRATA_PF_MOE_TR64", "1");
            else unset_env_portable("STRATA_PF_MOE_TR64");
            reset_prefill_env_for_tests();

            const size_t gu_rb = static_cast<size_t>(kEmbd / 256) * raw_block_bytes(kc.gu_t);
            const size_t d_rb  = static_cast<size_t>(kFF / 256) * raw_block_bytes(kc.d_t);
            const size_t up_off = static_cast<size_t>(kFF) * gu_rb;
            const size_t dn_off = 2u * up_off;
            const size_t es = dn_off + static_cast<size_t>(kEmbd) * d_rb;

            std::vector<uint8_t> h_blobs(static_cast<size_t>(n_exp) * es, 0u);
            for (int e = 0; e < n_exp; ++e) {
                uint8_t* eb = h_blobs.data() + static_cast<size_t>(e) * es;
                auto wg = make_realistic_subnormal_blocks(kc.gu_t, kFF * (kEmbd / 256), 27000u + static_cast<uint32_t>(kc.gu_t * 37 + e * 3 + (kc.tr64 ? 1000 : 0)));
                auto wu = make_realistic_subnormal_blocks(kc.gu_t, kFF * (kEmbd / 256), 28000u + static_cast<uint32_t>(kc.gu_t * 37 + e * 3 + (kc.tr64 ? 1000 : 0)));
                auto wd = make_realistic_subnormal_blocks(kc.d_t,  kEmbd * (kFF / 256), 29000u + static_cast<uint32_t>(kc.d_t * 37 + e * 3 + (kc.tr64 ? 1000 : 0)));
                std::memcpy(eb, wg.data(), wg.size());
                std::memcpy(eb + up_off, wu.data(), wu.size());
                std::memcpy(eb + dn_off, wd.data(), wd.size());
            }
            std::vector<float> h_x(static_cast<size_t>(T) * kEmbd);
            for (float& v : h_x) v = nd(rng);
            std::vector<MarlinActQ81Block64> h_xa(static_cast<size_t>(T) * (kEmbd / 64));
            marlin_quantize_act_f32_to_q8_1_cpu(h_x.data(), h_xa.data(), T, kEmbd);

            // CPU FP64 spot-check across TR boundary rows
            std::vector<float> ref_chk(chk.size() * kEmbd, 0.0f);
            std::vector<float> wr_g(kEmbd), wr_u(kEmbd), wr_d(kFF), mid(kFF), x_dq(kEmbd), h_dq(kFF);
            std::vector<MarlinActQ81Block64> h_mid_q8(kFF / 64);
            for (size_t ri = 0; ri < chk.size(); ++ri) {
                const int r = chk[ri];
                int e = 0;
                while (e + 1 < n_exp && h_off[e + 1] <= r) ++e;
                const uint8_t* eb = h_blobs.data() + static_cast<size_t>(e) * es;
                const MarlinActQ81Block64* x_row = h_xa.data() + static_cast<size_t>(h_src[r]) * (kEmbd / 64);
                for (int b = 0; b < kEmbd / 64; ++b) {
                    for (int j = 0; j < 32; ++j) {
                        x_dq[b * 64 + j]      = static_cast<float>(x_row[b].qs[j]) * x_row[b].d0;
                        x_dq[b * 64 + 32 + j] = static_cast<float>(x_row[b].qs[32 + j]) * x_row[b].d1;
                    }
                }
                for (int o = 0; o < kFF; ++o) {
                    dequant_row_fp32(kc.gu_t, eb + static_cast<size_t>(o) * gu_rb, kEmbd, wr_g.data());
                    dequant_row_fp32(kc.gu_t, eb + up_off + static_cast<size_t>(o) * gu_rb, kEmbd, wr_u.data());
                    double gv = 0.0, uv = 0.0;
                    for (int k = 0; k < kEmbd; ++k) { gv += static_cast<double>(wr_g[k]) * x_dq[k]; uv += static_cast<double>(wr_u[k]) * x_dq[k]; }
                    mid[o] = static_cast<float>((gv / (1.0 + std::exp(-gv))) * uv);
                }
                marlin_quantize_act_f32_to_q8_1_cpu(mid.data(), h_mid_q8.data(), 1, kFF);
                for (int b = 0; b < kFF / 64; ++b) {
                    for (int j = 0; j < 32; ++j) {
                        h_dq[b * 64 + j]      = static_cast<float>(h_mid_q8[b].qs[j]) * h_mid_q8[b].d0;
                        h_dq[b * 64 + 32 + j] = static_cast<float>(h_mid_q8[b].qs[32 + j]) * h_mid_q8[b].d1;
                    }
                }
                for (int o = 0; o < kEmbd; ++o) {
                    dequant_row_fp32(kc.d_t, eb + dn_off + static_cast<size_t>(o) * d_rb, kFF, wr_d.data());
                    double dv = 0.0;
                    for (int k = 0; k < kFF; ++k) dv += static_cast<double>(wr_d[k]) * h_dq[k];
                    ref_chk[ri * kEmbd + o] = static_cast<float>(dv);
                }
            }

            uint8_t* d_blobs = nullptr;
            int32_t *d_off = nullptr, *d_src = nullptr;
            void* d_xa = nullptr;
            CK(cudaMalloc(&d_blobs, h_blobs.size()));
            CK(cudaMemcpy(d_blobs, h_blobs.data(), h_blobs.size(), cudaMemcpyHostToDevice));
            CK(cudaMalloc(&d_off, h_off.size() * 4)); CK(cudaMalloc(&d_src, h_src.size() * 4));
            CK(cudaMalloc(&d_xa, h_xa.size() * sizeof(MarlinActQ81Block64)));
            CK(cudaMemcpy(d_off, h_off.data(), h_off.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_src, h_src.data(), h_src.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_xa, h_xa.data(), h_xa.size() * sizeof(MarlinActQ81Block64), cudaMemcpyHostToDevice));

            CanaryBuf d_ha, d_dm0, d_dm1;
            d_ha.alloc(static_cast<size_t>(n_rows) * (kFF / 64) * 80u);
            d_dm0.alloc(static_cast<size_t>(n_rows) * kEmbd * sizeof(float));
            d_dm1.alloc(static_cast<size_t>(n_rows) * kEmbd * sizeof(float));
            std::vector<const uint8_t*> bptrs(n_exp);
            for (int e = 0; e < n_exp; ++e) bptrs[e] = d_blobs + static_cast<size_t>(e) * es;

            AgxMoeNativeArgs args{};
            args.e0 = 0; args.e1 = n_exp; args.blobs = bptrs.data();
            args.gu_type = kc.gu_t; args.d_type = kc.d_t;
            args.gu_row = gu_rb; args.d_row = d_rb; args.up_off = up_off; args.down_off = dn_off;
            args.n_expert = n_exp; args.n_rows = n_rows; args.off = d_off; args.xa = d_xa; args.src = d_src;
            args.ha = d_ha.ptr(); args.dm = reinterpret_cast<float*>(d_dm0.ptr());

            set_env_portable("STRATA_MOE_RO_EVICT_FIRST", "0");
            reset_moe_kqp_marlin_env_for_tests();
            const bool ok0 = try_moe_prefill_i8_2cta_native(args);
            CK(cudaDeviceSynchronize());

            set_env_portable("STRATA_MOE_RO_EVICT_FIRST", "1");
            reset_moe_kqp_marlin_env_for_tests();
            args.dm = reinterpret_cast<float*>(d_dm1.ptr());
            const bool ok1 = try_moe_prefill_i8_2cta_native(args);
            CK(cudaDeviceSynchronize());

            std::vector<float> full0(static_cast<size_t>(n_rows) * kEmbd), full1(static_cast<size_t>(n_rows) * kEmbd);
            std::vector<MarlinActQ81Block64> h_ha_gpu(static_cast<size_t>(n_rows) * (kFF / 64));
            CK(cudaMemcpy(full0.data(), d_dm0.ptr(), full0.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(full1.data(), d_dm1.ptr(), full1.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_ha_gpu.data(), d_ha.ptr(), h_ha_gpu.size() * sizeof(MarlinActQ81Block64), cudaMemcpyDeviceToHost));
            const bool ef_exact = (std::memcmp(full0.data(), full1.data(), full0.size() * 4) == 0);
            std::vector<float> got_chk(chk.size() * kEmbd), exact_down_ref(chk.size() * kEmbd);
            for (size_t ri = 0; ri < chk.size(); ++ri) {
                const int r = chk[ri];
                int e = 0;
                while (e + 1 < n_exp && h_off[e + 1] <= r) ++e;
                const uint8_t* eb = h_blobs.data() + static_cast<size_t>(e) * es;
                const MarlinActQ81Block64* ha_r = h_ha_gpu.data() + static_cast<size_t>(r) * (kFF / 64);
                std::memcpy(got_chk.data() + ri * kEmbd, full0.data() + static_cast<size_t>(r) * kEmbd, kEmbd * 4);
                for (int o = 0; o < kEmbd; ++o) {
                    exact_down_ref[ri * kEmbd + o] = kscalar_down_exact_fp32_ref(
                        kc.d_t, eb + dn_off + static_cast<size_t>(o) * d_rb, ha_r, kFF);
                }
            }
            const Metrics pm = compare_outputs(got_chk.data(), ref_chk.data(), static_cast<int64_t>(chk.size()), kEmbd);
            const Metrics exact_m = compare_outputs(got_chk.data(), exact_down_ref.data(), static_cast<int64_t>(chk.size()), kEmbd);
            const bool pass = ok0 && ok1 && ef_exact && d_ha.check_canaries() && d_dm0.check_canaries() && d_dm1.check_canaries() &&
                              pm.nonfinite == 0 && pm.rel_rmse < 5e-3 && pm.cos_sim > 0.9999 && pm.kl_sym <= 1e-4 &&
                              exact_m.nonfinite == 0 && exact_m.max_ulp == 0u;
            std::printf("[6C %-28s subnorm] rel=%.2e cos=%.6f kl=%.2e exact_ulp=%u ef_exact=%d -> %s\n",
                        kc.tag, pm.rel_rmse, pm.cos_sim, pm.kl_sym, exact_m.max_ulp, ef_exact ? 1 : 0, pass ? "PASS" : "FAIL");
            all_ok = all_ok && pass;

            // Hybrid routing contract check on IQ4_XS/IQ4_XS (delegates at n_rows<=8192 iff KQP-fast active) vs Q4_K/Q4_K
            if (!kc.tr64 && kc.gu_t == T_IQ4_XS && kc.d_t == T_IQ4_XS) {
                set_env_portable("STRATA_PF_MOE_HYBRID_DISPATCH", "1");
                set_env_portable("STRATA_PF_MOE_HYBRID_TR64_MAX_T", "1024");
                set_env_portable("STRATA_KQP_CUDA", "1");
                set_env_portable("STRATA_KQP_CUDA_FAST", "1");
                reset_moe_kqp_marlin_env_for_tests();
                args.dm = reinterpret_cast<float*>(d_dm0.ptr());
                args.n_rows = n_rows;  // 1120 (T=140 <= 1024) stays within allocated d_ha/d_dm0/d_src bounds.
                const bool hyb_small = try_moe_prefill_i8_2cta_native(args);
                // Also verify explicit STRATA_PF_MOE_I8_2CTA=0 suppresses pf_dm16_e4m3 hijack.
                unset_env_portable("STRATA_PF_MOE_HYBRID_DISPATCH");
                set_env_portable("STRATA_PF_MOE_I8_2CTA", "0");
                set_env_portable("STRATA_PF_DM16_E4M3", "1");
                reset_env_for_tests();
                reset_moe_kqp_marlin_env_for_tests();
                args.dm16_want = true;
                const bool no_hijack = !try_moe_prefill_i8_2cta_native(args);
                args.dm16_want = false;
                const bool hyb_ok = (!hyb_small) && no_hijack;
                std::printf("[6C Hybrid Routing IQ4XS T=512 + explicit=0] delegated=%d no_hijack=%d -> %s\n",
                            (!hyb_small) ? 1 : 0, no_hijack ? 1 : 0, hyb_ok ? "PASS" : "FAIL");
                all_ok = all_ok && hyb_ok;
                set_env_portable("STRATA_PF_MOE_I8_2CTA", "1");
                unset_env_portable("STRATA_PF_DM16_E4M3");
                unset_env_portable("STRATA_PF_MOE_HYBRID_TR64_MAX_T");
                unset_env_portable("STRATA_KQP_CUDA");
                unset_env_portable("STRATA_KQP_CUDA_FAST");
                reset_env_for_tests();
                reset_moe_kqp_marlin_env_for_tests();
            } else if (!kc.tr64 && kc.gu_t == T_Q4_K && kc.d_t == T_Q4_K) {
                set_env_portable("STRATA_PF_MOE_HYBRID_DISPATCH", "1");
                set_env_portable("STRATA_PF_MOE_HYBRID_TR64_MAX_T", "1024");
                set_env_portable("STRATA_KQP_CUDA", "1");
                set_env_portable("STRATA_KQP_CUDA_FAST", "1");
                reset_moe_kqp_marlin_env_for_tests();
                args.dm = reinterpret_cast<float*>(d_dm0.ptr());
                const bool hyb_q4k = try_moe_prefill_i8_2cta_native(args);
                CK(cudaDeviceSynchronize());
                std::printf("[6C Hybrid Routing Q4_K  T<=1K (expect 2CTA)] ran_2cta=%d -> %s\n",
                            hyb_q4k ? 1 : 0, hyb_q4k ? "PASS" : "FAIL");
                all_ok = all_ok && hyb_q4k;
                unset_env_portable("STRATA_PF_MOE_HYBRID_DISPATCH");
                unset_env_portable("STRATA_PF_MOE_HYBRID_TR64_MAX_T");
                unset_env_portable("STRATA_KQP_CUDA");
                unset_env_portable("STRATA_KQP_CUDA_FAST");
                reset_moe_kqp_marlin_env_for_tests();
            }

            CK(cudaFree(d_blobs)); CK(cudaFree(d_off)); CK(cudaFree(d_src)); CK(cudaFree(d_xa));
        }
        unset_env_portable("STRATA_PF_MOE_I8_2CTA");
        unset_env_portable("STRATA_PF_MOE_TR64");
        unset_env_portable("STRATA_MOE_RO_EVICT_FIRST");
        reset_env_for_tests();
        reset_prefill_env_for_tests();
        reset_moe_kqp_marlin_env_for_tests();
    }

    // ---- 6D. SH9 sm_80+ Widening (T=12 & T=16) + Decode RO_EF memcmp==0 ----
    {
        set_env_portable("STRATA_SH9_MAX_N", "16");
        unset_env_portable("STRATA_MOE_SH9");
        unset_env_portable("STRATA_MOE_RO_EVICT_FIRST");
        reset_moe_kqp_marlin_env_for_tests();
        strata::kernels::native_expert_set_mode(8, 0);  // bypass earlier Test 5 exp_mode() cache in same process

        const bool en = strata::kernels::native_expert_sh9_enabled();
        const bool sup_iq4 = strata::kernels::native_expert_sh9_supported(T_IQ4_XS, T_IQ4_XS, kEmbd, kFF);
        const bool sup_q4k = strata::kernels::native_expert_sh9_supported(T_Q4_K, T_Q4_K, kEmbd, kFF);

        // Build Q8_0 shared expert weights once
        std::vector<uint8_t> h_shg, h_shu, h_shd;
        std::vector<float> dq_shg, dq_shu, dq_shd;
        make_q8_0_weights_host(kFF, kEmbd, 31001u, h_shg, dq_shg);
        make_q8_0_weights_host(kFF, kEmbd, 31002u, h_shu, dq_shu);
        make_q8_0_weights_host(kEmbd, kFF, 31003u, h_shd, dq_shd);
        uint8_t *d_shg = nullptr, *d_shu = nullptr, *d_shd = nullptr;
        CK(cudaMalloc(&d_shg, h_shg.size())); CK(cudaMalloc(&d_shu, h_shu.size())); CK(cudaMalloc(&d_shd, h_shd.size()));
        CK(cudaMemcpy(d_shg, h_shg.data(), h_shg.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_shu, h_shu.data(), h_shu.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_shd, h_shd.data(), h_shd.size(), cudaMemcpyHostToDevice));

        struct Sh9Case { int gu_t; int d_t; int sh_ntok; const char* tag; };
        const Sh9Case sc_list[] = {
            {T_IQ4_XS, T_IQ4_XS, 12, "SH9 T=12 IQ4XS/IQ4XS"},
            {T_Q4_K,   T_Q4_K,   16, "SH9 T=16 Q4_K/Q4_K  "},
        };
        for (const auto& sc : sc_list) {
            const int n_exp = 6;
            const int cnts[6] = {1, 2, 3, 2, 4, 3};
            std::vector<int32_t> h_gs(n_exp + 1, 0);
            for (int e = 0; e < n_exp; ++e) h_gs[e + 1] = h_gs[e] + cnts[e];
            const int n_ent = h_gs[n_exp];

            strata::kernels::NativeExpertLayout L = strata::kernels::native_expert_layout(sc.gu_t, sc.d_t, kEmbd, kFF);
            std::vector<uint8_t> h_raw(static_cast<size_t>(n_exp) * L.bytes, 0u);
            for (int e = 0; e < n_exp; ++e) {
                uint8_t* eb = h_raw.data() + static_cast<size_t>(e) * L.bytes;
                auto wg = make_realistic_subnormal_blocks(sc.gu_t, kFF * (kEmbd / 256), 32000u + e * 3 + sc.sh_ntok);
                auto wu = make_realistic_subnormal_blocks(sc.gu_t, kFF * (kEmbd / 256), 33000u + e * 3 + sc.sh_ntok);
                auto wd = make_realistic_subnormal_blocks(sc.d_t,  kEmbd * (kFF / 256), 34000u + e * 3 + sc.sh_ntok);
                std::memcpy(eb, wg.data(), wg.size());
                std::memcpy(eb + L.up_off, wu.data(), wu.size());
                std::memcpy(eb + L.down_off, wd.data(), wd.size());
            }
            std::vector<float> h_xf(static_cast<size_t>(sc.sh_ntok) * kEmbd);
            for (float& v : h_xf) v = nd(rng) * 0.5f;
            float* d_xf = nullptr;
            void* d_xq = nullptr;
            CK(cudaMalloc(&d_xf, h_xf.size() * sizeof(float)));
            CK(cudaMemcpy(d_xf, h_xf.data(), h_xf.size() * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMalloc(&d_xq, static_cast<size_t>(sc.sh_ntok) * (kEmbd / 32) * 36u));
            strata::kernels::quantize_q8_1_rows(d_xf, sc.sh_ntok, kEmbd, d_xq, nullptr);

            std::vector<int32_t> h_edst(n_ent), h_etok(n_ent);
            for (int i = 0; i < n_ent; ++i) { h_edst[i] = i; h_etok[i] = i % sc.sh_ntok; }
            uint8_t* d_raw = nullptr;
            unsigned long long* d_gp = nullptr;
            int32_t *d_gs = nullptr, *d_ng = nullptr, *d_edst = nullptr, *d_etok = nullptr;
            CK(cudaMalloc(&d_raw, h_raw.size()));
            CK(cudaMemcpy(d_raw, h_raw.data(), h_raw.size(), cudaMemcpyHostToDevice));
            std::vector<unsigned long long> h_gp(n_exp);
            for (int e = 0; e < n_exp; ++e) h_gp[e] = reinterpret_cast<unsigned long long>(d_raw + static_cast<size_t>(e) * L.bytes);
            CK(cudaMalloc(&d_gp, h_gp.size() * 8)); CK(cudaMalloc(&d_gs, h_gs.size() * 4));
            CK(cudaMalloc(&d_ng, 4)); CK(cudaMalloc(&d_edst, n_ent * 4)); CK(cudaMalloc(&d_etok, n_ent * 4));
            CK(cudaMemcpy(d_gp, h_gp.data(), h_gp.size() * 8, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_gs, h_gs.data(), h_gs.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_ng, &n_exp, 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_edst, h_edst.data(), n_ent * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_etok, h_etok.data(), n_ent * 4, cudaMemcpyHostToDevice));

            const size_t scr_b = strata::kernels::native_expert_scratch_bytes(n_ent, kFF);
            const size_t out_b = static_cast<size_t>(n_ent) * kEmbd * sizeof(float);
            CanaryBuf d_scr_sh9, d_out_sh9, d_sh_hq, d_sh_out, d_scr_ref, d_out_ref, d_out_ef;
            d_scr_sh9.alloc(scr_b); d_out_sh9.alloc(out_b);
            d_sh_hq.alloc(static_cast<size_t>(sc.sh_ntok) * (kFF / 32) * 36u);
            d_sh_out.alloc(static_cast<size_t>(sc.sh_ntok) * kEmbd * sizeof(float));
            d_scr_ref.alloc(scr_b); d_out_ref.alloc(out_b); d_out_ef.alloc(out_b);

            const bool sh9_ok = strata::kernels::native_expert_grouped_sh9(
                L, d_gp, d_gs, d_ng, d_edst, d_etok, n_exp, n_ent, d_xq,
                d_scr_sh9.ptr(), reinterpret_cast<float*>(d_out_sh9.ptr()),
                d_shg, d_shu, d_shd, d_sh_hq.ptr(), reinterpret_cast<float*>(d_sh_out.ptr()),
                sc.sh_ntok, nullptr);
            set_env_portable("STRATA_MOE_RO_EVICT_FIRST", "0");
            reset_moe_kqp_marlin_env_for_tests();
            strata::kernels::native_expert_grouped(
                L, d_gp, d_gs, d_ng, d_edst, d_etok, n_exp, n_ent, d_xq,
                d_scr_ref.ptr(), reinterpret_cast<float*>(d_out_ref.ptr()), nullptr, 0);
            set_env_portable("STRATA_MOE_RO_EVICT_FIRST", "1");
            reset_moe_kqp_marlin_env_for_tests();
            strata::kernels::native_expert_grouped(
                L, d_gp, d_gs, d_ng, d_edst, d_etok, n_exp, n_ent, d_xq,
                d_scr_ref.ptr(), reinterpret_cast<float*>(d_out_ef.ptr()), nullptr, 0);
            CK(cudaDeviceSynchronize());

            std::vector<float> got_routed(static_cast<size_t>(n_ent) * kEmbd), ref_routed(static_cast<size_t>(n_ent) * kEmbd), got_ef(static_cast<size_t>(n_ent) * kEmbd);
            std::vector<float> got_sh(static_cast<size_t>(sc.sh_ntok) * kEmbd);
            CK(cudaMemcpy(got_routed.data(), d_out_sh9.ptr(), out_b, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(ref_routed.data(), d_out_ref.ptr(), out_b, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(got_ef.data(),     d_out_ef.ptr(),  out_b, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(got_sh.data(),     d_sh_out.ptr(),  got_sh.size() * 4, cudaMemcpyDeviceToHost));

            // CPU FP64 check on shared expert token 0 and last token (sh_ntok - 1) -> verifies n > 8 tokens computed.
            std::vector<HostQ81Block36> h_xq_back(static_cast<size_t>(sc.sh_ntok) * (kEmbd / 32));
            CK(cudaMemcpy(h_xq_back.data(), d_xq, h_xq_back.size() * 36u, cudaMemcpyDeviceToHost));
            const int sh_chk[2] = {0, sc.sh_ntok - 1};
            std::vector<float> ref_sh(2u * kEmbd), got_sh_chk(2u * kEmbd);
            for (int ci = 0; ci < 2; ++ci) {
                const int tok = sh_chk[ci];
                std::vector<float> x_dq(kEmbd), mid(kFF), mid_dq;
                std::vector<HostQ81Block36> tmp_hq;
                for (int b = 0; b < kEmbd / 32; ++b) {
                    const auto& blk = h_xq_back[static_cast<size_t>(tok) * (kEmbd / 32) + b];
                    const float d8 = strata::quant::fp16_to_fp32(blk.d_bits);
                    for (int j = 0; j < 32; ++j) x_dq[b * 32 + j] = d8 * static_cast<float>(blk.qs[j]);
                }
                for (int o = 0; o < kFF; ++o) {
                    double gv = 0.0, uv = 0.0;
                    for (int k = 0; k < kEmbd; ++k) {
                        gv += static_cast<double>(dq_shg[static_cast<size_t>(o) * kEmbd + k]) * x_dq[k];
                        uv += static_cast<double>(dq_shu[static_cast<size_t>(o) * kEmbd + k]) * x_dq[k];
                    }
                    mid[o] = static_cast<float>((gv / (1.0 + std::exp(-gv))) * uv);
                }
                quant_q8_1_36_host(mid.data(), 1, kFF, tmp_hq, mid_dq);
                for (int o = 0; o < kEmbd; ++o) {
                    double dv = 0.0;
                    for (int k = 0; k < kFF; ++k) dv += static_cast<double>(dq_shd[static_cast<size_t>(o) * kFF + k]) * mid_dq[k];
                    ref_sh[static_cast<size_t>(ci) * kEmbd + o] = static_cast<float>(dv);
                }
                std::memcpy(got_sh_chk.data() + static_cast<size_t>(ci) * kEmbd, got_sh.data() + static_cast<size_t>(tok) * kEmbd, kEmbd * 4);
            }

            const Metrics m_rt = compare_outputs(got_routed.data(), ref_routed.data(), n_ent, kEmbd);
            const Metrics m_sh = compare_outputs(got_sh_chk.data(), ref_sh.data(), 2, kEmbd);
            const bool ef_exact = (std::memcmp(ref_routed.data(), got_ef.data(), out_b) == 0);
            const bool pass = en && sup_iq4 && sup_q4k && sh9_ok && ef_exact &&
                              d_scr_sh9.check_canaries() && d_out_sh9.check_canaries() &&
                              d_sh_hq.check_canaries() && d_sh_out.check_canaries() &&
                              m_rt.nonfinite == 0 && m_rt.rel_rmse <= 1e-4 &&
                              m_sh.nonfinite == 0 && m_sh.rel_rmse < 5e-3 && m_sh.cos_sim > 0.9999;
            std::printf("[6D %-20s en=%d ok=%d] routed=%.2e sh_cpu=%.2e dec_ef_exact=%d -> %s\n",
                        sc.tag, en ? 1 : 0, sh9_ok ? 1 : 0, m_rt.rel_rmse, m_sh.rel_rmse, ef_exact ? 1 : 0, pass ? "PASS" : "FAIL");
            all_ok = all_ok && pass;

            CK(cudaFree(d_xf)); CK(cudaFree(d_xq)); CK(cudaFree(d_raw));
            CK(cudaFree(d_gp)); CK(cudaFree(d_gs)); CK(cudaFree(d_ng)); CK(cudaFree(d_edst)); CK(cudaFree(d_etok));
        }

        CK(cudaFree(d_shg)); CK(cudaFree(d_shu)); CK(cudaFree(d_shd));
        strata::kernels::native_expert_set_mode(-1, 0);
        unset_env_portable("STRATA_SH9_MAX_N");
        unset_env_portable("STRATA_MOE_RO_EVICT_FIRST");
        reset_moe_kqp_marlin_env_for_tests();
    }

    return all_ok;
}

// =================================================================================================
// 7. Decode MoE Weight-Once 0-ULP vs R=1 Parity + Q4_K Subnormal/Cancellation (d8*sum(q_i8)) Gate
// =================================================================================================
void clear_decode_cell3_envs() {
    unset_env_portable("STRATA_IQ3_SH9");
    unset_env_portable("STRATA_GU_NT512");
    unset_env_portable("STRATA_MOE_W64_TC");
    unset_env_portable("STRATA_MOE_W64_TC_MIN_ENT");
    unset_env_portable("STRATA_SM86_W64_EXACT_4CTA");
    unset_env_portable("STRATA_KQP_PARALLEL_MOE_TC_MIN");
    unset_env_portable("STRATA_MOE_W64_TRIPLE_PIPE");
    unset_env_portable("STRATA_DEC_SHORT_BATCH_MMA");
    unset_env_portable("STRATA_DEC_SHORT_BATCH_MMA_MIN");
    unset_env_portable("STRATA_DEC_SHORT_BATCH_MMA_MIN_ENTRIES");
    unset_env_portable("STRATA_DEC_COLD_EF_GEMV");
    unset_env_portable("STRATA_MARLIN_REPACK");
    unset_env_portable("STRATA_MARLIN_DIRECT_MAX_ENTRIES");
    unset_env_portable("STRATA_MARLIN_SWAPAB_MIN_CNT");
    unset_env_portable("STRATA_MARLIN_M1_SPLITK2");
    unset_env_portable("STRATA_MOE_RO_EVICT_FIRST");
    reset_env_for_tests();
    reset_prefill_env_for_tests();
    reset_moe_kqp_marlin_env_for_tests();
}

bool test_decode_weight_once_and_q4k_parity() {
    bool all_ok = true;
    clear_decode_cell3_envs();
    strata::kernels::native_expert_set_mode(-1, 0);

    std::mt19937 rng(737373u);
    std::normal_distribution<float> nd(0.35f, 0.70f);

    const std::pair<int, int> wo_pairs[3] = {
        {T_IQ4_XS, T_IQ4_XS},
        {T_IQ4_XS, T_Q4_K},
        {T_Q4_K,   T_Q4_K},
    };

    // ---- 7A. Weight-Once 0-ULP (memcmp==0, max_ulp==0) vs Flattened R=1 Parity ----
    // Exercises R=1,2,4 (GU) and R=1,2,4,8 (Down) plus adaptive evict_first (cnt<=4) vs evict_normal (cnt>4)
    // across cnt in {1, 2, 3, 4, 5, 7, 8, 9, 13} (Marlin Unified) and {1, 2, 3, 4, 5, 7} (Short-MMA Cold-EF).
    {
        const std::vector<int> cnts_full = {1, 2, 3, 4, 5, 7, 8, 9, 13};  // sum = 52 rows, 9 experts
        const int n_exp = static_cast<int>(cnts_full.size());
        std::vector<int32_t> h_gs(n_exp + 1, 0);
        for (int e = 0; e < n_exp; ++e) h_gs[e + 1] = h_gs[e] + cnts_full[e];
        const int n_ent = h_gs[n_exp];  // 52
        const int T = 13;

        // Permuted ent_dst + distinct ent_tok across all 52 entries
        std::vector<int32_t> h_edst(n_ent), h_etok(n_ent);
        for (int i = 0; i < n_ent; ++i) {
            h_edst[i] = n_ent - 1 - i;
            h_etok[i] = (i * 5 + 3) % T;
        }
        // Flattened R=1 descriptor: n_ent singleton groups of cnt == 1 pointing to identical expert blobs.
        std::vector<int32_t> h_gs_r1(n_ent + 1, 0);
        for (int i = 0; i <= n_ent; ++i) h_gs_r1[i] = i;

        // Cold-EF subset: cnt in {1, 2, 3, 4, 5, 7} (first 6 experts, sum = 22 rows, all < min_cnt=8)
        const int n_exp_cef = 6;
        const int n_ent_cef = h_gs[n_exp_cef];  // 22
        std::vector<int32_t> h_gs_cef(n_ent_cef + 1, 0);
        for (int e = 0; e <= n_exp_cef; ++e) h_gs_cef[e] = h_gs[e];
        std::vector<int32_t> h_edst_cef(n_ent_cef), h_etok_cef(n_ent_cef);
        for (int i = 0; i < n_ent_cef; ++i) {
            h_edst_cef[i] = n_ent_cef - 1 - i;
            h_etok_cef[i] = (i * 5 + 3) % T;
        }
        std::vector<int32_t> h_gs_cef_r1(n_ent_cef + 1, 0);
        for (int i = 0; i <= n_ent_cef; ++i) h_gs_cef_r1[i] = i;

        std::vector<float> h_xf(static_cast<size_t>(T) * kEmbd);
        for (size_t i = 0; i < h_xf.size(); ++i) {
            const float v = nd(rng);
            h_xf[i] = (v > 0.0f ? v : 0.10f * v) * ((i % 89u == 0u) ? 10.0f : 1.0f);
        }
        float* d_xf = nullptr;
        void* d_xq = nullptr;
        CK(cudaMalloc(&d_xf, h_xf.size() * sizeof(float)));
        CK(cudaMemcpy(d_xf, h_xf.data(), h_xf.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_xq, static_cast<size_t>(T) * (kEmbd / 32) * 36u));
        strata::kernels::quantize_q8_1_rows(d_xf, T, kEmbd, d_xq, nullptr);
        CK(cudaDeviceSynchronize());

        int32_t *d_gs_pad = nullptr, *d_gs_r1 = nullptr, *d_ng_grp = nullptr, *d_ng_r1 = nullptr;
        int32_t *d_edst = nullptr, *d_etok = nullptr;
        int32_t *d_gs_cef = nullptr, *d_gs_cef_r1 = nullptr, *d_ng_cef = nullptr, *d_ng_cef_r1 = nullptr;
        int32_t *d_edst_cef = nullptr, *d_etok_cef = nullptr;

        // Zero-pad grp_start to cap_groups+1 (= n_ent+1) matching live CUDA-Graph verify geometry.
        std::vector<int32_t> h_gs_pad(n_ent + 1, n_ent);
        for (int e = 0; e <= n_exp; ++e) h_gs_pad[e] = h_gs[e];

        CK(cudaMalloc(&d_gs_pad, h_gs_pad.size() * 4));
        CK(cudaMalloc(&d_gs_r1, h_gs_r1.size() * 4));
        CK(cudaMalloc(&d_ng_grp, 4));
        CK(cudaMalloc(&d_ng_r1, 4));
        CK(cudaMalloc(&d_edst, n_ent * 4));
        CK(cudaMalloc(&d_etok, n_ent * 4));
        CK(cudaMemcpy(d_gs_pad, h_gs_pad.data(), h_gs_pad.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_gs_r1, h_gs_r1.data(), h_gs_r1.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_ng_grp, &n_exp, 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_ng_r1, &n_ent, 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_edst, h_edst.data(), n_ent * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_etok, h_etok.data(), n_ent * 4, cudaMemcpyHostToDevice));

        CK(cudaMalloc(&d_gs_cef, h_gs_cef.size() * 4));
        CK(cudaMalloc(&d_gs_cef_r1, h_gs_cef_r1.size() * 4));
        CK(cudaMalloc(&d_ng_cef, 4));
        CK(cudaMalloc(&d_ng_cef_r1, 4));
        CK(cudaMalloc(&d_edst_cef, n_ent_cef * 4));
        CK(cudaMalloc(&d_etok_cef, n_ent_cef * 4));
        CK(cudaMemcpy(d_gs_cef, h_gs_cef.data(), h_gs_cef.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_gs_cef_r1, h_gs_cef_r1.data(), h_gs_cef_r1.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_ng_cef, &n_exp_cef, 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_ng_cef_r1, &n_ent_cef, 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_edst_cef, h_edst_cef.data(), n_ent_cef * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_etok_cef, h_etok_cef.data(), n_ent_cef * 4, cudaMemcpyHostToDevice));

        for (int pi = 0; pi < 3; ++pi) {
            const int gu_t = wo_pairs[pi].first;
            const int d_t  = wo_pairs[pi].second;

            strata::kernels::NativeExpertLayout L_raw = strata::kernels::native_expert_layout(gu_t, d_t, kEmbd, kFF);
            strata::kernels::NativeExpertLayout L_marlin = L_raw;
            L_marlin.marlin = true;

            const size_t m_up_off = marlin_v2_payload_bytes(gu_t, kFF, kEmbd);
            const size_t m_dn_off = 2u * m_up_off;
            const size_t m_es = m_dn_off + marlin_v2_payload_bytes(d_t, kEmbd, kFF);

            std::vector<uint8_t> h_raw(static_cast<size_t>(n_exp) * L_raw.bytes, 0u);
            for (int e = 0; e < n_exp; ++e) {
                uint8_t* eb = h_raw.data() + static_cast<size_t>(e) * L_raw.bytes;
                auto wg = make_realistic_subnormal_blocks(gu_t, kFF * (kEmbd / 256), 41000u + static_cast<uint32_t>(pi * 97 + e * 3));
                auto wu = make_realistic_subnormal_blocks(gu_t, kFF * (kEmbd / 256), 42000u + static_cast<uint32_t>(pi * 97 + e * 3));
                auto wd = make_realistic_subnormal_blocks(d_t,  kEmbd * (kFF / 256), 43000u + static_cast<uint32_t>(pi * 97 + e * 3));
                std::memcpy(eb, wg.data(), wg.size());
                std::memcpy(eb + L_raw.up_off, wu.data(), wu.size());
                std::memcpy(eb + L_raw.down_off, wd.data(), wd.size());
            }

            uint8_t *d_raw = nullptr, *d_ms = nullptr;
            CK(cudaMalloc(&d_raw, h_raw.size()));
            CK(cudaMemcpy(d_raw, h_raw.data(), h_raw.size(), cudaMemcpyHostToDevice));
            CK(cudaMalloc(&d_ms, static_cast<size_t>(n_exp) * m_es));

            std::vector<unsigned long long> h_gr_pad(n_ent, 0ULL), h_gm_pad(n_ent, 0ULL);
            std::vector<unsigned long long> h_gr_r1(n_ent, 0ULL), h_gm_r1(n_ent, 0ULL);
            for (int e = 0; e < n_exp; ++e) {
                const uint8_t* se = d_raw + static_cast<size_t>(e) * L_raw.bytes;
                uint8_t* de = d_ms + static_cast<size_t>(e) * m_es;
                if (!marlin_repack_gpu_agx(gu_t, se, de, kFF, kEmbd, nullptr, true) ||
                    !marlin_repack_gpu_agx(gu_t, se + L_raw.up_off, de + m_up_off, kFF, kEmbd, nullptr, true) ||
                    !marlin_repack_gpu_agx(d_t,  se + L_raw.down_off, de + m_dn_off, kEmbd, kFF, nullptr, true)) {
                    all_ok = false;
                }
                h_gr_pad[e] = reinterpret_cast<unsigned long long>(se);
                h_gm_pad[e] = reinterpret_cast<unsigned long long>(de);
                for (int r = h_gs[e]; r < h_gs[e + 1]; ++r) {
                    h_gr_r1[r] = h_gr_pad[e];
                    h_gm_r1[r] = h_gm_pad[e];
                }
            }
            CK(cudaDeviceSynchronize());

            unsigned long long *d_gr_pad = nullptr, *d_gm_pad = nullptr, *d_gr_r1 = nullptr, *d_gm_r1 = nullptr;
            CK(cudaMalloc(&d_gr_pad, n_ent * 8));
            CK(cudaMalloc(&d_gm_pad, n_ent * 8));
            CK(cudaMalloc(&d_gr_r1,  n_ent * 8));
            CK(cudaMalloc(&d_gm_r1,  n_ent * 8));
            CK(cudaMemcpy(d_gr_pad, h_gr_pad.data(), n_ent * 8, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_gm_pad, h_gm_pad.data(), n_ent * 8, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_gr_r1,  h_gr_r1.data(),  n_ent * 8, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_gm_r1,  h_gm_r1.data(),  n_ent * 8, cudaMemcpyHostToDevice));

            const size_t scr_b = strata::kernels::native_expert_scratch_bytes(n_ent, kFF);
            const size_t out_b = static_cast<size_t>(n_ent) * kEmbd * sizeof(float);
            CanaryBuf d_scr_a, d_out_a, d_scr_b, d_out_b, d_out_raw;
            d_scr_a.alloc(scr_b); d_out_a.alloc(out_b);
            d_scr_b.alloc(scr_b); d_out_b.alloc(out_b);
            d_out_raw.alloc(out_b);

            // Upstream raw reference on full 52 entries
            clear_decode_cell3_envs();
            strata::kernels::native_expert_grouped(
                L_raw, d_gr_pad, d_gs_pad, d_ng_grp, d_edst, d_etok, n_ent, n_ent,
                d_xq, d_scr_a.ptr(), reinterpret_cast<float*>(d_out_raw.ptr()), nullptr, 0);
            CK(cudaDeviceSynchronize());
            std::vector<float> ref_raw(static_cast<size_t>(n_ent) * kEmbd);
            CK(cudaMemcpy(ref_raw.data(), d_out_raw.ptr(), out_b, cudaMemcpyDeviceToHost));

            MarlinLayerSpec sp{};
            sp.on = true; sp.gu_type = gu_t; sp.d_type = d_t; sp.n_embd = kEmbd; sp.n_ff = kFF;
            marlin_set_layers_agx({sp});

            // 7A-1. Marlin 2-launch Unified Weight-Once (direct_max=256, splitk2=0 and splitk2=1)
            for (int sk2 = 0; sk2 <= 1; ++sk2) {
                clear_decode_cell3_envs();
                set_env_portable("STRATA_MARLIN_REPACK", "1");
                set_env_portable("STRATA_MARLIN_DIRECT_MAX_ENTRIES", "256");
                set_env_portable("STRATA_MARLIN_M1_SPLITK2", sk2 ? "1" : "0");
                reset_env_for_tests();
                reset_moe_kqp_marlin_env_for_tests();

                CK(cudaMemset(d_out_a.ptr(), 0, out_b));
                CK(cudaMemset(d_out_b.ptr(), 0, out_b));
                strata::kernels::native_expert_grouped(
                    L_marlin, d_gm_pad, d_gs_pad, d_ng_grp, d_edst, d_etok, n_ent, n_ent,
                    d_xq, d_scr_a.ptr(), reinterpret_cast<float*>(d_out_a.ptr()), nullptr, 0);
                strata::kernels::native_expert_grouped(
                    L_marlin, d_gm_r1, d_gs_r1, d_ng_r1, d_edst, d_etok, n_ent, n_ent,
                    d_xq, d_scr_b.ptr(), reinterpret_cast<float*>(d_out_b.ptr()), nullptr, 0);
                CK(cudaDeviceSynchronize());

                std::vector<float> got_wo(static_cast<size_t>(n_ent) * kEmbd);
                std::vector<float> got_r1(static_cast<size_t>(n_ent) * kEmbd);
                CK(cudaMemcpy(got_wo.data(), d_out_a.ptr(), out_b, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(got_r1.data(), d_out_b.ptr(), out_b, cudaMemcpyDeviceToHost));

                const bool bit_exact = (std::memcmp(got_wo.data(), got_r1.data(), out_b) == 0);
                const Metrics m_r1 = compare_outputs(got_wo.data(), got_r1.data(), n_ent, kEmbd);
                const Metrics m_raw = compare_outputs(got_wo.data(), ref_raw.data(), n_ent, kEmbd);

                // CUDA Graph capture + replay verification on IQ4_XS/Q4_K sk2=1
                bool graph_ok = true;
                if (pi == 1 && sk2 == 1) {
                    cudaStream_t gs_cap = nullptr;
                    CK(cudaStreamCreateWithFlags(&gs_cap, cudaStreamNonBlocking));
                    cudaGraph_t graph = nullptr;
                    cudaGraphExec_t exec = nullptr;
                    CK(cudaMemsetAsync(d_out_a.ptr(), 0, out_b, gs_cap));
                    CK(cudaStreamSynchronize(gs_cap));
                    CK(cudaStreamBeginCapture(gs_cap, cudaStreamCaptureModeGlobal));
                    strata::kernels::native_expert_grouped(
                        L_marlin, d_gm_pad, d_gs_pad, d_ng_grp, d_edst, d_etok, n_ent, n_ent,
                        d_xq, d_scr_a.ptr(), reinterpret_cast<float*>(d_out_a.ptr()), gs_cap, 0);
                    CK(cudaStreamEndCapture(gs_cap, &graph));
                    CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
                    CK(cudaGraphLaunch(exec, gs_cap));
                    CK(cudaStreamSynchronize(gs_cap));
                    std::vector<float> got_g(static_cast<size_t>(n_ent) * kEmbd);
                    CK(cudaMemcpy(got_g.data(), d_out_a.ptr(), out_b, cudaMemcpyDeviceToHost));
                    graph_ok = (std::memcmp(got_g.data(), got_wo.data(), out_b) == 0);
                    CK(cudaGraphExecDestroy(exec));
                    CK(cudaGraphDestroy(graph));
                    CK(cudaStreamDestroy(gs_cap));
                }

                const bool pass = bit_exact && m_r1.nonfinite == 0 && m_r1.max_ulp == 0u &&
                                  m_raw.nonfinite == 0 && m_raw.rel_rmse <= 5e-4 && m_raw.cos_sim > 0.99999 &&
                                  m_raw.kl_sym <= 1e-4 && graph_ok &&
                                  d_scr_a.check_canaries() && d_out_a.check_canaries() &&
                                  d_scr_b.check_canaries() && d_out_b.check_canaries();
                std::printf("[7A Marlin WO 0-ULP %-6s/%-6s sk2=%d cnt=1..13] memcmp=%d max_ulp=%u vs_raw=%.2e kl=%.2e graph=%d -> %s\n",
                            type_name(gu_t), type_name(d_t), sk2, bit_exact ? 1 : 0, m_r1.max_ulp,
                            m_raw.rel_rmse, m_raw.kl_sym, (pi == 1 && sk2 == 1) ? (graph_ok ? 1 : 0) : -1,
                            pass ? "PASS" : "FAIL");
                all_ok = all_ok && pass;
            }

            // 7A-2. Marlin 5-launch Bucketized (direct_max=48, swapab_min_cnt=3, splitk2=1) on n_ent=52 > 48
            {
                clear_decode_cell3_envs();
                set_env_portable("STRATA_MARLIN_REPACK", "1");
                set_env_portable("STRATA_MARLIN_DIRECT_MAX_ENTRIES", "48");
                set_env_portable("STRATA_MARLIN_SWAPAB_MIN_CNT", "3");
                set_env_portable("STRATA_MARLIN_M1_SPLITK2", "1");
                reset_env_for_tests();
                reset_moe_kqp_marlin_env_for_tests();

                CK(cudaMemset(d_out_a.ptr(), 0, out_b));
                strata::kernels::native_expert_grouped(
                    L_marlin, d_gm_pad, d_gs_pad, d_ng_grp, d_edst, d_etok, n_ent, n_ent,
                    d_xq, d_scr_a.ptr(), reinterpret_cast<float*>(d_out_a.ptr()), nullptr, 0);
                CK(cudaDeviceSynchronize());
                std::vector<float> got_5l(static_cast<size_t>(n_ent) * kEmbd);
                CK(cudaMemcpy(got_5l.data(), d_out_a.ptr(), out_b, cudaMemcpyDeviceToHost));
                const Metrics m_5l = compare_outputs(got_5l.data(), ref_raw.data(), n_ent, kEmbd);
                const bool pass = m_5l.nonfinite == 0 && m_5l.rel_rmse <= 5e-4 && m_5l.cos_sim > 0.99999 &&
                                  m_5l.kl_sym <= 1e-4 && d_scr_a.check_canaries() && d_out_a.check_canaries();
                std::printf("[7A Marlin 5-lnch    %-6s/%-6s swp>=3 sk2=1  ] vs_raw=%.2e cos=%.7f kl=%.2e -> %s\n",
                            type_name(gu_t), type_name(d_t), m_5l.rel_rmse, m_5l.cos_sim, m_5l.kl_sym,
                            pass ? "PASS" : "FAIL");
                all_ok = all_ok && pass;
            }

            // 7A-3. Short-MMA Cold-EF Weight-Once 0-ULP (memcmp==0, max_ulp==0) vs Flattened R=1 on cnt in {1,2,3,4,5,7}
            {
                clear_decode_cell3_envs();
                set_env_portable("STRATA_DEC_SHORT_BATCH_MMA", "1");
                set_env_portable("STRATA_DEC_SHORT_BATCH_MMA_MIN", "8");
                set_env_portable("STRATA_DEC_SHORT_BATCH_MMA_MIN_ENTRIES", "0");
                set_env_portable("STRATA_DEC_COLD_EF_GEMV", "1");
                reset_env_for_tests();

                const size_t scr_cef_b = strata::kernels::native_expert_scratch_bytes(n_ent_cef, kFF);
                const size_t out_cef_b = static_cast<size_t>(n_ent_cef) * kEmbd * sizeof(float);
                CanaryBuf d_sc1, d_oc1, d_sc2, d_oc2, d_ocr;
                d_sc1.alloc(scr_cef_b); d_oc1.alloc(out_cef_b);
                d_sc2.alloc(scr_cef_b); d_oc2.alloc(out_cef_b);
                d_ocr.alloc(out_cef_b);

                const int32_t *d_cc1 = nullptr, *d_ci1 = nullptr, *d_cc2 = nullptr, *d_ci2 = nullptr;
                MoeDecodeShortMmaArgs ma{};
                ma.gu_type = gu_t; ma.d_type = d_t; ma.n_embd = kEmbd; ma.n_ff = kFF;
                ma.gu_row_bytes = L_raw.gu_row; ma.d_row_bytes = L_raw.d_row;
                ma.up_off = L_raw.up_off; ma.down_off = L_raw.down_off; ma.blob_bytes = L_raw.bytes;
                ma.grp_ptr = d_gr_pad; ma.grp_start = d_gs_cef; ma.n_groups = d_ng_cef;
                ma.ent_dst = d_edst_cef; ma.ent_tok = d_etok_cef;
                ma.cap_groups = n_ent_cef; ma.cap_entries = n_ent_cef;
                ma.x_q8_1 = d_xq; ma.scratch = d_sc1.ptr(); ma.out = reinterpret_cast<float*>(d_oc1.ptr());
                ma.hot_cold_ok = true; ma.min_cnt = 8;
                ma.cold_count_out = &d_cc1; ma.cold_idx_out = &d_ci1;

                MoeDecodeShortMmaArgs ma_r1 = ma;
                ma_r1.grp_ptr = d_gr_r1; ma_r1.grp_start = d_gs_cef_r1; ma_r1.n_groups = d_ng_cef_r1;
                ma_r1.scratch = d_sc2.ptr(); ma_r1.out = reinterpret_cast<float*>(d_oc2.ptr());
                ma_r1.cold_count_out = &d_cc2; ma_r1.cold_idx_out = &d_ci2;

                const int rc_wo = try_moe_decode_short_mma_agx(ma);
                const int rc_r1 = try_moe_decode_short_mma_agx(ma_r1);

                clear_decode_cell3_envs();
                strata::kernels::native_expert_grouped(
                    L_raw, d_gr_pad, d_gs_cef, d_ng_cef, d_edst_cef, d_etok_cef, n_ent_cef, n_ent_cef,
                    d_xq, d_sc1.ptr(), reinterpret_cast<float*>(d_ocr.ptr()), nullptr, 0);
                CK(cudaDeviceSynchronize());

                std::vector<float> got_cef(static_cast<size_t>(n_ent_cef) * kEmbd);
                std::vector<float> got_cef_r1(static_cast<size_t>(n_ent_cef) * kEmbd);
                std::vector<float> ref_cef_raw(static_cast<size_t>(n_ent_cef) * kEmbd);
                CK(cudaMemcpy(got_cef.data(),     d_oc1.ptr(), out_cef_b, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(got_cef_r1.data(),  d_oc2.ptr(), out_cef_b, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(ref_cef_raw.data(), d_ocr.ptr(), out_cef_b, cudaMemcpyDeviceToHost));

                const bool bit_exact = (std::memcmp(got_cef.data(), got_cef_r1.data(), out_cef_b) == 0);
                const Metrics m_r1 = compare_outputs(got_cef.data(), got_cef_r1.data(), n_ent_cef, kEmbd);
                const Metrics m_raw = compare_outputs(got_cef.data(), ref_cef_raw.data(), n_ent_cef, kEmbd);
                const bool pass = (rc_wo == 1) && (rc_r1 == 1) && bit_exact &&
                                  m_r1.nonfinite == 0 && m_r1.max_ulp == 0u &&
                                  m_raw.nonfinite == 0 && m_raw.rel_rmse <= 5e-4 && m_raw.cos_sim > 0.99999 &&
                                  m_raw.kl_sym <= 1e-4 &&
                                  d_sc1.check_canaries() && d_oc1.check_canaries() &&
                                  d_sc2.check_canaries() && d_oc2.check_canaries();
                std::printf("[7A Cold-EF WO 0-ULP %-6s/%-6s cnt=1..7  ] rc=%d/%d memcmp=%d max_ulp=%u vs_raw=%.2e -> %s\n",
                            type_name(gu_t), type_name(d_t), rc_wo, rc_r1, bit_exact ? 1 : 0, m_r1.max_ulp,
                            m_raw.rel_rmse, pass ? "PASS" : "FAIL");
                all_ok = all_ok && pass;
            }

            marlin_clear_runtime_for_tests_agx();
            CK(cudaFree(d_raw)); CK(cudaFree(d_ms));
            CK(cudaFree(d_gr_pad)); CK(cudaFree(d_gm_pad)); CK(cudaFree(d_gr_r1)); CK(cudaFree(d_gm_r1));
        }

        CK(cudaFree(d_xf)); CK(cudaFree(d_xq));
        CK(cudaFree(d_gs_pad)); CK(cudaFree(d_gs_r1)); CK(cudaFree(d_ng_grp)); CK(cudaFree(d_ng_r1));
        CK(cudaFree(d_edst)); CK(cudaFree(d_etok));
        CK(cudaFree(d_gs_cef)); CK(cudaFree(d_gs_cef_r1)); CK(cudaFree(d_ng_cef)); CK(cudaFree(d_ng_cef_r1));
        CK(cudaFree(d_edst_cef)); CK(cudaFree(d_etok_cef));
    }

    // ---- 7B. Q4_K Subnormal + Large Opposite-Sign Cancellation Parity + ds.y=+9999 Poison Proof ----
    // Catches any Q4_K kernel that mistakenly uses block_q8_1::ds.y (fp16(sum(x))) instead of d8*sum(q_i8):
    // placing +80.0f / -79.5f cancelling pairs in every 32-elem block forces huge ds.y vs d8*sum(q_i8) divergence,
    // and poisoning ds.y = +9999.0f proves literal memcmp==0 (zero reads of ds.y) in both Hot IMMA and Cold-EF.
    {
        const std::pair<int, int> q4k_pairs[2] = {
            {T_Q4_K,   T_Q4_K},
            {T_IQ4_XS, T_Q4_K},
        };
        const std::vector<int> cnts = {1, 2, 3, 4, 5, 7, 8, 9, 13};
        const int n_exp = static_cast<int>(cnts.size());
        std::vector<int32_t> h_gs(n_exp + 1, 0);
        for (int e = 0; e < n_exp; ++e) h_gs[e + 1] = h_gs[e] + cnts[e];
        const int n_ent = h_gs[n_exp];  // 52
        const int n_exp_cef = 6;
        const int n_ent_cef = h_gs[n_exp_cef];  // 22
        const int T = 13;

        // Adversarial large-cancellation activations quantized via real GPU quantize_q8_1_rows
        std::vector<float> h_xf(static_cast<size_t>(T) * kEmbd, 0.0f);
        for (int tok = 0; tok < T; ++tok) {
            for (int blk = 0; blk < kEmbd / 32; ++blk) {
                float* row = h_xf.data() + static_cast<size_t>(tok) * kEmbd + blk * 32;
                const float big = ((tok + blk) & 1) ? 80.0f : 64.0f;
                row[0] = big;
                row[1] = -big + 0.5f;  // large opposite-sign cancellation inside one 32-elem Q8_1 block.
                for (int j = 2; j < 32; ++j) {
                    const float r = nd(rng);
                    row[j] = (r > 0.0f ? 0.35f * r : -0.12f * r) + 0.25f;
                }
            }
        }
        float* d_xf = nullptr;
        void* d_xq = nullptr;
        CK(cudaMalloc(&d_xf, h_xf.size() * sizeof(float)));
        CK(cudaMemcpy(d_xf, h_xf.data(), h_xf.size() * sizeof(float), cudaMemcpyHostToDevice));
        const size_t n_q8_blk = static_cast<size_t>(T) * (kEmbd / 32);
        CK(cudaMalloc(&d_xq, n_q8_blk * 36u));
        strata::kernels::quantize_q8_1_rows(d_xf, T, kEmbd, d_xq, nullptr);
        CK(cudaDeviceSynchronize());

        // Save clean Q8_1 blocks and prepare ds.y = +9999.0f poisoned copy
        std::vector<HostQ81Block36> h_xq_clean(n_q8_blk), h_xq_poison(n_q8_blk);
        CK(cudaMemcpy(h_xq_clean.data(), d_xq, n_q8_blk * sizeof(HostQ81Block36), cudaMemcpyDeviceToHost));
        h_xq_poison = h_xq_clean;
        const uint16_t poison_s = f32_to_fp16_bits(9999.0f);
        for (auto& blk : h_xq_poison) blk.s_bits = poison_s;
        void* d_xq_poison = nullptr;
        CK(cudaMalloc(&d_xq_poison, n_q8_blk * 36u));
        CK(cudaMemcpy(d_xq_poison, h_xq_poison.data(), n_q8_blk * sizeof(HostQ81Block36), cudaMemcpyHostToDevice));

        std::vector<int32_t> h_edst(n_ent), h_etok(n_ent);
        for (int i = 0; i < n_ent; ++i) {
            h_edst[i] = n_ent - 1 - i;
            h_etok[i] = (i * 3 + 1) % T;
        }
        std::vector<int32_t> h_edst_cef(n_ent_cef), h_etok_cef(n_ent_cef);
        for (int i = 0; i < n_ent_cef; ++i) {
            h_edst_cef[i] = n_ent_cef - 1 - i;
            h_etok_cef[i] = (i * 3 + 1) % T;
        }

        int32_t *d_gs = nullptr, *d_ng = nullptr, *d_edst = nullptr, *d_etok = nullptr;
        int32_t *d_ng_cef = nullptr, *d_edst_cef = nullptr, *d_etok_cef = nullptr;
        CK(cudaMalloc(&d_gs, h_gs.size() * 4));
        CK(cudaMalloc(&d_ng, 4)); CK(cudaMalloc(&d_edst, n_ent * 4)); CK(cudaMalloc(&d_etok, n_ent * 4));
        CK(cudaMalloc(&d_ng_cef, 4)); CK(cudaMalloc(&d_edst_cef, n_ent_cef * 4)); CK(cudaMalloc(&d_etok_cef, n_ent_cef * 4));
        CK(cudaMemcpy(d_gs, h_gs.data(), h_gs.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_ng, &n_exp, 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_edst, h_edst.data(), n_ent * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_etok, h_etok.data(), n_ent * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_ng_cef, &n_exp_cef, 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_edst_cef, h_edst_cef.data(), n_ent_cef * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_etok_cef, h_etok_cef.data(), n_ent_cef * 4, cudaMemcpyHostToDevice));

        for (int pi = 0; pi < 2; ++pi) {
            const int gu_t = q4k_pairs[pi].first;
            const int d_t  = q4k_pairs[pi].second;
            strata::kernels::NativeExpertLayout L_raw = strata::kernels::native_expert_layout(gu_t, d_t, kEmbd, kFF);

            std::vector<uint8_t> h_raw(static_cast<size_t>(n_exp) * L_raw.bytes, 0u);
            for (int e = 0; e < n_exp; ++e) {
                uint8_t* eb = h_raw.data() + static_cast<size_t>(e) * L_raw.bytes;
                auto wg = make_realistic_subnormal_blocks(gu_t, kFF * (kEmbd / 256), 44000u + static_cast<uint32_t>(pi * 71 + e * 3));
                auto wu = make_realistic_subnormal_blocks(gu_t, kFF * (kEmbd / 256), 45000u + static_cast<uint32_t>(pi * 71 + e * 3));
                auto wd = make_realistic_subnormal_blocks(d_t,  kEmbd * (kFF / 256), 46000u + static_cast<uint32_t>(pi * 71 + e * 3));
                std::memcpy(eb, wg.data(), wg.size());
                std::memcpy(eb + L_raw.up_off, wu.data(), wu.size());
                std::memcpy(eb + L_raw.down_off, wd.data(), wd.size());
            }
            uint8_t* d_raw = nullptr;
            CK(cudaMalloc(&d_raw, h_raw.size()));
            CK(cudaMemcpy(d_raw, h_raw.data(), h_raw.size(), cudaMemcpyHostToDevice));
            std::vector<unsigned long long> h_gr(n_exp);
            for (int e = 0; e < n_exp; ++e) {
                h_gr[e] = reinterpret_cast<unsigned long long>(d_raw + static_cast<size_t>(e) * L_raw.bytes);
            }
            unsigned long long* d_gr = nullptr;
            CK(cudaMalloc(&d_gr, h_gr.size() * 8));
            CK(cudaMemcpy(d_gr, h_gr.data(), h_gr.size() * 8, cudaMemcpyHostToDevice));

            const size_t scr_b = strata::kernels::native_expert_scratch_bytes(n_ent, kFF);
            const size_t out_b = static_cast<size_t>(n_ent) * kEmbd * sizeof(float);
            const size_t scr_cef_b = strata::kernels::native_expert_scratch_bytes(n_ent_cef, kFF);
            const size_t out_cef_b = static_cast<size_t>(n_ent_cef) * kEmbd * sizeof(float);

            CanaryBuf d_scr, d_out, d_out_p, d_out_ref;
            d_scr.alloc(scr_b); d_out.alloc(out_b); d_out_p.alloc(out_b); d_out_ref.alloc(out_b);

            // Upstream reference on full 52 entries AND on 22 Cold-EF entries
            clear_decode_cell3_envs();
            strata::kernels::native_expert_grouped(
                L_raw, d_gr, d_gs, d_ng, d_edst, d_etok, n_exp, n_ent,
                d_xq, d_scr.ptr(), reinterpret_cast<float*>(d_out_ref.ptr()), nullptr, 0);
            CK(cudaDeviceSynchronize());
            std::vector<float> ref_full(static_cast<size_t>(n_ent) * kEmbd);
            CK(cudaMemcpy(ref_full.data(), d_out_ref.ptr(), out_b, cudaMemcpyDeviceToHost));

            CanaryBuf d_scr_cef, d_out_cef, d_out_cef_p, d_out_cef_ref;
            d_scr_cef.alloc(scr_cef_b); d_out_cef.alloc(out_cef_b);
            d_out_cef_p.alloc(out_cef_b); d_out_cef_ref.alloc(out_cef_b);
            strata::kernels::native_expert_grouped(
                L_raw, d_gr, d_gs, d_ng_cef, d_edst_cef, d_etok_cef, n_exp_cef, n_ent_cef,
                d_xq, d_scr_cef.ptr(), reinterpret_cast<float*>(d_out_cef_ref.ptr()), nullptr, 0);
            CK(cudaDeviceSynchronize());
            std::vector<float> ref_cef(static_cast<size_t>(n_ent_cef) * kEmbd);
            CK(cudaMemcpy(ref_cef.data(), d_out_cef_ref.ptr(), out_cef_b, cudaMemcpyDeviceToHost));

            // Sub-case 1: Short-MMA Hot All-TC (min_cnt=1, cold_ef=0) + ds.y=+9999 poison check
            // Sub-case 2: Short-MMA Hybrid (min_cnt=4, cold_ef=1) + ds.y=+9999 poison check
            for (int mode = 0; mode < 2; ++mode) {
                const int mc = (mode == 0) ? 1 : 4;
                const bool cef = (mode == 1);
                clear_decode_cell3_envs();
                set_env_portable("STRATA_DEC_SHORT_BATCH_MMA", "1");
                set_env_portable("STRATA_DEC_SHORT_BATCH_MMA_MIN", mc == 1 ? "1" : "4");
                set_env_portable("STRATA_DEC_SHORT_BATCH_MMA_MIN_ENTRIES", "0");
                set_env_portable("STRATA_DEC_COLD_EF_GEMV", cef ? "1" : "0");
                reset_env_for_tests();

                const int32_t *d_cc = nullptr, *d_ci = nullptr;
                MoeDecodeShortMmaArgs ma{};
                ma.gu_type = gu_t; ma.d_type = d_t; ma.n_embd = kEmbd; ma.n_ff = kFF;
                ma.gu_row_bytes = L_raw.gu_row; ma.d_row_bytes = L_raw.d_row;
                ma.up_off = L_raw.up_off; ma.down_off = L_raw.down_off; ma.blob_bytes = L_raw.bytes;
                ma.grp_ptr = d_gr; ma.grp_start = d_gs; ma.n_groups = d_ng;
                ma.ent_dst = d_edst; ma.ent_tok = d_etok;
                ma.cap_groups = n_exp; ma.cap_entries = n_ent;
                ma.x_q8_1 = d_xq; ma.scratch = d_scr.ptr(); ma.out = reinterpret_cast<float*>(d_out.ptr());
                ma.hot_cold_ok = true; ma.min_cnt = mc;
                ma.cold_count_out = &d_cc; ma.cold_idx_out = &d_ci;

                CK(cudaMemset(d_out.ptr(), 0, out_b));
                const int rc0 = try_moe_decode_short_mma_agx(ma);
                CK(cudaDeviceSynchronize());
                std::vector<float> got(static_cast<size_t>(n_ent) * kEmbd);
                CK(cudaMemcpy(got.data(), d_out.ptr(), out_b, cudaMemcpyDeviceToHost));
                const Metrics pm = compare_outputs(got.data(), ref_full.data(), n_ent, kEmbd);

                bool poison_exact = true;
                if (gu_t == T_Q4_K && d_t == T_Q4_K) {
                    ma.x_q8_1 = d_xq_poison;
                    ma.out = reinterpret_cast<float*>(d_out_p.ptr());
                    CK(cudaMemset(d_out_p.ptr(), 0, out_b));
                    const int rc_p = try_moe_decode_short_mma_agx(ma);
                    CK(cudaDeviceSynchronize());
                    std::vector<float> got_p(static_cast<size_t>(n_ent) * kEmbd);
                    CK(cudaMemcpy(got_p.data(), d_out_p.ptr(), out_b, cudaMemcpyDeviceToHost));
                    poison_exact = (rc_p == 1) && (std::memcmp(got_p.data(), got.data(), out_b) == 0);
                }

                const bool pass = (rc0 == 1) && poison_exact &&
                                  d_scr.check_canaries() && d_out.check_canaries() && d_out_p.check_canaries() &&
                                  pm.nonfinite == 0 && pm.rel_rmse <= 5e-4 && pm.cos_sim > 0.99999 && pm.kl_sym <= 1e-4;
                std::printf("[7B Q4K-Cancel %-12s %-6s/%-6s] vs_raw=%.2e cos=%.7f kl=%.2e dsy_poison=%d -> %s\n",
                            mode == 0 ? "Short-AllTC" : "Short-HybM4", type_name(gu_t), type_name(d_t),
                            pm.rel_rmse, pm.cos_sim, pm.kl_sym, poison_exact ? 1 : 0, pass ? "PASS" : "FAIL");
                all_ok = all_ok && pass;
            }

            // Sub-case 3: Short-MMA Cold-EF Only (min_cnt=8, cold_ef=1, cnt=1..7) + ds.y=+9999 poison check
            {
                clear_decode_cell3_envs();
                set_env_portable("STRATA_DEC_SHORT_BATCH_MMA", "1");
                set_env_portable("STRATA_DEC_SHORT_BATCH_MMA_MIN", "8");
                set_env_portable("STRATA_DEC_SHORT_BATCH_MMA_MIN_ENTRIES", "0");
                set_env_portable("STRATA_DEC_COLD_EF_GEMV", "1");
                reset_env_for_tests();

                const int32_t *d_cc = nullptr, *d_ci = nullptr;
                MoeDecodeShortMmaArgs ma{};
                ma.gu_type = gu_t; ma.d_type = d_t; ma.n_embd = kEmbd; ma.n_ff = kFF;
                ma.gu_row_bytes = L_raw.gu_row; ma.d_row_bytes = L_raw.d_row;
                ma.up_off = L_raw.up_off; ma.down_off = L_raw.down_off; ma.blob_bytes = L_raw.bytes;
                ma.grp_ptr = d_gr; ma.grp_start = d_gs; ma.n_groups = d_ng_cef;
                ma.ent_dst = d_edst_cef; ma.ent_tok = d_etok_cef;
                ma.cap_groups = n_exp_cef; ma.cap_entries = n_ent_cef;
                ma.x_q8_1 = d_xq; ma.scratch = d_scr_cef.ptr(); ma.out = reinterpret_cast<float*>(d_out_cef.ptr());
                ma.hot_cold_ok = true; ma.min_cnt = 8;
                ma.cold_count_out = &d_cc; ma.cold_idx_out = &d_ci;

                CK(cudaMemset(d_out_cef.ptr(), 0, out_cef_b));
                const int rc0 = try_moe_decode_short_mma_agx(ma);
                CK(cudaDeviceSynchronize());
                std::vector<float> got(static_cast<size_t>(n_ent_cef) * kEmbd);
                CK(cudaMemcpy(got.data(), d_out_cef.ptr(), out_cef_b, cudaMemcpyDeviceToHost));
                const Metrics pm = compare_outputs(got.data(), ref_cef.data(), n_ent_cef, kEmbd);

                bool poison_exact = true;
                if (gu_t == T_Q4_K && d_t == T_Q4_K) {
                    ma.x_q8_1 = d_xq_poison;
                    ma.out = reinterpret_cast<float*>(d_out_cef_p.ptr());
                    CK(cudaMemset(d_out_cef_p.ptr(), 0, out_cef_b));
                    const int rc_p = try_moe_decode_short_mma_agx(ma);
                    CK(cudaDeviceSynchronize());
                    std::vector<float> got_p(static_cast<size_t>(n_ent_cef) * kEmbd);
                    CK(cudaMemcpy(got_p.data(), d_out_cef_p.ptr(), out_cef_b, cudaMemcpyDeviceToHost));
                    poison_exact = (rc_p == 1) && (std::memcmp(got_p.data(), got.data(), out_cef_b) == 0);
                }

                const bool pass = (rc0 == 1) && poison_exact &&
                                  d_scr_cef.check_canaries() && d_out_cef.check_canaries() && d_out_cef_p.check_canaries() &&
                                  pm.nonfinite == 0 && pm.rel_rmse <= 5e-4 && pm.cos_sim > 0.99999 && pm.kl_sym <= 1e-4;
                std::printf("[7B Q4K-Cancel %-12s %-6s/%-6s] vs_raw=%.2e cos=%.7f kl=%.2e dsy_poison=%d -> %s\n",
                            "Cold-EF-M8", type_name(gu_t), type_name(d_t),
                            pm.rel_rmse, pm.cos_sim, pm.kl_sym, poison_exact ? 1 : 0, pass ? "PASS" : "FAIL");
                all_ok = all_ok && pass;
            }

            CK(cudaFree(d_raw)); CK(cudaFree(d_gr));
        }

        CK(cudaFree(d_xf)); CK(cudaFree(d_xq)); CK(cudaFree(d_xq_poison));
        CK(cudaFree(d_gs)); CK(cudaFree(d_ng)); CK(cudaFree(d_edst)); CK(cudaFree(d_etok));
        CK(cudaFree(d_ng_cef)); CK(cudaFree(d_edst_cef)); CK(cudaFree(d_etok_cef));
    }

    clear_decode_cell3_envs();
    return all_ok;
}

// =================================================================================================
// 8. Cold-L2 Head-to-Head 6-Path Decode MoE Benchmark (`--bench-decode-cell3`)
//    Realistic Zipfian routing (256 experts, Top-8, alpha=1.13) on T=12 (~51 exp), T=18 (~67 exp),
//    T=24 (~81 exp) for (IQ4_XS/IQ4_XS) and (IQ4_XS/Q4_K), identical inputs & sanity-checked outputs.
// =================================================================================================
struct ZipfRoutingPlan {
    int T = 0;
    int n_ent = 0;
    int n_active = 0;
    int cnt_1 = 0;
    int cnt_23 = 0;
    int cnt_4p = 0;
    int max_cnt = 0;
    std::vector<int32_t> grp_start;  // size = n_ent + 1 (padded to cap_groups + 1)
    std::vector<int32_t> grp_exp;    // size = n_active (original expert IDs)
    std::vector<int32_t> ent_tok;    // size = n_ent
    std::vector<int32_t> ent_dst;    // size = n_ent
};

ZipfRoutingPlan build_zipf_routing_plan(int T) {
    // Deterministic splitmix64 Efraimidis-Spirakis Top-8 without replacement (alpha=1.13, 256 experts).
    constexpr int kNumExp = 256;
    constexpr int kTopK = 8;
    constexpr double kAlpha = 1.13;
    std::vector<double> weights(kNumExp, 0.0);
    for (int e = 0; e < kNumExp; ++e) {
        weights[e] = 1.0 / std::pow(static_cast<double>(e + 1), kAlpha);
    }

    auto sm64_next = [](uint64_t& st) -> uint64_t {
        st += 0x9E3779B97F4A7C15ULL;
        uint64_t z = st;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    };

    uint64_t st = 0x20264ED4ULL;
    std::vector<std::vector<int>> exp_toks(kNumExp);
    for (int tok = 0; tok < T; ++tok) {
        std::vector<std::pair<double, int>> keys(kNumExp);
        for (int e = 0; e < kNumExp; ++e) {
            const uint64_t r = sm64_next(st);
            const double u = (static_cast<double>(r >> 11) + 0.5) * (1.0 / 9007199254740992.0);
            keys[e] = {std::pow(u, 1.0 / weights[e]), e};
        }
        std::partial_sort(keys.begin(), keys.begin() + kTopK, keys.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        for (int k = 0; k < kTopK; ++k) {
            exp_toks[keys[k].second].push_back(tok);
        }
    }

    ZipfRoutingPlan plan{};
    plan.T = T;
    plan.n_ent = T * kTopK;
    plan.grp_start.assign(static_cast<size_t>(plan.n_ent + 1), plan.n_ent);
    plan.ent_tok.resize(static_cast<size_t>(plan.n_ent));
    plan.ent_dst.resize(static_cast<size_t>(plan.n_ent));

    int cur = 0;
    int g = 0;
    for (int e = 0; e < kNumExp; ++e) {
        if (exp_toks[e].empty()) continue;
        const int c = static_cast<int>(exp_toks[e].size());
        plan.grp_start[g] = cur;
        plan.grp_exp.push_back(e);
        if (c == 1) ++plan.cnt_1;
        else if (c <= 3) ++plan.cnt_23;
        else ++plan.cnt_4p;
        if (c > plan.max_cnt) plan.max_cnt = c;
        for (int tok : exp_toks[e]) {
            plan.ent_tok[cur] = tok;
            plan.ent_dst[cur] = plan.n_ent - 1 - cur;  // realistic non-identity scatter
            ++cur;
        }
        ++g;
    }
    plan.n_active = g;
    for (int i = g; i <= plan.n_ent; ++i) plan.grp_start[i] = cur;
    return plan;
}

void run_decode_cell3_benchmarks() {
    // CRITICAL: set STRATA_EXP_MODE=8 BEFORE the very first native_expert_grouped() call in this process,
    // and keep native_expert_set_mode(-1, 0) so g_exp_mode < 0 allows Short-MMA & W64_TC dispatch.
    set_env_portable("STRATA_EXP_MODE", "8");
    strata::kernels::native_expert_set_mode(-1, 0);
    clear_decode_cell3_envs();

    int dev_c3 = 0;
    (void) cudaGetDevice(&dev_c3);
    int mem_khz_c3 = 0, bus_bits_c3 = 0;
    (void) cudaDeviceGetAttribute(&mem_khz_c3, cudaDevAttrMemoryClockRate, dev_c3);
    (void) cudaDeviceGetAttribute(&bus_bits_c3, cudaDevAttrMemoryBusWidth, dev_c3);
    const double kDramP2GBs = (mem_khz_c3 > 0 && bus_bits_c3 > 0)
        ? (static_cast<double>(mem_khz_c3) * static_cast<double>(bus_bits_c3) * 2.5e-7) : 1.0;
    constexpr size_t kFlushBytes = 96u * 1024u * 1024u;
    uint32_t* d_flush = nullptr;
    CK(cudaMalloc(&d_flush, kFlushBytes));
    CK(cudaMemset(d_flush, 0, kFlushBytes));
    auto flush_l2 = [&]() {
        flush_l2_kernel<<<1024, 256>>>(d_flush, kFlushBytes / 4u);
    };

    cudaEvent_t ev0, ev1;
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));

    const std::pair<int, int> pairs[2] = {
        {T_IQ4_XS, T_IQ4_XS},
        {T_IQ4_XS, T_Q4_K},
    };
    const int Ts[3] = {12, 18, 24};

    std::mt19937 rng(884422u);
    std::normal_distribution<float> nd(0.25f, 0.55f);

    std::printf("\n=== [DECODE CELL3 6-PATH HEAD-TO-HEAD BENCHMARK (Cold-L2, STRATA_EXP_MODE=8, vs %.0f GB/s P2)] ===\n",
                kDramP2GBs);

    for (const auto& pr : pairs) {
        const int gu_t = pr.first;
        const int d_t  = pr.second;

        strata::kernels::NativeExpertLayout L_raw = strata::kernels::native_expert_layout(gu_t, d_t, kEmbd, kFF);
        strata::kernels::NativeExpertLayout L_marlin = L_raw;
        L_marlin.marlin = true;

        const size_t m_up_off = marlin_v2_payload_bytes(gu_t, kFF, kEmbd);
        const size_t m_dn_off = 2u * m_up_off;
        const size_t m_es = m_dn_off + marlin_v2_payload_bytes(d_t, kEmbd, kFF);

        // Pre-build max active expert pool once per quant pair (max T=24 -> ~81 distinct experts, ~295 MiB total).
        const ZipfRoutingPlan plan_max = build_zipf_routing_plan(24);
        const int n_pool = plan_max.n_active;
        std::vector<int> exp_to_slot(256, -1);
        for (int i = 0; i < n_pool; ++i) exp_to_slot[plan_max.grp_exp[i]] = i;

        std::vector<uint8_t> h_raw(static_cast<size_t>(n_pool) * L_raw.bytes, 0u);
        for (int s = 0; s < n_pool; ++s) {
            uint8_t* eb = h_raw.data() + static_cast<size_t>(s) * L_raw.bytes;
            auto wg = make_realistic_subnormal_blocks(gu_t, kFF * (kEmbd / 256), 51000u + static_cast<uint32_t>(gu_t * 31 + d_t * 17 + s * 3));
            auto wu = make_realistic_subnormal_blocks(gu_t, kFF * (kEmbd / 256), 52000u + static_cast<uint32_t>(gu_t * 31 + d_t * 17 + s * 3));
            auto wd = make_realistic_subnormal_blocks(d_t,  kEmbd * (kFF / 256), 53000u + static_cast<uint32_t>(gu_t * 31 + d_t * 17 + s * 3));
            std::memcpy(eb, wg.data(), wg.size());
            std::memcpy(eb + L_raw.up_off, wu.data(), wu.size());
            std::memcpy(eb + L_raw.down_off, wd.data(), wd.size());
        }

        uint8_t *d_raw = nullptr, *d_ms = nullptr;
        CK(cudaMalloc(&d_raw, h_raw.size()));
        CK(cudaMemcpy(d_raw, h_raw.data(), h_raw.size(), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_ms, static_cast<size_t>(n_pool) * m_es));
        for (int s = 0; s < n_pool; ++s) {
            const uint8_t* se = d_raw + static_cast<size_t>(s) * L_raw.bytes;
            uint8_t* de = d_ms + static_cast<size_t>(s) * m_es;
            marlin_repack_gpu_agx(gu_t, se, de, kFF, kEmbd, nullptr, true);
            marlin_repack_gpu_agx(gu_t, se + L_raw.up_off, de + m_up_off, kFF, kEmbd, nullptr, true);
            marlin_repack_gpu_agx(d_t,  se + L_raw.down_off, de + m_dn_off, kEmbd, kFF, nullptr, true);
        }
        CK(cudaDeviceSynchronize());

        // Realistic GPU-quantized activations for up to T=24
        std::vector<float> h_xf(24u * kEmbd);
        for (float& v : h_xf) v = nd(rng);
        float* d_xf = nullptr;
        void* d_xq = nullptr;
        CK(cudaMalloc(&d_xf, h_xf.size() * sizeof(float)));
        CK(cudaMemcpy(d_xf, h_xf.data(), h_xf.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_xq, 24u * (kEmbd / 32) * 36u));
        strata::kernels::quantize_q8_1_rows(d_xf, 24, kEmbd, d_xq, nullptr);
        CK(cudaDeviceSynchronize());

        MarlinLayerSpec sp{};
        sp.on = true; sp.gu_type = gu_t; sp.d_type = d_t; sp.n_embd = kEmbd; sp.n_ff = kFF;
        marlin_set_layers_agx({sp});

        for (int T : Ts) {
            const ZipfRoutingPlan plan = build_zipf_routing_plan(T);
            const int n_ent = plan.n_ent;
            const int n_act = plan.n_active;
            const int cap_groups = n_ent;  // matches live verify.cpp cap_groups = min(256, T*8)

            std::vector<unsigned long long> h_gr(cap_groups, 0ULL), h_gm(cap_groups, 0ULL);
            for (int g = 0; g < n_act; ++g) {
                const int slot = exp_to_slot[plan.grp_exp[g]];
                h_gr[g] = reinterpret_cast<unsigned long long>(d_raw + static_cast<size_t>(slot) * L_raw.bytes);
                h_gm[g] = reinterpret_cast<unsigned long long>(d_ms  + static_cast<size_t>(slot) * m_es);
            }

            unsigned long long *d_gr = nullptr, *d_gm = nullptr;
            int32_t *d_gs = nullptr, *d_ng = nullptr, *d_edst = nullptr, *d_etok = nullptr;
            void* d_scr = nullptr;
            float* d_out = nullptr;
            const size_t scr_b = strata::kernels::native_expert_scratch_bytes(n_ent, kFF);
            const size_t out_b = static_cast<size_t>(n_ent) * kEmbd * sizeof(float);
            CK(cudaMalloc(&d_gr, h_gr.size() * 8));
            CK(cudaMalloc(&d_gm, h_gm.size() * 8));
            CK(cudaMalloc(&d_gs, plan.grp_start.size() * 4));
            CK(cudaMalloc(&d_ng, 4));
            CK(cudaMalloc(&d_edst, n_ent * 4));
            CK(cudaMalloc(&d_etok, n_ent * 4));
            CK(cudaMalloc(&d_scr, scr_b));
            CK(cudaMalloc(&d_out, out_b));
            CK(cudaMemcpy(d_gr, h_gr.data(), h_gr.size() * 8, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_gm, h_gm.data(), h_gm.size() * 8, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_gs, plan.grp_start.data(), plan.grp_start.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_ng, &n_act, 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_edst, plan.ent_dst.data(), n_ent * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_etok, plan.ent_tok.data(), n_ent * 4, cudaMemcpyHostToDevice));

            const double logical_weight_bytes = static_cast<double>(n_act) * static_cast<double>(L_raw.bytes);
            std::printf("\n--- Pair (%s/%s) | T=%d (%d rows, %d active exp: c1=%d, c2-3=%d, c4+=%d, max=%d) | raw=%.2f MiB (Marlin=%.2f MiB) ---\n",
                        type_name(gu_t), type_name(d_t), T, n_ent, n_act,
                        plan.cnt_1, plan.cnt_23, plan.cnt_4p, plan.max_cnt,
                        logical_weight_bytes / (1024.0 * 1024.0),
                        (static_cast<double>(n_act) * static_cast<double>(m_es)) / (1024.0 * 1024.0));
            std::printf("%-38s | %8s | %8s | %7s | %7s | %7s | %9s\n",
                        "Decode MoE Path / Config", "Med(us)", "Mean(us)", "GB/s", "%P2 SOL", "vs Base", "rel_rmse");
            std::printf("---------------------------------------+----------+----------+---------+---------+---------+----------\n");

            struct BenchArm {
                const char* label;
                bool use_marlin;
                int iq3_sh9;
                int w64_tc;
                int w64_4cta;
                int short_mma;
                int short_min;
                int short_cef;
                int m_direct;
                int m_swp_min;
                int m_sk2;
            };
            const BenchArm arms[] = {
                {"1.  Upstream mode-8 baseline",         false, 0,  0, 0, 0, 0, 0,   0, 0, 0},
                {"2.  Upstream STRATA_IQ3_SH9=1",        false, 1,  0, 0, 0, 0, 0,   0, 0, 0},
                {"3a. W64_TC=10 + 4CTA=1 (min_ent=64)",  false, 0, 10, 1, 0, 0, 0,   0, 0, 0},
                {"3b. W64_TC=10 + 4CTA=2 (min_ent=64)",  false, 0, 10, 2, 0, 0, 0,   0, 0, 0},
                {"4a. Short-MMA min=2 + cold_ef",        false, 0,  0, 0, 1, 2, 1,   0, 0, 0},
                {"4b. Short-MMA min=4 + WO cold_ef",     false, 0,  0, 0, 1, 4, 1,   0, 0, 0},
                {"4c. Short-MMA min=1 All-TC",           false, 0,  0, 0, 1, 1, 0,   0, 0, 0},
                {"5a. Marlin 5-lnch swp>=2 sk2=1",       true,  0,  0, 0, 0, 0, 0,  48, 2, 1},
                {"5b. Marlin 5-lnch swp>=3 sk2=1",       true,  0,  0, 0, 0, 0, 0,  48, 3, 1},
                {"5c. Marlin 5-lnch swp>=5 sk2=1",       true,  0,  0, 0, 0, 0, 0,  48, 5, 1},
                {"6a. Marlin 2-lnch WO d256 sk2=0",      true,  0,  0, 0, 0, 0, 0, 256, 3, 0},
                {"6b. Marlin 2-lnch WO d256 sk2=1",      true,  0,  0, 0, 0, 0, 0, 256, 3, 1},
            };

            std::vector<float> ref_base(static_cast<size_t>(n_ent) * kEmbd, 0.0f);
            std::vector<float> got_arm(static_cast<size_t>(n_ent) * kEmbd, 0.0f);
            double base_med_us = 0.0;

            for (size_t ai = 0; ai < sizeof(arms) / sizeof(arms[0]); ++ai) {
                const auto& arm = arms[ai];
                clear_decode_cell3_envs();
                if (arm.iq3_sh9) set_env_portable("STRATA_IQ3_SH9", "1");
                if (arm.w64_tc > 0) {
                    set_env_portable("STRATA_MOE_W64_TC", "10");
                    set_env_portable("STRATA_MOE_W64_TC_MIN_ENT", "64");
                    set_env_portable("STRATA_SM86_W64_EXACT_4CTA", arm.w64_4cta == 2 ? "2" : "1");
                }
                if (arm.short_mma) {
                    set_env_portable("STRATA_DEC_SHORT_BATCH_MMA", "1");
                    set_env_portable("STRATA_DEC_SHORT_BATCH_MMA_MIN_ENTRIES", "0");
                    char mbuf[8];
                    std::snprintf(mbuf, sizeof(mbuf), "%d", arm.short_min);
                    set_env_portable("STRATA_DEC_SHORT_BATCH_MMA_MIN", mbuf);
                    set_env_portable("STRATA_DEC_COLD_EF_GEMV", arm.short_cef ? "1" : "0");
                }
                if (arm.use_marlin) {
                    set_env_portable("STRATA_MARLIN_REPACK", "1");
                    char dbuf[16], sbuf[8];
                    std::snprintf(dbuf, sizeof(dbuf), "%d", arm.m_direct);
                    std::snprintf(sbuf, sizeof(sbuf), "%d", arm.m_swp_min);
                    set_env_portable("STRATA_MARLIN_DIRECT_MAX_ENTRIES", dbuf);
                    set_env_portable("STRATA_MARLIN_SWAPAB_MIN_CNT", sbuf);
                    set_env_portable("STRATA_MARLIN_M1_SPLITK2", arm.m_sk2 ? "1" : "0");
                }
                reset_env_for_tests();
                reset_prefill_env_for_tests();
                reset_moe_kqp_marlin_env_for_tests();

                const auto& L_use = arm.use_marlin ? L_marlin : L_raw;
                const auto* d_gptr_use = arm.use_marlin ? d_gm : d_gr;

                CK(cudaMemset(d_out, 0, out_b));
                for (int w = 0; w < 3; ++w) {
                    strata::kernels::native_expert_grouped(
                        L_use, d_gptr_use, d_gs, d_ng, d_edst, d_etok, cap_groups, n_ent,
                        d_xq, d_scr, d_out, nullptr, 0);
                }
                CK(cudaDeviceSynchronize());
                CK(cudaMemcpy(got_arm.data(), d_out, out_b, cudaMemcpyDeviceToHost));
                double rmse = 0.0;
                if (ai == 0) {
                    ref_base = got_arm;
                } else {
                    const Metrics pm = compare_outputs(got_arm.data(), ref_base.data(), n_ent, kEmbd);
                    rmse = (pm.nonfinite > 0) ? 999.0 : pm.rel_rmse;
                }

                constexpr int kIters = 15;
                std::vector<double> us_samples(kIters, 0.0);
                double sum_us = 0.0;
                for (int it = 0; it < kIters; ++it) {
                    flush_l2();
                    CK(cudaEventRecord(ev0));
                    strata::kernels::native_expert_grouped(
                        L_use, d_gptr_use, d_gs, d_ng, d_edst, d_etok, cap_groups, n_ent,
                        d_xq, d_scr, d_out, nullptr, 0);
                    CK(cudaEventRecord(ev1));
                    CK(cudaEventSynchronize(ev1));
                    float ms = 0.0f;
                    CK(cudaEventElapsedTime(&ms, ev0, ev1));
                    const double us = static_cast<double>(ms) * 1000.0;
                    us_samples[it] = us;
                    sum_us += us;
                }
                std::sort(us_samples.begin(), us_samples.end());
                const double med_us = us_samples[kIters / 2];
                const double mean_us = sum_us / static_cast<double>(kIters);
                if (ai == 0) base_med_us = med_us;
                const double gbs = logical_weight_bytes / (med_us * 1e3);
                const double pct_p2 = 100.0 * gbs / kDramP2GBs;
                const double speedup = base_med_us / med_us;
                std::printf("%-38s | %8.2f | %8.2f | %7.1f | %6.1f%% | %6.2fx | %9.2e\n",
                            arm.label, med_us, mean_us, gbs, pct_p2, speedup, rmse);
            }

            CK(cudaFree(d_gr)); CK(cudaFree(d_gm)); CK(cudaFree(d_gs)); CK(cudaFree(d_ng));
            CK(cudaFree(d_edst)); CK(cudaFree(d_etok)); CK(cudaFree(d_scr)); CK(cudaFree(d_out));
        }

        marlin_clear_runtime_for_tests_agx();
        CK(cudaFree(d_raw)); CK(cudaFree(d_ms)); CK(cudaFree(d_xf)); CK(cudaFree(d_xq));
    }

    clear_decode_cell3_envs();
    CK(cudaEventDestroy(ev0));
    CK(cudaEventDestroy(ev1));
    CK(cudaFree(d_flush));
}

}  // namespace

int main(int argc, char** argv) {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::printf("agx_marlin_tc_cuda_test: skipped (no CUDA device)\n");
        return 77;
    }
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("agx_marlin_tc_cuda_test: device=%s (sm_%d%d, %d SMs)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) {
            run_benchmarks();
            return 0;
        }
        if (std::strcmp(argv[i], "--bench-decode-cell3") == 0) {
            run_decode_cell3_benchmarks();
            return 0;
        }
        if (std::strcmp(argv[i], "--parity-cell3") == 0) {
            if (std::getenv("STRATA_EXP_MODE") == nullptr) set_env_portable("STRATA_EXP_MODE", "8");
            const bool ok_c3 = test_decode_weight_once_and_q4k_parity();
            if (!ok_c3) {
                std::fprintf(stderr, "agx_marlin_tc_cuda_test (--parity-cell3): FAILED\n");
                return 1;
            }
            std::printf("agx_marlin_tc_cuda_test (--parity-cell3): ALL PASS\n");
            return 0;
        }
        if (std::strcmp(argv[i], "--ncu-short-mma") == 0) {
            run_ncu_target(true);
            return 0;
        }
        if (std::strcmp(argv[i], "--ncu-2cta") == 0) {
            run_ncu_target(false);
            return 0;
        }
        if (std::strcmp(argv[i], "--runtime-only") == 0) {
            bool ok_rt = true;
            ok_rt = test_marlin_ragged_prefill_parity() && ok_rt;
            ok_rt = test_marlin_ragged_decode_parity() && ok_rt;
            ok_rt = test_moe_kqp_marlin_differential_parity() && ok_rt;
            ok_rt = test_decode_weight_once_and_q4k_parity() && ok_rt;
            if (!ok_rt) {
                std::fprintf(stderr, "agx_marlin_tc_cuda_test (--runtime-only): FAILED\n");
                return 1;
            }
            std::printf("agx_marlin_tc_cuda_test (--runtime-only): ALL PASS\n");
            return 0;
        }
    }

    bool ok = true;
    ok = test_marlin_gpu_parity() && ok;
    ok = test_short_mma_and_cold_ef_parity() && ok;
    ok = test_2cta_prefill_parity() && ok;
    ok = test_marlin_ragged_prefill_parity() && ok;
    ok = test_marlin_ragged_decode_parity() && ok;
    ok = test_moe_kqp_marlin_differential_parity() && ok;
    ok = test_decode_weight_once_and_q4k_parity() && ok;
    if (!ok) {
        std::fprintf(stderr, "agx_marlin_tc_cuda_test: FAILED\n");
        return 1;
    }
    std::printf("agx_marlin_tc_cuda_test: ALL PASS\n");
    return 0;
}
