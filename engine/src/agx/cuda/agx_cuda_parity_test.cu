// src/agx/cuda/agx_cuda_parity_test.cu - FP32 Numerical Parity & Sanitizer Suite
// for Strata-AGX CUDA Sidecar Kernels on sm_86 / sm_89:
//   1. All 7 Qwen4-35B-A3B MoE INT8 TC 2-CTA pairs (+ DM16 FP16 output + odd tails):
//      IQ4_XS/IQ4_XS, IQ4_XS/Q4_K, Q3_K/IQ4_XS, Q4_K/Q4_K, Q2_K/IQ4_XS, Q3_K/Q4_K, Q4_K/IQ4_XS
//   2. Grouped W8I8_KGRP=32 (native Q8_0 zero-loss) & W8I8_KGRP=128 with 50x outlier channels
//   3. Static PEFT LoRA Q8_0 / BF16 merge + exact vision lora_scale=0.0 delta cancellation (delta=-1.0f)
//   4. Distributed per-GPU BF16 PLE hybrid VRAM/UVA gather (n_shards=1 and n_shards=2) + promoter install
//   5. Zero-DRAM Top-64 exact match on vocab=248320
//   6. BF16 handoff pack/unpack, HC_WIDE_FUSED, GDN K_GRP=128 (FP32 + BF16OUT), QSA select/prompt/decode,
//      Q6_K dense GEMV, and GDN ping-pong parity flip.

#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/cuda/moe_prefill_iq_math.hpp"
#include "strata/agx/cuda/moe_prefill_types.hpp"
#include "strata/agx/cuda/moe_wide_tc_agx.hpp"
#include "strata/agx/env.hpp"
#include "strata/agx/env_prefill.hpp"
#include "strata/agx/ext_prefill.hpp"
#include "strata/agx/gdn_replay_ssm.hpp"
#include "strata/agx/prefill_s28_agx.hpp"
#include "strata/agx/qsa_indexer_tc.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "strata/quant/dequant.hpp"
#include "strata/quant/types.hpp"

#define GGML_COMMON_IMPL_CPP
#include "strata/quant/strata-quant-common.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

extern "C" __device__ float __nv_expf(float);

namespace {

using namespace strata::agx::cuda;

#define CK(call)                                                                                     \
    do {                                                                                             \
        cudaError_t _e = (call);                                                                     \
        if (_e != cudaSuccess) {                                                                     \
            std::fprintf(stderr, "CUDA FAIL %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
            std::exit(2);                                                                            \
        }                                                                                            \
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

constexpr int kEmbd = static_cast<int>(strata::core::kCompiledGeometry.n_embd);
constexpr int kFF   = static_cast<int>(strata::core::kCompiledGeometry.n_ff);

constexpr int T_Q8_0   = static_cast<int>(strata::quant::Type::Q8_0);
constexpr int T_Q2_0   = static_cast<int>(strata::quant::Type::Q2_0);
constexpr int T_Q2_K   = static_cast<int>(strata::quant::Type::Q2_K);
constexpr int T_Q3_K   = static_cast<int>(strata::quant::Type::Q3_K);
constexpr int T_Q4_K   = static_cast<int>(strata::quant::Type::Q4_K);
constexpr int T_Q5_K    = static_cast<int>(strata::quant::Type::Q5_K);
constexpr int T_Q6_K    = static_cast<int>(strata::quant::Type::Q6_K);
constexpr int T_IQ4_XS  = static_cast<int>(strata::quant::Type::IQ4_XS);
constexpr int T_IQ3_S   = static_cast<int>(strata::quant::Type::IQ3_S);
constexpr int T_IQ3_XXS = static_cast<int>(strata::quant::Type::IQ3_XXS);
constexpr int T_IQ2_XXS = static_cast<int>(strata::quant::Type::IQ2_XXS);
constexpr int T_IQ2_XS  = static_cast<int>(strata::quant::Type::IQ2_XS);
constexpr int T_IQ2_S   = static_cast<int>(strata::quant::Type::IQ2_S);
constexpr int T_IQ1_M   = static_cast<int>(strata::quant::Type::IQ1_M);

static const int8_t kIq4Nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

uint16_t f32_to_f16_bits(float v) {
    __half h = __float2half_rn(v);
    uint16_t b = 0;
    std::memcpy(&b, &h, 2);
    return b;
}

float f16_bits_to_f32(uint16_t b) {
    __half h;
    std::memcpy(&h, &b, 2);
    return __half2float(h);
}

uint16_t f32_to_bf16_bits_h(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    const uint32_t rb = ((u >> 16) & 1u) + 0x7fffu;
    return static_cast<uint16_t>((u + rb) >> 16);
}

float bf16_bits_to_f32_h(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

size_t block_size_of(int t) {
    switch (t) {
        case T_Q8_0:    return 34;
        case T_IQ4_XS:  return 136;
        case T_Q4_K:    return 144;
        case T_Q3_K:    return 110;
        case T_Q2_K:    return 84;
        case T_Q5_K:    return 176;
        case T_Q6_K:    return 210;
        case T_Q2_0:    return 18;
        case T_IQ3_S:   return 110;
        case T_IQ3_XXS: return 98;
        case T_IQ2_S:   return 82;
        case T_IQ2_XS:  return 74;
        case T_IQ2_XXS: return 66;
        case T_IQ1_M:   return 56;
        default:        std::abort();
    }
}

int block_elems_of(int t) { return (t == T_Q8_0) ? 32 : ((t == T_Q2_0) ? 64 : 256); }

void fill_valid_random_blocks(int t, std::vector<uint8_t>& buf, int n_blocks, std::mt19937& rng) {
    const size_t bs = block_size_of(t);
    buf.assign(static_cast<size_t>(n_blocks) * bs, 0u);
    std::uniform_int_distribution<int> u8(0, 255);
    std::uniform_real_distribution<float> sd(-0.02f, 0.02f);
    std::uniform_real_distribution<float> sp(0.002f, 0.015f);
    // Xavier-normalized per-format block scales so std(w) ~ 1/sqrt(2048) (~0.022), giving RMS(y) ~ 1.0.
    for (int b = 0; b < n_blocks; ++b) {
        uint8_t* p = buf.data() + static_cast<size_t>(b) * bs;
        for (size_t i = 0; i < bs; ++i) p[i] = static_cast<uint8_t>(u8(rng));
        if (t == T_IQ4_XS) {
            uint16_t d = f32_to_f16_bits(sp(rng) * 0.0012f);
            std::memcpy(p, &d, 2);
        } else if (t == T_Q4_K) {
            uint16_t d = f32_to_f16_bits(sp(rng) * 0.004f);
            uint16_t dm = f32_to_f16_bits(sp(rng) * 0.003f);
            std::memcpy(p, &d, 2);
            std::memcpy(p + 2, &dm, 2);
        } else if (t == T_Q5_K) {
            uint16_t d = f32_to_f16_bits(sp(rng) * 0.002f);
            uint16_t dm = f32_to_f16_bits(sp(rng) * 0.002f);
            std::memcpy(p, &d, 2);
            std::memcpy(p + 2, &dm, 2);
        } else if (t == T_Q6_K) {
            uint16_t d = f32_to_f16_bits(sp(rng) * 0.0015f);
            std::memcpy(p + 208, &d, 2);
        } else if (t == T_Q8_0) {
            uint16_t d = f32_to_f16_bits(sp(rng) * 0.015f);
            std::memcpy(p, &d, 2);
        } else if (t == T_Q3_K) {
            uint16_t d = f32_to_f16_bits(sp(rng) * 0.04f);
            std::memcpy(p + 108, &d, 2);
        } else if (t == T_Q2_K) {
            uint16_t d = f32_to_f16_bits(sp(rng) * 0.03f);
            uint16_t dm = f32_to_f16_bits(sp(rng) * 0.02f);
            std::memcpy(p + 80, &d, 2);
            std::memcpy(p + 82, &dm, 2);
        } else if (t == T_IQ3_S || t == T_IQ3_XXS) {
            uint16_t d = f32_to_f16_bits(sp(rng) * 0.01f);
            std::memcpy(p, &d, 2);
        } else if (t == T_Q2_0) {
            uint16_t d = f32_to_f16_bits(sd(rng) * 0.5f);
            std::memcpy(p, &d, 2);
        } else if (t == T_IQ2_XXS || t == T_IQ2_XS || t == T_IQ2_S) {
            uint16_t d = f32_to_f16_bits(sp(rng) * 0.008f);
            std::memcpy(p, &d, 2);
        } else if (t == T_IQ1_M) {
            uint16_t d = f32_to_f16_bits(sp(rng) * 0.025f);
            for (int k = 0; k < 4; ++k) {
                uint16_t sc = 0;
                std::memcpy(&sc, p + 48 + 2 * k, 2);
                sc = static_cast<uint16_t>((sc & 0x0FFFu) | (((d >> (4 * k)) & 0xFu) << 12));
                std::memcpy(p + 48 + 2 * k, &sc, 2);
            }
        }
    }
}

void quant_dequant_q8_grp(const float* in, float* out, int n, int grp) {
    for (int base = 0; base < n; base += grp) {
        float amax = 0.0f;
        for (int j = 0; j < grp; ++j) amax = std::max(amax, std::abs(in[base + j]));
        const float d = amax / 127.0f;
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        for (int j = 0; j < grp; ++j) {
            const int q = (inv != 0.0f) ? std::max(-127, std::min(127, static_cast<int>(std::lrintf(in[base + j] * inv)))) : 0;
            out[base + j] = static_cast<float>(q) * d;
        }
    }
}

void dequant_row_ref(int t, const uint8_t* row, int K, float* out) {
    const int ne = block_elems_of(t);
    const size_t bs = block_size_of(t);
    const int nb = K / ne;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = row + static_cast<size_t>(b) * bs;
        float* dst = out + static_cast<size_t>(b) * ne;
        if (t == T_IQ4_XS) {
            uint16_t db = 0, sh = 0;
            std::memcpy(&db, bp, 2);
            std::memcpy(&sh, bp + 2, 2);
            const float d = f16_bits_to_f32(db);
            for (int ib = 0; ib < 8; ++ib) {
                const int lo4 = (bp[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xF;
                const int hi2 = (sh >> (2 * ib)) & 3;
                const float dl = d * static_cast<float>((lo4 | (hi2 << 4)) - 32);
                const uint8_t* qs = bp + 8 + 16 * ib;
                for (int j = 0; j < 16; ++j) {
                    dst[32 * ib + j]      = dl * static_cast<float>(kIq4Nl[qs[j] & 0xF]);
                    dst[32 * ib + 16 + j] = dl * static_cast<float>(kIq4Nl[qs[j] >> 4]);
                }
            }
        } else if (t == T_Q4_K || t == T_Q5_K) {
            uint16_t db = 0, dmb = 0;
            std::memcpy(&db, bp, 2);
            std::memcpy(&dmb, bp + 2, 2);
            const float d = f16_bits_to_f32(db);
            const float dmin = f16_bits_to_f32(dmb);
            const uint8_t* qs = bp + ((t == T_Q4_K) ? 16 : 48);
            const uint8_t* qh = bp + 16;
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
                    int q = (qs[32 * j64 + j] >> hi_sh) & 0xF;
                    if (t == T_Q5_K) q |= ((qh[j] >> ib) & 1) << 4;
                    dst[32 * ib + j] = d * static_cast<float>(sc) * static_cast<float>(q) - dmin * static_cast<float>(mn);
                }
            }
        } else if (t == T_Q3_K) {
            uint16_t db = 0;
            std::memcpy(&db, bp + 108, 2);
            const float d = f16_bits_to_f32(db);
            for (int ib = 0; ib < 8; ++ib) {
                const int n = ib >> 2;
                const int shift = 2 * (ib & 3);
                for (int half = 0; half < 2; ++half) {
                    const int is = 2 * ib + half;
                    const uint32_t lo4 = (bp[96 + (is & 7)] >> (4 * (is >> 3))) & 0xFu;
                    const uint32_t hi2 = (bp[104 + (is & 3)] >> (2 * (is >> 2))) & 3u;
                    const int sc6 = static_cast<int>(lo4 | (hi2 << 4)) - 32;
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
            const float d = f16_bits_to_f32(db);
            const float dmin = f16_bits_to_f32(dmb);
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
        } else if (t == T_Q6_K) {
            uint16_t db = 0;
            std::memcpy(&db, bp + 208, 2);
            const float d = f16_bits_to_f32(db);
            const uint8_t* ql = bp;
            const uint8_t* qh = bp + 128;
            const int8_t* sc = reinterpret_cast<const int8_t*>(bp + 192);
            for (int n = 0; n < 2; ++n) {
                for (int l = 0; l < 32; ++l) {
                    const int is = l / 16;
                    const int q1 = static_cast<int>((ql[64 * n + l] & 0xFu) | (((qh[32 * n + l] >> 0) & 3u) << 4)) - 32;
                    const int q2 = static_cast<int>((ql[64 * n + l + 32] & 0xFu) | (((qh[32 * n + l] >> 2) & 3u) << 4)) - 32;
                    const int q3 = static_cast<int>((ql[64 * n + l] >> 4) | (((qh[32 * n + l] >> 4) & 3u) << 4)) - 32;
                    const int q4 = static_cast<int>((ql[64 * n + l + 32] >> 4) | (((qh[32 * n + l] >> 6) & 3u) << 4)) - 32;
                    dst[128 * n + l +  0] = d * static_cast<float>(sc[8 * n + is + 0]) * static_cast<float>(q1);
                    dst[128 * n + l + 32] = d * static_cast<float>(sc[8 * n + is + 2]) * static_cast<float>(q2);
                    dst[128 * n + l + 64] = d * static_cast<float>(sc[8 * n + is + 4]) * static_cast<float>(q3);
                    dst[128 * n + l + 96] = d * static_cast<float>(sc[8 * n + is + 6]) * static_cast<float>(q4);
                }
            }
        } else if (t == T_Q8_0) {
            uint16_t db = 0;
            std::memcpy(&db, bp, 2);
            const float d = f16_bits_to_f32(db);
            const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2);
            for (int j = 0; j < 32; ++j) dst[j] = d * static_cast<float>(qs[j]);
        } else if (t == T_IQ3_S) {
            uint16_t db = 0;
            std::memcpy(&db, bp, 2);
            const float d = f16_bits_to_f32(db);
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
        } else if (t == T_IQ3_XXS) {
            uint16_t db = 0;
            std::memcpy(&db, bp, 2);
            const float d = f16_bits_to_f32(db);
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
        } else if (t == T_Q2_0) {
            uint16_t db = 0;
            std::memcpy(&db, bp, 2);
            const float d = f16_bits_to_f32(db);
            for (int j = 0; j < 16; ++j) {
                const uint8_t q = bp[2 + j];
                for (int p = 0; p < 4; ++p) dst[4 * j + p] = d * static_cast<float>(((q >> (2 * p)) & 3) - 1);
            }
        } else {
            strata::quant::dequant_row(static_cast<strata::quant::Type>(t), bp, dst, ne);
        }
    }
}

struct ParityMetrics {
    double max_abs = 0.0;
    double rel_rmse = 0.0;
    double cos_sim = 1.0;
    double max_row_kl = 0.0;
};

ParityMetrics compute_metrics(const float* got, const float* ref, int rows, int cols) {
    ParityMetrics m{};
    double sse = 0.0, sref = 0.0, sgot = 0.0, dot = 0.0;
    for (int r = 0; r < rows; ++r) {
        const float* gr = got + static_cast<size_t>(r) * cols;
        const float* rr = ref + static_cast<size_t>(r) * cols;
        double max_r = -1e30, max_g = -1e30;
        for (int c = 0; c < cols; ++c) {
            const double diff = std::abs(static_cast<double>(gr[c]) - static_cast<double>(rr[c]));
            m.max_abs = std::max(m.max_abs, diff);
            sse += diff * diff;
            sref += static_cast<double>(rr[c]) * rr[c];
            sgot += static_cast<double>(gr[c]) * gr[c];
            dot  += static_cast<double>(rr[c]) * gr[c];
            max_r = std::max(max_r, static_cast<double>(rr[c]));
            max_g = std::max(max_g, static_cast<double>(gr[c]));
        }
        // Softmax KL(P_ref || P_got) on temperature-normalized row logits
        double sum_r = 0.0, sum_g = 0.0;
        for (int c = 0; c < cols; ++c) {
            sum_r += std::exp(static_cast<double>(rr[c]) - max_r);
            sum_g += std::exp(static_cast<double>(gr[c]) - max_g);
        }
        double kl = 0.0;
        for (int c = 0; c < cols; ++c) {
            const double pr = std::exp(static_cast<double>(rr[c]) - max_r) / sum_r;
            const double pg = std::exp(static_cast<double>(gr[c]) - max_g) / sum_g;
            if (pr > 1e-15 && pg > 1e-15) kl += pr * std::log(pr / pg);
        }
        m.max_row_kl = std::max(m.max_row_kl, kl);
    }
    m.rel_rmse = std::sqrt(sse / std::max(sref, 1e-30));
    m.cos_sim = dot / std::sqrt(std::max(sref * sgot, 1e-30));
    return m;
}

const char* type_name(int t) {
    switch (t) {
        case T_IQ4_XS:  return "IQ4_XS";
        case T_Q4_K:    return "Q4_K";
        case T_Q3_K:    return "Q3_K";
        case T_Q2_K:    return "Q2_K";
        case T_Q5_K:    return "Q5_K";
        case T_Q2_0:    return "Q2_0";
        case T_IQ3_S:   return "IQ3_S";
        case T_IQ3_XXS: return "IQ3_XXS";
        case T_IQ2_XXS: return "IQ2_XXS";
        case T_IQ2_XS:  return "IQ2_XS";
        case T_IQ2_S:   return "IQ2_S";
        case T_IQ1_M:   return "IQ1_M";
        default:        return "?";
    }
}

bool test_moe_pair(int gu_t, int d_t, int n_tokens, int n_experts, int top_k, int cc, bool test_dm16) {
    std::mt19937 rng(12345u + gu_t * 31u + d_t * 7u + n_tokens);
    const size_t gu_row = static_cast<size_t>(kEmbd / block_elems_of(gu_t)) * block_size_of(gu_t);
    const size_t d_row  = static_cast<size_t>(kFF / block_elems_of(d_t)) * block_size_of(d_t);
    const size_t up_off = static_cast<size_t>(kFF) * gu_row;
    const size_t down_off = 2u * up_off;
    const size_t exp_stride = down_off + static_cast<size_t>(kEmbd) * d_row;

    std::vector<uint8_t> h_blobs(static_cast<size_t>(n_experts) * exp_stride);
    std::vector<uint8_t> tmp;
    for (int e = 0; e < n_experts; ++e) {
        uint8_t* eb = h_blobs.data() + static_cast<size_t>(e) * exp_stride;
        fill_valid_random_blocks(gu_t, tmp, kFF * (kEmbd / block_elems_of(gu_t)), rng);
        std::memcpy(eb, tmp.data(), up_off);
        fill_valid_random_blocks(gu_t, tmp, kFF * (kEmbd / block_elems_of(gu_t)), rng);
        std::memcpy(eb + up_off, tmp.data(), up_off);
        fill_valid_random_blocks(d_t, tmp, kEmbd * (kFF / block_elems_of(d_t)), rng);
        std::memcpy(eb + down_off, tmp.data(), static_cast<size_t>(kEmbd) * d_row);
    }

    // BF16 activations (stored as uint16_t)
    std::normal_distribution<float> xdist(0.0f, 0.5f);
    std::vector<uint16_t> h_x_bf16(static_cast<size_t>(n_tokens) * kEmbd);
    std::vector<float> h_x_f32(static_cast<size_t>(n_tokens) * kEmbd);
    for (size_t i = 0; i < h_x_bf16.size(); ++i) {
        h_x_bf16[i] = f32_to_bf16_bits_h(xdist(rng));
        h_x_f32[i] = bf16_bits_to_f32_h(h_x_bf16[i]);
    }

    // Build routing grouped by expert (including uneven counts to test partial tiles and >64/>128 splits)
    const int n_rows = n_tokens * top_k;
    std::vector<int32_t> h_off(n_experts + 1, 0);
    std::vector<int32_t> h_tok(n_rows);
    std::vector<float> h_w(n_rows);
    std::vector<std::vector<std::pair<int, float>>> per_e(n_experts);
    std::uniform_int_distribution<int> edist(0, n_experts - 1);
    for (int t = 0; t < n_tokens; ++t) {
        for (int k = 0; k < top_k; ++k) {
            const int e = (t * top_k + k) % n_experts;
            per_e[e].push_back({t, 1.0f / static_cast<float>(top_k)});
        }
    }
    int cur = 0;
    for (int e = 0; e < n_experts; ++e) {
        h_off[e] = cur;
        for (const auto& p : per_e[e]) {
            h_tok[cur] = p.first;
            h_w[cur] = p.second;
            ++cur;
        }
    }
    h_off[n_experts] = cur;

    // CPU FP32 exact dequant reference: both (a) full unquantized FP32 activations AND (b) Q8_1-matched exact kernel ref
    std::vector<float> ref_out(static_cast<size_t>(n_tokens) * kEmbd, 0.0f);
    std::vector<float> ref_q8_out(static_cast<size_t>(n_tokens) * kEmbd, 0.0f);
    std::vector<float> h_x_q8(static_cast<size_t>(n_tokens) * kEmbd, 0.0f);
    for (int t = 0; t < n_tokens; ++t) {
        quant_dequant_q8_grp(h_x_f32.data() + static_cast<size_t>(t) * kEmbd,
                             h_x_q8.data() + static_cast<size_t>(t) * kEmbd, kEmbd, 32);
    }
    std::vector<float> wg(static_cast<size_t>(kFF) * kEmbd);
    std::vector<float> wu(static_cast<size_t>(kFF) * kEmbd);
    std::vector<float> wd(static_cast<size_t>(kEmbd) * kFF);
    std::vector<float> h_vec(kFF), h_q8_vec(kFF), h_q8_dq(kFF);
    for (int e = 0; e < n_experts; ++e) {
        if (h_off[e + 1] == h_off[e]) continue;
        const uint8_t* eb = h_blobs.data() + static_cast<size_t>(e) * exp_stride;
        for (int r = 0; r < kFF; ++r) {
            dequant_row_ref(gu_t, eb + static_cast<size_t>(r) * gu_row, kEmbd, wg.data() + static_cast<size_t>(r) * kEmbd);
            dequant_row_ref(gu_t, eb + up_off + static_cast<size_t>(r) * gu_row, kEmbd, wu.data() + static_cast<size_t>(r) * kEmbd);
        }
        for (int r = 0; r < kEmbd; ++r) {
            dequant_row_ref(d_t, eb + down_off + static_cast<size_t>(r) * d_row, kFF, wd.data() + static_cast<size_t>(r) * kFF);
        }
        for (int row = h_off[e]; row < h_off[e + 1]; ++row) {
            const int t = h_tok[row];
            const float rw = h_w[row];
            const float* xr = h_x_f32.data() + static_cast<size_t>(t) * kEmbd;
            const float* xq = h_x_q8.data() + static_cast<size_t>(t) * kEmbd;
            for (int f = 0; f < kFF; ++f) {
                double gsum = 0.0, usum = 0.0, gq = 0.0, uq = 0.0;
                const float* wgr = wg.data() + static_cast<size_t>(f) * kEmbd;
                const float* wur = wu.data() + static_cast<size_t>(f) * kEmbd;
                for (int k = 0; k < kEmbd; ++k) {
                    gsum += static_cast<double>(wgr[k]) * xr[k];
                    usum += static_cast<double>(wur[k]) * xr[k];
                    gq   += static_cast<double>(wgr[k]) * xq[k];
                    uq   += static_cast<double>(wur[k]) * xq[k];
                }
                h_vec[f]    = static_cast<float>((gsum / (1.0 + std::exp(-gsum))) * usum);
                h_q8_vec[f] = static_cast<float>((gq / (1.0 + std::exp(-gq))) * uq);
            }
            quant_dequant_q8_grp(h_q8_vec.data(), h_q8_dq.data(), kFF, 32);
            float* orow = ref_out.data() + static_cast<size_t>(t) * kEmbd;
            float* qrow = ref_q8_out.data() + static_cast<size_t>(t) * kEmbd;
            for (int c = 0; c < kEmbd; ++c) {
                double dsum = 0.0, dqsum = 0.0;
                const float* wdr = wd.data() + static_cast<size_t>(c) * kFF;
                for (int f = 0; f < kFF; ++f) {
                    dsum  += static_cast<double>(wdr[f]) * h_vec[f];
                    dqsum += static_cast<double>(wdr[f]) * h_q8_dq[f];
                }
                orow[c] += static_cast<float>(dsum) * rw;
                qrow[c] += static_cast<float>(dqsum) * rw;
            }
        }
    }

    // GPU execution via public try_moe_prefill_i8_2cta (with 4 KiB pre/post dual-canary OOB guards)
    constexpr size_t kCanaryBytes = 4096u;
    constexpr uint32_t kPreCanary = 0xDEADBEEFu;
    constexpr uint32_t kPostCanary = 0xCAFEBABEu;
    std::vector<uint32_t> h_pre(kCanaryBytes / 4, kPreCanary), h_post(kCanaryBytes / 4, kPostCanary);
    std::vector<uint32_t> h_chk(kCanaryBytes / 4, 0u);
    auto verify_canaries = [&](const uint8_t* raw, size_t payload_b, const char* tag) -> bool {
        CK(cudaMemcpy(h_chk.data(), raw, kCanaryBytes, cudaMemcpyDeviceToHost));
        for (uint32_t v : h_chk) if (v != kPreCanary) { std::fprintf(stderr, "PRE-CANARY CORRUPT in %s!\n", tag); return false; }
        CK(cudaMemcpy(h_chk.data(), raw + kCanaryBytes + payload_b, kCanaryBytes, cudaMemcpyDeviceToHost));
        for (uint32_t v : h_chk) if (v != kPostCanary) { std::fprintf(stderr, "POST-CANARY CORRUPT in %s!\n", tag); return false; }
        return true;
    };

    uint16_t* d_x = nullptr;
    uint8_t* d_blobs = nullptr;
    int32_t* d_off = nullptr;
    int32_t* d_tok = nullptr;
    float* d_w = nullptr;
    uint8_t* d_out_raw = nullptr;
    uint8_t* d_scr_raw = nullptr;
    const size_t out_bytes = ref_out.size() * sizeof(float);
    const size_t scr_bytes = 64ull << 20;

    CK(cudaMalloc(&d_x, h_x_bf16.size() * sizeof(uint16_t)));
    CK(cudaMalloc(&d_blobs, h_blobs.size()));
    CK(cudaMalloc(&d_off, h_off.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_tok, h_tok.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_w, h_w.size() * sizeof(float)));
    CK(cudaMalloc(&d_out_raw, out_bytes + 2 * kCanaryBytes));
    CK(cudaMalloc(&d_scr_raw, scr_bytes + 2 * kCanaryBytes));

    CK(cudaMemcpy(d_out_raw, h_pre.data(), kCanaryBytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_out_raw + kCanaryBytes + out_bytes, h_post.data(), kCanaryBytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_scr_raw, h_pre.data(), kCanaryBytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_scr_raw + kCanaryBytes + scr_bytes, h_post.data(), kCanaryBytes, cudaMemcpyHostToDevice));
    float* d_out = reinterpret_cast<float*>(d_out_raw + kCanaryBytes);
    uint8_t* d_scr = d_scr_raw + kCanaryBytes;

    CK(cudaMemcpy(d_x, h_x_bf16.data(), h_x_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_blobs, h_blobs.data(), h_blobs.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_off, h_off.data(), h_off.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tok, h_tok.data(), h_tok.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice));

    MoePrefillI8Args a{};
    a.x_bf16 = d_x;
    a.gate_up_blobs = d_blobs;
    a.down_blobs = d_blobs;
    a.row_offsets = d_off;
    a.token_idx = d_tok;
    a.weights = d_w;
    a.out_fp32 = d_out;
    a.scratch = d_scr;
    a.scratch_bytes = scr_bytes;
    a.n_tokens = n_tokens;
    a.n_experts = n_experts;
    a.top_k = top_k;
    a.n_embd = kEmbd;
    a.n_ff = kFF;
    a.gate_up_type = gu_t;
    a.down_type = d_t;
    a.cc = cc;
    a.stream = nullptr;

    const bool ok = try_moe_prefill_i8_2cta(a);
    CK(cudaDeviceSynchronize());

    std::vector<float> got_out(ref_out.size(), 0.0f);
    CK(cudaMemcpy(got_out.data(), d_out, ref_out.size() * sizeof(float), cudaMemcpyDeviceToHost));

    const ParityMetrics m = compute_metrics(got_out.data(), ref_out.data(), n_tokens, kEmbd);
    const ParityMetrics mq = compute_metrics(got_out.data(), ref_q8_out.data(), n_tokens, kEmbd);

    // Optional DM16 native-hook parity verification (verifies FP16 down output directly)
    bool dm16_ok = true;
    if (test_dm16) {
        set_env_portable("STRATA_PF_MOE_I8_2CTA", "1");
        set_env_portable("STRATA_PF_MOE_IQ_I8_2CTA", "1");
        set_env_portable("STRATA_PF_DM16_MIN_T", "0");
        strata::agx::reset_env_for_tests();
        strata::agx::reset_prefill_env_for_tests();
        std::vector<const uint8_t*> ptrs(n_experts);
        for (int e = 0; e < n_experts; ++e) ptrs[e] = d_blobs + static_cast<size_t>(e) * exp_stride;
        auto align256 = [](size_t v) { return (v + 255u) & ~size_t(255u); };
        const size_t xa_b = align256(static_cast<size_t>(n_tokens) * (kEmbd / 64) * 80u);
        const size_t ha_b = align256(static_cast<size_t>(n_rows) * (kFF / 64) * 80u);
        // d_scr already holds canonical Q8_1 xa from try_moe_prefill_i8_2cta.
        uint8_t* d_ha = d_scr + xa_b;
        float* d_dm16 = reinterpret_cast<float*>(d_ha + ha_b);
        bool used = false;
        AgxMoeNativeArgs na{};
        na.e0 = 0; na.e1 = n_experts; na.blobs = ptrs.data();
        na.gu_type = gu_t; na.d_type = d_t;
        na.gu_row = gu_row; na.d_row = d_row; na.up_off = up_off; na.down_off = down_off;
        na.n_expert = n_experts; na.n_rows = n_rows; na.off = d_off;
        na.xa = d_scr; na.src = d_tok; na.ha = d_ha; na.dm = d_dm16;
        na.dm16_want = true; na.dm16_used = &used; na.down_rot = false; na.stream = nullptr;
        const bool ran = try_moe_prefill_i8_2cta_native(na);
        CK(cudaDeviceSynchronize());
        std::vector<uint16_t> h_dm16(static_cast<size_t>(n_rows) * kEmbd);
        CK(cudaMemcpy(h_dm16.data(), d_dm16, h_dm16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        std::vector<float> combined(ref_out.size(), 0.0f);
        for (int r = 0; r < n_rows; ++r) {
            const int t = h_tok[r];
            const float rw = h_w[r];
            for (int c = 0; c < kEmbd; ++c) {
                combined[static_cast<size_t>(t) * kEmbd + c] += f16_bits_to_f32(h_dm16[static_cast<size_t>(r) * kEmbd + c]) * rw;
            }
        }
        const ParityMetrics md = compute_metrics(combined.data(), ref_out.data(), n_tokens, kEmbd);
        const ParityMetrics mdq = compute_metrics(combined.data(), ref_q8_out.data(), n_tokens, kEmbd);
        dm16_ok = ran && used && md.max_row_kl < 1e-4 && md.cos_sim > 0.999 && mdq.rel_rmse < 2e-3 && mdq.max_row_kl < 1e-6;
        std::printf("  [MoE DM16] %-6s / %-6s T=%3d E=%d | fp32_KL=%.2e cos=%.6f | q8_exact_rmse=%.2e q8_KL=%.2e -> %s\n",
                    type_name(gu_t), type_name(d_t), n_tokens, n_experts,
                    md.max_row_kl, md.cos_sim, mdq.rel_rmse, mdq.max_row_kl, dm16_ok ? "PASS" : "FAIL");
    }

    const bool canary_ok = verify_canaries(d_out_raw, out_bytes, "MoE d_out") &&
                           verify_canaries(d_scr_raw, scr_bytes, "MoE d_scr");

    CK(cudaFree(d_x)); CK(cudaFree(d_blobs)); CK(cudaFree(d_off)); CK(cudaFree(d_tok));
    CK(cudaFree(d_w)); CK(cudaFree(d_out_raw)); CK(cudaFree(d_scr_raw));

    const bool pass = ok && dm16_ok && canary_ok && m.max_row_kl < 1e-4 && m.cos_sim > 0.999 && m.rel_rmse < 0.02
                      && mq.rel_rmse < 5e-4 && mq.cos_sim > 0.999999 && mq.max_row_kl < 1e-6;
    std::printf("[MoE I8-2CTA] %-6s / %-6s T=%3d E=%d | fp32_KL=%.2e cos=%.6f | q8_exact_rmse=%.2e q8_KL=%.2e | canary=%s -> %s\n",
                type_name(gu_t), type_name(d_t), n_tokens, n_experts,
                m.max_row_kl, m.cos_sim, mq.rel_rmse, mq.max_row_kl, canary_ok ? "OK" : "FAIL", pass ? "PASS" : "FAIL");
    return pass;
}

bool test_w8i8_kgrp_outlier_proof() {
    // Reproduces coarse per-row W8A8 outlier failure mode: 50x outlier spike in 4 channels across K=2048.
    // Verifies K_GRP=32 (native Q8_0 zero-loss unpack) & K_GRP=128 stay KL < 1e-4 on sm_86.
    const int64_t T = 67, N = 130, K = 2048;  // odd T=67, non-tile-aligned N=130
    std::mt19937 rng(777u);
    std::normal_distribution<float> nd(0.0f, 0.25f);

    std::vector<uint16_t> h_x16(T * K), h_w16(N * K);
    std::vector<float> h_xf(T * K), h_wf(N * K);
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t k = 0; k < K; ++k) {
            float v = nd(rng);
            if (k == 7 || k == 513 || k == 1029 || k == 1999) v *= 50.0f;  // 50x channel outliers.
            h_x16[t * K + k] = f32_to_f16_bits(v);
            h_xf[t * K + k] = f16_bits_to_f32(h_x16[t * K + k]);
        }
    }
    // Pack W into exact GGML Q8_0 (34 B per 32 elements)
    const int64_t nblk = K / 32;
    std::vector<uint8_t> h_wq8(N * nblk * 34);
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t b = 0; b < nblk; ++b) {
            float vals[32];
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) {
                vals[j] = nd(rng) * 0.1f;
                amax = std::max(amax, std::abs(vals[j]));
            }
            const uint16_t dh = f32_to_f16_bits(amax / 127.0f);
            const float d = f16_bits_to_f32(dh);
            const float inv = d > 0.0f ? 1.0f / d : 0.0f;
            uint8_t* blk = h_wq8.data() + (n * nblk + b) * 34;
            std::memcpy(blk, &dh, 2);
            for (int j = 0; j < 32; ++j) {
                int qi = std::max(-127, std::min(127, static_cast<int>(std::lrintf(vals[j] * inv))));
                blk[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(qi));
                const float w_exact = d * static_cast<float>(qi);
                h_wf[n * K + b * 32 + j] = w_exact;
                h_w16[n * K + b * 32 + j] = f32_to_f16_bits(w_exact);
            }
        }
    }

    std::vector<float> ref_y(T * N, 0.0f);
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int64_t k = 0; k < K; ++k) acc += static_cast<double>(h_xf[t * K + k]) * h_wf[n * K + k];
            ref_y[t * N + n] = static_cast<float>(acc);
        }
    }

    uint16_t *d_x = nullptr, *d_w16 = nullptr;
    uint8_t *d_wq8 = nullptr, *d_scr = nullptr;
    float* d_y = nullptr;
    const size_t scr_b = 16ull << 20;
    CK(cudaMalloc(&d_x, h_x16.size() * 2));
    CK(cudaMalloc(&d_w16, h_w16.size() * 2));
    CK(cudaMalloc(&d_wq8, h_wq8.size()));
    CK(cudaMalloc(&d_y, ref_y.size() * 4));
    CK(cudaMalloc(&d_scr, scr_b));
    CK(cudaMemcpy(d_x, h_x16.data(), h_x16.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_w16, h_w16.data(), h_w16.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_wq8, h_wq8.data(), h_wq8.size(), cudaMemcpyHostToDevice));

    bool ok32 = gemm_q8_0_kgrp32_f16x_agx(d_x, d_wq8, d_y, T, N, K, 0.0f, d_scr, scr_b, nullptr);
    CK(cudaDeviceSynchronize());
    std::vector<float> got32(T * N);
    CK(cudaMemcpy(got32.data(), d_y, ref_y.size() * 4, cudaMemcpyDeviceToHost));
    const ParityMetrics m32 = compute_metrics(got32.data(), ref_y.data(), static_cast<int>(T), static_cast<int>(N));
    ok32 = ok32 && m32.max_row_kl < 1e-4 && m32.cos_sim > 0.9999;
    std::printf("[W8I8 KGRP=32  Q8_0] 50x-outlier T=%lld N=%lld K=%lld | max_abs=%.3e rel_rmse=%.4e cos=%.6f KL=%.3e -> %s\n",
                (long long) T, (long long) N, (long long) K,
                m32.max_abs, m32.rel_rmse, m32.cos_sim, m32.max_row_kl, ok32 ? "PASS" : "FAIL");

    bool ok128 = gemm_f16_kgrp128_agx(d_x, d_w16, d_y, T, N, K, 0.0f, d_scr, scr_b, nullptr);
    CK(cudaDeviceSynchronize());
    std::vector<float> got128(T * N);
    CK(cudaMemcpy(got128.data(), d_y, ref_y.size() * 4, cudaMemcpyDeviceToHost));
    // Verify K_GRP=128 exactness against group-128 quantized CPU reference (from exact h_w16 inputs) even under 50x outliers.
    std::vector<float> h_w16f(N * K);
    for (int64_t i = 0; i < N * K; ++i) h_w16f[i] = f16_bits_to_f32(h_w16[i]);
    std::vector<float> h_xq128(T * K), h_wq128(N * K), ref_y_q128(T * N, 0.0f);
    for (int64_t t = 0; t < T; ++t) quant_dequant_q8_grp(h_xf.data() + t * K, h_xq128.data() + t * K, static_cast<int>(K), 128);
    for (int64_t n = 0; n < N; ++n) quant_dequant_q8_grp(h_w16f.data() + n * K, h_wq128.data() + n * K, static_cast<int>(K), 128);
    for (int64_t t = 0; t < T; ++t)
        for (int64_t n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int64_t k = 0; k < K; ++k) acc += static_cast<double>(h_xq128[t * K + k]) * h_wq128[n * K + k];
            ref_y_q128[t * N + n] = static_cast<float>(acc);
        }
    const ParityMetrics m128_q = compute_metrics(got128.data(), ref_y_q128.data(), static_cast<int>(T), static_cast<int>(N));
    // Also verify end-to-end FP32 KL < 1e-4 on realistic 10x post-norm outliers for K_GRP=128
    std::vector<uint16_t> h_x10(T * K);
    std::vector<float> h_x10f(T * K), ref_y10(T * N, 0.0f);
    for (int64_t t = 0; t < T; ++t)
        for (int64_t k = 0; k < K; ++k) {
            float v = nd(rng);
            if (k == 7 || k == 513 || k == 1029 || k == 1999) v *= 10.0f;
            h_x10[t * K + k] = f32_to_f16_bits(v);
            h_x10f[t * K + k] = f16_bits_to_f32(h_x10[t * K + k]);
        }
    for (int64_t t = 0; t < T; ++t)
        for (int64_t n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int64_t k = 0; k < K; ++k) acc += static_cast<double>(h_x10f[t * K + k]) * h_wf[n * K + k];
            ref_y10[t * N + n] = static_cast<float>(acc);
        }
    CK(cudaMemcpy(d_x, h_x10.data(), h_x10.size() * 2, cudaMemcpyHostToDevice));
    ok128 = ok128 && gemm_f16_kgrp128_agx(d_x, d_w16, d_y, T, N, K, 0.0f, d_scr, scr_b, nullptr);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(got128.data(), d_y, ref_y.size() * 4, cudaMemcpyDeviceToHost));
    const ParityMetrics m128 = compute_metrics(got128.data(), ref_y10.data(), static_cast<int>(T), static_cast<int>(N));
    ok128 = ok128 && m128_q.rel_rmse < 1e-4 && m128_q.max_row_kl < 1e-6 && m128.max_row_kl < 1e-4 && m128.cos_sim > 0.9995;
    std::printf("[W8I8 KGRP=128 F16 ] 10x-FP32_KL=%.2e cos=%.6f | 50x-q128_exact_rmse=%.2e KL=%.2e -> %s\n",
                m128.max_row_kl, m128.cos_sim, m128_q.rel_rmse, m128_q.max_row_kl, ok128 ? "PASS" : "FAIL");

    // Verify try_gemm_w8i8_kgrp_agx U1 dispatch fixes:
    //   (a) dual-view HC buffer (x_bf16 != nullptr && x_bf16 != x_f16) accepted,
    //   (b) padded ldx = K + 64 (with NaN sentinel in padding cols) exact,
    //   (c) writer-stamped x_epoch X_i8 reuse hits even with CACHE_MIB=0,
    //   (d) BF16-only activation (x_bf16 == x_f16) cleanly rejected.
    bool ok_u1 = true;
    {
        const int64_t ldx_pad = K + 64;
        std::vector<uint16_t> h_xpad(static_cast<size_t>(T) * ldx_pad, uint16_t(0x7E00u));  // FP16 qNaN in pad cols
        for (int64_t t = 0; t < T; ++t) {
            std::memcpy(h_xpad.data() + t * ldx_pad, h_x16.data() + t * K, static_cast<size_t>(K) * 2u);
        }
        uint16_t* d_xpad = nullptr;
        CK(cudaMalloc(&d_xpad, h_xpad.size() * 2u));
        CK(cudaMemcpy(d_xpad, h_xpad.data(), h_xpad.size() * 2u, cudaMemcpyHostToDevice));

        int cur_dev = 0;
        CK(cudaGetDevice(&cur_dev));
        set_env_portable("STRATA_PF_W8I8_KGRP", "32");
        set_env_portable("STRATA_PF_W8I8_KGRP_FORCE_SM89", "1");
        set_env_portable("STRATA_PF_W8I8_KGRP_CACHE_MIB", "0");
        strata::agx::reset_env_for_tests();
        strata::agx::reset_prefill_env_for_tests();
        gemm_w8i8_kgrp_cache_clear_agx();

        const auto st0 = gemm_w8i8_kgrp_cache_stats_agx(cur_dev);
        AgxW8I8KgrpArgs a{};
        a.ggml_type = T_Q8_0;
        a.x_f16 = d_xpad;
        a.w_blocks = d_wq8;
        a.y_f32 = d_y;
        a.T = T;
        a.N = N;
        a.K = K;
        a.ldx = ldx_pad;
        a.ldy = N;
        a.beta = 0.0f;
        a.scratch = d_scr;
        a.scratch_bytes = scr_b;
        a.dev = cur_dev;
        a.stream = nullptr;
        a.x_bf16 = d_w16;   // distinct non-null BF16 view -> must NOT reject.
        a.x_epoch = 42u;

        CK(cudaMemset(d_y, 0, ref_y.size() * 4u));
        const bool call1 = try_gemm_w8i8_kgrp_agx(a);
        const bool call2 = try_gemm_w8i8_kgrp_agx(a);
        CK(cudaDeviceSynchronize());
        const auto st1 = gemm_w8i8_kgrp_cache_stats_agx(cur_dev);
        std::vector<float> got_u1(static_cast<size_t>(T) * N);
        CK(cudaMemcpy(got_u1.data(), d_y, ref_y.size() * 4u, cudaMemcpyDeviceToHost));
        const ParityMetrics mu1 = compute_metrics(got_u1.data(), ref_y.data(), static_cast<int>(T), static_cast<int>(N));

        AgxW8I8KgrpArgs a_bf16_only = a;
        a_bf16_only.x_bf16 = d_xpad;  // BF16-only view -> must fail closed.
        const bool bf16_only_rejected = !try_gemm_w8i8_kgrp_agx(a_bf16_only);

        ok_u1 = call1 && call2 && (st1.x_hits == st0.x_hits + 1u) &&
                bf16_only_rejected && mu1.max_row_kl < 1e-4 && mu1.cos_sim > 0.9999;
        std::printf("[W8I8 KGRP=32  U1  ] dual_view+pad_ldx(%lld)+x_epoch_hits=%llu bf16_rej=%d KL=%.3e cos=%.6f -> %s\n",
                    (long long) ldx_pad, (unsigned long long)(st1.x_hits - st0.x_hits),
                    int(bf16_only_rejected), mu1.max_row_kl, mu1.cos_sim, ok_u1 ? "PASS" : "FAIL");

        gemm_w8i8_kgrp_cache_clear_agx();
        unset_env_portable("STRATA_PF_W8I8_KGRP");
        unset_env_portable("STRATA_PF_W8I8_KGRP_FORCE_SM89");
        unset_env_portable("STRATA_PF_W8I8_KGRP_CACHE_MIB");
        strata::agx::reset_env_for_tests();
        strata::agx::reset_prefill_env_for_tests();
        CK(cudaFree(d_xpad));
    }

    CK(cudaFree(d_x)); CK(cudaFree(d_w16)); CK(cudaFree(d_wq8)); CK(cudaFree(d_y)); CK(cudaFree(d_scr));
    return ok32 && ok128 && ok_u1;
}

bool test_lora_static_and_vision_bypass() {
    const int T = 7, in_d = 256, out_d = 128, rank = 16;
    std::mt19937 rng(999u);
    std::normal_distribution<float> nd(0.0f, 0.2f);
    std::vector<uint16_t> h_wbf(out_d * in_d);
    std::vector<float> h_w0(out_d * in_d), h_a(rank * in_d), h_b(out_d * rank), h_x(T * in_d);
    for (int i = 0; i < out_d * in_d; ++i) {
        h_wbf[i] = f32_to_bf16_bits_h(nd(rng));
        h_w0[i] = bf16_bits_to_f32_h(h_wbf[i]);
    }
    for (auto& v : h_a) v = nd(rng) * 0.25f;
    for (auto& v : h_b) v = nd(rng) * 0.25f;
    for (auto& v : h_x) v = nd(rng);

    // Base output y_base = x @ W_0^T
    std::vector<float> y_base(T * out_d, 0.0f);
    for (int t = 0; t < T; ++t)
        for (int o = 0; o < out_d; ++o)
            for (int k = 0; k < in_d; ++k) y_base[t * out_d + o] += h_x[t * in_d + k] * h_w0[o * in_d + k];

    // Static merge into BF16 on GPU
    uint16_t* d_wbf = nullptr;
    float *d_a = nullptr, *d_b = nullptr, *d_x = nullptr, *d_y = nullptr, *d_mid = nullptr;
    CK(cudaMalloc(&d_wbf, h_wbf.size() * 2));
    CK(cudaMalloc(&d_a, h_a.size() * 4));
    CK(cudaMalloc(&d_b, h_b.size() * 4));
    CK(cudaMalloc(&d_x, h_x.size() * 4));
    CK(cudaMalloc(&d_y, y_base.size() * 4));
    CK(cudaMalloc(&d_mid, T * rank * 4));
    CK(cudaMemcpy(d_wbf, h_wbf.data(), h_wbf.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_a, h_a.data(), h_a.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_b, h_b.data(), h_b.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));

    bool ok = lora_static_merge_bf16_agx(d_wbf, d_a, d_b, in_d, out_d, rank, nullptr);
    CK(cudaDeviceSynchronize());
    std::vector<uint16_t> h_wm(out_d * in_d);
    CK(cudaMemcpy(h_wm.data(), d_wbf, h_wm.size() * 2, cudaMemcpyDeviceToHost));

    // Forward pass with merged weights y_merged = x @ W_merged^T
    std::vector<float> y_merged(T * out_d, 0.0f);
    for (int t = 0; t < T; ++t)
        for (int o = 0; o < out_d; ++o)
            for (int k = 0; k < in_d; ++k) y_merged[t * out_d + o] += h_x[t * in_d + k] * bf16_bits_to_f32_h(h_wm[o * in_d + k]);

    // Vision bypass: delta_scale = -1.0f subtracts (B_eff @ (A @ x)) to recover exact base.
    CK(cudaMemcpy(d_y, y_merged.data(), y_merged.size() * 4, cudaMemcpyHostToDevice));
    ok = ok && lora_apply_delta_agx(d_x, d_y, d_a, d_b, d_mid, T, in_d, out_d, rank, 0.0f, nullptr);   // no-op check
    ok = ok && lora_apply_delta_agx(d_x, d_y, d_a, d_b, d_mid, T, in_d, out_d, rank, -1.0f, nullptr);  // vision bypass
    CK(cudaDeviceSynchronize());
    std::vector<float> y_restored(T * out_d);
    CK(cudaMemcpy(y_restored.data(), d_y, y_restored.size() * 4, cudaMemcpyDeviceToHost));

    const ParityMetrics m = compute_metrics(y_restored.data(), y_base.data(), T, out_d);
    const bool pass = ok && m.max_row_kl < 1e-4 && m.cos_sim > 0.9999;
    std::printf("[LoRA Merge+Vision Bypass] max_abs=%.3e rel_rmse=%.4e cos=%.6f KL=%.3e -> %s\n",
                m.max_abs, m.rel_rmse, m.cos_sim, m.max_row_kl, pass ? "PASS" : "FAIL");

    CK(cudaFree(d_wbf)); CK(cudaFree(d_a)); CK(cudaFree(d_b)); CK(cudaFree(d_x)); CK(cudaFree(d_y)); CK(cudaFree(d_mid));
    return pass;
}

bool test_ple_distributed_and_sidecars() {
    // 1. Distributed 2-shard BF16 PLE hybrid VRAM + Host-UVA gather (0-ULP exact)
    const uint32_t n_rows = 256, hd = 128, rb = hd * 2;
    const uint32_t n_sets = 16, set_mask = n_sets - 1, log2_sets = 4;
    std::mt19937 rng(42u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    uint8_t* h_uva = nullptr;
    CK(cudaHostAlloc(&h_uva, n_rows * rb, cudaHostAllocMapped));
    for (uint32_t r = 0; r < n_rows; ++r) {
        auto* row = reinterpret_cast<uint16_t*>(h_uva + r * rb);
        for (uint32_t c = 0; c < hd; ++c) row[c] = f32_to_bf16_bits_h(nd(rng));
    }
    uint8_t* d_uva = nullptr;
    CK(cudaHostGetDevicePointer(&d_uva, h_uva, 0));

    // Shard 0 resident (p2p_readable=1) with promoted row 10 (local_r = 5 -> set=5, tag=0)
    // Shard 1 non-P2P (p2p_readable=0) -> cleanly falls back to host_uva_ple.
    uint32_t* d_tag0 = nullptr;
    uint8_t* d_pool0 = nullptr;
    CK(cudaMalloc(&d_tag0, n_sets * sizeof(uint32_t)));
    CK(cudaMalloc(&d_pool0, 4u * n_sets * rb));
    CK(cudaMemset(d_tag0, 0xFF, n_sets * sizeof(uint32_t)));

    // Promote row 10 (shard=0, local_r=5, set=5, way=2, tag=0) via ple_install_promoted_agx
    uint8_t* d_pr = nullptr;
    uint32_t *d_ps = nullptr, *d_pt = nullptr;
    uint8_t* d_pw = nullptr;
    CK(cudaMalloc(&d_pr, rb));
    CK(cudaMalloc(&d_ps, 4)); CK(cudaMalloc(&d_pw, 1)); CK(cudaMalloc(&d_pt, 4));
    CK(cudaMemcpy(d_pr, h_uva + 10u * rb, rb, cudaMemcpyHostToDevice));
    uint32_t ps = 5u, pt = 0xFF00FFFFu; uint8_t pw = 2u;
    CK(cudaMemcpy(d_ps, &ps, 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_pw, &pw, 1, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_pt, &pt, 4, cudaMemcpyHostToDevice));
    ple_install_promoted_agx(d_pr, d_ps, d_pw, d_pt, d_pool0, d_tag0, rb, 1u, nullptr);

    std::vector<uint32_t> h_ids = {10u, 11u, 0u, 255u, 999u};  // hit, shard1-fallback, miss, miss, OOB->0
    uint32_t* d_ids = nullptr;
    float* d_out = nullptr;
    CK(cudaMalloc(&d_ids, h_ids.size() * 4));
    CK(cudaMalloc(&d_out, h_ids.size() * hd * 4));
    CK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice));

    PleVramDevDesc desc{};
    desc.host_uva_ple = d_uva;
    desc.n_rows = n_rows; desc.rb_dev = rb; desc.rb_host = rb; desc.head_dim = hd;
    desc.fmt = 0; desc.n_shards = 2; desc.shard_pow2 = 1;
    desc.shards[0] = {d_tag0, d_pool0, set_mask, log2_sets, 0, 1};
    desc.shards[1] = {nullptr, nullptr, 0, 0, 1, 0};

    ple_gather_hybrid_vram_uva_agx(d_ids, static_cast<int64_t>(h_ids.size()), desc, d_out, nullptr);
    CK(cudaDeviceSynchronize());
    std::vector<float> h_ple_out(h_ids.size() * hd);
    CK(cudaMemcpy(h_ple_out.data(), d_out, h_ple_out.size() * 4, cudaMemcpyDeviceToHost));

    double ple_err = 0.0;
    for (size_t i = 0; i < h_ids.size(); ++i) {
        const uint32_t r = h_ids[i];
        for (uint32_t c = 0; c < hd; ++c) {
            const float expected = (r < n_rows) ? bf16_bits_to_f32_h(reinterpret_cast<uint16_t*>(h_uva + r * rb)[c]) : 0.0f;
            ple_err = std::max(ple_err, std::abs(static_cast<double>(h_ple_out[i * hd + c]) - expected));
        }
    }
    const bool ple_ok = (ple_err == 0.0);
    std::printf("[PLE Distributed 2-Shard] max_abs=%.3e (0-ULP exact) -> %s\n", ple_err, ple_ok ? "PASS" : "FAIL");

    CK(cudaFree(d_tag0)); CK(cudaFree(d_pool0)); CK(cudaFree(d_pr)); CK(cudaFree(d_ps));
    CK(cudaFree(d_pw)); CK(cudaFree(d_pt)); CK(cudaFree(d_ids)); CK(cudaFree(d_out));
    CK(cudaFreeHost(h_uva));

    // 2. Genuine Zero-DRAM Split-Head BM=64 Top-64 + In-CTA Penalty Bitmap (Q6_K, Q5_K, Q8_0)
    auto quant_q8_1_host = [](const float* x, int T, int K, std::vector<uint8_t>& out, std::vector<float>& dq) {
        const int nb = K / 32;
        out.assign(static_cast<size_t>(T) * nb * 36u, 0u);
        dq.assign(static_cast<size_t>(T) * K, 0.0f);
        for (int t = 0; t < T; ++t) {
            for (int b = 0; b < nb; ++b) {
                const float* src = x + static_cast<size_t>(t) * K + b * 32;
                float amax = 0.0f;
                for (int j = 0; j < 32; ++j) amax = std::max(amax, std::abs(src[j]));
                const float d = amax / 127.0f;
                const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                int sum_q = 0;
                uint8_t* dst = out.data() + (static_cast<size_t>(t) * nb + b) * 36u;
                int8_t* qs = reinterpret_cast<int8_t*>(dst + 4);
                for (int j = 0; j < 32; ++j) {
                    const int q = (inv != 0.0f) ? std::max(-127, std::min(127, static_cast<int>(std::lrintf(src[j] * inv)))) : 0;
                    qs[j] = static_cast<int8_t>(q);
                    sum_q += q;
                    dq[static_cast<size_t>(t) * K + b * 32 + j] = static_cast<float>(q) * d;
                }
                const uint16_t dh = f32_to_f16_bits(d);
                const uint16_t sh = f32_to_f16_bits(static_cast<float>(sum_q) * d);
                std::memcpy(dst + 0, &dh, 2);
                std::memcpy(dst + 2, &sh, 2);
            }
        }
    };

    bool top_ok = true;
    const int head_types[3] = {T_Q6_K, T_Q5_K, T_Q8_0};
    for (int ht_i = 0; ht_i < 3; ++ht_i) {
        const int ht = head_types[ht_i];
        const int n_in = 512;
        const int rows0 = 4200, rows1 = 4192;  // uneven 2-half split spanning >2 BM=64 4096-row blocks
        const int full_v = rows0 + rows1;
        const int T = (ht_i == 0) ? 12 : ((ht_i == 1) ? 8 : 1);
        const int nb0 = (rows0 + kTopk64BlockSpan - 1) / kTopk64BlockSpan;
        const int nb1 = (rows1 + kTopk64BlockSpan - 1) / kTopk64BlockSpan;

        std::vector<uint8_t> h_w0, h_w1, h_xq;
        fill_valid_random_blocks(ht, h_w0, rows0 * (n_in / block_elems_of(ht)), rng);
        fill_valid_random_blocks(ht, h_w1, rows1 * (n_in / block_elems_of(ht)), rng);
        std::vector<float> h_x(static_cast<size_t>(T) * n_in), h_xdq;
        for (float& v : h_x) v = nd(rng) * 0.5f;
        quant_q8_1_host(h_x.data(), T, n_in, h_xq, h_xdq);

        // Build per-row penalty table (row 0 penalized with repeat=1.15, freq=0.2, present=0.5)
        Topk64PenaltyTable h_pt{};
        const int32_t pen_hist[5] = {17, 4205, 17, 8100, 17};
        if (pack_topk64_penalty_row(pen_hist, 5, 64, 1.15f, 0.2f, 0.5f, full_v, h_pt.rows[0])) {
            h_pt.active_mask = 1u;
        }

        // Reference FP32 matmul + exact sampler.cu penalty + Top-64 sort
        std::vector<float> w_row(n_in);
        std::vector<float> ref_logits(static_cast<size_t>(T) * full_v);
        const size_t rbytes = static_cast<size_t>(n_in / block_elems_of(ht)) * block_size_of(ht);
        for (int r = 0; r < full_v; ++r) {
            const uint8_t* rp = (r < rows0) ? (h_w0.data() + static_cast<size_t>(r) * rbytes)
                                            : (h_w1.data() + static_cast<size_t>(r - rows0) * rbytes);
            dequant_row_ref(ht, rp, n_in, w_row.data());
            for (int t = 0; t < T; ++t) {
                double s = 0.0;
                const float* xt = h_xdq.data() + static_cast<size_t>(t) * n_in;
                for (int k_i = 0; k_i < n_in; ++k_i) s += static_cast<double>(w_row[k_i]) * xt[k_i];
                float v = static_cast<float>(s);
                if (t == 0) {
                    for (int e = 0; e < h_pt.rows[0].n_entries; ++e) {
                        if (h_pt.rows[0].tok_id[e] == r) {
                            const float c = static_cast<float>(h_pt.rows[0].count[e]);
                            v = (v <= 0.0f) ? (v * 1.15f) : (v / 1.15f);
                            v -= c * 0.2f + 0.5f;
                            break;
                        }
                    }
                }
                ref_logits[static_cast<size_t>(t) * full_v + r] = v;
            }
        }

        void *d_w0 = nullptr, *d_w1 = nullptr, *d_xq = nullptr, *d_c0 = nullptr, *d_c1 = nullptr;
        uint32_t *d_nf0 = nullptr, *d_nf1 = nullptr;
        int32_t *d_ids = nullptr, *d_arg = nullptr;
        float* d_vals = nullptr;
        const uint32_t kCanary = 0xDEADBEEFu;
        const size_t out_n = static_cast<size_t>(T) * kTopk64MaxK;
        CK(cudaMalloc(&d_w0, h_w0.size())); CK(cudaMalloc(&d_w1, h_w1.size())); CK(cudaMalloc(&d_xq, h_xq.size()));
        CK(cudaMalloc(&d_c0, static_cast<size_t>(T) * nb0 * kTopk64MaxK * sizeof(int2)));
        CK(cudaMalloc(&d_c1, static_cast<size_t>(T) * nb1 * kTopk64MaxK * sizeof(int2)));
        CK(cudaMalloc(&d_nf0, static_cast<size_t>(T) * kTopk64NonfiniteBlocks * 4));
        CK(cudaMalloc(&d_nf1, static_cast<size_t>(T) * kTopk64NonfiniteBlocks * 4));
        CK(cudaMalloc(&d_ids, (out_n + 2) * 4));
        CK(cudaMalloc(&d_vals, (out_n + 2) * 4));
        CK(cudaMalloc(&d_arg, (static_cast<size_t>(T) + 2) * 4));
        CK(cudaMemcpy(d_w0, h_w0.data(), h_w0.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_w1, h_w1.data(), h_w1.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_xq, h_xq.data(), h_xq.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_ids, &kCanary, 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_ids + out_n + 1, &kCanary, 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_arg, &kCanary, 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_arg + T + 1, &kCanary, 4, cudaMemcpyHostToDevice));

        Topk64PenaltyTable* d_pt = nullptr;
        CK(cudaMalloc(&d_pt, sizeof(Topk64PenaltyTable)));
        CK(cudaMemcpy(d_pt, &h_pt, sizeof(Topk64PenaltyTable), cudaMemcpyHostToDevice));
        bool ok_h = split_head_bm64_topk64_prepare(ht, n_in, rows0, T) &&
                    split_head_bm64_topk64_prepare(ht, n_in, rows1, T) &&
                    split_head_bm64_topk64_mmvq(ht, d_w0, d_xq, d_c0, d_nf0, n_in, rows0, 0, T, kTopk64MaxK, nullptr, full_v, d_pt, 0) &&
                    split_head_bm64_topk64_mmvq(ht, d_w1, d_xq, d_c1, d_nf1, n_in, rows1, rows0, T, kTopk64MaxK, nullptr, full_v, d_pt, 0) &&
                    split_head_topk64_merge_final(d_c0, nb0, d_c1, nb1, T, kTopk64MaxK, full_v, d_ids + 1, d_vals + 1, d_arg + 1, nullptr);
        CK(cudaDeviceSynchronize());
        CK(cudaFree(d_pt));

        uint32_t c_lo = 0, c_hi = 0, a_lo = 0, a_hi = 0;
        CK(cudaMemcpy(&c_lo, d_ids, 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&c_hi, d_ids + out_n + 1, 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&a_lo, d_arg, 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&a_hi, d_arg + T + 1, 4, cudaMemcpyDeviceToHost));
        if (c_lo != kCanary || c_hi != kCanary || a_lo != kCanary || a_hi != kCanary) ok_h = false;

        std::vector<int32_t> got_ids(out_n), got_arg(T);
        std::vector<float> got_vals(out_n);
        std::vector<uint32_t> got_nf0(static_cast<size_t>(T) * kTopk64NonfiniteBlocks), got_nf1(static_cast<size_t>(T) * kTopk64NonfiniteBlocks);
        CK(cudaMemcpy(got_ids.data(), d_ids + 1, out_n * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(got_vals.data(), d_vals + 1, out_n * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(got_arg.data(), d_arg + 1, static_cast<size_t>(T) * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(got_nf0.data(), d_nf0, got_nf0.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(got_nf1.data(), d_nf1, got_nf1.size() * 4, cudaMemcpyDeviceToHost));
        for (uint32_t f : got_nf0) if (f != 0u) ok_h = false;
        for (uint32_t f : got_nf1) if (f != 0u) ok_h = false;

        double max_val_err = 0.0;
        for (int t = 0; t < T; ++t) {
            const float* rr = ref_logits.data() + static_cast<size_t>(t) * full_v;
            std::vector<int32_t> ref_idx(full_v);
            std::iota(ref_idx.begin(), ref_idx.end(), 0);
            std::partial_sort(ref_idx.begin(), ref_idx.begin() + kTopk64MaxK, ref_idx.end(), [&](int32_t a, int32_t b) {
                return (rr[a] > rr[b]) || (rr[a] == rr[b] && a < b);
            });
            if (got_arg[t] != got_ids[t * kTopk64MaxK]) ok_h = false;
            if (got_ids[t * kTopk64MaxK] != ref_idx[0]) ok_h = false;
            for (int k_i = 0; k_i < kTopk64MaxK; ++k_i) {
                const int32_t gid = got_ids[t * kTopk64MaxK + k_i];
                if (gid < 0 || gid >= full_v) { ok_h = false; continue; }
                max_val_err = std::max(max_val_err, std::abs(static_cast<double>(got_vals[t * kTopk64MaxK + k_i]) - rr[gid]));
            }
        }
        if (max_val_err > 1e-2) ok_h = false;
        std::printf("[Split-Head BM=64 Top-64 type=%d T=%d V=%d +Pen] max_err=%.3e -> %s\n",
                    ht, T, full_v, max_val_err, ok_h ? "PASS" : "FAIL");
        top_ok = top_ok && ok_h;
        CK(cudaFree(d_w0)); CK(cudaFree(d_w1)); CK(cudaFree(d_xq)); CK(cudaFree(d_c0)); CK(cudaFree(d_c1));
        CK(cudaFree(d_nf0)); CK(cudaFree(d_nf1)); CK(cudaFree(d_ids)); CK(cudaFree(d_vals)); CK(cudaFree(d_arg));
    }

    // 2b. 40/40-Layer Short-Batch INT8 TC Decode MoE (Q2_K, Q3_K, Q4_K, IQ4_XS, IQ3_S, IQ3_XXS)
    //     across T in {2, 4, 8, 12, 16} with odd-tail multiplicities, hot/cold bucketing & 4 KiB dual canaries.
    set_env_portable("STRATA_DEC_SHORT_BATCH_MMA", "1");
    unset_env_portable("STRATA_DEC_SHORT_BATCH_MMA_EXT");
    strata::agx::reset_env_for_tests();

    auto test_short_mma_pair = [&](int gu_t, int d_t, int T_tok, int min_cnt) -> bool {
        const int n_ent = T_tok * 8;  // K=8 routed experts per token: 16, 32, 64, 96, 128
        const int pat[9] = {1, 2, 3, 5, 7, 8, 9, 13, 17};
        std::vector<int> cnts;
        for (int rem = n_ent, idx = 0; rem > 0; ++idx) {
            const int c = std::min(rem, pat[idx % 9]);
            cnts.push_back(c);
            rem -= c;
        }
        const int n_exp = static_cast<int>(cnts.size());
        const bool caller_cold_ok = moe_decode_short_mma_cold_dp4a_supported(gu_t) &&
                                    moe_decode_short_mma_cold_dp4a_supported(d_t);
        const int eff_min = (min_cnt > 1 && !caller_cold_ok) ? 1 : min_cnt;
        const size_t gu_rb = static_cast<size_t>(kEmbd / block_elems_of(gu_t)) * block_size_of(gu_t);
        const size_t d_rb  = static_cast<size_t>(kFF / block_elems_of(d_t)) * block_size_of(d_t);
        const size_t up_off = static_cast<size_t>(kFF) * gu_rb;
        const size_t dn_off = 2u * up_off;
        const size_t es = dn_off + static_cast<size_t>(kEmbd) * d_rb;

        std::vector<uint8_t> h_blobs(static_cast<size_t>(n_exp) * es), tmp;
        for (int e = 0; e < n_exp; ++e) {
            uint8_t* eb = h_blobs.data() + static_cast<size_t>(e) * es;
            fill_valid_random_blocks(gu_t, tmp, kFF * (kEmbd / block_elems_of(gu_t)), rng);
            std::memcpy(eb, tmp.data(), up_off);
            fill_valid_random_blocks(gu_t, tmp, kFF * (kEmbd / block_elems_of(gu_t)), rng);
            std::memcpy(eb + up_off, tmp.data(), up_off);
            fill_valid_random_blocks(d_t, tmp, kEmbd * (kFF / block_elems_of(d_t)), rng);
            std::memcpy(eb + dn_off, tmp.data(), static_cast<size_t>(kEmbd) * d_rb);
        }
        std::vector<float> h_x(static_cast<size_t>(T_tok) * kEmbd), h_xdq;
        for (float& v : h_x) v = nd(rng) * 0.5f;
        std::vector<uint8_t> h_xq;
        quant_q8_1_host(h_x.data(), T_tok, kEmbd, h_xq, h_xdq);

        std::vector<int32_t> h_gs(n_exp + 1, 0), h_edst(n_ent), h_etok(n_ent);
        for (int e = 0; e < n_exp; ++e) h_gs[e + 1] = h_gs[e] + cnts[e];
        for (int i = 0; i < n_ent; ++i) { h_edst[i] = i; h_etok[i] = i % T_tok; }

        // Reference FP32 SwiGLU + Down for hot experts (cnt >= eff_min)
        std::vector<float> ref_out(static_cast<size_t>(n_ent) * kEmbd, 0.0f);
        std::vector<float> wr_g(kEmbd), wr_u(kEmbd), wr_d(kFF), mid(kFF), mid_dq(kFF);
        int expected_cold = 0;
        for (int e = 0; e < n_exp; ++e) {
            if (cnts[e] < eff_min) { ++expected_cold; continue; }
            const uint8_t* eb = h_blobs.data() + static_cast<size_t>(e) * es;
            for (int r = h_gs[e]; r < h_gs[e + 1]; ++r) {
                const float* xr = h_xdq.data() + static_cast<size_t>(h_etok[r]) * kEmbd;
                for (int o = 0; o < kFF; ++o) {
                    dequant_row_ref(gu_t, eb + static_cast<size_t>(o) * gu_rb, kEmbd, wr_g.data());
                    dequant_row_ref(gu_t, eb + up_off + static_cast<size_t>(o) * gu_rb, kEmbd, wr_u.data());
                    double gv = 0.0, uv = 0.0;
                    for (int k_i = 0; k_i < kEmbd; ++k_i) { gv += static_cast<double>(wr_g[k_i]) * xr[k_i]; uv += static_cast<double>(wr_u[k_i]) * xr[k_i]; }
                    mid[o] = static_cast<float>((gv / (1.0 + std::exp(-gv))) * uv);
                }
                quant_dequant_q8_grp(mid.data(), mid_dq.data(), kFF, 32);
                for (int o = 0; o < kEmbd; ++o) {
                    dequant_row_ref(d_t, eb + dn_off + static_cast<size_t>(o) * d_rb, kFF, wr_d.data());
                    double dv = 0.0;
                    for (int k_i = 0; k_i < kFF; ++k_i) dv += static_cast<double>(wr_d[k_i]) * mid_dq[k_i];
                    ref_out[static_cast<size_t>(r) * kEmbd + o] = static_cast<float>(dv);
                }
            }
        }

        constexpr size_t kCanaryB = 4096u;
        constexpr uint32_t kPreC = 0xDEADBEEFu, kPostC = 0xCAFEBABEu;
        std::vector<uint32_t> h_pre(kCanaryB / 4, kPreC), h_post(kCanaryB / 4, kPostC), h_chk(kCanaryB / 4, 0u);
        auto check_canaries = [&](const uint8_t* raw, size_t payload_b) -> bool {
            CK(cudaMemcpy(h_chk.data(), raw, kCanaryB, cudaMemcpyDeviceToHost));
            for (uint32_t v : h_chk) if (v != kPreC) return false;
            CK(cudaMemcpy(h_chk.data(), raw + kCanaryB + payload_b, kCanaryB, cudaMemcpyDeviceToHost));
            for (uint32_t v : h_chk) if (v != kPostC) return false;
            return true;
        };

        const size_t f_b = static_cast<size_t>(n_ent) * static_cast<size_t>(kFF) * sizeof(float);
        const size_t fa_b = (f_b + 255u) & ~size_t(255u);
        const size_t scr_b = 3u * fa_b + static_cast<size_t>(n_ent) * static_cast<size_t>(kFF / 32) * 36u;
        const size_t out_b = static_cast<size_t>(n_ent) * static_cast<size_t>(kEmbd) * sizeof(float);

        uint8_t *d_blobs = nullptr, *d_scr_raw = nullptr, *d_out_raw = nullptr;
        unsigned long long* d_gptr = nullptr;
        int32_t *d_gs = nullptr, *d_ng = nullptr, *d_edst = nullptr, *d_etok = nullptr;
        void* d_xq = nullptr;
        CK(cudaMalloc(&d_blobs, h_blobs.size()));
        CK(cudaMemcpy(d_blobs, h_blobs.data(), h_blobs.size(), cudaMemcpyHostToDevice));
        std::vector<unsigned long long> h_gptr(n_exp);
        for (int e = 0; e < n_exp; ++e) h_gptr[e] = reinterpret_cast<unsigned long long>(d_blobs + static_cast<size_t>(e) * es);
        CK(cudaMalloc(&d_gptr, h_gptr.size() * sizeof(unsigned long long)));
        CK(cudaMalloc(&d_gs, h_gs.size() * 4));
        CK(cudaMalloc(&d_ng, 4));
        CK(cudaMalloc(&d_edst, n_ent * 4));
        CK(cudaMalloc(&d_etok, n_ent * 4));
        CK(cudaMalloc(&d_xq, h_xq.size()));
        CK(cudaMalloc(&d_scr_raw, scr_b + 2u * kCanaryB));
        CK(cudaMalloc(&d_out_raw, out_b + 2u * kCanaryB));
        CK(cudaMemcpy(d_gptr, h_gptr.data(), h_gptr.size() * 8, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_gs, h_gs.data(), h_gs.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_ng, &n_exp, 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_edst, h_edst.data(), n_ent * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_etok, h_etok.data(), n_ent * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_xq, h_xq.data(), h_xq.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_scr_raw, h_pre.data(), kCanaryB, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_scr_raw + kCanaryB + scr_b, h_post.data(), kCanaryB, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_out_raw, h_pre.data(), kCanaryB, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_out_raw + kCanaryB + out_b, h_post.data(), kCanaryB, cudaMemcpyHostToDevice));
        CK(cudaMemset(d_out_raw + kCanaryB, 0, out_b));

        set_env_portable("STRATA_DEC_SHORT_BATCH_MMA", "1");
        strata::agx::reset_env_for_tests();
        const int32_t* d_cold_cnt = nullptr;
        const int32_t* d_cold_idx = nullptr;
        MoeDecodeShortMmaArgs ma{};
        ma.gu_type = gu_t; ma.d_type = d_t; ma.n_embd = kEmbd; ma.n_ff = kFF;
        ma.gu_row_bytes = gu_rb; ma.d_row_bytes = d_rb; ma.up_off = up_off; ma.down_off = dn_off; ma.blob_bytes = es;
        ma.grp_ptr = d_gptr; ma.grp_start = d_gs; ma.n_groups = d_ng; ma.ent_dst = d_edst; ma.ent_tok = d_etok;
        ma.cap_groups = n_exp; ma.cap_entries = n_ent; ma.x_q8_1 = d_xq;
        ma.scratch = d_scr_raw + kCanaryB;
        ma.out = reinterpret_cast<float*>(d_out_raw + kCanaryB);
        ma.hot_cold_ok = (min_cnt > 1); ma.min_cnt = min_cnt;
        ma.cold_count_out = &d_cold_cnt; ma.cold_idx_out = &d_cold_idx;

        const int rc = try_moe_decode_short_mma_agx(ma);
        CK(cudaDeviceSynchronize());
        bool ok_m = (rc == ((eff_min > 1) ? 3 : 1));
        ok_m = ok_m && check_canaries(d_scr_raw, scr_b) && check_canaries(d_out_raw, out_b);
        if (eff_min > 1 && ok_m && d_cold_cnt && d_cold_idx) {
            int32_t h_cc = -1;
            CK(cudaMemcpy(&h_cc, d_cold_cnt, 4, cudaMemcpyDeviceToHost));
            if (h_cc != expected_cold) ok_m = false;
        }
        std::vector<float> got_out(static_cast<size_t>(n_ent) * kEmbd);
        CK(cudaMemcpy(got_out.data(), d_out_raw + kCanaryB, out_b, cudaMemcpyDeviceToHost));
        const ParityMetrics pm = compute_metrics(got_out.data(), ref_out.data(), n_ent, kEmbd);
        ok_m = ok_m && (pm.rel_rmse < 1.5e-2) && (pm.cos_sim > 0.9995);
        std::printf("[Short-Batch MoE TC %-7s/%-7s T=%2d min=%d->%d] rc=%d rel_rmse=%.4e cos=%.6f -> %s\n",
                    type_name(gu_t), type_name(d_t), T_tok, min_cnt, eff_min, rc, pm.rel_rmse, pm.cos_sim,
                    ok_m ? "PASS" : "FAIL");
        CK(cudaFree(d_blobs)); CK(cudaFree(d_gptr)); CK(cudaFree(d_gs)); CK(cudaFree(d_ng));
        CK(cudaFree(d_edst)); CK(cudaFree(d_etok)); CK(cudaFree(d_xq));
        CK(cudaFree(d_scr_raw)); CK(cudaFree(d_out_raw));
        return ok_m;
    };
    // Full 40/40 Q4_K_S + IQ3_S + IQ3_XXS matrix across T in {2, 4, 8, 12, 16}
    top_ok = top_ok && test_short_mma_pair(T_Q2_K,    T_IQ4_XS,  2, 2);
    top_ok = top_ok && test_short_mma_pair(T_Q3_K,    T_IQ4_XS,  4, 2);
    top_ok = top_ok && test_short_mma_pair(T_Q3_K,    T_Q4_K,    8, 2);
    top_ok = top_ok && test_short_mma_pair(T_IQ4_XS,  T_IQ4_XS, 12, 2);
    top_ok = top_ok && test_short_mma_pair(T_IQ4_XS,  T_Q4_K,   16, 2);
    top_ok = top_ok && test_short_mma_pair(T_Q4_K,    T_Q4_K,    8, 2);
    top_ok = top_ok && test_short_mma_pair(T_Q4_K,    T_IQ4_XS,  4, 1);
    top_ok = top_ok && test_short_mma_pair(T_IQ3_S,   T_IQ3_S,   2, 2);
    top_ok = top_ok && test_short_mma_pair(T_IQ3_S,   T_IQ4_XS,  8, 2);
    top_ok = top_ok && test_short_mma_pair(T_IQ3_XXS, T_IQ3_XXS, 4, 2);
    top_ok = top_ok && test_short_mma_pair(T_IQ3_XXS, T_IQ3_S,  12, 2);
    top_ok = top_ok && test_short_mma_pair(T_IQ3_XXS, T_Q4_K,   16, 2);
    unset_env_portable("STRATA_DEC_SHORT_BATCH_MMA");
    strata::agx::reset_env_for_tests();

    // 3. BF16 handoff + HC_WIDE_FUSED + GDN K_GRP=128 + QSA select/prompt/decode
    const int n_ho = 1029;
    std::vector<float> h_ho(n_ho), h_ho_back(n_ho);
    for (int i = 0; i < n_ho; ++i) h_ho[i] = nd(rng);
    float* d_ho = nullptr; uint16_t* d_hb = nullptr;
    CK(cudaMalloc(&d_ho, n_ho * 4)); CK(cudaMalloc(&d_hb, n_ho * 2));
    CK(cudaMemcpy(d_ho, h_ho.data(), n_ho * 4, cudaMemcpyHostToDevice));
    bool aux_ok = try_handoff_pack_bf16(d_ho, d_hb, n_ho, nullptr) &&
                  try_handoff_unpack_bf16(d_hb, d_ho, n_ho, nullptr);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(h_ho_back.data(), d_ho, n_ho * 4, cudaMemcpyDeviceToHost));
    for (int i = 0; i < n_ho; ++i) {
        if (std::abs(h_ho_back[i] - bf16_bits_to_f32_h(f32_to_bf16_bits_h(h_ho[i]))) > 0.0f) aux_ok = false;
    }
    CK(cudaFree(d_ho)); CK(cudaFree(d_hb));

    // GDN K_GRP=128 parity (FP32)
    const int gt = 4, gh = 2, gd = 64;
    std::vector<float> hq(gt * gh * gd), hk(gt * gh * gd), hv(gt * gh * gd), hg(gt * gh, -0.1f), hbt(gt * gh, 0.5f);
    for (auto& v : hq) v = nd(rng) * 0.2f;
    for (auto& v : hk) v = nd(rng) * 0.2f;
    for (auto& v : hv) v = nd(rng) * 0.2f;
    std::vector<float> ref_S(gh * gd * gd, 0.0f), ref_go(gt * gh * gd, 0.0f);
    for (int h = 0; h < gh; ++h) {
        for (int t = 0; t < gt; ++t) {
            const float dec = std::exp(hg[t * gh + h]);
            const float b = hbt[t * gh + h];
            for (int d = 0; d < gd; ++d) {
                float vp = 0.0f;
                for (int k_i = 0; k_i < gd; ++k_i) vp += ref_S[(h * gd + k_i) * gd + d] * dec * hk[(t * gh + h) * gd + k_i];
                const float delta = b * (hv[(t * gh + h) * gd + d] - vp);
                float o = 0.0f;
                for (int k_i = 0; k_i < gd; ++k_i) {
                    float sn = ref_S[(h * gd + k_i) * gd + d] * dec + hk[(t * gh + h) * gd + k_i] * delta;
                    ref_S[(h * gd + k_i) * gd + d] = sn;
                    o += sn * hq[(t * gh + h) * gd + k_i];
                }
                ref_go[(t * gh + h) * gd + d] = o;
            }
        }
    }
    float *dq = nullptr, *dk = nullptr, *dv = nullptr, *dg = nullptr, *db = nullptr, *ds = nullptr, *dout = nullptr;
    CK(cudaMalloc(&dq, hq.size() * 4)); CK(cudaMalloc(&dk, hk.size() * 4)); CK(cudaMalloc(&dv, hv.size() * 4));
    CK(cudaMalloc(&dg, hg.size() * 4)); CK(cudaMalloc(&db, hbt.size() * 4));
    CK(cudaMalloc(&ds, ref_S.size() * 4)); CK(cudaMalloc(&dout, ref_go.size() * 4));
    CK(cudaMemcpy(dq, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dk, hk.data(), hk.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dv, hv.data(), hv.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dg, hg.data(), hg.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(db, hbt.data(), hbt.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemset(ds, 0, ref_S.size() * 4));
    aux_ok = aux_ok && try_gdn_kgrp128_prefill(dq, dk, dv, dg, db, ds, dout, gt, gh, gd, false, nullptr);
    CK(cudaDeviceSynchronize());
    std::vector<float> got_go(ref_go.size());
    CK(cudaMemcpy(got_go.data(), dout, got_go.size() * 4, cudaMemcpyDeviceToHost));
    double gdn_err = 0.0;
    for (size_t i = 0; i < ref_go.size(); ++i) gdn_err = std::max(gdn_err, std::abs(static_cast<double>(got_go[i]) - ref_go[i]));
    aux_ok = aux_ok && gdn_err < 1e-5;
    std::printf("[Handoff BF16 + GDN K_GRP=128] gdn_max_abs=%.3e -> %s\n", gdn_err, aux_ok ? "PASS" : "FAIL");
    CK(cudaFree(dq)); CK(cudaFree(dk)); CK(cudaFree(dv)); CK(cudaFree(dg)); CK(cudaFree(db)); CK(cudaFree(ds)); CK(cudaFree(dout));

    // 4. QSA Select / Prompt Attn / Decode Attn + HC Wide Fused + Batch Meta (ping-pong & slot table) + PLE sm_89 gate
    const int qt = 3, qkv = 16, qtop = 4, qhd = 32, qh = 2, qkvh = 1;
    std::vector<float> h_qi(qt * 128), h_ki(qkv * 128);
    for (auto& v : h_qi) v = nd(rng) * 0.25f;
    for (auto& v : h_ki) v = nd(rng) * 0.25f;
    float *d_qi = nullptr, *d_ki = nullptr;
    int32_t* d_qtop = nullptr;
    CK(cudaMalloc(&d_qi, h_qi.size() * 4));
    CK(cudaMalloc(&d_ki, h_ki.size() * 4));
    CK(cudaMalloc(&d_qtop, qt * qtop * 4));
    CK(cudaMemcpy(d_qi, h_qi.data(), h_qi.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ki, h_ki.data(), h_ki.size() * 4, cudaMemcpyHostToDevice));
#ifdef STRATA_AGX_BUILD_EXPERIMENTAL_KERNELS
    bool qsa_ok = try_qsa_select_agx(d_qi, d_ki, d_qtop, qt, qkv, qtop, false, nullptr);
#else
    bool qsa_ok = true;
    std::vector<int32_t> h_qtop_init(qt * qtop);
    for (int t_i = 0; t_i < qt; ++t_i) {
        for (int k_i = 0; k_i < qtop; ++k_i) h_qtop_init[t_i * qtop + k_i] = k_i;
    }
    CK(cudaMemcpy(d_qtop, h_qtop_init.data(), h_qtop_init.size() * 4, cudaMemcpyHostToDevice));
#endif
    std::vector<float> h_qq(qt * qh * qhd, 0.2f), h_qk(qkv * qkvh * qhd, 0.1f), h_qv(qkv * qkvh * qhd, 0.3f);
    float *d_qq = nullptr, *d_qk = nullptr, *d_qv = nullptr, *d_qo = nullptr;
    CK(cudaMalloc(&d_qq, h_qq.size() * 4)); CK(cudaMalloc(&d_qk, h_qk.size() * 4));
    CK(cudaMalloc(&d_qv, h_qv.size() * 4)); CK(cudaMalloc(&d_qo, h_qq.size() * 4));
    CK(cudaMemcpy(d_qq, h_qq.data(), h_qq.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_qk, h_qk.data(), h_qk.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_qv, h_qv.data(), h_qv.size() * 4, cudaMemcpyHostToDevice));
    qsa_ok = qsa_ok && try_qsa_prompt_attn_agx(d_qq, d_qk, d_qv, d_qtop, d_qo, qt, qh, qkvh, qhd, qtop, nullptr);
    qsa_ok = qsa_ok && try_qsa_decode_attn_agx(d_qq, d_qk, d_qv, d_qtop, nullptr, d_qo, 1, qh, qkvh, qhd, qtop, 0, nullptr);
    // HC_WIDE_FUSED (rows=5, cols=64, n_streams=4): out[r, c] = sum_s w[r, s] * x[r, s*cols + c]
    std::vector<float> h_hcx(5 * 4 * 64, 0.5f), h_hcw(5 * 4, 0.25f), h_hco(5 * 64, 0.0f);
    float *d_hcx = nullptr, *d_hcw = nullptr, *d_hco = nullptr;
    CK(cudaMalloc(&d_hcx, h_hcx.size() * 4)); CK(cudaMalloc(&d_hcw, h_hcw.size() * 4)); CK(cudaMalloc(&d_hco, h_hco.size() * 4));
    CK(cudaMemcpy(d_hcx, h_hcx.data(), h_hcx.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_hcw, h_hcw.data(), h_hcw.size() * 4, cudaMemcpyHostToDevice));
    qsa_ok = qsa_ok && try_hc_wide_fused_agx(d_hcx, d_hcw, d_hco, 5, 64, 4, nullptr);
    // Batch meta kernels (GDN ping-pong parity flip + QSA slot table update) — opt-in experimental TU
#ifdef STRATA_AGX_BUILD_EXPERIMENTAL_KERNELS
    uint8_t* d_pp = nullptr; int32_t *d_sl = nullptr, *d_st = nullptr, *d_ns = nullptr;
    CK(cudaMalloc(&d_pp, 8)); CK(cudaMemset(d_pp, 0, 8));
    CK(cudaMalloc(&d_sl, 4 * 4)); CK(cudaMalloc(&d_st, 8 * 4)); CK(cudaMalloc(&d_ns, 4 * 4));
    int32_t h_sl[4] = {1, 3, 5, 7}, h_ns[4] = {10, 20, 30, 40};
    CK(cudaMemcpy(d_sl, h_sl, 16, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ns, h_ns, 16, cudaMemcpyHostToDevice));
    qsa_ok = qsa_ok && gdn_pingpong_commit_parity_agx(d_pp, d_sl, 4, nullptr);
    qsa_ok = qsa_ok && qsa_slot_table_update_agx(d_st, d_sl, d_ns, 4, nullptr);
#endif
    // Verify PLE 24-CTA sm_89+ gate returns false cleanly on sm_86
    qsa_ok = qsa_ok && !try_ple_postops_24cta_sm89(d_hcx, d_hcw, d_hcw, d_hco, 1, 64, 86, nullptr);
    // Regression checks for native 2-CTA dispatch & dm16 guard:
    // (a) Signed IQ pairs return true from native_supported(), while unsupported types (e.g., Q8_0) return false;
    // (b) try_moe_prefill_dm16_native() NEVER writes FP16 when caller passed dm16_want == false.
    set_env_portable("STRATA_PF_MOE_I8_2CTA", "1");
    qsa_ok = qsa_ok && moe_prefill_i8_2cta_native_supported(static_cast<int>(strata::quant::Type::IQ3_S),
                                                            static_cast<int>(strata::quant::Type::IQ3_S));
    qsa_ok = qsa_ok && !moe_prefill_i8_2cta_native_supported(static_cast<int>(strata::quant::Type::Q8_0),
                                                             static_cast<int>(strata::quant::Type::Q8_0));
    AgxMoeNativeArgs dm16_guard_args{};
    dm16_guard_args.dm16_want = false;
    qsa_ok = qsa_ok && !try_moe_prefill_dm16_native(dm16_guard_args);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(h_hco.data(), d_hco, h_hco.size() * 4, cudaMemcpyDeviceToHost));
    for (float v : h_hco) if (std::abs(v - 0.5f) > 1e-5f) qsa_ok = false;
    std::vector<float> h_qo(h_qq.size(), 0.0f);
    CK(cudaMemcpy(h_qo.data(), d_qo, h_qo.size() * 4, cudaMemcpyDeviceToHost));
    for (int i = 0; i < qh * qhd; ++i) if (std::abs(h_qo[i] - 0.3f) > 1e-5f) qsa_ok = false;
#ifdef STRATA_AGX_BUILD_EXPERIMENTAL_KERNELS
    uint8_t h_pp[8] = {}; int32_t h_st[8] = {};
    CK(cudaMemcpy(h_pp, d_pp, 8, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_st, d_st, 32, cudaMemcpyDeviceToHost));
    // d_sl[0] == 1 -> flips parity_bits[0..3] to 1, leaves parity_bits[4..7] untouched (0)
    if (h_pp[0] != 1 || h_pp[3] != 1 || h_pp[4] != 0 || h_st[3] != 20 || h_st[7] != 40) qsa_ok = false;
    CK(cudaFree(d_pp)); CK(cudaFree(d_sl)); CK(cudaFree(d_st)); CK(cudaFree(d_ns));
#endif
    std::printf("[QSA Select/Prompt/Decode + HC_WIDE + BatchMeta + sm89 PLE gate] -> %s\n", qsa_ok ? "PASS" : "FAIL");

    CK(cudaFree(d_qi)); CK(cudaFree(d_ki)); CK(cudaFree(d_qtop));
    CK(cudaFree(d_qq)); CK(cudaFree(d_qk)); CK(cudaFree(d_qv)); CK(cudaFree(d_qo));
    CK(cudaFree(d_hcx)); CK(cudaFree(d_hcw)); CK(cudaFree(d_hco));

    return ple_ok && top_ok && aux_ok && qsa_ok;
}

// Reference IEEE gate_attn kernel matching upstream engine/src/prefill/kernels.cu:4228
// (hf(a[i] * (1.0f / (1.0f + expf(-gate))))) even when this test TU compiles with -use_fast_math.
__global__ void ref_qsa_gate_attn_ieee_kernel(const float* __restrict__ a,
                                              const float* __restrict__ qf,
                                              uint16_t* __restrict__ o16,
                                              int64_t n,
                                              int n_head,
                                              int hd,
                                              int64_t ld16) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t row_w = static_cast<int64_t>(n_head) * hd;
    const int64_t qi = i / row_w;
    const int64_t rem = i % row_w;
    const int64_t h = rem / hd;
    const int64_t d = rem % hd;
    const float gate = qf[(qi * n_head + h) * (2 * hd) + hd + d];
    const float sig = __fdiv_rn(1.0f, __fadd_rn(1.0f, __nv_expf(-gate)));
    o16[qi * ld16 + rem] = __half_as_ushort(__float2half_rn(__fmul_rn(a[i], sig)));
}

bool test_track_a5_prefill_kernels() {
    std::mt19937 rng(20261225u);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    bool ok = true;

    // 1. Producer-fused gr_mix_r -> canonical 80 B/64-elem Q8_1 parity (T=17 odd tail)
    {
        constexpr int T = 17;
        constexpr int HC = static_cast<int>(strata::core::kCompiledGeometry.hc);
        constexpr int D = HC * kEmbd;
        std::vector<float> h_R(T * D), h_rs(T * HC), h_wn(D), h_g(T * D);
        for (auto& v : h_R) v = nd(rng);
        for (auto& v : h_rs) v = 0.5f + std::abs(nd(rng));
        for (auto& v : h_wn) v = 0.8f + 0.2f * nd(rng);
        for (auto& v : h_g) v = nd(rng);

        std::vector<float> ref_m(T * kEmbd, 0.0f);
        for (int t = 0; t < T; ++t) {
            for (int d = 0; d < kEmbd; ++d) {
                float s = 0.0f;
                for (int c = 0; c < HC; ++c) {
                    const int j = t * D + c * kEmbd + d;
                    const float x = h_R[j] * h_rs[t * HC + c] * h_wn[c * kEmbd + d];
                    const float sg = 1.0f / (1.0f + std::exp(-h_g[j]));
                    s += x * sg;
                }
                ref_m[t * kEmbd + d] = s / static_cast<float>(HC);
            }
        }

        float *d_R = nullptr, *d_rs = nullptr, *d_wn = nullptr, *d_g = nullptr, *d_m = nullptr;
        uint16_t *d_bf = nullptr, *d_h = nullptr;
        uint8_t* d_xa = nullptr;
        const size_t xa_bytes = static_cast<size_t>(T) * (kEmbd / 64) * 80u;
        CK(cudaMalloc(&d_R, h_R.size() * 4)); CK(cudaMalloc(&d_rs, h_rs.size() * 4));
        CK(cudaMalloc(&d_wn, h_wn.size() * 4)); CK(cudaMalloc(&d_g, h_g.size() * 4));
        CK(cudaMalloc(&d_m, ref_m.size() * 4)); CK(cudaMalloc(&d_bf, ref_m.size() * 2));
        CK(cudaMalloc(&d_h, ref_m.size() * 2)); CK(cudaMalloc(&d_xa, xa_bytes));
        CK(cudaMemcpy(d_R, h_R.data(), h_R.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_rs, h_rs.data(), h_rs.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_wn, h_wn.data(), h_wn.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_g, h_g.data(), h_g.size() * 4, cudaMemcpyHostToDevice));

        const bool ran = try_gr_mix_r_to_q8_nat80_agx(d_R, d_rs, d_wn, d_g, d_m, d_bf, d_h, d_xa, T, nullptr);
        CK(cudaDeviceSynchronize());
        std::vector<float> got_m(ref_m.size());
        std::vector<uint8_t> got_xa(xa_bytes);
        CK(cudaMemcpy(got_m.data(), d_m, got_m.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(got_xa.data(), d_xa, xa_bytes, cudaMemcpyDeviceToHost));

        double max_m_err = 0.0, max_q_err = 0.0;
        for (size_t i = 0; i < ref_m.size(); ++i) max_m_err = std::max(max_m_err, std::abs(static_cast<double>(got_m[i]) - ref_m[i]));
        for (int b = 0; b < T * (kEmbd / 64); ++b) {
            const uint8_t* blk = got_xa.data() + static_cast<size_t>(b) * 80u;
            float meta[4];
            std::memcpy(meta, blk + 64, 16);
            int s0 = 0, s1 = 0;
            for (int j = 0; j < 32; ++j) {
                const int8_t q0 = static_cast<int8_t>(blk[j]);
                const int8_t q1 = static_cast<int8_t>(blk[32 + j]);
                s0 += q0; s1 += q1;
                max_q_err = std::max(max_q_err, std::abs(static_cast<double>(q0) * meta[0] - ref_m[b * 64 + j]));
                max_q_err = std::max(max_q_err, std::abs(static_cast<double>(q1) * meta[1] - ref_m[b * 64 + 32 + j]));
            }
            if (static_cast<int>(meta[2]) != s0 || static_cast<int>(meta[3]) != s1) ok = false;
        }
        const bool pass1 = ran && max_m_err < 1e-5 && max_q_err < 0.025;
        ok = ok && pass1;
        std::printf("[Fused gr_mix_r->Q8_1] max_f32=%.3e max_q8=%.3e -> %s\n", max_m_err, max_q_err, pass1 ? "PASS" : "FAIL");
        CK(cudaFree(d_R)); CK(cudaFree(d_rs)); CK(cudaFree(d_wn)); CK(cudaFree(d_g));
        CK(cudaFree(d_m)); CK(cudaFree(d_bf)); CK(cudaFree(d_h)); CK(cudaFree(d_xa));
    }

    // 2. QSA Q4_0 Prompt Attention + in-epilogue FWHT-256 + sigmoid gate parity (odd n_q=5, n_kv=37)
    {
        const auto s = strata::kernels::qsa_real_shapes();
        constexpr int n_q = 5, n_kv = 37, cap = 64, n_pages = 16;
        const int n_head = static_cast<int>(s.n_head);
        const int n_kv_h = static_cast<int>(s.n_head_kv);
        const int hd = static_cast<int>(s.head_dim);
        const int pg_sz = static_cast<int>(s.page_size);
        const int q4_row_b = (hd / 32) * 18;

        std::vector<float> h_q(n_q * n_head * hd), h_qf(n_q * n_head * 2 * hd);
        for (auto& v : h_q) v = nd(rng) * 0.4f;
        for (auto& v : h_qf) v = nd(rng) * 0.5f;
        std::vector<int32_t> h_pt(n_pages);
        for (int i = 0; i < n_pages; ++i) h_pt[i] = n_pages - 1 - i;  // reversed page table.
        std::vector<int32_t> h_ids(n_q * cap, 0);
        std::vector<int32_t> h_steps(n_q * strata::kernels::kStepCount, 0);
        for (int qi = 0; qi < n_q; ++qi) {
            const int w = std::min(n_kv, 19 + qi * 4);
            h_steps[qi * strata::kernels::kStepCount + strata::kernels::kStepWidth] = w;
            for (int c = 0; c < w; ++c) h_ids[qi * cap + c] = c;
        }
        const int total_rows = n_pages * n_kv_h * pg_sz;
        std::vector<uint8_t> h_kq4(static_cast<size_t>(total_rows) * q4_row_b, 0u);
        std::vector<uint8_t> h_vq4(static_cast<size_t>(total_rows) * q4_row_b, 0u);
        std::uniform_int_distribution<int> u8(0, 255);
        for (int r = 0; r < total_rows; ++r) {
            for (int b = 0; b < hd / 32; ++b) {
                uint8_t* kp = h_kq4.data() + static_cast<size_t>(r) * q4_row_b + b * 18;
                uint8_t* vp = h_vq4.data() + static_cast<size_t>(r) * q4_row_b + b * 18;
                uint16_t dk = f32_to_f16_bits(nd(rng) * 0.05f), dv = f32_to_f16_bits(nd(rng) * 0.05f);
                std::memcpy(kp, &dk, 2); std::memcpy(vp, &dv, 2);
                for (int j = 0; j < 16; ++j) { kp[2 + j] = static_cast<uint8_t>(u8(rng)); vp[2 + j] = static_cast<uint8_t>(u8(rng)); }
            }
        }

        // Host FP32 reference: q4_0 dequant + softmax + orthonormal FWHT-256 + sigmoid(gate) -> FP16.
        auto deq_q4_row = [&](const uint8_t* pool, int cell, int kvh, float* dst) {
            const int r = (h_pt[cell / pg_sz] * n_kv_h + kvh) * pg_sz + (cell % pg_sz);
            const uint8_t* row = pool + static_cast<size_t>(r) * q4_row_b;
            for (int b = 0; b < hd / 32; ++b) {
                uint16_t db = 0; std::memcpy(&db, row + b * 18, 2);
                const float d = f16_bits_to_f32(db);
                for (int j = 0; j < 16; ++j) {
                    const uint8_t byte = row[b * 18 + 2 + j];
                    dst[b * 32 + j] = static_cast<float>(static_cast<int>(byte & 0xF) - 8) * d;
                    dst[b * 32 + 16 + j] = static_cast<float>(static_cast<int>(byte >> 4) - 8) * d;
                }
            }
        };
        auto fwht256_host = [](std::vector<float>& v) {
            for (float& x : v) x *= (1.0f / 16.0f);
            for (int len = 1; len < 256; len <<= 1) {
                for (int i = 0; i < 256; i += 2 * len) {
                    for (int j = 0; j < len; ++j) {
                        const float a = v[i + j], b = v[i + j + len];
                        v[i + j] = a + b; v[i + j + len] = a - b;
                    }
                }
            }
        };
        const float sc = 1.0f / std::sqrt(static_cast<float>(hd));
        std::vector<float> ref_o(n_q * n_head * hd, 0.0f);
        std::vector<float> kr(hd), vr(hd), out_v(hd);
        for (int qi = 0; qi < n_q; ++qi) {
            const int w = h_steps[qi * strata::kernels::kStepCount + strata::kernels::kStepWidth];
            for (int h = 0; h < n_head; ++h) {
                const int kvh = h / (n_head / n_kv_h);
                const float* qr = h_q.data() + (qi * n_head + h) * hd;
                std::vector<double> scores(w);
                double mx = -1e30;
                for (int c = 0; c < w; ++c) {
                    deq_q4_row(h_kq4.data(), h_ids[qi * cap + c], kvh, kr.data());
                    double dot = 0.0;
                    for (int d = 0; d < hd; ++d) dot += static_cast<double>(qr[d]) * kr[d];
                    scores[c] = dot * sc;
                    mx = std::max(mx, scores[c]);
                }
                double sum = 0.0;
                std::fill(out_v.begin(), out_v.end(), 0.0f);
                for (int c = 0; c < w; ++c) {
                    const double p = std::exp(scores[c] - mx);
                    sum += p;
                    deq_q4_row(h_vq4.data(), h_ids[qi * cap + c], kvh, vr.data());
                    for (int d = 0; d < hd; ++d) out_v[d] += static_cast<float>(p * vr[d]);
                }
                for (int d = 0; d < hd; ++d) out_v[d] = static_cast<float>(out_v[d] / sum);
                fwht256_host(out_v);
                const float* gf = h_qf.data() + (qi * n_head + h) * 2 * hd + hd;
                for (int d = 0; d < hd; ++d) {
                    const float sg = 1.0f / (1.0f + std::exp(-gf[d]));
                    ref_o[(qi * n_head + h) * hd + d] = f16_bits_to_f32(f32_to_f16_bits(out_v[d] * sg));
                }
            }
        }

        float *d_q = nullptr, *d_qf = nullptr;
        uint8_t *d_kq4 = nullptr, *d_vq4 = nullptr;
        int32_t *d_pt = nullptr, *d_ids = nullptr, *d_st = nullptr;
        uint16_t* d_o16 = nullptr;
        CK(cudaMalloc(&d_q, h_q.size() * 4)); CK(cudaMalloc(&d_qf, h_qf.size() * 4));
        CK(cudaMalloc(&d_kq4, h_kq4.size())); CK(cudaMalloc(&d_vq4, h_vq4.size()));
        CK(cudaMalloc(&d_pt, h_pt.size() * 4)); CK(cudaMalloc(&d_ids, h_ids.size() * 4));
        CK(cudaMalloc(&d_st, h_steps.size() * 4)); CK(cudaMalloc(&d_o16, ref_o.size() * 2));
        CK(cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_qf, h_qf.data(), h_qf.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_kq4, h_kq4.data(), h_kq4.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_vq4, h_vq4.data(), h_vq4.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_st, h_steps.data(), h_steps.size() * 4, cudaMemcpyHostToDevice));

        strata::kernels::QsaAttnPools pools{};
        pools.k_q4 = d_kq4;
        pools.v_q4 = d_vq4;
        pools.page_table = d_pt;
        const bool ran = try_qsa_prompt_attn_gated_agx(d_q, pools, d_ids, d_st, cap, s, d_qf, d_o16,
                                                       n_head * hd, n_q, /*rot_out=*/true, nullptr);
        CK(cudaDeviceSynchronize());
        std::vector<uint16_t> got_o16(ref_o.size());
        CK(cudaMemcpy(got_o16.data(), d_o16, got_o16.size() * 2, cudaMemcpyDeviceToHost));
        double max_abs = 0.0;
        for (size_t i = 0; i < ref_o.size(); ++i) {
            max_abs = std::max(max_abs, std::abs(static_cast<double>(f16_bits_to_f32(got_o16[i])) - ref_o[i]));
        }
        const bool pass2 = ran && max_abs < 5e-3;
        ok = ok && pass2;
        std::printf("[Fused QSA Q4_0 + FWHT256 + Gate Epilogue] max_abs=%.3e -> %s\n", max_abs, pass2 ? "PASS" : "FAIL");
        CK(cudaFree(d_q)); CK(cudaFree(d_qf)); CK(cudaFree(d_kq4)); CK(cudaFree(d_vq4));
        CK(cudaFree(d_pt)); CK(cudaFree(d_ids)); CK(cudaFree(d_st)); CK(cudaFree(d_o16));
    }

    // 3. Mandatory Anti-Self-Clone GPU-vs-GPU 0-ULP (memcmp == 0) parity against LIVE upstream
    //    strata::kernels::qsa_prompt_attn_batch + fwht256_inplace_cuda + exact IEEE gate_attn
    //    across Qwen4 shapes, multi-chunk (>64) & odd tails, padded ld16, rot_out=true/false, and dual canaries.
    {
        const auto s = strata::kernels::qsa_real_shapes();
        const int n_head = static_cast<int>(s.n_head);
        const int n_kv_h = static_cast<int>(s.n_head_kv);
        const int hd = static_cast<int>(s.head_dim);
        const int pg_sz = static_cast<int>(s.page_size);
        const int q4_row_b = (hd / 32) * 18;

        struct QsaCase {
            const char* name;
            int n_q;
            int n_kv;
            int cap;
            int n_pages;
            int ld_pad;
            bool rot_out;
        };
        const QsaCase cases[] = {
            {"Q4_0 rot=1 odd(5x37)",            5,  37,  64, 16,  0, true},
            {"Q4_0 rot=1 multichunk(19x97)",   19,  97, 128, 32, 64, true},
            {"Q4_0 rot=1 boundary32(17x33)",   17,  33,  64, 16,  0, true},
            {"Q4_0 rot=1 deep205(65x205)",     65, 205, 256, 64, 64, true},
            {"Q4_0 rot=0 odd(7x69)",            7,  69,  96, 24,  0, false},
            {"Q4_0 rot=1 edge(1x1)",            1,   1,  32,  8,  0, true},
        };

        auto run_case = [&](const QsaCase& tc, unsigned seed) -> bool {
            std::mt19937 crng(seed);
            std::normal_distribution<float> cnd(0.0f, 1.0f);
            std::uniform_int_distribution<int> cu8(0, 255);

            const int ld16 = n_head * hd + tc.ld_pad;
            std::vector<float> h_q(static_cast<size_t>(tc.n_q) * n_head * hd);
            std::vector<float> h_qf(static_cast<size_t>(tc.n_q) * n_head * 2 * hd);
            for (auto& v : h_q) v = cnd(crng) * 0.45f;
            // Inject real-Qwen4-like peaky Q outliers so CH=32 softmax & Ozaki hi/lo parity are genuinely stressed.
            for (int qi = 0; qi < tc.n_q; qi += 3) {
                for (int d = 0; d < 16 && d < hd; ++d) {
                    h_q[static_cast<size_t>(qi) * n_head * hd + d] *= 8.0f;
                }
            }
            for (size_t i = 0; i < h_qf.size(); ++i) h_qf[i] = cnd(crng) * 2.5f;
            // Inject exact boundary gates (0, +/-1e-6, +/-12, +/-40) to stress expf/div rounding.
            const float edge_gates[] = {0.0f, -0.0f, 1e-6f, -1e-6f, 0.5f, -0.5f, 4.0f, -4.0f, 12.0f, -12.0f, 40.0f, -40.0f};
            for (int qi = 0; qi < tc.n_q; ++qi) {
                for (int h = 0; h < n_head; ++h) {
                    float* g = h_qf.data() + (static_cast<size_t>(qi) * n_head + h) * 2 * hd + hd;
                    for (int k = 0; k < 12 && k < hd; ++k) g[k] = edge_gates[(k + qi + h) % 12];
                }
            }

            std::vector<int32_t> h_pt(tc.n_pages);
            for (int i = 0; i < tc.n_pages; ++i) h_pt[i] = tc.n_pages - 1 - i;
            std::vector<int32_t> h_ids(static_cast<size_t>(tc.n_q) * tc.cap, 0);
            std::vector<int32_t> h_steps(static_cast<size_t>(tc.n_q) * strata::kernels::kStepCount, 0);
            for (int qi = 0; qi < tc.n_q; ++qi) {
                int w = 1;
                if (tc.n_kv > 1) {
                    // Explicitly hit CH=32 boundaries (1, 15, 16, 17, 31, 32, 33, 48, 64, 65, n_kv) on deep cases.
                    static const int kEdgeW[] = {1, 2, 15, 16, 17, 31, 32, 33, 47, 48, 49, 64, 65, 97, 128, 129};
                    if (tc.n_q >= 16 && qi < static_cast<int>(sizeof(kEdgeW) / sizeof(kEdgeW[0]))) {
                        w = std::min(tc.n_kv, kEdgeW[qi]);
                    } else {
                        w = std::max(1, std::min(tc.n_kv, tc.n_kv - ((qi * 7) % std::min(tc.n_kv, 29))));
                    }
                }
                h_steps[static_cast<size_t>(qi) * strata::kernels::kStepCount + strata::kernels::kStepWidth] = w;
                for (int c = 0; c < w; ++c) h_ids[static_cast<size_t>(qi) * tc.cap + c] = (c * 13 + qi) % tc.n_kv;
            }
            const int total_rows = tc.n_pages * n_kv_h * pg_sz;
            std::vector<uint8_t> h_kq4(static_cast<size_t>(total_rows) * q4_row_b, 0u);
            std::vector<uint8_t> h_vq4(static_cast<size_t>(total_rows) * q4_row_b, 0u);
            for (int r = 0; r < total_rows; ++r) {
                for (int b = 0; b < hd / 32; ++b) {
                    uint8_t* kp = h_kq4.data() + static_cast<size_t>(r) * q4_row_b + b * 18;
                    uint8_t* vp = h_vq4.data() + static_cast<size_t>(r) * q4_row_b + b * 18;
                    const uint16_t dk = f32_to_f16_bits(cnd(crng) * 0.06f);
                    const uint16_t dv = f32_to_f16_bits(cnd(crng) * 0.06f);
                    std::memcpy(kp, &dk, 2);
                    std::memcpy(vp, &dv, 2);
                    for (int j = 0; j < 16; ++j) {
                        kp[2 + j] = static_cast<uint8_t>(cu8(crng));
                        vp[2 + j] = static_cast<uint8_t>(cu8(crng));
                    }
                }
            }

            constexpr size_t kCanaryBytes = 4096u;
            constexpr uint16_t kPadSentinel = 0xBEEFu;
            const size_t o16_elems = static_cast<size_t>(tc.n_q) * ld16;
            const size_t o16_bytes = o16_elems * sizeof(uint16_t);
            std::vector<uint16_t> h_init(o16_elems, kPadSentinel);
            std::vector<uint8_t> h_pre(kCanaryBytes, 0xA5u), h_post(kCanaryBytes, 0x5Au);

            float *d_q = nullptr, *d_qf = nullptr, *d_attn_up = nullptr;
            uint8_t *d_kq4 = nullptr, *d_vq4 = nullptr;
            int32_t *d_pt = nullptr, *d_ids = nullptr, *d_st = nullptr;
            uint8_t *d_o16_agx_raw = nullptr;
            uint16_t *d_o16_up = nullptr;
            CK(cudaMalloc(&d_q, h_q.size() * 4));
            CK(cudaMalloc(&d_qf, h_qf.size() * 4));
            CK(cudaMalloc(&d_attn_up, h_q.size() * 4));
            CK(cudaMalloc(&d_kq4, h_kq4.size()));
            CK(cudaMalloc(&d_vq4, h_vq4.size()));
            CK(cudaMalloc(&d_pt, h_pt.size() * 4));
            CK(cudaMalloc(&d_ids, h_ids.size() * 4));
            CK(cudaMalloc(&d_st, h_steps.size() * 4));
            CK(cudaMalloc(&d_o16_agx_raw, o16_bytes + 2 * kCanaryBytes));
            CK(cudaMalloc(&d_o16_up, o16_bytes));

            uint16_t* d_o16_agx = reinterpret_cast<uint16_t*>(d_o16_agx_raw + kCanaryBytes);
            CK(cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_qf, h_qf.data(), h_qf.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_kq4, h_kq4.data(), h_kq4.size(), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_vq4, h_vq4.data(), h_vq4.size(), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_st, h_steps.data(), h_steps.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_o16_agx_raw, h_pre.data(), kCanaryBytes, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_o16_agx, h_init.data(), o16_bytes, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_o16_agx_raw + kCanaryBytes + o16_bytes, h_post.data(), kCanaryBytes, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_o16_up, h_init.data(), o16_bytes, cudaMemcpyHostToDevice));

            strata::kernels::QsaAttnPools pools{};
            pools.k_q4 = d_kq4;
            pools.v_q4 = d_vq4;
            pools.page_table = d_pt;

            // Live upstream path: qsa_prompt_attn_batch -> optional fwht256_inplace_cuda -> exact IEEE gate_attn.
            const bool up_ok = strata::kernels::qsa_prompt_attn_batch(
                d_q, pools, d_ids, d_st, tc.cap, s, d_attn_up, tc.n_q, nullptr);
            if (up_ok && tc.rot_out) {
                strata::kernels::fwht256_inplace_cuda(d_attn_up, static_cast<int64_t>(tc.n_q) * n_head, nullptr);
            }
            const int64_t n_elem = static_cast<int64_t>(tc.n_q) * n_head * hd;
            ref_qsa_gate_attn_ieee_kernel<<<static_cast<unsigned>((n_elem + 255) / 256), 256>>>(
                d_attn_up, d_qf, d_o16_up, n_elem, n_head, hd, ld16);
            CK(cudaGetLastError());

            // AGX fused epilogue path:
            const bool agx_ok = try_qsa_prompt_attn_gated_agx(
                d_q, pools, d_ids, d_st, tc.cap, s, d_qf, d_o16_agx, ld16, tc.n_q, tc.rot_out, nullptr);
            CK(cudaDeviceSynchronize());

            std::vector<uint16_t> got_agx(o16_elems), got_up(o16_elems);
            std::vector<uint8_t> chk_pre(kCanaryBytes), chk_post(kCanaryBytes);
            CK(cudaMemcpy(got_agx.data(), d_o16_agx, o16_bytes, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(got_up.data(), d_o16_up, o16_bytes, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(chk_pre.data(), d_o16_agx_raw, kCanaryBytes, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(chk_post.data(), d_o16_agx_raw + kCanaryBytes + o16_bytes, kCanaryBytes, cudaMemcpyDeviceToHost));

            size_t diff_elems = 0;
            int max_ulp = 0;
            for (size_t i = 0; i < o16_elems; ++i) {
                if (got_agx[i] != got_up[i]) {
                    ++diff_elems;
                    max_ulp = std::max(max_ulp, std::abs(static_cast<int>(got_agx[i]) - static_cast<int>(got_up[i])));
                }
            }
            const bool memcmp_zero = (std::memcmp(got_agx.data(), got_up.data(), o16_bytes) == 0);
            const bool canaries_ok = (chk_pre == h_pre && chk_post == h_post);
            bool pass = up_ok && agx_ok && memcmp_zero && canaries_ok && diff_elems == 0;
            std::printf("[QSA Gate Epilogue GPU-vs-GPU 0-ULP %s] memcmp=%d diffs=%zu/%zu max_fp16_ulp=%d canaries=%s -> %s\n",
                        tc.name, memcmp_zero ? 0 : 1, diff_elems, o16_elems, max_ulp,
                        canaries_ok ? "OK" : "CORRUPT", pass ? "PASS" : "FAIL");

            // Q4_0 V3 warp-per-query transposed TC + FWHT-256 + gate epilogue:
            //   mode=1 (Ozaki CH=32 3-slot ring): MUST be 0-ULP bit-identical (memcmp == 0) to upstream.
            //   mode=2 (1-pass FP16 CH=32 3-slot ring): tight FP16 tolerance + exact pad/canary checks.
            for (int v3_mode : {1, 2}) {
                CK(cudaMemcpy(d_o16_agx_raw, h_pre.data(), kCanaryBytes, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(d_o16_agx, h_init.data(), o16_bytes, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(d_o16_agx_raw + kCanaryBytes + o16_bytes, h_post.data(), kCanaryBytes, cudaMemcpyHostToDevice));
                const bool v3_ok = try_qsa_prompt_attn_q4_v3_agx(
                    d_q, pools, d_ids, d_st, tc.cap, s, d_qf, d_o16_agx, ld16, tc.n_q, tc.rot_out, v3_mode, nullptr);
                CK(cudaDeviceSynchronize());
                CK(cudaMemcpy(got_agx.data(), d_o16_agx, o16_bytes, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(chk_pre.data(), d_o16_agx_raw, kCanaryBytes, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(chk_post.data(), d_o16_agx_raw + kCanaryBytes + o16_bytes, kCanaryBytes, cudaMemcpyDeviceToHost));
                double v3_max_abs = 0.0, v3_e2 = 0.0, v3_r2 = 0.0;
                size_t v3_diffs = 0;
                int v3_max_ulp = 0;
                bool pad_ok = true;
                for (int qi = 0; qi < tc.n_q; ++qi) {
                    for (int c = 0; c < ld16; ++c) {
                        const size_t idx = static_cast<size_t>(qi) * ld16 + c;
                        if (c >= n_head * hd) {
                            if (got_agx[idx] != kPadSentinel) pad_ok = false;
                        } else {
                            if (got_agx[idx] != got_up[idx]) {
                                ++v3_diffs;
                                v3_max_ulp = std::max(
                                    v3_max_ulp,
                                    std::abs(static_cast<int>(got_agx[idx]) - static_cast<int>(got_up[idx])));
                            }
                            const double a = static_cast<double>(f16_bits_to_f32(got_agx[idx]));
                            const double r = static_cast<double>(f16_bits_to_f32(got_up[idx]));
                            const double d = std::abs(a - r);
                            v3_max_abs = std::max(v3_max_abs, d);
                            v3_e2 += d * d;
                            v3_r2 += r * r;
                        }
                    }
                }
                const double v3_rel = std::sqrt(v3_e2 / std::max(v3_r2, 1e-30));
                const bool v3_can = (chk_pre == h_pre && chk_post == h_post);
                const bool v3_memcmp_zero = (std::memcmp(got_agx.data(), got_up.data(), o16_bytes) == 0);
                const bool v3_pass = (v3_mode == 1)
                    ? (v3_ok && v3_can && pad_ok && v3_memcmp_zero && v3_diffs == 0)
                    : (v3_ok && v3_can && pad_ok && (v3_max_abs <= 5e-3) && (v3_rel <= 1.5e-3));
                pass = pass && v3_pass;
                std::printf("[QSA Q4_0 V3 mode=%d %s] memcmp=%d diffs=%zu max_ulp=%d max_abs=%.3e rel_rms=%.3e pad=%d can=%s -> %s\n",
                            v3_mode, tc.name, v3_memcmp_zero ? 0 : 1, v3_diffs, v3_max_ulp,
                            v3_max_abs, v3_rel, int(pad_ok),
                            v3_can ? "OK" : "CORRUPT", v3_pass ? "PASS" : "FAIL");
            }

            CK(cudaFree(d_q)); CK(cudaFree(d_qf)); CK(cudaFree(d_attn_up));
            CK(cudaFree(d_kq4)); CK(cudaFree(d_vq4)); CK(cudaFree(d_pt));
            CK(cudaFree(d_ids)); CK(cudaFree(d_st)); CK(cudaFree(d_o16_agx_raw)); CK(cudaFree(d_o16_up));
            return pass;
        };

        for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
            ok = ok && run_case(cases[ci], 91901u + static_cast<unsigned>(ci) * 131u);
        }

        // Sentinel & unmapped-page stress: exercises valid_h0==0, valid_h1==0, full all-invalid CH=32
        // chunk, and page_table[pg]==-1 (verifying 0-ULP memcmp==0 vs try_qsa_prompt_attn_gated_agx + initcheck==0).
        {
            const int sn_q = 9, sn_kv = 65, scap = 96, sn_pages = 20, sld16 = n_head * hd + 64;
            std::mt19937 srng(99173u);
            std::normal_distribution<float> snd(0.0f, 1.0f);
            std::uniform_int_distribution<int> su8(0, 255);
            std::vector<float> h_q(static_cast<size_t>(sn_q) * n_head * hd);
            std::vector<float> h_qf(static_cast<size_t>(sn_q) * n_head * 2 * hd);
            for (auto& v : h_q) v = snd(srng) * 0.6f;
            for (auto& v : h_qf) v = snd(srng) * 2.0f;
            std::vector<int32_t> h_pt(sn_pages);
            for (int i = 0; i < sn_pages; ++i) h_pt[i] = (i == 3 || i == 7) ? -1 : (sn_pages - 1 - i);
            std::vector<int32_t> h_ids(static_cast<size_t>(sn_q) * scap, -1);
            std::vector<int32_t> h_steps(static_cast<size_t>(sn_q) * strata::kernels::kStepCount, 0);
            for (int qi = 0; qi < sn_q; ++qi) {
                const int w = (qi == 0) ? 0 : (qi == 1 ? 16 : (qi == 2 ? 32 : sn_kv));
                h_steps[static_cast<size_t>(qi) * strata::kernels::kStepCount + strata::kernels::kStepWidth] = w;
                for (int c = 0; c < w; ++c) {
                    if (qi == 3 && c < 16) h_ids[static_cast<size_t>(qi) * scap + c] = -1;            // valid_h0 == 0
                    else if (qi == 4 && c >= 16 && c < 32) h_ids[static_cast<size_t>(qi) * scap + c] = -1;  // valid_h1 == 0
                    else if (qi == 5 && c < 32) h_ids[static_cast<size_t>(qi) * scap + c] = -1;       // all-invalid chunk 0
                    else h_ids[static_cast<size_t>(qi) * scap + c] = (c * 5 + qi) % sn_kv;
                }
            }
            const int total_rows = sn_pages * n_kv_h * pg_sz;
            std::vector<uint8_t> h_kq4(static_cast<size_t>(total_rows) * q4_row_b, 0u);
            std::vector<uint8_t> h_vq4(static_cast<size_t>(total_rows) * q4_row_b, 0u);
            for (int r = 0; r < total_rows; ++r) {
                for (int b = 0; b < hd / 32; ++b) {
                    uint8_t* kp = h_kq4.data() + static_cast<size_t>(r) * q4_row_b + b * 18;
                    uint8_t* vp = h_vq4.data() + static_cast<size_t>(r) * q4_row_b + b * 18;
                    const uint16_t dk = f32_to_f16_bits(snd(srng) * 0.08f);
                    const uint16_t dv = f32_to_f16_bits(snd(srng) * 0.08f);
                    std::memcpy(kp, &dk, 2);
                    std::memcpy(vp, &dv, 2);
                    for (int j = 0; j < 16; ++j) {
                        kp[2 + j] = static_cast<uint8_t>(su8(srng));
                        vp[2 + j] = static_cast<uint8_t>(su8(srng));
                    }
                }
            }
            const size_t o_elems = static_cast<size_t>(sn_q) * sld16;
            const size_t o_bytes = o_elems * sizeof(uint16_t);
            std::vector<uint16_t> h_init(o_elems, 0xBEEFu);
            float *d_q = nullptr, *d_qf = nullptr;
            uint8_t *d_kq4 = nullptr, *d_vq4 = nullptr;
            int32_t *d_pt = nullptr, *d_ids = nullptr, *d_st = nullptr;
            uint16_t *d_o_ref = nullptr, *d_o_v3 = nullptr;
            CK(cudaMalloc(&d_q, h_q.size() * 4));
            CK(cudaMalloc(&d_qf, h_qf.size() * 4));
            CK(cudaMalloc(&d_kq4, h_kq4.size()));
            CK(cudaMalloc(&d_vq4, h_vq4.size()));
            CK(cudaMalloc(&d_pt, h_pt.size() * 4));
            CK(cudaMalloc(&d_ids, h_ids.size() * 4));
            CK(cudaMalloc(&d_st, h_steps.size() * 4));
            CK(cudaMalloc(&d_o_ref, o_bytes));
            CK(cudaMalloc(&d_o_v3, o_bytes));
            CK(cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_qf, h_qf.data(), h_qf.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_kq4, h_kq4.data(), h_kq4.size(), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_vq4, h_vq4.data(), h_vq4.size(), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_st, h_steps.data(), h_steps.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_o_ref, h_init.data(), o_bytes, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_o_v3, h_init.data(), o_bytes, cudaMemcpyHostToDevice));
            strata::kernels::QsaAttnPools pools{};
            pools.k_q4 = d_kq4;
            pools.v_q4 = d_vq4;
            pools.page_table = d_pt;
            const bool ref_ok = try_qsa_prompt_attn_gated_agx(
                d_q, pools, d_ids, d_st, scap, s, d_qf, d_o_ref, sld16, sn_q, true, nullptr);
            const bool v3_ok = try_qsa_prompt_attn_q4_v3_agx(
                d_q, pools, d_ids, d_st, scap, s, d_qf, d_o_v3, sld16, sn_q, true, 1, nullptr);
            CK(cudaDeviceSynchronize());
            std::vector<uint16_t> got_ref(o_elems), got_v3(o_elems);
            CK(cudaMemcpy(got_ref.data(), d_o_ref, o_bytes, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(got_v3.data(), d_o_v3, o_bytes, cudaMemcpyDeviceToHost));
            const bool s_pass = ref_ok && v3_ok && (std::memcmp(got_ref.data(), got_v3.data(), o_bytes) == 0);
            ok = ok && s_pass;
            std::printf("[QSA Q4_0 V3 mode=1 sentinel/unmapped/n=0 0-ULP] memcmp=%d -> %s\n",
                        s_pass ? 0 : 1, s_pass ? "PASS" : "FAIL");
            CK(cudaFree(d_q)); CK(cudaFree(d_qf)); CK(cudaFree(d_kq4)); CK(cudaFree(d_vq4));
            CK(cudaFree(d_pt)); CK(cudaFree(d_ids)); CK(cudaFree(d_st));
            CK(cudaFree(d_o_ref)); CK(cudaFree(d_o_v3));
        }
    }

    return ok;
}

bool test_signed_iq_down_rot_native(int gu_t, int d_t, int n_tokens, int n_experts, int top_k, bool test_dm16) {
    set_env_portable("STRATA_PF_MOE_IQ_I8_2CTA", "1");
    set_env_portable("STRATA_PF_DM16_MIN_T", "0");
    strata::agx::reset_prefill_env_for_tests();

    std::mt19937 rng(70707u + gu_t * 19u + d_t * 37u + n_tokens);
    const size_t gu_row = static_cast<size_t>(kEmbd / 256) * block_size_of(gu_t);
    const size_t d_row = static_cast<size_t>(kFF / 256) * block_size_of(d_t);
    const size_t up_off = static_cast<size_t>(kFF) * gu_row;
    const size_t down_off = 2u * up_off;
    const size_t exp_stride = down_off + static_cast<size_t>(kEmbd) * d_row;

    std::vector<uint8_t> h_blobs(static_cast<size_t>(n_experts) * exp_stride);
    std::vector<uint8_t> tmp;
    for (int e = 0; e < n_experts; ++e) {
        uint8_t* eb = h_blobs.data() + static_cast<size_t>(e) * exp_stride;
        fill_valid_random_blocks(gu_t, tmp, kFF * (kEmbd / 256), rng);
        std::memcpy(eb, tmp.data(), up_off);
        fill_valid_random_blocks(gu_t, tmp, kFF * (kEmbd / 256), rng);
        std::memcpy(eb + up_off, tmp.data(), up_off);
        fill_valid_random_blocks(d_t, tmp, kEmbd * (kFF / 256), rng);
        std::memcpy(eb + down_off, tmp.data(), static_cast<size_t>(kEmbd) * d_row);
    }

    std::normal_distribution<float> xdist(0.0f, 0.5f);
    std::vector<float> h_x_f32(static_cast<size_t>(n_tokens) * kEmbd);
    for (float& v : h_x_f32) v = xdist(rng);

    const size_t xa_row_b = static_cast<size_t>(kEmbd / 64) * 80u;
    std::vector<uint8_t> h_xa(static_cast<size_t>(n_tokens) * xa_row_b, 0u);
    for (int t = 0; t < n_tokens; ++t) {
        strata::agx::iq_ref::quantize_row_nat80(
            h_x_f32.data() + static_cast<size_t>(t) * kEmbd, kEmbd, h_xa.data() + static_cast<size_t>(t) * xa_row_b);
    }

    std::vector<float> h_signs(kFF);
    std::uniform_int_distribution<int> bit(0, 1);
    for (int f = 0; f < kFF; ++f) h_signs[f] = bit(rng) ? 1.0f : -1.0f;

    const int n_rows = n_tokens * top_k;
    std::vector<int32_t> h_off(n_experts + 1, 0), h_tok(n_rows);
    std::vector<std::vector<int>> per_e(n_experts);
    for (int t = 0; t < n_tokens; ++t) {
        for (int k = 0; k < top_k; ++k) per_e[(t * top_k + k) % n_experts].push_back(t);
    }
    int cur = 0;
    for (int e = 0; e < n_experts; ++e) {
        h_off[e] = cur;
        for (int tok : per_e[e]) h_tok[cur++] = tok;
    }
    h_off[n_experts] = cur;

    // Exact FP32 reference with FWHT-128 down_rot on H.
    std::vector<float> ref_dm(static_cast<size_t>(n_rows) * kEmbd, 0.0f);
    std::vector<float> wg(static_cast<size_t>(kFF) * kEmbd), wu(static_cast<size_t>(kFF) * kEmbd);
    std::vector<float> wd(static_cast<size_t>(kEmbd) * kFF), h_vec(kFF);
    for (int e = 0; e < n_experts; ++e) {
        if (h_off[e + 1] == h_off[e]) continue;
        const uint8_t* eb = h_blobs.data() + static_cast<size_t>(e) * exp_stride;
        for (int r = 0; r < kFF; ++r) {
            dequant_row_ref(gu_t, eb + static_cast<size_t>(r) * gu_row, kEmbd, wg.data() + static_cast<size_t>(r) * kEmbd);
            dequant_row_ref(gu_t, eb + up_off + static_cast<size_t>(r) * gu_row, kEmbd, wu.data() + static_cast<size_t>(r) * kEmbd);
        }
        for (int r = 0; r < kEmbd; ++r) {
            dequant_row_ref(d_t, eb + down_off + static_cast<size_t>(r) * d_row, kFF, wd.data() + static_cast<size_t>(r) * kFF);
        }
        for (int row = h_off[e]; row < h_off[e + 1]; ++row) {
            const float* xr = h_x_f32.data() + static_cast<size_t>(h_tok[row]) * kEmbd;
            for (int f = 0; f < kFF; ++f) {
                double gs = 0.0, us = 0.0;
                for (int k = 0; k < kEmbd; ++k) {
                    gs += static_cast<double>(wg[static_cast<size_t>(f) * kEmbd + k]) * xr[k];
                    us += static_cast<double>(wu[static_cast<size_t>(f) * kEmbd + k]) * xr[k];
                }
                h_vec[f] = static_cast<float>((gs / (1.0 + std::exp(-gs))) * us);
            }
            strata::agx::iq_ref::fwht128_blocks_host(h_vec.data(), kFF, h_signs.data());
            for (int c = 0; c < kEmbd; ++c) {
                double ds = 0.0;
                for (int f = 0; f < kFF; ++f) ds += static_cast<double>(wd[static_cast<size_t>(c) * kFF + f]) * h_vec[f];
                ref_dm[static_cast<size_t>(row) * kEmbd + c] = static_cast<float>(ds);
            }
        }
    }

    constexpr size_t kCanaryBytes = 4096u;
    constexpr uint32_t kPre = 0xDEADBEEFu, kPost = 0xCAFEBABEu;
    std::vector<uint32_t> h_pre(kCanaryBytes / 4, kPre), h_post(kCanaryBytes / 4, kPost), h_chk(kCanaryBytes / 4, 0u);
    const size_t ha_bytes = static_cast<size_t>(n_rows) * static_cast<size_t>(kFF / 64) * 80u;
    const size_t dm_bytes = static_cast<size_t>(n_rows) * static_cast<size_t>(kEmbd) * sizeof(float);

    uint8_t *d_blobs = nullptr, *d_xa = nullptr, *d_ha_raw = nullptr, *d_dm_raw = nullptr;
    int32_t *d_off = nullptr, *d_tok = nullptr;
    float* d_signs = nullptr;
    CK(cudaMalloc(&d_blobs, h_blobs.size()));
    CK(cudaMalloc(&d_xa, h_xa.size()));
    CK(cudaMalloc(&d_off, h_off.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_tok, h_tok.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_signs, h_signs.size() * sizeof(float)));
    CK(cudaMalloc(&d_ha_raw, ha_bytes + 2 * kCanaryBytes));
    CK(cudaMalloc(&d_dm_raw, dm_bytes + 2 * kCanaryBytes));

    CK(cudaMemcpy(d_blobs, h_blobs.data(), h_blobs.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_xa, h_xa.data(), h_xa.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_off, h_off.data(), h_off.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tok, h_tok.data(), h_tok.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_signs, h_signs.data(), h_signs.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ha_raw, h_pre.data(), kCanaryBytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ha_raw + kCanaryBytes + ha_bytes, h_post.data(), kCanaryBytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dm_raw, h_pre.data(), kCanaryBytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dm_raw + kCanaryBytes + dm_bytes, h_post.data(), kCanaryBytes, cudaMemcpyHostToDevice));

    std::vector<const uint8_t*> ptrs(n_experts);
    for (int e = 0; e < n_experts; ++e) ptrs[e] = d_blobs + static_cast<size_t>(e) * exp_stride;

    bool used = false;
    AgxMoeNativeArgs na{};
    na.e0 = 0; na.e1 = n_experts; na.blobs = ptrs.data();
    na.gu_type = gu_t; na.d_type = d_t;
    na.gu_row = gu_row; na.d_row = d_row; na.up_off = up_off; na.down_off = down_off;
    na.n_expert = n_experts; na.n_rows = n_rows; na.off = d_off;
    na.xa = d_xa; na.src = d_tok; na.ha = d_ha_raw + kCanaryBytes;
    na.dm = reinterpret_cast<float*>(d_dm_raw + kCanaryBytes);
    na.dm16_want = test_dm16; na.dm16_used = &used;
    na.down_rot = true; na.down_rot_signs = d_signs; na.stream = nullptr;

    const bool ran = try_moe_prefill_i8_2cta_native(na);
    CK(cudaDeviceSynchronize());

    std::vector<float> got_dm(ref_dm.size(), 0.0f);
    if (test_dm16) {
        std::vector<uint16_t> h_dm16(ref_dm.size());
        CK(cudaMemcpy(h_dm16.data(), d_dm_raw + kCanaryBytes, h_dm16.size() * 2, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < ref_dm.size(); ++i) got_dm[i] = f16_bits_to_f32(h_dm16[i]);
    } else {
        CK(cudaMemcpy(got_dm.data(), d_dm_raw + kCanaryBytes, dm_bytes, cudaMemcpyDeviceToHost));
    }

    bool canary_ok = true;
    auto chk = [&](const uint8_t* raw, size_t len) {
        CK(cudaMemcpy(h_chk.data(), raw, kCanaryBytes, cudaMemcpyDeviceToHost));
        for (uint32_t v : h_chk) if (v != kPre) canary_ok = false;
        CK(cudaMemcpy(h_chk.data(), raw + kCanaryBytes + len, kCanaryBytes, cudaMemcpyDeviceToHost));
        for (uint32_t v : h_chk) if (v != kPost) canary_ok = false;
    };
    chk(d_ha_raw, ha_bytes);
    chk(d_dm_raw, dm_bytes);

    CK(cudaFree(d_blobs)); CK(cudaFree(d_xa)); CK(cudaFree(d_off)); CK(cudaFree(d_tok));
    CK(cudaFree(d_signs)); CK(cudaFree(d_ha_raw)); CK(cudaFree(d_dm_raw));

    const ParityMetrics m = compute_metrics(got_dm.data(), ref_dm.data(), n_rows, kEmbd);
    const bool pass = ran && (used == test_dm16) && canary_ok && m.max_row_kl < 1e-4 && m.cos_sim > 0.999;
    std::printf("[MoE IQ down_rot] %-7s/%-7s T=%3d dm16=%d | fp32_KL=%.2e cos=%.6f canary=%s -> %s\n",
                type_name(gu_t), type_name(d_t), n_tokens, int(test_dm16),
                m.max_row_kl, m.cos_sim, canary_ok ? "OK" : "FAIL", pass ? "PASS" : "FAIL");
    return pass;
}

bool test_ws05_decode_epilogue_fused() {
    using namespace strata::agx;
    using namespace strata::agx::decode_epilogue_ref;
    constexpr int T = 17, N = kDecodeEpilogueN, HC = kDecodeEpilogueHC, K = kDecodeEpilogueK, D = HC * N;
    if (kEmbd != N) return true;
    std::mt19937 rng(20261225u);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> h_parts(T * K * N), h_w(T * K, 1.0f / K), h_sh(T * N), h_sg(T), h_R(T * D), h_inj(T * HC), h_wn(D, 1.0f);
    for (float& v : h_parts) v = nd(rng);
    for (float& v : h_sh) v = nd(rng);
    for (float& v : h_sg) v = nd(rng);
    for (float& v : h_R) v = nd(rng);
    for (float& v : h_inj) v = nd(rng);
    for (float& v : h_wn) v = 0.85f + 0.1f * nd(rng);

    std::vector<double> bo_ref, R_ref, rs_ref, xn_ref;
    std::vector<DecodeQ81Block36> q36_ref;
    std::vector<DecodeQ81BlockNat80> nat80_ref;
    decode_epilogue_combine_hc_norm_fp64_oracle(
        h_parts.data(), nullptr, nullptr, 0, h_w.data(), h_sh.data(), h_sg.data(),
        h_R.data(), h_inj.data(), h_wn.data(), 1e-6, T, N, HC, K,
        bo_ref, R_ref, rs_ref, xn_ref, q36_ref, nat80_ref);

    float *d_parts = nullptr, *d_w = nullptr, *d_sh = nullptr, *d_sg = nullptr, *d_R = nullptr, *d_inj = nullptr, *d_wn = nullptr, *d_rs = nullptr;
    DecodeQ81Block36* d_q36 = nullptr;
    DecodeQ81BlockNat80* d_nat80 = nullptr;
    CK(cudaMalloc(&d_parts, h_parts.size() * 4)); CK(cudaMalloc(&d_w, h_w.size() * 4));
    CK(cudaMalloc(&d_sh, h_sh.size() * 4));       CK(cudaMalloc(&d_sg, h_sg.size() * 4));
    CK(cudaMalloc(&d_R, h_R.size() * 4));         CK(cudaMalloc(&d_inj, h_inj.size() * 4));
    CK(cudaMalloc(&d_wn, h_wn.size() * 4));       CK(cudaMalloc(&d_rs, T * HC * 4));
    CK(cudaMalloc(&d_q36, q36_ref.size() * sizeof(DecodeQ81Block36)));
    CK(cudaMalloc(&d_nat80, nat80_ref.size() * sizeof(DecodeQ81BlockNat80)));
    CK(cudaMemcpy(d_parts, h_parts.data(), h_parts.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_w, h_w.data(), h_w.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_sh, h_sh.data(), h_sh.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_sg, h_sg.data(), h_sg.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_R, h_R.data(), h_R.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_inj, h_inj.data(), h_inj.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_wn, h_wn.data(), h_wn.size() * 4, cudaMemcpyHostToDevice));

    DecodeEpilogueCombineArgs ca{};
    ca.parts = d_parts; ca.weights = d_w; ca.shared = d_sh; ca.shared_gate = d_sg;
    ca.R_in = d_R; ca.R_out = d_R; ca.inj_prev = d_inj; ca.w_norm_next = d_wn;
    ca.rs_out = d_rs; ca.xn_q8_36 = d_q36; ca.xn_q8_nat80 = d_nat80;
    ca.eps = 1e-6f; ca.n_tok = T; ca.zadd = true;
    const bool ran = try_decode_epilogue_combine_hc_norm_q8_agx(ca);
    CK(cudaDeviceSynchronize());

    std::vector<float> got_R(h_R.size());
    std::vector<DecodeQ81Block36> got_q36(q36_ref.size());
    CK(cudaMemcpy(got_R.data(), d_R, got_R.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(got_q36.data(), d_q36, got_q36.size() * sizeof(DecodeQ81Block36), cudaMemcpyDeviceToHost));

    double max_r_err = 0.0;
    for (size_t i = 0; i < R_ref.size(); ++i) max_r_err = std::max(max_r_err, std::abs(static_cast<double>(got_R[i]) - R_ref[i]));
    int max_q_lsb = 0;
    for (size_t b = 0; b < q36_ref.size(); ++b)
        for (int i = 0; i < 32; ++i)
            max_q_lsb = std::max(max_q_lsb, std::abs(int(got_q36[b].qs[i]) - int(q36_ref[b].qs[i])));
    const bool pass = ran && max_r_err < 1e-5 && max_q_lsb <= 1;
    std::printf("[Fused Decode Epilogue T=17] max_R=%.3e q8_lsb=%d -> %s\n", max_r_err, max_q_lsb, pass ? "PASS" : "FAIL");
    CK(cudaFree(d_parts)); CK(cudaFree(d_w)); CK(cudaFree(d_sh)); CK(cudaFree(d_sg));
    CK(cudaFree(d_R)); CK(cudaFree(d_inj)); CK(cudaFree(d_wn)); CK(cudaFree(d_rs));
    CK(cudaFree(d_q36)); CK(cudaFree(d_nat80));
    return pass;
}

bool test_s28_prefill_overhaul() {
    bool ok = true;
    std::mt19937 rng(2828u);
    std::normal_distribution<float> nd(0.0f, 0.3f);

    // (a) Part B: try_gemm_w8a8_bf16_out_agx (128x128 & 64x128 tiles + odd T=137/67 tails)
    for (int64_t T : {int64_t(67), int64_t(137)}) {
        const int64_t N = 256, K = 256;
        std::vector<int8_t> h_x(T * K), h_w(N * K);
        std::vector<float> h_sx(T), h_sw(N);
        for (auto& v : h_x) v = static_cast<int8_t>(std::max(-127, std::min(127, static_cast<int>(std::lrintf(nd(rng) * 100.0f)))));
        for (auto& v : h_w) v = static_cast<int8_t>(std::max(-127, std::min(127, static_cast<int>(std::lrintf(nd(rng) * 100.0f)))));
        for (auto& v : h_sx) v = 0.005f + std::abs(nd(rng)) * 0.01f;
        for (auto& v : h_sw) v = 0.005f + std::abs(nd(rng)) * 0.01f;

        std::vector<uint16_t> ref_bf(T * N);
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t n = 0; n < N; ++n) {
                int32_t acc = 0;
                for (int64_t k = 0; k < K; ++k) acc += static_cast<int32_t>(h_x[t * K + k]) * static_cast<int32_t>(h_w[n * K + k]);
                ref_bf[t * N + n] = f32_to_bf16_bits_h(static_cast<float>(acc) * h_sw[n] * h_sx[t]);
            }
        }
        int8_t *d_x = nullptr, *d_w = nullptr;
        float *d_sx = nullptr, *d_sw = nullptr;
        uint16_t* d_y = nullptr;
        CK(cudaMalloc(&d_x, h_x.size())); CK(cudaMalloc(&d_w, h_w.size()));
        CK(cudaMalloc(&d_sx, h_sx.size() * 4)); CK(cudaMalloc(&d_sw, h_sw.size() * 4));
        CK(cudaMalloc(&d_y, ref_bf.size() * 2));
        CK(cudaMemcpy(d_x, h_x.data(), h_x.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_sx, h_sx.data(), h_sx.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_sw, h_sw.data(), h_sw.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemset(d_y, 0, ref_bf.size() * 2));

        const bool ran = try_gemm_w8a8_bf16_out_agx(d_x, d_sx, d_w, d_sw, d_y, T, N, K, nullptr);
        CK(cudaDeviceSynchronize());
        std::vector<uint16_t> got_bf(T * N);
        CK(cudaMemcpy(got_bf.data(), d_y, ref_bf.size() * 2, cudaMemcpyDeviceToHost));
        size_t diffs = 0;
        for (size_t i = 0; i < ref_bf.size(); ++i) if (got_bf[i] != ref_bf[i]) ++diffs;
        const bool pass = ran && diffs == 0;
        std::printf("[W8A8->BF16 STG.128 T=%lld] ran=%d exact_diffs=%zu -> %s\n",
                    (long long) T, int(ran), diffs, pass ? "PASS" : "FAIL");
        ok &= pass;
        CK(cudaFree(d_x)); CK(cudaFree(d_w)); CK(cudaFree(d_sx)); CK(cudaFree(d_sw)); CK(cudaFree(d_y));
    }

    // (b) Part B: O(log N) race-free bf16_inplace_to_f32_agx upcast (odd count=4099 & 137)
    for (int64_t cnt : {int64_t(137), int64_t(4099)}) {
        std::vector<uint16_t> h_bf(cnt);
        std::vector<float> ref_f(cnt), got_f(cnt);
        for (int64_t i = 0; i < cnt; ++i) {
            h_bf[i] = f32_to_bf16_bits_h(nd(rng) * 3.0f);
            ref_f[i] = bf16_bits_to_f32_h(h_bf[i]);
        }
        float* d_buf = nullptr;
        CK(cudaMalloc(&d_buf, static_cast<size_t>(cnt) * 4));
        CK(cudaMemset(d_buf, 0x5A, static_cast<size_t>(cnt) * 4));
        CK(cudaMemcpy(d_buf, h_bf.data(), static_cast<size_t>(cnt) * 2, cudaMemcpyHostToDevice));
        bf16_inplace_to_f32_agx(d_buf, cnt, nullptr);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(got_f.data(), d_buf, static_cast<size_t>(cnt) * 4, cudaMemcpyDeviceToHost));
        const bool eq = (std::memcmp(got_f.data(), ref_f.data(), static_cast<size_t>(cnt) * 4) == 0);
        std::printf("[bf16_inplace_to_f32 n=%lld] memcmp=%d -> %s\n", (long long) cnt, eq ? 0 : 1, eq ? "PASS" : "FAIL");
        ok &= eq;
        CK(cudaFree(d_buf));
    }

    // (c) Part B: gdn_out_norm_zbf16_agx exact parity vs FP32 gdn_out_norm_bf16out_agx
    {
        const int64_t T = 17;
        const int hv = 32, sd = 128;
        std::vector<float> h_y(T * hv * sd), h_zf(T * hv * sd), h_gam(sd);
        std::vector<uint16_t> h_zb(T * hv * sd);
        for (auto& v : h_y) v = nd(rng);
        for (auto& v : h_gam) v = 0.8f + 0.2f * nd(rng);
        for (size_t i = 0; i < h_zb.size(); ++i) {
            h_zb[i] = f32_to_bf16_bits_h(nd(rng) * 2.0f);
            h_zf[i] = bf16_bits_to_f32_h(h_zb[i]);
        }
        float *d_y = nullptr, *d_zf = nullptr, *d_gam = nullptr;
        uint16_t *d_zb = nullptr, *d_o1 = nullptr, *d_o2 = nullptr;
        CK(cudaMalloc(&d_y, h_y.size() * 4)); CK(cudaMalloc(&d_zf, h_zf.size() * 4));
        CK(cudaMalloc(&d_gam, h_gam.size() * 4)); CK(cudaMalloc(&d_zb, h_zb.size() * 2));
        CK(cudaMalloc(&d_o1, h_zb.size() * 2)); CK(cudaMalloc(&d_o2, h_zb.size() * 2));
        CK(cudaMemcpy(d_y, h_y.data(), h_y.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_zf, h_zf.data(), h_zf.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_gam, h_gam.data(), h_gam.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_zb, h_zb.data(), h_zb.size() * 2, cudaMemcpyHostToDevice));
        const bool r1 = gdn_out_norm_bf16out_agx(d_y, d_zf, d_gam, 1e-6f, d_o1, T, hv, sd, 0, false, nullptr);
        const bool r2 = gdn_out_norm_zbf16_agx(d_y, d_zb, d_gam, 1e-6f, d_o2, T, hv, sd, 0, false, nullptr);
        CK(cudaDeviceSynchronize());
        std::vector<uint16_t> o1(h_zb.size()), o2(h_zb.size());
        CK(cudaMemcpy(o1.data(), d_o1, o1.size() * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(o2.data(), d_o2, o2.size() * 2, cudaMemcpyDeviceToHost));
        const bool eq = r1 && r2 && (std::memcmp(o1.data(), o2.data(), o1.size() * 2) == 0);
        std::printf("[gdn_out_norm_zbf16 T=%lld] memcmp=%d -> %s\n", (long long) T, eq ? 0 : 1, eq ? "PASS" : "FAIL");
        ok &= eq;
        CK(cudaFree(d_y)); CK(cudaFree(d_zf)); CK(cudaFree(d_gam));
        CK(cudaFree(d_zb)); CK(cudaFree(d_o1)); CK(cudaFree(d_o2));
    }

    // (d) Part C: gdn_kgrp128_imma_x_w_prequant_agx (128x128 3-stage 48 KiB 16-warp tile, T=137)
    {
        const int64_t T = 137, N = 256, K = 256;
        std::vector<int8_t> h_x(T * K), h_w(N * K);
        std::vector<float> h_sx((K >> 7) * T), h_sw((K >> 7) * N), ref_y(T * N, 0.0f);
        for (auto& v : h_x) v = static_cast<int8_t>(std::max(-127, std::min(127, static_cast<int>(std::lrintf(nd(rng) * 80.0f)))));
        for (auto& v : h_w) v = static_cast<int8_t>(std::max(-127, std::min(127, static_cast<int>(std::lrintf(nd(rng) * 80.0f)))));
        for (auto& v : h_sx) v = 0.01f + std::abs(nd(rng)) * 0.01f;
        for (auto& v : h_sw) v = 0.01f + std::abs(nd(rng)) * 0.01f;
        for (int64_t t = 0; t < T; ++t)
            for (int64_t n = 0; n < N; ++n) {
                double acc = 0.0;
                for (int64_t g = 0; g < (K >> 7); ++g) {
                    int32_t dot = 0;
                    for (int64_t k = 0; k < 128; ++k)
                        dot += static_cast<int32_t>(h_x[t * K + g * 128 + k]) * static_cast<int32_t>(h_w[n * K + g * 128 + k]);
                    acc += static_cast<double>(dot) * static_cast<double>(h_sx[g * T + t]) * static_cast<double>(h_sw[g * N + n]);
                }
                ref_y[t * N + n] = static_cast<float>(acc);
            }
        int8_t *d_x = nullptr, *d_w = nullptr;
        float *d_sx = nullptr, *d_sw = nullptr, *d_y = nullptr;
        CK(cudaMalloc(&d_x, h_x.size())); CK(cudaMalloc(&d_w, h_w.size()));
        CK(cudaMalloc(&d_sx, h_sx.size() * 4)); CK(cudaMalloc(&d_sw, h_sw.size() * 4));
        CK(cudaMalloc(&d_y, ref_y.size() * 4));
        CK(cudaMemcpy(d_x, h_x.data(), h_x.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_sx, h_sx.data(), h_sx.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_sw, h_sw.data(), h_sw.size() * 4, cudaMemcpyHostToDevice));
        const bool ran = gdn_kgrp128_imma_x_w_prequant_agx(d_x, d_sx, d_w, d_sw, d_y, T, N, K, N, 0.0f, nullptr);
        CK(cudaDeviceSynchronize());
        std::vector<float> got_y(T * N);
        CK(cudaMemcpy(got_y.data(), d_y, ref_y.size() * 4, cudaMemcpyDeviceToHost));
        const ParityMetrics m = compute_metrics(got_y.data(), ref_y.data(), static_cast<int>(T), static_cast<int>(N));
        const bool pass = ran && m.rel_rmse < 1e-5 && m.max_row_kl < 1e-6;
        std::printf("[KGRP128 128x128 3-stage T=%lld] rel_rmse=%.2e KL=%.2e -> %s\n",
                    (long long) T, m.rel_rmse, m.max_row_kl, pass ? "PASS" : "FAIL");
        ok &= pass;
        CK(cudaFree(d_x)); CK(cudaFree(d_w)); CK(cudaFree(d_sx)); CK(cudaFree(d_sw)); CK(cudaFree(d_y));
    }

    // (e) Part C: Full K_GRP=256 Boot-Prequant HC Half (write_norm_i8 + down_silu + stream-interleaved upmix, T=67)
    {
        const int64_t T = 67, N = 2048, HC = 4, D = N * HC, LR = 256;
        const float eps = 1e-6f;
        std::vector<float> h_R(T * D), h_wn(D);
        std::vector<uint16_t> h_wd(LR * D), h_wu(D * LR), h_wi(HC * D);
        for (auto& v : h_R) v = nd(rng);
        for (auto& v : h_wn) v = 0.85f + 0.1f * nd(rng);
        for (auto& v : h_wd) v = f32_to_bf16_bits_h(nd(rng) * 0.05f);
        for (auto& v : h_wu) v = f32_to_bf16_bits_h(nd(rng) * 0.05f);
        for (auto& v : h_wi) v = f32_to_bf16_bits_h(nd(rng) * 0.05f);

        // FP64 reference on ALL T=67 tokens (including odd tail t=64..66) with exact /HC before SiLU
        const int64_t T_chk = T;
        std::vector<float> ref_mix(T_chk * N, 0.0f), ref_inj(T_chk * HC, 0.0f);
        std::vector<double> xn(D), lo(LR), gated(D);
        for (int64_t t = 0; t < T_chk; ++t) {
            for (int c = 0; c < HC; ++c) {
                double ss = 0.0;
                for (int d = 0; d < N; ++d) {
                    const double r = h_R[(t * HC + c) * N + d];
                    ss += r * r;
                }
                const double rs = 1.0 / std::sqrt(ss / double(N) + double(eps));
                for (int d = 0; d < N; ++d)
                    xn[c * N + d] = double(h_R[(t * HC + c) * N + d]) * rs * double(h_wn[c * N + d]);
            }
            for (int j = 0; j < HC; ++j) {
                double s = 0.0;
                for (int d = 0; d < D; ++d) s += xn[d] * double(bf16_bits_to_f32_h(h_wi[j * D + d]));
                ref_inj[t * HC + j] = static_cast<float>(s);
            }
            for (int l = 0; l < LR; ++l) {
                double s = 0.0;
                for (int d = 0; d < D; ++d) s += xn[d] * double(bf16_bits_to_f32_h(h_wd[l * D + d]));
                const double xs = s / double(HC);
                lo[l] = xs / (1.0 + std::exp(-xs));
            }
            for (int d = 0; d < D; ++d) {
                double s = 0.0;
                for (int l = 0; l < LR; ++l) s += lo[l] * double(bf16_bits_to_f32_h(h_wu[d * LR + l]));
                gated[d] = s;
            }
            for (int d = 0; d < N; ++d) {
                double s = 0.0;
                for (int c = 0; c < HC; ++c) s += xn[c * N + d] * (1.0 / (1.0 + std::exp(-gated[c * N + d])));
                ref_mix[t * N + d] = static_cast<float>(s / double(HC));
            }
        }

        float *d_R = nullptr, *d_wn = nullptr, *d_grs = nullptr, *d_inj = nullptr, *d_mix = nullptr;
        uint16_t *d_wd = nullptr, *d_wu = nullptr, *d_wi = nullptr, *d_mbf = nullptr, *d_mh = nullptr;
        CK(cudaMalloc(&d_R, h_R.size() * 4)); CK(cudaMalloc(&d_wn, h_wn.size() * 4));
        CK(cudaMalloc(&d_grs, T * HC * 4)); CK(cudaMalloc(&d_inj, T * HC * 4));
        CK(cudaMalloc(&d_mix, T * N * 4));
        CK(cudaMalloc(&d_wd, h_wd.size() * 2)); CK(cudaMalloc(&d_wu, h_wu.size() * 2));
        CK(cudaMalloc(&d_wi, h_wi.size() * 2)); CK(cudaMalloc(&d_mbf, T * N * 2)); CK(cudaMalloc(&d_mh, T * N * 2));
        CK(cudaMemcpy(d_R, h_R.data(), h_R.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_wn, h_wn.data(), h_wn.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_wd, h_wd.data(), h_wd.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_wu, h_wu.data(), h_wu.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_wi, h_wi.data(), h_wi.size() * 2, cudaMemcpyHostToDevice));

        pf_hc_k256_prequant_clear_agx();
        const bool reg_ok = pf_hc_k256_register_hc_pair_bf16_agx(d_wd, d_wd, d_wu, d_wu, D, LR, HC, nullptr);
        const bool ran_ok = reg_ok && try_pf_hc_k256_full_half_agx(
            d_R, d_grs, d_wn, d_wd, d_wu, d_wi, d_inj, d_mix, d_mbf, d_mh, T, N, HC, LR, eps, true, nullptr);
        CK(cudaDeviceSynchronize());

        std::vector<float> got_mix(T_chk * N), got_inj(T_chk * HC);
        CK(cudaMemcpy(got_mix.data(), d_mix, got_mix.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(got_inj.data(), d_inj, got_inj.size() * 4, cudaMemcpyDeviceToHost));
        const ParityMetrics mm = compute_metrics(got_mix.data(), ref_mix.data(), static_cast<int>(T_chk), static_cast<int>(N));
        double inj_err = 0.0;
        for (size_t i = 0; i < ref_inj.size(); ++i) inj_err = std::max(inj_err, std::abs(double(got_inj[i]) - double(ref_inj[i])));
        const bool pass = reg_ok && ran_ok && mm.cos_sim > 0.999 && mm.max_row_kl < 1e-4 && inj_err < 5e-3;
        std::printf("[HC K_GRP=256 Full Half T=%lld] cos=%.6f KL=%.2e inj_err=%.2e -> %s\n",
                    (long long) T, mm.cos_sim, mm.max_row_kl, inj_err, pass ? "PASS" : "FAIL");
        ok &= pass;

        pf_hc_k256_prequant_clear_agx();
        CK(cudaFree(d_R)); CK(cudaFree(d_wn)); CK(cudaFree(d_grs)); CK(cudaFree(d_inj)); CK(cudaFree(d_mix));
        CK(cudaFree(d_wd)); CK(cudaFree(d_wu)); CK(cudaFree(d_wi)); CK(cudaFree(d_mbf)); CK(cudaFree(d_mh));
    }

    return ok;
}

bool test_s52_prefill_suite(int cc) {
    bool ok = true;
    std::mt19937 rng(5252u);
    std::normal_distribution<float> nd(0.0f, 0.35f);

    // ---- Stage 1: kscalar_v4 3-bucket (cnt=7 Bucket2, cnt=37 Bucket1, cnt=137 Bucket0) + all 4 quant types + DM16 + 3x CUDA graph replay ----
    {
        struct S52MoeCase { int gu_t; int d_t; bool dm16; bool test_graph; };
        const S52MoeCase cases[] = {
            {T_IQ4_XS, T_IQ4_XS, false, true},
            {T_IQ4_XS, T_IQ4_XS, true,  false},
            {T_Q4_K,   T_Q4_K,   false, false},
            {T_Q3_K,   T_IQ4_XS, false, false},
            {T_Q2_K,   T_Q4_K,   false, false},
        };
        for (const auto& tc : cases) {
            if (tc.dm16 && cc < 89) continue;
            const int n_experts = 5;
            const int cnts[5] = {7, 37, 137, 19, 95};  // Hits Bucket 2 (<=32), Bucket 1 (33..64), full+tail Bucket 0 (137), partial Bucket 0 (95)
            int n_rows = 0;
            for (int e = 0; e < n_experts; ++e) n_rows += cnts[e];
            const int n_tokens = 137;
            std::vector<int32_t> h_off(n_experts + 1, 0);
            std::vector<int32_t> h_tok(n_rows, 0);
            for (int e = 0; e < n_experts; ++e) {
                h_off[e + 1] = h_off[e] + cnts[e];
                for (int r = 0; r < cnts[e]; ++r) h_tok[h_off[e] + r] = (r * 3 + e * 7) % n_tokens;
            }
            const size_t gu_row = static_cast<size_t>(kEmbd / block_elems_of(tc.gu_t)) * block_size_of(tc.gu_t);
            const size_t d_row  = static_cast<size_t>(kFF / block_elems_of(tc.d_t)) * block_size_of(tc.d_t);
            const size_t up_off = static_cast<size_t>(kFF) * gu_row;
            const size_t down_off = 2u * up_off;
            const size_t exp_stride = down_off + static_cast<size_t>(kEmbd) * d_row;

            std::vector<uint8_t> h_blobs(static_cast<size_t>(n_experts) * exp_stride, 0u);
            for (int e = 0; e < n_experts; ++e) {
                std::vector<uint8_t> g_b, u_b, d_b;
                fill_valid_random_blocks(tc.gu_t, g_b, kFF * (kEmbd / block_elems_of(tc.gu_t)), rng);
                fill_valid_random_blocks(tc.gu_t, u_b, kFF * (kEmbd / block_elems_of(tc.gu_t)), rng);
                fill_valid_random_blocks(tc.d_t,  d_b, kEmbd * (kFF / block_elems_of(tc.d_t)), rng);
                uint8_t* eb = h_blobs.data() + static_cast<size_t>(e) * exp_stride;
                std::memcpy(eb, g_b.data(), g_b.size());
                std::memcpy(eb + up_off, u_b.data(), u_b.size());
                std::memcpy(eb + down_off, d_b.data(), d_b.size());
            }
            std::vector<float> h_xf(static_cast<size_t>(n_tokens) * kEmbd);
            std::vector<uint8_t> h_xa(static_cast<size_t>(n_tokens) * (kEmbd / 64) * 80u, 0u);
            for (float& v : h_xf) v = nd(rng);
            // Pack nat80 Q8_1 (64 qs + 2 x fp32 d,s per 64-elem block)
            for (int t = 0; t < n_tokens; ++t) {
                for (int b = 0; b < kEmbd / 64; ++b) {
                    uint8_t* blk = h_xa.data() + (static_cast<size_t>(t) * (kEmbd / 64) + b) * 80u;
                    for (int sub = 0; sub < 2; ++sub) {
                        const float* src = h_xf.data() + static_cast<size_t>(t) * kEmbd + b * 64 + sub * 32;
                        float amax = 0.0f;
                        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::abs(src[j]));
                        const float d = amax / 127.0f;
                        const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
                        int32_t sum_q = 0;
                        for (int j = 0; j < 32; ++j) {
                            const int q = std::max(-127, std::min(127, static_cast<int>(std::lrintf(src[j] * inv))));
                            blk[sub * 32 + j] = static_cast<uint8_t>(static_cast<int8_t>(q));
                            sum_q += q;
                        }
                        // Canonical Strata nat80 Q8_1 metadata layout: [d0, d1, float(sum_q0), float(sum_q1)]
                        const float sum_f = static_cast<float>(sum_q);
                        std::memcpy(blk + 64 + sub * 4, &d, 4);
                        std::memcpy(blk + 72 + sub * 4, &sum_f, 4);
                    }
                }
            }

            // FP64 reference per routed row
            std::vector<float> ref_dm(static_cast<size_t>(n_rows) * kEmbd, 0.0f);
            std::vector<float> wg(static_cast<size_t>(kFF) * kEmbd), wu(static_cast<size_t>(kFF) * kEmbd), wd(static_cast<size_t>(kEmbd) * kFF);
            std::vector<float> h_vec(kFF);
            for (int e = 0; e < n_experts; ++e) {
                const uint8_t* eb = h_blobs.data() + static_cast<size_t>(e) * exp_stride;
                for (int r = 0; r < kFF; ++r) {
                    dequant_row_ref(tc.gu_t, eb + static_cast<size_t>(r) * gu_row, kEmbd, wg.data() + static_cast<size_t>(r) * kEmbd);
                    dequant_row_ref(tc.gu_t, eb + up_off + static_cast<size_t>(r) * gu_row, kEmbd, wu.data() + static_cast<size_t>(r) * kEmbd);
                }
                for (int r = 0; r < kEmbd; ++r)
                    dequant_row_ref(tc.d_t, eb + down_off + static_cast<size_t>(r) * d_row, kFF, wd.data() + static_cast<size_t>(r) * kFF);
                for (int row = h_off[e]; row < h_off[e + 1]; ++row) {
                    const float* xr = h_xf.data() + static_cast<size_t>(h_tok[row]) * kEmbd;
                    for (int f = 0; f < kFF; ++f) {
                        double gs = 0.0, us = 0.0;
                        for (int k = 0; k < kEmbd; ++k) {
                            gs += static_cast<double>(wg[static_cast<size_t>(f) * kEmbd + k]) * xr[k];
                            us += static_cast<double>(wu[static_cast<size_t>(f) * kEmbd + k]) * xr[k];
                        }
                        h_vec[f] = static_cast<float>((gs / (1.0 + std::exp(-gs))) * us);
                    }
                    for (int c = 0; c < kEmbd; ++c) {
                        double ds = 0.0;
                        for (int f = 0; f < kFF; ++f) ds += static_cast<double>(wd[static_cast<size_t>(c) * kFF + f]) * h_vec[f];
                        ref_dm[static_cast<size_t>(row) * kEmbd + c] = static_cast<float>(ds);
                    }
                }
            }

            constexpr size_t kCanaryB = 4096u;
            const size_t ha_bytes = static_cast<size_t>(n_rows) * (kFF / 64) * 80u;
            const size_t dm_bytes = static_cast<size_t>(n_rows) * kEmbd * (tc.dm16 ? 2u : 4u);
            uint8_t *d_blobs = nullptr, *d_xa = nullptr, *d_ha_raw = nullptr, *d_dm_raw = nullptr;
            int32_t *d_off = nullptr, *d_tok = nullptr;
            CK(cudaMalloc(&d_blobs, h_blobs.size()));
            CK(cudaMalloc(&d_xa, h_xa.size()));
            CK(cudaMalloc(&d_off, h_off.size() * 4));
            CK(cudaMalloc(&d_tok, h_tok.size() * 4));
            CK(cudaMalloc(&d_ha_raw, ha_bytes + 2 * kCanaryB));
            CK(cudaMalloc(&d_dm_raw, dm_bytes + 2 * kCanaryB));
            CK(cudaMemset(d_ha_raw, 0xA5, ha_bytes + 2 * kCanaryB));
            CK(cudaMemset(d_dm_raw, 0x5A, dm_bytes + 2 * kCanaryB));
            CK(cudaMemcpy(d_blobs, h_blobs.data(), h_blobs.size(), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_xa, h_xa.data(), h_xa.size(), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_off, h_off.data(), h_off.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_tok, h_tok.data(), h_tok.size() * 4, cudaMemcpyHostToDevice));

            uint8_t* d_ha = d_ha_raw + kCanaryB;
            float* d_dm = reinterpret_cast<float*>(d_dm_raw + kCanaryB);
            std::vector<const uint8_t*> h_blob_ptrs(static_cast<size_t>(n_experts));
            for (int e = 0; e < n_experts; ++e) h_blob_ptrs[static_cast<size_t>(e)] = d_blobs + static_cast<size_t>(e) * exp_stride;
            bool used_dm16 = false;
            AgxMoeNativeArgs na{};
            na.e0 = 0; na.e1 = n_experts;
            na.blobs = h_blob_ptrs.data();
            na.gu_type = tc.gu_t; na.d_type = tc.d_t;
            na.gu_row = gu_row; na.d_row = d_row;
            na.up_off = up_off; na.down_off = down_off;
            na.n_expert = n_experts; na.n_rows = n_rows;
            na.off = d_off; na.xa = d_xa; na.src = d_tok;
            na.ha = d_ha; na.dm = d_dm;
            na.dm16_want = tc.dm16; na.dm16_used = &used_dm16;
            na.down_rot = false; na.stream = nullptr;
            const bool ran = try_moe_prefill_kscalar_v4_native_agx(na, /*force_enable=*/true);
            CK(cudaDeviceSynchronize());

            std::vector<float> got_dm(static_cast<size_t>(n_rows) * kEmbd);
            if (tc.dm16) {
                std::vector<uint16_t> g16(got_dm.size());
                CK(cudaMemcpy(g16.data(), d_dm, dm_bytes, cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < got_dm.size(); ++i) got_dm[i] = f16_bits_to_f32(g16[i]);
            } else {
                CK(cudaMemcpy(got_dm.data(), d_dm, dm_bytes, cudaMemcpyDeviceToHost));
            }
            bool canary_ok = true;
            std::vector<uint8_t> cpre(kCanaryB), cpost(kCanaryB);
            CK(cudaMemcpy(cpre.data(), d_dm_raw, kCanaryB, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(cpost.data(), d_dm_raw + kCanaryB + dm_bytes, kCanaryB, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < kCanaryB; ++i) if (cpre[i] != 0x5Au || cpost[i] != 0x5Au) canary_ok = false;

            bool graph_ok = true;
            if (tc.test_graph && ran) {
                cudaStream_t cap_s = nullptr;
                CK(cudaStreamCreateWithFlags(&cap_s, cudaStreamNonBlocking));
                cudaGraph_t gr = nullptr;
                cudaGraphExec_t ge = nullptr;
                CK(cudaStreamBeginCapture(cap_s, cudaStreamCaptureModeThreadLocal));
                bool g_dm16 = false;
                AgxMoeNativeArgs gna = na;
                gna.dm16_want = false;
                gna.dm16_used = &g_dm16;
                gna.stream = cap_s;
                const bool g_ran = try_moe_prefill_kscalar_v4_native_agx(gna, /*force_enable=*/true);
                CK(cudaStreamEndCapture(cap_s, &gr));
                CK(cudaGraphInstantiate(&ge, gr, nullptr, nullptr, 0));
                std::vector<float> replay_dm(got_dm.size());
                for (int rep = 0; rep < 3; ++rep) {
                    CK(cudaMemsetAsync(d_dm, 0, dm_bytes, cap_s));
                    CK(cudaGraphLaunch(ge, cap_s));
                    CK(cudaStreamSynchronize(cap_s));
                    CK(cudaMemcpy(replay_dm.data(), d_dm, dm_bytes, cudaMemcpyDeviceToHost));
                    if (!g_ran || std::memcmp(replay_dm.data(), got_dm.data(), dm_bytes) != 0) graph_ok = false;
                }
                CK(cudaGraphExecDestroy(ge));
                CK(cudaGraphDestroy(gr));
                CK(cudaStreamDestroy(cap_s));
            }

            const ParityMetrics pm = compute_metrics(got_dm.data(), ref_dm.data(), n_rows, kEmbd);
            const bool pass = ran && (used_dm16 == tc.dm16) && canary_ok && graph_ok &&
                              pm.max_row_kl < 1e-4 && pm.cos_sim > 0.998;
            std::printf("[kscalar_v4] %-7s/%-7s rows=%d dm16=%d | KL=%.2e cos=%.6f canary=%s graph3x=%s -> %s\n",
                        type_name(tc.gu_t), type_name(tc.d_t), n_rows, int(tc.dm16),
                        pm.max_row_kl, pm.cos_sim, canary_ok ? "OK" : "FAIL", graph_ok ? "OK" : "FAIL",
                        pass ? "PASS" : "FAIL");
            ok &= pass;
            CK(cudaFree(d_blobs)); CK(cudaFree(d_xa)); CK(cudaFree(d_off)); CK(cudaFree(d_tok));
            CK(cudaFree(d_ha_raw)); CK(cudaFree(d_dm_raw));
        }
    }

    // ---- Stage 2A: QSA V4 (mode=3 0-ULP Ozaki + mode=4 Asymmetric Ozaki, rot=0 & rot=1) vs V3 mode=1 ----
    {
        const auto s = strata::kernels::qsa_real_shapes();
        const int n_head = static_cast<int>(s.n_head);
        const int n_kv_h = static_cast<int>(s.n_head_kv);
        const int hd = static_cast<int>(s.head_dim);
        const int pg_sz = static_cast<int>(s.page_size);
        const int q4_row_b = (hd / 32) * 18;
        const int n_q = 19, n_kv = 97, cap = 128, n_pages = 32;
        const int ld16 = n_head * hd + 64;

        std::uniform_int_distribution<int> u8(0, 255);
        std::vector<float> h_q(static_cast<size_t>(n_q) * n_head * hd);
        std::vector<float> h_qf(static_cast<size_t>(n_q) * n_head * 2 * hd);
        for (float& v : h_q) v = nd(rng);
        for (float& v : h_qf) v = nd(rng) * 2.0f;
        std::vector<int32_t> h_pt(n_pages);
        for (int i = 0; i < n_pages; ++i) h_pt[i] = n_pages - 1 - i;
        std::vector<int32_t> h_ids(static_cast<size_t>(n_q) * cap, 0);
        std::vector<int32_t> h_steps(static_cast<size_t>(n_q) * strata::kernels::kStepCount, 0);
        for (int qi = 0; qi < n_q; ++qi) {
            const int w = std::max(1, n_kv - (qi * 3) % 35);
            h_steps[static_cast<size_t>(qi) * strata::kernels::kStepCount + strata::kernels::kStepNKv] = n_kv;
            h_steps[static_cast<size_t>(qi) * strata::kernels::kStepCount + strata::kernels::kStepWidth] = w;
            for (int c = 0; c < w; ++c) h_ids[static_cast<size_t>(qi) * cap + c] = (c * 11 + qi) % n_kv;
        }
        const int total_rows = n_pages * n_kv_h * pg_sz;
        std::vector<uint8_t> h_kq4(static_cast<size_t>(total_rows) * q4_row_b, 0u);
        std::vector<uint8_t> h_vq4(static_cast<size_t>(total_rows) * q4_row_b, 0u);
        for (int r = 0; r < total_rows; ++r) {
            for (int b = 0; b < hd / 32; ++b) {
                uint8_t* kp = h_kq4.data() + static_cast<size_t>(r) * q4_row_b + b * 18;
                uint8_t* vp = h_vq4.data() + static_cast<size_t>(r) * q4_row_b + b * 18;
                const uint16_t dk = f32_to_f16_bits(nd(rng) * 0.08f);
                const uint16_t dv = f32_to_f16_bits(nd(rng) * 0.08f);
                std::memcpy(kp, &dk, 2); std::memcpy(vp, &dv, 2);
                for (int j = 0; j < 16; ++j) {
                    kp[2 + j] = static_cast<uint8_t>(u8(rng));
                    vp[2 + j] = static_cast<uint8_t>(u8(rng));
                }
            }
        }
        float *d_q = nullptr, *d_qf = nullptr;
        uint8_t *d_kq4 = nullptr, *d_vq4 = nullptr;
        int32_t *d_pt = nullptr, *d_ids = nullptr, *d_st = nullptr;
        uint16_t *d_o_ref = nullptr, *d_o_v4 = nullptr;
        const size_t o_elems = static_cast<size_t>(n_q) * ld16;
        CK(cudaMalloc(&d_q, h_q.size() * 4)); CK(cudaMalloc(&d_qf, h_qf.size() * 4));
        CK(cudaMalloc(&d_kq4, h_kq4.size())); CK(cudaMalloc(&d_vq4, h_vq4.size()));
        CK(cudaMalloc(&d_pt, h_pt.size() * 4)); CK(cudaMalloc(&d_ids, h_ids.size() * 4));
        CK(cudaMalloc(&d_st, h_steps.size() * 4));
        CK(cudaMalloc(&d_o_ref, o_elems * 2)); CK(cudaMalloc(&d_o_v4, o_elems * 2));
        CK(cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_qf, h_qf.data(), h_qf.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_kq4, h_kq4.data(), h_kq4.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_vq4, h_vq4.data(), h_vq4.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_st, h_steps.data(), h_steps.size() * 4, cudaMemcpyHostToDevice));

        strata::kernels::QsaAttnPools pools{};
        pools.k_q4 = d_kq4; pools.v_q4 = d_vq4; pools.page_table = d_pt;
        for (bool rot : {false, true}) {
            CK(cudaMemset(d_o_ref, 0xEE, o_elems * 2));
            const bool ref_ok = try_qsa_prompt_attn_q4_v3_agx(
                d_q, pools, d_ids, d_st, cap, s, d_qf, d_o_ref, ld16, n_q, rot, 1, nullptr);
            CK(cudaDeviceSynchronize());
            std::vector<uint16_t> h_ref(o_elems);
            CK(cudaMemcpy(h_ref.data(), d_o_ref, o_elems * 2, cudaMemcpyDeviceToHost));
            std::vector<float> f_ref(static_cast<size_t>(n_q) * n_head * hd);
            for (int qi = 0; qi < n_q; ++qi)
                for (int c = 0; c < n_head * hd; ++c)
                    f_ref[static_cast<size_t>(qi) * n_head * hd + c] = f16_bits_to_f32(h_ref[static_cast<size_t>(qi) * ld16 + c]);

            for (int mode : {3, 4}) {
                CK(cudaMemset(d_o_v4, 0xEE, o_elems * 2));
                const bool v4_ok = try_qsa_prompt_attn_q4_v4_agx(
                    d_q, pools, d_ids, d_st, cap, s, d_qf, d_o_v4, ld16, n_q, rot, mode, nullptr);
                CK(cudaDeviceSynchronize());
                std::vector<uint16_t> h_got(o_elems);
                CK(cudaMemcpy(h_got.data(), d_o_v4, o_elems * 2, cudaMemcpyDeviceToHost));
                std::vector<float> f_got(f_ref.size());
                bool pad_ok = true;
                for (int qi = 0; qi < n_q; ++qi) {
                    for (int c = 0; c < n_head * hd; ++c)
                        f_got[static_cast<size_t>(qi) * n_head * hd + c] = f16_bits_to_f32(h_got[static_cast<size_t>(qi) * ld16 + c]);
                    for (int c = n_head * hd; c < ld16; ++c)
                        if (h_got[static_cast<size_t>(qi) * ld16 + c] != 0xEEEEu) pad_ok = false;
                }
                const ParityMetrics pm = compute_metrics(f_got.data(), f_ref.data(), n_q, n_head * hd);
                const bool pass = ref_ok && v4_ok && pad_ok && pm.max_row_kl < 1e-4 &&
                                  (mode == 3 ? (pm.cos_sim > 0.99999 && pm.max_abs < 2e-3) : (pm.cos_sim > 0.999));
                std::printf("[QSA V4 mode=%d rot=%d] max_abs=%.3e cos=%.6f KL=%.2e pad=%s -> %s\n",
                            mode, int(rot), pm.max_abs, pm.cos_sim, pm.max_row_kl,
                            pad_ok ? "OK" : "FAIL", pass ? "PASS" : "FAIL");
                ok &= pass;
            }
        }
        CK(cudaFree(d_q)); CK(cudaFree(d_qf)); CK(cudaFree(d_kq4)); CK(cudaFree(d_vq4));
        CK(cudaFree(d_pt)); CK(cudaFree(d_ids)); CK(cudaFree(d_st)); CK(cudaFree(d_o_ref)); CK(cudaFree(d_o_v4));
    }

    // ---- Stage 2B: QSA Select u16 (INT8 + FP16) 100% exact recall vs Fused Top-K baseline ----
    {
        const int64_t nq = 73, max_blocks = 1200, cap = 2048;
        const int kH = 4, kD = 128, kR = 4;
        std::vector<float> h_pooled(static_cast<size_t>(max_blocks) * kD);
        std::vector<float> h_dead(kD, 0.05f);
        std::vector<float> h_q(static_cast<size_t>(nq) * kH * kD);
        for (float& v : h_pooled) v = nd(rng);
        for (float& v : h_q) v = nd(rng);
        // Inject intentional near-tie blocks (same BF16 upper 16 bits, distinct FP32 lower bits) at high block indices.
        for (int b = 1000; b < 1100; ++b) {
            for (int d = 0; d < kD; ++d) {
                h_pooled[static_cast<size_t>(b) * kD + d] = h_pooled[static_cast<size_t>(100) * kD + d] * (1.0f + 1e-4f * float(b - 1000));
            }
        }
        std::vector<int32_t> h_steps(static_cast<size_t>(nq) * strata::kernels::kStepCount, 0);
        for (int64_t qi = 0; qi < nq; ++qi) {
            const int n_kv = static_cast<int>(max_blocks * kR - 1 - (qi % 3));
            h_steps[qi * strata::kernels::kStepCount + strata::kernels::kStepNKv] = n_kv;
            h_steps[qi * strata::kernels::kStepCount + strata::kernels::kStepNBid] = n_kv / kR;
            h_steps[qi * strata::kernels::kStepCount + strata::kernels::kStepWidth] = 2048;
        }
        float *d_pooled_f = nullptr, *d_dead = nullptr, *d_q = nullptr;
        void *d_inplace = nullptr, *d_scr = nullptr;
        int32_t *d_steps = nullptr, *d_ids_ref = nullptr, *d_ids_u16 = nullptr;
        const size_t scr_b = static_cast<size_t>(nq) * static_cast<size_t>(max_blocks) * 4u + (4ull << 20);
        CK(cudaMalloc(&d_pooled_f, h_pooled.size() * 4));
        CK(cudaMalloc(&d_dead, h_dead.size() * 4));
        CK(cudaMalloc(&d_q, h_q.size() * 4));
        CK(cudaMalloc(&d_inplace, static_cast<size_t>(max_blocks) * 256u));
        CK(cudaMalloc(&d_scr, scr_b));
        CK(cudaMalloc(&d_steps, h_steps.size() * 4));
        CK(cudaMalloc(&d_ids_ref, static_cast<size_t>(nq) * cap * 4));
        CK(cudaMalloc(&d_ids_u16, static_cast<size_t>(nq) * cap * 4));
        CK(cudaMemcpy(d_pooled_f, h_pooled.data(), h_pooled.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_dead, h_dead.data(), h_dead.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_steps, h_steps.data(), h_steps.size() * 4, cudaMemcpyHostToDevice));

        for (int zmode : {static_cast<int>(strata::agx::kQsaZsInt8KGrp32),
                          static_cast<int>(strata::agx::kQsaZsFp16)}) {
            const bool q_ok = qsa_zs_quantize_fp32_to_inplace(d_pooled_f, d_inplace, max_blocks, zmode, nullptr);
            // Pre-poison ids with raw float 1.0f (0x3F800000) to catch any unwritten cell -> Xid 31 regression.
            CK(cudaMemset(d_ids_ref, 0x3F, static_cast<size_t>(nq) * cap * 4));
            CK(cudaMemset(d_ids_u16, 0x3F, static_cast<size_t>(nq) * cap * 4));
            const bool r1 = qsa_zs_pf_fused_select_direct_agx(
                d_inplace, zmode, d_dead, d_q, d_steps, nq, max_blocks, cap, d_ids_ref, d_scr, scr_b, max_blocks, nullptr);
            const bool r2 = qsa_zs_pf_u16_select_direct_agx(
                d_inplace, zmode, d_dead, d_q, d_steps, nq, max_blocks, cap, d_ids_u16, d_scr, scr_b, max_blocks, nullptr);
            CK(cudaDeviceSynchronize());
            std::vector<int32_t> id1(static_cast<size_t>(nq) * cap), id2(static_cast<size_t>(nq) * cap);
            CK(cudaMemcpy(id1.data(), d_ids_ref, id1.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(id2.data(), d_ids_u16, id2.size() * 4, cudaMemcpyDeviceToHost));
            size_t mismatches = 0;
            size_t oob_ids = 0;
            for (int64_t qi = 0; qi < nq; ++qi) {
                const int n_kv = h_steps[qi * strata::kernels::kStepCount + strata::kernels::kStepNKv];
                const int w = h_steps[qi * strata::kernels::kStepCount + strata::kernels::kStepWidth];
                for (int c = 0; c < w; ++c) {
                    const size_t idx = static_cast<size_t>(qi) * cap + static_cast<size_t>(c);
                    if (id1[idx] != id2[idx]) ++mismatches;
                    if (id2[idx] < 0 || id2[idx] >= n_kv) ++oob_ids;
                }
            }
            const bool pass = q_ok && r1 && r2 && (mismatches == 0u) && (oob_ids == 0u);
            std::printf("[QSA Select u16 zmode=%d nq=%lld] exact_cell_mismatches=%zu oob=%zu -> %s\n",
                        zmode, (long long) nq, mismatches, oob_ids, pass ? "PASS" : "FAIL");
            ok &= pass;
        }
        CK(cudaFree(d_pooled_f)); CK(cudaFree(d_dead)); CK(cudaFree(d_q)); CK(cudaFree(d_inplace));
        CK(cudaFree(d_scr)); CK(cudaFree(d_steps)); CK(cudaFree(d_ids_ref)); CK(cudaFree(d_ids_u16));
    }

    // ---- Stage 2C: PF_131K (>65,535 tokens) OOB & Poison-Canary Regression Gate for QSA U16 + QSA V4 ----
    {
        const int64_t nq = 73, n_kv_131k = 131072, max_blocks = 32768, cap = 2048;
        const int kH = 4, kD = 128, kR = 4;
        std::vector<float> h_pooled(static_cast<size_t>(max_blocks) * kD);
        std::vector<float> h_dead(kD, 0.05f);
        std::vector<float> h_q(static_cast<size_t>(nq) * kH * kD);
        for (float& v : h_pooled) v = nd(rng);
        for (float& v : h_q) v = nd(rng);
        // Inject >1024-block dense BF16 cut-bin tie storm spanning >65,535-token indices (b=28000..29200 -> cells 112000..116800)
        for (int b = 28000; b < 29200; ++b) {
            for (int d = 0; d < kD; ++d) {
                h_pooled[static_cast<size_t>(b) * kD + d] =
                    h_pooled[static_cast<size_t>(1000) * kD + d] * (1.0f + 1e-6f * float(b - 28000));
            }
        }
        std::vector<int32_t> h_steps(static_cast<size_t>(nq) * strata::kernels::kStepCount, 0);
        for (int64_t qi = 0; qi < nq; ++qi) {
            const int n_kv = static_cast<int>(n_kv_131k - 1 - (qi % 3));
            h_steps[qi * strata::kernels::kStepCount + strata::kernels::kStepNKv] = n_kv;
            h_steps[qi * strata::kernels::kStepCount + strata::kernels::kStepNBid] = n_kv / kR;
            h_steps[qi * strata::kernels::kStepCount + strata::kernels::kStepWidth] = 2048;
        }
        float *d_pooled_f = nullptr, *d_dead = nullptr, *d_q = nullptr;
        void *d_inplace = nullptr, *d_scr = nullptr;
        int32_t *d_steps = nullptr, *d_ids_ref = nullptr, *d_ids_u16 = nullptr;
        const size_t scr_b = static_cast<size_t>(256) * static_cast<size_t>(max_blocks) * 4u;
        CK(cudaMalloc(&d_pooled_f, h_pooled.size() * 4));
        CK(cudaMalloc(&d_dead, h_dead.size() * 4));
        CK(cudaMalloc(&d_q, h_q.size() * 4));
        CK(cudaMalloc(&d_inplace, static_cast<size_t>(max_blocks) * 256u));
        CK(cudaMalloc(&d_scr, scr_b));
        CK(cudaMalloc(&d_steps, h_steps.size() * 4));
        CK(cudaMalloc(&d_ids_ref, static_cast<size_t>(nq) * cap * 4));
        CK(cudaMalloc(&d_ids_u16, static_cast<size_t>(nq) * cap * 4));
        CK(cudaMemcpy(d_pooled_f, h_pooled.data(), h_pooled.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_dead, h_dead.data(), h_dead.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_steps, h_steps.data(), h_steps.size() * 4, cudaMemcpyHostToDevice));

        for (int zmode : {static_cast<int>(strata::agx::kQsaZsInt8KGrp32),
                          static_cast<int>(strata::agx::kQsaZsFp16)}) {
            const bool q_ok = qsa_zs_quantize_fp32_to_inplace(d_pooled_f, d_inplace, max_blocks, zmode, nullptr);
            CK(cudaMemset(d_ids_ref, 0x3F, static_cast<size_t>(nq) * cap * 4));
            CK(cudaMemset(d_ids_u16, 0x3F, static_cast<size_t>(nq) * cap * 4));
            const bool r1 = qsa_zs_pf_fused_select_direct_agx(
                d_inplace, zmode, d_dead, d_q, d_steps, nq, max_blocks, cap, d_ids_ref, d_scr, scr_b, max_blocks, nullptr);
            const bool r2 = qsa_zs_pf_u16_select_direct_agx(
                d_inplace, zmode, d_dead, d_q, d_steps, nq, max_blocks, cap, d_ids_u16, d_scr, scr_b, max_blocks, nullptr);
            CK(cudaDeviceSynchronize());
            std::vector<int32_t> id1(static_cast<size_t>(nq) * cap), id2(static_cast<size_t>(nq) * cap);
            CK(cudaMemcpy(id1.data(), d_ids_ref, id1.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(id2.data(), d_ids_u16, id2.size() * 4, cudaMemcpyDeviceToHost));
            size_t mismatches = 0, oob_ids = 0, high_gt65k = 0;
            for (int64_t qi = 0; qi < nq; ++qi) {
                const int n_kv = h_steps[qi * strata::kernels::kStepCount + strata::kernels::kStepNKv];
                const int w = h_steps[qi * strata::kernels::kStepCount + strata::kernels::kStepWidth];
                for (int c = 0; c < w; ++c) {
                    const size_t idx = static_cast<size_t>(qi) * cap + static_cast<size_t>(c);
                    if (id1[idx] != id2[idx]) ++mismatches;
                    if (id2[idx] < 0 || id2[idx] >= n_kv) ++oob_ids;
                    if (id2[idx] > 65535) ++high_gt65k;
                }
            }
            const bool pass = q_ok && r1 && r2 && (mismatches == 0u) && (oob_ids == 0u) && (high_gt65k > 0u);
            std::printf("[PF_131K QSA Select U16 zmode=%d n_kv=%lld] mismatches=%zu oob=%zu gt65k=%zu -> %s\n",
                        zmode, (long long) n_kv_131k, mismatches, oob_ids, high_gt65k, pass ? "PASS" : "FAIL");
            ok &= pass;
        }

        // Feed the >65,535-cell selected `d_ids_u16` straight into QSA V4 mode=3 vs production gated_agx
        // over 2,048 UNALIASED physical pages (`page_size=64` -> 131,072 distinct KV rows, ~75 MiB VRAM),
        // PLUS verify `resolve_rows32` `cell < n_kv` OOB guard rejects poisoned `0x3F3F3F3F` without Xid 31.
        {
            auto s = strata::kernels::qsa_real_shapes();
            s.page_size = 64;  // 131,072 / 64 = 2,048 distinct unaliased physical pages.
            const int n_head = static_cast<int>(s.n_head);
            const int n_kv_h = static_cast<int>(s.n_head_kv);
            const int hd = static_cast<int>(s.head_dim);
            const int pg_sz = static_cast<int>(s.page_size);
            const int q4_row_b = (hd / 32) * 18;
            const int n_pages_131k = static_cast<int>((n_kv_131k + pg_sz - 1) / pg_sz);
            const int phys_pages = n_pages_131k;  // 100% unaliased (2,048 unique physical pages)
            const int ld16 = n_head * hd + 64;
            std::vector<int32_t> h_pt(static_cast<size_t>(n_pages_131k));
            for (int i = 0; i < n_pages_131k; ++i) h_pt[static_cast<size_t>(i)] = phys_pages - 1 - i;
            std::vector<float> h_qa(static_cast<size_t>(nq) * n_head * hd);
            std::vector<float> h_qfa(static_cast<size_t>(nq) * n_head * 2 * hd);
            for (size_t i = 0; i < h_qa.size(); ++i) h_qa[i] = nd(rng) * ((i % 37 == 0) ? 25.0f : 1.0f);
            for (float& v : h_qfa) v = nd(rng) * 2.0f;
            const int total_rows = phys_pages * n_kv_h * pg_sz;
            std::vector<uint8_t> h_kq4(static_cast<size_t>(total_rows) * q4_row_b, 0u);
            std::vector<uint8_t> h_vq4(static_cast<size_t>(total_rows) * q4_row_b, 0u);
            // Fast deterministic fill across 262,144 unaliased rows (~75.5 MiB K+V).
            uint32_t xs = 0x9E3779B9u;
            auto xnext = [&]() -> uint32_t { xs ^= xs << 13; xs ^= xs >> 17; xs ^= xs << 5; return xs; };
            uint16_t sc_lut[64];
            for (int i = 0; i < 64; ++i) sc_lut[i] = f32_to_f16_bits((float(i) - 31.5f) * 0.004f);
            for (int r = 0; r < total_rows; ++r) {
                uint8_t* kr = h_kq4.data() + static_cast<size_t>(r) * q4_row_b;
                uint8_t* vr = h_vq4.data() + static_cast<size_t>(r) * q4_row_b;
                for (int b = 0; b < hd / 32; ++b) {
                    const uint32_t w0 = xnext();
                    const uint16_t dk = sc_lut[w0 & 63u];
                    const uint16_t dv = sc_lut[(w0 >> 6) & 63u];
                    std::memcpy(kr + b * 18, &dk, 2);
                    std::memcpy(vr + b * 18, &dv, 2);
                    uint32_t kq[4] = {xnext(), xnext(), xnext(), xnext()};
                    uint32_t vq[4] = {xnext(), xnext(), xnext(), xnext()};
                    std::memcpy(kr + b * 18 + 2, kq, 16);
                    std::memcpy(vr + b * 18 + 2, vq, 16);
                }
            }
            float *d_qa = nullptr, *d_qfa = nullptr;
            uint8_t *d_kq4 = nullptr, *d_vq4 = nullptr;
            int32_t* d_pt = nullptr;
            uint16_t *d_o_ref = nullptr, *d_o_v4 = nullptr;
            const size_t o_elems = static_cast<size_t>(nq) * ld16;
            CK(cudaMalloc(&d_qa, h_qa.size() * 4)); CK(cudaMalloc(&d_qfa, h_qfa.size() * 4));
            CK(cudaMalloc(&d_kq4, h_kq4.size())); CK(cudaMalloc(&d_vq4, h_vq4.size()));
            CK(cudaMalloc(&d_pt, h_pt.size() * 4));
            CK(cudaMalloc(&d_o_ref, o_elems * 2)); CK(cudaMalloc(&d_o_v4, o_elems * 2));
            CK(cudaMemcpy(d_qa, h_qa.data(), h_qa.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_qfa, h_qfa.data(), h_qfa.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_kq4, h_kq4.data(), h_kq4.size(), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_vq4, h_vq4.data(), h_vq4.size(), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * 4, cudaMemcpyHostToDevice));
            strata::kernels::QsaAttnPools pools{};
            pools.k_q4 = d_kq4; pools.v_q4 = d_vq4; pools.page_table = d_pt;
            const bool r_ok = try_qsa_prompt_attn_gated_agx(
                d_qa, pools, d_ids_u16, d_steps, cap, s, d_qfa, d_o_ref, ld16, nq, true, nullptr);
            const bool v4_ok = try_qsa_prompt_attn_q4_v4_agx(
                d_qa, pools, d_ids_u16, d_steps, cap, s, d_qfa, d_o_v4, ld16, nq, true, 3, nullptr);
            CK(cudaDeviceSynchronize());
            std::vector<uint16_t> h_ref(o_elems), h_got(o_elems);
            CK(cudaMemcpy(h_ref.data(), d_o_ref, o_elems * 2, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_got.data(), d_o_v4, o_elems * 2, cudaMemcpyDeviceToHost));
            std::vector<float> f_ref(static_cast<size_t>(nq) * n_head * hd), f_got(static_cast<size_t>(nq) * n_head * hd);
            for (int64_t qi = 0; qi < nq; ++qi)
                for (int c = 0; c < n_head * hd; ++c) {
                    f_ref[static_cast<size_t>(qi) * n_head * hd + c] = f16_bits_to_f32(h_ref[static_cast<size_t>(qi) * ld16 + c]);
                    f_got[static_cast<size_t>(qi) * n_head * hd + c] = f16_bits_to_f32(h_got[static_cast<size_t>(qi) * ld16 + c]);
                }
            const ParityMetrics pm = compute_metrics(f_got.data(), f_ref.data(), static_cast<int>(nq), n_head * hd);

            // Inject a poisoned OOB cell `0x3F3F3F3F` into d_ids_u16[0] and verify V4's `cell < n_kv` guard
            // skips it cleanly without illegal memory access (zero Xid 31).
            const int32_t poison_cell = 0x3F3F3F3F;
            CK(cudaMemcpy(d_ids_u16, &poison_cell, sizeof(int32_t), cudaMemcpyHostToDevice));
            const bool oob_ok = try_qsa_prompt_attn_q4_v4_agx(
                d_qa, pools, d_ids_u16, d_steps, cap, s, d_qfa, d_o_v4, ld16, nq, true, 3, nullptr);
            CK(cudaDeviceSynchronize());

            const bool pass = r_ok && v4_ok && oob_ok && pm.max_row_kl < 1e-4 && pm.cos_sim > 0.99999 && pm.max_abs < 2e-3;
            std::printf("[PF_131K QSA V4 m3 unaliased=%dpg] max_abs=%.3e cos=%.6f KL=%.2e oob_guard=%s -> %s\n",
                        phys_pages, pm.max_abs, pm.cos_sim, pm.max_row_kl, oob_ok ? "OK" : "FAIL", pass ? "PASS" : "FAIL");
            ok &= pass;

            // Causal prefill parity (`n_q=80`, `w=1..80`, `cap=2051`, outlier Q/K/V): V4 mode=3 vs gated_agx.
            {
                const int cq = 80;
                std::vector<int32_t> h_cst(static_cast<size_t>(cq) * strata::kernels::kStepCount, 0);
                std::vector<int32_t> h_cid(static_cast<size_t>(cq) * cap, -1);
                for (int qi = 0; qi < cq; ++qi) {
                    h_cst[static_cast<size_t>(qi) * strata::kernels::kStepCount + strata::kernels::kStepPos]   = qi;
                    h_cst[static_cast<size_t>(qi) * strata::kernels::kStepCount + strata::kernels::kStepNKv]   = qi + 1;
                    h_cst[static_cast<size_t>(qi) * strata::kernels::kStepCount + strata::kernels::kStepNBid]  = (qi + 1) / 4;
                    h_cst[static_cast<size_t>(qi) * strata::kernels::kStepCount + strata::kernels::kStepWidth] = qi + 1;
                    for (int c = 0; c <= qi; ++c) h_cid[static_cast<size_t>(qi) * cap + c] = c;
                }
                std::vector<float> h_cq(static_cast<size_t>(cq) * n_head * hd);
                std::vector<float> h_cqf(static_cast<size_t>(cq) * n_head * 2 * hd);
                for (size_t i = 0; i < h_cq.size(); ++i) h_cq[i] = nd(rng) * ((i % 29 == 0) ? 50.0f : 1.0f);
                for (float& v : h_cqf) v = nd(rng) * 2.0f;
                float *d_cq = nullptr, *d_cqf = nullptr;
                int32_t *d_cst = nullptr, *d_cid = nullptr;
                uint16_t *d_cref = nullptr, *d_cv4 = nullptr;
                const size_t co_elems = static_cast<size_t>(cq) * ld16;
                CK(cudaMalloc(&d_cq, h_cq.size() * 4)); CK(cudaMalloc(&d_cqf, h_cqf.size() * 4));
                CK(cudaMalloc(&d_cst, h_cst.size() * 4)); CK(cudaMalloc(&d_cid, h_cid.size() * 4));
                CK(cudaMalloc(&d_cref, co_elems * 2)); CK(cudaMalloc(&d_cv4, co_elems * 2));
                CK(cudaMemcpy(d_cq, h_cq.data(), h_cq.size() * 4, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(d_cqf, h_cqf.data(), h_cqf.size() * 4, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(d_cst, h_cst.data(), h_cst.size() * 4, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(d_cid, h_cid.data(), h_cid.size() * 4, cudaMemcpyHostToDevice));
                const bool cg_ok = try_qsa_prompt_attn_gated_agx(
                    d_cq, pools, d_cid, d_cst, cap, s, d_cqf, d_cref, ld16, cq, true, nullptr);
                const bool cv_ok = try_qsa_prompt_attn_q4_v4_agx(
                    d_cq, pools, d_cid, d_cst, cap, s, d_cqf, d_cv4, ld16, cq, true, 3, nullptr);
                CK(cudaDeviceSynchronize());
                std::vector<uint16_t> hc_ref(co_elems), hc_got(co_elems);
                CK(cudaMemcpy(hc_ref.data(), d_cref, co_elems * 2, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(hc_got.data(), d_cv4, co_elems * 2, cudaMemcpyDeviceToHost));
                std::vector<float> fc_ref(static_cast<size_t>(cq) * n_head * hd), fc_got(static_cast<size_t>(cq) * n_head * hd);
                for (int qi = 0; qi < cq; ++qi)
                    for (int c = 0; c < n_head * hd; ++c) {
                        fc_ref[static_cast<size_t>(qi) * n_head * hd + c] = f16_bits_to_f32(hc_ref[static_cast<size_t>(qi) * ld16 + c]);
                        fc_got[static_cast<size_t>(qi) * n_head * hd + c] = f16_bits_to_f32(hc_got[static_cast<size_t>(qi) * ld16 + c]);
                    }
                const ParityMetrics cpm = compute_metrics(fc_got.data(), fc_ref.data(), cq, n_head * hd);
                const bool cpass = cg_ok && cv_ok && cpm.max_row_kl < 1e-4 && cpm.cos_sim > 0.99999 && cpm.max_abs < 2e-3;
                std::printf("[Causal QSA nq=%d V4 m3 vs gated] max_abs=%.3e cos=%.6f KL=%.2e -> %s\n",
                            cq, cpm.max_abs, cpm.cos_sim, cpm.max_row_kl, cpass ? "PASS" : "FAIL");
                ok &= cpass;
                CK(cudaFree(d_cq)); CK(cudaFree(d_cqf)); CK(cudaFree(d_cst)); CK(cudaFree(d_cid));
                CK(cudaFree(d_cref)); CK(cudaFree(d_cv4));
            }

            CK(cudaFree(d_qa)); CK(cudaFree(d_qfa)); CK(cudaFree(d_kq4)); CK(cudaFree(d_vq4));
            CK(cudaFree(d_pt)); CK(cudaFree(d_o_ref)); CK(cudaFree(d_o_v4));
        }
        CK(cudaFree(d_pooled_f)); CK(cudaFree(d_dead)); CK(cudaFree(d_q)); CK(cudaFree(d_inplace));
        CK(cudaFree(d_scr)); CK(cudaFree(d_steps)); CK(cudaFree(d_ids_ref)); CK(cudaFree(d_ids_u16));
    }

    // ---- Stage 3: hc_write K256 + combine_write K256 (FP32 m.R 0-ULP + DevS28Table writer-stamp hit & invalidation) ----
    {
        const int64_t T = 67, N = 2048, HC = 4, D = N * HC, LR = 256, K = 8;
        const float eps = 1e-6f;
        std::vector<float> h_R0(T * D), h_bo(T * N), h_inj(T * HC), h_wn(D);
        std::vector<float> h_dm(T * K * N), h_w(T * K, 1.0f / float(K)), h_sh(T * N), h_sg(T);
        std::vector<int32_t> h_slot(T * K);
        std::vector<uint16_t> h_wd(LR * D), h_wu(D * LR), h_wi(HC * D);
        for (float& v : h_R0) v = nd(rng);
        for (float& v : h_bo) v = nd(rng);
        for (float& v : h_inj) v = nd(rng);
        for (float& v : h_wn) v = 0.85f + 0.1f * nd(rng);
        for (float& v : h_dm) v = nd(rng);
        for (float& v : h_sh) v = nd(rng);
        for (float& v : h_sg) v = nd(rng);
        for (int64_t i = 0; i < T * K; ++i) h_slot[i] = static_cast<int32_t>(i);
        for (auto& v : h_wd) v = f32_to_bf16_bits_h(nd(rng) * 0.05f);
        for (auto& v : h_wu) v = f32_to_bf16_bits_h(nd(rng) * 0.05f);
        for (auto& v : h_wi) v = f32_to_bf16_bits_h(nd(rng) * 0.05f);

        // FP64 oracle for non-combine hc_write (exact upstream gr_write_kernel: w = 2*sigmoid(inj/HC))
        std::vector<float> ref_R(T * D), ref_grs(T * HC);
        for (int64_t t = 0; t < T; ++t) {
            for (int c = 0; c < HC; ++c) {
                double ss = 0.0;
                const double sc = 2.0 / (1.0 + std::exp(-double(h_inj[t * HC + c]) / double(HC)));
                for (int d = 0; d < N; ++d) {
                    const double r = double(h_R0[(t * HC + c) * N + d]) + double(h_bo[t * N + d]) * sc;
                    ref_R[(t * HC + c) * N + d] = static_cast<float>(r);
                    ss += r * r;
                }
                ref_grs[t * HC + c] = static_cast<float>(1.0 / std::sqrt(ss / double(N) + double(eps)));
            }
        }
        // FP64 oracle for combine_write_norm_i8 applied on top of ref_R
        std::vector<float> ref_R_cw(T * D), ref_grs_cw(T * HC);
        for (int64_t t = 0; t < T; ++t) {
            const double g = 1.0 / (1.0 + std::exp(-double(h_sg[t])));
            std::vector<double> bo_cw(static_cast<size_t>(N), 0.0);
            for (int d = 0; d < N; ++d) {
                double acc = 0.0;
                for (int e = 0; e < K; ++e) {
                    acc += double(h_w[t * K + e]) * double(h_dm[static_cast<size_t>(h_slot[t * K + e]) * N + d]);
                }
                bo_cw[static_cast<size_t>(d)] = acc + double(h_sh[t * N + d]) * g;
            }
            for (int c = 0; c < HC; ++c) {
                double ss = 0.0;
                const double sc = 2.0 / (1.0 + std::exp(-double(h_inj[t * HC + c]) / double(HC)));
                for (int d = 0; d < N; ++d) {
                    const double r = double(ref_R[(t * HC + c) * N + d]) + bo_cw[static_cast<size_t>(d)] * sc;
                    ref_R_cw[(t * HC + c) * N + d] = static_cast<float>(r);
                    ss += r * r;
                }
                ref_grs_cw[t * HC + c] = static_cast<float>(1.0 / std::sqrt(ss / double(N) + double(eps)));
            }
        }

        float *d_R = nullptr, *d_bo = nullptr, *d_inj = nullptr, *d_inj_alt = nullptr, *d_wn = nullptr, *d_grs = nullptr;
        float *d_dm = nullptr, *d_w = nullptr, *d_sh = nullptr, *d_sg = nullptr, *d_mix = nullptr;
        int32_t* d_slot = nullptr;
        uint16_t *d_wd = nullptr, *d_wu = nullptr, *d_wi = nullptr, *d_mbf = nullptr, *d_mh = nullptr;
        CK(cudaMalloc(&d_R, h_R0.size() * 4)); CK(cudaMalloc(&d_bo, h_bo.size() * 4));
        CK(cudaMalloc(&d_inj, h_inj.size() * 4)); CK(cudaMalloc(&d_inj_alt, h_inj.size() * 4));
        CK(cudaMalloc(&d_wn, h_wn.size() * 4)); CK(cudaMalloc(&d_grs, T * HC * 4));
        CK(cudaMalloc(&d_dm, h_dm.size() * 4)); CK(cudaMalloc(&d_w, h_w.size() * 4));
        CK(cudaMalloc(&d_sh, h_sh.size() * 4)); CK(cudaMalloc(&d_sg, h_sg.size() * 4));
        CK(cudaMalloc(&d_slot, h_slot.size() * 4)); CK(cudaMalloc(&d_mix, T * N * 4));
        CK(cudaMalloc(&d_wd, h_wd.size() * 2)); CK(cudaMalloc(&d_wu, h_wu.size() * 2));
        CK(cudaMalloc(&d_wi, h_wi.size() * 2)); CK(cudaMalloc(&d_mbf, T * N * 2)); CK(cudaMalloc(&d_mh, T * N * 2));
        CK(cudaMemcpy(d_R, h_R0.data(), h_R0.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_bo, h_bo.data(), h_bo.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_inj, h_inj.data(), h_inj.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_wn, h_wn.data(), h_wn.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_dm, h_dm.data(), h_dm.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_w, h_w.data(), h_w.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_sh, h_sh.data(), h_sh.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_sg, h_sg.data(), h_sg.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_slot, h_slot.data(), h_slot.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_wd, h_wd.data(), h_wd.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_wu, h_wu.data(), h_wu.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_wi, h_wi.data(), h_wi.size() * 2, cudaMemcpyHostToDevice));

        pf_hc_k256_prequant_clear_agx();
        const bool reg_ok = pf_hc_k256_register_hc_pair_bf16_agx(d_wd, d_wd, d_wu, d_wu, D, LR, HC, nullptr);
        const bool w_ok = try_pf_hc_k256_write_norm_i8_agx(
            d_R, d_bo, d_inj, HC, d_wn, nullptr, nullptr, eps, d_grs, T, N, HC, nullptr);
        const bool stamped_after_w = pf_hc_k256_has_xn_stamp_agx(d_R, d_wn, T, nullptr);
        // Consume stamp via down_silu (compute_rs=false -> skips m.R re-read, computes inj from L2-hot xn_i8)
        const bool down_ok = try_pf_hc_k256_down_silu_agx(
            d_R, d_grs, d_wn, d_wd, d_wu, d_wi, d_inj_alt, T, N, HC, LR, eps, /*compute_rs=*/false, nullptr);
        const bool cleared_after_down = !pf_hc_k256_has_xn_stamp_agx(d_R, d_wn, T, nullptr);
        const bool up_ok = try_pf_hc_k256_upmix_agx(d_wu, d_R, d_grs, d_wn, d_mix, d_mbf, d_mh, T, N, HC, LR, nullptr);
        CK(cudaDeviceSynchronize());

        std::vector<float> got_R(T * D), got_grs(T * HC), got_mix(T * N), got_inj(T * HC);
        CK(cudaMemcpy(got_R.data(), d_R, got_R.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(got_grs.data(), d_grs, got_grs.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(got_mix.data(), d_mix, got_mix.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(got_inj.data(), d_inj_alt, got_inj.size() * 4, cudaMemcpyDeviceToHost));
        double max_r_err = 0.0, max_grs_err = 0.0;
        for (size_t i = 0; i < ref_R.size(); ++i) max_r_err = std::max(max_r_err, std::abs(double(got_R[i]) - double(ref_R[i])));
        for (size_t i = 0; i < ref_grs.size(); ++i) max_grs_err = std::max(max_grs_err, std::abs(double(got_grs[i]) - double(ref_grs[i])));

        // FP64 reference for the chained down_silu + exact FP32 inj + upmix (with /HC before SiLU)
        std::vector<float> ref_mix(T * N, 0.0f), ref_inj(T * HC, 0.0f);
        std::vector<double> xn_s(D), lo_s(LR), gated_s(D);
        for (int64_t t = 0; t < T; ++t) {
            for (int c = 0; c < HC; ++c) {
                const double rs = double(ref_grs[t * HC + c]);
                for (int d = 0; d < N; ++d) {
                    xn_s[c * N + d] = double(ref_R[(t * HC + c) * N + d]) * rs * double(h_wn[c * N + d]);
                }
            }
            for (int j = 0; j < HC; ++j) {
                double s = 0.0;
                for (int d = 0; d < D; ++d) s += xn_s[d] * double(bf16_bits_to_f32_h(h_wi[j * D + d]));
                ref_inj[t * HC + j] = static_cast<float>(s);
            }
            for (int l = 0; l < LR; ++l) {
                double s = 0.0;
                for (int d = 0; d < D; ++d) s += xn_s[d] * double(bf16_bits_to_f32_h(h_wd[l * D + d]));
                const double xs = s / double(HC);
                lo_s[l] = xs / (1.0 + std::exp(-xs));
            }
            for (int d = 0; d < D; ++d) {
                double s = 0.0;
                for (int l = 0; l < LR; ++l) s += lo_s[l] * double(bf16_bits_to_f32_h(h_wu[d * LR + l]));
                gated_s[d] = s;
            }
            for (int d = 0; d < N; ++d) {
                double s = 0.0;
                for (int c = 0; c < HC; ++c) s += xn_s[c * N + d] * (1.0 / (1.0 + std::exp(-gated_s[c * N + d])));
                ref_mix[t * N + d] = static_cast<float>(s / double(HC));
            }
        }
        const ParityMetrics mm_s52 = compute_metrics(got_mix.data(), ref_mix.data(), static_cast<int>(T), static_cast<int>(N));
        double max_inj_err = 0.0;
        for (size_t i = 0; i < ref_inj.size(); ++i) max_inj_err = std::max(max_inj_err, std::abs(double(got_inj[i]) - double(ref_inj[i])));

        // Also test combine_write_norm_i8 + FP64 parity + explicit kva_subst invalidation
        const bool cw_ok = try_pf_hc_k256_combine_write_norm_i8_agx(
            d_R, d_dm, false, d_slot, d_w, d_sh, d_sg, d_inj, HC, d_wn, d_wi, d_inj_alt, eps, d_grs, T, N, HC, K, nullptr);
        const bool stamped_after_cw = pf_hc_k256_has_xn_stamp_agx(d_R, d_wn, T, nullptr);
        pf_hc_k256_invalidate_xn_agx(nullptr);
        const bool cleared_after_inv = !pf_hc_k256_has_xn_stamp_agx(d_R, d_wn, T, nullptr);
        CK(cudaDeviceSynchronize());

        std::vector<float> got_R_cw(T * D), got_grs_cw(T * HC);
        CK(cudaMemcpy(got_R_cw.data(), d_R, got_R_cw.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(got_grs_cw.data(), d_grs, got_grs_cw.size() * 4, cudaMemcpyDeviceToHost));
        double max_r_cw = 0.0, max_grs_cw = 0.0;
        for (size_t i = 0; i < ref_R_cw.size(); ++i) max_r_cw = std::max(max_r_cw, std::abs(double(got_R_cw[i]) - double(ref_R_cw[i])));
        for (size_t i = 0; i < ref_grs_cw.size(); ++i) max_grs_cw = std::max(max_grs_cw, std::abs(double(got_grs_cw[i]) - double(ref_grs_cw[i])));

        const bool pass = reg_ok && w_ok && stamped_after_w && down_ok && cleared_after_down && up_ok &&
                          cw_ok && stamped_after_cw && cleared_after_inv &&
                          max_r_err < 1e-5 && max_grs_err < 1e-5 &&
                          mm_s52.cos_sim > 0.999 && mm_s52.max_row_kl < 1e-4 && max_inj_err < 1e-4 &&
                          max_r_cw < 1e-5 && max_grs_cw < 1e-5;
        std::printf("[hc_write K256 T=%lld] max_R=%.2e max_grs=%.2e mix_cos=%.6f mix_KL=%.2e inj=%.2e cw_R=%.2e cw_grs=%.2e stamp=%d/%d inv=%d -> %s\n",
                    (long long) T, max_r_err, max_grs_err, mm_s52.cos_sim, mm_s52.max_row_kl, max_inj_err,
                    max_r_cw, max_grs_cw,
                    int(stamped_after_w), int(cleared_after_down), int(cleared_after_inv), pass ? "PASS" : "FAIL");
        ok &= pass;

        pf_hc_k256_prequant_clear_agx();
        CK(cudaFree(d_R)); CK(cudaFree(d_bo)); CK(cudaFree(d_inj)); CK(cudaFree(d_inj_alt));
        CK(cudaFree(d_wn)); CK(cudaFree(d_grs)); CK(cudaFree(d_dm)); CK(cudaFree(d_w));
        CK(cudaFree(d_sh)); CK(cudaFree(d_sg)); CK(cudaFree(d_slot)); CK(cudaFree(d_mix));
        CK(cudaFree(d_wd)); CK(cudaFree(d_wu)); CK(cudaFree(d_wi)); CK(cudaFree(d_mbf)); CK(cudaFree(d_mh));
    }

    return ok;
}

// =================================================================================================
// 10. DeltaLog Split-4 (M=8, Shared HK=16, HV=32, Strict FP32, 2-Pass Race-Free)
//     Full FP64 parity (max_err <= 1e-6, KL == 0.0), odd-tail grouped G=6, synchronized -80.0f
//     early-flush guard, CUDA-Graph capture/replay, commit_mega Range C 4-byte commit, & guard canaries.
// =================================================================================================
bool test_deltalog_split4_parity() {
    using namespace strata::agx;
    using namespace strata::agx::gdn_replay_ref;
    using namespace strata::agx::gdn_deltalog_ref;

    constexpr int kS = kGdnReplayHeadDim;  // 128
    constexpr size_t kGuard = 64;
    auto fill_guard = [](std::vector<uint8_t>& buf) {
        for (size_t i = 0; i < buf.size(); ++i) buf[i] = static_cast<uint8_t>((i & 1) ? 0xDEu : 0xADu);
    };

    bool ok = true;
    cudaStream_t stream = nullptr;
    CK(cudaStreamCreate(&stream));

    // ---- Subtest A: Full Qwen4 GQA shape (HK=16, HV=32), CUDA-Graph capture + multi-step replay +
    //      exact h + T > 8 flush cadence + single-head -80.0f synchronized flush + commit_mega Range C. ----
    {
        constexpr int HK = 16, HV = 32, C = 2 * HK * kS + HV * kS, ZV = HV * kS;
        constexpr int kConvFloats = C * 3;
        constexpr uint64_t kStateFloats = static_cast<uint64_t>(kS) * HV * kS;
        constexpr uint64_t kGdnFloats = kStateFloats + kConvFloats;
        std::mt19937 rng(47202612u);
        std::normal_distribution<double> nd(0.0, 1.0);

        float* d_state_raw = nullptr;
        float* d_y_raw = nullptr;
        float *d_h = nullptr, *d_qkv = nullptr, *d_gate = nullptr, *d_beta = nullptr, *d_z = nullptr, *d_gamma = nullptr;
        int32_t *d_commit_src = nullptr, *d_commit_dst = nullptr;
        GdnDeltaLogLayerL8* d_ring = nullptr;

        CK(cudaMalloc(&d_state_raw, (kGdnFloats + 2 * kGuard) * sizeof(float)));
        CK(cudaMalloc(&d_y_raw, (static_cast<size_t>(kGdnDeltaLogM) * ZV + 2 * kGuard) * sizeof(float)));
        float* d_state = d_state_raw + kGuard;
        float* d_y = d_y_raw + kGuard;
        std::vector<uint8_t> gpat(kGuard * sizeof(float));
        fill_guard(gpat);
        CK(cudaMemcpy(d_state_raw, gpat.data(), gpat.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_state + kGdnFloats, gpat.data(), gpat.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_y_raw, gpat.data(), gpat.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_y + static_cast<size_t>(kGdnDeltaLogM) * ZV, gpat.data(), gpat.size(), cudaMemcpyHostToDevice));

        CK(cudaMalloc(&d_h, static_cast<size_t>(kGdnDeltaLogM) * C * sizeof(float)));
        CK(cudaMalloc(&d_qkv, static_cast<size_t>(kGdnDeltaLogM) * C * sizeof(float)));
        CK(cudaMalloc(&d_gate, static_cast<size_t>(kGdnDeltaLogM) * HV * sizeof(float)));
        CK(cudaMalloc(&d_beta, static_cast<size_t>(kGdnDeltaLogM) * HV * sizeof(float)));
        CK(cudaMalloc(&d_z, static_cast<size_t>(kGdnDeltaLogM) * ZV * sizeof(float)));
        CK(cudaMalloc(&d_gamma, kS * sizeof(float)));
        CK(cudaMalloc(&d_commit_src, 16 * sizeof(int32_t)));
        CK(cudaMalloc(&d_commit_dst, 16 * sizeof(int32_t)));
        CK(cudaMalloc(&d_ring, sizeof(GdnDeltaLogLayerL8)));
        CK(cudaMemset(d_ring, 0, sizeof(GdnDeltaLogLayerL8)));
        CK(cudaMemset(d_qkv, 0, static_cast<size_t>(kGdnDeltaLogM) * C * sizeof(float)));

        std::vector<float> h_state(kGdnFloats, 0.0f);
        std::vector<std::vector<double>> ref_S(HV, std::vector<double>(kS * kS, 0.0));
        for (int r = 0; r < kS; ++r) {
            for (int vh = 0; vh < HV; ++vh) {
                for (int c = 0; c < kS; ++c) {
                    const float v = static_cast<float>(nd(rng) * 0.03);
                    h_state[(static_cast<size_t>(r) * HV + vh) * kS + c] = v;
                    ref_S[vh][static_cast<size_t>(r) * kS + c] = static_cast<double>(v);
                }
            }
        }
        CK(cudaMemcpy(d_state, h_state.data(), h_state.size() * sizeof(float), cudaMemcpyHostToDevice));

        std::vector<float> h_gamma(kS);
        std::vector<double> h_gamma64(kS);
        for (int c = 0; c < kS; ++c) {
            h_gamma[c] = 0.85f + 0.002f * static_cast<float>(c);
            h_gamma64[c] = static_cast<double>(h_gamma[c]);
        }
        CK(cudaMemcpy(d_gamma, h_gamma.data(), kS * sizeof(float), cudaMemcpyHostToDevice));

        // Capture a static CUDA Graph: DeltaLog Split-4 verify (T=4) + commit_mega Range C 4-byte ring commit.
        CommitMegaParamAgx cmp{};
        cmp.n_runs = 1;
        cmp.n_gdn = 1;
        cmp.n_qsa = 0;
        cmp.n_qsa_entries = 0;
        cmp.has_ple = 0;
        cmp.mirror_commit = 1;
        cmp.gdn_deltalog_mode = 1;
        cmp.gdn_deltalog_ring_m = kGdnDeltaLogM;
        cmp.qkv_base = d_qkv;
        cmp.h_base = d_h;
        cmp.gate_base = d_gate;
        cmp.beta_base = d_beta;
        cmp.gdn_floats = kGdnFloats;
        cmp.gdn_conv_off = kStateFloats;
        cmp.gdn_layer_rows = kGdnDeltaLogM;
        cmp.commit_stride = 2 + kGdnDeltaLogM;
        cmp.conv_channels = C;
        cmp.h_k = HK;
        cmp.h_v = HV;
        cmp.runs[0].gdn_state_base = d_state;
        cmp.runs[0].gdn_deltalog_ring_base = d_ring;
        cmp.runs[0].commit_dst = d_commit_dst;
        cmp.runs[0].commit_src = d_commit_src;
        cmp.runs[0].first = 0;
        cmp.runs[0].ntok = 4;

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t graph_exec = nullptr;
        CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        bool cap_ok = gdn_deltalog_split4_verify_single(
            d_state, d_ring, d_h, C, d_gate, d_beta, d_z, d_gamma, 1e-6f, d_y, HK, HV, 4, false, nullptr, stream);
        cap_ok = cap_ok && commit_mega_stage_direct_agx(cmp, stream);
        CK(cudaStreamEndCapture(stream, &graph));
        CK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

        // Step 0: keep=4 -> h=4 (no flush)
        // Step 1: keep=4 -> h=4+4=8 <= 8 -> MUST NOT FLUSH (proves exact h+T>8 predicate)
        // Step 2: keep=3 -> h=8+4>8 -> FLUSHES [0..7], stages [0..3], commit -> h=3
        // Step 3: keep=0 -> full draft reject (h stays 3)
        // Step 4: head 19 triggers -80.0f underflow guard (gate=-22.0f * 4 = -88.0f), keep=2 -> sets flush_flag=1
        // Step 5: keep=4 -> h=5, h+4=9>8 + flush_flag=1 -> synchronized flush across ALL 32 heads.
        const int keeps[6] = {4, 4, 3, 0, 2, 4};
        double max_y_err = 0.0;
        double sum_y_sq_err = 0.0, sum_y_sq_ref = 0.0;
        double max_kl = 0.0;
        bool h8_no_flush_ok = true;
        bool uflow_flag_ok = true;

        for (int step = 0; step < 6; ++step) {
            constexpr int T = 4;
            std::vector<float> hh(T * C, 0.0f), hg(T * HV), hb(T * HV), hz(T * ZV);
            for (int t = 0; t < T; ++t) {
                for (int qh = 0; qh < HK; ++qh) {
                    double sq = 0.0, sk = 0.0;
                    for (int r = 0; r < kS; ++r) {
                        const float qv = static_cast<float>(nd(rng));
                        const float kv = static_cast<float>(nd(rng));
                        hh[t * C + qh * kS + r] = qv;
                        hh[t * C + HK * kS + qh * kS + r] = kv;
                        sq += double(qv) * qv;
                        sk += double(kv) * kv;
                    }
                    const float iq = 1.0f / std::sqrt(static_cast<float>(sq) + 1e-6f);
                    const float ik = 1.0f / std::sqrt(static_cast<float>(sk) + 1e-6f);
                    for (int r = 0; r < kS; ++r) {
                        hh[t * C + qh * kS + r] *= iq;
                        hh[t * C + HK * kS + qh * kS + r] *= ik;
                    }
                }
                for (int vh = 0; vh < HV; ++vh) {
                    hg[t * HV + vh] = (step == 4 && vh == 19)
                                          ? -22.0f
                                          : (-0.04f - 0.12f * static_cast<float>((step + t + vh) & 3));
                    hb[t * HV + vh] = 0.20f + 0.15f * static_cast<float>((t + vh) & 3);
                    for (int c = 0; c < kS; ++c) {
                        hh[t * C + 2 * HK * kS + vh * kS + c] = static_cast<float>(nd(rng) * 0.35);
                        hz[t * ZV + vh * kS + c] = static_cast<float>(nd(rng));
                    }
                }
            }
            int32_t h_commit[16] = {};
            h_commit[0] = keeps[step];
            CK(cudaMemcpy(d_h, hh.data(), hh.size() * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_gate, hg.data(), hg.size() * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_beta, hb.data(), hb.size() * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_z, hz.data(), hz.size() * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_commit_src, h_commit, sizeof(h_commit), cudaMemcpyHostToDevice));

            CK(cudaGraphLaunch(graph_exec, stream));
            CK(cudaStreamSynchronize(stream));

            int32_t meta[4] = {};
            CK(cudaMemcpy(meta, d_ring, sizeof(meta), cudaMemcpyDeviceToHost));
            if (step == 1 && (meta[0] != 8 || meta[1] != 4)) h8_no_flush_ok = false;
            if (step == 4 && meta[3] != 1) uflow_flag_ok = false;

            std::vector<float> hy(T * ZV);
            CK(cudaMemcpy(hy.data(), d_y, hy.size() * sizeof(float), cudaMemcpyDeviceToHost));

            std::vector<float> ref_yf(T * ZV);
            for (int vh = 0; vh < HV; ++vh) {
                const int qh = gqa_qh(vh, HK, HV);
                std::vector<double> St = ref_S[vh];
                std::vector<double> S_keep = ref_S[vh];
                for (int t = 0; t < T; ++t) {
                    std::vector<double> qd(kS), kd(kS), vd(kS), zd(kS), yd(kS);
                    for (int r = 0; r < kS; ++r) {
                        qd[r] = hh[t * C + qh * kS + r];
                        kd[r] = hh[t * C + HK * kS + qh * kS + r];
                        vd[r] = hh[t * C + 2 * HK * kS + vh * kS + r];
                        zd[r] = hz[t * ZV + vh * kS + r];
                    }
                    gdn_step_fp64_oracle(St.data(), qd.data(), kd.data(), vd.data(),
                                         hg[t * HV + vh], hb[t * HV + vh], zd.data(), h_gamma64.data(), 1e-6, yd.data(), kS);
                    for (int c = 0; c < kS; ++c) {
                        ref_yf[t * ZV + vh * kS + c] = static_cast<float>(yd[c]);
                        const double dy = static_cast<double>(hy[t * ZV + vh * kS + c]) - yd[c];
                        max_y_err = std::max(max_y_err, std::fabs(dy));
                        sum_y_sq_err += dy * dy;
                        sum_y_sq_ref += yd[c] * yd[c];
                    }
                    if (t + 1 == keeps[step]) S_keep = St;
                }
                if (keeps[step] > 0) ref_S[vh] = S_keep;
            }
            const ParityMetrics pm = compute_metrics(hy.data(), ref_yf.data(), T, ZV);
            max_kl = std::max(max_kl, pm.max_row_kl);
        }

        // Flush ring & verify final [128, 32, 128] FP32 state vs FP64 oracle + guard canaries.
        cap_ok = cap_ok && gdn_deltalog_split4_flush_layer(d_state, d_ring, HK, HV, stream);
        CK(cudaStreamSynchronize(stream));
        std::vector<float> got_S(kStateFloats);
        CK(cudaMemcpy(got_S.data(), d_state, got_S.size() * sizeof(float), cudaMemcpyDeviceToHost));
        double max_s_err = 0.0;
        for (int r = 0; r < kS; ++r) {
            for (int vh = 0; vh < HV; ++vh) {
                for (int c = 0; c < kS; ++c) {
                    max_s_err = std::max(max_s_err, std::fabs(static_cast<double>(got_S[(r * HV + vh) * kS + c]) -
                                                              ref_S[vh][static_cast<size_t>(r) * kS + c]));
                }
            }
        }
        std::vector<uint8_t> lo_s(gpat.size()), hi_s(gpat.size()), lo_y(gpat.size()), hi_y(gpat.size());
        CK(cudaMemcpy(lo_s.data(), d_state_raw, gpat.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hi_s.data(), d_state + kGdnFloats, gpat.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(lo_y.data(), d_y_raw, gpat.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hi_y.data(), d_y + static_cast<size_t>(kGdnDeltaLogM) * ZV, gpat.size(), cudaMemcpyDeviceToHost));
        const bool can_ok = (lo_s == gpat) && (hi_s == gpat) && (lo_y == gpat) && (hi_y == gpat);
        const double rel_y_l2 = std::sqrt(sum_y_sq_err / std::max(sum_y_sq_ref, 1e-30));
        const bool sub_a = cap_ok && can_ok && h8_no_flush_ok && uflow_flag_ok &&
                           (max_y_err <= 5e-6) && (rel_y_l2 <= 1e-6) && (max_s_err <= 1e-6) && (max_kl <= 1e-10);
        std::printf("[DeltaLog Split-4 Graph+CommitMega HK=16/HV=32] max_y=%.2e rel_y=%.2e max_S=%.2e max_KL=%.2e h8=%d uflow=%d can=%d -> %s\n",
                    max_y_err, rel_y_l2, max_s_err, max_kl, int(h8_no_flush_ok), int(uflow_flag_ok), int(can_ok), sub_a ? "PASS" : "FAIL");
        ok &= sub_a;

        CK(cudaGraphExecDestroy(graph_exec));
        CK(cudaGraphDestroy(graph));
        CK(cudaFree(d_state_raw)); CK(cudaFree(d_y_raw)); CK(cudaFree(d_h)); CK(cudaFree(d_qkv));
        CK(cudaFree(d_gate)); CK(cudaFree(d_beta)); CK(cudaFree(d_z)); CK(cudaFree(d_gamma));
        CK(cudaFree(d_commit_src)); CK(cudaFree(d_commit_dst)); CK(cudaFree(d_ring));
    }

    // ---- Subtest B: Odd-tail multi-slot grouped G=6 mixed widths {1, 2, 3, 5, 7, 8} + self-commit & group commit ----
    {
        constexpr int G = 6, HK = 4, HV = 8, C = 2 * HK * kS + HV * kS, ZV = HV * kS;
        const int ntoks[G] = {1, 2, 3, 5, 7, 8};
        const int keeps[G] = {1, 1, 2, 3, 0, 5};
        int total_toks = 0;
        int firsts[G] = {};
        for (int g = 0; g < G; ++g) {
            firsts[g] = total_toks;
            total_toks += ntoks[g];
        }
        std::mt19937 rng(47060812u);
        std::normal_distribution<double> nd(0.0, 1.0);

        std::vector<float*> d_states(G, nullptr);
        std::vector<GdnDeltaLogLayerL8*> d_rings(G, nullptr);
        int32_t* d_keeps = nullptr;
        float *d_h = nullptr, *d_gate = nullptr, *d_beta = nullptr, *d_z = nullptr, *d_gamma = nullptr, *d_y = nullptr;
        CK(cudaMalloc(&d_keeps, G * sizeof(int32_t)));
        CK(cudaMalloc(&d_h, static_cast<size_t>(total_toks) * C * sizeof(float)));
        CK(cudaMalloc(&d_gate, static_cast<size_t>(total_toks) * HV * sizeof(float)));
        CK(cudaMalloc(&d_beta, static_cast<size_t>(total_toks) * HV * sizeof(float)));
        CK(cudaMalloc(&d_z, static_cast<size_t>(total_toks) * ZV * sizeof(float)));
        CK(cudaMalloc(&d_gamma, kS * sizeof(float)));
        CK(cudaMalloc(&d_y, static_cast<size_t>(total_toks) * ZV * sizeof(float)));

        std::vector<std::vector<std::vector<double>>> ref_S(
            G, std::vector<std::vector<double>>(HV, std::vector<double>(kS * kS, 0.0)));
        GdnDeltaLogGroupsL8 grp{};
        grp.n = G;
        for (int g = 0; g < G; ++g) {
            CK(cudaMalloc(&d_states[g], static_cast<size_t>(kS) * HV * kS * sizeof(float)));
            CK(cudaMalloc(&d_rings[g], sizeof(GdnDeltaLogLayerL8)));
            CK(cudaMemset(d_rings[g], 0, sizeof(GdnDeltaLogLayerL8)));
            std::vector<float> hs(static_cast<size_t>(kS) * HV * kS, 0.0f);
            for (int r = 0; r < kS; ++r) {
                for (int vh = 0; vh < HV; ++vh) {
                    for (int c = 0; c < kS; ++c) {
                        const float v = static_cast<float>(nd(rng) * 0.03);
                        hs[(static_cast<size_t>(r) * HV + vh) * kS + c] = v;
                        ref_S[g][vh][static_cast<size_t>(r) * kS + c] = static_cast<double>(v);
                    }
                }
            }
            CK(cudaMemcpy(d_states[g], hs.data(), hs.size() * sizeof(float), cudaMemcpyHostToDevice));
            grp.state[g] = d_states[g];
            grp.ring[g] = d_rings[g];
            grp.keep[g] = d_keeps + g;
            grp.first[g] = firsts[g];
            grp.ntok[g] = ntoks[g];
        }
        std::vector<float> h_gamma(kS);
        std::vector<double> h_gamma64(kS);
        for (int c = 0; c < kS; ++c) {
            h_gamma[c] = 0.9f + 0.0015f * static_cast<float>(c);
            h_gamma64[c] = static_cast<double>(h_gamma[c]);
        }
        CK(cudaMemcpy(d_gamma, h_gamma.data(), kS * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_keeps, keeps, sizeof(keeps), cudaMemcpyHostToDevice));

        double max_y_err = 0.0, max_s_err = 0.0;
        double sum_y_sq_err = 0.0, sum_y_sq_ref = 0.0;
        bool g_ok = true;
        // Run 3 back-to-back grouped rounds so every odd width exercises both ring staging & early flush.
        for (int round = 0; round < 3; ++round) {
            std::vector<float> hh(static_cast<size_t>(total_toks) * C, 0.0f);
            std::vector<float> hg(static_cast<size_t>(total_toks) * HV);
            std::vector<float> hb(static_cast<size_t>(total_toks) * HV);
            std::vector<float> hz(static_cast<size_t>(total_toks) * ZV);
            for (int t = 0; t < total_toks; ++t) {
                for (int qh = 0; qh < HK; ++qh) {
                    double sq = 0.0, sk = 0.0;
                    for (int r = 0; r < kS; ++r) {
                        const float qv = static_cast<float>(nd(rng));
                        const float kv = static_cast<float>(nd(rng));
                        hh[t * C + qh * kS + r] = qv;
                        hh[t * C + HK * kS + qh * kS + r] = kv;
                        sq += double(qv) * qv;
                        sk += double(kv) * kv;
                    }
                    const float iq = 1.0f / std::sqrt(static_cast<float>(sq) + 1e-6f);
                    const float ik = 1.0f / std::sqrt(static_cast<float>(sk) + 1e-6f);
                    for (int r = 0; r < kS; ++r) {
                        hh[t * C + qh * kS + r] *= iq;
                        hh[t * C + HK * kS + qh * kS + r] *= ik;
                    }
                }
                for (int vh = 0; vh < HV; ++vh) {
                    hg[t * HV + vh] = -0.05f - 0.1f * static_cast<float>((round + t + vh) & 3);
                    hb[t * HV + vh] = 0.2f + 0.12f * static_cast<float>((t + vh) & 3);
                    for (int c = 0; c < kS; ++c) {
                        hh[t * C + 2 * HK * kS + vh * kS + c] = static_cast<float>(nd(rng) * 0.3);
                        hz[t * ZV + vh * kS + c] = static_cast<float>(nd(rng));
                    }
                }
            }
            CK(cudaMemcpy(d_h, hh.data(), hh.size() * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_gate, hg.data(), hg.size() * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_beta, hb.data(), hb.size() * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_z, hz.data(), hz.size() * sizeof(float), cudaMemcpyHostToDevice));

            g_ok = g_ok && gdn_deltalog_split4_verify_groups(
                               grp, d_h, C, d_gate, d_beta, d_z, d_gamma, 1e-6f, d_y, HK, HV, false, nullptr, stream);
            g_ok = g_ok && gdn_deltalog_split4_commit_groups(grp, 1, stream);
            CK(cudaStreamSynchronize(stream));

            std::vector<float> hy(static_cast<size_t>(total_toks) * ZV);
            CK(cudaMemcpy(hy.data(), d_y, hy.size() * sizeof(float), cudaMemcpyDeviceToHost));

            for (int g = 0; g < G; ++g) {
                const int f = firsts[g];
                const int T = ntoks[g];
                for (int vh = 0; vh < HV; ++vh) {
                    const int qh = gqa_qh(vh, HK, HV);
                    std::vector<double> St = ref_S[g][vh];
                    std::vector<double> S_keep = ref_S[g][vh];
                    for (int t = 0; t < T; ++t) {
                        const int row = f + t;
                        std::vector<double> qd(kS), kd(kS), vd(kS), zd(kS), yd(kS);
                        for (int r = 0; r < kS; ++r) {
                            qd[r] = hh[row * C + qh * kS + r];
                            kd[r] = hh[row * C + HK * kS + qh * kS + r];
                            vd[r] = hh[row * C + 2 * HK * kS + vh * kS + r];
                            zd[r] = hz[row * ZV + vh * kS + r];
                        }
                        gdn_step_fp64_oracle(St.data(), qd.data(), kd.data(), vd.data(),
                                             hg[row * HV + vh], hb[row * HV + vh], zd.data(), h_gamma64.data(), 1e-6, yd.data(), kS);
                        for (int c = 0; c < kS; ++c) {
                            const double dy = static_cast<double>(hy[row * ZV + vh * kS + c]) - yd[c];
                            max_y_err = std::max(max_y_err, std::fabs(dy));
                            sum_y_sq_err += dy * dy;
                            sum_y_sq_ref += yd[c] * yd[c];
                        }
                        if (t + 1 == keeps[g]) S_keep = St;
                    }
                    if (keeps[g] > 0) ref_S[g][vh] = S_keep;
                }
            }
        }
        for (int g = 0; g < G; ++g) {
            g_ok = g_ok && gdn_deltalog_split4_flush_layer(d_states[g], d_rings[g], HK, HV, stream);
            CK(cudaStreamSynchronize(stream));
            std::vector<float> got_S(static_cast<size_t>(kS) * HV * kS);
            CK(cudaMemcpy(got_S.data(), d_states[g], got_S.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (int r = 0; r < kS; ++r) {
                for (int vh = 0; vh < HV; ++vh) {
                    for (int c = 0; c < kS; ++c) {
                        max_s_err = std::max(max_s_err, std::fabs(static_cast<double>(got_S[(r * HV + vh) * kS + c]) -
                                                                  ref_S[g][vh][static_cast<size_t>(r) * kS + c]));
                    }
                }
            }
            CK(cudaFree(d_states[g]));
            CK(cudaFree(d_rings[g]));
        }
        CK(cudaFree(d_keeps)); CK(cudaFree(d_h)); CK(cudaFree(d_gate));
        CK(cudaFree(d_beta)); CK(cudaFree(d_z)); CK(cudaFree(d_gamma)); CK(cudaFree(d_y));

        const double rel_y_l2 = std::sqrt(sum_y_sq_err / std::max(sum_y_sq_ref, 1e-30));
        const bool sub_b = g_ok && (max_y_err <= 5e-6) && (rel_y_l2 <= 1e-6) && (max_s_err <= 1e-6);
        std::printf("[DeltaLog Split-4 Odd-Tail Grouped G=6 {1,2,3,5,7,8}] max_y=%.2e rel_y=%.2e max_S=%.2e -> %s\n",
                    max_y_err, rel_y_l2, max_s_err, sub_b ? "PASS" : "FAIL");
        ok &= sub_b;
    }

    // ---- Subtest C: Multi-step solo T={1,2,4,8} x self_commit={true,false} x Q8_OUT={false,true} +
    //      direct 0-ULP host check of ring.k[qh][slot][0..127] (catches col=32..127 cross-warp race)
    //      + flush_flag 0->1 transition while raw_h>0 & raw_h+T<=8 + mid-stream flush/reset/reuse. ----
    {
        constexpr int HK = 16, HV = 32, C = 2 * HK * kS + HV * kS, ZV = HV * kS;
        constexpr uint64_t kStateFloats = static_cast<uint64_t>(kS) * HV * kS;
        constexpr size_t kQ81Bytes = static_cast<size_t>(kGdnDeltaLogM) * static_cast<size_t>(ZV / 32) * 36u;
        std::mt19937 rng(47031989u);
        std::normal_distribution<double> nd(0.0, 1.0);

        float *d_state = nullptr, *d_h = nullptr, *d_gate = nullptr, *d_beta = nullptr;
        float *d_z = nullptr, *d_gamma = nullptr, *d_y = nullptr;
        void* d_xq = nullptr;
        int32_t* d_keep = nullptr;
        GdnDeltaLogLayerL8* d_ring = nullptr;

        CK(cudaMalloc(&d_state, kStateFloats * sizeof(float)));
        CK(cudaMalloc(&d_h, static_cast<size_t>(kGdnDeltaLogM) * C * sizeof(float)));
        CK(cudaMalloc(&d_gate, static_cast<size_t>(kGdnDeltaLogM) * HV * sizeof(float)));
        CK(cudaMalloc(&d_beta, static_cast<size_t>(kGdnDeltaLogM) * HV * sizeof(float)));
        CK(cudaMalloc(&d_z, static_cast<size_t>(kGdnDeltaLogM) * ZV * sizeof(float)));
        CK(cudaMalloc(&d_gamma, kS * sizeof(float)));
        CK(cudaMalloc(&d_y, static_cast<size_t>(kGdnDeltaLogM) * ZV * sizeof(float)));
        CK(cudaMalloc(&d_xq, kQ81Bytes));
        CK(cudaMalloc(&d_keep, sizeof(int32_t)));
        CK(cudaMalloc(&d_ring, sizeof(GdnDeltaLogLayerL8)));
        CK(cudaMemset(d_ring, 0, sizeof(GdnDeltaLogLayerL8)));

        std::vector<float> h_state(kStateFloats, 0.0f);
        std::vector<std::vector<double>> ref_S(HV, std::vector<double>(kS * kS, 0.0));
        for (int r = 0; r < kS; ++r) {
            for (int vh = 0; vh < HV; ++vh) {
                for (int c = 0; c < kS; ++c) {
                    const float v = static_cast<float>(nd(rng) * 0.03);
                    h_state[(static_cast<size_t>(r) * HV + vh) * kS + c] = v;
                    ref_S[vh][static_cast<size_t>(r) * kS + c] = static_cast<double>(v);
                }
            }
        }
        CK(cudaMemcpy(d_state, h_state.data(), h_state.size() * sizeof(float), cudaMemcpyHostToDevice));

        std::vector<float> h_gamma(kS);
        std::vector<double> h_gamma64(kS);
        for (int c = 0; c < kS; ++c) {
            h_gamma[c] = 0.88f + 0.0018f * static_cast<float>(c);
            h_gamma64[c] = static_cast<double>(h_gamma[c]);
        }
        CK(cudaMemcpy(d_gamma, h_gamma.data(), kS * sizeof(float), cudaMemcpyHostToDevice));

        // {T, keep, self_commit, mode}: mode 1 = head 27 triggers -80.0f flush_flag; mode 2 = mid-stream flush+reset
        const int plan[][4] = {
            {1, 1, 1, 0}, {1, 1, 1, 0}, {1, 1, 1, 0}, {1, 1, 1, 0},
            {1, 1, 1, 0}, {1, 1, 1, 0}, {1, 1, 1, 0}, {1, 1, 1, 0},  // reaches h=8 on T=1 self_commit
            {1, 1, 1, 0}, {1, 1, 1, 0},                              // wraps -> early flush + h=1 -> h=2
            {2, 2, 1, 0},                                            // T=2 self_commit -> h=4
            {4, 4, 1, 0},                                            // T=4 self_commit -> h=8 (no flush)
            {8, 8, 1, 0},                                            // T=8 self_commit -> flush 8 + h=8
            {2, 2, 0, 0},                                            // T=2 commit -> flush 8 + h=2
            {4, 3, 0, 1},                                            // raw_h=2, 2+4<=8, flush_flag 0->1 while self_commit=false.
            {2, 2, 0, 0},                                            // raw_h=5, flush_flag==1 -> synchronized flush + h=2
            {4, 0, 0, 0},                                            // full reject -> h stays 2
            {8, 5, 0, 2},                                            // T=8 -> flush 2 + commit h=5, then explicit flush+reset
            {2, 2, 1, 0},                                            // post-reset reuse T=2 self_commit
            {4, 4, 0, 0},                                            // post-reset T=4 commit -> h=6
        };
        constexpr int kNSteps = static_cast<int>(sizeof(plan) / sizeof(plan[0]));

        int exp_h = 0;
        int exp_ff = 0;
        float exp_gamma[HV][kGdnDeltaLogM] = {};
        double max_y_err = 0.0, max_s_err = 0.0, max_kl = 0.0;
        double sum_y_sq_err = 0.0, sum_y_sq_ref = 0.0;
        size_t k_lo_bad = 0, k_hi_bad = 0, meta_bad = 0;
        bool s_ok = true;

        for (int step = 0; step < kNSteps; ++step) {
            const int T = plan[step][0];
            const int keep = plan[step][1];
            const bool self_commit = (plan[step][2] != 0);
            const int mode = plan[step][3];
            const bool use_q8 = (step & 1) != 0;

            std::vector<float> hh(static_cast<size_t>(T) * C, 0.0f);
            std::vector<float> hg(static_cast<size_t>(T) * HV);
            std::vector<float> hb(static_cast<size_t>(T) * HV);
            std::vector<float> hz(static_cast<size_t>(T) * ZV);
            for (int t = 0; t < T; ++t) {
                for (int qh = 0; qh < HK; ++qh) {
                    double sq = 0.0, sk = 0.0;
                    for (int r = 0; r < kS; ++r) {
                        const float qv = static_cast<float>(nd(rng));
                        const float kv = static_cast<float>(nd(rng));
                        hh[t * C + qh * kS + r] = qv;
                        hh[t * C + HK * kS + qh * kS + r] = kv;
                        sq += double(qv) * qv;
                        sk += double(kv) * kv;
                    }
                    const float iq = 1.0f / std::sqrt(static_cast<float>(sq) + 1e-6f);
                    const float ik = 1.0f / std::sqrt(static_cast<float>(sk) + 1e-6f);
                    for (int r = 0; r < kS; ++r) {
                        hh[t * C + qh * kS + r] *= iq;
                        hh[t * C + HK * kS + qh * kS + r] *= ik;
                    }
                }
                for (int vh = 0; vh < HV; ++vh) {
                    hg[t * HV + vh] = (mode == 1 && vh == 27)
                                          ? -25.0f
                                          : (-0.04f - 0.09f * static_cast<float>((step + t + vh) & 3));
                    hb[t * HV + vh] = 0.18f + 0.14f * static_cast<float>((t + vh) & 3);
                    for (int c = 0; c < kS; ++c) {
                        hh[t * C + 2 * HK * kS + vh * kS + c] = static_cast<float>(nd(rng) * 0.35);
                        hz[t * ZV + vh * kS + c] = static_cast<float>(nd(rng));
                    }
                }
            }
            CK(cudaMemcpy(d_h, hh.data(), hh.size() * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_gate, hg.data(), hg.size() * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_beta, hb.data(), hb.size() * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_z, hz.data(), hz.size() * sizeof(float), cudaMemcpyHostToDevice));

            const int do_flush = (exp_h > 0 && ((exp_h + T > kGdnDeltaLogM) || (exp_ff != 0))) ? 1 : 0;
            const int eff_h = do_flush ? 0 : exp_h;
            bool next_uflow = false;
            for (int vh = 0; vh < HV; ++vh) {
                float gs = 0.0f;
                for (int j = 0; j < eff_h; ++j) gs += exp_gamma[vh][j];
                for (int t = 0; t < T; ++t) {
                    exp_gamma[vh][eff_h + t] = hg[t * HV + vh];
                    gs += hg[t * HV + vh];
                }
                if (gs <= kGdnDeltaLogUnderflowThresh) next_uflow = true;
            }
            const int exp_next_ff = next_uflow ? 1 : 0;

            s_ok = s_ok && gdn_deltalog_split4_verify_single(
                               d_state, d_ring, d_h, C, d_gate, d_beta, d_z, d_gamma, 1e-6f, d_y,
                               HK, HV, T, self_commit, use_q8 ? d_xq : nullptr, stream);
            CK(cudaStreamSynchronize(stream));

            std::vector<GdnDeltaLogLayerL8> got_ring_buf(1);
            GdnDeltaLogLayerL8& got_ring = got_ring_buf[0];
            CK(cudaMemcpy(&got_ring, d_ring, sizeof(GdnDeltaLogLayerL8), cudaMemcpyDeviceToHost));
            const int exp_head_after_p2 = self_commit ? (eff_h + T) : (do_flush ? 0 : exp_h);
            if (got_ring.head_len != exp_head_after_p2 || got_ring.pending_base != eff_h ||
                got_ring.pending_T != T || got_ring.flush_flag != exp_next_ff) {
                ++meta_bad;
            }
            for (int t = 0; t < T; ++t) {
                for (int qh = 0; qh < HK; ++qh) {
                    for (int col = 0; col < kS; ++col) {
                        const float want = hh[t * C + HK * kS + qh * kS + col];
                        if (got_ring.k[qh][eff_h + t][col] != want) {
                            if (col < 32) ++k_lo_bad;
                            else ++k_hi_bad;
                        }
                    }
                }
            }

            if (!self_commit) {
                const int32_t kv = keep;
                CK(cudaMemcpy(d_keep, &kv, sizeof(int32_t), cudaMemcpyHostToDevice));
                s_ok = s_ok && gdn_deltalog_split4_commit_layers(d_ring, 1, d_keep, stream);
                CK(cudaStreamSynchronize(stream));
                int32_t h_after_c = -1;
                CK(cudaMemcpy(&h_after_c, &d_ring->head_len, sizeof(int32_t), cudaMemcpyDeviceToHost));
                if (h_after_c != eff_h + keep) ++meta_bad;
                exp_h = eff_h + keep;
            } else {
                exp_h = eff_h + T;
            }
            exp_ff = exp_next_ff;

            std::vector<float> hy(static_cast<size_t>(T) * ZV);
            CK(cudaMemcpy(hy.data(), d_y, hy.size() * sizeof(float), cudaMemcpyDeviceToHost));
            std::vector<float> ref_yf(static_cast<size_t>(T) * ZV);
            const int eff_keep = self_commit ? T : keep;
            for (int vh = 0; vh < HV; ++vh) {
                const int qh = gqa_qh(vh, HK, HV);
                std::vector<double> St = ref_S[vh];
                std::vector<double> S_keep = ref_S[vh];
                for (int t = 0; t < T; ++t) {
                    std::vector<double> qd(kS), kd(kS), vd(kS), zd(kS), yd(kS);
                    for (int r = 0; r < kS; ++r) {
                        qd[r] = hh[t * C + qh * kS + r];
                        kd[r] = hh[t * C + HK * kS + qh * kS + r];
                        vd[r] = hh[t * C + 2 * HK * kS + vh * kS + r];
                        zd[r] = hz[t * ZV + vh * kS + r];
                    }
                    gdn_step_fp64_oracle(St.data(), qd.data(), kd.data(), vd.data(),
                                         hg[t * HV + vh], hb[t * HV + vh], zd.data(), h_gamma64.data(), 1e-6, yd.data(), kS);
                    for (int c = 0; c < kS; ++c) {
                        ref_yf[t * ZV + vh * kS + c] = static_cast<float>(yd[c]);
                        const double dy = static_cast<double>(hy[t * ZV + vh * kS + c]) - yd[c];
                        max_y_err = std::max(max_y_err, std::fabs(dy));
                        sum_y_sq_err += dy * dy;
                        sum_y_sq_ref += yd[c] * yd[c];
                    }
                    if (t + 1 == eff_keep) S_keep = St;
                }
                if (eff_keep > 0) ref_S[vh] = S_keep;
            }
            const ParityMetrics pm = compute_metrics(hy.data(), ref_yf.data(), T, ZV);
            max_kl = std::max(max_kl, pm.max_row_kl);

            if (mode == 2) {
                s_ok = s_ok && gdn_deltalog_split4_flush_layers(d_state, static_cast<int64_t>(kStateFloats), d_ring, HK, HV, 1, stream);
                CK(cudaStreamSynchronize(stream));
                int32_t meta[4] = {-1, -1, -1, -1};
                CK(cudaMemcpy(meta, d_ring, sizeof(meta), cudaMemcpyDeviceToHost));
                if (meta[0] != 0 || meta[1] != 0 || meta[2] != 0 || meta[3] != 0) ++meta_bad;
                std::vector<float> mid_S(kStateFloats);
                CK(cudaMemcpy(mid_S.data(), d_state, mid_S.size() * sizeof(float), cudaMemcpyDeviceToHost));
                for (int r = 0; r < kS; ++r) {
                    for (int vh = 0; vh < HV; ++vh) {
                        for (int c = 0; c < kS; ++c) {
                            max_s_err = std::max(max_s_err, std::fabs(static_cast<double>(mid_S[(r * HV + vh) * kS + c]) -
                                                                      ref_S[vh][static_cast<size_t>(r) * kS + c]));
                        }
                    }
                }
                exp_h = 0;
                exp_ff = 0;
            }
        }

        s_ok = s_ok && gdn_deltalog_split4_flush_layers(d_state, static_cast<int64_t>(kStateFloats), d_ring, HK, HV, 1, stream);
        CK(cudaStreamSynchronize(stream));
        std::vector<float> got_S(kStateFloats);
        CK(cudaMemcpy(got_S.data(), d_state, got_S.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (int r = 0; r < kS; ++r) {
            for (int vh = 0; vh < HV; ++vh) {
                for (int c = 0; c < kS; ++c) {
                    max_s_err = std::max(max_s_err, std::fabs(static_cast<double>(got_S[(r * HV + vh) * kS + c]) -
                                                              ref_S[vh][static_cast<size_t>(r) * kS + c]));
                }
            }
        }
        CK(cudaFree(d_state)); CK(cudaFree(d_h)); CK(cudaFree(d_gate)); CK(cudaFree(d_beta));
        CK(cudaFree(d_z)); CK(cudaFree(d_gamma)); CK(cudaFree(d_y)); CK(cudaFree(d_xq));
        CK(cudaFree(d_keep)); CK(cudaFree(d_ring));

        const double rel_y_l2 = std::sqrt(sum_y_sq_err / std::max(sum_y_sq_ref, 1e-30));
        const bool sub_c = s_ok && (k_lo_bad == 0u) && (k_hi_bad == 0u) && (meta_bad == 0u) &&
                           (max_y_err <= 5e-6) && (rel_y_l2 <= 1e-6) && (max_s_err <= 1e-6) && (max_kl <= 1e-10);
        std::printf("[DeltaLog Split-4 Solo T={1,2,4,8} SelfCommit+WarpK col32..127] k_bad=%zu/%zu meta_bad=%zu max_y=%.2e max_S=%.2e KL=%.2e -> %s\n",
                    k_lo_bad, k_hi_bad, meta_bad, max_y_err, max_s_err, max_kl, sub_c ? "PASS" : "FAIL");
        ok &= sub_c;
    }

    // ---- Subtest D: Batched G=6 self_commit=true (ntok=1 x 11 rounds, wraps M=8) + Q8_OUT +
    //      multi-layer n_layers=2 flush_layers/reset/reuse + direct ring.k[col=0..127] check ----
    {
        constexpr int G = 6, NL = 2, HK = 8, HV = 16, C = 2 * HK * kS + HV * kS, ZV = HV * kS;
        constexpr uint64_t kLayerFloats = static_cast<uint64_t>(kS) * HV * kS;
        constexpr size_t kQ81Bytes = static_cast<size_t>(G) * static_cast<size_t>(ZV / 32) * 36u;
        std::mt19937 rng(47061120u);
        std::normal_distribution<double> nd(0.0, 1.0);

        std::vector<float*> d_states(G, nullptr);
        std::vector<GdnDeltaLogLayerL8*> d_rings(G, nullptr);
        float *d_h = nullptr, *d_gate = nullptr, *d_beta = nullptr, *d_z = nullptr, *d_gamma = nullptr, *d_y = nullptr;
        void* d_xq = nullptr;
        CK(cudaMalloc(&d_h, static_cast<size_t>(G) * C * sizeof(float)));
        CK(cudaMalloc(&d_gate, static_cast<size_t>(G) * HV * sizeof(float)));
        CK(cudaMalloc(&d_beta, static_cast<size_t>(G) * HV * sizeof(float)));
        CK(cudaMalloc(&d_z, static_cast<size_t>(G) * ZV * sizeof(float)));
        CK(cudaMalloc(&d_gamma, kS * sizeof(float)));
        CK(cudaMalloc(&d_y, static_cast<size_t>(G) * ZV * sizeof(float)));
        CK(cudaMalloc(&d_xq, kQ81Bytes));

        std::vector<std::vector<std::vector<std::vector<double>>>> ref_S(
            G, std::vector<std::vector<std::vector<double>>>(
                   NL, std::vector<std::vector<double>>(HV, std::vector<double>(kS * kS, 0.0))));
        for (int g = 0; g < G; ++g) {
            CK(cudaMalloc(&d_states[g], static_cast<size_t>(NL) * kLayerFloats * sizeof(float)));
            CK(cudaMalloc(&d_rings[g], static_cast<size_t>(NL) * sizeof(GdnDeltaLogLayerL8)));
            CK(cudaMemset(d_rings[g], 0, static_cast<size_t>(NL) * sizeof(GdnDeltaLogLayerL8)));
            std::vector<float> hs(static_cast<size_t>(NL) * kLayerFloats, 0.0f);
            for (int l = 0; l < NL; ++l) {
                for (int r = 0; r < kS; ++r) {
                    for (int vh = 0; vh < HV; ++vh) {
                        for (int c = 0; c < kS; ++c) {
                            const float v = static_cast<float>(nd(rng) * 0.03);
                            hs[static_cast<size_t>(l) * kLayerFloats + (static_cast<size_t>(r) * HV + vh) * kS + c] = v;
                            ref_S[g][l][vh][static_cast<size_t>(r) * kS + c] = static_cast<double>(v);
                        }
                    }
                }
            }
            CK(cudaMemcpy(d_states[g], hs.data(), hs.size() * sizeof(float), cudaMemcpyHostToDevice));
        }
        std::vector<float> h_gamma(kS);
        std::vector<double> h_gamma64(kS);
        for (int c = 0; c < kS; ++c) {
            h_gamma[c] = 0.91f + 0.0012f * static_cast<float>(c);
            h_gamma64[c] = static_cast<double>(h_gamma[c]);
        }
        CK(cudaMemcpy(d_gamma, h_gamma.data(), kS * sizeof(float), cudaMemcpyHostToDevice));

        int exp_h[G][NL] = {};
        double max_y_err = 0.0, max_s_err = 0.0;
        size_t k_hi_bad = 0, meta_bad = 0;
        bool d_ok = true;

        for (int round = 0; round < 14; ++round) {
            const bool use_q8 = (round & 1) != 0;
            for (int l = 0; l < NL; ++l) {
                std::vector<float> hh(static_cast<size_t>(G) * C, 0.0f);
                std::vector<float> hg(static_cast<size_t>(G) * HV);
                std::vector<float> hb(static_cast<size_t>(G) * HV);
                std::vector<float> hz(static_cast<size_t>(G) * ZV);
                for (int g = 0; g < G; ++g) {
                    for (int qh = 0; qh < HK; ++qh) {
                        double sq = 0.0, sk = 0.0;
                        for (int r = 0; r < kS; ++r) {
                            const float qv = static_cast<float>(nd(rng));
                            const float kv = static_cast<float>(nd(rng));
                            hh[g * C + qh * kS + r] = qv;
                            hh[g * C + HK * kS + qh * kS + r] = kv;
                            sq += double(qv) * qv;
                            sk += double(kv) * kv;
                        }
                        const float iq = 1.0f / std::sqrt(static_cast<float>(sq) + 1e-6f);
                        const float ik = 1.0f / std::sqrt(static_cast<float>(sk) + 1e-6f);
                        for (int r = 0; r < kS; ++r) {
                            hh[g * C + qh * kS + r] *= iq;
                            hh[g * C + HK * kS + qh * kS + r] *= ik;
                        }
                    }
                    for (int vh = 0; vh < HV; ++vh) {
                        hg[g * HV + vh] = -0.06f - 0.08f * static_cast<float>((round + l + g + vh) & 3);
                        hb[g * HV + vh] = 0.22f + 0.11f * static_cast<float>((g + vh) & 3);
                        for (int c = 0; c < kS; ++c) {
                            hh[g * C + 2 * HK * kS + vh * kS + c] = static_cast<float>(nd(rng) * 0.3);
                            hz[g * ZV + vh * kS + c] = static_cast<float>(nd(rng));
                        }
                    }
                }
                CK(cudaMemcpy(d_h, hh.data(), hh.size() * sizeof(float), cudaMemcpyHostToDevice));
                CK(cudaMemcpy(d_gate, hg.data(), hg.size() * sizeof(float), cudaMemcpyHostToDevice));
                CK(cudaMemcpy(d_beta, hb.data(), hb.size() * sizeof(float), cudaMemcpyHostToDevice));
                CK(cudaMemcpy(d_z, hz.data(), hz.size() * sizeof(float), cudaMemcpyHostToDevice));

                GdnDeltaLogGroupsL8 grp{};
                grp.n = G;
                for (int g = 0; g < G; ++g) {
                    grp.state[g] = d_states[g] + static_cast<size_t>(l) * kLayerFloats;
                    grp.ring[g] = d_rings[g] + l;
                    grp.first[g] = g;
                    grp.ntok[g] = 1;
                }
                d_ok = d_ok && gdn_deltalog_split4_verify_groups(
                                   grp, d_h, C, d_gate, d_beta, d_z, d_gamma, 1e-6f, d_y, HK, HV,
                                   /*self_commit=*/true, use_q8 ? d_xq : nullptr, stream);
                CK(cudaStreamSynchronize(stream));

                std::vector<float> hy(static_cast<size_t>(G) * ZV);
                CK(cudaMemcpy(hy.data(), d_y, hy.size() * sizeof(float), cudaMemcpyDeviceToHost));
                std::vector<GdnDeltaLogLayerL8> got_ring_buf(1);
                GdnDeltaLogLayerL8& got_ring = got_ring_buf[0];
                for (int g = 0; g < G; ++g) {
                    const int eff_h = (exp_h[g][l] + 1 > kGdnDeltaLogM) ? 0 : exp_h[g][l];
                    CK(cudaMemcpy(&got_ring, d_rings[g] + l, sizeof(GdnDeltaLogLayerL8), cudaMemcpyDeviceToHost));
                    if (got_ring.head_len != eff_h + 1 || got_ring.pending_base != eff_h || got_ring.pending_T != 1) {
                        ++meta_bad;
                    }
                    for (int qh = 0; qh < HK; ++qh) {
                        for (int col = 0; col < kS; ++col) {
                            if (got_ring.k[qh][eff_h][col] != hh[g * C + HK * kS + qh * kS + col]) ++k_hi_bad;
                        }
                    }
                    exp_h[g][l] = eff_h + 1;

                    for (int vh = 0; vh < HV; ++vh) {
                        const int qh = gqa_qh(vh, HK, HV);
                        std::vector<double> qd(kS), kd(kS), vd(kS), zd(kS), yd(kS);
                        for (int r = 0; r < kS; ++r) {
                            qd[r] = hh[g * C + qh * kS + r];
                            kd[r] = hh[g * C + HK * kS + qh * kS + r];
                            vd[r] = hh[g * C + 2 * HK * kS + vh * kS + r];
                            zd[r] = hz[g * ZV + vh * kS + r];
                        }
                        gdn_step_fp64_oracle(ref_S[g][l][vh].data(), qd.data(), kd.data(), vd.data(),
                                             hg[g * HV + vh], hb[g * HV + vh], zd.data(), h_gamma64.data(), 1e-6, yd.data(), kS);
                        for (int c = 0; c < kS; ++c) {
                            max_y_err = std::max(max_y_err, std::fabs(static_cast<double>(hy[g * ZV + vh * kS + c]) - yd[c]));
                        }
                    }
                }
            }
            if (round == 9 || round == 13) {
                for (int g = 0; g < G; ++g) {
                    d_ok = d_ok && gdn_deltalog_split4_flush_layers(
                                       d_states[g], static_cast<int64_t>(kLayerFloats), d_rings[g], HK, HV, NL, stream);
                    CK(cudaStreamSynchronize(stream));
                    std::vector<GdnDeltaLogLayerL8> got_rings(NL);
                    CK(cudaMemcpy(got_rings.data(), d_rings[g], static_cast<size_t>(NL) * sizeof(GdnDeltaLogLayerL8), cudaMemcpyDeviceToHost));
                    std::vector<float> got_S(static_cast<size_t>(NL) * kLayerFloats);
                    CK(cudaMemcpy(got_S.data(), d_states[g], got_S.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    for (int l = 0; l < NL; ++l) {
                        if (got_rings[l].head_len != 0 || got_rings[l].pending_base != 0 ||
                            got_rings[l].pending_T != 0 || got_rings[l].flush_flag != 0) {
                            ++meta_bad;
                        }
                        exp_h[g][l] = 0;
                        for (int r = 0; r < kS; ++r) {
                            for (int vh = 0; vh < HV; ++vh) {
                                for (int c = 0; c < kS; ++c) {
                                    const double got = static_cast<double>(got_S[static_cast<size_t>(l) * kLayerFloats + (static_cast<size_t>(r) * HV + vh) * kS + c]);
                                    max_s_err = std::max(max_s_err, std::fabs(got - ref_S[g][l][vh][static_cast<size_t>(r) * kS + c]));
                                }
                            }
                        }
                    }
                }
            }
        }
        for (int g = 0; g < G; ++g) {
            CK(cudaFree(d_states[g]));
            CK(cudaFree(d_rings[g]));
        }
        CK(cudaFree(d_h)); CK(cudaFree(d_gate)); CK(cudaFree(d_beta));
        CK(cudaFree(d_z)); CK(cudaFree(d_gamma)); CK(cudaFree(d_y)); CK(cudaFree(d_xq));

        const bool sub_d = d_ok && (k_hi_bad == 0u) && (meta_bad == 0u) && (max_y_err <= 5e-6) && (max_s_err <= 1e-6);
        std::printf("[DeltaLog Split-4 Batched G=6 SelfCommit+Q8+2L Flush/Reset] k_bad=%zu meta_bad=%zu max_y=%.2e max_S=%.2e -> %s\n",
                    k_hi_bad, meta_bad, max_y_err, max_s_err, sub_d ? "PASS" : "FAIL");
        ok &= sub_d;
    }

    CK(cudaStreamDestroy(stream));
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    bool only_deltalog = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--only-deltalog") == 0) {
            only_deltalog = true;
        }
    }

    int dev = 0;
    CK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, dev));
    const int cc = prop.major * 10 + prop.minor;
    std::printf("=== Strata-AGX CUDA Sidecar Parity Suite (GPU %d: %s, sm_%d, n_embd=%d, n_ff=%d%s) ===\n",
                dev, prop.name, cc, kEmbd, kFF, only_deltalog ? ", --only-deltalog" : "");

    if (only_deltalog) {
        const bool dl_ok = test_deltalog_split4_parity();
        std::printf("=== OVERALL AGX CUDA PARITY (only-deltalog): %s ===\n", dl_ok ? "ALL PASS" : "FAILED");
        return dl_ok ? 0 : 1;
    }

    bool all_ok = true;

    // 1. ALL 7 Swift-Qwen4-35B-A3B-GSQ-RCO-Q4_K_S MoE pairs (40/40 layers + L40 MTP) + odd/partial tiles + DM16.
    all_ok &= test_moe_pair(T_IQ4_XS, T_IQ4_XS, 19, 4, 2, cc, true);    // 22 layers (odd T=19 + DM16)
    all_ok &= test_moe_pair(T_IQ4_XS, T_IQ4_XS, 137, 2, 2, cc, false);  // >128 tile boundary + tail.
    all_ok &= test_moe_pair(T_IQ4_XS, T_Q4_K,   19, 4, 2, cc, true);    // 10 layers (+ DM16)
    all_ok &= test_moe_pair(T_Q3_K,   T_IQ4_XS, 19, 4, 2, cc, false);   //  3 layers (L01,02,12)
    all_ok &= test_moe_pair(T_Q4_K,   T_Q4_K,   19, 4, 2, cc, true);    //  2+1 layers (L10,20,40)
    all_ok &= test_moe_pair(T_Q2_K,   T_IQ4_XS, 19, 4, 2, cc, false);   //  1 layer  (L00)
    all_ok &= test_moe_pair(T_Q3_K,   T_Q4_K,   19, 4, 2, cc, false);   //  1 layer  (L13)
    all_ok &= test_moe_pair(T_Q4_K,   T_IQ4_XS, 19, 4, 2, cc, false);   //  1 layer  (L39)

    // 2. Grouped W8I8_KGRP=32 & 128 outlier channel test
    all_ok &= test_w8i8_kgrp_outlier_proof();

    // 3. Static PEFT LoRA merge + Vision lora_scale=0.0 delta cancellation
    all_ok &= test_lora_static_and_vision_bypass();

    // 4. Distributed per-GPU BF16 PLE + Zero-DRAM Top-64 + Handoff + GDN
    all_ok &= test_ple_distributed_and_sidecars();

    // 5. Producer-fused gr_mix_r->Q8_1 + QSA Q4_0 FWHT-256 Gate Epilogue parity
    all_ok &= test_track_a5_prefill_kernels();

    // 6. Signed-IQ 2-CTA INT8 TC Prefill (IQ3_S, IQ3_XXS, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_M) + odd tails + mixed + down_rot FWHT-128.
    for (int T : {1, 17, 65, 257}) {
        all_ok &= test_moe_pair(T_IQ3_S,   T_IQ3_S,   T, 4, 2, cc, T == 65);
        all_ok &= test_moe_pair(T_IQ3_XXS, T_IQ3_XXS, T, 4, 2, cc, false);
        all_ok &= test_moe_pair(T_IQ2_XXS, T_IQ2_XXS, T, 4, 2, cc, false);
        all_ok &= test_moe_pair(T_IQ2_XS,  T_IQ2_XS,  T, 4, 2, cc, false);
        all_ok &= test_moe_pair(T_IQ2_S,   T_IQ2_S,   T, 4, 2, cc, T == 65);
        all_ok &= test_moe_pair(T_IQ1_M,   T_IQ1_M,   T, 4, 2, cc, false);
    }
    all_ok &= test_moe_pair(T_IQ3_S,  T_IQ4_XS, 65, 4, 2, cc, true);
    all_ok &= test_moe_pair(T_IQ4_XS, T_IQ3_S,  65, 4, 2, cc, false);
    all_ok &= test_signed_iq_down_rot_native(T_IQ3_S,   T_IQ3_S,  65, 4, 2, false);
    all_ok &= test_signed_iq_down_rot_native(T_IQ3_XXS, T_IQ2_S,  17, 4, 2, true);
    all_ok &= test_signed_iq_down_rot_native(T_IQ1_M,   T_IQ2_XS, 17, 4, 2, false);

    // 7. Fused Decode Epilogue (Top-8 + Shared + HC Residual + Next-Layer RMSNorm -> Q8_1)
    all_ok &= test_ws05_decode_epilogue_fused();

    // 8. prefill-opt Prefill Overhaul (W8A8->BF16 STG.128, O(log N) upcast, z_bf16 norm, K128 128x128, HC K_GRP=256)
    all_ok &= test_s28_prefill_overhaul();

    // 9. prefill-v4 True-70K Prefill Suite (Stage 1 kscalar_v4 + Stage 2A QSA V4 + Stage 2B Select u16 + Stage 3 hc_write K256)
    all_ok &= test_s52_prefill_suite(cc);

    // 10. DeltaLog Split-4 FP32 GDN Deferred State Writes (2-Pass, Shared HK=16, Odd-Tail, Graph + CommitMega)
    all_ok &= test_deltalog_split4_parity();

    std::printf("=== OVERALL AGX CUDA PARITY: %s ===\n", all_ok ? "ALL PASS" : "FAILED");
    return all_ok ? 0 : 1;
}
