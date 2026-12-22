// include/strata/core/lora_promote_q8.hpp - Single-pass host dequant + LoRA merge + Q8_0 promotion helper.
//
// Used by NativeDense::load() when STRATA_LORA_STATIC_MERGE_PROMOTE_Q8=1 (default 0) so quantized 4-to-6-bit
// LoRA dense matrices (IQ4_XS, Q4_K, Q5_K, Q6_K, etc.) are promoted and statically merged in a single host FP32
// pass (zero double-quant, zero DenseArena leak, zero extra GPU kernels, exact BootCrc & STRATA_Q8_INPLACE compat).
// Pure C++20 header with zero CUDA dependencies so host CPU unit tests verify the exact production path directly.
#pragma once

#include "strata/artifact/dequant.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/loop_adapter.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace strata::core {

#if defined(STRATA_Q4_OPT) && defined(STRATA_WITH_LOOP) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && \
    !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL)

/// Parse a `blk.<L>.<dense_proj>.weight` tensor name into `(layer, LoopTarget)` for the 10 quantized dense targets.
inline bool parse_lora_dense_target(const std::string& name, int64_t& layer_out,
                                    strata::kernels::LoopTarget& tgt_out) {
    using LT = strata::kernels::LoopTarget;
    if (name.rfind("blk.", 0) != 0) return false;
    const size_t dot = name.find('.', 4);
    if (dot == std::string::npos || dot == 4) return false;
    char* endp = nullptr;
    const long long l = std::strtoll(name.c_str() + 4, &endp, 10);
    if (endp != name.c_str() + dot || l < 0) return false;
    const std::string_view suffix(name.data() + dot, name.size() - dot);
    struct SuffixMap {
        const char* sfx;
        LT tgt;
    };
    static constexpr SuffixMap kMap[] = {
        {".attn_qkv.weight",       LT::kGdnQkv},
        {".attn_gate.weight",      LT::kGdnZ},
        {".ssm_out.weight",        LT::kGdnOut},
        {".attn_q.weight",         LT::kQsaQ},
        {".attn_k.weight",         LT::kQsaK},
        {".attn_v.weight",         LT::kQsaV},
        {".attn_output.weight",    LT::kQsaO},
        {".ffn_gate_shexp.weight", LT::kShGate},
        {".ffn_up_shexp.weight",   LT::kShUp},
        {".ffn_down_shexp.weight", LT::kShDown},
    };
    for (const auto& e : kMap) {
        if (suffix == e.sfx) {
            layer_out = (int64_t) l;
            tgt_out = e.tgt;
            return true;
        }
    }
    return false;
}

/// Block geometry for GGUF quantized formats supported by single-pass host dequant + LoRA merge -> Q8_0.
inline bool lora_promote_type_geometry(int ggml_type, int& blk_elems, int& blk_bytes) {
    switch (ggml_type) {
    case 2:   blk_elems = 32;  blk_bytes = 18;  return true;  // Q4_0
    case 6:   blk_elems = 32;  blk_bytes = 22;  return true;  // Q5_0
    case 7:   blk_elems = 32;  blk_bytes = 24;  return true;  // Q5_1
    case 11:  blk_elems = 256; blk_bytes = 110; return true;  // Q3_K
    case 12:  blk_elems = 256; blk_bytes = 144; return true;  // Q4_K
    case 13:  blk_elems = 256; blk_bytes = 176; return true;  // Q5_K
    case 14:  blk_elems = 256; blk_bytes = 210; return true;  // Q6_K
    case 20:  blk_elems = 32;  blk_bytes = 18;  return true;  // IQ4_NL
    case 23:  blk_elems = 256; blk_bytes = 136; return true;  // IQ4_XS
    case 42:  blk_elems = 64;  blk_bytes = 18;  return true;  // Q2_0
    default:  return false;
    }
}

inline bool can_dequant_promote_type(int ggml_type) {
    int be = 0, bb = 0;
    return lora_promote_type_geometry(ggml_type, be, bb);
}

inline void dequant_lora_promote_block(int ggml_type, const uint8_t* src, float* out) {
    switch (ggml_type) {
    case 2:   strata::dequantize_q4_0(src, out);   break;
    case 6:   strata::dequantize_q5_0(src, out);   break;
    case 7:   strata::dequantize_q5_1(src, out);   break;
    case 11:  strata::dequantize_q3_K(src, out);   break;
    case 12:  strata::dequantize_q4_K(src, out);   break;
    case 13:  strata::dequantize_q5_K(src, out);   break;
    case 14:  strata::dequantize_q6_K(src, out);   break;
    case 20:  strata::dequantize_iq4_nl(src, out); break;
    case 23:  strata::dequantize_iq4_xs(src, out); break;
    case 42:  strata::dequantize_q2_0(src, out);   break;
    default:  break;
    }
}

/// Single-pass 8-thread host FP32 dequant + `W + B_eff @ A` + Q8_0 quantize.
/// Matches `lora_static_merge_q8_kernel` rounding (`d_stored = f32_from_f16(f16_from_f32(min(amax/127, 65504)))`,
/// `clamp(lrintf(w_new / d_stored), -127, 127)`, non-finite elements clamped to 0.0f).
inline std::vector<uint8_t> q8_0_merge_quantized_host(int ggml_type, const void* src, int in_dim, int out_dim,
                                                      const float* a, const float* b_eff, int rank) {
    int blk_elems = 0, blk_bytes = 0;
    if (src == nullptr || in_dim <= 0 || out_dim <= 0 || (in_dim & 31) != 0 ||
        !lora_promote_type_geometry(ggml_type, blk_elems, blk_bytes) || (in_dim % blk_elems) != 0) {
        return {};
    }
    const size_t n_src_blocks = (size_t) (in_dim / blk_elems);
    const size_t row_src_bytes = n_src_blocks * (size_t) blk_bytes;
    const size_t n_q8_blocks = (size_t) (in_dim >> 5);
    const size_t row_q8_bytes = n_q8_blocks * 34u;
    std::vector<uint8_t> out((size_t) out_dim * row_q8_bytes);
    const auto* src_bytes = static_cast<const uint8_t*>(src);

    auto work = [&](int r0, int r1) {
        std::vector<float> row_f((size_t) in_dim);
        std::vector<float> delta((size_t) in_dim);
        for (int o = r0; o < r1; ++o) {
            const uint8_t* row_src = src_bytes + (size_t) o * row_src_bytes;
            for (size_t sb = 0; sb < n_src_blocks; ++sb) {
                dequant_lora_promote_block(ggml_type, row_src + sb * (size_t) blk_bytes,
                                           row_f.data() + sb * (size_t) blk_elems);
            }
            if (a != nullptr && b_eff != nullptr && rank > 0) {
                std::fill(delta.begin(), delta.end(), 0.0f);
                const float* b_row = b_eff + (size_t) o * (size_t) rank;
                for (int r = 0; r < rank; ++r) {
                    const float br = b_row[r];
                    const float* a_row = a + (size_t) r * (size_t) in_dim;
                    for (int k = 0; k < in_dim; ++k) {
                        delta[(size_t) k] = std::fmaf(br, a_row[k], delta[(size_t) k]);
                    }
                }
                for (int k = 0; k < in_dim; ++k) {
                    row_f[(size_t) k] += delta[(size_t) k];
                }
            }
            uint8_t* row_dst = out.data() + (size_t) o * row_q8_bytes;
            for (size_t b = 0; b < n_q8_blocks; ++b) {
                float vals[32];
                float amax = 0.0f;
                const size_t base = b << 5;
                for (int j = 0; j < 32; ++j) {
                    float wn = row_f[base + (size_t) j];
                    if (!std::isfinite(wn)) wn = 0.0f;
                    vals[j] = wn;
                    amax = (std::max)(amax, std::fabs(wn));
                }
                const float d_new = (std::min)(amax * (1.0f / 127.0f), 65504.0f);
                const uint16_t hb = strata::kernels::f16_from_f32(d_new);
                const float d_stored = strata::fp16_to_fp32(hb);
                const float id = (d_stored > 0.0f) ? (1.0f / d_stored) : 0.0f;
                uint8_t* dst = row_dst + b * 34u;
                std::memcpy(dst, &hb, 2);
                for (int j = 0; j < 32; ++j) {
                    const float scaled = (std::max)(-127.0f, (std::min)(127.0f, vals[j] * id));
                    int qi = (int) std::lrintf(scaled);
                    if (qi > 127) qi = 127;
                    else if (qi < -127) qi = -127;
                    dst[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(qi));
                }
            }
        }
    };

    const unsigned hw = (std::max)(1u, std::thread::hardware_concurrency());
    const unsigned nt = (out_dim <= 64) ? 1u : (std::min)(8u, (std::min)(hw, (unsigned) out_dim));
    if (nt <= 1u) {
        work(0, out_dim);
    } else {
        std::vector<std::thread> pool;
        pool.reserve(nt);
        for (unsigned i = 0; i < nt; ++i) {
            const int r0 = (int) ((int64_t) out_dim * i / nt);
            const int r1 = (int) ((int64_t) out_dim * (i + 1) / nt);
            pool.emplace_back(work, r0, r1);
        }
        for (auto& th : pool) th.join();
    }
    return out;
}

#endif

}  // namespace strata::core
