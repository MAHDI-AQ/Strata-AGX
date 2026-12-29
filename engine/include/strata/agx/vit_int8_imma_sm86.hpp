#pragma once
// include/strata/agx/vit_int8_imma_sm86.hpp - Ampere/Ada (`sm_80+` / `sm_86` RTX 3090 284 TOPS)
// K_GRP=128 Block-Scaled INT8 IMMA (`IMMA.16832.S8.S8`) Vision Transformer GEMM sidecar
// (`STRATA_VIT_INT8_TC=1`, default=0).
//
// Designed specifically to accelerate dual-Ampere (`2x RTX 3090 sm_86`) Vision Transformer inference:
//   - On Ampere `sm_86`, `IMMA.16832.S8.S8` delivers 284 TOPS (4.0x faster than `71 TF` FP16->FP32
//     cuBLAS!) and supports BOTH compact `Q8_0` mmproj weights AND `FP16`/`BF16` weights uniformly.
//   - Exact Prime-269 zero-padding (`K=4304 -> K_pad=4352 = 34 * 128`) in both weight packing
//     (including arbitrary `K % 32 != 0` row-unaligned `Q8_0` blocks!) and runtime activation quant.
//   - Respects multi-level endpoint protection (`STRATA_VIT_INT8_PROTECT_ENDS` / `STRATA_VIT_FP8_PROTECT_ENDS`).
//   - Pure C++17 header: safe for host-only unit tests without CUDA headers.

#include "strata/agx/vit_fp8_kgrp128.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace strata::agx {

inline constexpr float kVitInt8Max      = 127.0f;
inline constexpr int   kVitInt8KGrpSize = 128;

enum VitInt8SrcDtype : int {
    kVitInt8SrcF16  = 1,
    kVitInt8SrcBF16 = 2,
    kVitInt8SrcQ8_0 = 3,
};

inline bool vit_int8_tc_enabled() noexcept {
    const char* v = std::getenv("STRATA_VIT_INT8_TC");
    if (v == nullptr || v[0] == '\0') return false;
    return std::atoi(v) != 0;
}

inline int vit_int8_protect_ends_level_env() noexcept {
    const char* v = std::getenv("STRATA_VIT_INT8_PROTECT_ENDS");
    if (v == nullptr || v[0] == '\0') {
        return vit_fp8_protect_ends_level_env();
    }
    const int lvl = std::atoi(v);
    return std::clamp(lvl, 0, 3);
}

inline bool vit_int8_weight_eligible(const char* name, int rows, int cols,
                                     int protect_ends_level = 0) noexcept {
    return vit_fp8_weight_eligible(name, rows, cols, protect_ends_level);
}

/// Pure CPU reference helpers for K_GRP=128 block-scaled symmetric INT8 GEMM & Q8_0 repacking.
namespace vit_int8_imma_ref {

inline int8_t f32_to_i8_sat(float x) noexcept {
    if (!std::isfinite(x)) return 0;
    const float r = std::nearbyint(x);
    if (r >= 127.0f) return 127;
    if (r <= -127.0f) return -127;
    return static_cast<int8_t>(r);
}

inline void quantize_kgrp128_i8_host(const float* src, int rows, int K,
                                     std::vector<int8_t>& dst_i8,
                                     std::vector<float>& dst_scales) {
    const int K_pad = vit_fp8_ceil128(K);
    const int n_grp = K_pad / kVitInt8KGrpSize;
    dst_i8.assign(static_cast<size_t>(rows) * static_cast<size_t>(K_pad), 0);
    dst_scales.assign(static_cast<size_t>(n_grp) * static_cast<size_t>(rows), 0.0f);
    for (int r = 0; r < rows; ++r) {
        const float* srow = src + static_cast<size_t>(r) * K;
        int8_t* drow = dst_i8.data() + static_cast<size_t>(r) * K_pad;
        for (int g = 0; g < n_grp; ++g) {
            const int k0 = g * kVitInt8KGrpSize;
            const int k1 = std::min(k0 + kVitInt8KGrpSize, K);
            float amax = 0.0f;
            for (int k = k0; k < k1; ++k) {
                const float v = std::isfinite(srow[k]) ? std::fabs(srow[k]) : 0.0f;
                if (v > amax) amax = v;
            }
            const float sc  = (amax > 1e-30f) ? (amax / kVitInt8Max) : 0.0f;
            const float inv = (amax > 1e-30f) ? (kVitInt8Max / amax) : 0.0f;
            dst_scales[static_cast<size_t>(g) * rows + r] = sc;
            for (int k = k0; k < k1; ++k) {
                const float v = std::isfinite(srow[k]) ? srow[k] : 0.0f;
                drow[k] = f32_to_i8_sat(v * inv);
            }
            for (int k = k1; k < k0 + kVitInt8KGrpSize; ++k) {
                drow[k] = 0;
            }
        }
    }
}

/// Exact CPU reference for K_GRP=128 INT8 IMMA GEMM: Y[M, N] = A_i8 * W_i8^T with FP32 group scales.
inline void gemm_kgrp128_i8_host(const int8_t* A_i8, const float* scale_x,
                                 const int8_t* W_i8, const float* scale_w,
                                 float* Y_f32, int M, int N, int K) {
    const int K_pad = vit_fp8_ceil128(K);
    const int n_grp = K_pad / kVitInt8KGrpSize;
    for (int m = 0; m < M; ++m) {
        const int8_t* arow = A_i8 + static_cast<size_t>(m) * K_pad;
        for (int n = 0; n < N; ++n) {
            const int8_t* wrow = W_i8 + static_cast<size_t>(n) * K_pad;
            float total = 0.0f;
            for (int g = 0; g < n_grp; ++g) {
                const int k0 = g * kVitInt8KGrpSize;
                int32_t grp_acc = 0;
                for (int k = 0; k < kVitInt8KGrpSize; ++k) {
                    grp_acc += static_cast<int32_t>(arow[k0 + k]) * static_cast<int32_t>(wrow[k0 + k]);
                }
                const float sx = scale_x[static_cast<size_t>(g) * M + m];
                const float sw = scale_w[static_cast<size_t>(g) * N + n];
                total = std::fma(static_cast<float>(grp_acc) * sx, sw, total);
            }
            Y_f32[static_cast<size_t>(m) * N + n] = total;
        }
    }
}

}  // namespace vit_int8_imma_ref

struct VitInt8ImmaStats {
    uint64_t gemm_calls = 0;
    uint64_t fallbacks = 0;
    uint64_t weight_count = 0;
    uint64_t weight_i8_bytes = 0;
    uint64_t weight_scale_bytes = 0;
};

#if defined(STRATA_AGX_VIT_INT8_IMMA_SM86) && !defined(STRATA_VIT_HIP)
bool vit_int8_imma_sm86_active(int device) noexcept;

bool vit_int8_imma_sm86_register_weight(int device, const void* key_ptr, const void* d_src,
                                        int src_dtype, int rows, int cols, const char* name,
                                        void* stream = nullptr) noexcept;

bool vit_int8_imma_sm86_gemm(int device, const void* key_ptr, const void* d_a_16, int a_dtype,
                             int M, int N, int K, float* d_y_f32, std::string& err,
                             void* stream = nullptr) noexcept;

void vit_int8_imma_sm86_release_device(int device) noexcept;

VitInt8ImmaStats vit_int8_imma_sm86_stats(int device) noexcept;
#else
inline bool vit_int8_imma_sm86_active(int) noexcept { return false; }
inline bool vit_int8_imma_sm86_register_weight(int, const void*, const void*, int, int, int,
                                               const char*, void* = nullptr) noexcept { return false; }
inline bool vit_int8_imma_sm86_gemm(int, const void*, const void*, int, int, int, int, float*,
                                    std::string&, void* = nullptr) noexcept { return false; }
inline void vit_int8_imma_sm86_release_device(int) noexcept {}
inline VitInt8ImmaStats vit_int8_imma_sm86_stats(int) noexcept { return {}; }
#endif

}  // namespace strata::agx
