#pragma once
// include/strata/agx/vit_fp8_kgrp128.hpp - Ada (sm_89) K_GRP=128 Block-Scaled FP8 E4M3
// Tensor-Core GEMM (`QMMA.16832.F32.E4M3.E4M3`) & Multi-Level Endpoint Protection for Vision
// Transformer (`STRATA_VIT_FP8_TC=3`, `STRATA_VIT_FP8_PROTECT_ENDS=0..3`, default=0).
//
// Pure C++17 header: safe to include from standalone `strata_vit_own` (`terminal/tools/vision/own/`)
// and host CPU unit tests WITHOUT linking `strata_core` or CUDA headers.
//
// Key Architectural Invariants:
//   - Group-wise K_GRP=128 FP8 E4M3 quantization (1 FP32 scale per 128 K-elements) isolates
//     post-GELU activation outliers (e.g. ffn_down K=4304) within local 128-channel tiles instead
//     of collapsing an entire 4,304-channel row under one per-row scale.
//   - Prime-269 zero-padding: `4304 = 16 * 269` (`4304 % 128 == 80`) is zero-padded to
//     `K_pad = ceil128(K) = 4352 = 34 * 128` in BOTH offline weight packing and runtime
//     1-warp=128-elem zero-SMEM activation quantization (`k < K ? val : 0.0f`), eliminating OOB
//     reads, NaNs, and inner-loop tail predicates.
//   - Group-major scale tables (`scale_x[n_grp, M]`, `scale_w[n_grp, N]`) guarantee 100% coalesced
//     scale loads inside the `QMMA` K-loop.
//   - Multi-level endpoint protection (`STRATA_VIT_FP8_PROTECT_ENDS`):
//       * 0: Patch embedding (`patch_embd`) always protected in FP32/FP16.
//       * 1: Also protect `blk.0.*` and `blk.26.*` in FP16.
//       * 2: Also protect spatial merger `mm.0.*` and `mm.2.*` (only ~1.8% of ViT FLOPs).
//       * 3: Also protect `blk.1.*` and `blk.25.*` in FP16.
//   - Clean sm_86 fallback: all `e4m3`/`QMMA` PTX is fenced under `__CUDA_ARCH__ >= 890`; runtime
//     `cc < 89` returns `false` so callers run exact FP16 `cublasGemmEx`.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace strata::agx {

inline constexpr float kVitFp8E4M3Max  = 448.0f;
inline constexpr int   kVitFp8KGrpSize = 128;

/// Source 16-bit dtype tags shared with standalone vision builds (no CUDA headers required).
enum VitFp8SrcDtype : int {
    kVitFp8SrcF32  = 0,
    kVitFp8SrcF16  = 1,
    kVitFp8SrcBF16 = 2,
};

/// Round K up to a multiple of 128 (`4304 -> 4352 = 34 * 128`, `1152 -> 1152`, `4608 -> 4608`).
inline constexpr int vit_fp8_ceil128(int k) noexcept {
    return (k <= 0) ? 0 : ((k + (kVitFp8KGrpSize - 1)) & ~(kVitFp8KGrpSize - 1));
}

inline constexpr int vit_fp8_num_kgrps(int k) noexcept {
    return vit_fp8_ceil128(k) / kVitFp8KGrpSize;
}

inline int vit_fp8_protect_ends_level_env() noexcept {
    const char* v = std::getenv("STRATA_VIT_FP8_PROTECT_ENDS");
    if (v == nullptr || v[0] == '\0') return 0;
    const int lvl = std::atoi(v);
    return (lvl < 0) ? 0 : ((lvl > 3) ? 3 : lvl);
}

inline int vit_fp8_tc_mode_env() noexcept {
    const char* v = std::getenv("STRATA_VIT_FP8_TC");
    if (v == nullptr || v[0] == '\0') return 0;
    const int m = std::atoi(v);
    return (m >= 1 && m <= 3) ? m : 0;
}

/// Returns true iff the named ViT weight tensor [rows, cols] is eligible for FP8 E4M3 quantization
/// under `protect_ends_level` (0..3). Always protects `patch_embd` and non-multiple-of-16 shapes.
inline bool vit_fp8_weight_eligible(const char* name, int rows, int cols,
                                    int protect_ends_level = 0) noexcept {
    if (rows <= 0 || cols <= 0 || (rows % 16) != 0 || (cols % 16) != 0) return false;
    if (name == nullptr) return true;
    if (std::strstr(name, "patch_embd") != nullptr) return false;
    if (protect_ends_level >= 1) {
        if (std::strstr(name, "blk.0.") != nullptr ||
            std::strstr(name, "blk.26.") != nullptr) {
            return false;
        }
    }
    if (protect_ends_level >= 2) {
        if (std::strstr(name, "mm.0.") != nullptr ||
            std::strstr(name, "mm.2.") != nullptr ||
            std::strcmp(name, "mm.0") == 0 ||
            std::strcmp(name, "mm.2") == 0) {
            return false;
        }
    }
    if (protect_ends_level >= 3) {
        if (std::strstr(name, "blk.1.") != nullptr ||
            std::strstr(name, "blk.25.") != nullptr) {
            return false;
        }
    }
    return true;
}

/// Pure CPU reference helpers for IEEE-754 FP8 E4M3FN (`satfinite`) and K_GRP=128 block-scaled GEMM.
namespace vit_fp8_kgrp128_ref {

/// Exact software IEEE-754 E4M3FN (`satfinite`, bias=7, max=448.0, no infinities) round-to-nearest-even.
inline uint8_t f32_to_e4m3_satfinite(float x) noexcept {
    if (!std::isfinite(x)) return 0u;
    const uint8_t sign = (x < 0.0f) ? 0x80u : 0x00u;
    float ax = std::fabs(x);
    if (ax >= kVitFp8E4M3Max) return static_cast<uint8_t>(sign | 0x7Eu);  // max finite = 448.0
    if (ax == 0.0f) return sign;

    // Subnormal range: < 2^-6 = 0.015625, step = 2^-9
    if (ax < 0.015625f) {
        const float scaled = ax * 512.0f;
        int m = static_cast<int>(std::nearbyint(scaled));
        if (m <= 0) return sign;
        if (m >= 8) return static_cast<uint8_t>(sign | 0x08u);  // rounds up to smallest normal
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(m));
    }

    int exp = 0;
    float frac = std::frexp(ax, &exp);  // ax = frac * 2^exp, frac in [0.5, 1.0)
    // Normalize to mantissa in [1.0, 2.0): ax = (frac*2) * 2^(exp-1)
    int e_unbiased = exp - 1;
    int e_biased = e_unbiased + 7;
    if (e_biased <= 0) {
        const float scaled = ax * 512.0f;
        int m = static_cast<int>(std::nearbyint(scaled));
        if (m <= 0) return sign;
        if (m >= 8) return static_cast<uint8_t>(sign | 0x08u);
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(m));
    }
    const float m_f = (frac * 2.0f - 1.0f) * 8.0f;
    int m = static_cast<int>(std::nearbyint(m_f));
    if (m >= 8) {
        m = 0;
        ++e_biased;
    }
    if (e_biased > 15 || (e_biased == 15 && m >= 7)) {
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    return static_cast<uint8_t>(sign | (static_cast<uint8_t>(e_biased) << 3) | static_cast<uint8_t>(m));
}

inline float e4m3_to_f32(uint8_t b) noexcept {
    const float sign = (b & 0x80u) ? -1.0f : 1.0f;
    const int exp = (b >> 3) & 0x0Fu;
    const int mant = b & 0x07u;
    if (exp == 15 && mant == 7) return 0.0f;  // NaN encoding never emitted by satfinite
    if (exp == 0) {
        return sign * std::ldexp(static_cast<float>(mant), -9);
    }
    return sign * std::ldexp(1.0f + static_cast<float>(mant) * 0.125f, exp - 7);
}

/// Quantize row-major `src[rows, K]` into zero-padded `dst_e4m3[rows, K_pad]` and group-major
/// `dst_scales[n_grp, rows]` (`scale = amax / 448.0f` computed strictly over `k < K`).
inline void quantize_kgrp128_host(const float* src, int rows, int K,
                                  std::vector<uint8_t>& dst_e4m3,
                                  std::vector<float>& dst_scales) {
    const int K_pad = vit_fp8_ceil128(K);
    const int n_grp = K_pad / kVitFp8KGrpSize;
    dst_e4m3.assign(static_cast<size_t>(rows) * static_cast<size_t>(K_pad), 0u);
    dst_scales.assign(static_cast<size_t>(n_grp) * static_cast<size_t>(rows), 0.0f);
    for (int r = 0; r < rows; ++r) {
        const float* srow = src + static_cast<size_t>(r) * K;
        uint8_t* drow = dst_e4m3.data() + static_cast<size_t>(r) * K_pad;
        for (int g = 0; g < n_grp; ++g) {
            const int k0 = g * kVitFp8KGrpSize;
            const int k1 = std::min(k0 + kVitFp8KGrpSize, K);
            float amax = 0.0f;
            for (int k = k0; k < k1; ++k) {
                const float v = std::isfinite(srow[k]) ? std::fabs(srow[k]) : 0.0f;
                if (v > amax) amax = v;
            }
            const float sc = (amax > 1e-30f) ? (amax / kVitFp8E4M3Max) : 0.0f;
            const float inv = (amax > 1e-30f) ? (kVitFp8E4M3Max / amax) : 0.0f;
            dst_scales[static_cast<size_t>(g) * rows + r] = sc;
            for (int k = k0; k < k1; ++k) {
                const float v = std::isfinite(srow[k]) ? srow[k] : 0.0f;
                drow[k] = f32_to_e4m3_satfinite(v * inv);
            }
            for (int k = k1; k < k0 + kVitFp8KGrpSize; ++k) {
                drow[k] = 0u;
            }
        }
    }
}

/// Exact CPU reference for K_GRP=128 block-scaled GEMM: Y[M, N] = A_q * W_q^T.
inline void gemm_kgrp128_host(const uint8_t* A_e4m3, const float* scale_x,
                              const uint8_t* W_e4m3, const float* scale_w,
                              float* Y_f32, int M, int N, int K) {
    const int K_pad = vit_fp8_ceil128(K);
    const int n_grp = K_pad / kVitFp8KGrpSize;
    for (int m = 0; m < M; ++m) {
        const uint8_t* arow = A_e4m3 + static_cast<size_t>(m) * K_pad;
        for (int n = 0; n < N; ++n) {
            const uint8_t* wrow = W_e4m3 + static_cast<size_t>(n) * K_pad;
            float total = 0.0f;
            for (int g = 0; g < n_grp; ++g) {
                const int k0 = g * kVitFp8KGrpSize;
                float grp_acc = 0.0f;
                for (int k = 0; k < kVitFp8KGrpSize; ++k) {
                    grp_acc += e4m3_to_f32(arow[k0 + k]) * e4m3_to_f32(wrow[k0 + k]);
                }
                const float sx = scale_x[static_cast<size_t>(g) * M + m];
                const float sw = scale_w[static_cast<size_t>(g) * N + n];
                total = std::fma(grp_acc * sx, sw, total);
            }
            Y_f32[static_cast<size_t>(m) * N + n] = total;
        }
    }
}

}  // namespace vit_fp8_kgrp128_ref

struct VitFp8Kgrp128Stats {
    uint64_t gemm_calls = 0;
    uint64_t fallbacks = 0;
    uint64_t weight_count = 0;
    uint64_t weight_fp8_bytes = 0;
    uint64_t weight_scale_bytes = 0;
};

/// Link-decoupled ops table so standalone vision targets automatically bind Mode 3 while tests
/// that omit `vit_fp8_kgrp128_vit.cu` link with zero unresolved symbols.
struct VitFp8Kgrp128Ops {
    bool (*register_weight)(int device, const void* key_ptr, const void* d_src_16,
                            int src_dtype, int rows, int cols, const char* name, void* stream) noexcept = nullptr;
    bool (*gemm)(int device, const void* key_ptr, const void* d_a_16, int a_dtype,
                 int M, int N, int K, float* d_y_f32, std::string& err, void* stream) noexcept = nullptr;
    void (*release_device)(int device) noexcept = nullptr;
};

#if !defined(STRATA_VIT_HIP)
void vit_fp8_kgrp128_bind_ops(const VitFp8Kgrp128Ops& ops) noexcept;
#endif

#if (defined(STRATA_AGX_VIT_FP8_KGRP128) || defined(STRATA_AGX_EXT)) && !defined(STRATA_VIT_HIP)
/// Returns true iff `STRATA_VIT_FP8_TC == 3` AND `device` has compute capability >= 8.9 (Ada+).
bool vit_fp8_kgrp128_active(int device) noexcept;

/// Register ViT weight matrix [rows, cols] (row-major FP16/BF16) under non-owning `key_ptr`.
/// Zero-pads `cols -> ceil128(cols)` (`4304 -> 4352`) and computes group-major FP32 scales.
bool vit_fp8_kgrp128_register_weight(int device, const void* key_ptr, const void* d_src_16,
                                     int src_dtype, int rows, int cols, const char* name,
                                     void* stream = nullptr) noexcept;

/// Execute K_GRP=128 block-scaled FP8 E4M3 QMMA GEMM: Y[M, N] (FP32) = A[M, K] (FP16/BF16) * W[N, K]^T.
/// Capture-safe when scratch is already sized; returns false cleanly on sm_86 or unregistered weights.
bool vit_fp8_kgrp128_gemm(int device, const void* key_ptr, const void* d_a_16, int a_dtype,
                          int M, int N, int K, float* d_y_f32, std::string& err,
                          void* stream = nullptr) noexcept;

/// Benchmark helper reusing pre-quantized `d_act_e4m3` + `d_act_scale` from an immediately prior
/// `vit_fp8_kgrp128_gemm` call for the exact same (M, N, K) to isolate pure QMMA kernel TFLOPS.
bool vit_fp8_kgrp128_gemm_only_prequant(int device, const void* key_ptr, int M, int N, int K,
                                        float* d_y_f32, std::string& err,
                                        void* stream = nullptr) noexcept;

/// Free all owned K_GRP=128 FP8 weights and scratch for `device` (safe under runtime teardown).
void vit_fp8_kgrp128_release_device(int device) noexcept;

VitFp8Kgrp128Stats vit_fp8_kgrp128_stats(int device) noexcept;
#else
inline bool vit_fp8_kgrp128_active(int) noexcept { return false; }
inline bool vit_fp8_kgrp128_register_weight(int, const void*, const void*, int, int, int, const char*,
                                            void* = nullptr) noexcept { return false; }
inline bool vit_fp8_kgrp128_gemm(int, const void*, const void*, int, int, int, int, float*,
                                 std::string&, void* = nullptr) noexcept { return false; }
inline bool vit_fp8_kgrp128_gemm_only_prequant(int, const void*, int, int, int, float*,
                                               std::string&, void* = nullptr) noexcept { return false; }
inline void vit_fp8_kgrp128_release_device(int) noexcept {}
inline VitFp8Kgrp128Stats vit_fp8_kgrp128_stats(int) noexcept { return {}; }
#endif

}  // namespace strata::agx
