#pragma once
// include/strata/agx/vulcan_sparsity_vit_fp8.hpp - AD102 (sm_89) Exclusive Native FP8 E4M3
// Tensor-Core GEMM for Vision Transformer (`STRATA_VIT_FP8_TC=1|2`, default=0).
//
// Pure C++17 header: safe to include from standalone `strata_vit_own` (`terminal/tools/vision/own/`)
// WITHOUT linking `strata_core`. Guard call sites with `#if defined(STRATA_AGX_VULCAN_VIT_FP8) && defined(STRATA_VIT_CUDA)`.
//
// Modes:
//   - 0 (default): Disabled (byte-identical upstream K_HF cublasGemmEx).
//   - 1 (Iter-1):  cuBLASLt FP8 E4M3 TN per-tensor dynamic activation scaling + FAST_ACCUM=1
//                  (660.6 TF/s on AD102 sm_89; STRATA_VIT_FP8_FAST_ACCUM=0 tests 330.3 TF/s F32 accum).
//                  Automatically pads M % 16 != 0 (1080p merger M=120, odd 1337x777 M=1029) in FP8
//                  scratch so cublasLtMatmul never returns CUBLAS_STATUS_NOT_SUPPORTED.
//   - 2 (Iter-2):  Custom 0-spill sm_89 `QMMA.16832.F32.E4M3.E4M3` per-row activation x per-channel
//                  weight GEMM with fused FP32 epilogue (`acc * scale_x[m] * scale_w[n]`) and
//                  arbitrary odd-M/N bounds masking — shields high-contrast 1px 1440p micro-text
//                  from per-tensor outlier clipping!
//
// Safety & Ownership Invariants:
//   - Clean sm_86 (RTX 3090) fallback: `#if __CUDA_ARCH__ >= 890` guards all e4m3/QMMA PTX; runtime
//     `cc < 89` returns false -> byte-identical K_HF cublasGemmEx.
//   - Non-owning key registry: NEVER calls `cudaFree(key_ptr)` on `VitGpuImpl`'s `m.allocs` pointers
//     (zero double-free!). All FP8 weight & scratch buffers are owned privately and freed cleanly in
//     `vulcan_vit_fp8_release_device(device)`.
//   - ALWAYS protects `v.patch_embd.weight` in FP32 (1px RGB edges). Optional `STRATA_VIT_FP8_PROTECT_ENDS=1`
//     also keeps `v.blk.0.*` and `v.blk.26.*` in FP16 for 12/12 1440p OCR margin.

#include "strata/agx/vit_fp8_kgrp128.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

namespace strata::agx {

inline constexpr float kVulcanFp8E4M3Max = 448.0f;

/// Source 16-bit weight/activation dtype tags (avoids requiring cudaDataType_t in pure C++ headers).
enum VulcanVitDtype : int {
    kVulcanVitF32  = 0,
    kVulcanVitF16  = 1,
    kVulcanVitBF16 = 2,
};

inline int vulcan_vit_fp8_tc_mode() noexcept {
    return vit_fp8_tc_mode_env();
}

inline bool vulcan_vit_fp8_fast_accum_enabled() noexcept {
    const char* v = std::getenv("STRATA_VIT_FP8_FAST_ACCUM");
    if (v == nullptr || v[0] == '\0') return true;
    return std::atoi(v) != 0;
}

inline int vulcan_vit_fp8_protect_ends_level() noexcept {
    return vit_fp8_protect_ends_level_env();
}

inline bool vulcan_vit_fp8_protect_ends_enabled() noexcept {
    return vulcan_vit_fp8_protect_ends_level() > 0;
}

inline bool vulcan_vit_fp8_out_f16_enabled() noexcept {
    const char* v = std::getenv("STRATA_VIT_FP8_OUT_F16");
    if (v == nullptr || v[0] == '\0') return false;
    return std::atoi(v) != 0;
}

/// Returns true if the named ViT weight matrix is eligible for FP8 E4M3 quantization.
/// ALWAYS returns false for patch embedding (1px micro-text edges) and non-multiple-of-16 K/N.
inline bool vulcan_vit_fp8_weight_eligible(const char* name, int rows, int cols,
                                           bool protect_ends = false) noexcept {
    return vit_fp8_weight_eligible(name, rows, cols, protect_ends ? 1 : 0);
}

inline bool vulcan_vit_fp8_weight_eligible_level(const char* name, int rows, int cols,
                                                 int protect_ends_level) noexcept {
    return vit_fp8_weight_eligible(name, rows, cols, protect_ends_level);
}

/// Round M up to a multiple of 16 for sm_89 cuBLASLt FP8 TN alignment (handles 1080p M=120 & odd 1337x777).
inline constexpr int vulcan_vit_fp8_ceil16(int m) noexcept {
    return (m <= 0) ? 0 : ((m + 15) & ~15);
}

struct VulcanVitFp8Stats {
    uint64_t lt_calls = 0;
    uint64_t qmma_per_row_calls = 0;
    uint64_t fallbacks = 0;
    uint64_t weight_count = 0;
    uint64_t weight_fp8_bytes = 0;
};

#if (defined(STRATA_AGX_VULCAN_VIT_FP8) || defined(STRATA_AGX_EXT)) && !defined(STRATA_VIT_HIP)
/// Returns true iff STRATA_VIT_FP8_TC in {1,2} AND `device` has compute capability >= 8.9 (AD102+).
bool vulcan_vit_fp8_tc_active(int device) noexcept;

/// Register a ViT weight matrix [rows, cols] (row-major FP16 or BF16 on `device`) under non-owning
/// key `key_ptr` (typically `DevW::p`). Quantizes to FP8 E4M3 (`satfinite`) + computes BOTH
/// per-tensor scale (`amax/448`) AND per-channel scales (`scale_w[rows]`).
/// NEVER frees `key_ptr`! Returns true if registered for FP8 execution.
bool vulcan_vit_fp8_register_weight(int device, const void* key_ptr, const void* d_src_16,
                                    int src_dtype, int rows, int cols, const char* name,
                                    void* stream = nullptr) noexcept;

/// Execute FP8 E4M3 GEMM: y[M, N] (FP32) = A[M, K] (FP16/BF16) * W[N, K]^T.
/// Returns true if executed via AD102 FP8 TC (Mode 1 cuBLASLt or Mode 2 custom QMMA per-row);
/// returns false cleanly on sm_86, unregistered weight, or disabled flag (caller runs cublasGemmEx).
bool vulcan_vit_fp8_gemm(int device, const void* key_ptr, const void* d_a_16, int a_dtype,
                         int M, int N, int K, float* d_y_f32, std::string& err,
                         void* stream = nullptr, int mode_override = 0) noexcept;

/// Standalone explicit-mode benchmark/test entry points (Mode 1 cuBLASLt F32/F16 vs Mode 2 custom QMMA per-row).
bool vulcan_vit_fp8_gemm_explicit(int device, const void* key_ptr, const void* d_a_16, int a_dtype,
                                  int M, int N, int K, float* d_y_f32, int mode, bool fast_accum,
                                  std::string& err, void* stream = nullptr,
                                  bool out_f16 = false) noexcept;

/// Standalone GEMM-only benchmark helper: reuses the pre-quantized FP8 activation buffer populated
/// by an immediately preceding `vulcan_vit_fp8_gemm_explicit` call for the exact same (M, N, K, mode)
/// so Suite 3 reports both E2E (quant+GEMM[+widen]) and pure GEMM-only TFLOPS.
bool vulcan_vit_fp8_gemm_only_prequant(int device, const void* key_ptr, int M, int N, int K,
                                       float* d_y_f32, int mode, bool fast_accum, bool out_f16,
                                       std::string& err, void* stream = nullptr) noexcept;

/// Free all FP8 weights, cuBLASLt handle/plans, and scratch owned by `device`.
void vulcan_vit_fp8_release_device(int device) noexcept;

VulcanVitFp8Stats vulcan_vit_fp8_stats(int device) noexcept;
#else
inline bool vulcan_vit_fp8_tc_active(int) noexcept { return false; }
inline bool vulcan_vit_fp8_register_weight(int, const void*, const void*, int, int, int, const char*,
                                           void* = nullptr) noexcept { return false; }
inline bool vulcan_vit_fp8_gemm(int, const void*, const void*, int, int, int, int, float*,
                                std::string&, void* = nullptr, int = 0) noexcept { return false; }
inline bool vulcan_vit_fp8_gemm_explicit(int, const void*, const void*, int, int, int, int, float*,
                                         int, bool, std::string&, void* = nullptr, bool = false) noexcept {
    return false;
}
inline bool vulcan_vit_fp8_gemm_only_prequant(int, const void*, int, int, int, float*, int, bool,
                                              bool, std::string&, void* = nullptr) noexcept {
    return false;
}
inline void vulcan_vit_fp8_release_device(int) noexcept {}
inline VulcanVitFp8Stats vulcan_vit_fp8_stats(int) noexcept { return {}; }
#endif

}  // namespace strata::agx
