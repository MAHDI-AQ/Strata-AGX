// include/strata/prefill/gemm_boot_budget.hpp - Boot-order-invariant W8/W16 prefill cache VRAM accounting (CUDA q4_lite).
//
// Keeps dense FP8 (w8_) and Zone-2 FP16 (w16_) cache decisions invariant to whether a T>=256 (PF-9 w8i_/cuBLASLt)
// or T<256 (Suite A) prompt arrives first after server boot, while preserving a hard live physical VRAM floor
// (800 MiB) on every cudaMalloc so larger Phase-3 models (e.g. Q3_K) can never OOM lazy workspaces.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace strata::prefill {

/// NVIDIA CUDA VMM allocation slab granularity (2 MiB) observed by cudaMemGetInfo for >= 2 MiB cudaMallocs
/// and for the small-allocation pool slab holding per-weight scale vectors.
static constexpr int64_t kGemmBootCudaSlabGranularity = 2ll << 20;

/// Baseline T<256 fp8() activation buffer allocation (4 MiB + 64 KiB guard -> 6 MiB physical slab) allocated
/// on the first cached w8_ execution.
static constexpr int64_t kGemmBootX8BaselineAllocBytes = (4ll << 20) + (64ll << 10);

/// Hard live physical free-VRAM floor enforced on every physical w8_/w16_ cudaMalloc (matches gemm.cu kW8IReserve).
static constexpr int64_t kGemmBootMinLiveFloorBytes = 800ll << 20;

/// Round a positive allocation size up to the 2 MiB CUDA allocator slab boundary.
inline int64_t align_up_cuda_slab(int64_t bytes) noexcept {
    if (bytes <= 0) return 0;
    const int64_t gran = kGemmBootCudaSlabGranularity;
    return ((bytes + gran - 1) / gran) * gran;
}

/// Physical VRAM slab consumed by one cached w8_ data buffer (alloc_bytes = N*K + 64 KiB guard).
inline int64_t gemm_w8_entry_phys_bytes(int64_t alloc_bytes) noexcept {
    return align_up_cuda_slab(alloc_bytes);
}

/// Physical VRAM slab consumed by one cached w16_ buffer (w16_bytes = N*K*2).
inline int64_t gemm_w16_entry_phys_bytes(int64_t w16_bytes) noexcept {
    return align_up_cuda_slab(w16_bytes);
}

/// Fixed physical VRAM overhead introduced once the first w8_ weight is cached and executed by fp8():
///   1) small-allocation slab(s) for per-weight d_scale_w (and d_inv_scale_tok_), rounded up to 2 MiB,
///   2) baseline T<256 x8_ activation buffer slab (4 MiB + 64 KiB -> 6 MiB).
/// Zero when no w8_ weight has been cached yet.
inline int64_t gemm_w8_overhead_phys_bytes(bool has_w8_entries, int64_t w8_scale_alloc_bytes) noexcept {
    if (!has_w8_entries) return 0;
    const int64_t scale_slab = align_up_cuda_slab(std::max<int64_t>(1, w8_scale_alloc_bytes));
    const int64_t x8_slab = align_up_cuda_slab(kGemmBootX8BaselineAllocBytes);
    return scale_slab + x8_slab;
}

/// Boot-invariant virtual effective free VRAM seen by W8/W16 admission & band checks.
///
/// Physics / Zero Double-Subtraction Proof:
///   fb_boot_eff = fb_ready + prewarm_credit is snapshotted ONCE pre-cache when w8_ == w16_ == w8i_ == 0.
///   Unlike live cudaMemGetInfo(&fb) — which shrinks on every w8_/w16_ cudaMalloc AND on T>=256 w8i_/d_x_i8_/
///   y_tmp_/cuBLASLt/KV allocations — fb_boot_eff is constant. Subtracting ONLY the physical slab footprint of
///   w8_ + w8_overhead + w16_ reproduces the exact monotonic decay of live fb_eff during a clean T<256-first boot
///   (0 B delta across all 4 GPUs) while remaining 100% immune to prior T>=256 w8i_/cuBLASLt allocations.
inline uint64_t compute_boot_invariant_fb_eff(uint64_t fb_boot_eff,
                                              int64_t w8_phys_used,
                                              int64_t w8_scale_alloc_bytes,
                                              bool has_w8_entries,
                                              int64_t w16_phys_used) noexcept {
    const int64_t w8_p = std::max<int64_t>(0, w8_phys_used);
    const int64_t w16_p = std::max<int64_t>(0, w16_phys_used);
    const int64_t ovh = gemm_w8_overhead_phys_bytes(has_w8_entries, w8_scale_alloc_bytes);
    const uint64_t used = static_cast<uint64_t>(w8_p) + static_cast<uint64_t>(ovh) + static_cast<uint64_t>(w16_p);
    return (fb_boot_eff > used) ? (fb_boot_eff - used) : 0ull;
}

/// Boot-invariant unlocked-band metric for Zone-1 vs Zone-2 classification (gemm.cu:4562).
/// Because fb_virt_eff already excludes w8i_used_ and cuBLASLt workspaces, only virtual Zone-2 w16_ skips
/// (w16_skipped_bytes_) are subtracted when PF-9 (w8i_t256_active) is enabled.
inline uint64_t compute_boot_invariant_fb_band(uint64_t fb_virt_eff,
                                               bool w8i_t256_active,
                                               int64_t w16_skipped_bytes) noexcept {
    if (!w8i_t256_active) return fb_virt_eff;
    const uint64_t skipped = static_cast<uint64_t>(std::max<int64_t>(0, w16_skipped_bytes));
    return (fb_virt_eff > skipped) ? (fb_virt_eff - skipped) : 0ull;
}

/// Hard live physical VRAM OOM guard checked against live cudaMemGetInfo(&fb) before every physical w8_/w16_
/// cudaMalloc. Ensures post-allocation physical free VRAM stays >= min_live_floor_bytes (default 800 MiB).
inline bool live_physical_floor_ok(size_t fb_live,
                                   int64_t logical_total_bytes,
                                   int64_t phys_entry_bytes,
                                   int64_t min_live_floor_bytes = kGemmBootMinLiveFloorBytes) noexcept {
    const uint64_t need = static_cast<uint64_t>(std::max<int64_t>({0ll, logical_total_bytes, phys_entry_bytes}));
    const uint64_t floor_b = static_cast<uint64_t>(std::max<int64_t>(0ll, min_live_floor_bytes));
    const uint64_t live = static_cast<uint64_t>(fb_live);
    return live >= floor_b && (live - floor_b) >= need;
}

/// Unconditional STRATA_QWEN4_W8_SAFE E4M3-skip policy applied across all GPUs and all free-VRAM bands:
///   mode 0 -> disabled (never skips E4M3)
///   mode 1|2 -> skip E4M3 (use exact FP16) whenever !safe_for_e4m3 (K >= N, Q6_K, or Q8_0)
///   mode 3 -> unconditionally skip E4M3 for all dense projections (exact FP16 across all GPUs/bands)
inline bool gemm_w8_safe_skip_e4m3(int w8_safe_mode, bool safe_for_e4m3) noexcept {
    return (w8_safe_mode == 3) || ((w8_safe_mode == 1 || w8_safe_mode == 2) && !safe_for_e4m3);
}

/// Unconditional STRATA_QWEN4_W8_SAFE small-T guard: mode 1 disables pad_small_t E4M3 on cached weights.
inline bool gemm_w8_safe_no_small_t(int w8_safe_mode) noexcept {
    return w8_safe_mode == 1;
}

/// Shape guard for STRATA_QWEN4_PF_W8I8_T256: when STRATA_QWEN4_W8_SAFE > 0, restrict T>=256 INT8 TC
/// dense caching to RMSNorm-input N > K projections and keep un-normalized K >= N (attn_output / ssm_out)
/// on exact FP16 (matching STRATA_QWEN4_PF_W8I8=1's hybrid invariant).
inline bool gemm_w8i_t256_shape_safe(int w8_safe_mode, int64_t N, int64_t K) noexcept {
    return (w8_safe_mode == 0) || (N > K);
}

/// Opt-in (STRATA_QWEN4_PF_W8I8_KGRP=1, default 0): per-K_GRP=256 head-grouped INT8 IMMA.16832
/// eligibility for K >= N un-normalized projections (ssm_out, attn_output). Requires K >= 256 and
/// K divisible by 256 so each QSA head (hd=256) / pair of GDN heads (2*128=256) gets its own scale.
inline bool gemm_w8i_kgrp_eligible(bool kgrp_enabled, int64_t N, int64_t K) noexcept {
    return kgrp_enabled && (K >= N) && (K >= 256) && ((K & 255) == 0);
}

/// Opt-in (STRATA_QWEN4_PF_SHEXP_IMMA=1, default 0): allow small RMSNorm-input native Q8_0
/// projections (shared-expert gate/up 512x2048, fused 1024x2048) onto K_GRP=256 INT8 TC
/// without relaxing the K>=N guard on ssm_out/attn_output (2048x4096) or exposing un-normalized
/// SwiGLU ffn_down_shexp (2048x512) under W8_SAFE > 0.
inline bool gemm_w8i_shexp_q8_eligible(bool shexp_imma_enabled, int ggml_type, int64_t N, int64_t K) noexcept {
    return shexp_imma_enabled && (ggml_type == 8) && (N >= 512) && (K >= 2048) && (N <= 1024) && (K <= 2048);
}

/// True when a native Q8_0 shape is the un-normalized SwiGLU shared-expert down projection (2048x512).
inline bool gemm_w8i_shexp_down_shape(int ggml_type, int64_t N, int64_t K) noexcept {
    return (ggml_type == 8) && (N == 2048) && (K == 512);
}

/// Extended T>=256 INT8 TC shape guard preserving gemm_w8i_t256_shape_safe identically when both
/// STRATA_QWEN4_PF_W8I8_KGRP and STRATA_QWEN4_PF_SHEXP_IMMA are off. When STRATA_QWEN4_W8_SAFE > 0,
/// un-normalized SwiGLU ffn_down_shexp (2048x512 Q8_0) stays on exact FP16 even if MIN_MIB=1.
inline bool gemm_w8i_t256_shape_safe_ex(int w8_safe_mode, bool kgrp_enabled, bool shexp_imma_enabled,
                                        int ggml_type, int64_t N, int64_t K) noexcept {
    if (w8_safe_mode > 0 && gemm_w8i_shexp_down_shape(ggml_type, N, K)) return false;
    return gemm_w8i_t256_shape_safe(w8_safe_mode, N, K) ||
           gemm_w8i_kgrp_eligible(kgrp_enabled, N, K) ||
           gemm_w8i_shexp_q8_eligible(shexp_imma_enabled, ggml_type, N, K);
}

/// Effective minimum cached weight size for INT8 TC admission: when STRATA_QWEN4_PF_SHEXP_IMMA=1,
/// cap the threshold at 1 MiB for eligible native Q8_0 (type 8) shared-expert projections so 1 MiB
/// gate/up weights are admitted even when STRATA_PF_W8_MIN_WEIGHT_MIB=8, while keeping un-normalized
/// SwiGLU ffn_down_shexp (2048x512) protected under STRATA_QWEN4_W8_SAFE > 0.
inline int64_t gemm_w8i_effective_min_weight_bytes(int64_t base_min_bytes, bool shexp_imma_enabled,
                                                   int ggml_type, int w8_safe_mode = 0,
                                                   int64_t N = 512, int64_t K = 2048) noexcept {
    if (shexp_imma_enabled && ggml_type == 8) {
        if (w8_safe_mode > 0 && gemm_w8i_shexp_down_shape(ggml_type, N, K)) return base_min_bytes;
        if (gemm_w8i_shexp_q8_eligible(true, ggml_type, N, K) ||
            (w8_safe_mode == 0 && gemm_w8i_shexp_down_shape(ggml_type, N, K))) {
            return std::min<int64_t>(base_min_bytes, 1ll << 20);
        }
    }
    return base_min_bytes;
}

}  // namespace strata::prefill
