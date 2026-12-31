#pragma once
// include/strata/agx/cuda/moe_prefill_types.hpp - Internal dispatch structs between upstream
// prefill CUDA TUs (moe_fused_iq.cu, gemm.cu) and Strata-AGX prefill CUDA sidecar TUs.

#include "strata/kernels/native_mmvq.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::agx::cuda {

/// Direct native-blob MoE prefill dispatch descriptor passed from moe_fused_iq.cu's
/// 2-line STRATA_AGX_TRY_RETURN hook (supports both Batch [<=256] and WideBatch [<=512]).
struct AgxMoeNativeArgs {
    int e0 = 0;
    int e1 = 0;
    const uint8_t* const* blobs = nullptr;  // array of (e1 - e0) device expert blob pointers
    int gu_type = -1;                       // ggml type id
    int d_type = -1;                        // ggml type id
    size_t gu_row = 0;                      // bytes per gate/up row
    size_t d_row = 0;                       // bytes per down row
    size_t up_off = 0;                      // offset of up weights inside blob
    size_t down_off = 0;                    // offset of down weights inside blob
    int n_expert = 0;                       // total experts in layer
    int64_t n_rows = 0;                     // total routed rows (tokens * top_k)
    const int32_t* off = nullptr;           // [n_expert + 1] prefix sums of routed rows
    const void* xa = nullptr;               // [tokens, n_embd] canonical 80B/64-elem Q8_1 blocks
    const int32_t* src = nullptr;           // [n_rows] token index per routed row
    void* ha = nullptr;                     // [n_rows, n_ff] canonical 80B/64-elem Q8_1 scratch
    float* dm = nullptr;                    // [n_rows, n_embd] FP32 (or FP16 if dm16_want) output
    bool dm16_want = false;                 // caller accepts FP16 down output in dm
    bool* dm16_used = nullptr;              // set true when FP16 down output was emitted
    bool down_rot = false;                  // Hadamard FWHT-128 rotation active on down input
    void* stream = nullptr;                 // cudaStream_t
    const float* down_rot_signs = nullptr;  // optional [n_ff] device sign vector when down_rot=true
};

/// Returns true if AGX 2-CTA/SM INT8 TC MoE prefill covers `(gu_type, d_type)` on the current GPU
/// and is enabled by environment (`STRATA_PF_MOE_I8_2CTA=1`, `STRATA_PF_MOE_IQ_I8_2CTA=1`, or alias).
bool moe_prefill_i8_2cta_native_supported(int gu_type, int d_type) noexcept;

/// Launches AGX 2-CTA/SM INT8 TC MoE prefill for all 40/40 Q4_K_S (IQ4_XS/Q4_K/Q3_K/Q2_K/Q5_K/Q2_0)
/// and signed-IQ (IQ3_S/IQ3_XXS/IQ2_XXS/IQ2_XS/IQ2_S/IQ1_M) pairs on sm_86 and sm_89.
/// Returns true if handled, false to fall through to upstream.
bool try_moe_prefill_i8_2cta_native(const AgxMoeNativeArgs& args) noexcept;

/// Launches AGX Marlin pre-swizzled ragged MoE prefill (`BM=64` 4-CTA/SM for avg<=72 rows/exp,
/// `BM=128` 2-CTA/SM above; fused Gate+Up+SwiGLU -> canonical 80 B Q8_1 `ha[]` + Down FP32/DM16)
/// when `args.blobs` resolve to sealed Marlin slots in `MarlinDeviceRegistry`.
bool try_moe_prefill_marlin_native_agx(const AgxMoeNativeArgs& args, bool force_enable = false) noexcept;

/// Returns true if AGX signed-IQ 2-CTA/SM INT8 TC MoE prefill (`STRATA_PF_MOE_IQ_I8_2CTA=1`) covers
/// `(gu_type, d_type)` on the current sm_86/sm_89 GPU (pure signed-IQ or mixed signed-IQ / K-scalar).
bool moe_prefill_iq_i8_2cta_native_supported(int gu_type, int d_type) noexcept;

/// Launches AGX signed-IQ 2-CTA/SM INT8 TC MoE prefill (IQ3_S, IQ3_XXS, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_M,
/// plus mixed signed-IQ / K-scalar / IQ4_XS pairs and FWHT-128 down_rot) on sm_86 and sm_89.
bool try_moe_prefill_iq_i8_2cta_native(const AgxMoeNativeArgs& args) noexcept;

/// Direct stage-level launch helpers shared across K-scalar/IQ4_XS and signed-IQ 2-CTA sidecar TUs
/// on canonical 80 B/64-elem Q8_1 activations (`xa` / `ha`), enabling zero-conversion mixed-format layers.
bool moe_prefill_kscalar_ready_agx() noexcept;
bool moe_prefill_iq_ready_agx() noexcept;
bool try_moe_prefill_kscalar_gu_stage_agx(const AgxMoeNativeArgs& args) noexcept;
bool try_moe_prefill_kscalar_down_stage_agx(const AgxMoeNativeArgs& args, bool use_dm16) noexcept;
bool try_moe_prefill_iq_gu_stage_agx(const AgxMoeNativeArgs& args, bool fp32_h_to_dm) noexcept;
bool try_moe_prefill_iq_down_stage_agx(const AgxMoeNativeArgs& args, bool use_dm16) noexcept;
bool try_moe_prefill_iq_rot_quant_h_agx(const AgxMoeNativeArgs& args) noexcept;

/// Launches AGX dual-arch INT8 TC MoE prefill with FP16 down output (opt-in `STRATA_PF_MOE_FP16_OUT=1`,
/// 1-release legacy alias `STRATA_PF_E4M3_DM16=1`). Returns true if handled, false to fall through.
bool try_moe_prefill_fp16_out_native(const AgxMoeNativeArgs& args) noexcept;
bool try_moe_prefill_dm16_native(const AgxMoeNativeArgs& args) noexcept;

/// Direct dense prefill GEMM dispatch descriptor for grouped INT8 TC (W8I8_KGRP=32/128,
/// SHEXP_IMMA, HC_IMMA) on sm_86 and sm_89 (avoids coarse per-row W8A8 long-context needle drop).
struct AgxW8I8KgrpArgs {
    int ggml_type = -1;                     // GGML type of W_blocks (e.g. Q8_0=8)
    const uint16_t* x_f16 = nullptr;        // [T, ldx] FP16 activations
    const void* w_blocks = nullptr;         // Quantized weight blocks on device
    float* y_f32 = nullptr;                 // [T, ldy] FP32 output
    int64_t T = 0;
    int64_t N = 0;
    int64_t K = 0;
    int64_t ldx = 0;
    int64_t ldy = 0;
    float beta = 0.0f;
    void* scratch = nullptr;
    size_t scratch_bytes = 0;
    int dev = 0;
    void* stream = nullptr;                 // cudaStream_t
    const uint16_t* x_bf16 = nullptr;       // Optional BF16 activation pointer (GDN BF16OUT)
    uint64_t x_epoch = 0;                   // writer-stamp epoch from Gemm::invalidate_x_cache() (0 = never cache X)
};

/// Returns true if KL-clean grouped INT8 TC (K_GRP=32 native Q8_0 or K_GRP=128) handled the GEMM.
bool try_gemm_w8i8_kgrp_agx(const AgxW8I8KgrpArgs& args) noexcept;

/// Dual-output zero-extra-VRAM K_GRP=32 dense prefill GEMM descriptor (GDN attn_qkv + attn_gate).
/// Reuses existing `W8I8DevCache` entries keyed by `w8i8_kgrp_weight_epoch()` and `x_epoch` (0 extra VRAM, strict 0-ULP).
struct AgxW8I8KgrpCat2Args {
    int t1 = -1;
    const void* w1_blocks = nullptr;
    int t2 = -1;
    const void* w2_blocks = nullptr;
    const uint16_t* x_f16 = nullptr;
    float* y1_f32 = nullptr;
    float* y2_f32 = nullptr;
    int64_t T = 0;
    int64_t N1 = 0;
    int64_t N2 = 0;
    int64_t K = 0;
    void* scratch = nullptr;
    size_t scratch_bytes = 0;
    void* stream = nullptr;
    uint64_t x_epoch = 0;
};

/// Returns true if dual-output K_GRP=32 INT8 TC handled `(W1->Y1, W2->Y2)` in a single launch (`0-ULP`, `0` extra VRAM).
bool try_gemm_w8i8_kgrp32_cat2_agx(const AgxW8I8KgrpCat2Args& args) noexcept;

/// Triple-output zero-extra-VRAM K_GRP=32 dense prefill GEMM descriptor (QSA attn_k + attn_v + attn_q).
/// Explicitly handles mixed N1=512 + N2=512 + N3=8192 tiles at strict 0-ULP vs separate k64x64/k64x128 launches,
/// behind separate opt-in flag `STRATA_PF_QSA_QKV_CAT3_KGRP32=1`, gated at `T >= 128`.
struct AgxW8I8KgrpCat3Args {
    int t1 = -1;
    const void* w1_blocks = nullptr;
    int t2 = -1;
    const void* w2_blocks = nullptr;
    int t3 = -1;
    const void* w3_blocks = nullptr;
    const uint16_t* x_f16 = nullptr;
    float* y1_f32 = nullptr;
    float* y2_f32 = nullptr;
    float* y3_f32 = nullptr;
    int64_t T = 0;
    int64_t N1 = 0;
    int64_t N2 = 0;
    int64_t N3 = 0;
    int64_t K = 0;
    void* scratch = nullptr;
    size_t scratch_bytes = 0;
    void* stream = nullptr;
    uint64_t x_epoch = 0;
};

/// Returns true if triple-output K_GRP=32 INT8 TC handled `(W1->Y1, W2->Y2, W3->Y3)` in a single launch (`0-ULP`, `0` extra VRAM).
bool try_gemm_w8i8_kgrp32_cat3_agx(const AgxW8I8KgrpCat3Args& args) noexcept;

/// Notify persistent W8I8 K_GRP=32 dense weight cache that resident Q8_0 weights were swapped in-place
/// (e.g., LoRA exact-base vision bypass) so cached entries re-unpack cleanly on next access (zero cudaFree).
void gemm_w8i8_kgrp_cache_note_weight_mutation_agx() noexcept;

/// Free all persistent W8I8 K_GRP=32 dense weight cache allocations (intended for shutdown/unit tests).
void gemm_w8i8_kgrp_cache_clear_agx() noexcept;

/// Inspect persistent W8I8 K_GRP=32 cache stats on a device (entries, bytes used, hits, misses).
struct AgxW8I8KgrpCacheStats {
    size_t entries = 0;
    size_t bytes_used = 0;
    uint64_t weight_hits = 0;
    uint64_t weight_misses = 0;
    uint64_t x_hits = 0;
};
AgxW8I8KgrpCacheStats gemm_w8i8_kgrp_cache_stats_agx(int dev) noexcept;

/// Standalone helper for parity tests: direct Q8_0 W[N,K] x FP16 X[T,K] -> FP32 Y[T,N] via K_GRP=32
/// (zero weight requantization loss, sm_86 + sm_89 full-rate IMMA.16832).
bool gemm_q8_0_kgrp32_f16x_agx(const uint16_t* x_f16, const void* w_q8_0, float* y_f32,
                               int64_t T, int64_t N, int64_t K, float beta,
                               void* scratch, size_t scratch_bytes, void* stream) noexcept;

/// Standalone helper for parity tests: FP16 W[N,K] x FP16 X[T,K] -> FP32 Y[T,N] via K_GRP=128
/// (sm_86 + sm_89 full-rate IMMA.16832, 1 GDN head / half QSA head granularity).
bool gemm_f16_kgrp128_agx(const uint16_t* x_f16, const uint16_t* w_f16, float* y_f32,
                          int64_t T, int64_t N, int64_t K, float beta,
                          void* scratch, size_t scratch_bytes, void* stream) noexcept;

/// Standalone helper for parity tests: GDN ping-pong parity flip & QSA slot table scatter.
bool gdn_pingpong_commit_parity_agx(uint8_t* parity_bits, const int32_t* n_acc_dev,
                                    int n_layers, void* stream) noexcept;
bool qsa_slot_table_update_agx(int32_t* slot_table, const int32_t* logical_pos,
                               const int32_t* physical_slot, int count, void* stream) noexcept;

/// Inline builder helpers keeping upstream .cu hook seams <= 3 lines.
inline bool dispatch_moe_i8_2cta_hook(int e0, int e1, const uint8_t* const* blobs,
                                      int gu_type, int d_type, size_t gu_row, size_t d_row,
                                      size_t up_off, size_t down_off, int n_expert, int64_t n_rows,
                                      const int32_t* off, const void* xa, const int32_t* src,
                                      void* ha, float* dm, bool dm16_want, bool* dm16_used,
                                      bool down_rot, void* stream,
                                      const float* down_rot_signs = nullptr) noexcept {
    AgxMoeNativeArgs a{e0, e1, blobs, gu_type, d_type, gu_row, d_row, up_off, down_off,
                       n_expert, n_rows, off, xa, src, ha, dm, dm16_want, dm16_used, down_rot,
                       stream, down_rot_signs};
    return try_moe_prefill_i8_2cta_native(a) || try_moe_prefill_dm16_native(a);
}

inline bool dispatch_gemm_w8i8_kgrp_hook(int ggml_type, const uint16_t* x_f16, const void* w_blocks,
                                         float* y_f32, int64_t T, int64_t N, int64_t K,
                                         int64_t ldx, int64_t ldy, float beta,
                                         void* scratch, size_t scratch_bytes, void* stream,
                                         const uint16_t* x_bf16 = nullptr,
                                         uint64_t x_epoch = 0) noexcept {
    AgxW8I8KgrpArgs a{ggml_type, x_f16, w_blocks, y_f32, T, N, K, ldx, ldy, beta, scratch, scratch_bytes, 0, stream, x_bf16, x_epoch};
    return try_gemm_w8i8_kgrp_agx(a);
}

#ifdef STRATA_RTX30_CUDA
#define STRATA_AGX_GEMM_X_EPOCH(expr) (expr)
#else
#define STRATA_AGX_GEMM_X_EPOCH(expr) 0ull
#endif

}  // namespace strata::agx::cuda
