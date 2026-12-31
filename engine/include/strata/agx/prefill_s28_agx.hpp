#pragma once
// include/strata/agx/prefill_s28_agx.hpp - Standalone prefill-opt Prefill Overhaul CUDA & Host Sidecar API.
//
// Self-contained header keeping cuda_dispatch.hpp & env.hpp 100% untouched (zero decode/verify TU rebuilds):
//   - Part B: Fused per-row W8A8 -> BF16 IMMA GEMM (kills 25.38 GB/L R_32I round-trip on m.qkv/m.z),
//             z_bf16 variants of TILES4_FUSE_NORM (gdn_tc_agx & gdn_tc_fp16_cross_agx) and standalone out_norm.
//   - Part C: Boot-time pre-quantized K_GRP=256 HC (down/up/inject) + K_GRP=128 ssm_out/attn_output
//             table, 3-stage 128x128 48 KiB IMMA dispatch, and GDN Last-Tile-Wins -> K_GRP=128 i8 side-table.

#include <cstddef>
#include <cstdint>

namespace strata::core {
struct WeightTable;
}  // namespace strata::core

namespace strata::agx::cuda {

// =================================================================================================
// Part B: Fused Per-Row W8A8 -> BF16 GEMM & Z_BF16 GDN Output-Norm Dispatch
// =================================================================================================

/// Fused per-row symmetric INT8 IMMA.16832 GEMM writing coalesced STG.128 BF16 directly into
/// `y_bf16[T, N]` (0 inner rescales, 0 R_32I DRAM round-trip, 48 KiB 2-CTA/SM on sm_89, 36 KiB on sm_86).
bool try_gemm_w8a8_bf16_out_agx(const int8_t* x_i8, const float* x_sc,
                                const int8_t* w_i8, const float* w_sc,
                                uint16_t* y_bf16, int64_t T, int64_t N, int64_t K,
                                void* stream) noexcept;

/// Deadlock-free Last-Tile-Wins NTL in {2,4,8} (default 4) GDN Tensor Core scan with BF16 gate `z_bf16`.
bool try_gdn_tc_scan_8c_fused_norm_zbf16_agx(float* state, const float* h,
                                             const uint16_t* ti, const float* te, const void* sc_float4,
                                             const uint16_t* kq, const uint16_t* pi,
                                             float* y_l2_scratch, const uint16_t* z_bf16,
                                             const float* gamma, float eps,
                                             uint16_t* y16, int64_t ld16, bool out_bf16,
                                             int64_t t0, int nch, int64_t T, int np, void* stream,
                                             int ntl = 4) noexcept;

/// FP16-cross NTL in {2,4,8} (default 4) GDN Tensor Core scan with BF16 gate `z_bf16` (sm_89+ only).
bool try_gdn_tc_scan_8c_cross_fused_norm_zbf16_agx(float* state, const float* h,
                                                   const uint16_t* ti, const float* te, const void* sc_float4,
                                                   const uint16_t* kq, const uint16_t* pi,
                                                   float* y_l2_scratch, const uint16_t* z_bf16,
                                                   const float* gamma, float eps,
                                                   uint16_t* y16, int64_t ld16, bool out_bf16,
                                                   int64_t t0, int nch, int64_t T, int np, void* stream,
                                                   int ntl = 4) noexcept;

/// Standalone GDN output RMSNorm + sigmoid(z) supporting BF16 `z_bf16` (strictly FP32 math -> FP16/BF16 y16).
bool gdn_out_norm_zbf16_agx(const float* y_in, const uint16_t* z_bf16, const float* gamma,
                            float eps, uint16_t* y16, int64_t T, int hv, int head_dim,
                            int64_t ld16, bool out_bf16, void* stream) noexcept;

/// Race-free O(log N) in-place BF16 -> FP32 upcast on lower-half-packed buffer (0 extra VRAM,
/// fail-closed recovery if `gdn_conv_recurrence_fused` declines a BF16 `m.qkv`/`m.z` chunk).
void bf16_inplace_to_f32_agx(float* buf, int64_t count, void* stream) noexcept;

// =================================================================================================
// Part C: Boot-Time Pre-Quantized K_GRP=256 HC & K_GRP=128 ssm_out/attn_output
// =================================================================================================

struct PfHcK256Stats {
    size_t hc_entries = 0;
    size_t k128_entries = 0;
    size_t total_vram_bytes = 0;
    uint64_t hc_hits = 0;
    uint64_t k128_hits = 0;
};

/// Boot-time stage pre-quantizer (called once from `prefill_on_init_agx`, < 250 MiB/GPU cap,
/// configured free VRAM safety floor). Pre-quantizes `[lb, le)` `hc_{attn,ffn}_{down,up}` (K_GRP=256)
/// and `ssm_out`/`attn_output` (K_GRP=128) on `device`.
void pf_hc_k256_prequant_init_stage_agx(int device, int64_t lb, int64_t le,
                                        const strata::core::WeightTable& wt) noexcept;

/// Free all boot-time pre-quantized K_GRP=256 / K_GRP=128 entries (unit tests / teardown).
void pf_hc_k256_prequant_clear_agx() noexcept;

/// Query stats for boot-time pre-quantized tables on `dev` (`< 0` sums all devices).
PfHcK256Stats pf_hc_k256_prequant_stats_agx(int dev) noexcept;

/// Register a single synthetic/test HC (wd, wu) pair from BF16 weights on the current device
/// (also used by `agx_cuda_parity_test`).
bool pf_hc_k256_register_hc_pair_bf16_agx(const void* wd_key, const uint16_t* wd_bf16,
                                          const void* wu_key, const uint16_t* wu_bf16,
                                          int64_t D, int64_t LR, int64_t HC, void* stream) noexcept;

/// Register a single Q8_0 (hc_q8) HC (wd, wu) pair on the current device (kills `hc_bf16_view`!).
bool pf_hc_k256_register_hc_pair_q8_agx(const void* wd_key, const void* wd_q8,
                                        const void* wu_key, const void* wu_q8,
                                        int64_t D, int64_t LR, int64_t HC, void* stream) noexcept;

/// Register a single boot-time pre-quantized K_GRP=128 `ssm_out`/`attn_output` weight on `dev`.
bool pf_hc_k256_register_k128_out_agx(int dev, const void* w_blocks, int ggml_type,
                                      int64_t N, int64_t K, void* stream) noexcept;

/// eligibility-review eligibility gate for CUDA `STRATA_PF_GDN_QKVZ_BF16=1`: requires `fuse_qk`, `!tc_off`,
/// `!serial_conv`, `!serial_rec`, `!gdn_probe`, `!runtime_lora`, `T >= 256`, `ld_y == 0`, valid weights.
bool prefill_gdn_qkvz_bf16_eligible_agx(int64_t T, int64_t C, int64_t ZV, int64_t N,
                                        bool f16_io, bool kva_state_only, bool loop_on,
                                        int64_t ld_y, const void* wqkv_nat, const void* wg_nat) noexcept;

// =================================================================================================
// CUDA GDN In-Proj Fusion (`STRATA_PF_GDN_QKVZ_CAT2=1` & `STRATA_PF_GDN_AB_CAT2=1`, 0 extra VRAM)
// =================================================================================================

struct PfGdnCat2Stats {
    uint64_t qkvz_w8a8_f32_hits = 0;
    uint64_t qkvz_w8a8_bf16_hits = 0;
    uint64_t qkvz_kgrp32_hits = 0;
    uint64_t ab_cat2_hits = 0;
    uint64_t ab_cat2_strided_hits = 0;
    uint64_t ab_cat2_wcat_hits = 0;
};

PfGdnCat2Stats pf_gdn_cat2_stats_agx() noexcept;
void pf_gdn_cat2_reset_stats_agx() noexcept;
void pf_gdn_cat2_note_kgrp32_hit_agx() noexcept;

/// One-time-per-reason stderr diagnostic helpers (`[strata-agx] prefill: GDN {qkvz,ab}_cat2 active=0 reason=...`).
void pf_gdn_qkvz_cat2_note_bypass_agx(const char* reason) noexcept;
void pf_gdn_ab_cat2_note_bypass_agx(const char* reason) noexcept;
void pf_gdn_cat2_reset_diagnostics_agx() noexcept;
const char* pf_gdn_qkvz_cat2_last_bypass_reason_agx() noexcept;
const char* pf_gdn_ab_cat2_last_bypass_reason_agx() noexcept;

/// Eligibility & LoRA-safety gate for CUDA `STRATA_PF_GDN_QKVZ_CAT2=1`:
/// fails closed when disabled, `f16_io`, `kva_state_only`, `loop_on`, invalid geometry, or runtime LoRA delta active.
bool prefill_gdn_qkvz_cat2_eligible_agx(int64_t T, int64_t C, int64_t ZV, int64_t N,
                                        bool f16_io, bool kva_state_only, bool loop_on,
                                        const void* wqkv_nat, const void* wg_nat) noexcept;

/// Eligibility & LoRA-safety gate for CUDA `STRATA_PF_GDN_AB_CAT2=1`:
/// fails closed when disabled, `f16_io`, `has_mixed_bf_lo`, `loop_on`, `q8_scale`, or runtime LoRA delta active.
bool prefill_gdn_ab_cat2_eligible_agx(int64_t T, int64_t HV, int64_t N,
                                      bool f16_io, bool has_mixed_bf_lo, bool loop_on,
                                      const void* wa_data, const void* wb_data,
                                      bool wa_q8_scale, bool wb_q8_scale) noexcept;

/// Fused dual-output per-row symmetric INT8 IMMA.16832 GEMM (`0` extra VRAM, `0` spills, strict `0-ULP`
/// vs cuBLAS `CUBLAS_COMPUTE_32I` + `w8a8_rescale_i32_to_f32_kernel` for FP32, and vs `try_gemm_w8a8_bf16_out_agx`
/// for BF16). Eliminates both `R_32I` rescale round-trips (`-192 MiB`/layer at T=2048) and keeps `X_i8` hot in L2.
/// Uses SMEM-staged coalesced `float4 STG.128` epilogue when 16B-aligned (scalar fallback otherwise), gated at T>=128.
bool try_gemm_w8a8_cat2_agx(const int8_t* x_i8, const float* x_sc,
                            const int8_t* w1_i8, const float* w1_sc,
                            const int8_t* w2_i8, const float* w2_sc,
                            void* y1_out, void* y2_out,
                            int64_t T, int64_t N1, int64_t N2, int64_t K,
                            bool out_bf16, void* stream) noexcept;

// =================================================================================================
// Universal Fused-Epilogue 0-ULP Per-Row W8A8 IMMA.16832 (`STRATA_PF_W8A8_FUSED=1`) &
// QSA QKV-Cat3 (`STRATA_PF_QSA_QKV_CAT3=1` / `STRATA_PF_QSA_QKV_CAT3_KGRP32=1`, T>=128, 0 extra VRAM)
// =================================================================================================

struct PfFusedW8A8Stats {
    uint64_t w8a8_f32_fused_hits = 0;
    uint64_t qsa_cat3_w8a8_hits = 0;
    uint64_t qsa_cat3_kgrp32_hits = 0;
};

PfFusedW8A8Stats pf_fused_w8a8_stats_agx() noexcept;
void pf_fused_w8a8_reset_stats_agx() noexcept;
void pf_qsa_cat3_note_kgrp32_hit_agx() noexcept;

/// One-time-per-reason stderr diagnostics (`[strata-agx] prefill: {w8a8_fused,QSA qkv_cat3} active=0 reason=...`).
void pf_w8a8_fused_note_bypass_agx(const char* reason) noexcept;
void pf_qsa_qkv_cat3_note_bypass_agx(const char* reason) noexcept;
void pf_fused_w8a8_reset_diagnostics_agx() noexcept;
const char* pf_w8a8_fused_last_bypass_reason_agx() noexcept;
const char* pf_qsa_qkv_cat3_last_bypass_reason_agx() noexcept;

/// Eligibility & LoRA-safety gate for CUDA QSA QKV-Cat3 (`STRATA_PF_QSA_QKV_CAT3=1` or
/// `STRATA_PF_QSA_QKV_CAT3_KGRP32=1`): fails closed when disabled, `f16_io`, `kva_state_only`,
/// `skip_q` (`prune_all && l == 39`), `loop_on`, `kv_cat_done`, `T < 128`, invalid geometry, or runtime LoRA delta.
bool prefill_qsa_qkv_cat3_eligible_agx(int64_t T, int64_t kv_w, int64_t q_w, int64_t N,
                                       bool f16_io, bool kva_state_only, bool skip_q,
                                       bool loop_on, bool kv_cat_done,
                                       const void* wk_nat, const void* wv_nat, const void* wq_nat) noexcept;

/// Universal single-output fused-epilogue per-row W8A8 IMMA.16832 GEMM (`STRATA_PF_W8A8_FUSED=1`):
/// replaces `cublasGemmEx(CUBLAS_COMPUTE_32I) + w8a8_rescale_i32_to_f32_kernel` at strict `0-ULP` (`memcmp == 0`)
/// with SMEM-staged coalesced `float4 STG.128` epilogue (scalar fallback if unaligned), gated at `T >= 128`.
bool try_gemm_w8a8_f32_fused_agx(const int8_t* x_i8, const float* x_sc,
                                 const int8_t* w_i8, const float* w_sc,
                                 float* y_out, int64_t T, int64_t N, int64_t K,
                                 int64_t ldy, void* stream) noexcept;

/// Triple-output fused-epilogue per-row W8A8 IMMA.16832 GEMM (`STRATA_PF_QSA_QKV_CAT3=1`):
/// computes `Y1[T, N1]`, `Y2[T, N2]`, `Y3[T, N3]` (e.g. QSA `wk 512 + wv 512 + wq 8192 = 9216`) in one launch
/// at strict `0-ULP` (`memcmp == 0`) with SMEM-staged `float4 STG.128` epilogue, gated at `T >= 128`.
bool try_gemm_w8a8_cat3_agx(const int8_t* x_i8, const float* x_sc,
                            const int8_t* w1_i8, const float* w1_sc,
                            const int8_t* w2_i8, const float* w2_sc,
                            const int8_t* w3_i8, const float* w3_sc,
                            float* y1_out, float* y2_out, float* y3_out,
                            int64_t T, int64_t N1, int64_t N2, int64_t N3, int64_t K,
                            int64_t ldy1, int64_t ldy2, int64_t ldy3, void* stream) noexcept;

/// Callback invoked once per unseen `(T, N1, N2, K, ldy, ws_bytes)` shape during GPU 0-ULP verification
/// to execute the exact caller BASE path (`2x Gemm::bf16`) into `y_ref[T, ldy]`.
using PfGdnAbBaseRefFn = void (*)(void* ctx, const uint16_t* X, const uint16_t* W1,
                                  const uint16_t* W2, float* Y_ref);

/// Release per-Gemm cuBLASLt state created by `try_gemm_bf16_ab_cat2_lt_agx`.
void destroy_pf_gdn_ab_cat2_lt_state_agx(void*& state) noexcept;

/// Zero-extra-VRAM GPU-verified strict 0-ULP cuBLASLt fusion for `m.ab = [X @ W1^T, X @ W2^T]`:
/// prefers 0-copy strided-batch (`batchCount=2`, 1 launch), falls back to `W_cat` in existing `scratch_`
/// (`M=N1+N2`, `batchCount=1`), accepts ONLY algorithms proven `0` u32 diffs (`memcmp==0`) against
/// `run_base_ref` on the GPU, and fails closed (`false`) otherwise (guaranteed `KL == 0.0`).
bool try_gemm_bf16_ab_cat2_lt_agx(void*& lt_state,
                                  void* workspace, size_t ws_bytes,
                                  uint16_t* scratch, size_t scratch_bytes,
                                  void* stream,
                                  const uint16_t* x_bf16,
                                  const uint16_t* w1_bf16,
                                  const uint16_t* w2_bf16,
                                  float* y_ab,
                                  int64_t T, int64_t N1, int64_t N2, int64_t K,
                                  int64_t ldy,
                                  PfGdnAbBaseRefFn run_base_ref,
                                  void* base_ref_ctx) noexcept;

/// Returns true iff both `wd_key` and `wu_key` are pre-quantized on the current device.
bool pf_hc_k256_has_pair_agx(const void* wd_key, const void* wu_key) noexcept;

/// Lookup boot-time pre-quantized K_GRP=128 `(w_i8, sw)` for `ssm_out`/`attn_output` on `dev`.
bool pf_hc_k256_lookup_k128_out_agx(int dev, const void* w_blocks, int ggml_type,
                                    int64_t N, int64_t K,
                                    const int8_t*& w_i8_out, const float*& sw_out) noexcept;

/// Step 1 of fused K_GRP=256 HC half:
///   `pf_hc_write_norm_i8_k256` (opt `grs` + opt `wi` inject) + `pf_hc_down_silu_k256_imma` -> per-dev `lo_i8`/`lo_sc`.
bool try_pf_hc_k256_down_silu_agx(const float* R, float* grs, const float* w_norm,
                                  const void* wd_key, const void* wu_key,
                                  const uint16_t* wi_bf16, float* inj_out,
                                  int64_t T, int64_t N, int64_t HC, int64_t LR,
                                  float eps, bool compute_rs, void* stream) noexcept;

/// Step 2 of fused K_GRP=256 HC half:
///   consumes per-dev `lo_i8`/`lo_sc` + boot-cached stream-interleaved `wu_i8`/`wu_sc` -> `mixed_f32`/`mixed_bf`/`mixed_h`
///   with K=256 = 1 group (0 inner rescales, 0 `m.gated` DRAM, strictly FP32 `R`).
bool try_pf_hc_k256_upmix_agx(const void* wu_key, const float* R, const float* grs, const float* w_norm,
                              float* mixed_f32, uint16_t* mixed_bf, uint16_t* mixed_h,
                              int64_t T, int64_t N, int64_t HC, int64_t LR, void* stream) noexcept;

/// Combined convenience wrapper (Step 1 + Step 2) for unit tests.
bool try_pf_hc_k256_full_half_agx(const float* R, float* grs, const float* w_norm,
                                  const void* wd_key, const void* wu_key,
                                  const uint16_t* wi_bf16, float* inj_out,
                                  float* mixed_f32, uint16_t* mixed_bf, uint16_t* mixed_h,
                                  int64_t T, int64_t N, int64_t HC, int64_t LR,
                                  float eps, bool compute_rs, void* stream) noexcept;

/// prefill-v4 Stage 3: Single-pass fused `hc_write` (+ optional deferred MoE combine) -> exact FP32 `R` + `grs` +
/// L2-hot K_GRP=256 `xn_i8`/`xn_sc` stamped into `DevS28Table` (with optional `FUSE_INJ` when `wi_next` & `inj_alt` non-null).
bool try_pf_hc_k256_write_norm_i8_agx(float* R, const float* bo, const float* inj, int64_t inj_ld,
                                      const float* w_norm_next, const uint16_t* wi_next_bf16,
                                      float* inj_alt, float eps, float* grs,
                                      int64_t T, int64_t N, int64_t HC, void* stream) noexcept;

bool try_pf_hc_k256_combine_write_norm_i8_agx(float* R, const void* dm, bool dm_is_f16,
                                              const int32_t* slot_dev, const float* w,
                                              const float* shared, const float* sg,
                                              const float* inj, int64_t inj_ld,
                                              const float* w_norm_next, const uint16_t* wi_next_bf16,
                                              float* inj_alt, float eps, float* grs,
                                              int64_t T, int64_t N, int64_t HC, int64_t K,
                                              void* stream) noexcept;

/// Invalidate cached K_GRP=256 `xn_i8` writer-stamp on current device (required on `kva_subst` / `kva_moe_only`).
void pf_hc_k256_invalidate_xn_agx(void* stream = nullptr) noexcept;

/// Query whether a valid `xn_i8` writer-stamp currently matches `(R, w_norm, T, stream)` (for unit/parity tests).
bool pf_hc_k256_has_xn_stamp_agx(const float* R, const float* w_norm, int64_t T, void* stream) noexcept;

/// Direct K_GRP=128 pre-quantized-X + pre-quantized-W IMMA GEMM (supports 128x128 48 KiB 3-stage tile on sm_89).
bool gdn_kgrp128_imma_x_w_prequant_agx(const int8_t* x_i8, const float* sx,
                                       const int8_t* w_i8, const float* sw,
                                       float* y_f32, int64_t T, int64_t N, int64_t K,
                                       int64_t ldy, float beta, void* stream) noexcept;

/// Per-device K_GRP=128 pre-quantized GDN output side-table (producer: GDN Last-Tile-Wins norm epilogue,
/// consumer: `ssm_out` K_GRP=128 GEMM; kills `-11.3 GB` separate `per_kgrp128_quantize_i8` pass).
bool pf_gdn_kgrp128_alloc_x_slot_agx(int dev, const uint16_t* y16_key, int64_t T, int64_t K,
                                     void* stream, int8_t*& x_i8_out, float*& sx_out) noexcept;
void pf_gdn_kgrp128_commit_x_slot_agx(int dev, const uint16_t* y16_key, int64_t T, int64_t K,
                                      void* stream) noexcept;
bool pf_gdn_kgrp128_consume_x_slot_agx(int dev, const uint16_t* y16_key, int64_t T, int64_t K,
                                       void* stream, const int8_t*& x_i8_out, const float*& sx_out) noexcept;
void pf_gdn_kgrp128_invalidate_x_slot_agx(void* stream) noexcept;

}  // namespace strata::agx::cuda
