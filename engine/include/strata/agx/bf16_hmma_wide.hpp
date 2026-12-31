#pragma once
// include/strata/agx/bf16_hmma_wide.hpp - Single-Pass Exact 3-Term BF16 HMMA Wide GEMM Sidecar.
//
// Opt-in via `STRATA_BF16_HMMA_WIDE=1` (default 0 = upstream-identical).
// Replaces multi-pass scalar `bf16_gemv_fp32_mmvf_multi` for `n_tok >= 5` on sm_80+ GPUs
// (Ampere sm_86 & Ada sm_89) with a single-pass `cp.async.cg` + `HMMA.16816.F32.BF16` GEMM
// using exact 3-term FP32 activation decomposition (`x = x_hi + x_mid + x_lo`, full 24-bit FP32
// significand precision with zero extra weight reads):
//   - Bit-exact BF16 input on Stage-0 PLE (`x_mid == x_lo == 0`, 1.0x weight read with L2::128B)
//   - Full FP32 precision on QSA `wiq`/`wik` and MoE router (deterministic zero-atomic reduction)
//   - Zero ptxas local-memory register spills on sm_86 & sm_89, CUDA Graph capture-safe.

#include <cstdint>

namespace strata::agx::cuda {

/// Env-gated dispatch hook called from `strata::kernels::bf16_gemv_fp32_mmvf_multi`
/// when `STRATA_BF16_HMMA_WIDE=1`. Returns `true` if handled, `false` to fall back cleanly.
bool try_bf16_hmma_wide_agx(
    const float* x, int64_t ldx,
    const uint16_t* w,
    float* y, int64_t ldy,
    int64_t n_in, int64_t n_out, int n_tok,
    void* stream) noexcept;

/// Direct (non-env-gated) entry point for unit parity, sanitizer, and Cold-L2 A/B benchmarks.
/// `bn_override`: 0 = auto dispatch; 16 / 32 / 64 = force specific N-tile geometry for A/B sweeps.
bool bf16_hmma_wide_direct_agx(
    const float* x, int64_t ldx,
    const uint16_t* w,
    float* y, int64_t ldy,
    int64_t n_in, int64_t n_out, int n_tok,
    void* stream, int bn_override = 0) noexcept;

}  // namespace strata::agx::cuda
