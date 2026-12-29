#pragma once
// include/strata/agx/hc_bf16tc_wide.hpp - Single-weight-read T=9..64 BF16 Tensor Core wide HC contract.
//
// Dedicated minimal header included only by `fused_gr.cu`, `hc_bf16tc_wide_agx.cu`, and standalone
// parity tests (zero fanout into unrelated TUs, zero `env.hpp` edits).

namespace strata::kernels {
struct FusedGrArgs;
}  // namespace strata::kernels

namespace strata::agx::cuda {

/// Opt-in gate (`STRATA_HC_BF16TC_WIDE=1`, default false under One-Flag-Default-OFF).
bool hc_bf16tc_wide_enabled_agx() noexcept;

/// Hook entry called from `fused_gr.cu:fused_gr_read_multi` for `n_tok in [9, 64]` under `STRATA_HC_BF16TC=1`.
bool try_hc_bf16tc_wide_agx(const strata::kernels::FusedGrArgs* a, int n_tok, float* xn_scratch,
                            void* stream, bool* used_q8) noexcept;

/// Direct entry for standalone 0-ULP parity tests (bypasses `STRATA_HC_BF16TC_WIDE` gate, supports `n_tok in [1, 64]`).
bool hc_bf16tc_wide_direct_agx(const strata::kernels::FusedGrArgs* a, int n_tok, float* xn_scratch,
                               void* stream, bool* used_q8) noexcept;

/// Occupancy diagnostic query (`cudaOccupancyMaxActiveBlocksPerMultiprocessor`) for unit tests.
bool hc_bf16tc_wide_query_occupancy_agx(int* down_blocks_no_apply, int* down_blocks_apply,
                                        int* up_blocks_no_apply, int* up_blocks_apply) noexcept;

}  // namespace strata::agx::cuda
