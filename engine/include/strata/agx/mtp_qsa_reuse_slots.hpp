#pragma once
// include/strata/agx/mtp_qsa_reuse_slots.hpp - Multi-slot (T > 1) QSA sparse selection reuse contract.
//
// Dedicated minimal header included only by `piped_moe_trunc_agx.cu`, `mtp_merged_pass_agx.cpp`,
// and parity tests (zero fanout into unrelated TUs, zero `env.hpp` edits).

#include <cstdint>

namespace strata::agx::cuda {

/// Multi-slot (T = n_slots) QSA sparse selection init (`d_qsa_sel_slots` has stride 4128 ints/slot).
/// Slot `q` reads `d_qsa_sel_slots + q * 4128` and `floor_cells ? floor_cells[q] : 0`, writes compacted
/// IDs into `ident_out + q * ids_stride`, persists its cache into `[q * 4128 + 2064 .. +cnt)` and
/// count at `q * 4128 + 4127`, and updates `steps[q * 4 + 3]`. Slots with sentinel `-1` or short
/// context take the exact dense fallback `[n_kv - dense_n .. n_kv - 1]`.
bool try_mtp_qsa_sparse_reuse_init_slots_agx(int32_t* steps,
                                             int n_slots,
                                             int32_t* d_qsa_sel_slots,
                                             int max_sparse,
                                             int local_win,
                                             int eff_win,
                                             int32_t* ident_out,
                                             int64_t ids_stride,
                                             const int32_t* floor_cells,
                                             void* stream) noexcept;

/// Multi-slot (T = n_slots) QSA sparse selection append for chained draft steps `d >= 1`.
/// Each slot `q` deduplicates `n_kv - 1` against its own cache slice `d_qsa_sel_slots + q * 4128`,
/// copies the updated IDs into `ident_out + q * ids_stride`, and updates `steps[q * 4 + 3]`.
bool try_mtp_qsa_sparse_reuse_append_slots_agx(int32_t* steps,
                                               int n_slots,
                                               int32_t* d_qsa_sel_slots,
                                               int eff_win,
                                               int32_t* ident_out,
                                               int64_t ids_stride,
                                               const int32_t* floor_cells,
                                               void* stream) noexcept;

}  // namespace strata::agx::cuda
