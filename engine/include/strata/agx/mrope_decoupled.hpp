#pragma once
// include/strata/agx/mrope_decoupled.hpp - Opt-in Decoupled Prefill/Decode M-RoPE (`STRATA_MROPE_DECOUPLED_PREFILL=1`).
//
// Eliminates global `d_mrope` contention + 8x `cudaDeviceSynchronize()` + 25.2 MiB H2D transitions
// between vision (`BGENI`) and text requests, unlocking `STRATA_PIPED_CONCURRENT=1` and
// `STRATA_PREFILL_YIELD_TOKENS` for 1440p vision prefill alongside 24 active decoding slots:
//   - Decode CUDA Graphs (`Verifier` and `MtpDrafter`) ALWAYS see `mrope_table() == nullptr`
//     (even if a new decode graph is captured concurrently while a vision prefill runs on a reader thread).
//   - Vision `Prefill` uses a dedicated per-device `d_mrope_pf` table activated strictly around vision
//     prefill passes (`ScopedPrefillMropeActive`) and masked out on decode threads (`ScopedDecodeMropeNull`).
//   - Post-prompt decode tokens (`c >= n`) satisfy `t = h = w = c + (p_end - n)` (`0-ULP` bit-exact!).
//     Each slot stores its scalar `mrope_delta = p_end - n` (0 for text slots) in host + pinned-mapped
//     device memory so Q/K/q_idx (`h_pos_`), QSA indexer k_idx (`4*b + *d_delta`), and `MtpDrafter`
//     draft steps ALL apply the exact M-RoPE offset with zero syncs and zero graph recapture!

#include <cstdint>
#include <vector>

namespace strata::agx {

inline constexpr int kMropeMaxSlots   = 64;
inline constexpr int kMropeMaxDevices = 64;
// Stride (in int32 elements) per mapped slot record:
//   [0] = scalar post-prompt delta (p_end - n)
//   [1] = boundary_cell (((n - 1) / idx_block) * idx_block when trailing QSA block overlaps <|image_pad|>, else -1)
//   [2] = boundary_t, [3] = boundary_h, [4] = boundary_w, [5..7] = 0 (32-byte aligned)
inline constexpr int kMropeSlotStride = 8;

/// Register dedicated prefill-only M-RoPE device table for `dev` (called at startup when
/// `STRATA_MROPE_DECOUPLED_PREFILL=1` instead of setting global `mrope_table_set`).
void mrope_decoupled_register_pf_table_agx(int dev, const int32_t* d_mrope_pf) noexcept;

/// Return registered per-device prefill M-RoPE device table (or nullptr if unregistered).
int32_t* mrope_decoupled_pf_table_for_dev_agx(int dev) noexcept;

/// Stream-ordered upload of `mrope_host[0..upload_cells)` into the current (or `dev`) device's
/// registered prefill M-RoPE table on `stream` (zero `cudaDeviceSynchronize()`, safe across
/// consecutive vision sub-chunks on the same prefill stream).
bool mrope_decoupled_upload_pf_on_stream_agx(int dev,
                                             const int32_t* mrope_host,
                                             int64_t upload_cells,
                                             void* stream) noexcept;

/// Called by `strata::kernels::mrope_table()` via a 1-line hook in `native_rope.cu`.
/// Fast-returns `global_raw` when `STRATA_MROPE_DECOUPLED_PREFILL=0` (default).
/// When enabled, returns `nullptr` on any decode-suppressed thread or outside vision prefill,
/// and returns `d_mrope_pf[dev]` ONLY for prefill threads while a vision prefill is active.
const int32_t* mrope_decoupled_active_table_agx(int dev, const int32_t* global_raw) noexcept;

/// True ONLY on non-decode-suppressed threads when `STRATA_MROPE_DECOUPLED_PREFILL=1`,
/// paged-KV global-table fallback is NOT forced, and a vision prefill scope is active.
bool mrope_decoupled_pf_is_active_agx() noexcept;

/// Force upstream global-table M-RoPE semantics (e.g., when paged KV `shared_kv != nullptr`
/// is active so `mrope_table()` returns `d_mrope_pf[dev]` everywhere and all deltas are 0).
void mrope_decoupled_set_force_global_agx(bool force) noexcept;
bool mrope_decoupled_force_global_agx() noexcept;

/// RAII scope guard held around vision `Prefill` runs (`geni == true`) so prefill threads
/// (including multi-GPU `std::async` stage threads) read `d_mrope_pf[dev]`.
struct ScopedPrefillMropeActive {
    bool active = false;
    explicit ScopedPrefillMropeActive(bool enable) noexcept;
    ~ScopedPrefillMropeActive() noexcept;
    ScopedPrefillMropeActive(const ScopedPrefillMropeActive&) = delete;
    ScopedPrefillMropeActive& operator=(const ScopedPrefillMropeActive&) = delete;
};

/// RAII thread-local scope guard held on the host decode thread (`pump()` / `batch_step()`)
/// so concurrent decode graph captures ALWAYS bake `mrope_table() == nullptr`.
struct ScopedDecodeMropeNull {
    bool active = false;
    ScopedDecodeMropeNull() noexcept;
    ~ScopedDecodeMropeNull() noexcept;
    ScopedDecodeMropeNull(const ScopedDecodeMropeNull&) = delete;
    ScopedDecodeMropeNull& operator=(const ScopedDecodeMropeNull&) = delete;
};

/// Compute exact scalar post-prompt M-RoPE delta (`p_end - n`) and verify boundary-block safety.
/// Returns `true` and sets `out_delta` when every post-prompt decode cell `c >= n` AND the
/// trailing QSA indexer block start `((n - 1) / idx_block) * idx_block` lie strictly past the last
/// `<|image_pad|>` token (0-ULP bit-exact for Q, K, q_idx, k_idx, and MTP).
/// Returns `false` (fail closed!) if `((n - 1) / idx_block) * idx_block <= last_img_cell` or if
/// `mrope_host` does not have `t == h == w` at post-image cells.
bool mrope_decoupled_compute_delta_agx(const std::vector<int64_t>& ids,
                                       int64_t image_pad_id,
                                       const std::vector<int32_t>& mrope_host,
                                       int64_t n,
                                       int64_t idx_block,
                                       int32_t& out_delta) noexcept;

/// Compute exact scalar post-prompt delta (`p_end - n`) for any valid vision prompt ending on
/// a text token (`t == h == w` at cell `n - 1`), even when the trailing QSA block overlaps an image.
bool mrope_decoupled_compute_post_prompt_delta_agx(const std::vector<int32_t>& mrope_host,
                                                   int64_t n,
                                                   int32_t& out_delta) noexcept;

/// Upload ONLY the needed `[0..upload_cells)` entries (`~43 KiB` for 1440p vs `3.15 MiB`) of
/// `mrope_host` into `d_mrope_pf` on `dev` WITHOUT invoking `cudaDeviceSynchronize()` across
/// concurrent decode streams (uses a dedicated per-device non-blocking H2D stream).
bool mrope_decoupled_upload_pf_agx(int dev,
                                   int32_t* d_mrope_pf,
                                   const int32_t* mrope_host,
                                   int64_t upload_cells) noexcept;

/// Register a batch slot's QSA `idx_pooled` pointer so `qsa_indexer_tc_zeroshadow_agx.cu` and
/// `native_qsa_indexer.cu` can resolve the constant mapped device pointer `&m_slot_deltas[dev][slot]`
/// at graph-capture time (0 host/device overhead on replay!).
void mrope_decoupled_register_pooled_slot_agx(const float* idx_pooled, int slot, int dev) noexcept;
void mrope_decoupled_unregister_pooled_agx(const float* idx_pooled) noexcept;

/// Return constant per-device local-VRAM pointer to the slot's 32-byte M-RoPE record, or `nullptr`
/// when `STRATA_MROPE_DECOUPLED_PREFILL=0` or `idx_pooled` is unregistered.
const int32_t* mrope_decoupled_pooled_delta_dev_ptr_agx(const float* idx_pooled) noexcept;

/// Zero-stack group helpers: per-device local-VRAM delta array (`[0..kMropeMaxSlots]`, `dev < 0`
/// resolves `cudaGetDevice` at capture/launch time) + packed slot ID (`0..63` batch, `64` solo, `0xFF` none).
const int32_t* mrope_decoupled_delta_base_dev_ptr_agx(int dev = -1) noexcept;
uint8_t        mrope_decoupled_pooled_slot_id_agx(const float* idx_pooled) noexcept;

/// Lock-free fast check for pure-text slot reuse: true iff `slot` has already registered non-null
/// `idx_pooled` buffers and has zero active vision delta/boundary override (`~1 ns`, 0 mutex locks).
bool mrope_decoupled_slot_is_fast_text_agx(int slot) noexcept;
void mrope_decoupled_mark_slot_registered_agx(int slot) noexcept;

/// Bind an `MtpDrafter` instance pointer to a batch slot (`slot >= 0`) or solo (`slot == -1`).
void mrope_decoupled_register_mtp_agx(const void* mtp_ptr, int slot) noexcept;
void mrope_decoupled_unregister_mtp_agx(const void* mtp_ptr) noexcept;

/// Set / query active scalar `mrope_delta` for batch slot `slot` (0 for text, `p_end - n` for vision)
/// and for solo first-token decode (`Verifier::stage_inputs`). Setting `delta == 0` clears any
/// stale boundary-block 3D override on that slot.
void    mrope_decoupled_set_slot_delta_agx(int slot, int32_t delta) noexcept;
int32_t mrope_decoupled_slot_delta_agx(int slot) noexcept;
void    mrope_decoupled_set_solo_delta_agx(int32_t delta) noexcept;
int32_t mrope_decoupled_solo_delta_agx() noexcept;
int32_t mrope_decoupled_mtp_delta_agx(const void* mtp_ptr) noexcept;

/// Set / query exact 3D `(t, h, w)` boundary-block override (`boundary_cell = ((n - 1) / idx_block) * idx_block`,
/// or `-1` when no boundary block overlaps `<|image_pad|>`) so decode CUDA graphs apply 0-ULP 3D M-RoPE
/// on the trailing boundary QSA block without recapturing graphs or touching global `mrope_table()`.
void mrope_decoupled_set_solo_boundary_agx(int32_t boundary_cell, int32_t bt, int32_t bh, int32_t bw) noexcept;
void mrope_decoupled_set_slot_boundary_agx(int slot, int32_t boundary_cell, int32_t bt, int32_t bh, int32_t bw) noexcept;
void mrope_decoupled_copy_solo_boundary_to_slot_agx(int slot) noexcept;
void mrope_decoupled_solo_boundary_agx(int32_t& boundary_cell, int32_t& bt, int32_t& bh, int32_t& bw) noexcept;
void mrope_decoupled_slot_boundary_agx(int slot, int32_t& boundary_cell, int32_t& bt, int32_t& bh, int32_t& bw) noexcept;

/// Reset state cleanly for unit tests (never calls CUDA teardown in static destructors).
void mrope_decoupled_reset_for_tests_agx() noexcept;

}  // namespace strata::agx
