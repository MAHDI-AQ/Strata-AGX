#pragma once
// include/strata/agx/core_hooks.hpp - Thin <=1-5 line upstream hook API declarations.
//
// Upstream C++ files (verify.cpp, prefill.cpp, native_head.cpp, native_dense.cpp,
// conversation_snapshot.cpp, shared_kv_pool.cpp, generate.cpp) include ONLY this header +
// hooks.hpp and invoke single-line STRATA_AGX_HOOK / STRATA_AGX_TRY_RETURN calls.

#include "strata/agx/hooks.hpp"

#ifdef STRATA_AGX_EXT

#include "strata/agx/env.hpp"
#include "strata/agx/env_prefill.hpp"
#include "strata/agx/badmit_piggyback_warm.hpp"
#include "strata/agx/burst_edit_agx.hpp"
#include "strata/agx/contig_snapshot_clone.hpp"
#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/dec_async_barrier.hpp"
#include "strata/agx/ext_state.hpp"
#include "strata/agx/gdn_cow_fork.hpp"
#include "strata/agx/gdn_decode_prep_fused.hpp"
#include "strata/agx/indirect_slot_map.hpp"
#include "strata/agx/lora_runtime.hpp"
#include "strata/agx/lora_static_merge_policy.hpp"
#include "strata/agx/marlin_runtime_agx.hpp"
#include "strata/agx/mrope_decoupled.hpp"
#include "strata/agx/park_per_device_ring.hpp"
#include "strata/agx/vision_serve_accel.hpp"
#include "strata/agx/ple_history_rewind.hpp"
#include "strata/agx/prefill_chunk_plan_agx.hpp"
#include "strata/agx/qsa_flashdec_worksteal.hpp"
#include "strata/agx/ratio_of_sums_gov.hpp"
#include "strata/agx/shm_grammar_mask.hpp"
#include "strata/agx/shm_token_ring.hpp"
#include "strata/agx/token_tree.hpp"
#include "strata/agx/tp4_head_p2p.hpp"
#include "strata/agx/vram_integrity_canary.hpp"
#include "strata/kernels/loop_adapter.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <future>
#include <map>
#include <string>
#include <vector>

namespace strata::core {
struct ConversationCheckpoint;
struct ConversationImageKey;
struct DeltaV2RestoreResult;
class MerklePrefixRing;
class SharedKvTier0Index;
class AsyncParkWorker;
struct ModelGeometry;
struct SessionState;
struct WeightTable;
struct WeightRef;
struct SharedKvArena;
struct SharedKvBinding;
struct QsaState;
class Verifier;
}  // namespace strata::core

namespace strata::kernels {
class PleTable;
struct GdnGroups;
struct QsaScoreGroups;
struct QsaAttnSlotPools;
struct QsaShapes;
struct RopeScaling;
struct SamplerParams;
}  // namespace strata::kernels

namespace strata::prefill {
class Prefill;
}  // namespace strata::prefill

namespace strata::agx {

// =================================================================================================
// 1. Symmetric Stage Split Verification & FP32 KL Boundary Checksums
// =================================================================================================

struct StageSplitBoundary {
    int stage_idx = 0;
    int device = 0;
    int64_t lb = 0;
    int64_t le = 0;
    bool valid = false;
};

/// Validate symmetric stage split boundaries (e.g. 10,20,30 on 4x4090 or 20/20 on 2x3090).
/// Guarantees contiguous coverage `[0, n_layers)` with zero holes, zero overlaps, and zero `le <= lb`.
bool validate_stage_boundaries(int64_t n_layers, const std::vector<int>& split_at,
                               const std::vector<int>& stage_devices,
                               std::vector<StageSplitBoundary>& out, std::string& err);

/// Compute deterministic FP64-accumulated boundary checksum (sum, sum_sq, l_inf, fnv64 quantized)
/// over a stage boundary hidden-state buffer (`[n_rows, dim]` FP32) for cross-split parity audits.
struct BoundaryFp32Checksum {
    double sum = 0.0;
    double sum_sq = 0.0;
    double max_abs = 0.0;
    uint64_t hash64 = 0;
    int64_t non_finite = 0;
};

BoundaryFp32Checksum compute_fp32_checksum_host(const float* data, size_t n) noexcept;

/// Compute exact FP32 KL divergence `sum_i p_ref(i) * log(p_ref(i) / p_test(i))` on full logits.
struct LogitKlMetrics {
    double kl_div = 0.0;
    double max_abs_diff = 0.0;
    double cosine_sim = 1.0;
    int32_t top1_ref = -1;
    int32_t top1_test = -1;
    bool top1_match = false;
    bool finite = false;
};

LogitKlMetrics compute_logit_kl_fp32(const float* ref_logits, const float* test_logits, size_t vocab) noexcept;

// =================================================================================================
// 2. Verifier Sidecar Hooks (src/agx/core/verify_agx.cpp)
// =================================================================================================

void verifier_on_init_agx(ExtPtr<VerifierExt>& ext, int device, int64_t lb, int64_t le,
                          const strata::core::WeightTable& wt, std::string& err);
void verifier_on_destroy_agx(ExtPtr<VerifierExt>& ext) noexcept;

/// Opt-in Ampere sm_86 <= 3.5 MiB persisting L2 window over Verifier's hot activation/Q8_1 span (`[R_, xil_+bytes)`).
/// No-op returning false when `STRATA_SM86_L2_PERSIST_MIB == 0` or unsupported on WDDM.
bool verifier_sm86_l2_begin_window_agx(ExtPtr<VerifierExt>& ext, const void* base_ptr,
                                       size_t hot_bytes, void* stream) noexcept;
void verifier_sm86_l2_end_window_agx(ExtPtr<VerifierExt>& ext, void* stream) noexcept;

struct VerifierSm86L2Guard {
    ExtPtr<VerifierExt>& ext_;
    void* stream_ = nullptr;
    bool active_ = false;
    VerifierSm86L2Guard(ExtPtr<VerifierExt>& ext, const void* base_ptr, size_t hot_bytes, void* stream) noexcept
        : ext_(ext), stream_(stream),
          active_(verifier_sm86_l2_begin_window_agx(ext_, base_ptr, hot_bytes, stream_)) {}
    VerifierSm86L2Guard(ExtPtr<VerifierExt>& ext, const void* r_ptr, const void* xil_ptr,
                        size_t xil_bytes, void* stream) noexcept
        : ext_(ext), stream_(stream) {
        if (r_ptr != nullptr && xil_ptr != nullptr &&
            reinterpret_cast<uintptr_t>(xil_ptr) > reinterpret_cast<uintptr_t>(r_ptr)) {
            const size_t hot_bytes =
                static_cast<size_t>(reinterpret_cast<const uint8_t*>(xil_ptr) -
                                    reinterpret_cast<const uint8_t*>(r_ptr)) +
                xil_bytes;
            active_ = verifier_sm86_l2_begin_window_agx(ext_, r_ptr, hot_bytes, stream_);
        }
    }
    ~VerifierSm86L2Guard() noexcept {
        if (active_) verifier_sm86_l2_end_window_agx(ext_, stream_);
    }
    VerifierSm86L2Guard(const VerifierSm86L2Guard&) = delete;
    VerifierSm86L2Guard& operator=(const VerifierSm86L2Guard&) = delete;
};

/// True when opt-in STRATA_PLE_EARLY_STAGE=1 is active with a live PLE VRAM/compact cache:
/// omits wait_flag_ge(m_flag_, 1) from Stage-0 captured graphs and stages ple_ids + *h_flag_=1 pre-launch.
bool verifier_ple_early_stage_agx(const ExtPtr<VerifierExt>& ext) noexcept;

/// Stage PLE row IDs into mapped host-pinned staging when Distributed Per-GPU BF16 PLE VRAM cache is active.
/// Returns true when staged (caller skips CPU host-RAM gather); false falls back to upstream host gather.
bool verifier_stage_ple_ids_agx(const ExtPtr<VerifierExt>& ext, const uint32_t* ple_rows,
                                int64_t n_total_rows) noexcept;

/// Attempt distributed per-GPU BF16 PLE VRAM+UVA gather inside Verifier graph recording (d_row_ids==nullptr uses staged mapped IDs).
bool verifier_try_ple_vram_gather_agx(const ExtPtr<VerifierExt>& ext, const uint32_t* d_row_ids,
                                      int64_t n_total_rows, float* d_ple_out, void* stream) noexcept;

/// Install promoted PLE rows between batches (strictly outside CUDA graph capture).
void verifier_maybe_install_ple_agx(ExtPtr<VerifierExt>& ext, void* stream) noexcept;

/// 0-ULP 24-CTA sm_89+ PLE postops & sm_80+ 1-row rewind capture (`STRATA_PLE_POSTOPS_FAST=1`, `STRATA_PLE_HISTORY_REWIND=1`).
bool verifier_try_ple_postops_slot_batch_agx(const ExtPtr<VerifierExt>& ext, const float* projected_key,
                                             float* hidden, const float* value, float* const* histories,
                                             const float* norm_key, const float* norm_query,
                                             const float* norm_conv, const uint16_t* conv1d_f16,
                                             int T, float* snap_base, void* stream,
                                             int tb = 0, const int* brow_tb = nullptr,
                                             bool keep_rows = false, bool tree_rec = false) noexcept;
bool verifier_try_ple_postops_solo_agx(const ExtPtr<VerifierExt>& ext, const float* projected_key,
                                       float* hidden, const float* value, float* history,
                                       const float* norm_key, const float* norm_query,
                                       const float* norm_conv, const uint16_t* conv1d_f16,
                                       int T, float* snap_base, void* stream,
                                       int tb = 0, bool tree_rec = false) noexcept;

/// 0-ULP PLE history rewind helpers (`STRATA_PLE_HISTORY_REWIND=1`, default 0 = upstream-identical).
bool verifier_ensure_ple_prev_b_agx(ExtPtr<VerifierExt>& ext, size_t n_slots, void* stream = nullptr) noexcept;
int64_t verifier_ple_row_floats_agx(const ExtPtr<VerifierExt>& ext, int64_t full_hs) noexcept;
void verifier_ple_rewind_save_prev_row_agx(const ExtPtr<VerifierExt>& ext, bool batch_rec, bool tree_rec,
                                           bool keep_rows, const int* brow, int tb, int t,
                                           const float* hist, void* stream) noexcept;
bool verifier_try_ple_rewind_save_row_agx(const ExtPtr<VerifierExt>& ext, bool batch_rec, bool tree_rec,
                                          float* ple_hsnap, int t, const float* normalized,
                                          void* stream) noexcept;
bool verifier_try_ple_rewind_commit_solo_agx(const ExtPtr<VerifierExt>& ext, float* dst_hist,
                                             const float* hist_snap, int max_t,
                                             const int32_t* commit_buf, void* stream) noexcept;
bool verifier_try_ple_rewind_commit_batch_agx(const ExtPtr<VerifierExt>& ext,
                                              const std::vector<strata::core::SessionState*>& slots,
                                              const int* rows, int S, int hbase,
                                              const float* norm_base, const int32_t* commit_buf,
                                              int64_t CB, void* stream) noexcept;

/// Size deferred-commit arenas strictly to the stage's owned `[lb, le)` GDN/QSA layers and PLE ownership.
void verifier_dc_stage_counts_agx(const strata::core::ModelGeometry& g, int64_t lb, int64_t le,
                                  bool has_ple, int rows,
                                  uint64_t& nG_local, uint64_t& nQ_local, uint64_t& nH_floats) noexcept;
void verifier_dc_stage_counts_agx(ExtPtr<VerifierExt>& ext, const strata::core::ModelGeometry& g,
                                  int64_t lb, int64_t le, bool has_ple, int rows, size_t n_slots,
                                  uint64_t& nG_local, uint64_t& nQ_local, uint64_t& nH_floats) noexcept;

/// Compute stage-local arena sizing & index base offsets for Verifier's per-layer commit buffers
/// (`qkv_L_`, `h_L_`, `gate_L_`, `beta_L_`, `idx_raw_L_`, `tail_snap_`, `tail_snap_b_`).
/// Preserves global layout automatically when a looped adapter is loaded or on single-stage runs.
VerifierStageArenaPlan verifier_compute_stage_arena_agx(
    const strata::core::ModelGeometry& g, int64_t lb, int64_t le,
    uint64_t global_nG, uint64_t global_nQ, bool force_loop_loaded = false) noexcept;

/// Wide QSA batch-attention row cap helper for WT=32 (`T=17..32` when opt-in `STRATA_PIPED_MTP_WIDE=1`
/// or `STRATA_SPEC_ROW_BUDGET>0` or `STRATA_QSA_WORKSTEAL_T32=1` is enabled; upstream `verify.cpp` loops
/// `qsa_decode_attn_batch_rows` in `kAttnRowsMax=16` chunks while keeping `qsa_block_scores_window` +
/// `qsa_block_topk` single-pass).
int verifier_wide_attn_rows_limit_agx(int upstream_lim, int max_t) noexcept;

/// Single-launch fused QSA decode post-QKV hooks (`STRATA_QSA_FUSE_POST_QKV=1`, default 0 -> false).
bool verifier_try_qsa_fused_q_norm_rope_fwht_agx(const float* qfull, int src_stride, const float* w_norm,
                                                 float* qout, int n_rows, int head_dim, int n_rot, float eps,
                                                 const strata::kernels::RopeScaling& rs, const int32_t* pos,
                                                 bool kv_rot, void* stream) noexcept;
bool verifier_try_qsa_fused_kv_norm_rope_fwht_agx(float* kcur, float* vcur, const float* w_knorm,
                                                  int n_rows, int head_dim, int n_rot, float eps,
                                                  const strata::kernels::RopeScaling& rs, const int32_t* pos_k,
                                                  bool kv_rot, bool kv_hybrid, void* stream) noexcept;

/// Single-launch per-GPU heterogeneous stage commit mega-kernel (`STRATA_FUSE_COMMIT_MEGA=1`, default 0 -> false).
bool verifier_try_commit_mega_batch_agx(
    const strata::core::ModelGeometry& g,
    const strata::core::WeightTable& wt,
    const std::vector<strata::core::SessionState*>& slots,
    int64_t lb, int64_t le,
    const int* rows, int S, int hbase, int layer_rows, int max_t,
    bool has_ple, float eps,
    const strata::kernels::QsaShapes& s,
    const strata::kernels::RopeScaling& rope_sc,
    const float* qkv_L, const float* h_L, const float* gate_L,
    const float* beta_L, const float* idx_raw_L, const float* ple_hist_src,
    const float* tail_snap_b,
    int32_t* commit_dst, const int32_t* commit_src,
    void* stream, bool is_deferred = false, bool* out_ple_handled = nullptr) noexcept;

/// Skew-resistant FlashDecoding Split-KV work-stealing dispatch for unified B=12..24 x T=1..32 windows
/// (`STRATA_QSA_SPLITKV_WORKSTEAL=1`, default 0 -> immediate false / untouched upstream behavior).
bool verifier_try_qsa_worksteal_slots_agx(const float* q, const strata::kernels::QsaAttnSlotPools& pools,
                                          const int32_t* ids, const int32_t* steps, int64_t cap,
                                          const strata::kernels::QsaShapes& s, float* scratch, float* attn,
                                          int64_t n_q, void* stream) noexcept;

#ifdef STRATA_WITH_LOOP
#define STRATA_AGX_QSA_HAS_LORA(x) (x)
#else
#define STRATA_AGX_QSA_HAS_LORA(x) false
#endif

/// Opt-in vectorized 4xU16 Q4_0 worksteal + VC=4 V-prefetch + fused lse_merge gate/FWHT256/Q8_1 epilogue
/// (`STRATA_WS_Q4_VEC_EPILOGUE=1`, default 0 -> untouched baseline; zero env.hpp edits).
bool qsa_ws_q4_vec_epilogue_enabled_agx() noexcept;
void qsa_ws_q4_vec_epilogue_reset_for_tests_agx() noexcept;

/// Thread-local RAII hook entry points for `qsa_flashdec_worksteal_agx.cu:launch_worksteal_pipeline`
/// (armed inside `VerifierQsaGateEpilogueScope` when `STRATA_WS_Q4_VEC_EPILOGUE=1` and all LoRA/QIL guards pass).
cuda::QsaDecGateEpiloguePrev qsa_ws_gate_epilogue_push_agx(
    const float* attn_base, const float* q_full, void* xq, void* stream,
    int n_rows, int n_head, int head_dim, bool rot,
    bool write_fp32_attn = false, bool allow_partial_chunks = true) noexcept;
int qsa_ws_gate_epilogue_pop_agx(const cuda::QsaDecGateEpiloguePrev& prev) noexcept;

/// 1-bit bkey tag isolating long-context (`max_pos >= STRATA_QSA_SPLITKV_WORKSTEAL_MIN_CTX`)
/// worksteal batch graphs from short-context captures ('WSLG').
inline constexpr int kQsaWorkstealLongBkeyTag = 0x57534C47;

/// Computes the 1-bit `ws_long` graph-key state for a batch window `pos[0..S)`.
/// Always returns `false` when `ws_enabled == false` or `min_ctx <= 0` so zero extra
/// graphs are captured when min-context gating is off.
inline bool qsa_worksteal_window_is_long_agx(const int64_t* pos, int S,
                                             bool ws_enabled, int min_ctx) noexcept {
    if (!ws_enabled || min_ctx <= 0 || pos == nullptr || S <= 0) return false;
    int64_t max_pos = pos[0];
    for (int t = 1; t < S; ++t) {
        if (pos[t] > max_pos) max_pos = pos[t];
    }
    return max_pos >= static_cast<int64_t>(min_ctx);
}

inline bool qsa_worksteal_window_is_long_agx(const int64_t* pos, int S) noexcept {
    const auto& e = env();
    return qsa_worksteal_window_is_long_agx(pos, S, e.qsa_splitkv_worksteal, e.qsa_splitkv_worksteal_min_ctx);
}

/// Pure gate decision determining whether QSA Split-KV worksteal is armed for the current
/// `record_window()` QSA layer dispatch (`stream_opt_ok` vs resident `rows_ok`).
/// `ws_long` MUST come from the 1-bit graph-key-encoded state (never an unkeyed host `pos` read).
inline bool qsa_worksteal_path_armed_agx(bool batch_rec, bool indirect_active,
                                         bool stream_opt_ok, int resolve_groups,
                                         bool rows_ok, bool ws_enabled,
                                         bool streamed_only, int min_ctx,
                                         bool ws_long) noexcept {
    if (!batch_rec || indirect_active) return false;
    if (ws_enabled) {
        if (min_ctx > 0 && !ws_long) return false;
        if (stream_opt_ok) return !streamed_only || resolve_groups > 0;
        if (rows_ok) return !streamed_only;
        return false;
    }
    return stream_opt_ok || rows_ok;
}

inline bool qsa_worksteal_path_armed_agx(bool batch_rec, bool indirect_active,
                                         bool stream_opt_ok, int resolve_groups,
                                         bool rows_ok, bool ws_long) noexcept {
    const auto& e = env();
    return qsa_worksteal_path_armed_agx(batch_rec, indirect_active, stream_opt_ok, resolve_groups,
                                        rows_ok, e.qsa_splitkv_worksteal,
                                        e.qsa_splitkv_worksteal_streamed_only,
                                        e.qsa_splitkv_worksteal_min_ctx, ws_long);
}

/// Pure epilogue arming decision used by `VerifierQsaGateEpilogueScope`.
/// Returns `{arm_dec, arm_ws}`: when `ws_armed == false` (resident slots under streamed-only mode,
/// short-context windows under min-ctx gating, or solo/indirect paths), `arm_dec` stays enabled
/// so stock attention keeps the fused gate/FWHT256/Q8_1 epilogue.
inline std::pair<bool, bool> qsa_gate_epilogue_arm_decision_agx(
    bool dec_qsa_gate_epilogue, bool ws_enabled, bool ws_t32_enabled,
    bool ws_vec_ep, bool ws_armed, int n_rows) noexcept {
    const bool ws_master = ws_armed && ws_enabled;
    const bool ws_t32 = ws_armed && ws_t32_enabled && n_rows > 16;
    const bool arm_dec = dec_qsa_gate_epilogue && (!ws_master || ws_vec_ep);
    const bool arm_ws = ws_vec_ep && (ws_master || ws_t32);
    return {arm_dec, arm_ws};
}

/// Exception-safe RAII scope activating 0-ULP fused QSA decode merge + FWHT256(ROT) + gate + warp-32 Q8_1
/// inside `qsa_decode_attn.cu:launch_merge` (`STRATA_DEC_QSA_GATE_EPILOGUE=1`) and/or inside
/// `qsa_flashdec_worksteal_agx.cu:launch_worksteal_pipeline` (`STRATA_WS_Q4_VEC_EPILOGUE=1`).
/// Default 0 -> zero-cost no-op. Bypasses fused epilogue whenever LoRA or STRATA_QIL is active.
class VerifierQsaGateEpilogueScope {
public:
    VerifierQsaGateEpilogueScope(bool native_qsa_on, bool has_qsa_lora,
                                 const float* attn_base, const float* q_full, void* xq,
                                 int n_rows, int n_head, int head_dim, bool rot, void* stream,
                                 bool ws_armed = true) noexcept
        : ws_bypass_(!ws_armed) {
        if (!native_qsa_on || has_qsa_lora) return;
        if (LoraRuntime::instance().needs_runtime_delta()) return;
        static const bool explicit_qil = (std::getenv("STRATA_QIL") != nullptr);
        if (explicit_qil) return;
        static const bool split_attn_env = [] {
            const char* v = std::getenv("STRATA_QSA_SPLIT_ATTN");
            return v != nullptr && std::atoi(v) != 0;
        }();
        if (split_attn_env) return;
        if (attn_base == nullptr || q_full == nullptr || xq == nullptr ||
            n_rows <= 0 || n_head <= 0 || head_dim != 256) {
            return;
        }
        const bool ws_vec_ep = qsa_ws_q4_vec_epilogue_enabled_agx();
        const auto [arm_dec, arm_ws] = qsa_gate_epilogue_arm_decision_agx(
            env().dec_qsa_gate_epilogue, env().qsa_splitkv_worksteal, env().qsa_worksteal_t32,
            ws_vec_ep, ws_armed, n_rows);
        if (!arm_dec && !arm_ws) return;
        if (arm_dec) {
            prev_ = cuda::qsa_dec_gate_epilogue_push_agx(attn_base, q_full, xq, stream, n_rows, n_head, head_dim, rot);
            armed_ = true;
        }
        if (arm_ws) {
            prev_ws_ = qsa_ws_gate_epilogue_push_agx(attn_base, q_full, xq, stream, n_rows, n_head, head_dim, rot,
                                                     /*write_fp32_attn=*/false, /*allow_partial_chunks=*/arm_dec);
            armed_ws_ = true;
        }
        n_rows_ = n_rows;
    }

    bool finish() noexcept {
        if (!armed_ && !armed_ws_) return false;
        int consumed = 0;
        if (armed_) {
            armed_ = false;
            consumed += cuda::qsa_dec_gate_epilogue_pop_agx(prev_);
        }
        if (armed_ws_) {
            armed_ws_ = false;
            consumed += qsa_ws_gate_epilogue_pop_agx(prev_ws_);
        }
        return consumed == n_rows_;
    }

    ~VerifierQsaGateEpilogueScope() noexcept {
        if (armed_) {
            (void) cuda::qsa_dec_gate_epilogue_pop_agx(prev_);
            armed_ = false;
        }
        if (armed_ws_) {
            (void) qsa_ws_gate_epilogue_pop_agx(prev_ws_);
            armed_ws_ = false;
        }
    }

    VerifierQsaGateEpilogueScope(const VerifierQsaGateEpilogueScope&) = delete;
    VerifierQsaGateEpilogueScope& operator=(const VerifierQsaGateEpilogueScope&) = delete;

private:
    ScopedDisableQsaWorkstealIfAgx ws_bypass_;
    cuda::QsaDecGateEpiloguePrev prev_{};
    cuda::QsaDecGateEpiloguePrev prev_ws_{};
    int  n_rows_ = 0;
    bool armed_ = false;
    bool armed_ws_ = false;
};

template <typename SlotPoolsT, typename PoolFn, typename ShapesT>
inline bool verifier_try_qsa_worksteal_rows_agx(PoolFn&& get_pool, const float* qcur, const int32_t* sel,
                                                const int32_t* steps, int64_t cap, const ShapesT& s,
                                                float* scratch, int64_t scratch_floats, float* attn,
                                                int tb, int te, void* stream) noexcept {
    const bool ws_vec_ep = qsa_ws_q4_vec_epilogue_enabled_agx();
    if (!env().qsa_splitkv_worksteal &&
        !(env().qsa_worksteal_t32 && (te - tb) > 16 && (!env().dec_qsa_gate_epilogue || ws_vec_ep))) return false;
    const int n_rows = te - tb;
    if (n_rows <= 0 || n_rows > 64) return false;
    SlotPoolsT px{};
    for (int t = 0; t < n_rows; ++t) px.p[t] = get_pool(tb + t);
    const size_t q_stride = static_cast<size_t>(s.n_head) * static_cast<size_t>(s.head_dim);
    return verifier_try_qsa_worksteal_slots_agx(
        qcur + static_cast<size_t>(tb) * q_stride, px, sel + static_cast<size_t>(tb) * static_cast<size_t>(cap),
        steps + static_cast<size_t>(tb) * 4u, cap, s,
        scratch + static_cast<size_t>(tb) * static_cast<size_t>(scratch_floats),
        attn + static_cast<size_t>(tb) * q_stride, n_rows, stream);
}

/// Genuine Zero-DRAM Single-GPU & Split-Head BM=64 Top-64 + in-CTA per-row penalties & post-</think>
/// XGrammar-2 bitmask (`STRATA_SPLIT_HEAD_BM64_TOPK64=1`, `STRATA_SPLIT_HEAD_BM64_GRAMMAR_MASK=1`, default 0).
/// Wired via <=2-line hooks in `native_head.cpp` / `verify.cpp`; returns true when handled without writing FP32 logits.
int native_head_bm64_hstep_agx(int upstream_step, int T, int max_verify_t, int fused_gr_wide_t,
                               bool is_split, int max_split_t) noexcept;
bool native_head_prepare_single_bm64_agx(const void* head_key, int device, int ggml_type,
                                         const void* weights, int n_in, int n_out) noexcept;
bool native_head_try_single_bm64_agx(const void* head_key, int device, int ggml_type,
                                     const void* weights, int n_in, int n_out, int max_t,
                                     const void* xq, int h0, int HT,
                                     int32_t* m_out_row, uint32_t* m_nf_row, void* stream0) noexcept;
bool native_head_try_split_bm64_agx(const void* head_key, int device, int peer_device, int ggml_type,
                                    const void* weights, const void* peer_weights,
                                    int n_in, int n_out, int split_rows0, int split_rows1, int max_split_t,
                                    const void* xq, void* peer_xq, int h0, int HT,
                                    int32_t* m_out_row, uint32_t* m_nf_row, uint32_t* nf1, uint32_t* peer_nf,
                                    void* stream0, void* peer_stream, void* ev_in, void* ev_done) noexcept;
bool native_head_try_materialize_bm64_agx(const void* head_key, int device, int peer_device, int ggml_type,
                                          const void* weights, const void* peer_weights,
                                          int n_in, int n_out, int split_rows0, int split_rows1,
                                          void* peer_xq, float* peer_logits, float* head_logits_dev0, int T,
                                          void* stream0, void* peer_stream, void* ev_in, void* ev_done);
void native_head_on_unload_agx(const void* head_key) noexcept;

/// Per-window dynamic Flash16 <-> TopK64 mode selection & query helpers (evaluated BEFORE graph lookup/capture).
bool native_head_bm64_flash_step_active_agx(const void* head_key) noexcept;
bool native_head_bm64_flash_capable_agx(const void* head_key) noexcept;
bool native_head_bm64_flash_t_allowed_agx(const void* head_key, int T) noexcept;
void native_head_set_bm64_flash_step_agx(const void* head_key, bool on) noexcept;
void native_head_force_bm64_topk64_step_agx(const void* head_key) noexcept;
bool native_head_select_bm64_solo_flash_agx(const void* head_key, int T,
                                            const uint32_t* host_tmask, int64_t tmask_words, int tmask_rows,
                                            const strata::kernels::SamplerParams& sp,
                                            bool need_spec_proposal, int64_t pos0, bool head_sampling) noexcept;
bool native_head_select_bm64_batch_flash_agx(const void* head_key, const int* rows, int S,
                                             const std::vector<strata::kernels::SamplerParams>& slot_sp,
                                             const int64_t* pos_b) noexcept;

/// Stage per-row post-</think> grammar bitmasks & device penalty histories into fixed pre-allocated
/// device tables before CUDA Graph launch (zero recapture; active whenever `STRATA_SPLIT_HEAD_BM64_TOPK64=1`).
bool native_head_stage_bm64_mask_agx(const void* head_key, int T, int n_vocab,
                                     const uint32_t* host_tmask, int64_t tmask_words, int tmask_rows,
                                     const int32_t* d_hist, int hist_len,
                                     const strata::kernels::SamplerParams& sp,
                                     bool need_spec_proposal, void* stream0,
                                     int64_t pos0 = -1, bool head_sampling = true) noexcept;

/// Consume Zero-DRAM Top-64 outputs after stream sync: checks `all_masked` (deterministic failure
/// without NaN/garbage) and runs exact GPU `sampled_tail_warp` for sampled rows without `materialize_logits()`.
bool native_head_try_finish_bm64_mask_agx(const void* head_key, int T, int n_vocab, int64_t pos0,
                                          bool tmask_on, int tmask_rows,
                                          const strata::kernels::SamplerParams& sp,
                                          bool head_sampling, bool need_spec_proposal,
                                          int32_t* h_out, std::string& err, bool& fatal_err,
                                          int32_t* m_out = nullptr, void* stream0 = nullptr) noexcept;

/// Consume Zero-DRAM Top-64 outputs on pipelined solo windows (`pl_finish`) via GPU `sampled_tail_warp`.
bool native_head_try_finish_bm64_pl_agx(const void* head_key, int T, int n_vocab, int64_t pos0,
                                        const strata::kernels::SamplerParams& sp,
                                        int32_t* m_out, void* stream0) noexcept;

struct Bm64BatchSlotMaskView;

/// Stage heterogeneous multi-slot per-verify-row speculative penalties (`SGLang #52054`) and optional
/// per-slot post-</think> XGrammar-2 bitmasks (`B <= 64`, 128B-padded stride) before batch graph launch.
bool native_head_stage_bm64_batch_agx(const void* head_key, const int* rows, int S,
                                      const int32_t* tokens,
                                      const std::vector<std::vector<int32_t>>& slot_tails,
                                      const std::vector<strata::kernels::SamplerParams>& slot_sp,
                                      int n_vocab, void* stream0,
                                      const uint32_t* const* slot_tmasks = nullptr,
                                      int64_t slot_tmask_words = 0,
                                      const int64_t* pos_b = nullptr,
                                      const Bm64BatchSlotMaskView* slot_mask_views = nullptr) noexcept;

/// Finish multi-slot batched row sampling directly from Zero-DRAM Top-64 without `materialize_logits()`.
bool native_head_try_finish_bm64_batch_agx(const void* head_key, const int* rows, int S,
                                           const int64_t* pos_b,
                                           const std::vector<strata::kernels::SamplerParams>& slot_sp,
                                           int n_vocab, int32_t* h_out,
                                           int32_t* m_out = nullptr, void* stream0 = nullptr) noexcept;

#ifdef STRATA_WITH_LOOP
#define STRATA_AGX_CYC_FLAG (cyc)
#else
#define STRATA_AGX_CYC_FLAG (false)
#endif

/// Multi-GPU 2/3/4-way vocab-sharded LM-head hooks (`STRATA_SPLIT_HEAD_TP4=1`, default 0).
/// All shard storage and transport live in `split_head_tp_agx.cpp` keyed by `head_key`.
void native_head_register_tp_stages_agx(const void* head_key, const int* stage_devs, int n_stages) noexcept;
bool native_head_try_load_tp_agx(const void* head_key, int dev0, bool ask_host, int ggml_type,
                                 const void* raw_weights, uint64_t full_bytes, int64_t n_in, int64_t n_out,
                                 void*& weights_out, void*& scratch_out, void*& peer_weights_out,
                                 int& device_out, int& peer_device_out,
                                 int& split_rows0_out, int& split_rows1_out, int& max_split_t_out,
                                 uint64_t& bytes_out, int& n_in_out, int& n_out_out, int& type_out,
                                 std::string& err) noexcept;
int native_head_try_run_tp_agx(const void* head_key, const float* mixed, void* scratch,
                               float* logits, void* stream, std::string& err) noexcept;
int native_head_try_gather_rows_tp_agx(const void* head_key, const int32_t* vocab_host, int64_t n_rows,
                                       int dst_dev, uint8_t* dst, std::string& err) noexcept;

/// Raw-weight reader lock & single-GPU planar Q6_K fallback materialize (`STRATA_SPLIT_HEAD_PLANAR_Q6K=1`),
/// plus position-keyed exact Gumbel-Max speculative verify gate (`STRATA_SPLIT_HEAD_FLASH_SPEC_VERIFY=1`).
void native_head_register_raw_reader_agx(const void* head_key, const char* reader_name) noexcept;
bool native_head_has_raw_reader_agx(const void* head_key) noexcept;
bool native_head_try_single_planar_materialize_agx(const void* head_key, const float* head_mixed, void* xq,
                                                   float* head_logits, int T, int n_in, int n_out,
                                                   int max_t, void* stream0, bool sync) noexcept;
bool split_head_flash_spec_verify_bypass_agx(const void* head_key, const strata::kernels::SamplerParams& sp,
                                             bool measure, bool is_tree) noexcept;

/// In-graph stage-to-stage decode handoff:
///   - `STRATA_DEC_HANDOFF_BF16=1`: pow2-scaled FP16 (takes precedence over `STRATA_DEC_P2P_DIRECT`).
///   - `STRATA_DEC_P2P_DIRECT=1`: 0-ULP FP32 overlapped R_+inj2_ push + fused bo_ direct BAR1-P2P epilogue + coalesced unpack.
bool verifier_try_pack_handoff_agx(void* hout, int64_t hb_floats, int n_rows, int64_t N, int64_t HC,
                                   const float* R, const float* bo, const float* inj2, void* stream) noexcept;
bool verifier_try_pack_handoff_agx(const ExtPtr<VerifierExt>& ext, void* hout, int64_t hb_floats, int n_rows,
                                   int64_t N, int64_t HC, const float* R, const float* bo,
                                   const float* inj2, void* stream) noexcept;
bool verifier_try_unpack_handoff_agx(const void* hin, int64_t hb_floats, int n_rows, int64_t N, int64_t HC,
                                     float* R, float* bo, float* inj2, void* stream) noexcept;
bool verifier_try_unpack_handoff_agx(const ExtPtr<VerifierExt>& ext, const void* hin, int64_t hb_floats, int n_rows,
                                     int64_t N, int64_t HC, float* R, float* bo, float* inj2, void* stream) noexcept;
bool verifier_try_wait_unpack_handoff_agx(const ExtPtr<VerifierExt>& ext, const uint32_t* flag, uint32_t target_val,
                                          uint32_t* err_out, uint64_t timeout_ns, const void* hin, int64_t hb_floats,
                                          int n_rows, int64_t N, int64_t HC, float* R, float* bo, float* inj2,
                                          void* stream) noexcept;
bool verifier_try_publish_handoff_agx(void* hout, int64_t hb_floats, int n_rows, int64_t N, int64_t HC,
                                      const float* R, const float* bo, const float* inj2,
                                      uint32_t* counter, uint32_t* flag, const volatile uint32_t* drop,
                                      void* stream) noexcept;
bool verifier_try_publish_handoff_agx(const ExtPtr<VerifierExt>& ext, void* hout, int64_t hb_floats, int n_rows,
                                      int64_t N, int64_t HC, const float* R, const float* bo, const float* inj2,
                                      uint32_t* counter, uint32_t* flag, const volatile uint32_t* drop,
                                      void* stream) noexcept;
int verifier_try_repack_handoff_agx(float* hand, int64_t hb_floats, int S, const int* source,
                                    int64_t N, int64_t HC, float* scratch_R, void* stream) noexcept;

/// Side-stream overlapped `R_` + `inj2_` BAR1-P2P push after layer `le_-1` FFN `gr_read_group(1)`
/// (`STRATA_DEC_P2P_DIRECT=1`; yields when `STRATA_DEC_HANDOFF_BF16=1`, non-P2P hop, `cyc`, `tap_on`, `remote_opt`, or `cvec`).
void verifier_try_dec_p2p_push_r_inj_agx(const ExtPtr<VerifierExt>& ext, float* hout, int T_win,
                                         int tb, int n, int64_t N, int64_t HC, int grp,
                                         bool loop_on, bool tap_on, bool has_remote, bool has_cvec,
                                         const float* R_tb, const float* inj2_tb, void* cs) noexcept;

/// Per-hop BAR1-P2P selector gated by `STRATA_P2P_HOP_MASK` (bit 0: 0->1, bit 1: 1->2, bit 2: 2->3,
/// bit 3: GroupMtp 3<->0) with fail-closed strict-IOMMU protection.
bool partial_p2p_try_enable_hop_agx(int hop_bit, int dev_from, int dev_to,
                                    const char* context_tag, bool legacy_allow_when_unset) noexcept;

/// GraphCollapse canonical graph-key helper (`STRATA_GRAPH_KEY_COLLAPSE=1`) & LRU cap tuning (`STRATA_BATCH_GRAPH_CAP`).
int verifier_collapse_graph_t_agx(const ExtPtr<VerifierExt>& ext, int T, bool has_doorbell) noexcept;
size_t verifier_batch_graph_cap_agx(size_t upstream_limit) noexcept;
void verifier_collapse_bkey_agx(const ExtPtr<VerifierExt>& ext, std::vector<int>& key, int S,
                                bool has_handoff, bool deferred, bool ar_off,
                                bool flash_step = false) noexcept;
std::vector<int> verifier_save_bkey_agx(const std::vector<int>& dkey, int hbase, int S) noexcept;

/// Separate Flash16 solo/pipeline graph bank (`[2]` dimension alongside stock TopK64 solo arrays).
void* verifier_solo_flash_exec_get_agx(const ExtPtr<VerifierExt>& ext, bool is_tree, bool ar_off,
                                       int sel_long, int T) noexcept;
void verifier_solo_flash_exec_set_agx(ExtPtr<VerifierExt>& ext, bool is_tree, bool ar_off,
                                      int sel_long, int T, void* exec) noexcept;
bool* verifier_solo_flash_launched_ptr_agx(ExtPtr<VerifierExt>& ext, bool is_tree, bool ar_off,
                                           int sel_long, int T) noexcept;
size_t verifier_destroy_solo_flash_graphs_agx(ExtPtr<VerifierExt>& ext, bool include_trees,
                                              int only_sel = -1, int max_t = 0) noexcept;
void verifier_solo_flash_cyc_select_agx(ExtPtr<VerifierExt>& ext, int cur_visit, int next_visit,
                                        size_t n_visits) noexcept;
void verifier_solo_flash_loop_bypass_agx(ExtPtr<VerifierExt>& ext, bool bypass, bool cyclic,
                                         int cyc_loaded, size_t n_visits) noexcept;

/// Lazy deferred batch graph capture policy (`STRATA_GRAPH_LAZY_CAPTURE_HITS=N`, default 0, rec 12):
/// runs unseen partial-group deferred shapes eagerly on `cs_` until hit threshold `N` (`min(N,4)` for solo),
/// capturing full-group shapes immediately on Hit #1 while failing closed on ineligible configurations.
struct LazyCaptureDecision {
    bool     eligible = false;
    bool     run_eager = false;
    bool     promote_now = false;
    int      n_unique_slots = 0;
    int      full_gs = 0;
    int      threshold = 0;
    uint32_t seen_hits = 0;
};

int verifier_lazy_derive_full_gs_agx(size_t n_slots, int dc_rows, int max_t,
                                     int64_t n_layers, int64_t lb, int64_t le,
                                     int registered_stages = 0) noexcept;
int verifier_lazy_count_contiguous_slots_agx(const int* rows, int S, size_t n_slots) noexcept;
LazyCaptureDecision verifier_lazy_decide_agx(std::map<std::vector<int>, uint32_t>& shape_hits,
                                             const std::vector<int>& key, const int* rows, int S,
                                             size_t n_slots, int dc_rows, int max_t,
                                             int64_t n_layers, int64_t lb, int64_t le,
                                             bool staging_deferred, bool ar_on, bool prof_on,
                                             bool already_captured, int registered_stages = 0) noexcept;
bool verifier_lazy_should_run_eager_agx(ExtPtr<VerifierExt>& ext, const std::vector<int>& key,
                                        const int* rows, int S, size_t n_slots, int dc_rows, int max_t,
                                        int64_t n_layers, int64_t lb, int64_t le,
                                        bool staging_deferred, bool ar_on, bool prof_on,
                                        bool already_captured) noexcept;
bool verifier_lazy_consume_eager_agx(ExtPtr<VerifierExt>& ext) noexcept;
void verifier_lazy_mark_eager_dkey_agx(ExtPtr<VerifierExt>& ext, const std::vector<int>& dkey) noexcept;
bool verifier_lazy_consume_eager_dkey_agx(ExtPtr<VerifierExt>& ext, const std::vector<int>& dkey) noexcept;
bool verifier_skip_upload_sync_agx() noexcept;

/// Zero-copy 0-ULP deferred-commit direct-write context (`STRATA_DC_DIRECT_WRITE=1`, default 0).
struct VerifierDcDirectCtx {
    bool active = false;
    int64_t g0 = 0;
    int64_t q0 = 0;
    int64_t dc_rows = 0;
    int64_t row_base = 0;
    float* dc_qkv = nullptr;
    float* dc_h = nullptr;
    float* dc_gate = nullptr;
    float* dc_beta = nullptr;
    float* dc_idx = nullptr;
    float* dc_hist = nullptr;
};

VerifierDcDirectCtx verifier_make_dc_direct_ctx_agx(
    const strata::core::ModelGeometry& g, int64_t lb, int64_t le,
    bool batch_rec, bool staging_deferred, int dc_rows, int row_base, int T,
    float* dc_qkv, float* dc_h, float* dc_gate, float* dc_beta, float* dc_idx, float* dc_hist) noexcept;

inline float* verifier_dc_direct_hist_ptr_agx(const VerifierDcDirectCtx& ctx, bool has_ple,
                                              int64_t HS, float* fallback) noexcept {
    if (!ctx.active || !has_ple || ctx.dc_hist == nullptr) return fallback;
    return ctx.dc_hist + static_cast<size_t>(ctx.row_base) * static_cast<size_t>(HS);
}

inline float* verifier_dc_direct_hist_ptr_agx(const ExtPtr<VerifierExt>& ext, const VerifierDcDirectCtx& ctx,
                                              bool has_ple, bool tree_rec, int64_t HS, float* fallback) noexcept {
    if (!ctx.active || !has_ple || ctx.dc_hist == nullptr) return fallback;
    const int64_t row_floats = tree_rec ? HS : verifier_ple_row_floats_agx(ext, HS);
    return ctx.dc_hist + static_cast<size_t>(ctx.row_base) * static_cast<size_t>(row_floats);
}

inline void verifier_dc_direct_gdn_ptrs_agx(const VerifierDcDirectCtx& ctx, int64_t gi,
                                            int64_t C, int64_t HV,
                                            float*& qkv, float*& hb, float*& gate, float*& beta) noexcept {
    if (!ctx.active) return;
    const int64_t lg = gi - ctx.g0;
    if (lg < 0) return;
    const size_t row_off = static_cast<size_t>(lg * ctx.dc_rows + ctx.row_base);
    qkv  = ctx.dc_qkv  + row_off * static_cast<size_t>(C);
    hb   = ctx.dc_h    + row_off * static_cast<size_t>(C);
    gate = ctx.dc_gate + row_off * static_cast<size_t>(HV);
    beta = ctx.dc_beta + row_off * static_cast<size_t>(HV);
}

inline void verifier_dc_direct_qsa_ptr_agx(const VerifierDcDirectCtx& ctx, int64_t qi,
                                           int64_t ID, float*& idx_raw) noexcept {
    if (!ctx.active) return;
    const int64_t lq = qi - ctx.q0;
    if (lq < 0) return;
    const size_t row_off = static_cast<size_t>(lq * ctx.dc_rows + ctx.row_base);
    idx_raw = ctx.dc_idx + row_off * static_cast<size_t>(ID);
}

/// Per-projection PEFT LoRA runtime delta (fast-returns on default text turns; applies exact
/// `-default_scale * B_unit @ (A @ x)` on vision `lora_scale=0.0` turns).
void verifier_lora_delta_agx(int device, const float* d_x_fp32, float* d_y_fp32,
                             int64_t layer, strata::kernels::LoopTarget tgt,
                             int n_tokens, void* stream) noexcept;

/// Layer-2 VRAM integrity non-finite stage output scan (CUDA-Graph capturable; no-op when canary off).
void verifier_scan_stage_output_agx(const ExtPtr<VerifierExt>& ext, const float* d_r, int64_t n_r,
                                    const float* d_bo, int64_t n_bo, void* stream) noexcept;

/// Layer-2 VRAM integrity non-finite pinpointer hook invoked from Verifier::note_nonfinite when nf_row >= 0.
void verifier_note_nonfinite_agx(const ExtPtr<VerifierExt>& ext, int nf_row, int64_t nf_pos) noexcept;

/// Fused Decode Epilogue (`STRATA_DEC_FUSE_EPILOGUE_Q8=1`, default 0):
/// Fuses Top-8 routed + shared expert + HC residual update + next-layer RMSNorm -> Q8_1 (`36B Q81Block`).
#if defined(STRATA_MOE_PROVIDER) && STRATA_MOE_PROVIDER
#define STRATA_AGX_CLEAR_MOE_PLAN(x) ((x).plan = nullptr)
#else
#define STRATA_AGX_CLEAR_MOE_PLAN(x) ((void) 0)
#endif
#ifdef STRATA_Q4_OPT
#define STRATA_AGX_CLEAR_PLAN_FUSED(pf) ((pf) = false)
#else
#define STRATA_AGX_CLEAR_PLAN_FUSED(pf) ((void) 0)
#endif

/// In-Graph Adaptive Verify Truncation & Canonical Pad Masking
/// (`STRATA_VERIFY_MOE_TRUNC_TAU > 0` or `STRATA_GRAPH_KEY_COLLAPSE=2`, default 0).
void verifier_stage_moe_trunc_agx(const ExtPtr<VerifierExt>& ext, const int* rows, int S,
                                  const float* draft_probs, float tau_override = -1.0f,
                                  const int* slot_real_lens = nullptr) noexcept;
void verifier_disarm_moe_trunc_agx(const ExtPtr<VerifierExt>& ext) noexcept;
bool verifier_need_moe_trunc_agx(const ExtPtr<VerifierExt>& ext, bool batch_rec, int n_rows) noexcept;
const cuda::VerifyMoeTruncDesc* verifier_moe_trunc_desc_agx(const ExtPtr<VerifierExt>& ext,
                                                            bool batch_rec, int n_rows) noexcept;
bool verifier_try_moe_trunc_mask_agx(const ExtPtr<VerifierExt>& ext, int32_t* expert_ids_base,
                                     int tb, int n_rows, int k_experts, void* stream,
                                     bool batch_rec = true) noexcept;

/// Single-Warp Deferred GPU Multi-EOS Verdict Check (`STRATA_DEFERRED_GPU_EOS=1`, default 0).
void verifier_configure_deferred_eos_agx(ExtPtr<VerifierExt>& ext, const int64_t* eos_ids, int n_eos) noexcept;
void verifier_arm_deferred_eos_agx(const ExtPtr<VerifierExt>& ext) noexcept;
void verifier_record_deferred_eos_agx(const ExtPtr<VerifierExt>& ext, int32_t* d_out_toks,
                                      int n_rows, void* stream) noexcept;
void verifier_refresh_deferred_eos_agx(const ExtPtr<VerifierExt>& ext, const int32_t* h_out_toks,
                                       int n_rows) noexcept;
bool verifier_deferred_eos_fast_clear_agx(const ExtPtr<VerifierExt>& ext) noexcept;
void verifier_snapshot_deferred_eos_agx(const ExtPtr<VerifierExt>& ext) noexcept;
bool verifier_consume_deferred_eos_agx(const ExtPtr<VerifierExt>& ext, bool is_live_buf) noexcept;

/// Sparse QSA Indexer Selection Reuse across MTP draft steps 2..d (`STRATA_MTP_REUSE_QSA_INDEX=1`, default 0).
bool mtp_reuse_qsa_index_enabled_agx() noexcept;
void mtp_stage_qsa_reuse_agx(int32_t* d_qsa_sel, int32_t* h_qsa_floor, const int32_t* qsa_sel_row,
                             int qsa_sel_cap, int32_t floor_val, void* stream) noexcept;
bool mtp_try_qsa_sparse_reuse_agx(int32_t* d_qsa_sel, int32_t* m_qsa_floor, int32_t* step,
                                  int T, bool is_draft_step, int32_t* ident, int64_t cap,
                                  int eff_win, void* stream) noexcept;
void verifier_epilogue_reset_window_agx(const ExtPtr<VerifierExt>& ext, int T) noexcept;
bool verifier_epilogue_r_updated_agx(const ExtPtr<VerifierExt>& ext, int64_t layer, int grp) noexcept;
bool verifier_try_decode_epilogue_agx(
    const ExtPtr<VerifierExt>& ext, const strata::core::WeightTable& wt, const strata::core::ModelGeometry& g,
    int64_t l, int64_t le, int grp, int G, int tb, int n,
    bool ple_on, bool tap_on, bool loop_on, bool has_remote, bool has_cvec,
    bool fuse_head_gr, bool moe_ac_done, bool sg_gated, bool hits_in_combine,
    const float* parts_out, const float* hit_out, const int32_t* hit_dst, const int32_t* hit_count,
    const float* weights, const float* shared, const float* shared_gate,
    float* R_tb, const float* inj2_tb, float* rs_tb, float* xn_tb, float eps, void* stream,
    float* hout = nullptr, float* bo_tb = nullptr, int T_win = 0,
    uint32_t* hcount_d = nullptr, uint32_t* hflag_out_d = nullptr,
    const volatile uint32_t* hdrop_d = nullptr, bool cyc = false, bool combine_multi_ok = false) noexcept;
bool verifier_try_fused_hc_read_agx(
    const ExtPtr<VerifierExt>& ext, int64_t l, int grp, int half, bool apply, int tb, int n,
    int64_t N, int64_t HC, int64_t LR, float eps,
    float* R_tb, const float* bo_tb, const float* inj_prev_tb,
    const float* w_norm, const uint8_t* q8_down, const uint8_t* q8_up,
    const uint8_t* q8_inject, const uint16_t* bf16_inject,
    float* lo_tb, float* rs_tb, float* xn_tb, float* inj_out_tb, float* mixed_tb,
    uint8_t* q8_mixed_tb, void* stream) noexcept;
bool verifier_try_fused_head_hc_read_agx(
    const ExtPtr<VerifierExt>& ext, int64_t n_layers, int h0, int HT,
    int64_t N, int64_t HC, int64_t LR, float eps,
    float* R_base, const float* w_norm, const uint8_t* q8_down, const uint8_t* q8_up,
    float* lo_base, float* rs_base, float* xn_base, float* mixed_base, uint8_t* q8_mixed_base,
    const void* head_owner_key, void* stream) noexcept;

/// Fused QSA Sparse Indexer Tensor-Core scoring + In-Register Warp Bitonic Top-K (opt-in STRATA_QSA_INDEXER_TC).
bool verifier_try_qsa_indexer_tc_select_groups_agx(const strata::kernels::QsaScoreGroups& groups,
                                                   const float* q_idx, const int32_t* steps,
                                                   int64_t max_blocks, int64_t cap,
                                                   const strata::kernels::QsaShapes& s,
                                                   int32_t* ids, void* stream) noexcept;
bool verifier_try_qsa_indexer_tc_select_slots_agx(const float* const* pooled, const float* const* dead,
                                                  const float* q_idx, const int32_t* steps, int64_t nq,
                                                  int64_t max_blocks, int64_t cap,
                                                  const strata::kernels::QsaShapes& s,
                                                  int32_t* ids, void* stream) noexcept;
bool verifier_try_qsa_indexer_tc_select_single_agx(const float* pooled, const float* dead,
                                                   const float* q_idx, const int32_t* steps, int64_t nq,
                                                   int64_t max_blocks, int64_t cap,
                                                   const strata::kernels::QsaShapes& s,
                                                   int32_t* ids, void* stream) noexcept;
void qsa_indexer_tc_release_pooled_agx(const float* pooled) noexcept;
void qsa_indexer_tc_zero_pooled_agx(const float* pooled, void* stream) noexcept;
void qsa_indexer_tc_resync_pooled_agx(const float* pooled, int64_t row_begin, int64_t row_count,
                                      void* stream, bool sync_stream) noexcept;

/// Zero-Shadow Negative-VRAM In-Place QSA TC Indexer helpers (STRATA_QSA_INDEXER_TC_ZEROSHADOW=1|2, default 0).
int64_t qsa_indexer_tc_inplace_row_bytes_agx(int64_t pooled_rows, int64_t idx_dim, bool idx_vmm,
                                             bool shared_idx, bool e12_on, int64_t ring_cells) noexcept;
void    qsa_indexer_tc_register_inplace_agx(const float* pooled, int64_t pooled_rows, int device) noexcept;
size_t  qsa_indexer_tc_pooled_row_bytes_for_ptr_agx(const float* pooled, size_t default_row_bytes) noexcept;
int     qsa_indexer_tc_snapshot_tag_agx(const float* pooled) noexcept;
bool    qsa_indexer_tc_write_inplace_dead_row_agx(float* pooled, int64_t row, const float* dead_src,
                                                  bool src_is_host, void* stream, bool sync_stream) noexcept;

/// Verifier launch-reduction helpers (`STRATA_COMMIT_QSA_CHUNK16` & `STRATA_DEC_QSA_BATCH_APPEND`, default 0).
bool verifier_try_qsa_commit_chunk16_agx(
    const std::vector<strata::core::SessionState*>& slots, const int* rows, int S,
    int64_t qsa_index, int64_t nQ, int64_t MT, int64_t ID, int64_t TS, int64_t CB,
    const float* idx_raw_L, const float* tail_snap_b, const int32_t* commitb,
    const float* wikn_data, float eps, const strata::kernels::QsaShapes& s,
    const strata::kernels::RopeScaling& rope_scaling, void* stream,
    int64_t qi_local = -1) noexcept;

bool verifier_try_qsa_idx_snap_multi_agx(
    const std::vector<strata::core::SessionState*>& slots, const int* brow, int tb, int te,
    int64_t nQall, int64_t qi, int64_t TS, float* tail_snap_b, void* stream,
    int64_t qi_local = -1) noexcept;

bool verifier_try_kv_append_q4_batch_agx(
    const std::vector<strata::core::SessionState*>& slots, const int* brow, int tb, int te,
    int64_t qi, const int32_t* step, int step_stride, const float* kcur, const float* vcur,
    int cur_stride, const strata::kernels::QsaShapes& s, void* stream) noexcept;

bool verifier_try_gdn_step_norm_groups_q8_agx(
    const strata::kernels::GdnGroups& gg, int tb, const float* hb, int C,
    const float* gate, const float* beta, const float* z, const float* gamma,
    float eps, float* y, int HK, int HV, void* xq, void* stream) noexcept;

/// True when ReplaySSM (L=8/16/32) or GDN 16-bit sidecar state requires flush/reset on conversation copy/restore.
bool gdn_replay_ssm_or_state16_active_agx() noexcept;

/// True when opt-in STRATA_GDN_DELTALOG_SPLIT4=1 (strict FP32 Split-4 shared-key DeltaLog M=8) is active.
bool gdn_deltalog_split4_enabled_agx() noexcept;

/// Stream-capture-safe DeltaLog flush/reset on a private non-blocking stream (zero cudaDeviceSynchronize / legacy stream).
/// Returns 0 on success or cudaError_t cast to int on failure.
int session_prepare_deltalog_for_snapshot_agx(const strata::core::SessionState* from,
                                              const strata::core::SessionState* to,
                                              void* nonblocking_stream) noexcept;

/// Stream-ordered DeltaLog ring reset without allocation (no-op if no ring exists for `gdn_state_base`).
void session_reset_gdn_deltalog_noalloc_agx(float* gdn_state_base, void* stream) noexcept;

// =================================================================================================
// 3. Prefill Sidecar Hooks (src/agx/core/prefill_agx.cpp)
// =================================================================================================

void prefill_on_init_agx(ExtPtr<PrefillExt>& ext, int device, int64_t lb, int64_t le,
                         const strata::core::WeightTable& wt, int64_t chunk, std::string& err);
void prefill_on_destroy_agx(ExtPtr<PrefillExt>& ext) noexcept;

/// Enforce `STRATA_READ_WIN_MAX_T=0` guard on multi-stage `--layer-split` whenever `ver_max_t > S`.
int64_t prefill_guard_read_win_max_t_agx(int n_stages, int ver_max_t, int spec_s, int64_t requested) noexcept;

/// Resolve PP4 micro-chunk size when `STRATA_PP4_MICRO_CHUNK=1` and multi-stage split is active.
int64_t prefill_resolve_pp4_micro_chunk_agx(const ExtPtr<PrefillExt>& ext, int64_t n_tokens,
                                            int64_t default_chunk, int n_stages) noexcept;

/// Save one stage's running-state checkpoint through its dedicated `ckpt_d2h_stream` + `2 x 4 MiB`
/// portable pinned ping-pong ring (bit-exact to `conversation_checkpoint_save`, returns 1=saved, 0=fallback, -1=err).
int prefill_save_stage_ckpt_pinned_agx(ExtPtr<PrefillExt>& ext,
                                       strata::core::ConversationCheckpoint& dst,
                                       const strata::core::SessionState& ss,
                                       const strata::core::ModelGeometry& g,
                                       int64_t lb, int64_t le, int64_t done,
                                       std::string& err) noexcept;

/// Attempt 40/40-layer AGX INT8 Tensor Core MoE prefill (`sm_89` + `sm_86`) on a prompt layer.
bool prefill_try_moe_i8_2cta_agx(const ExtPtr<PrefillExt>& ext, int gate_up_type, int down_type,
                                 const void* x_bf16, const void* gate_up_blobs, const void* down_blobs,
                                 const int32_t* expert_ids, const int32_t* row_offsets,
                                 const int32_t* token_idx, const float* weights,
                                 void* out_fp32, void* scratch, size_t scratch_bytes,
                                 int n_tokens, int n_experts, int top_k,
                                 int n_embd, int n_ff, int cc, void* stream) noexcept;

/// Per-projection PEFT LoRA runtime delta during prompt prefill (fast-returns on default text turns).
void prefill_lora_delta_agx(int device, const float* d_x_fp32, float* d_y_fp32,
                            int64_t layer, strata::kernels::LoopTarget tgt,
                            int n_tokens, void* stream) noexcept;

/// Disjoint draft scratch accessors (`STRATA_DISJOINT_DRAFT_SCRATCH=1`).
bool prefill_ensure_disjoint_draft_scratch_agx(ExtPtr<PrefillExt>& ext, size_t bytes,
                                               void** out_ptr, std::string& err);

// =================================================================================================
// 4. NativeDense LoRA Q8_0 Boot Promotion Hook (src/agx/core/layer_agx.cpp)
// =================================================================================================

bool native_dense_will_lora_promote_q8_agx(const std::string& tensor_name, int ggml_type,
                                           int in_dim, int out_dim) noexcept;

bool native_dense_try_lora_promote_q8_agx(const std::string& tensor_name, int ggml_type,
                                          const void* src_host, int in_dim, int out_dim,
                                          int device, std::vector<uint8_t>& out_q8_0,
                                          int64_t& layer_out, strata::kernels::LoopTarget& tgt_out);

bool lora_q8_packed_vram_ok_agx(uint64_t need_bytes) noexcept;

// =================================================================================================
// 5. Distributed Per-GPU BF16 PLE Boot & Runtime Hooks (src/agx/core/native_head_ple_agx.cpp)
// =================================================================================================

bool ple_vram_boot_init_agx(const std::vector<int>& stage_devices, int primary_ple_dev,
                            const uint8_t* host_raw_table, uint64_t n_rows, uint32_t head_dim,
                            uint64_t bigram_end, int64_t prefill_chunk, bool is_bf16,
                            std::string& summary, std::string& err);
void ple_vram_shutdown_agx() noexcept;
bool ple_vram_active_agx() noexcept;

// =================================================================================================
// 6. Conversation Cache / NVMe Delta V2 / SharedKvPool Hooks
// =================================================================================================

bool conv_delta_v2_precheck_tbw_agx(bool is_base, uint64_t tokens, uint16_t hits,
                                    uint64_t est_bytes, uint64_t& backoff_ms_out,
                                    const char** reason_out,
                                    bool* reserved_as_hard_base_out = nullptr) noexcept;
void conv_delta_v2_commit_tbw_agx(uint64_t reserved_est, uint64_t actual_written, bool is_base,
                                  bool reserved_as_hard_base = false) noexcept;
void conv_delta_v2_release_tbw_agx(uint64_t reserved_est,
                                   bool reserved_as_hard_base = false) noexcept;

// Subsystem-4 3-tier persistence wiring (opt-in STRATA_NVME_PERSIST=1 + STRATA_NVME_DELTA_V2=1).
class SessionLeaseRegistry;
bool conv_nvme_persist_enabled_agx() noexcept;
bool conv_nvme_delta_v2_enabled_agx() noexcept;
strata::core::MerklePrefixRing& conv_merkle_ring_agx();
strata::core::SharedKvTier0Index& conv_tier0_index_agx();
strata::core::AsyncParkWorker& conv_park_worker_agx();
SessionLeaseRegistry& conv_session_leases_agx();
/// Safe read-only BGEND prefix lookup (NEVER calls observe()).
size_t conv_bgend_merkle_lookup_lcp_agx(const int32_t* req_ids, size_t req_n) noexcept;
/// Safe bounded Tier-0 host RAM floor eviction hook.
size_t conv_floor_evict_agx(size_t target_free_bytes) noexcept;
/// Persist one session via NVMe Delta V2 (O_DIRECT 2x64 MiB slabs, non-stalling TBW governor).
bool conv_nvme_save_session_agx(const std::string& base_prefix,
                                const std::string& session_id,
                                const std::string& session_key_hex,
                                const uint8_t session_key_bytes[32],
                                uint64_t commit_seq,
                                uint64_t model_fp,
                                uint64_t config_fp,
                                const int32_t* tokens,
                                size_t n_tokens,
                                const uint8_t* gdn_bytes,
                                size_t gdn_len,
                                const uint8_t* idx_tail,
                                size_t idx_len,
                                const uint8_t* qsa_tail,
                                size_t qsa_len,
                                const std::vector<const uint8_t*>& delta_qsa_chunks,
                                uint64_t already_committed_chunks,
                                uint64_t qsa_chunk_bytes,
                                const std::string& shard_lock_path,
                                std::string& err,
                                bool is_spec_base = false,
                                bool durable = true);
/// Restore latest CRC-valid Ping-Pong slot + QSA delta chunks (bumps mtime under noatime).
bool conv_nvme_restore_session_agx(const std::string& base_prefix,
                                   uint64_t expected_model_fp,
                                   uint64_t expected_config_fp,
                                   const uint8_t* expected_session_key_bytes,
                                   uint64_t slot_bytes_hint,
                                   const std::string& shard_lock_path,
                                   strata::core::DeltaV2RestoreResult& out,
                                   std::string& err);
/// Flush all queued background park jobs and NVMe writes (strictly idle/NVME_FLUSH_ALL/shutdown).
size_t conv_nvme_flush_all_agx() noexcept;
std::string conv_nvme_cache_status_agx();

// Zero-ULP SuffixReplay Global Sparse GDN Recurrent-State Anchor Table (STRATA_SPARSE_GDN_ANCHORS=1, default 0).
class SparseGdnAnchorTable;
bool conv_sparse_gdn_anchors_enabled_agx() noexcept;
SparseGdnAnchorTable& conv_sparse_gdn_anchors_agx();
size_t conv_sparse_gdn_anchors_enforce_floor_agx() noexcept;

void shared_kv_on_bind_agx(ExtPtr<SharedKvExt>& ext, int64_t max_pages);
void shared_kv_note_prefix_mutation_agx(ExtPtr<SharedKvExt>& ext, bool shared_prefix_changed) noexcept;
void shared_kv_on_release_agx(ExtPtr<SharedKvExt>& ext, const void* binding_ptr, int64_t first_logical_page) noexcept;
uint64_t shared_kv_effective_epoch_agx(const ExtPtr<SharedKvExt>& ext, uint64_t fallback_pt_epoch) noexcept;
bool shared_kv_batch_prep_enabled_agx() noexcept;

// Zero-Copy Shared-Prefix Radix-COW Paged KV Pool (STRATA_KV_RADIX_COW=1, default=0).
struct RadixCowMatchResult;
struct RadixCowCommitResult;
bool kv_radix_cow_enabled_agx() noexcept;
void shared_kv_arena_on_init_agx(strata::core::SharedKvArena& arena);
bool shared_kv_radix_active_agx(const strata::core::SharedKvArena& arena) noexcept;
int64_t shared_kv_arena_reclaimable_agx(const strata::core::SharedKvArena& arena) noexcept;
bool shared_kv_radix_release_from_agx(strata::core::SharedKvArena& arena,
                                      strata::core::SharedKvBinding& b,
                                      int64_t first_logical_page);
int64_t shared_kv_radix_reclaim_for_agx(strata::core::SharedKvArena& arena, int64_t need_pages);
bool shared_kv_radix_prepare_write_agx(strata::core::SharedKvBinding& b, int64_t pos0, int64_t n_tokens,
                                       void* stream, std::string& err);
bool shared_kv_radix_share_prefix_agx(strata::core::SharedKvBinding& from, strata::core::SharedKvBinding& to,
                                      int64_t upto_cells, void* stream, std::string& err);
bool shared_kv_radix_clone_prefix_agx(strata::core::SharedKvBinding& from, strata::core::SharedKvBinding& to,
                                      int64_t upto_cells, void* stream, std::string& err);
bool shared_kv_radix_save_layer_array_agx(
    const strata::core::SharedKvBinding& b, int64_t local_layer, int array_idx, int64_t n_pages,
    const std::function<bool(size_t logical_off, const void* dev_src, size_t bytes)>& emit,
    std::string& err);
bool shared_kv_radix_restore_layer_array_agx(
    const strata::core::SharedKvBinding& b, int64_t local_layer, int array_idx, int64_t n_pages,
    const std::function<bool(size_t logical_off, void* dev_dst, size_t bytes)>& fill,
    std::string& err);
bool shared_kv_radix_save_idx_pooled_agx(
    const strata::core::SharedKvBinding& b, int64_t local_layer, int64_t n_completed_blocks,
    const std::function<bool(size_t logical_off, const void* dev_src, size_t bytes)>& emit,
    std::string& err);
bool shared_kv_radix_restore_idx_pooled_agx(
    const strata::core::SharedKvBinding& b, int64_t local_layer, int64_t n_completed_blocks,
    const std::function<bool(size_t logical_off, void* dev_dst, size_t bytes)>& fill,
    std::string& err);
bool shared_kv_radix_attach_prefix_agx(strata::core::SharedKvBinding& b, const int32_t* tokens, int64_t n_tokens,
                                       uint64_t lora_epoch, void* stream, RadixCowMatchResult& out,
                                       std::string& err, int64_t max_align_tokens);
bool shared_kv_radix_commit_prefix_agx(strata::core::SharedKvBinding& b, const int32_t* tokens, int64_t n_tokens,
                                       uint64_t lora_epoch, void* stream, RadixCowCommitResult& out,
                                       std::string& err);
int64_t shared_kv_radix_invalidate_lora_epoch_agx(strata::core::SharedKvArena& arena, uint64_t lora_epoch);
int64_t shared_kv_radix_invalidate_all_arenas_lora_epoch_agx(uint64_t lora_epoch);
void session_on_release_shared_kv_agx(strata::core::SharedKvBinding& b);

// 3-GDN-Layer Lookahead PCIe KV Prefetcher Hooks (src/agx/core/kv_lookahead_prefetch_agx.cpp)
bool kv_lookahead_enabled_agx() noexcept;
void kv_lookahead_invalidate_state_agx(const void* state_ptr) noexcept;
void kv_lookahead_invalidate_shared_kv_agx(const void* binding_ptr, int64_t first_logical_page) noexcept;
void kv_lookahead_on_qsa_resolve_agx(const strata::core::QsaState& st,
                                     const strata::core::ModelGeometry& g,
                                     const int32_t* ids, const int32_t* steps,
                                     int64_t n_q, int64_t cap, void* stream) noexcept;
void verifier_kv_lookahead_on_layer_agx(const ExtPtr<VerifierExt>& ext,
                                        const strata::core::ModelGeometry& g,
                                        const strata::core::SessionState& ss,
                                        int64_t layer, int64_t lb, int64_t le,
                                        void* compute_stream) noexcept;
void verifier_kv_lookahead_on_window_agx(const ExtPtr<VerifierExt>& ext,
                                         const strata::core::ModelGeometry& g,
                                         const strata::core::SessionState& ss,
                                         int64_t lb, int64_t le, int64_t pos0, int T,
                                         void* compute_stream) noexcept;
void verifier_kv_lookahead_on_batch_agx(const ExtPtr<VerifierExt>& ext,
                                        const strata::core::ModelGeometry& g,
                                        strata::core::SessionState* const* slots, int n_slots,
                                        const int* rows, int S, const int64_t* pos,
                                        int64_t lb, int64_t le, void* compute_stream) noexcept;
void kv_lookahead_release_verifier_agx(const void* verifier_key) noexcept;
void kv_lookahead_shutdown_global_agx() noexcept;

// =================================================================================================
// 7. CLI & Serve Stdin Program Hooks (src/agx/program/generate_*_agx.cpp)
// =================================================================================================

struct AgxCliState {
    std::string lora_spec;     // --lora FILE[:SCALE]
    bool lora_loaded = false;
    float default_lora_scale = 1.0f;
};

AgxCliState& cli_state() noexcept;

/// Parse `--lora FILE[:SCALE]` in generate.cpp argv loop (returns true if consumed).
bool cli_try_parse_arg_agx(const std::string& arg, int& i, int argc, char** argv, std::string& err);

/// Load `--lora` on host at startup after model geometry is known.
bool cli_boot_load_lora_agx(const strata::core::ModelGeometry& g, std::string& err);

/// Verify 100% (`310/310`) multi-stage LoRA coverage after all stages finish `init()`.
bool cli_verify_lora_coverage_agx(std::string& err);

/// Parse per-request `lora_scale=<float>` key inside GEN/GENI/BGEN/BGENI loop.
bool serve_try_parse_req_key_agx(const std::string& key, const std::string& val_str,
                                 bool& has_lora_scale, float& req_lora_scale) noexcept;

/// Apply or reset per-request `lora_scale` before running prefill/decode for a request.
void serve_apply_req_lora_scale_agx(bool has_override, float req_lora_scale, bool is_vision_req) noexcept;

/// RAII scope guard that applies per-request `lora_scale` after validation and unconditionally
/// restores the previously active scale on scope exit (normal return, error, cancel, or exception).
struct ScopedLoraScaleGuard {
    bool needs_restore = false;
    float saved_scale = 1.0f;
    ScopedLoraScaleGuard(bool has_override, float req_lora_scale, bool is_vision_req) noexcept;
    ~ScopedLoraScaleGuard() noexcept;
    ScopedLoraScaleGuard(const ScopedLoraScaleGuard&) = delete;
    ScopedLoraScaleGuard& operator=(const ScopedLoraScaleGuard&) = delete;
};

/// RAII scope guard that temporarily restores `default_scale` during interleaved batch decode steps
/// (`piped_decode` / `batch_step`) when a `BGENI` vision prefill is actively holding a non-default
/// `lora_scale` (e.g. `0.0` under `STRATA_VISION_ZERO_DRAIN_LORA=prefill_only|fast_d2d`), then
/// re-applies the vision prefill scale before the next chunk. Complete no-op when already at default.
struct ScopedLoraDefaultPause {
    bool paused = false;
    float saved_scale = 0.0f;
    ScopedLoraDefaultPause() noexcept;
    ~ScopedLoraDefaultPause() noexcept;
    ScopedLoraDefaultPause(const ScopedLoraDefaultPause&) = delete;
    ScopedLoraDefaultPause& operator=(const ScopedLoraDefaultPause&) = delete;
};

/// Mix active per-request `lora_scale` into KV prefix / conversation cache key so vision bypass
/// requests (`lora_scale=0.0`) never reuse LoRA-perturbed KV prefixes.
uint64_t serve_lora_kv_key_mix_agx() noexcept;

/// Targeted conversation cache drop (`CONV_DROP <key>`): clears ALL entries ONLY on explicit `*` or `all`;
/// otherwise matches by decimal/hex serial or FNV1a token-prefix hash without touching other concurrent users.
template <typename ConvCache>
inline bool serve_conv_drop_target_agx(ConvCache& conversations, const std::string& key, std::string& detail) {
    if (key == "*" || key == "all") {
        detail = "cleared=" + std::to_string(conversations.clear());
        return true;
    }
    char* endp = nullptr;
    const unsigned long long parsed = std::strtoull(key.c_str(), &endp, 0);
    if (endp != key.c_str() && *endp == '\0' && parsed != 0ull) {
        const size_t idx = conversations.index_of(static_cast<uint64_t>(parsed));
        if (idx != SIZE_MAX) {
            (void) conversations.take(idx);
            detail = "cleared=1";
            return true;
        }
    }
    size_t removed = 0;
    for (size_t i = conversations.size(); i > 0; --i) {
        const uint64_t ser = conversations.serial_at(i - 1);
        const auto* e = conversations.find(ser);
        if (e == nullptr) continue;
        uint64_t h = 14695981039346656037ull;
        for (int32_t tok : e->live.ids) {
            h ^= static_cast<uint32_t>(tok);
            h *= 1099511628211ull;
        }
        char hexbuf[24];
        std::snprintf(hexbuf, sizeof hexbuf, "%016llx", static_cast<unsigned long long>(h));
        if (key == hexbuf || key == std::to_string(ser)) {
            (void) conversations.take(i - 1);
            ++removed;
        }
    }
    detail = "cleared=" + std::to_string(removed);
    return true;
}

/// Callbacks passed from generate.cpp serve loop into `generate_park_agx.cpp` for `CONV_DROP` / `SLOT_DROP` / `NVME_FLUSH_ALL`.
struct ParkDropCallbacks {
    std::function<bool(const std::string& key, std::string& detail)> drop_conversation;
    std::function<bool(int slot, std::string& detail)> drop_slot;
    std::function<bool(std::string& detail)> flush_all = {};
    std::function<bool(std::string& detail)> nvme_cache_status = {};
};

/// Audited PP4/PP2 safety gate for `STRATA_CACHE_MESSAGE_BOUNDARY=1`:
/// Allows message-boundary checkpoints on local multi-stage PP4/PP2 (`n_stages > 0`) ONLY when
/// `prompt_cache >= 2` and no remote/peer/vision state is active (fail-closed otherwise).
inline bool message_boundary_allowed_agx(bool multi_gpu,
                                         size_t n_stages,
                                         int prompt_cache,
                                         bool remote_caches,
                                         bool remote_opt,
                                         bool peer_valid,
                                         bool has_imgs) noexcept {
    if (!multi_gpu) return prompt_cache > 0;
    return n_stages > 0 && prompt_cache >= 2 && !remote_caches && !remote_opt && !peer_valid && !has_imgs;
}

/// Handle `CONV_DROP <key_or_id>` and `SLOT_DROP <slot>` stdin commands (returns true if handled).
bool serve_try_handle_drop_cmd_agx(const std::string& line, const ParkDropCallbacks& cbs);

/// BADMIT concurrency admission cap helper (`STRATA_BADMIT_CONC_PREFILL=1`).
int badmit_effective_max_agx(int batch_admit_max) noexcept;

/// Wide pipelined MTP group row limit (`STRATA_PIPED_MTP_WIDE=1` raises 8 -> 16 on WT=16/32 unless
/// paired with `STRATA_T32_DENSE_EXACT`, `STRATA_PIPED_MTP>=2`, `STRATA_JETSPEC_BUDGET=1`, or
/// `STRATA_SPEC_ROW_BUDGET>16`; explicit `=2`/`=32`/`=9..32` sets the cap directly).
inline int piped_mtp_win_lim_agx(int narrow_t, int max_t) noexcept {
    if (!env().piped_mtp_wide || max_t <= narrow_t) return narrow_t;
    const int cap = (env().piped_mtp_wide_cap > 0) ? env().piped_mtp_wide_cap : max_t;
    const int bounded = (cap > narrow_t) ? cap : narrow_t;
    return (max_t < bounded) ? max_t : bounded;
}

/// Allow `STRATA_PIPED_CONCURRENT=1` alongside `--mmap-experts` when 100% of experts are VRAM-resident
/// and zero cache slots are borrowed (`STRATA_BADMIT_CONC_PREFILL=1` or `STRATA_BADMIT_CONC_GREEN=1`),
/// so `src` never stages blobs at runtime.
inline bool conc_prefill_skip_staged_source_agx(bool no_borrow, const std::vector<int32_t>& host_res) noexcept {
    const char* cg = std::getenv("STRATA_BADMIT_CONC_GREEN");
    const bool conc_green_on = (cg != nullptr && std::atoi(cg) != 0);
    if ((!env().badmit_conc_prefill && !conc_green_on) || !no_borrow || host_res.empty()) return false;
    for (int32_t r : host_res) {
        if (r < 0) return false;
    }
    return true;
}

/// Group-distributed 2-pool MTP startup helper.
bool mtp_dist_plan_log_agx(int num_stages, int batch_size, int batch_groups,
                           int home_stage, int peer_stage, int home_dev, int peer_dev,
                           bool draft_vocab_ok, bool peer_has_qsa, uint64_t peer_free_bytes,
                           uint64_t ple_per_gpu_bytes, uint64_t ple_raw_dev_bytes);

// =================================================================================================
// 8. Zero-Copy POSIX Shared-Memory & Optional Same-GPU CUDA IPC Vision Transport
// =================================================================================================

/// RAII read lease guarding zero-copy mmap'd vision SHM slots & optional same-GPU CUDA IPC handles
/// for the lifetime of a `GENI`/`BGENI` prompt prefill pass.
class VisionShmRequestLease {
public:
    VisionShmRequestLease();
    ~VisionShmRequestLease();
    VisionShmRequestLease(const VisionShmRequestLease&) = delete;
    VisionShmRequestLease& operator=(const VisionShmRequestLease&) = delete;
    VisionShmRequestLease(VisionShmRequestLease&&) noexcept;
    VisionShmRequestLease& operator=(VisionShmRequestLease&&) noexcept;

    void release() noexcept;
    size_t image_count() const noexcept;
    bool has_cuda_ipc() const noexcept;
    bool has_pinned_shm() const noexcept;

private:
    struct Impl;
    Impl* impl_ = nullptr;
    friend bool vision_shm_load_request_agx(VisionShmRequestLease&, const std::string&, int64_t,
                                            const std::vector<int64_t>&, int64_t, int64_t,
                                            const std::vector<uint64_t>&, std::vector<int32_t>&,
                                            std::vector<const float*>&,
                                            std::vector<strata::core::ConversationImageKey>&,
                                            std::string&) noexcept;
};

bool vision_shm_load_request_agx(VisionShmRequestLease& lease,
                                 const std::string& emb_path,
                                 int64_t n_embd,
                                 const std::vector<int64_t>& ids,
                                 int64_t image_pad_id,
                                 int64_t mrope_cells,
                                 const std::vector<uint64_t>& req_img_keys,
                                 std::vector<int32_t>& mrope_host,
                                 std::vector<const float*>& row_ptr,
                                 std::vector<strata::core::ConversationImageKey>& req_imgs,
                                 std::string& ve) noexcept;

/// Program-layer bridge (`generate_cli_agx.cpp`) invoked via <=3-line hook in `generate.cpp`.
bool serve_try_load_vision_shm_agx(VisionShmRequestLease& lease,
                                   const std::string& emb_path,
                                   int64_t n_embd,
                                   const std::vector<int64_t>& ids,
                                   int64_t image_pad_id,
                                   int64_t mrope_cells,
                                   const std::vector<uint64_t>& req_img_keys,
                                   std::vector<int32_t>& mrope_host,
                                   std::vector<const float*>& row_ptr,
                                   std::vector<strata::core::ConversationImageKey>& req_imgs,
                                   std::string& ve) noexcept;

/// Direct same-GPU CUDA IPC D2D or pinned-SHM async H2D Stage-0 upload hook for `prefill.cpp`.
/// When `out_fatal` is non-null, sets `*out_fatal = true` on a fail-closed CUDA-IPC-only error
/// (where host SHM bytes are unwritten and host-copy fallback would read garbage).
bool prefill_try_upload_vision_shm_run_agx(float* dst_dev,
                                           const float* const* rows,
                                           int64_t count,
                                           int64_t n_embd,
                                           void* stream,
                                           bool* out_fatal = nullptr) noexcept;

/// Fail-closed check preventing host-SHM fallback copy on CUDA-IPC-only slots (`STRATA_VISION_ZERO_COPY_OUT=1`),
/// where host SHM bytes are intentionally unwritten and fallback H2D would read garbage.
inline bool vision_pack_host_fallback_allowed_agx(bool in_shm_registry,
                                                  bool cuda_ipc_only_flag,
                                                  bool zero_copy_out_env,
                                                  bool has_cuda_ipc_base,
                                                  bool host_pinned) noexcept {
    if (!in_shm_registry) return true;
    if (cuda_ipc_only_flag) return false;
    if (zero_copy_out_env && has_cuda_ipc_base && !host_pinned) return false;
    return true;
}

/// Upload all non-null vision embedding runs in `seg_embd_rows[p0..p0+T)` onto `dst_dev` on `stream`.
bool prefill_upload_seg_vision_rows_agx(float* dst_dev,
                                        const float* const* seg_embd_rows,
                                        int64_t p0,
                                        int64_t T,
                                        int64_t n_embd,
                                        void* stream,
                                        std::string& err) noexcept;

/// Fail-closed validation for multi-segment `Prefill::run_multi` vision packing (`STRATA_BADMIT_VISION_PACK=1`).
/// Text-only cohorts (all `embd_rows == nullptr && mrope_table == nullptr`) pass immediately.
/// Any vision cohort requires `badmit_vision_pack`, decoupled M-RoPE active, and EVERY segment to carry
/// non-null `embd_rows`, non-null `mrope_table`, and `mrope_cells >= pos0 + n` (dedicated vision-only cohort).
template <typename SegT>
inline bool prefill_validate_vision_pack_segs_agx(const std::vector<SegT>& segs, std::string& err) noexcept {
    bool any_vision = false;
    for (const auto& sg : segs) {
        if (sg.embd_rows != nullptr || sg.mrope_table != nullptr) {
            any_vision = true;
            break;
        }
    }
    if (!any_vision) return true;
    if (!env().badmit_vision_pack) {
        err = "prefill: vision pack disabled (set STRATA_BADMIT_VISION_PACK=1)";
        return false;
    }
    if (!env().mrope_decoupled_prefill || mrope_decoupled_force_global_agx()) {
        err = "prefill: vision pack requires decoupled M-RoPE";
        return false;
    }
    if (static_cast<int>(segs.size()) > env().badmit_vision_pack_max) {
        err = "prefill: vision pack exceeds STRATA_BADMIT_VISION_PACK_MAX";
        return false;
    }
    for (const auto& sg : segs) {
        if (sg.embd_rows == nullptr || sg.mrope_table == nullptr ||
            sg.n <= 0 || sg.pos0 < 0 || sg.mrope_cells < sg.pos0 + sg.n) {
            err = "prefill: vision pack segment missing embeddings or M-RoPE table";
            return false;
        }
    }
    return true;
}

/// Fail-closed RAII per-segment M-RoPE binder for `Prefill::lm_run` QSA half.
/// No-op for pure-text segments (`mrope_table == nullptr`). For vision segments, uploads `mrope_table`
/// stream-ordered onto the current device's `d_mrope_pf` and holds `ScopedPrefillMropeActive` for the QSA scope.
class ScopedLmSegMropeAgx {
public:
    ScopedLmSegMropeAgx(const int32_t* mrope_table,
                        int64_t mrope_cells,
                        void* stream,
                        std::string& err,
                        int dev = -1) noexcept
        : ok_(prepare(mrope_table, mrope_cells, stream, err, dev)),
          guard_(ok_ && mrope_table != nullptr) {}

    bool ok() const noexcept { return ok_; }

    ScopedLmSegMropeAgx(const ScopedLmSegMropeAgx&) = delete;
    ScopedLmSegMropeAgx& operator=(const ScopedLmSegMropeAgx&) = delete;

private:
    static bool prepare(const int32_t* mrope_table,
                        int64_t mrope_cells,
                        void* stream,
                        std::string& err,
                        int dev) noexcept {
        if (mrope_table == nullptr) return true;
        if (!env().badmit_vision_pack || !env().mrope_decoupled_prefill ||
            mrope_decoupled_force_global_agx() || mrope_cells <= 0) {
            err = "prefill: vision pack M-RoPE unavailable";
            return false;
        }
        if (!mrope_decoupled_upload_pf_on_stream_agx(dev, mrope_table, mrope_cells, stream)) {
            err = "prefill: vision pack M-RoPE upload failed";
            return false;
        }
        return true;
    }

    bool ok_ = false;
    ScopedPrefillMropeActive guard_;
};

void vision_shm_clear_consumer_cache_agx() noexcept;

// =================================================================================================
// 9. Serve Loop Thin Helpers (Decoupled M-RoPE, Cold Slot-Read, Contiguous Snapshot Clone)
// =================================================================================================

/// Register solo & batch QSA `idx_pooled` buffers and `MtpDrafter` pointers for decoupled M-RoPE.
template <typename SessionT, typename StagesVec, typename BSlotSSVec, typename MtpPtr, typename SlotMtpVec>
inline void serve_mrope_decoupled_register_all_agx(
    const SessionT& solo_ss,
    const StagesVec& stages,
    const BSlotSSVec& bslot_ss,
    const MtpPtr* solo_mtp,
    const SlotMtpVec& slot_mtp,
    int primary_dev) noexcept {
    if (!env().mrope_decoupled_prefill) return;
    // Detect paged KV (`shared_kv != nullptr`) BEFORE any decode CUDA graph is captured:
    // fall back to exact upstream global `d_mrope` table semantics cleanly (zero corruption).
    bool has_shared_kv = (solo_ss.shared_kv != nullptr);
    for (size_t i = 0; !has_shared_kv && i < stages.size(); ++i) {
        if (stages[i] && stages[i]->ss.shared_kv != nullptr) has_shared_kv = true;
    }
    for (size_t k = 0; !has_shared_kv && k < bslot_ss.size(); ++k) {
        for (size_t b = 0; !has_shared_kv && b < bslot_ss[k].size(); ++b) {
            if (bslot_ss[k][b] && bslot_ss[k][b]->shared_kv != nullptr) has_shared_kv = true;
        }
    }
    if (has_shared_kv) {
        mrope_decoupled_set_force_global_agx(true);
        return;
    }
    mrope_decoupled_set_force_global_agx(false);
    auto reg_ss = [](const SessionT& s, int slot, int dev) noexcept {
        for (int64_t j = 0; j < s.qsa_alloc; ++j) {
            const auto& qs = s.qsa_states[static_cast<size_t>(s.qsa_ord0 + j)];
            if (qs.idx_pooled != nullptr) {
                mrope_decoupled_register_pooled_slot_agx(qs.idx_pooled, slot, dev);
            }
        }
    };
    reg_ss(solo_ss, -1, primary_dev);
    for (size_t i = 0; i < stages.size(); ++i) {
        if (stages[i]) reg_ss(stages[i]->ss, -1, stages[i]->dev);
    }
    if (solo_mtp != nullptr) mrope_decoupled_register_mtp_agx(solo_mtp, -1);
    for (size_t k = 0; k < bslot_ss.size(); ++k) {
        const int dev = (k == 0) ? primary_dev : stages[k - 1]->dev;
        for (size_t b = 0; b < bslot_ss[k].size(); ++b) {
            if (bslot_ss[k][b]) reg_ss(*bslot_ss[k][b], static_cast<int>(b), dev);
        }
    }
    for (size_t b = 0; b < slot_mtp.size(); ++b) {
        if (slot_mtp[b]) mrope_decoupled_register_mtp_agx(slot_mtp[b].get(), static_cast<int>(b));
    }
}

/// Re-register one slot's QSA `idx_pooled` pointers (handles lazy/elastic KV allocs) & set its delta
/// (and inherit the current request's exact 3D boundary-block triple when `inherit_solo_boundary` is true).
template <typename BSlotSSVec, typename StagesVec>
inline void serve_mrope_decoupled_bind_slot_agx(
    const BSlotSSVec& bslot_ss,
    const StagesVec& stages,
    int slot,
    int32_t delta,
    int primary_dev,
    bool from_vision = false,
    bool force_register = false) noexcept {
    if (!env().mrope_decoupled_prefill || slot < 0) return;
    // Lock-free ~1 ns fast path for steady-state pure-text slot reuse (0 mutexes, 0 H2D copies).
    if (!from_vision && !force_register && delta == 0 && mrope_decoupled_slot_is_fast_text_agx(slot)) return;
    bool saw_any = false;
    bool all_nonnull = true;
    for (size_t k = 0; k < bslot_ss.size(); ++k) {
        if (static_cast<size_t>(slot) >= bslot_ss[k].size() || !bslot_ss[k][static_cast<size_t>(slot)]) continue;
        const int dev = (k == 0) ? primary_dev : stages[k - 1]->dev;
        const auto& s = *bslot_ss[k][static_cast<size_t>(slot)];
        for (int64_t j = 0; j < s.qsa_alloc; ++j) {
            saw_any = true;
            const auto& qs = s.qsa_states[static_cast<size_t>(s.qsa_ord0 + j)];
            if (qs.idx_pooled != nullptr) {
                mrope_decoupled_register_pooled_slot_agx(qs.idx_pooled, slot, dev);
            } else {
                all_nonnull = false;
            }
        }
    }
    if (saw_any && all_nonnull) mrope_decoupled_mark_slot_registered_agx(slot);
    mrope_decoupled_set_slot_delta_agx(slot, delta);
    if (from_vision) {
        mrope_decoupled_copy_solo_boundary_to_slot_agx(slot);
    } else {
        mrope_decoupled_set_slot_boundary_agx(slot, -1, 0, 0, 0);
    }
}

/// Handle `STRATA_MROPE_DECOUPLED_PREFILL=1` upload for a `GENI`/`BGENI` request:
///   - Skips all `cudaDeviceSynchronize()` across active decode streams.
///   - Computes exact scalar `mrope_delta` (with fail-closed boundary-block guard).
///   - Uploads ONLY `min(cells, n + 1)` entries (`~43 KiB` vs `3.15 MiB`) to `d_mrope_pf` per stage
///     via dedicated non-blocking upload streams, keeping global `mrope_identity = true`.
/// Returns true if handled (caller jumps past stock `upload_mrope` block); false when disabled.
template <typename StagesVec>
inline bool serve_mrope_decoupled_finish_upload_agx(
    bool geni,
    std::string& ve,
    bool any_shared_kv,
    const std::vector<int64_t>& ids,
    int64_t image_pad_id,
    int64_t n,
    int64_t idx_block,
    const std::vector<int32_t>& mrope_host,
    int32_t* d_mrope,
    const StagesVec& stages,
    int primary_dev,
    bool& out_decoupled_ok,
    int32_t& out_delta) noexcept {
    out_decoupled_ok = false;
    out_delta = 0;
    if (!env().mrope_decoupled_prefill || mrope_decoupled_force_global_agx()) return false;
    if (any_shared_kv) {
        // Paged KV mode: restore exact upstream global-table `upload_mrope` path.
        mrope_decoupled_set_force_global_agx(true);
        return false;
    }
    if (!geni) {
        mrope_decoupled_set_solo_delta_agx(0);
        return true;
    }
    if (!ve.empty()) return true;
    const bool strict_ok =
        mrope_decoupled_compute_delta_agx(ids, image_pad_id, mrope_host, n, idx_block, out_delta);
    if (!strict_ok) {
        // Boundary QSA block overlaps `<|image_pad|>`: keep concurrent vision prefill fail-closed
        // (`out_decoupled_ok = false`), upload full table on dedicated stream, compute exact post-prompt
        // scalar `out_delta = p_end - n`, AND publish the exact 3D `(t, h, w)` of `boundary_cell` in
        // slot memory so pre-captured decode graphs apply 0-ULP 3D M-RoPE on that block.
        const bool post_ok = mrope_decoupled_compute_post_prompt_delta_agx(mrope_host, n, out_delta);
        const int64_t cells = static_cast<int64_t>(mrope_host.size() / 3u);
        const int64_t blk = std::max<int64_t>(1, idx_block);
        const int64_t bcell = (n > 0) ? (((n - 1) / blk) * blk) : -1;
        if (!post_ok || bcell < 0 || bcell >= cells) {
            mrope_decoupled_set_force_global_agx(true);
            mrope_decoupled_set_solo_delta_agx(0);
            mrope_decoupled_set_solo_boundary_agx(-1, 0, 0, 0);
            return false;
        }
        const int64_t upload_cells = std::min<int64_t>(cells, n + 1);
        bool ok = mrope_decoupled_upload_pf_agx(primary_dev, d_mrope, mrope_host.data(), upload_cells);
        for (const auto& st : stages) {
            if (ok && st) ok = mrope_decoupled_upload_pf_agx(st->dev, st->mrope, mrope_host.data(), upload_cells);
        }
        if (!ok) {
            ve = "the decoupled image position upload failed";
            out_delta = 0;
            mrope_decoupled_set_solo_delta_agx(0);
            mrope_decoupled_set_solo_boundary_agx(-1, 0, 0, 0);
            return true;
        }
        mrope_decoupled_set_solo_delta_agx(out_delta);
        const size_t boff = static_cast<size_t>(bcell) * 3u;
        mrope_decoupled_set_solo_boundary_agx(static_cast<int32_t>(bcell),
                                              mrope_host[boff], mrope_host[boff + 1u], mrope_host[boff + 2u]);
        return true;
    }
    const int64_t cells = static_cast<int64_t>(mrope_host.size() / 3u);
    const int64_t upload_cells = std::min<int64_t>(cells, n + 1);
    bool ok = mrope_decoupled_upload_pf_agx(primary_dev, d_mrope, mrope_host.data(), upload_cells);
    for (const auto& st : stages) {
        if (ok && st) ok = mrope_decoupled_upload_pf_agx(st->dev, st->mrope, mrope_host.data(), upload_cells);
    }
    if (!ok) {
        ve = "the decoupled image position upload failed";
        mrope_decoupled_set_solo_delta_agx(0);
        mrope_decoupled_set_solo_boundary_agx(-1, 0, 0, 0);
        return true;
    }
    out_decoupled_ok = true;
    mrope_decoupled_set_solo_delta_agx(out_delta);
    mrope_decoupled_set_solo_boundary_agx(-1, 0, 0, 0);
    return true;
}

/// Single-launch flat contiguous 1-to-1 slot copy fast path for `direct_slot_copy` (`STRATA_CONTIG_SNAPSHOT_CLONE=1`).
template <typename SessionT, typename StagesVec, typename BSlotSSVec, typename StreamFn>
inline bool serve_try_direct_slot_copy_contig_agx(
    bool into_slot,
    int b,
    SessionT& main_ss0,
    StagesVec& stages,
    BSlotSSVec& bslot_ss,
    const strata::core::ModelGeometry& g,
    const std::vector<int32_t>& ids,
    int primary_dev,
    StreamFn&& stage_stream_fn,
    std::string& e) noexcept {
    if (!env().contig_snapshot_clone || ids.empty()) return false;
    const int64_t upto = static_cast<int64_t>(ids.size());
    for (size_t k = 0; k < bslot_ss.size(); ++k) {
        SessionT& main_ss = (k == 0) ? main_ss0 : stages[k - 1]->ss;
        SessionT& slot_ss = *bslot_ss[k][static_cast<size_t>(b)];
        SessionT& from = into_slot ? main_ss : slot_ss;
        SessionT& to   = into_slot ? slot_ss : main_ss;
        const int dev  = (k == 0) ? primary_dev : stages[k - 1]->dev;
        if (!contig_snapshot_try_clone_session_agx(
                from, to, g, upto, ids.data(), upto, dev, stage_stream_fn(static_cast<int>(k)), e)) {
            return false;
        }
    }
    return true;
}

/// Single-launch flat contiguous 1-to-1 slot-to-slot transfer fast path (`STRATA_CONTIG_SNAPSHOT_CLONE=1`).
template <typename BSlotSSVec, typename StagesVec, typename StreamFn, typename SyncFn>
inline bool serve_try_slot_to_slot_contig_agx(
    int src_b,
    int dst_b,
    BSlotSSVec& bslot_ss,
    StagesVec& stages,
    const strata::core::ModelGeometry& g,
    const std::vector<int32_t>& src_ids,
    int64_t upto,
    int primary_dev,
    StreamFn&& stage_stream_fn,
    SyncFn&& stage_sync_fn,
    std::string& e) noexcept {
    if (!env().contig_snapshot_clone || upto <= 0) return false;
    for (size_t k = 0; k < bslot_ss.size(); ++k) {
        auto& from = *bslot_ss[k][static_cast<size_t>(src_b)];
        auto& to   = *bslot_ss[k][static_cast<size_t>(dst_b)];
        const int dev = (k == 0) ? primary_dev : stages[k - 1]->dev;
        if (!stage_sync_fn(dev)) { e = "batch slot transfer: device sync failed"; return false; }
        if (!contig_snapshot_try_clone_session_agx(
                from, to, g, upto, src_ids.data(), static_cast<int64_t>(src_ids.size()),
                dev, stage_stream_fn(static_cast<int>(k)), e)) {
            return false;
        }
        if (!stage_sync_fn(dev)) { e = "batch slot transfer: device sync failed"; return false; }
    }
    return true;
}

/// Check immutable per-stage snapshot pool on cold `resume == 0` `BGEN` prompts (`STRATA_CONTIG_SNAPSHOT_CLONE=1`).
/// When `STRATA_CONTIG_SNAPSHOT_IMAGE_KEYS=1`, also supports multimodal vision prompts by hashing
/// expanded image spans (`start`, `count`, `image_digest`, `preprocess_hash`, `encoder_rev`) with
/// fail-closed mid-image rejection and exact `mrope_delta` restoration (`default=0` text-only).
template <typename StagesVec, typename ActiveSsFn, typename StreamFn, typename ImgKeyVec>
inline bool serve_try_cold_bgen_snapshot_restore_agx(
    const StagesVec& stages,
    ActiveSsFn&& active_ss_fn,
    StreamFn&& stream_fn,
    const strata::core::ModelGeometry& g,
    const std::vector<int64_t>& ids,
    int64_t n,
    int64_t idx_block,
    uint64_t lora_epoch,
    int primary_dev,
    bool geni,
    const ImgKeyVec& req_imgs,
    int64_t image_pad_id,
    const std::vector<int32_t>& mrope_host,
    int32_t& agx_mrope_delta,
    int64_t& resume,
    bool& from_live,
    std::string& err) noexcept {
    if (!env().contig_snapshot_clone || resume != 0 || n < 2) return false;
    const bool has_images = geni || !req_imgs.empty();
    if (has_images && !env().contig_snapshot_image_keys) return false;
    const int64_t min_pfx = std::max<int64_t>(idx_block, env().contig_snapshot_min_prefix);
    const int64_t blk = std::max<int64_t>(1, idx_block);
    const int64_t aligned_len = ((n - 1) / blk) * blk;
    const int64_t exact_len = n - 1;
    // Probe exact/aligned prompt length first, then natural-boundary Prefix Trie ancestors
    // longest-first so staggered solo BGEN arrivals hit cluster `shared_L` snapshots in ~2 ms.
    std::vector<int64_t> cands;
    cands.reserve(8);
    auto push_cand = [&](int64_t clen) {
        if (clen < min_pfx || clen > exact_len) return;
        for (int64_t prev : cands) {
            if (prev == clen) return;
        }
        cands.push_back(clen);
    };
    if (has_images) {
        push_cand(exact_len);
        push_cand(aligned_len);
    } else {
        push_cand(aligned_len);
        push_cand(exact_len);
        const auto trie_hits = contig_prefix_trie_agx().find_matches_descending_i64(
            ids.data(), exact_len, lora_epoch, /*image_key_hash=*/0);
        for (const auto& tm : trie_hits) push_cand(tm.prefix_len);
    }
    if (cands.empty()) return false;

    std::vector<ContigImageSpan> spans;
    if (has_images) {
        if (req_imgs.empty()) return false;
        std::vector<int64_t> starts(req_imgs.size());
        std::vector<uint64_t> hashes(req_imgs.size());
        for (size_t i = 0; i < req_imgs.size(); ++i) {
            starts[i] = req_imgs[i].start;
            hashes[i] = req_imgs[i].hash;
        }
        if (!contig_build_image_spans_agx(ids.data(), n, image_pad_id, starts.data(), hashes.data(),
                                          req_imgs.size(), mrope_host.empty() ? nullptr : mrope_host.data(),
                                          static_cast<int64_t>(mrope_host.size() / 3u), /*encoder_rev=*/1u, spans)) {
            return false;
        }
    }
    const size_t n_stages = 1u + stages.size();
    int64_t hit_len = 0;
    uint64_t image_key_hash = 0;
    std::vector<int32_t> i32;
    for (size_t ci = 0; ci < cands.size(); ++ci) {
        const int64_t cand_len = cands[ci];
        uint64_t cand_img_hash = 0;
        if (has_images && !contig_compute_image_prefix_key_agx(spans, cand_len, cand_img_hash)) continue;
        i32.resize(static_cast<size_t>(cand_len));
        for (int64_t i = 0; i < cand_len; ++i) i32[static_cast<size_t>(i)] = static_cast<int32_t>(ids[static_cast<size_t>(i)]);
        // Probe ALL stages first before mutating any destination session (atomic all-or-nothing hit).
        bool all_hit = true;
        for (size_t k = 0; k < n_stages; ++k) {
            const int dev = (k == 0) ? primary_dev : stages[k - 1]->dev;
            ContigSessionLayoutInfo info{};
            std::string tmp_e;
            if (!contig_extract_session_regions_agx(active_ss_fn(k), g, cand_len, info, tmp_e)) {
                all_hit = false;
                break;
            }
            ContigSnapshotKey key{};
            contig_prefix_hash128_i32(i32.data(), cand_len, key.prefix_hash_lo, key.prefix_hash_hi);
            key.prefix_len = cand_len;
            key.lora_epoch = lora_epoch;
            key.image_key_hash = cand_img_hash;
            key.kv_format  = info.kv_format;
            key.kv_rot     = info.kv_rot;
            key.zs_mode    = info.zs_mode;
            key.kv_mode    = info.kv_mode;
            key.stage_idx  = static_cast<uint32_t>(k);
            key.device     = dev;
            auto& pool = contig_snapshot_stage_pool_agx(static_cast<int>(k));
            auto* probe = pool.acquire(key);
            if (probe == nullptr) {
                all_hit = false;
                break;
            }
            pool.release_sync(probe, /*discard_on_fail=*/false);
        }
        if (all_hit) {
            hit_len = cand_len;
            image_key_hash = cand_img_hash;
            break;
        }
    }
    if (hit_len == 0) return false;
    const int64_t cand_len = hit_len;

    int32_t restored_delta = agx_mrope_delta;
    for (size_t k = 0; k < n_stages; ++k) {
        const int dev = (k == 0) ? primary_dev : stages[k - 1]->dev;
        int32_t stage_delta = 0;
        if (!contig_snapshot_try_restore_single_i32_agx(
                static_cast<int>(k), dev, i32.data(), cand_len, lora_epoch,
                active_ss_fn(k), g, stream_fn(k), err, image_key_hash,
                (k == 0 && has_images) ? &stage_delta : nullptr)) {
            return false;
        }
        if (k == 0 && has_images) restored_delta = stage_delta;
        // Synchronize each stage restore stream BEFORE returning so downstream short-read verify
        // windows on `ver.stream()` never race against in-flight multicast D2D writes.
        if (!contig_snapshot_sync_stream_agx(dev, stream_fn(k))) {
            err = "contig snapshot cold restore stream sync failed";
            return false;
        }
    }
    if (has_images) {
        agx_mrope_delta = restored_delta;
        if (env().mrope_decoupled_prefill) mrope_decoupled_set_solo_delta_agx(agx_mrope_delta);
    }
    resume = cand_len;
    from_live = true;
    return true;
}

/// Capture an immutable image-keyed prefix snapshot into per-stage `ContigSnapshotPool` right after
/// cold vision prefill completes (`STRATA_CONTIG_SNAPSHOT_CLONE=1` + `STRATA_CONTIG_SNAPSHOT_IMAGE_KEYS=1`).
template <typename StagesVec, typename ActiveSsFn, typename StreamFn, typename ImgKeyVec>
inline bool serve_capture_cold_bgen_image_snapshot_agx(
    const StagesVec& stages,
    ActiveSsFn&& active_ss_fn,
    StreamFn&& stream_fn,
    const strata::core::ModelGeometry& g,
    const std::vector<int64_t>& ids,
    int64_t n,
    int64_t at,
    int64_t idx_block,
    uint64_t lora_epoch,
    int primary_dev,
    const ImgKeyVec& req_imgs,
    int64_t image_pad_id,
    const std::vector<int32_t>& mrope_host,
    int32_t agx_mrope_delta) noexcept {
    if (!env().contig_snapshot_clone || !env().contig_snapshot_image_keys || req_imgs.empty() || n < 2) {
        return false;
    }
    const int64_t min_pfx = std::max<int64_t>(idx_block, env().contig_snapshot_min_prefix);
    // Capture strictly at exact prefill end `at == n - 1` so GDN recurrent state, QSA `idx_tail`,
    // `idx_dead`, `idx_block_pos`, and `ple_prev` ALL match `cand_len` with 0-ULP bit identity.
    const int64_t cand_len = at;
    if (cand_len < min_pfx || cand_len != n - 1) return false;

    std::vector<int64_t> starts(req_imgs.size());
    std::vector<uint64_t> hashes(req_imgs.size());
    for (size_t i = 0; i < req_imgs.size(); ++i) {
        starts[i] = req_imgs[i].start;
        hashes[i] = req_imgs[i].hash;
    }
    std::vector<ContigImageSpan> spans;
    if (!contig_build_image_spans_agx(ids.data(), n, image_pad_id, starts.data(), hashes.data(),
                                      req_imgs.size(), mrope_host.empty() ? nullptr : mrope_host.data(),
                                      static_cast<int64_t>(mrope_host.size() / 3u), /*encoder_rev=*/1u, spans)) {
        return false;
    }
    uint64_t image_key_hash = 0;
    if (!contig_compute_image_prefix_key_agx(spans, cand_len, image_key_hash) || image_key_hash == 0) {
        return false;
    }

    const size_t n_stages = 1u + stages.size();
    bool all_ok = true;
    for (size_t k = 0; k < n_stages; ++k) {
        const int dev = (k == 0) ? primary_dev : stages[k - 1]->dev;
        std::string tmp_e;
        if (!contig_snapshot_capture_and_multicast_agx(
                static_cast<int>(k), dev, ids.data(), cand_len, lora_epoch,
                active_ss_fn(k), nullptr, 0, g, stream_fn(k), tmp_e, image_key_hash, agx_mrope_delta) ||
            !contig_snapshot_sync_stream_agx(dev, stream_fn(k))) {
            all_ok = false;
        }
    }
    if (all_ok) {
        contig_prefix_trie_agx().insert_i64(ids.data(), cand_len, lora_epoch, image_key_hash);
    }
    return all_ok;
}

/// Capture an immutable text prefix snapshot into per-stage `ContigSnapshotPool` and register
/// into the natural-boundary `ContigPrefixTrie` right after solo `GEN`/`BGEN` prefill completes
/// (`STRATA_CONTIG_SNAPSHOT_CLONE=1`), so staggered solo & follow-up `BADMIT` arrivals hit via trie.
template <typename StagesVec, typename ActiveSsFn, typename StreamFn>
inline bool serve_capture_cold_bgen_text_snapshot_agx(
    const StagesVec& stages,
    ActiveSsFn&& active_ss_fn,
    StreamFn&& stream_fn,
    const strata::core::ModelGeometry& g,
    const std::vector<int64_t>& ids,
    int64_t n,
    int64_t at,
    int64_t resume,
    int64_t idx_block,
    uint64_t lora_epoch,
    int primary_dev) noexcept {
    if (!env().contig_snapshot_clone || n < 2) return false;
    const int64_t min_pfx = std::max<int64_t>(idx_block, env().contig_snapshot_min_prefix);
    const int64_t cand_len = at;
    // Capture strictly at exact prefill end `at == n - 1` so GDN recurrent state, QSA `idx_tail`,
    // `idx_dead`, `idx_block_pos`, and `ple_prev` ALL match `cand_len` with 0-ULP bit identity.
    if (cand_len < min_pfx || cand_len != n - 1) return false;
    if (resume > 0 && (cand_len - resume) < min_pfx) return false;

    const size_t n_stages = 1u + stages.size();
    bool all_ok = true;
    for (size_t k = 0; k < n_stages; ++k) {
        const int dev = (k == 0) ? primary_dev : stages[k - 1]->dev;
        std::string tmp_e;
        if (!contig_snapshot_capture_and_multicast_agx(
                static_cast<int>(k), dev, ids.data(), cand_len, lora_epoch,
                active_ss_fn(k), nullptr, 0, g, stream_fn(k), tmp_e) ||
            !contig_snapshot_sync_stream_agx(dev, stream_fn(k))) {
            all_ok = false;
        }
    }
    if (all_ok) {
        contig_prefix_trie_agx().insert_i64(ids.data(), cand_len, lora_epoch, /*image_key_hash=*/0);
    }
    return all_ok;
}

/// Reset/floor `active_mtp()` after a cold `BGEN` contiguous snapshot restore so `blk.40` never
/// attends to unrelated stale KV cells `[0..resume)` from a previous conversation.
template <typename ActiveMtpFn, typename KvaFloorsT, typename SharedKvPtr, typename QsaZeroFn, typename SharedRelFn>
inline void serve_cold_bgen_reset_mtp_agx(bool use_mtp,
                                          ActiveMtpFn&& active_mtp_fn,
                                          const strata::core::ModelGeometry& draft_g,
                                          KvaFloorsT& kva_floors,
                                          const int64_t* ids,
                                          int64_t resume,
                                          SharedKvPtr* mtp_shared_binding,
                                          QsaZeroFn&& qsa_zero_fn,
                                          SharedRelFn&& shared_rel_fn) noexcept {
    if (!use_mtp) return;
    auto& am = active_mtp_fn();
    if (mtp_shared_binding != nullptr) {
        std::string me;
        (void) am.idle(me);
        shared_rel_fn(*mtp_shared_binding, 0, nullptr);
        return;
    }
    if (am.cell_floor_enabled() && resume > 0) {
        kva_floors.note(ids, resume);
        am.set_cell_floor(resume);
    }
    qsa_zero_fn(am.device(), am.kv_state_rw(), draft_g, am.stream());
    (void) contig_snapshot_sync_stream_agx(am.device(), am.stream());
}

/// Async zero of slot `b`'s per-stage `SessionState` + `MtpDrafter` for `STRATA_SLOT_READ_COLD=1` (`rd_from == 0`).
template <typename BSlotSSVec, typename StagesVec, typename VerFn, typename MtpVec, typename ZeroFn, typename QsaZeroFn>
inline bool serve_slot_read_cold_zero_agx(
    int b,
    BSlotSSVec& bslot_ss,
    const StagesVec& stages,
    VerFn&& stage_ver_fn,
    MtpVec& slot_mtp,
    int primary_dev,
    const strata::core::ModelGeometry& g,
    const strata::core::ModelGeometry& draft_g,
    ZeroFn&& session_zero_fn,
    QsaZeroFn&& qsa_zero_fn) noexcept {
    for (size_t k = 0; k < bslot_ss.size(); ++k) {
        const int dev = (k == 0) ? primary_dev : stages[k - 1]->dev;
        session_zero_fn(dev, *bslot_ss[k][static_cast<size_t>(b)], g, stage_ver_fn(static_cast<int>(k)).stream());
    }
    if (static_cast<size_t>(b) < slot_mtp.size() && slot_mtp[static_cast<size_t>(b)]) {
        qsa_zero_fn(slot_mtp[static_cast<size_t>(b)]->device(),
                    slot_mtp[static_cast<size_t>(b)]->kv_state_rw(),
                    draft_g,
                    slot_mtp[static_cast<size_t>(b)]->stream());
    }
    return true;
}

/// Helper to build a `ConversationView` cleanly across `#ifdef STRATA_WITH_LOOP` without adding
/// preprocessor blocks inside `generate.cpp` hook sites.
template <typename ViewT, typename SrcT, typename PartT>
inline ViewT serve_park_make_view_agx(const SrcT& src, const PartT& part) {
#ifdef STRATA_WITH_LOOP
    return ViewT{src.ids, src.imgs, part, src.cvec, src.loop_key};
#else
    return ViewT{src.ids, src.imgs, part, src.cvec};
#endif
}

/// Parallel 4-way (Stage 0 + Stages 1..n_st) `conversation_snapshot_save` for
/// `STRATA_PARK_PER_DEVICE_RING=1`. Launches Stages `1..n_st` asynchronously while executing
/// Stage 0 concurrently on the calling thread, assembling `image` and `image.stage_images[0..n_st)`
/// in exact stage order (independent per-device rings guarantee zero cross-GPU lock contention).
template <typename ImageT, typename Stage0SaveFn, typename LaterSaveFn>
inline bool serve_park_all_stages_parallel_agx(size_t n_st,
                                               ImageT& image,
                                               size_t& reused_bytes,
                                               std::string& err,
                                               Stage0SaveFn&& save_stage0,
                                               LaterSaveFn&& save_later_stage) {
    struct StageRes {
        ImageT part{};
        size_t reused = 0;
        std::string err;
        bool ok = false;
    };
    std::vector<std::future<StageRes>> futs;
    futs.reserve(n_st);
    for (size_t k = 0; k < n_st; ++k) {
        futs.push_back(std::async(std::launch::async, [&, k]() -> StageRes {
            StageRes r{};
            r.ok = save_later_stage(k, r.part, r.reused, r.err);
            return r;
        }));
    }
    size_t rb0 = 0;
    std::string err0;
    bool all_ok = save_stage0(image, rb0, err0);
    if (!all_ok) err = err0.empty() ? "parallel stage 0 park failed" : err0;
    reused_bytes += rb0;
    for (size_t k = 0; k < n_st; ++k) {
        StageRes r = futs[k].get();
        reused_bytes += r.reused;
        if (!r.ok) {
            if (all_ok) err = r.err.empty() ? "parallel stage park failed" : r.err;
            all_ok = false;
        } else if (all_ok) {
            image.stage_images.push_back(std::move(r.part));
        }
    }
    return all_ok;
}

/// Parallel multi-stage `conversation_snapshot_save` for `STRATA_PARK_PER_DEVICE_RING=1`.
/// Safe ONLY when `env().park_per_device_ring` is active (independent per-device mutexes,
/// non-blocking streams, bounce buffers, and VRAM slots eliminate cross-GPU singleton thrash).
template <typename ImageT, typename StageSaveFn>
inline bool serve_park_stages_parallel_agx(size_t n_st,
                                           ImageT& image,
                                           size_t& reused_bytes,
                                           std::string& err,
                                           StageSaveFn&& save_one_stage) {
    if (n_st == 0) return true;
    struct StageRes {
        ImageT part{};
        size_t reused = 0;
        std::string err;
        bool ok = false;
    };
    std::vector<std::future<StageRes>> futs;
    futs.reserve(n_st);
    for (size_t k = 0; k < n_st; ++k) {
        futs.push_back(std::async(std::launch::async, [&, k]() -> StageRes {
            StageRes r{};
            r.ok = save_one_stage(k, r.part, r.reused, r.err);
            return r;
        }));
    }
    bool all_ok = true;
    for (size_t k = 0; k < n_st; ++k) {
        StageRes r = futs[k].get();
        reused_bytes += r.reused;
        if (!r.ok) {
            if (all_ok) err = r.err.empty() ? "parallel stage park failed" : r.err;
            all_ok = false;
        } else {
            image.stage_images.push_back(std::move(r.part));
        }
    }
    return all_ok;
}

/// Resolve prefill SM count from `STRATA_SM86_GREEN_CTX` when `STRATA_GREEN_PREFILL_SMS` is unset.
int green_resolve_prefill_sms_agx(int base_req, int primary_dev) noexcept;

/// Per-thread RAII guard suppressing device-wide `cudaDeviceSynchronize()` inside
/// `conversation_snapshot_save` when `conc-green-ctx` concurrent Green-Context `BADMIT` parks an idle
/// slot whose producer stream (`dec_stream[k]`) was already fenced onto and synced via
/// `green_pool->prefill_cs(k)`.
inline bool& park_skip_dev_sync_tls_agx() noexcept {
    static thread_local bool flag = false;
    return flag;
}

inline bool park_skip_dev_sync_active_agx() noexcept {
    return park_skip_dev_sync_tls_agx();
}

struct ScopedParkSkipDevSyncAgx {
    bool prev;
    explicit ScopedParkSkipDevSyncAgx(bool enable) noexcept
        : prev(park_skip_dev_sync_tls_agx()) {
        if (enable) park_skip_dev_sync_tls_agx() = true;
    }
    ~ScopedParkSkipDevSyncAgx() noexcept {
        park_skip_dev_sync_tls_agx() = prev;
    }
    ScopedParkSkipDevSyncAgx(const ScopedParkSkipDevSyncAgx&) = delete;
    ScopedParkSkipDevSyncAgx& operator=(const ScopedParkSkipDevSyncAgx&) = delete;
};

// =================================================================================================
// Double-Buffered IndirectSlotMapDesc[kMaxGroups][2] Single-Graph Knapsack Hooks
// (`STRATA_INDIRECT_KNAPSACK=1`, default 0 -> upstream-identical)
// =================================================================================================

bool verifier_indirect_prepare_launch_agx(
    ExtPtr<VerifierExt>& ext, const strata::core::ModelGeometry& g,
    int64_t lb, int64_t le, const std::vector<strata::core::SessionState*>& slots,
    const int* rows, int S, int hbase, bool keep_rows, bool ple_active,
    bool gdn_deferred_on, void* stream) noexcept;

void verifier_indirect_finish_launch_agx(ExtPtr<VerifierExt>& ext, bool succeeded) noexcept;

bool verifier_indirect_prepare_commit_agx(
    ExtPtr<VerifierExt>& ext, const int* rows, int S, int hbase) noexcept;

void verifier_indirect_finish_commit_agx(ExtPtr<VerifierExt>& ext) noexcept;

bool verifier_indirect_active_agx(const ExtPtr<VerifierExt>& ext) noexcept;

void verifier_indirect_dkey_agx(
    const ExtPtr<VerifierExt>& ext, std::vector<int>& dkey, int hbase, int S, bool ar_off) noexcept;

bool verifier_indirect_materialize_qsa_pools_agx(const ExtPtr<VerifierExt>& ext, void* stream) noexcept;

const strata::kernels::QsaAttnPools* verifier_indirect_row_pools_agx(
    const ExtPtr<VerifierExt>& ext, int qi_local) noexcept;

int verifier_indirect_qsa_kv_mode_agx(const ExtPtr<VerifierExt>& ext) noexcept;

bool verifier_try_indirect_ple_postops_agx(
    const ExtPtr<VerifierExt>& ext, const float* projected_key, float* hidden, const float* value,
    const float* norm_key, const float* norm_query, const float* norm_conv,
    const uint16_t* conv1d_f16, int T, float* snap_base, int tb, bool keep_rows,
    bool tree_rec, void* stream) noexcept;

bool verifier_try_indirect_gdn_prep_agx(
    const ExtPtr<VerifierExt>& ext, int gdn_local_idx, uint64_t gdn_floats, uint64_t conv_off,
    const float* qkv, const float* conv_w, float* hbuf,
    int channels, int h_k, int h_v, int n_embd, float eps,
    int tb, int te, bool keep_rows, bool run_ab,
    const float* x, const uint16_t* w_alpha, const uint16_t* w_beta,
    const float* dt, const float* ssm_a, float* gate_out, float* beta_out,
    void* stream) noexcept;

bool verifier_try_indirect_gdn_recurrence_agx(
    const ExtPtr<VerifierExt>& ext, int gdn_local_idx, uint64_t gdn_floats,
    const float* hbuf, int C, const float* gate, const float* beta,
    const float* z, const float* gamma, float eps, float* y,
    int h_k, int h_v, int n_tok, bool keep_rows, const int32_t* one_keep_dev,
    void* xq_out, void* stream) noexcept;

bool verifier_try_indirect_qsa_idx_snap_agx(
    const ExtPtr<VerifierExt>& ext, int qi_local, int64_t nQall, int64_t TS,
    float* tail_snap_b, void* stream) noexcept;

bool verifier_try_indirect_qsa_idx_append_agx(
    const ExtPtr<VerifierExt>& ext, int qi_local,
    const float* raw, const int32_t* pos, int pos_stride,
    const float* gamma, float epsilon,
    const strata::kernels::QsaShapes& s, const strata::kernels::RopeScaling& scaling,
    void* stream) noexcept;

bool verifier_try_indirect_qsa_idx_select_agx(
    const ExtPtr<VerifierExt>& ext, int qi_local,
    const float* q_idx, const int32_t* steps, int nq,
    int64_t max_blocks, int64_t cap, const strata::kernels::QsaShapes& s,
    float* scores_buf, int32_t* ids, bool& need_topk_out, void* stream) noexcept;

bool verifier_try_indirect_kv_append_q4_agx(
    const ExtPtr<VerifierExt>& ext, int qi_local, int n_tokens,
    const int32_t* steps, int step_stride,
    const float* kcur, const float* vcur, int cur_stride,
    const strata::kernels::QsaShapes& s, void* stream) noexcept;

int verifier_try_indirect_dcommit_agx(
    const ExtPtr<VerifierExt>& ext,
    const strata::core::ModelGeometry& g,
    const strata::core::WeightTable& wt,
    int64_t lb, int64_t le, int S, int hbase, int dc_rows, int max_t,
    bool has_ple, float eps,
    const strata::kernels::QsaShapes& s,
    const strata::kernels::RopeScaling& rope_sc,
    const float* dc_qkv, const float* dc_h, const float* dc_gate,
    const float* dc_beta, const float* dc_idx, const float* dc_hist,
    const float* tail_snap_b, int32_t* commitd, const int32_t* m_commitd,
    void* stream, std::string& err) noexcept;

}  // namespace strata::agx

// Included after namespace strata::agx declarations (conv_nvme_persist_enabled_agx, etc.)
// to avoid a circular include via conversation_spill.hpp -> nvme_delta_v2.hpp.
#include "strata/agx/async_park_pipeline.hpp"

#else  // !STRATA_AGX_EXT

#include <cstdint>

namespace strata::agx {

template <typename ExtT>
inline bool verifier_try_wait_unpack_handoff_agx(
    const ExtT&, const uint32_t*, uint32_t, uint32_t*, uint64_t,
    const void*, int64_t, int, int64_t, int64_t,
    float*, float*, float*, void*) noexcept {
    return false;
}

inline int green_resolve_prefill_sms_agx(int base_req, int) noexcept {
    return base_req;
}

}  // namespace strata::agx

#endif  // STRATA_AGX_EXT
