// include/strata/agx/dispatch_prefill.hpp - Razor-thin C++ dispatch declarations for Lane A sidecars.
//
// Upstream prefill files (`moe_fused_iq.cu`, `gemm.cu`, `kernels.cu`, `prefill.cpp`) call ONLY
// these functions via 1-to-3-line `// AGX-HOOK:<id>` macros. When `STRATA_AGX_EXT` is undefined
// (e.g., default `flash_next` builds), every hook compiles out to 0 bytes / 0 symbols.
#pragma once

#include "strata/agx/hooks.hpp"
#include "strata/agx/env_prefill.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>

namespace strata::prefill {
class Gemm;
class Prefill;
namespace fused {
struct Batch;
struct WideBatch;
struct NativeGeom;
}  // namespace fused
}  // namespace strata::prefill

namespace strata::agx::prefill {

#ifdef STRATA_AGX_EXT

// ============================================================================
// 1. MoE Prefill Sidecars (`moe_prefill_dm16_agx.cu`, `moe_prefill_i8_2cta_agx.cu`)
// ============================================================================

/// Sets per-thread FP16 activation / H-buffer context before `fused::experts_native`.
void set_moe_f16a_context(const void* x16, size_t h_bytes, int64_t n_tok, void* stream) noexcept;

/// Clears per-thread FP16 activation context after a layer's MoE launches finish.
void clear_moe_f16a_context() noexcept;

/// RAII scope guard pairing `set_moe_f16a_context` and `clear_moe_f16a_context`.
struct MoeF16aContextGuard {
    MoeF16aContextGuard(const void* x16, size_t h_bytes, int64_t n_tok, void* stream) noexcept {
        set_moe_f16a_context(x16, h_bytes, n_tok, stream);
    }
    ~MoeF16aContextGuard() noexcept { clear_moe_f16a_context(); }
    MoeF16aContextGuard(const MoeF16aContextGuard&) = delete;
    MoeF16aContextGuard& operator=(const MoeF16aContextGuard&) = delete;
};

/// Returns true if an active Lane A MoE sidecar covers `(gu_type, d_type)` on the current device.
bool moe_native_supported(int gu_type, int d_type) noexcept;

/// Returns true if an active Lane A MoE sidecar requires the WideBatch path (`native_wide()`).
bool moe_native_wide() noexcept;

/// Returns true if the active Lane A MoE sidecar can accept `(gu_type, d_type)` for `n_tok` tokens.
bool moe_kscalar_prefill_t_ok(int gu_type, int d_type, int64_t n_tok) noexcept;

/// Returns true when the next `experts_native` call will consume FP16 `x16` directly via E4M3_ASYNC / I8TC.
bool moe_f16a_will_use_async(int gu_type, int d_type, int64_t n_rows, size_t h_bytes,
                             const void* x16, const void* xa) noexcept;

/// Returns minimum H scratch size (in 32-bit floats) needed by active E4M3_ASYNC / IQ1_M FP16-H paths.
size_t moe_extra_h_f16_floats(size_t T, int64_t K, int64_t kFF) noexcept;

/// Dispatches `experts_native(Batch, ...)` to E4M3_ASYNC DM16 (`sm_89+`) or unified `sm_80+` I8TC.
/// Writes `*dm16_used_out = true` when FP16 down output was emitted. Returns true if handled.
bool try_experts_native_batch(const strata::prefill::fused::Batch& b,
                              const strata::prefill::fused::NativeGeom& g,
                              int n_expert, int64_t n, const void* scratch, const void* xa,
                              const int32_t* src, void* ha, float* dm, void* stream,
                              bool want_dm16, bool* dm16_used_out);

/// Dispatches `experts_native(WideBatch, ...)` to E4M3_ASYNC DM16 (`sm_89+`) or unified `sm_80+` I8TC.
/// Writes `*dm16_used_out = true` when FP16 down output was emitted. Returns true if handled.
bool try_experts_native_wide(const strata::prefill::fused::WideBatch& b,
                             const strata::prefill::fused::NativeGeom& g,
                             int n_expert, int64_t n, const void* scratch, const void* xa,
                             const int32_t* src, void* ha, float* dm, void* stream,
                             bool want_dm16, bool* dm16_used_out);

// Sub-dispatchers implemented in their dedicated -rdc=false TUs:
bool try_moe_e4m3_async_dm16_wide(const strata::prefill::fused::WideBatch& b,
                                  const strata::prefill::fused::NativeGeom& g,
                                  int n_expert, int64_t n, const void* scratch, const void* xa,
                                  const int32_t* src, void* ha, float* dm, void* stream,
                                  bool want_dm16, bool* dm16_used_out);
bool moe_e4m3_async_supported(int gu_type, int d_type) noexcept;
bool moe_e4m3_async_wide_ready() noexcept;

bool try_moe_i8tc_wide(const strata::prefill::fused::WideBatch& b,
                       const strata::prefill::fused::NativeGeom& g,
                       int n_expert, int64_t n, const void* scratch, const void* xa,
                       const int32_t* src, void* ha, float* dm, void* stream);
bool moe_i8tc_supported(int gu_type, int d_type) noexcept;
bool moe_i8tc_wide_ready() noexcept;

// ============================================================================
// 2. Dense GEMM Sidecar (`gemm_fp8_e4m3_agx.cu`)
//    FUSED_SCALE_EPILOGUE + SHEXP_IMMA + W8I8_KGRP=1/2 (K_GRP=128) + Ada FP8 Cache (W8_SAFE=3) + sm_86 guard
// ============================================================================

/// Releases all per-`Gemm*` AGX device buffers and cuBLASLt handles on `Gemm::~Gemm()`.
void gemm_destroy(const void* gemm_key) noexcept;

/// Invalidates AGX quantized X-activation cache for `gemm_key` (called from `Gemm::invalidate_x_cache()`).
void gemm_invalidate_x(const void* gemm_key) noexcept;

/// Updates workspace binding for `gemm_key` (called from `Gemm::rebind()`).
void gemm_rebind(const void* gemm_key, uint16_t* scratch, int64_t scratch_elems,
                 void* workspace, size_t ws_bytes) noexcept;

/// Checks whether `act_write_epoch(stream)` advanced since the last `Gemm::native()` call on `gemm_key`.
/// Returns true if upstream `Gemm::invalidate_x_cache()` should also be invoked (B-05a 11-site fix).
bool gemm_check_and_sync_act_epoch(const void* gemm_key, const void* stream) noexcept;

/// Dispatches `Gemm::native(...)` to W8I8_KGRP (128/32/256), SHEXP_IMMA, FUSED_SCALE_EPILOGUE,
/// or Ada sm_89 FP8 E4M3 dense cache (strictly refused on sm_86). Returns true if handled.
bool try_gemm_native(const void* gemm_key, void* cublas_handle, void* stream,
                     uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes,
                     const uint16_t* X, int ggml_type, const void* W_blocks, float* Y,
                     int64_t T, int64_t N, int64_t K, int64_t ldy, float beta, int64_t ldx);

/// Emits BF16 output (`Y_bf16`) from `FUSED_SCALE_EPILOGUE` INT8 TC dense GEMM for `GDN_BF16OUT` (T >= 256).
bool try_gemm_native_i8_bf16_out(const void* gemm_key, void* stream,
                                 uint16_t* scratch, int64_t scratch_elems,
                                 const uint16_t* X, int ggml_type, const void* W_blocks,
                                 uint16_t* Y_bf16, int64_t T, int64_t N, int64_t K);

/// Direct single-call entrypoints for unit / parity tests.
bool launch_i8_gemm_fused_scale_epilogue_agx(const int8_t* X_i8, const float* scale_x,
                                             const int8_t* W_i8, const float* scale_w,
                                             float* Y, int64_t T, int64_t N, int64_t K,
                                             int64_t ldy, float beta, void* stream);
bool launch_i8_gemm_kgrp128_agx(const uint16_t* X_f16, const int8_t* W_i8, const float* scale_w_grp,
                                float* Y, int64_t T, int64_t N, int64_t K,
                                int64_t ldy, float beta, void* stream);
bool launch_i8_gemm_kgrp256_agx(const uint16_t* X_f16, const int8_t* W_i8, const float* scale_w_grp,
                                float* Y, int64_t T, int64_t N, int64_t K,
                                int64_t ldy, float beta, void* stream);
bool launch_i8_gemm_kgrp32_q8_agx(const uint16_t* X_f16, const void* W_q8_0,
                                  float* Y, int64_t T, int64_t N, int64_t K,
                                  int64_t ldy, float beta, void* stream);

// ============================================================================
// 3. GDN Sidecar (`gdn_kgrp128_agx.cu`)
//    NP<3 skip + GDN_TC_NP=2 + vec128 prep_conv + GDN_BF16OUT (T>=256 clamped)
// ============================================================================

/// Returns true if the AGX fused GDN TC vec128 + BF16OUT path is ready on the current device for `T`.
bool gdn_conv_recurrence_fused_bf16_ready(const void* qkv, const void* conv_w, const void* hbuf,
                                          const void* state, const void* y, int64_t T) noexcept;

/// Dispatches `gdn_conv_recurrence_fused(...)` to AGX vec128 `NP<3` skip / `GDN_TC_NP=2` / `GDN_BF16OUT`.
/// Enforces `T >= 256` clamp on `want_y_f16` and `eff_np` so `T < 256` remains 0-ULP FP32 NP=3.
bool try_gdn_conv_recurrence_fused(float* history, const float* qkv, const float* conv_w,
                                   float* hbuf, float* state, const float* gate, const float* beta,
                                   const float* z, const float* gamma, float eps, float l2eps,
                                   float* y, uint16_t* y16, int64_t T, void* stream, int64_t ld16,
                                   bool* out_bf16, int64_t qkv_ld, int64_t z_ld,
                                   bool qkv_bf16, bool z_bf16);

// ============================================================================
// 4. Hyper-Connection vec128 Write & Exact FP64 Prefill Router (`hc_wide_fused_agx.cu`)
// ============================================================================

/// Decoupled `vec128` HC write + norm (`STRATA_HC_VEC128_WRITE=1`, `0` spills). Returns true if handled.
bool try_gr_write_norm_rs_vec128(float* R, const float* bo, const float* inj, int64_t inj_ld,
                                 const float* w_norm_next, float eps, float* rs, uint16_t* xn16,
                                 int64_t T, void* stream, uint16_t* xn16_lo, int64_t ldx,
                                 bool f16img, bool r16);

/// Decoupled `vec128` HC write + norm + next-half inject. Returns true if handled.
bool try_gr_write_norm_rs_inject_vec128(float* R, const float* bo, const float* inj, int64_t inj_ld,
                                        const float* w_norm_next, const uint16_t* w_inj_next,
                                        float eps, float* rs, uint16_t* xn16, float* inj_next_out,
                                        int64_t T, void* stream, uint16_t* xn16_lo, int64_t ldx,
                                        bool f16img, bool r16);

/// Decoupled `vec128` fused MoE combine (FP32 or DM16) + HC write + norm [+ optional inject].
bool try_gr_combine_write_norm_rs_vec128(float* R, const float* Dm, const int32_t* slot,
                                         const float* w, const float* shared, const float* sg,
                                         const float* inj, int64_t inj_ld, const float* w_norm_next,
                                         const uint16_t* w_inj_next, float eps, float* rs,
                                         uint16_t* xn16, float* inj_next_out, int64_t T,
                                         void* stream, uint16_t* xn16_lo, int64_t ldx,
                                         bool f16img, bool dm16, bool r16);

/// Exact FP64 warp softmax + monotone-bracket reduction + FP64 renorm for prefill `route()` (B-05b, KL=0.0).
bool try_route_exact_fp64(const float* logits, int32_t* ids, float* weights,
                          int64_t T, int64_t n_expert, void* stream, int64_t ld);

/// Additive MoE combine helper (`acc += sum_k w * Dm[slot]`, `COMBINE_GR_FUSE` / parity tests).
void moe_combine_add_agx(const float* Dm, const int32_t* slot, const float* w,
                         float* acc, int64_t T, void* stream);

// ============================================================================
// 5. Prefill Host Orchestration Sidecar (`engine/src/agx/core/prefill_agx.cpp`)
//    `PF_ASYNC_PP4` staged prefill + GDN BF16OUT QKV/Z helper + lifecycle cleanup
// ============================================================================

/// Destroys per-`Prefill*` AGX streams/events on `Prefill::~Prefill()`.
void prefill_destroy(const void* prefill_key) noexcept;

/// Attempts BF16-output QKV and Z projections for `GDN_BF16OUT` (strictly clamped to `T >= 256`).
void try_gdn_bf16out_qkvz(const void* gemm_key, void* stream, uint16_t* scratch, int64_t scratch_elems,
                          bool f16_io, bool kva_state_only, bool kva_gdn_norm, bool loop_on,
                          int64_t T, int64_t C, int64_t ZV, int64_t N,
                          const uint16_t* mixed_h, int wqkv_type, const void* wqkv_data,
                          int wg_type, const void* wg_data,
                          float* qkv_buf, float* z_buf, const void* conv_w,
                          const void* hbuf, const void* state, const void* y_buf,
                          bool& qkv_is_bf16, bool& z_is_bf16);

/// Resolves effective PP4 micro-chunk size (`STRATA_QWEN4_PF_MICRO_CHUNK`) for a stage-0 run.
/// Returns `chunk_size` unchanged when disabled or incompatible with `fused_bufs`.
int64_t resolve_pp4_micro_chunk(int64_t n, int64_t chunk_size, bool is_first, bool has_next,
                                bool fused_bufs, int64_t stream_all_min_tok, int64_t tail_room_tok) noexcept;

/// Async PP4 stage receive (`STRATA_QWEN4_PF_ASYNC_PP4=1`): uploads handed-in residual rows
/// on a dedicated non-blocking H2D side stream and joins via event wait on `compute_stream`.
/// Returns true if handled (sets `err` and returns true with `ok_out=false` on CUDA error).
bool try_async_pp4_recv(const void* prefill_key, int device, void* compute_stream,
                        float* dst_R, const float* hand_in, const void* hand_ev,
                        int hand_pieces, int64_t c0, int64_t T, int64_t n, int64_t D,
                        bool& ok_out, std::string& err);

/// Async PP4 stage send (`STRATA_QWEN4_PF_ASYNC_PP4=1`): launches non-blocking D2H (or partial-P2P)
/// handoff into pinned host slot `h` without host-blocking `cudaStreamSynchronize(compute_stream)`
/// when `!sync_needed`. Sets `out_ev` to the D2H completion event handed to `next_key`.
bool try_async_pp4_send(const void* prefill_key, const void* next_key,
                        int src_device, int dst_device, void* compute_stream,
                        const float* src_R, float* dst_R_peer, float* host_slot,
                        int64_t T, int64_t D, bool sync_needed,
                        const void*& out_ev, bool& used_p2p, bool& ok_out, std::string& err);

// ============================================================================
// 6. Layer-Major BADMIT Batched Dense Projections & Super-Chunk Tail Balancer
// ============================================================================

inline bool lm_batch_dense_projs_on() noexcept {
    return flags().lm_batch_dense_projs;
}

inline bool lm_stage_r_vram_on() noexcept {
    return flags().lm_stage_r_vram;
}

/// Computes a balanced super-chunk cap for multi-stage `run_multi` cohorts (`BADMIT`) so
/// pipeline stages overlap instead of serializing 1 super-chunk across all stages, while
/// avoiding `<256`-token trailing super-chunks that drop off fused MoE paths.
/// Returns `0` when single-stage, short (`<= 256`), or `STRATA_LM_BATCH_DENSE_PROJS` is off.
inline int64_t lm_batch_max_super(const int64_t* seg_lens, size_t n_segs, int64_t total,
                                  int64_t n_stages, int64_t min_stage_t) noexcept {
    if (!lm_batch_dense_projs_on() || n_stages <= 1 || total <= 256 || min_stage_t <= 0 || n_segs == 0 || !seg_lens)
        return 0;
    int64_t max_super = 0;
    if (n_segs >= 4) {
        const int64_t cap_hi = std::min<int64_t>(min_stage_t, 1024);
        const int64_t cap_lo = std::min<int64_t>(256, cap_hi);
        const int64_t pair_cap = std::min<int64_t>(cap_hi, total / 2);
        int64_t max_seg = 0, max_pair = 0;
        for (size_t i = 0; i < n_segs; ++i) {
            if (seg_lens[i] <= cap_hi / 2) max_seg = std::max(max_seg, seg_lens[i]);
            if (i + 1 < n_segs) {
                const int64_t pr = seg_lens[i] + seg_lens[i + 1];
                if (pr <= pair_cap) max_pair = std::max(max_pair, pr);
            }
        }
        const int64_t target = std::max<int64_t>((total + n_stages - 1) / n_stages,
                                                 std::max<int64_t>(max_pair, std::max<int64_t>(cap_lo, max_seg)));
        max_super = std::min<int64_t>(std::clamp<int64_t>(target, cap_lo, cap_hi), total);
    } else {
        int64_t max_seg = 0;
        for (size_t i = 0; i < n_segs; ++i)
            if (seg_lens[i] <= 512) max_seg = std::max(max_seg, seg_lens[i]);
        max_super = std::clamp<int64_t>(std::max<int64_t>((total + 3) / 4, std::max<int64_t>(256, max_seg)), 256, 512);
        max_super = std::min<int64_t>(max_super, total);
    }
    if (max_super > 0 && max_super < total) {
        const int64_t cap_hi = std::min<int64_t>(total, std::min<int64_t>(min_stage_t, 1024));
        auto sim_pack = [&](int64_t S_try) -> std::pair<int64_t, int64_t> {
            int64_t n_sup = 0, min_sup = total, cur_rows = 0;
            for (size_t i = 0; i < n_segs; ++i) {
                for (int64_t p0 = 0; p0 < seg_lens[i]; ) {
                    const int64_t piece = std::min(S_try, seg_lens[i] - p0);
                    if (cur_rows > 0 && cur_rows + piece > S_try) {
                        ++n_sup;
                        min_sup = std::min(min_sup, cur_rows);
                        cur_rows = 0;
                    }
                    cur_rows += piece;
                    p0 += piece;
                }
            }
            if (cur_rows > 0) {
                ++n_sup;
                min_sup = std::min(min_sup, cur_rows);
            }
            return {n_sup, min_sup};
        };
        const auto base_p = sim_pack(max_super);
        if (base_p.second < 256) {
            int64_t best_s = max_super;
            int64_t best_n = base_p.first;
            int64_t best_min = base_p.second;
            auto consider = [&](int64_t cand) {
                if (cand < 128 || cand > cap_hi) return;
                const auto p = sim_pack(cand);
                const bool cand_ok = p.second >= 256;
                const bool best_ok = best_min >= 256;
                if (cand_ok && !best_ok) {
                    best_s = cand; best_n = p.first; best_min = p.second;
                } else if (cand_ok && best_ok) {
                    if (p.first > best_n || (p.first == best_n && cand < best_s)) {
                        best_s = cand; best_n = p.first; best_min = p.second;
                    }
                } else if (!best_ok && p.second > best_min) {
                    best_s = cand; best_n = p.first; best_min = p.second;
                }
            };
            for (int64_t k = std::min<int64_t>(base_p.first, 8); k >= 1; --k)
                consider((total + k - 1) / k);
            for (int64_t cand = ((max_super + 63) / 64) * 64; cand <= cap_hi; cand += 64)
                consider(cand);
            consider(cap_hi);
            max_super = best_s;
        }
    }
    return max_super;
}

#else

inline void set_moe_f16a_context(const void*, size_t, int64_t, void*) noexcept {}
inline void clear_moe_f16a_context() noexcept {}
struct MoeF16aContextGuard {
    MoeF16aContextGuard(const void*, size_t, int64_t, void*) noexcept {}
};
inline bool moe_native_supported(int, int) noexcept { return false; }
inline bool moe_native_wide() noexcept { return false; }
inline bool moe_kscalar_prefill_t_ok(int, int, int64_t) noexcept { return true; }
inline bool moe_f16a_will_use_async(int, int, int64_t, size_t, const void*, const void*) noexcept { return false; }
inline size_t moe_extra_h_f16_floats(size_t, int64_t, int64_t) noexcept { return 0; }
inline void gemm_destroy(const void*) noexcept {}
inline void gemm_invalidate_x(const void*) noexcept {}
inline void gemm_rebind(const void*, uint16_t*, int64_t, void*, size_t) noexcept {}
inline bool gemm_check_and_sync_act_epoch(const void*, const void*) noexcept { return false; }
inline bool gdn_conv_recurrence_fused_bf16_ready(const void*, const void*, const void*, const void*, const void*, int64_t) noexcept { return false; }
inline void prefill_destroy(const void*) noexcept {}
inline int64_t resolve_pp4_micro_chunk(int64_t, int64_t chunk_size, bool, bool, bool, int64_t, int64_t) noexcept {
    return chunk_size;
}
inline bool lm_batch_dense_projs_on() noexcept { return false; }
inline bool lm_stage_r_vram_on() noexcept { return false; }
inline int64_t lm_batch_max_super(const int64_t*, size_t, int64_t, int64_t, int64_t) noexcept { return 0; }

#endif  // STRATA_AGX_EXT

}  // namespace strata::agx::prefill
