#pragma once
// include/strata/agx/cuda/moe_wide_tc_agx.hpp - Unified dispatch declarations for
// Strata-AGX high-occupancy INT8 Tensor Core MoE prefill (4W x 2T BM=64 BN=64 BK=256),
// wide T<=32 fused shared-expert TC, wide 256-expert fused router+plan, 0-reg-spill exact
// Q6_K/Q8_0 dense MMVQ, and 2-CTA/SM T=17..32 exact dense kernels.
//
// All entry points are opt-in (default=0 -> returns false -> upstream-identical).

#include "strata/agx/cuda/moe_prefill_types.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::agx {
namespace cuda {
struct VerifyMoeTruncDesc;
}  // namespace cuda

/// Launches 0-reg-spill 0-ULP exact Q6_K (K=2048, T=9..32, RPW=2) and Q8_0 swizzled
/// (T=17..32 / KMODE=0) dense MMVQ kernels (STRATA_DENSE_Q6K_NOSPILL=1).
bool try_dense_exact_nospill_cuda_agx(int ggml_type,
                                      const void* weights,
                                      const void* x_q8_1,
                                      float* y,
                                      int n_in, int n_out, int T,
                                      void* stream,
                                      bool force_enable = false) noexcept;

/// Launches single-launch 65/129-CTA 0-ULP fused 256-expert BF16 router GEMV (+ aux shared-expert
/// gate) + redux.sync Top-8 + optional coherent in-kernel VerifyMoeTruncDesc pad/tau mask +
/// exact deterministic all-resident plan for n_tok in 1..32 (STRATA_ROUTER_FUSED_WIDE=1).
bool try_router_gemv_and_plan_wide_agx(const float* x, int64_t ldx,
                                       const uint16_t* w_router, float* logits, int64_t ldy,
                                       const uint16_t* w_aux, float* y_aux, int64_t ldy_aux,
                                       int32_t* ids, float* weights,
                                       int n_tok, bool want_plan,
                                       const int32_t* res, const uint8_t* cache_base,
                                       const unsigned long long* slot_off, long long blob,
                                       int32_t* pl, long long capx,
                                       volatile uint32_t* plan_err,
                                       uint32_t* ctr, void* stream,
                                       const int32_t* row_copy_from = nullptr,
                                       bool fast_math = false,
                                       bool force_enable = false,
                                       const cuda::VerifyMoeTruncDesc* m_trunc = nullptr,
                                       int tb = 0,
                                       int32_t* ids_window_base = nullptr,
                                       int cta_rows = 0) noexcept;

namespace cuda {

/// Returns true if the 4W x 2T (BM=64, BN=64, BK=256) cp.async.cg MoE prefill kernel
/// covers `(gu_type, d_type)` and is ready on the current sm_80+ device.
bool moe_prefill_kscalar_v3_supported_agx(int gu_type, int d_type, bool force_enable = false) noexcept;

/// Stage-level and combined 4W x 2T (BM=64, BN=64, BK=256) 16B-aligned cp.async.cg W_raw
/// MoE prefill dispatch (STRATA_PF_MOE_KSCALAR_V3=1), plus opt-in 2-stage <=48 KiB 2-CTA/SM
/// BN=128 heavy-expert path (cnt > 64, STRATA_PF_MOE_KSCALAR_V3_BN128=1) and streaming m.Dm
/// stores (STRATA_PF_MOE_DM_CS=1).
bool try_moe_prefill_kscalar_v3_gu_stage_agx(const AgxMoeNativeArgs& args) noexcept;
bool try_moe_prefill_kscalar_v3_down_stage_agx(const AgxMoeNativeArgs& args, bool use_dm16) noexcept;
bool try_moe_prefill_kscalar_v3_native_agx(const AgxMoeNativeArgs& args, bool force_enable = false) noexcept;

/// L2-hot-arena Slice 3: 2P/8C (320T, 2 CTAs/SM fail-closed, <= 42.5 KiB SMEM) Warp-Specialized INT8 TC
/// MoE prefill forked strictly from kscalar_v3 across all 4 quant types (IQ4_XS, Q4_K, Q3_K, Q2_K).
/// Enabled strictly via dedicated STRATA_PF_MOE_WS=1 (default 0; never collides with kscalar_v3 mode 2/3).
bool moe_prefill_ws_supported_agx(int gu_type, int d_type, bool force_enable = false) noexcept;
int  moe_prefill_ws_occ_for_agx(int quant_type) noexcept;
bool try_moe_prefill_ws_gu_stage_agx(const AgxMoeNativeArgs& args) noexcept;
bool try_moe_prefill_ws_down_stage_agx(const AgxMoeNativeArgs& args, bool use_dm16) noexcept;
bool try_moe_prefill_ws_native_agx(const AgxMoeNativeArgs& args, bool force_enable = false) noexcept;

/// Explicit BN=128 / dm_cs direct stage & combined entries (for parity tests and opt-in dispatch).
bool try_moe_prefill_kscalar_v3_bn128_gu_stage_agx(const AgxMoeNativeArgs& args) noexcept;
bool try_moe_prefill_kscalar_v3_bn128_down_stage_agx(const AgxMoeNativeArgs& args, bool use_dm16, bool dm_cs) noexcept;
bool try_moe_prefill_kscalar_v3_bn128_native_agx(const AgxMoeNativeArgs& args, bool force_bn128, bool dm_cs) noexcept;
int moe_prefill_kscalar_v3_bn128_occ_agx(int wt) noexcept;
size_t moe_prefill_kscalar_v3_bn128_smem_agx(int wt) noexcept;

/// prefill-v4 Stage 1A: 3-bucket dynamic work-stealing INT8 TC MoE prefill (Bucket 0 BN=128,
/// Bucket 1 BN=64, Bucket 2 BM=64 BN=32 split-K over K=128; IQ4_XS-only double-buffered a_nxt[4],
/// 2x64 streamed Down epilogue, cudaMemsetAsync atomic work-stealer, 0 B ptxas reg-spills on sm_86/sm_89).
/// Enabled via STRATA_PF_MOE_KSCALAR_V3=3 (or STRATA_PF_MOE_KSCALAR_V4=1; default 0).
bool moe_prefill_kscalar_v4_supported_agx(int gu_type, int d_type, bool force_enable = false) noexcept;
bool try_moe_prefill_kscalar_v4_gu_stage_agx(const AgxMoeNativeArgs& args) noexcept;
bool try_moe_prefill_kscalar_v4_down_stage_agx(const AgxMoeNativeArgs& args, bool use_dm16) noexcept;
bool try_moe_prefill_kscalar_v4_native_agx(const AgxMoeNativeArgs& args, bool force_enable = false) noexcept;

/// Launches 2-launch 0-ULP Q8_0 INT8 Tensor Core fused shared expert (Gate+Up+SwiGLU->Q8_1
/// + Down) for T=1..32 with TW=1, NTILES=2 (BN=16 -> 1 pass T<=16, 2 passes T=17..32)
/// when STRATA_MOE_SH9_W32=1|2 and pre-quantized x_q8_1 is ready.
bool try_moe_sh9_w32_agx(int n_tok,
                         const void* x_q8_1,
                         const void* sh_gate_q8,
                         const void* sh_up_q8,
                         const void* sh_down_q8,
                         void* sh_hq_q8_1,
                         float* sh_out,
                         int n_embd,
                         int n_ff,
                         void* stream) noexcept;

/// Pre-warms PreferredSharedMemoryCarveout=100 for T=17..32 2-CTA/SM dense kernels strictly
/// outside CUDA Graph capture (once per device, guarded by STRATA_T32_DENSE_2CTA=1).
void prewarm_t32_dense_2cta_carveout(int dev) noexcept;

/// Launches 2-CTA/SM (__launch_bounds__(512, 2), <=64 regs, 0 B ptxas reg-spills) 0-ULP Q8_0 multi-matrix
/// T=17..32 exact dense kernel (STRATA_T32_DENSE_2CTA=1).
bool try_t32_dense_2cta_q8_multi_agx(bool eligible_gate,
                                     const void* x_q8_1, int n_in, int ncols,
                                     const void* w0, float* y0, int n0,
                                     const void* w1, float* y1, int n1,
                                     const void* w2, float* y2, int n2,
                                     void* stream) noexcept;

/// Launches 2-CTA/SM (__launch_bounds__(512, 2), <=64 regs, 0 B ptxas reg-spills) 0-ULP Q6_K single-matrix
/// T=17..32 exact dense kernel (STRATA_T32_DENSE_2CTA=1).
bool try_t32_dense_2cta_q6_single_agx(bool eligible_gate,
                                      const void* weights,
                                      const void* x_q8_1,
                                      float* y,
                                      int n_in, int n_out, int ncols,
                                      void* stream) noexcept;

/// Compact inline hook wrappers keeping upstream verify.cpp / dense_i8_tc.cu seams <= 4 lines.
inline bool dispatch_router_fused_wide_hook(int64_t ne, int64_t k, int64_t n_embd, int n_tok,
                                            bool want_plan, bool fast_math,
                                            const float* x, const uint16_t* w, float* logits,
                                            const uint16_t* w_aux, float* y_aux,
                                            int32_t* ids, float* weights,
                                            const int32_t* res, const uint8_t* cache_base,
                                            const unsigned long long* slot_off, long long blob,
                                            int32_t* pl_slot, int64_t plan_i32, long long capx,
                                            volatile uint32_t* plan_err, void* stream,
                                            bool& sg_ready_out, bool& plan_fused_out,
                                            const VerifyMoeTruncDesc* m_trunc = nullptr,
                                            int tb = 0, int32_t* ids_window_base = nullptr,
                                            bool* trunc_applied_out = nullptr) noexcept {
    if (trunc_applied_out != nullptr) *trunc_applied_out = false;
    if (ne != 256 || k != 8 || n_embd != 2048 || n_tok < 1 || n_tok > 32) return false;
    uint32_t* ctr = reinterpret_cast<uint32_t*>(pl_slot + plan_i32);
    if (!strata::agx::try_router_gemv_and_plan_wide_agx(
            x, n_embd, w, logits, ne,
            w_aux, w_aux ? y_aux : nullptr, 1,
            ids, weights, n_tok, want_plan,
            want_plan ? res : nullptr, cache_base, slot_off, blob,
            pl_slot, capx, plan_err, ctr, stream,
            nullptr, fast_math, false,
            m_trunc, tb, ids_window_base, 0)) {
        return false;
    }
    sg_ready_out = (w_aux != nullptr);
    plan_fused_out = want_plan;
    if (trunc_applied_out != nullptr) *trunc_applied_out = (m_trunc != nullptr);
    return true;
}

inline bool dispatch_moe_sh9_w32_hook(int n_tok, const void* x_q8_1,
                                      int gate_type, const void* gate_data,
                                      int up_type, const void* up_data,
                                      int down_type, const void* down_data,
                                      void* sh_hq_q8_1, float* sh_out,
                                      int n_embd, int n_ff, void* stream) noexcept {
    if (gate_type != 8 || up_type != 8 || down_type != 8) return false;
    if (!x_q8_1 || !gate_data || !up_data || !down_data || !sh_hq_q8_1 || !sh_out) return false;
    return try_moe_sh9_w32_agx(n_tok, x_q8_1, gate_data, up_data, down_data,
                               sh_hq_q8_1, sh_out, n_embd, n_ff, stream);
}

}  // namespace cuda
}  // namespace strata::agx
