#pragma once
// include/strata/agx/l2_hot_kernels_agx.hpp - Zero-Arena L2::evict_last + 128-SM Saturated
// 0.0-ULP Sidecar Kernels for Shared Expert & Router (`STRATA_L2_EVICT_LAST_HOT=1`, default 0).
//
// All kernels emit sm_80+ `createpolicy.fractional.L2::evict_last.b64` (`UMOV UR*, 0x14f00000`) +
// `ld.global.nc.L2::cache_hint` on static read-only weights ONLY (never `.nc` on peer-written RX
// buffers, never policy hints on `cp.async.cg`), use host-guarded `uint32_t` inner-loop byte
// offsets stripping `IMAD.WIDE`, compile with 0 B ptxas reg-spills on sm_86 & sm_89, and preserve
// literal `memcmp == 0` (0.0-ULP) parity against their real upstream counterparts.

#include <cstdint>

namespace strata::agx::cuda {

/// 1. T-tiled (NTILES=1, 8 tok/CTA in blockIdx.y) + fused `+1` w_aux CTA BF16 TC Router + Aux GEMV
///    for `n_tok >= 9`: launches 34/51/68 CTAs instead of 16+1, eliminates the standalone 1-CTA w_aux
///    launch, emits L2::evict_last on w/w_aux, and matches upstream `bf16_gemv_fp32_mmvf_multi_aux`
///    (TC router + 256-thread ascending-pair aux) bit-for-bit (`memcmp == 0`).
bool try_bf16_router_aux_tc_l2hot_agx(
    const float* x, int64_t ldx,
    const uint16_t* w, float* y, int64_t ldy,
    const uint16_t* w_aux, float* y_aux, int64_t ldy_aux,
    int64_t n_in, int64_t n_out, int n_tok, void* stream) noexcept;

/// 2 & 3. L2::evict_last + uint32_t-offset Shared Expert Q8_0 Swap-AB INT8 TC pair:
///   - `sh_gu_swiglu_q8_tc_w64_l2hot_agx`: keeps 32-row fused Q8_1 quantizer geometry w/ L2::evict_last.
///   - `sh_down_q8_tc_w64_l2hot_agx`: splits 64 -> 32 rows/CTA (2 warps = 64T, __launch_bounds__(64, 6))
///     for 128/192/256 CTAs (100% of sm_89 even at T=9..16) + half SMEM + L2::evict_last (`memcmp == 0`).
bool try_sh_w64_tc_l2hot_agx(
    const uint8_t* w_gate, const uint8_t* w_up, const uint8_t* w_down,
    const void* x_q8_1, void* hq_dst,
    const float* x_f32, const uint16_t* gate_inp_bf16, float* g_out, float* out,
    int n_embd, int n_ff, int n_tok, bool do_gate, void* stream) noexcept;

/// 4. L2::evict_last + uint32_t-offset 65-CTA Fused Router GEMV (+ aux) + Top-8 (+ optional all-resident
///    plan) for `n_tok in {1, 5, 6, 7, 8}` (`memcmp == 0` vs upstream `router_gemv_and_plan_256x8`).
bool try_router_gemv_and_plan_256x8_l2hot_agx(
    const float* x, int64_t ldx, const uint16_t* w, float* logits, int64_t ldy,
    const uint16_t* w_aux, float* y_aux, int64_t ldy_aux,
    int32_t* ids, float* weights, int n_tok, bool do_plan, bool fast_math,
    const int32_t* res_layer, const uint8_t* cache_base,
    const unsigned long long* slot_off, long long blob, int32_t* plan,
    long long capx, uint32_t* plan_err, uint32_t* ctr, void* stream) noexcept;

}  // namespace strata::agx::cuda
