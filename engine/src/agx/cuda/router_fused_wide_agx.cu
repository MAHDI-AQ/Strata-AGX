// src/agx/cuda/router_fused_wide_agx.cu - Single-launch 65-CTA 0.000000-ULP BF16 router GEMV + aux +
// sm_80+ redux.sync Top-8 + deterministic O(1)-rank all-resident plan for n=1..32
// (STRATA_ROUTER_FUSED_WIDE=1, default 0).
//
// Compiled WITHOUT --use_fast_math so both FAST_MATH=false (IEEE expf / __fdiv_rn) and FAST_MATH=true
// (explicit PTX .ftz + __expf + div.full.ftz.f32) match verify_kernels.cu (router_gemv_and_plan_256x8
// and native_router_topk_logits) to 0.0 ULP with 0 STACK/LOCAL spills:
//   - Phase 1 (64 router CTAs R=4 + 1 optional aux CTA): preloads BF16 weights ONCE into registers and
//     tiles over 8-token chunks (acc[4][8] = 32 floats -> <= 64 regs, 0 spills, 0 extra weight reads).
//   - Inter-CTA barrier: __threadfence() + atomicAdd(ctr, 1) == gridDim.x - 1, self-resetting ctr=0.
//   - Phase 2a: coherent __ldcg logits -> sm_80+ __reduce_max_sync / __reduce_min_sync Top-8 with exact
//     -0.0f canonicalization, lowest-ID tie-break, and 0x00000000u post-select mask (< -INFINITY).
//   - Phase 2b: optional device-side row_copy_from mask applied before deterministic planning.
//   - Phase 2c: 100% deterministic s_mask[256][8] atomicOr + __popc + 8-warp prefix scan (ZERO atomicAdd,
//     memcmp == 0 vs upstream router_gemv_and_plan_256x8 across n=1..32!).

#include "strata/agx/cuda/moe_wide_tc_agx.hpp"
#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/moe_kqp_marlin_env.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>

namespace strata::agx {
namespace {

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)

__device__ __forceinline__ float rfw_f32_from_bf16(uint16_t h) {
    return __uint_as_float(static_cast<uint32_t>(h) << 16);
}

__device__ __forceinline__ float rfw_warp_sum(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, mask, 32);
    return v;
}

__device__ __forceinline__ float rfw_fast_ftz(float v) {
    float r;
    asm("add.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(v), "f"(0.0f));
    return r;
}

__device__ __forceinline__ float rfw_fast_sub_ftz(float a, float b) {
    float r;
    asm("sub.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float rfw_fast_div_ftz(float a, float b) {
    float r;
    asm("div.full.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ uint32_t rfw_f32_to_ord_u32(float v) {
    const float s = v + 0.0f;  // canonicalize -0.0f -> +0.0f for exact float == tie parity
    const uint32_t bits = __float_as_uint(s);
    const uint32_t mask = static_cast<uint32_t>(static_cast<int32_t>(bits) >> 31) | 0x80000000u;
    return bits ^ mask;
}

__device__ __forceinline__ float rfw_ord_u32_to_f32(uint32_t u) {
    const uint32_t mask = (u & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
    return __uint_as_float(u ^ mask);
}

// 0.0-ULP match to verify_kernels.cu topk_256x8_warp_cg<FAST_MATH> using sm_80+ redux.sync.
template <bool FAST_MATH>
__device__ __forceinline__ int32_t rfw_topk_256x8_redux_warp(
    const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights, int lane) {
    uint32_t keys[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float v = __ldcg(logits + lane + i * 32);
        const float vf = __isnanf(v) ? -3.402823466e+38f : (FAST_MATH ? rfw_fast_ftz(v) : v);
        keys[i] = rfw_f32_to_ord_u32(vf);
    }
    uint32_t sel_u = 0x00800000u;
    float top0_f = -3.402823466e+38f;
    int32_t sel_eid = -1;
#pragma unroll
    for (int rank = 0; rank < 8; ++rank) {
        uint32_t best_u = keys[0];
        uint32_t best_id = static_cast<uint32_t>(lane);
#pragma unroll
        for (int i = 1; i < 8; ++i) {
            if (keys[i] > best_u) {
                best_u = keys[i];
                best_id = static_cast<uint32_t>(lane + i * 32);
            }
        }
        const uint32_t mx  = __reduce_max_sync(0xFFFFFFFFu, best_u);
        const uint32_t win = __reduce_min_sync(0xFFFFFFFFu, (best_u == mx) ? best_id : 0xFFFFFFFFu);
        if (rank == 0) top0_f = rfw_ord_u32_to_f32(mx);
        if ((win & 31u) == static_cast<uint32_t>(lane)) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                // 0x00000000u is strictly below -INFINITY (0x007FFFFFu), guaranteeing unique top-8 IDs.
                if (static_cast<uint32_t>(lane + i * 32) == win) keys[i] = 0x00000000u;
            }
        }
        if (rank == lane) {
            sel_u = mx;
            sel_eid = static_cast<int32_t>(win);
        }
    }
    const float sel_f = rfw_ord_u32_to_f32(sel_u);
    const float w_raw = (lane < 8)
        ? (FAST_MATH ? __expf(rfw_fast_sub_ftz(sel_f, top0_f)) : expf(sel_f - top0_f))
        : 0.0f;
    float selected_sum = w_raw;
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) {
        selected_sum += __shfl_xor_sync(0xFFFFFFFFu, selected_sum, mask, 32);
    }
    selected_sum = fmaxf(selected_sum, 6.103515625e-5f);
    if (lane < 8) {
        ids[lane] = sel_eid;
        weights[lane] = FAST_MATH ? rfw_fast_div_ftz(w_raw, selected_sum) : __fdiv_rn(w_raw, selected_sum);
    }
    return sel_eid;
}

__device__ __forceinline__ int32_t rfw_ld_cv_i32(const int32_t* p) {
    int32_t v;
    asm volatile("ld.global.cv.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ int16_t rfw_ld_cv_i16(const int16_t* p) {
    unsigned short v;
    asm volatile("ld.global.cv.u16 %0, [%1];" : "=h"(v) : "l"(p) : "memory");
    return static_cast<int16_t>(v);
}

__device__ __forceinline__ float rfw_ld_cv_f32(const float* p) {
    float v;
    asm volatile("ld.global.cv.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
    return v;
}

#endif  // __CUDA_ARCH__ >= 800

template <bool PLAN, bool FAST_MATH, int R>
__global__ void __launch_bounds__(256)
router_gemv_and_plan_wide_agx_kernel(
    const float* __restrict__ x, int64_t ldx,
    const uint16_t* __restrict__ w, float* __restrict__ y, int64_t ldy,
    const uint16_t* __restrict__ w_aux, float* __restrict__ y_aux, int64_t ldy_aux,
    int32_t* __restrict__ ids, float* __restrict__ weights,
    int n_tok,
    const int32_t* __restrict__ res, const uint8_t* __restrict__ cache_base,
    const unsigned long long* __restrict__ slot_off, long long blob,
    int32_t* __restrict__ pl, long long capx, volatile uint32_t* plan_err,
    uint32_t* __restrict__ ctr,
    const int32_t* __restrict__ row_copy_from,
    const cuda::VerifyMoeTruncDesc* m_trunc,
    int tb,
    int32_t* ids_window_base) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    static_assert(R == 2 || R == 4, "router_gemv_and_plan_wide_agx_kernel supports R=2 or R=4");
    constexpr int kRouterCtas = 256 / R;  // 64 (R=4) or 128 (R=2)

    struct PlanSmem {
        int32_t  s_ids[256];
        int32_t  s_first[256];
        uint32_t s_mask[256][8];   // 8,192 B: deterministic 256-bit group membership bitmask
        int32_t  s_grp_start[256];
        int32_t  s_warp_tot[8];
        int16_t  s_src_row[cuda::kMoeTruncMaxRows];
        float    s_trunc_tau;
        int32_t  s_trunc_nslots;
        int32_t  s_trunc_has_pad;
        int32_t  s_err;
    };
    union SharedBuf {
        float partials[R][8][8];
        PlanSmem plan;
    };
    __shared__ SharedBuf smem;
    __shared__ int is_last;

    const int t = static_cast<int>(threadIdx.x);
    const int lane = t & 31;
    const int warp = t >> 5;
    const bool is_aux = (static_cast<int>(blockIdx.x) >= kRouterCtas);

    // Phase 1: Single-read BF16 GEMV tiled across 8-token chunks (n_tok in [1..32], 0 spills!).
    {
        if (is_aux) {
            const uint32_t* const w2 = reinterpret_cast<const uint32_t*>(w_aux);
            uint32_t wv[4];
#pragma unroll
            for (int qq = 0; qq < 4; ++qq) wv[qq] = __ldg(w2 + t + qq * 256);

            for (int t0 = 0; t0 < n_tok; t0 += 8) {
                const int tc = (n_tok - t0 < 8) ? (n_tok - t0) : 8;
                float acc[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) acc[k] = 0.0f;
#pragma unroll
                for (int qq = 0; qq < 4; ++qq) {
                    const float w0 = rfw_f32_from_bf16(static_cast<uint16_t>(wv[qq]));
                    const float w1 = rfw_f32_from_bf16(static_cast<uint16_t>(wv[qq] >> 16));
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        if (k < tc) {
                            const float2 in = *(reinterpret_cast<const float2*>(x + static_cast<size_t>(t0 + k) * ldx) + (t + qq * 256));
                            acc[k] = __fmaf_rn(w0, in.x, acc[k]);
                            acc[k] = __fmaf_rn(w1, in.y, acc[k]);
                        }
                    }
                }
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float s = rfw_warp_sum(acc[k]);
                    if (lane == 0) smem.partials[0][k][warp] = s;
                }
                __syncthreads();
                if (warp == 0) {
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const float s = rfw_warp_sum(lane < 8 ? smem.partials[0][k][lane] : 0.0f);
                        if (lane == 0 && k < tc) y_aux[static_cast<size_t>(t0 + k) * ldy_aux] = s;
                    }
                }
                if (t0 + 8 < n_tok) __syncthreads();
            }
        } else {
            const int row0 = static_cast<int>(blockIdx.x) * R;
            uint32_t wv[R][4];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint32_t* const w2 = reinterpret_cast<const uint32_t*>(w + static_cast<size_t>(row0 + r) * 2048u);
#pragma unroll
                for (int qq = 0; qq < 4; ++qq) wv[r][qq] = __ldg(w2 + t + qq * 256);
            }

            for (int t0 = 0; t0 < n_tok; t0 += 8) {
                const int tc = (n_tok - t0 < 8) ? (n_tok - t0) : 8;
                float acc[R][8];
#pragma unroll
                for (int r = 0; r < R; ++r)
#pragma unroll
                    for (int k = 0; k < 8; ++k) acc[r][k] = 0.0f;
#pragma unroll
                for (int qq = 0; qq < 4; ++qq) {
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        if (k < tc) {
                            const float2 in = *(reinterpret_cast<const float2*>(x + static_cast<size_t>(t0 + k) * ldx) + (t + qq * 256));
#pragma unroll
                            for (int r = 0; r < R; ++r) {
                                const float w0 = rfw_f32_from_bf16(static_cast<uint16_t>(wv[r][qq]));
                                const float w1 = rfw_f32_from_bf16(static_cast<uint16_t>(wv[r][qq] >> 16));
                                acc[r][k] = __fmaf_rn(w0, in.x, acc[r][k]);
                                acc[r][k] = __fmaf_rn(w1, in.y, acc[r][k]);
                            }
                        }
                    }
                }
#pragma unroll
                for (int r = 0; r < R; ++r) {
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const float s = rfw_warp_sum(acc[r][k]);
                        if (lane == 0) smem.partials[r][k][warp] = s;
                    }
                }
                __syncthreads();
                if (warp < R) {
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const float s = rfw_warp_sum(lane < 8 ? smem.partials[warp][k][lane] : 0.0f);
                        if (lane == 0 && k < tc) y[static_cast<size_t>(t0 + k) * ldy + row0 + warp] = s;
                    }
                }
                if (t0 + 8 < n_tok) __syncthreads();
            }
        }
    }

    // Inter-CTA arrival barrier: flush all Phase 1 global stores to L2 BEFORE __syncthreads() + atomicAdd.
    __threadfence();
    __syncthreads();
    if (t == 0) {
        is_last = (atomicAdd(ctr, 1u) == (gridDim.x - 1u)) ? 1 : 0;
    }
    __syncthreads();
    if (!is_last) return;
    if (t == 0) atomicExch(ctr, 0u);
    __threadfence();

    // Phase 2a: Exact 0-ULP sm_80+ redux.sync Top-8 + Softmax-over-8 via coherent __ldcg.
    if constexpr (!PLAN) {
        if (row_copy_from == nullptr && m_trunc == nullptr) {
            for (int tk = warp; tk < n_tok; tk += 8) {
                (void) rfw_topk_256x8_redux_warp<FAST_MATH>(y + static_cast<size_t>(tk) * ldy,
                                                            ids + static_cast<size_t>(tk) * 8u,
                                                            weights + static_cast<size_t>(tk) * 8u, lane);
            }
            return;
        }
    }

    int32_t* const counts = pl;
    int32_t* const start  = pl ? (pl + 4) : nullptr;
    int32_t* const dst    = start ? (start + capx + 1) : nullptr;
    int32_t* const tok    = dst ? (dst + capx) : nullptr;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* const ptr = pl ? reinterpret_cast<unsigned long long*>(pl + ptr_off) : nullptr;
    int32_t* const start2 = pl ? (pl + ptr_off + 4 * capx) : nullptr;

    if constexpr (PLAN) {
        if (n_tok == 1 && row_copy_from == nullptr && (m_trunc == nullptr || tb == 0)) {
            if (warp != 0) return;
            const int32_t eid = rfw_topk_256x8_redux_warp<FAST_MATH>(y, ids, weights, lane);
            const int32_t slot = (lane < 8 && eid >= 0 && eid < 256) ? res[eid] : -1;
            if (__any_sync(0xFFFFFFFFu, lane < 8 && slot < 0)) {
                if (lane == 0) {
                    pl[0] = 0; pl[1] = 0; pl[2] = 0;
                    if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
                }
                return;
            }
            if (lane < 8) {
                ptr[lane] = reinterpret_cast<unsigned long long>(
                    cache_base + (slot_off ? static_cast<size_t>(slot_off[slot]) : static_cast<size_t>(slot) * static_cast<size_t>(blob)));
                start[lane] = lane;
                dst[lane]   = lane;
                tok[lane]   = 0;
            }
            if (lane == 0) {
                start[8]  = 8;
                start2[0] = 8;
                counts[0] = 8;
                counts[1] = 8;
                counts[2] = 0;
            }
            return;
        }
    }

    // n_tok in [1..32] (n_ent = n_tok * 8 <= 256 -> 1:1 with 256 threads).
    const int n_ent = n_tok * 8;
    if constexpr (PLAN) {
        smem.plan.s_first[t] = 256;
#pragma unroll
        for (int w_idx = 0; w_idx < 8; ++w_idx) smem.plan.s_mask[t][w_idx] = 0u;
        if (t == 0) smem.plan.s_err = 0;
        __syncthreads();
    }

    for (int tk = warp; tk < n_tok; tk += 8) {
        const int32_t eid = rfw_topk_256x8_redux_warp<FAST_MATH>(y + static_cast<size_t>(tk) * ldy,
                                                                 ids + static_cast<size_t>(tk) * 8u,
                                                                 weights + static_cast<size_t>(tk) * 8u, lane);
        if (lane < 8) smem.plan.s_ids[tk * 8 + lane] = eid;
    }
    __syncthreads();

    // Phase 2b: Optional on-GPU row_copy_from OR coherent VerifyMoeTruncDesc pad/tau mask
    // applied directly before deterministic grouping (runs for BOTH PLAN=true and PLAN=false!).
    if (row_copy_from != nullptr) {
        int32_t masked_eid = (t < n_ent) ? smem.plan.s_ids[t] : -1;
        if (t < n_ent) {
            const int tk = t >> 3;
            const int k  = t & 7;
            const int src_tk = row_copy_from[tk];
            if (src_tk >= 0 && src_tk != tk && src_tk < n_tok) {
                masked_eid = smem.plan.s_ids[src_tk * 8 + k];
            }
        }
        __syncthreads();
        if (t < n_ent) {
            smem.plan.s_ids[t] = masked_eid;
            ids[t] = masked_eid;
        }
        __syncthreads();
    } else if (m_trunc != nullptr) {
        // Single-thread coherent read (1 PCIe transaction across all 8 warps when n_slots == 0).
        if (t == 0) {
            smem.plan.s_trunc_tau = rfw_ld_cv_f32(&m_trunc->tau);
            smem.plan.s_trunc_nslots = rfw_ld_cv_i32(&m_trunc->n_slots);
            smem.plan.s_trunc_has_pad = rfw_ld_cv_i32(&m_trunc->has_pad_rows);
        }
        __syncthreads();
        const float tau = smem.plan.s_trunc_tau;
        const int n_slots = smem.plan.s_trunc_nslots;
        const int has_pad = smem.plan.s_trunc_has_pad;
        if ((tau > 0.0f || has_pad != 0) && n_slots > 0) {
            if (t < cuda::kMoeTruncMaxRows) {
                smem.plan.s_src_row[t] = -1;
            }
            __syncthreads();
            if (t < n_slots && t < cuda::kMoeTruncMaxSlots) {
                const int f = static_cast<int>(rfw_ld_cv_i16(&m_trunc->slot_first[t]));
                const int raw_len = static_cast<int>(rfw_ld_cv_i16(&m_trunc->slot_len[t]));
                const int real_len = static_cast<int>(rfw_ld_cv_i16(&m_trunc->slot_real_len[t]));
                if (f >= 0 && f < cuda::kMoeTruncMaxRows && raw_len > 1) {
                    const int len = (f + raw_len <= cuda::kMoeTruncMaxRows)
                                        ? raw_len
                                        : (cuda::kMoeTruncMaxRows - f);
                    int active_len = len;
                    if (tau > 0.0f && len > 2) {
                        float p_cum = 1.0f;
                        for (int j = 1; j < len; ++j) {
                            const float raw_p = rfw_ld_cv_f32(&m_trunc->draft_prob[f + j]);
                            const float pj = isnan(raw_p)
                                                 ? 1.0f
                                                 : ((raw_p < 0.0f) ? 0.0f : ((raw_p > 1.0f) ? 1.0f : raw_p));
                            p_cum *= pj;
                            if (p_cum < tau) {
                                active_len = (j < 2) ? 2 : j;
                                break;
                            }
                        }
                    }
                    if (real_len > 0 && real_len < len && real_len < active_len) {
                        active_len = real_len;
                    }
                    if (active_len >= 1 && active_len < len) {
                        const int16_t anchor_src = static_cast<int16_t>(f + active_len - 1);
                        for (int j = active_len; j < len; ++j) {
                            smem.plan.s_src_row[f + j] = anchor_src;
                        }
                    }
                }
            }
            __syncthreads();
            int32_t masked_eid = (t < n_ent) ? smem.plan.s_ids[t] : -1;
            bool changed = false;
            if (t < n_ent) {
                const int local_t = t >> 3;
                const int k = t & 7;
                const int global_t = tb + local_t;
                if (global_t >= 0 && global_t < cuda::kMoeTruncMaxRows) {
                    const int src_g = static_cast<int>(smem.plan.s_src_row[global_t]);
                    if (src_g >= 0 && src_g < tb + n_tok && src_g != global_t) {
                        const int src_local = src_g - tb;
                        if (src_local >= 0 && src_local < n_tok) {
                            masked_eid = smem.plan.s_ids[src_local * 8 + k];
                            changed = true;
                        } else if (ids_window_base != nullptr) {
                            masked_eid = __ldcg(ids_window_base + src_g * 8 + k);
                            changed = true;
                        }
                    }
                }
            }
            __syncthreads();
            if (changed) {
                smem.plan.s_ids[t] = masked_eid;
                ids[t] = masked_eid;
            }
            __syncthreads();
        }
    }

    if constexpr (!PLAN) {
        return;
    } else {
        // Phase 2c: 100% deterministic O(1)-rank SMEM bitmask bucket plan (ZERO atomicAdd,
        // memcmp == 0 vs upstream router_gemv_and_plan_256x8 across n=1..32!).
        int32_t eid = -1;
        int32_t slot = -1;
        if (t < n_ent) {
            eid = smem.plan.s_ids[t];
            slot = (eid >= 0 && eid < 256) ? res[eid] : -1;
            if (slot < 0) {
                atomicExch(&smem.plan.s_err, 1);
            } else {
                atomicMin(&smem.plan.s_first[eid], t);
            }
        }
        __syncthreads();

        if (smem.plan.s_err != 0) {
            if (t == 0) {
                pl[0] = 0; pl[1] = 0; pl[2] = 0;
                if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
            }
            return;
        }

        int32_t f = -1;
        if (t < n_ent) {
            f = smem.plan.s_first[eid];
            atomicOr(&smem.plan.s_mask[f][t >> 5], 1u << (t & 31));
        }
        __syncthreads();

        const bool is_first = (t < n_ent) && (f == t);
        int cnt = 0;
        if (is_first) {
#pragma unroll
            for (int w_idx = 0; w_idx < 8; ++w_idx) cnt += __popc(smem.plan.s_mask[t][w_idx]);
        }
        const int my_pack = is_first ? ((cnt << 16) | 1) : 0;
        int pref = my_pack;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int up = __shfl_up_sync(0xFFFFFFFFu, pref, d);
            if (lane >= d) pref += up;
        }
        if (lane == 31) smem.plan.s_warp_tot[warp] = pref;
        __syncthreads();

        if (warp == 0) {
            const int wt = (lane < 8) ? smem.plan.s_warp_tot[lane] : 0;
            int w_pref = wt;
#pragma unroll
            for (int d = 1; d < 8; d <<= 1) {
                const int up = __shfl_up_sync(0xFFFFFFFFu, w_pref, d);
                if (lane >= d) w_pref += up;
            }
            if (lane < 8) smem.plan.s_warp_tot[lane] = w_pref - wt;
        }
        __syncthreads();

        const int glob_inc = pref + smem.plan.s_warp_tot[warp];
        const int excl = glob_inc - my_pack;
        if (is_first) {
            const int grp_idx = excl & 0xFFFF;
            const int ent_start = excl >> 16;
            smem.plan.s_grp_start[t] = ent_start;
            ptr[grp_idx] = reinterpret_cast<unsigned long long>(
                cache_base + (slot_off ? static_cast<size_t>(slot_off[slot]) : static_cast<size_t>(slot) * static_cast<size_t>(blob)));
            start[grp_idx] = ent_start;
        }
        if (t == 255) {
            const int n_grp = glob_inc & 0xFFFF;
            start[n_grp] = n_ent;
            start2[0] = n_ent;
            counts[0] = n_grp;
            counts[1] = n_ent;
            counts[2] = 0;
        }
        __syncthreads();

        if (t < n_ent) {
            const int my_word = t >> 5;
            int rank_in_grp = 0;
#pragma unroll
            for (int w_idx = 0; w_idx < 8; ++w_idx) {
                if (w_idx < my_word) rank_in_grp += __popc(smem.plan.s_mask[f][w_idx]);
            }
            rank_in_grp += __popc(smem.plan.s_mask[f][my_word] & ((1u << lane) - 1u));
            const int out_idx = smem.plan.s_grp_start[f] + rank_in_grp;
            dst[out_idx] = t;
            tok[out_idx] = t >> 3;
        }
    }
#else
    (void) x; (void) ldx; (void) w; (void) y; (void) ldy;
    (void) w_aux; (void) y_aux; (void) ldy_aux; (void) ids; (void) weights;
    (void) n_tok; (void) res; (void) cache_base; (void) slot_off; (void) blob;
    (void) pl; (void) capx; (void) plan_err; (void) ctr; (void) row_copy_from;
    (void) m_trunc; (void) tb; (void) ids_window_base;
#endif
}

bool router_wide_hw_ok() noexcept {
    static std::atomic<int> ready[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    int v = ready[dev].load(std::memory_order_acquire);
    if (v == 0) {
        cudaStreamCaptureMode prev = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev) == cudaSuccess);
        int major = 0;
        const bool ok = (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) &&
                        (major >= 8);
        if (!ok) (void) cudaGetLastError();
        if (swapped) (void) cudaThreadExchangeStreamCaptureMode(&prev);
        v = ok ? 1 : -1;
        ready[dev].store(v, std::memory_order_release);
    }
    return v > 0;
}

void log_router_wide_once(int n_tok, bool want_plan, bool fast_math) noexcept {
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        int dev = 0;
        (void) cudaGetDevice(&dev);
        std::fprintf(stderr,
                     "[strata-agx] router_fused_wide: active (dev=%d, n=%d, plan=%d, fm=%d)\n",
                     dev, n_tok, want_plan ? 1 : 0, fast_math ? 1 : 0);
    }
}

template <int R>
void launch_router_wide_r(
    bool want_plan, bool fast_math, cudaStream_t s,
    const float* x, int64_t ldx,
    const uint16_t* w_router, float* logits, int64_t ldy,
    const uint16_t* w_aux, float* y_aux, int64_t ldy_aux,
    int32_t* ids, float* weights, int n_tok,
    const int32_t* res, const uint8_t* cache_base,
    const unsigned long long* slot_off, long long blob,
    int32_t* pl, long long capx, volatile uint32_t* plan_err,
    uint32_t* ctr, const int32_t* row_copy_from,
    const cuda::VerifyMoeTruncDesc* m_trunc, int tb, int32_t* ids_window_base) noexcept {
    const unsigned grid_x = static_cast<unsigned>(256 / R) + (w_aux != nullptr ? 1u : 0u);
    if (want_plan) {
        if (fast_math) {
            router_gemv_and_plan_wide_agx_kernel<true, true, R><<<grid_x, 256u, 0, s>>>(
                x, ldx, w_router, logits, ldy, w_aux, y_aux, ldy_aux,
                ids, weights, n_tok, res, cache_base, slot_off, blob,
                pl, capx, plan_err, ctr, row_copy_from, m_trunc, tb, ids_window_base);
        } else {
            router_gemv_and_plan_wide_agx_kernel<true, false, R><<<grid_x, 256u, 0, s>>>(
                x, ldx, w_router, logits, ldy, w_aux, y_aux, ldy_aux,
                ids, weights, n_tok, res, cache_base, slot_off, blob,
                pl, capx, plan_err, ctr, row_copy_from, m_trunc, tb, ids_window_base);
        }
    } else {
        if (fast_math) {
            router_gemv_and_plan_wide_agx_kernel<false, true, R><<<grid_x, 256u, 0, s>>>(
                x, ldx, w_router, logits, ldy, w_aux, y_aux, ldy_aux,
                ids, weights, n_tok, res, cache_base, slot_off, blob,
                pl, capx, plan_err, ctr, row_copy_from, m_trunc, tb, ids_window_base);
        } else {
            router_gemv_and_plan_wide_agx_kernel<false, false, R><<<grid_x, 256u, 0, s>>>(
                x, ldx, w_router, logits, ldy, w_aux, y_aux, ldy_aux,
                ids, weights, n_tok, res, cache_base, slot_off, blob,
                pl, capx, plan_err, ctr, row_copy_from, m_trunc, tb, ids_window_base);
        }
    }
}

}  // namespace

bool try_router_gemv_and_plan_wide_agx(
    const float* x, int64_t ldx,
    const uint16_t* w_router, float* logits, int64_t ldy,
    const uint16_t* w_aux, float* y_aux, int64_t ldy_aux,
    int32_t* ids, float* weights,
    int n_tok, bool want_plan,
    const int32_t* res, const uint8_t* cache_base,
    const unsigned long long* slot_off, long long blob,
    int32_t* pl, long long capx, volatile uint32_t* plan_err,
    uint32_t* ctr, void* stream,
    const int32_t* row_copy_from,
    bool fast_math,
    bool force_enable,
    const cuda::VerifyMoeTruncDesc* m_trunc,
    int tb,
    int32_t* ids_window_base,
    int cta_rows) noexcept {
    if (!force_enable && !moe_kqp_marlin_env().router_fused_wide) return false;
    if (!x || !w_router || !logits || !ids || !weights || !ctr) return false;
    if (n_tok < 1 || n_tok > 32 || ldx < 2048 || ldy < 256) return false;
    if (w_aux != nullptr && y_aux == nullptr) return false;
    if (want_plan && (!res || !cache_base || !pl || capx < static_cast<long long>(n_tok) * 8ll)) return false;
    if (!router_wide_hw_ok()) return false;

    log_router_wide_once(n_tok, want_plan, fast_math);
    const bool use_r2 = (cta_rows == 2) || (cta_rows != 4 && n_tok >= 9);
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (use_r2) {
        launch_router_wide_r<2>(
            want_plan, fast_math, s, x, ldx, w_router, logits, ldy, w_aux, y_aux, ldy_aux,
            ids, weights, n_tok, res, cache_base, slot_off, blob,
            pl, capx, plan_err, ctr, row_copy_from, m_trunc, tb, ids_window_base);
    } else {
        launch_router_wide_r<4>(
            want_plan, fast_math, s, x, ldx, w_router, logits, ldy, w_aux, y_aux, ldy_aux,
            ids, weights, n_tok, res, cache_base, slot_off, blob,
            pl, capx, plan_err, ctr, row_copy_from, m_trunc, tb, ids_window_base);
    }
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace strata::agx
