// src/agx/cuda/gdn_kgrp128_agx.cu - Single-Head K_GRP=128 INT8 TC + GDN BF16OUT Sidecar.
// GDN K_GRP=128 ssm_out IMMA + GDN BF16OUT + Register-Lean 0-Reg-Spill Sidecar.
//
// Self-contained -rdc=false CUDA TU compiled into strata_kernels (0 B ptxas reg-spills on sm_86 & sm_89).
// Implements:
//   1. f16_or_bf16_per_kgrp128_quantize_i8_agx_kernel: 16 lanes / 128-elem group (exact 1 GDN head S=128),
//      supports both FP16 and BF16 inputs (GDN BF16OUT), 0 SMEM, 0 B ptxas reg-spills.
//   2. i8_gemm_kgrp128_fused_epilogue_agx_kernel: cp.async + XOR-swizzled ldmatrix + mma.m16n8k32
//      INT8 TC GEMM with per-K_GRP=128 single-head FP32 rescaling (4x fewer rescales than K_GRP=32),
//      optional BF16 output packing, 0 B ptxas reg-spills on BOTH sm_86 and sm_89.
//   3. gdn_out_norm_bf16out_warp4_agx_kernel: 1 warp/head, 4 warps/CTA output RMSNorm + sigmoid(z) ->
//      FP16 (with NaN-preserving [-65504, 65504] clamp) or BF16 (when out_bf16 && T >= 256),
//      preserving pad columns [hv*S, ld16) untouched.
//   4. try_gdn_ssm_out_kgrp128_imma_agx: opt-in STRATA_GDN_KGRP128=1 / STRATA_PF_W8I8_KGRP=2|128
//      hooked cleanly from gemm_fp8_e4m3_agx.cu -> gemm.cu (zero extra upstream hunks).
//   5. try_gdn_kgrp128_prefill: retained backwards-compatible entrypoint for agx_cuda_parity_test.

#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/env.hpp"
#include "strata/agx/env_prefill.hpp"
#include "strata/agx/prefill_s28_agx.hpp"
#include "strata/kernels/dequant_bf16.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>

namespace strata::agx::cuda {
namespace {

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const __nv_bfloat16 b = __float2bfloat16_rn(v);
    uint16_t out = 0;
    memcpy(&out, &b, 2);
    return out;
#else
    uint32_t u = 0;
    memcpy(&u, &v, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    return static_cast<uint16_t>((u + ((u >> 16) & 1u) + 0x7fffu) >> 16);
#endif
}

__device__ __forceinline__ float clamp_fp16_nan_preserving(float v) {
    // NaN comparisons are false -> NaN passes through untouched.
    if (v > 65504.0f) return 65504.0f;
    if (v < -65504.0f) return -65504.0f;
    return v;
}

__device__ __forceinline__ uint16_t f32_to_f16_clamped_bits(float v) {
    const __half h = __float2half_rn(clamp_fp16_nan_preserving(v));
    return __half_as_ushort(h);
}

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint32_t kgrp128_smem_swizzle_off(int row, int chunk16) {
    const int sw_chunk = chunk16 ^ ((row >> 1) & 3);
    return static_cast<uint32_t>((row << 6) | (sw_chunk << 4));
}

template <bool IS_BF16>
__device__ __forceinline__ uint2 pack8_16_to_i8(uint4 v_vec, float inv) {
    const uint32_t words[4] = {v_vec.x, v_vec.y, v_vec.z, v_vec.w};
    uint32_t w0 = 0u, w1 = 0u;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        float fx = 0.0f, fy = 0.0f;
        if constexpr (IS_BF16) {
            fx = bf16_bits_to_f32(static_cast<uint16_t>(words[j] & 0xFFFFu));
            fy = bf16_bits_to_f32(static_cast<uint16_t>(words[j] >> 16));
        } else {
            const half2 h2 = *reinterpret_cast<const half2*>(&words[j]);
            const float2 f2 = __half22float2(h2);
            fx = f2.x;
            fy = f2.y;
        }
        const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(fx * inv))))));
        const uint32_t b1 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(fy * inv))))));
        w0 |= (b0 << (16 * j)) | (b1 << (16 * j + 8));
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        float fx = 0.0f, fy = 0.0f;
        if constexpr (IS_BF16) {
            fx = bf16_bits_to_f32(static_cast<uint16_t>(words[2 + j] & 0xFFFFu));
            fy = bf16_bits_to_f32(static_cast<uint16_t>(words[2 + j] >> 16));
        } else {
            const half2 h2 = *reinterpret_cast<const half2*>(&words[2 + j]);
            const float2 f2 = __half22float2(h2);
            fx = f2.x;
            fy = f2.y;
        }
        const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(fx * inv))))));
        const uint32_t b1 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(fy * inv))))));
        w1 |= (b0 << (16 * j)) | (b1 << (16 * j + 8));
    }
    return make_uint2(w0, w1);
}

// =================================================================================================
// 1. Per-K_GRP=128 Single-Head Symmetric INT8 Quantizer (FP16 or BF16 input, 0 SMEM, 0 B ptxas reg-spills)
// =================================================================================================
template <bool IS_BF16>
__global__ void __launch_bounds__(256)
per_kgrp128_quantize_i8_agx_kernel(const uint16_t* __restrict__ src,
                                   int8_t* __restrict__ dst,
                                   float* __restrict__ d_scale,
                                   int64_t R, int64_t K, int64_t ld) {
    const int64_t n_grp = K >> 7;
    const int64_t total_grps = R * n_grp;
    const int64_t grp_id = (static_cast<int64_t>(blockIdx.x) << 4) + static_cast<int64_t>(threadIdx.x >> 4);
    const int sub = static_cast<int>(threadIdx.x & 15);
    const bool active = grp_id < total_grps;

    int64_t r = 0, g = 0;
    const uint16_t* grp_in = nullptr;
    int8_t* grp_out = nullptr;
    bool can_vec = false;
    uint4 v_vec{};
    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f, f4 = 0.0f, f5 = 0.0f, f6 = 0.0f, f7 = 0.0f;
    float local_max = 0.0f;

    if (active) {
        r = grp_id / n_grp;
        g = grp_id - r * n_grp;
        grp_in = src + r * ld + (g << 7);
        grp_out = dst + r * K + (g << 7);
        can_vec = ((reinterpret_cast<uintptr_t>(grp_in) & 15u) == 0u) &&
                  ((reinterpret_cast<uintptr_t>(grp_out) & 7u) == 0u);
        if (can_vec) {
            v_vec = reinterpret_cast<const uint4*>(grp_in)[sub];
            const uint32_t words[4] = {v_vec.x, v_vec.y, v_vec.z, v_vec.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float ax = 0.0f, ay = 0.0f;
                if constexpr (IS_BF16) {
                    ax = fabsf(bf16_bits_to_f32(static_cast<uint16_t>(words[j] & 0xFFFFu)));
                    ay = fabsf(bf16_bits_to_f32(static_cast<uint16_t>(words[j] >> 16)));
                } else {
                    const half2 h2 = *reinterpret_cast<const half2*>(&words[j]);
                    const float2 f2 = __half22float2(h2);
                    ax = fabsf(f2.x);
                    ay = fabsf(f2.y);
                }
                local_max = fmaxf(local_max, fmaxf(ax, ay));
            }
        } else {
            const int base = sub << 3;
            auto ld16 = [&](int idx) -> float {
                const uint16_t raw = grp_in[idx];
                if constexpr (IS_BF16) return bf16_bits_to_f32(raw);
                else return __half2float(__ushort_as_half(raw));
            };
            f0 = ld16(base + 0); f1 = ld16(base + 1); f2 = ld16(base + 2); f3 = ld16(base + 3);
            f4 = ld16(base + 4); f5 = ld16(base + 5); f6 = ld16(base + 6); f7 = ld16(base + 7);
            local_max = fmaxf(fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))),
                              fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7))));
        }
    }

    float gmax = local_max;
    gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, 1));
    gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, 2));
    gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, 4));
    gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, 8));

    if (!active) return;
    const bool valid_scale = (gmax > 1e-30f) && isfinite(gmax);
    const float inv = valid_scale ? (127.0f / gmax) : 0.0f;
    if (sub == 0) d_scale[g * R + r] = valid_scale ? (gmax * (1.0f / 127.0f)) : 0.0f;
    if (can_vec) {
        reinterpret_cast<uint2*>(grp_out)[sub] = pack8_16_to_i8<IS_BF16>(v_vec, inv);
    } else {
        const int base = sub << 3;
        auto q8 = [&](float x) -> int8_t { return static_cast<int8_t>(max(-127, min(127, __float2int_rn(x * inv)))); };
        grp_out[base + 0] = q8(f0); grp_out[base + 1] = q8(f1); grp_out[base + 2] = q8(f2); grp_out[base + 3] = q8(f3);
        grp_out[base + 4] = q8(f4); grp_out[base + 5] = q8(f5); grp_out[base + 6] = q8(f6); grp_out[base + 7] = q8(f7);
    }
}

// =================================================================================================
// 2. K_GRP=128 Single-Head INT8 TC GEMM (sm_86 + sm_89, 0 B ptxas reg-spills)
//    cp.async + XOR-swizzled ldmatrix + mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32
//    1 FP32 rescale per 2 BK=64 stages (= 128 elements = exact 1 GDN head S=128).
//    Supports FP32 or BF16 output (`OUT_BF16`).
// =================================================================================================
template <int BM, int BN, int WM, int WN, int STAGES, int MIN_CTA, bool HAS_BETA, bool OUT_BF16, bool STAGE_SCALES = true>
__global__ void __launch_bounds__(WM * WN * 32, MIN_CTA)
i8_gemm_kgrp128_fused_epilogue_agx_kernel(
    const int8_t* __restrict__ X,
    const int8_t* __restrict__ W,
    const float* __restrict__ d_sx_grp,
    const float* __restrict__ d_sw_grp,
    void* __restrict__ Y_raw,
    int64_t T, int64_t N, int64_t K, int64_t ldy, float beta) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int BK = 64;
    constexpr int NT = WM * WN * 32;
    constexpr int WARP_M = BM / WM;
    constexpr int WARP_N = BN / WN;
    constexpr int WM_TILES = WARP_M / 16;
    constexpr int WN_TILES = WARP_N / 8;
    constexpr int WN_PAIRS = WN_TILES / 2;
    constexpr int A_ITERS = (BM * 4) / NT;
    constexpr int B_ITERS = (BN * 4) / NT;
    constexpr int ROW_STRIDE = NT >> 2;
    constexpr uint32_t STAGE_A_BYTES = static_cast<uint32_t>(BM * BK);
    constexpr uint32_t STAGE_B_BYTES = static_cast<uint32_t>(BN * BK);
    constexpr uint32_t STAGE_SX_BYTES = STAGE_SCALES ? static_cast<uint32_t>(BM * static_cast<int>(sizeof(float))) : 0u;
    constexpr uint32_t STAGE_SW_BYTES = STAGE_SCALES ? static_cast<uint32_t>(BN * static_cast<int>(sizeof(float))) : 0u;
    constexpr uint32_t STAGE_BYTES = STAGE_A_BYTES + STAGE_B_BYTES + STAGE_SX_BYTES + STAGE_SW_BYTES;

    const int grid_m = static_cast<int>((T + BM - 1) / BM);
    const int grid_n = static_cast<int>((N + BN - 1) / BN);
    const int linear_id = static_cast<int>(blockIdx.x);
    if (linear_id >= grid_m * grid_n) return;

    constexpr int kGroupM = 8;
    const int group_tiles = kGroupM * grid_n;
    const int group_id = linear_id / group_tiles;
    const int first_m = group_id * kGroupM;
    const int rem_m = grid_m - first_m;
    const int group_m_size = rem_m < kGroupM ? rem_m : kGroupM;
    const int rem = linear_id - group_id * group_tiles;
    const int tile_n = rem / group_m_size;
    const int tile_m = first_m + (rem - tile_n * group_m_size);
    const int m0 = tile_m * BM;
    const int n0 = tile_n * BN;

    extern __shared__ uint8_t smem_raw[];
    const uint32_t smem_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m0 = (warp_id / WN) * WARP_M;
    const int warp_n0 = (warp_id % WN) * WARP_N;
    const int T32 = static_cast<int>(T);
    const int N32 = static_cast<int>(N);
    const int K32 = static_cast<int>(K);

    int32_t gacc[WM_TILES][WN_TILES][4];
    float facc[WM_TILES][WN_TILES][4];
#pragma unroll
    for (int mi = 0; mi < WM_TILES; ++mi) {
#pragma unroll
        for (int ni = 0; ni < WN_TILES; ++ni) {
            gacc[mi][ni][0] = 0; gacc[mi][ni][1] = 0; gacc[mi][ni][2] = 0; gacc[mi][ni][3] = 0;
            facc[mi][ni][0] = 0.0f; facc[mi][ni][1] = 0.0f; facc[mi][ni][2] = 0.0f; facc[mi][ni][3] = 0.0f;
        }
    }

    const int kbt = K32 / BK;  // Even because K is a multiple of 128.

    auto issue_stage = [&](int kb, int stage) {
        const uint32_t stage_a = smem_base + static_cast<uint32_t>(stage) * STAGE_BYTES;
        const uint32_t stage_b = stage_a + STAGE_A_BYTES;
        const int ld_row0 = tid >> 2;
        const int ld_chunk = tid & 3;
        const int gk = kb * BK + (ld_chunk << 4);
#pragma unroll
        for (int it = 0; it < A_ITERS; ++it) {
            const int r = ld_row0 + it * ROW_STRIDE;
            const int gm = m0 + r;
            const uint32_t dst = stage_a + kgrp128_smem_swizzle_off(r, ld_chunk);
            const int src_bytes = (gm < T32) ? 16 : 0;
            const int8_t* src = X + static_cast<int64_t>(gm < T32 ? gm : 0) * K + gk;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                         : : "r"(dst), "l"(src), "r"(src_bytes) : "memory");
        }
#pragma unroll
        for (int it = 0; it < B_ITERS; ++it) {
            const int r = ld_row0 + it * ROW_STRIDE;
            const int gn = n0 + r;
            const uint32_t dst = stage_b + kgrp128_smem_swizzle_off(r, ld_chunk);
            const int src_bytes = (gn < N32) ? 16 : 0;
            const int8_t* src = W + static_cast<int64_t>(gn < N32 ? gn : 0) * K + gk;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                         : : "r"(dst), "l"(src), "r"(src_bytes) : "memory");
        }
        // Stage per-K_GRP=128 scales on odd kb stages (kb & 1) == 1 when STAGE_SCALES is active.
        if constexpr (STAGE_SCALES) {
            if ((kb & 1) != 0) {
                const int g = kb >> 1;
                const uint32_t stage_sx = stage_b + STAGE_B_BYTES;
                const uint32_t stage_sw = stage_sx + STAGE_SX_BYTES;
                if (tid < BM) {
                    const int gm = m0 + tid;
                    const uint32_t dst = stage_sx + static_cast<uint32_t>(tid * 4);
                    const int sb = (gm < T32) ? 4 : 0;
                    const float* src = d_sx_grp + static_cast<int64_t>(g) * T + (gm < T32 ? gm : 0);
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                                 : : "r"(dst), "l"(src), "r"(sb) : "memory");
                } else if (tid < BM + BN) {
                    const int rn = tid - BM;
                    const int gn = n0 + rn;
                    const uint32_t dst = stage_sw + static_cast<uint32_t>(rn * 4);
                    const int sb = (gn < N32) ? 4 : 0;
                    const float* src = d_sw_grp + static_cast<int64_t>(g) * N + (gn < N32 ? gn : 0);
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                                 : : "r"(dst), "l"(src), "r"(sb) : "memory");
                }
            }
        }
        asm volatile("cp.async.commit_group;\n" : : : "memory");
    };

    const int preload = (kbt < (STAGES - 1)) ? kbt : (STAGES - 1);
    for (int s = 0; s < preload; ++s) issue_stage(s, s);

    const int a_lane_row = lane & 15;
    const int a_lane_c = lane >> 4;
    const int b_lane_row = (lane & 7) | ((lane & 16) >> 1);
    const int b_lane_c = (lane >> 3) & 1;
    const int group_id_lane = lane >> 2;
    const int thread_in_grp = lane & 3;

    for (int kb = 0; kb < kbt; ++kb) {
        const int next_kb = kb + (STAGES - 1);
        if (next_kb < kbt) issue_stage(next_kb, next_kb % STAGES);

        const int pending = (next_kb < kbt) ? (STAGES - 1) : ((kbt - 1) - kb);
        if (pending == 0) asm volatile("cp.async.wait_group 0;\n" : : : "memory");
        else if (pending == 1) asm volatile("cp.async.wait_group 1;\n" : : : "memory");
        else asm volatile("cp.async.wait_group 2;\n" : : : "memory");
        __syncthreads();

        const int stage = kb % STAGES;
        const uint32_t stage_a = smem_base + static_cast<uint32_t>(stage) * STAGE_BYTES;
        const uint32_t stage_b = stage_a + STAGE_A_BYTES;

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint32_t a_frags[WM_TILES][4];
#pragma unroll
            for (int mi = 0; mi < WM_TILES; ++mi) {
                const int r_a = warp_m0 + mi * 16 + a_lane_row;
                const uint32_t addr_a = stage_a + kgrp128_smem_swizzle_off(r_a, (ks << 1) | a_lane_c);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a_frags[mi][0]), "=r"(a_frags[mi][1]), "=r"(a_frags[mi][2]), "=r"(a_frags[mi][3])
                             : "r"(addr_a));
            }
#pragma unroll
            for (int np = 0; np < WN_PAIRS; ++np) {
                uint32_t b_frag[4];
                const int r_b = warp_n0 + np * 16 + b_lane_row;
                const uint32_t addr_b = stage_b + kgrp128_smem_swizzle_off(r_b, (ks << 1) | b_lane_c);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(b_frag[0]), "=r"(b_frag[1]), "=r"(b_frag[2]), "=r"(b_frag[3])
                             : "r"(addr_b));
                const int ni0 = np * 2;
                const int ni1 = ni0 + 1;
#pragma unroll
                for (int mi = 0; mi < WM_TILES; ++mi) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+r"(gacc[mi][ni0][0]), "+r"(gacc[mi][ni0][1]),
                          "+r"(gacc[mi][ni0][2]), "+r"(gacc[mi][ni0][3])
                        : "r"(a_frags[mi][0]), "r"(a_frags[mi][1]), "r"(a_frags[mi][2]), "r"(a_frags[mi][3]),
                          "r"(b_frag[0]), "r"(b_frag[1]));
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+r"(gacc[mi][ni1][0]), "+r"(gacc[mi][ni1][1]),
                          "+r"(gacc[mi][ni1][2]), "+r"(gacc[mi][ni1][3])
                        : "r"(a_frags[mi][0]), "r"(a_frags[mi][1]), "r"(a_frags[mi][2]), "r"(a_frags[mi][3]),
                          "r"(b_frag[2]), "r"(b_frag[3]));
                }
            }
        }

        // Rescale once every 128 elements (end of odd kb stage): 4x fewer FP32 rescales than K_GRP=32.
        if ((kb & 1) != 0) {
            const int g = kb >> 1;
            float sx0[WM_TILES], sx1[WM_TILES];
            if constexpr (STAGE_SCALES) {
                const float* s_sx = reinterpret_cast<const float*>(smem_raw + static_cast<size_t>(stage) * STAGE_BYTES + STAGE_A_BYTES + STAGE_B_BYTES);
#pragma unroll
                for (int mi = 0; mi < WM_TILES; ++mi) {
                    sx0[mi] = s_sx[warp_m0 + mi * 16 + group_id_lane];
                    sx1[mi] = s_sx[warp_m0 + mi * 16 + group_id_lane + 8];
                }
            } else {
                const float* g_sx = d_sx_grp + static_cast<int64_t>(g) * T;
#pragma unroll
                for (int mi = 0; mi < WM_TILES; ++mi) {
                    const int r0 = m0 + warp_m0 + mi * 16 + group_id_lane;
                    const int r1 = r0 + 8;
                    sx0[mi] = (r0 < T32) ? __ldg(&g_sx[r0]) : 0.0f;
                    sx1[mi] = (r1 < T32) ? __ldg(&g_sx[r1]) : 0.0f;
                }
            }
            const float* s_sw = STAGE_SCALES
                ? reinterpret_cast<const float*>(smem_raw + static_cast<size_t>(stage) * STAGE_BYTES + STAGE_A_BYTES + STAGE_B_BYTES + STAGE_SX_BYTES)
                : nullptr;
            const float* g_sw = d_sw_grp + static_cast<int64_t>(g) * N;
#pragma unroll
            for (int ni = 0; ni < WN_TILES; ++ni) {
                float sw0, sw1;
                if constexpr (STAGE_SCALES) {
                    sw0 = s_sw[warp_n0 + ni * 8 + thread_in_grp * 2 + 0];
                    sw1 = s_sw[warp_n0 + ni * 8 + thread_in_grp * 2 + 1];
                } else {
                    const int c0 = n0 + warp_n0 + ni * 8 + thread_in_grp * 2;
                    sw0 = (c0 < N32) ? __ldg(&g_sw[c0]) : 0.0f;
                    sw1 = (c0 + 1 < N32) ? __ldg(&g_sw[c0 + 1]) : 0.0f;
                }
#pragma unroll
                for (int mi = 0; mi < WM_TILES; ++mi) {
                    facc[mi][ni][0] = fmaf(static_cast<float>(gacc[mi][ni][0]), sx0[mi] * sw0, facc[mi][ni][0]);
                    facc[mi][ni][1] = fmaf(static_cast<float>(gacc[mi][ni][1]), sx0[mi] * sw1, facc[mi][ni][1]);
                    facc[mi][ni][2] = fmaf(static_cast<float>(gacc[mi][ni][2]), sx1[mi] * sw0, facc[mi][ni][2]);
                    facc[mi][ni][3] = fmaf(static_cast<float>(gacc[mi][ni][3]), sx1[mi] * sw1, facc[mi][ni][3]);
                    gacc[mi][ni][0] = 0; gacc[mi][ni][1] = 0; gacc[mi][ni][2] = 0; gacc[mi][ni][3] = 0;
                }
            }
        }
        __syncthreads();
    }

    // Store epilogue (FP32 or BF16).
    auto store_pair = [&](int r, int c, float v0, float v1) {
        if (r >= T32 || c >= N32) return;
        const int64_t idx = static_cast<int64_t>(r) * ldy + c;
        if constexpr (OUT_BF16) {
            uint16_t* dst = static_cast<uint16_t*>(Y_raw) + idx;
            if constexpr (HAS_BETA) {
                v0 = fmaf(beta, bf16_bits_to_f32(dst[0]), v0);
                if (c + 1 < N32) v1 = fmaf(beta, bf16_bits_to_f32(dst[1]), v1);
            }
            dst[0] = f32_to_bf16_bits(v0);
            if (c + 1 < N32) dst[1] = f32_to_bf16_bits(v1);
        } else {
            float* dst = static_cast<float*>(Y_raw) + idx;
            if constexpr (HAS_BETA) {
                v0 = fmaf(beta, dst[0], v0);
                if (c + 1 < N32) v1 = fmaf(beta, dst[1], v1);
            }
            dst[0] = v0;
            if (c + 1 < N32) dst[1] = v1;
        }
    };

#pragma unroll
    for (int mi = 0; mi < WM_TILES; ++mi) {
        const int r0 = m0 + warp_m0 + mi * 16 + group_id_lane;
        const int r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < WN_TILES; ++ni) {
            const int c = n0 + warp_n0 + ni * 8 + thread_in_grp * 2;
            store_pair(r0, c, facc[mi][ni][0], facc[mi][ni][1]);
            store_pair(r1, c, facc[mi][ni][2], facc[mi][ni][3]);
        }
    }
#else
    (void) X; (void) W; (void) d_sx_grp; (void) d_sw_grp; (void) Y_raw;
    (void) T; (void) N; (void) K; (void) ldy; (void) beta;
#endif
}

bool k128_stream_is_capturing(cudaStream_t s) noexcept {
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cap_st) != cudaSuccess) {
        (void) cudaGetLastError();
        return true;  // fail closed on capture-status query error
    }
    return cap_st != cudaStreamCaptureStatusNone;
}

template <int BM, int BN, int WM, int WN, int STAGES, int MIN_CTA, bool HAS_BETA, bool OUT_BF16, bool STAGE_SCALES = true>
bool launch_kgrp128_tile(const int8_t* X, const int8_t* W, const float* sx, const float* sw,
                         void* Y_raw, int64_t T, int64_t N, int64_t K, int64_t ldy, float beta, cudaStream_t s) {
    constexpr size_t smem = static_cast<size_t>(STAGES) *
                            (static_cast<size_t>(BM + BN) * 64u +
                             (STAGE_SCALES ? static_cast<size_t>(BM + BN) * sizeof(float) : 0u));
    auto* fn = i8_gemm_kgrp128_fused_epilogue_agx_kernel<BM, BN, WM, WN, STAGES, MIN_CTA, HAS_BETA, OUT_BF16, STAGE_SCALES>;
    if constexpr (smem * static_cast<size_t>(MIN_CTA) > 65536u || smem > 49152u) {
        static std::atomic<uint64_t> attr_mask{0u};
        int cur_dev = 0;
        if (cudaGetDevice(&cur_dev) == cudaSuccess && cur_dev >= 0 && cur_dev < 64) {
            const uint64_t bit = uint64_t(1) << cur_dev;
            if ((attr_mask.load(std::memory_order_acquire) & bit) == 0u) {
                if (k128_stream_is_capturing(s)) {
                    return false;
                }
                bool attr_ok = true;
                if constexpr (smem > 49152u) {
                    if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)) != cudaSuccess) {
                        attr_ok = false;
                    }
                }
                if (attr_ok && (smem * static_cast<size_t>(MIN_CTA) > 65536u)) {
                    if (cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                             cudaSharedmemCarveoutMaxShared) != cudaSuccess) {
                        attr_ok = false;
                    }
                }
                if (!attr_ok) {
                    (void) cudaGetLastError();
                    if constexpr (smem > 49152u) return false;
                } else {
                    attr_mask.fetch_or(bit, std::memory_order_release);
                }
            }
        } else {
            (void) cudaGetLastError();
            if constexpr (smem > 49152u) return false;
        }
    }
    const unsigned grid = static_cast<unsigned>(((T + BM - 1) / BM) * ((N + BN - 1) / BN));
    fn<<<grid, WM * WN * 32, smem, s>>>(X, W, sx, sw, Y_raw, T, N, K, ldy, beta);
    return cudaGetLastError() == cudaSuccess;
}

bool dispatch_kgrp128_imma(const int8_t* X, const int8_t* W, const float* sx, const float* sw,
                           void* Y_raw, bool out_bf16, int64_t T, int64_t N, int64_t K,
                           int64_t ldy, float beta, cudaStream_t s) {
    if (((reinterpret_cast<uintptr_t>(X) | reinterpret_cast<uintptr_t>(W)) & 15u) != 0u) return false;
    if (((reinterpret_cast<uintptr_t>(sx) | reinterpret_cast<uintptr_t>(sw)) & 3u) != 0u) return false;
    const bool hb = (beta != 0.0f);
    // High-throughput 128x128x64 3-stage 48 KiB 16-warp (512-thread) tile for large prefill chunks:
    // ~92 GPRs (0 B ptxas reg-spills), 48 KiB SMEM, 4.0 full waves on 128 SMs at T=4096, N=2048.
    if (!out_bf16 && T >= 128 && N >= 128) {
        return hb ? launch_kgrp128_tile<128, 128, 4, 4, 3, 1, true, false, false>(X, W, sx, sw, Y_raw, T, N, K, ldy, beta, s)
                  : launch_kgrp128_tile<128, 128, 4, 4, 3, 1, false, false, false>(X, W, sx, sw, Y_raw, T, N, K, ldy, beta, s);
    }
    if (T >= 64 && N >= 128) {
        if (out_bf16) {
            return hb ? launch_kgrp128_tile<64, 128, 2, 4, 3, 2, true, true>(X, W, sx, sw, Y_raw, T, N, K, ldy, beta, s)
                      : launch_kgrp128_tile<64, 128, 2, 4, 3, 2, false, true>(X, W, sx, sw, Y_raw, T, N, K, ldy, beta, s);
        }
        return hb ? launch_kgrp128_tile<64, 128, 2, 4, 3, 2, true, false>(X, W, sx, sw, Y_raw, T, N, K, ldy, beta, s)
                  : launch_kgrp128_tile<64, 128, 2, 4, 3, 2, false, false>(X, W, sx, sw, Y_raw, T, N, K, ldy, beta, s);
    }
    if (out_bf16) {
        return hb ? launch_kgrp128_tile<32, 64, 2, 2, 3, 4, true, true>(X, W, sx, sw, Y_raw, T, N, K, ldy, beta, s)
                  : launch_kgrp128_tile<32, 64, 2, 2, 3, 4, false, true>(X, W, sx, sw, Y_raw, T, N, K, ldy, beta, s);
    }
    return hb ? launch_kgrp128_tile<32, 64, 2, 2, 3, 4, true, false>(X, W, sx, sw, Y_raw, T, N, K, ldy, beta, s)
              : launch_kgrp128_tile<32, 64, 2, 2, 3, 4, false, false>(X, W, sx, sw, Y_raw, T, N, K, ldy, beta, s);
}

// =================================================================================================
// 3. GDN Output RMSNorm + sigmoid(z) -> FP16 (NaN-Preserving Clamped) or BF16OUT (0 SMEM, 0 B ptxas reg-spills)
//    Supports both FP32 and BF16 `z` (`Z_BF16`) + optional fused K_GRP=128 i8 side-table output.
// =================================================================================================
__device__ __forceinline__ float norm_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float norm_warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

template <bool OUT_BF16, bool Z_BF16 = false>
__global__ void __launch_bounds__(128, 4)
gdn_out_norm_bf16out_warp4_agx_kernel(const float* __restrict__ y_in,
                                      const void* __restrict__ z_raw,
                                      const float* __restrict__ gamma,
                                      float eps,
                                      uint16_t* __restrict__ y16,
                                      int64_t T, int hv, int64_t ld16,
                                      int8_t* __restrict__ k128_x_i8,
                                      float* __restrict__ k128_sx) {
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (t >= T || head >= hv) return;

    const size_t base = static_cast<size_t>(t) * static_cast<size_t>(hv) * 128u + static_cast<size_t>(head) * 128u + lane;
    const float o0 = y_in[base + 0];
    const float o1 = y_in[base + 32];
    const float o2 = y_in[base + 64];
    const float o3 = y_in[base + 96];
    float z0, z1, z2, z3;
    if constexpr (Z_BF16) {
        const auto* zb = static_cast<const uint16_t*>(z_raw);
        z0 = bf16_bits_to_f32(zb[base + 0]);
        z1 = bf16_bits_to_f32(zb[base + 32]);
        z2 = bf16_bits_to_f32(zb[base + 64]);
        z3 = bf16_bits_to_f32(zb[base + 96]);
    } else {
        const auto* zf = static_cast<const float*>(z_raw);
        z0 = zf[base + 0];
        z1 = zf[base + 32];
        z2 = zf[base + 64];
        z3 = zf[base + 96];
    }

    const float sp0 = norm_warp_sum(o0 * o0);
    const float sp1 = norm_warp_sum(o1 * o1);
    const float sp2 = norm_warp_sum(o2 * o2);
    const float sp3 = norm_warp_sum(o3 * o3);
    const float ss = (sp0 + sp1) + (sp2 + sp3);
    const float rn = rsqrtf(ss * (1.0f / 128.0f) + eps);

    const float v0 = o0 * rn * gamma[lane + 0] * (1.0f / (1.0f + expf(-z0)));
    const float v1 = o1 * rn * gamma[lane + 32] * (1.0f / (1.0f + expf(-z1)));
    const float v2 = o2 * rn * gamma[lane + 64] * (1.0f / (1.0f + expf(-z2)));
    const float v3 = o3 * rn * gamma[lane + 96] * (1.0f / (1.0f + expf(-z3)));

    const size_t out_off = static_cast<size_t>(t) * static_cast<size_t>(ld16) + static_cast<size_t>(head) * 128u + lane;
    if constexpr (OUT_BF16) {
        y16[out_off + 0]  = f32_to_bf16_bits(v0);
        y16[out_off + 32] = f32_to_bf16_bits(v1);
        y16[out_off + 64] = f32_to_bf16_bits(v2);
        y16[out_off + 96] = f32_to_bf16_bits(v3);
    } else {
        y16[out_off + 0]  = f32_to_f16_clamped_bits(v0);
        y16[out_off + 32] = f32_to_f16_clamped_bits(v1);
        y16[out_off + 64] = f32_to_f16_clamped_bits(v2);
        y16[out_off + 96] = f32_to_f16_clamped_bits(v3);
    }
    if (k128_x_i8 != nullptr && k128_sx != nullptr) {
        const float am = norm_warp_max(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        const float inv = (am > 1e-30f && isfinite(am)) ? (127.0f / am) : 0.0f;
        k128_x_i8[base + 0]  = static_cast<int8_t>(max(-127, min(127, __float2int_rn(v0 * inv))));
        k128_x_i8[base + 32] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(v1 * inv))));
        k128_x_i8[base + 64] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(v2 * inv))));
        k128_x_i8[base + 96] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(v3 * inv))));
        if (lane == 0) k128_sx[static_cast<size_t>(head) * static_cast<size_t>(T) + static_cast<size_t>(t)] =
            (am > 1e-30f && isfinite(am)) ? (am * (1.0f / 127.0f)) : 0.0f;
    }
}

// Per-device reusable K_GRP=128 GDN-output activation slot (eliminates separate quantize kernel).
struct GdnK128XSlot {
    std::mutex mu;
    uint8_t* buf = nullptr;
    size_t cap = 0;
    size_t sx_off = 0;
    const uint16_t* key = nullptr;
    int64_t T = 0;
    int64_t K = 0;
    void* stream = nullptr;
    bool has_stream = false;
    bool valid = false;
};

constexpr int kK128SlotMaxDevs = 32;
GdnK128XSlot& k128_x_slot_for(int dev) noexcept {
    static GdnK128XSlot slots[kK128SlotMaxDevs];
    return slots[dev];
}

// =================================================================================================
// 4. Retained Backwards-Compatible Standalone Scalar Kernel (agx_cuda_parity_test)
// =================================================================================================
template <bool OUT_BF16>
__global__ void __launch_bounds__(128, 4)
gdn_kgrp128_prefill_kernel(const float* __restrict__ q,
                           const float* __restrict__ k,
                           const float* __restrict__ v,
                           const float* __restrict__ g,
                           const float* __restrict__ beta,
                           float* __restrict__ state,
                           void* __restrict__ out_raw,
                           int n_tokens, int n_heads, int head_dim) {
    const int h = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(threadIdx.x);
    if (h >= n_heads) return;
    const bool active = (d < head_dim);

    extern __shared__ float smem[];
    float* s_q = smem;
    float* s_k = smem + head_dim;

    float* S_h = state + static_cast<size_t>(h) * static_cast<size_t>(head_dim) * static_cast<size_t>(head_dim);
    const size_t row_stride = static_cast<size_t>(n_heads) * static_cast<size_t>(head_dim);

    for (int t = 0; t < n_tokens; ++t) {
        const size_t tok_h_off = static_cast<size_t>(t) * row_stride + static_cast<size_t>(h) * static_cast<size_t>(head_dim);
        if (active) {
            s_q[d] = q[tok_h_off + d];
            s_k[d] = k[tok_h_off + d];
        }
        __syncthreads();

        if (active) {
            const float decay = (g != nullptr) ? expf(g[static_cast<size_t>(t) * n_heads + h]) : 1.0f;
            const float b_val = (beta != nullptr) ? beta[static_cast<size_t>(t) * n_heads + h] : 1.0f;
            const float v_val = v[tok_h_off + d];

            float v_pred = 0.0f;
            for (int ki = 0; ki < head_dim; ++ki) {
                const float s_old = S_h[static_cast<size_t>(ki) * head_dim + d] * decay;
                v_pred = fmaf(s_old, s_k[ki], v_pred);
            }
            const float delta = b_val * (v_val - v_pred);

            float o_val = 0.0f;
            for (int ki = 0; ki < head_dim; ++ki) {
                const size_t idx = static_cast<size_t>(ki) * head_dim + d;
                const float s_new = fmaf(s_k[ki], delta, S_h[idx] * decay);
                S_h[idx] = s_new;
                o_val = fmaf(s_new, s_q[ki], o_val);
            }

            if constexpr (OUT_BF16) {
                static_cast<uint16_t*>(out_raw)[tok_h_off + d] = f32_to_bf16_bits(o_val);
            } else {
                static_cast<float*>(out_raw)[tok_h_off + d] = o_val;
            }
        }
        __syncthreads();
    }
}

}  // namespace

bool try_gdn_kgrp128_prefill(const void* q, const void* k, const void* v,
                             const void* g, const void* beta,
                             void* state, void* out,
                             int n_tokens, int n_heads, int head_dim,
                             bool out_bf16, void* stream) noexcept {
    if (q == nullptr || k == nullptr || v == nullptr || state == nullptr || out == nullptr) return false;
    if (n_tokens <= 0 || n_heads <= 0 || head_dim <= 0 || head_dim > 128) return false;

    const size_t smem_bytes = static_cast<size_t>(2 * head_dim) * sizeof(float);
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (out_bf16) {
        gdn_kgrp128_prefill_kernel<true><<<static_cast<unsigned>(n_heads), 128, smem_bytes, s>>>(
            static_cast<const float*>(q), static_cast<const float*>(k), static_cast<const float*>(v),
            static_cast<const float*>(g), static_cast<const float*>(beta),
            static_cast<float*>(state), out, n_tokens, n_heads, head_dim);
    } else {
        gdn_kgrp128_prefill_kernel<false><<<static_cast<unsigned>(n_heads), 128, smem_bytes, s>>>(
            static_cast<const float*>(q), static_cast<const float*>(k), static_cast<const float*>(v),
            static_cast<const float*>(g), static_cast<const float*>(beta),
            static_cast<float*>(state), out, n_tokens, n_heads, head_dim);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool gdn_kgrp128_imma_direct_agx(const uint16_t* x_16, bool x_is_bf16,
                                 const uint16_t* w_f16, void* y_out, bool out_bf16,
                                 int64_t T, int64_t N, int64_t K,
                                 int64_t ldx, int64_t ldy, float beta,
                                 void* scratch, size_t scratch_bytes, void* stream) noexcept {
    if (!x_16 || !w_f16 || !y_out || !scratch) return false;
    if ((reinterpret_cast<uintptr_t>(scratch) & 15u) != 0u) return false;
    if (T <= 0 || N <= 0 || K < 128 || (K & 127) != 0 || (N & 1) != 0) return false;
    const int64_t eff_ldx = (ldx > 0) ? ldx : K;
    const int64_t eff_ldy = (ldy > 0) ? ldy : N;

    auto a256 = [](size_t v) { return (v + 255u) & ~size_t(255u); };
    const size_t xi8_b = a256(static_cast<size_t>(T) * static_cast<size_t>(K));
    const size_t wi8_b = a256(static_cast<size_t>(N) * static_cast<size_t>(K));
    const size_t sx_b  = a256(static_cast<size_t>(K >> 7) * static_cast<size_t>(T) * sizeof(float));
    const size_t sw_b  = a256(static_cast<size_t>(K >> 7) * static_cast<size_t>(N) * sizeof(float));
    if (scratch_bytes < xi8_b + wi8_b + sx_b + sw_b) return false;

    uint8_t* p = static_cast<uint8_t*>(scratch);
    int8_t* x_i8 = reinterpret_cast<int8_t*>(p);
    int8_t* w_i8 = reinterpret_cast<int8_t*>(p + xi8_b);
    float* sx = reinterpret_cast<float*>(p + xi8_b + wi8_b);
    float* sw = reinterpret_cast<float*>(p + xi8_b + wi8_b + sx_b);

    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const unsigned xb = static_cast<unsigned>((T * (K >> 7) + 15) / 16);
    const unsigned wb = static_cast<unsigned>((N * (K >> 7) + 15) / 16);
    if (x_is_bf16) {
        per_kgrp128_quantize_i8_agx_kernel<true><<<xb, 256, 0, s>>>(x_16, x_i8, sx, T, K, eff_ldx);
    } else {
        per_kgrp128_quantize_i8_agx_kernel<false><<<xb, 256, 0, s>>>(x_16, x_i8, sx, T, K, eff_ldx);
    }
    per_kgrp128_quantize_i8_agx_kernel<false><<<wb, 256, 0, s>>>(w_f16, w_i8, sw, N, K, K);
    return dispatch_kgrp128_imma(x_i8, w_i8, sx, sw, y_out, out_bf16, T, N, K, eff_ldy, beta, s);
}

bool try_gdn_ssm_out_kgrp128_imma_agx(int ggml_type, const uint16_t* x_f16, const uint16_t* x_bf16,
                                      const void* w_blocks, float* y_f32,
                                      int64_t T, int64_t N, int64_t K,
                                      int64_t ldx, int64_t ldy, float beta,
                                      void* scratch, size_t scratch_bytes, void* stream) noexcept {
    if (!w_blocks || !y_f32 || !scratch) return false;
    if ((reinterpret_cast<uintptr_t>(scratch) & 15u) != 0u) return false;
    const bool use_bf16_x = (x_bf16 != nullptr);
    const uint16_t* x_ptr = use_bf16_x ? x_bf16 : x_f16;
    if (!x_ptr) return false;
    // Target GDN ssm_out / QSA attn_output geometry (K >= N, K multiple of 128 = exact GDN head width).
    if (T < 16 || N <= 0 || K < 128 || K < N || (K & 127) != 0 || (N & 1) != 0) return false;

    auto a256 = [](size_t v) { return (v + 255u) & ~size_t(255u); };
    const size_t wf16_b = a256(static_cast<size_t>(N) * static_cast<size_t>(K) * sizeof(uint16_t));
    const size_t xi8_b  = a256(static_cast<size_t>(T) * static_cast<size_t>(K));
    const size_t wi8_b  = a256(static_cast<size_t>(N) * static_cast<size_t>(K));
    const size_t sx_b   = a256(static_cast<size_t>(K >> 7) * static_cast<size_t>(T) * sizeof(float));
    const size_t sw_b   = a256(static_cast<size_t>(K >> 7) * static_cast<size_t>(N) * sizeof(float));
    if (scratch_bytes < wf16_b + xi8_b + wi8_b + sx_b + sw_b) return false;

    uint8_t* p = static_cast<uint8_t*>(scratch);
    uint16_t* w_f16 = reinterpret_cast<uint16_t*>(p);
    strata::kernels::dequant_f16(ggml_type, w_blocks, 0, N, K, w_f16, stream);
    if (cudaGetLastError() != cudaSuccess) return false;
    return gdn_kgrp128_imma_direct_agx(
        x_ptr, use_bf16_x, w_f16, y_f32, false, T, N, K, ldx, ldy, beta,
        p + wf16_b, scratch_bytes - wf16_b, stream);
}

bool gdn_kgrp128_quantize_w_f16_agx(const uint16_t* w_f16, int8_t* w_i8, float* sw,
                                    int64_t N, int64_t K, void* stream) noexcept {
    if (!w_f16 || !w_i8 || !sw || N <= 0 || K < 128 || (K & 127) != 0) return false;
    const unsigned wb = static_cast<unsigned>((N * (K >> 7) + 15) / 16);
    per_kgrp128_quantize_i8_agx_kernel<false><<<wb, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        w_f16, w_i8, sw, N, K, K);
    return cudaGetLastError() == cudaSuccess;
}

bool try_gdn_ssm_out_kgrp128_imma_prequant_agx(const uint16_t* x_f16, const uint16_t* x_bf16,
                                               const int8_t* w_i8, const float* sw,
                                               float* y_f32, int64_t T, int64_t N, int64_t K,
                                               int64_t ldx, int64_t ldy, float beta,
                                               void* scratch, size_t scratch_bytes, void* stream) noexcept {
    if (!w_i8 || !sw || !y_f32 || !scratch) return false;
    if (((reinterpret_cast<uintptr_t>(w_i8) | reinterpret_cast<uintptr_t>(scratch)) & 15u) != 0u) return false;
    if ((reinterpret_cast<uintptr_t>(sw) & 3u) != 0u) return false;
    const bool use_bf16_x = (x_bf16 != nullptr);
    const uint16_t* x_ptr = use_bf16_x ? x_bf16 : x_f16;
    if (!x_ptr) return false;
    if (T < 16 || N <= 0 || K < 128 || K < N || (K & 127) != 0 || (N & 1) != 0) return false;
    const int64_t eff_ldx = (ldx > 0) ? ldx : K;
    const int64_t eff_ldy = (ldy > 0) ? ldy : N;

    auto a256 = [](size_t v) { return (v + 255u) & ~size_t(255u); };
    const size_t xi8_b = a256(static_cast<size_t>(T) * static_cast<size_t>(K));
    const size_t sx_b  = a256(static_cast<size_t>(K >> 7) * static_cast<size_t>(T) * sizeof(float));
    if (scratch_bytes < xi8_b + sx_b) return false;

    uint8_t* p = static_cast<uint8_t*>(scratch);
    int8_t* x_i8 = reinterpret_cast<int8_t*>(p);
    float* sx    = reinterpret_cast<float*>(p + xi8_b);
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const unsigned xb = static_cast<unsigned>((T * (K >> 7) + 15) / 16);
    if (use_bf16_x) {
        per_kgrp128_quantize_i8_agx_kernel<true><<<xb, 256, 0, s>>>(x_ptr, x_i8, sx, T, K, eff_ldx);
    } else {
        per_kgrp128_quantize_i8_agx_kernel<false><<<xb, 256, 0, s>>>(x_ptr, x_i8, sx, T, K, eff_ldx);
    }
    return dispatch_kgrp128_imma(x_i8, w_i8, sx, sw, y_f32, false, T, N, K, eff_ldy, beta, s);
}

bool gdn_kgrp128_imma_x_w_prequant_agx(const int8_t* x_i8, const float* sx,
                                       const int8_t* w_i8, const float* sw,
                                       float* y_f32, int64_t T, int64_t N, int64_t K,
                                       int64_t ldy, float beta, void* stream) noexcept {
    if (!x_i8 || !sx || !w_i8 || !sw || !y_f32) return false;
    if (((reinterpret_cast<uintptr_t>(x_i8) | reinterpret_cast<uintptr_t>(w_i8)) & 15u) != 0u) return false;
    if (((reinterpret_cast<uintptr_t>(sx) | reinterpret_cast<uintptr_t>(sw)) & 3u) != 0u) return false;
    if (T <= 0 || N <= 0 || K < 128 || (K & 127) != 0 || (N & 1) != 0) return false;
    const int64_t eff_ldy = (ldy > 0) ? ldy : N;
    return dispatch_kgrp128_imma(x_i8, w_i8, sx, sw, y_f32, false, T, N, K, eff_ldy, beta,
                                 static_cast<cudaStream_t>(stream));
}

bool pf_gdn_kgrp128_alloc_x_slot_agx(int dev, const uint16_t* y16_key, int64_t T, int64_t K,
                                     void* stream, int8_t*& x_i8_out, float*& sx_out) noexcept {
    x_i8_out = nullptr;
    sx_out = nullptr;
    if (dev < 0 || dev >= kK128SlotMaxDevs || !y16_key || T <= 0 || K < 128 || (K & 127) != 0) return false;
    auto a256 = [](size_t v) { return (v + 255u) & ~size_t(255u); };
    const size_t xi8_b = a256(static_cast<size_t>(T) * static_cast<size_t>(K));
    const size_t sx_b  = a256(static_cast<size_t>(K >> 7) * static_cast<size_t>(T) * sizeof(float));
    const size_t need  = xi8_b + sx_b;
    constexpr size_t kMaxSlotBytes = 32ull << 20;
    constexpr size_t kMinFreeBytes = 600ull << 20;
    if (need > kMaxSlotBytes) return false;

    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    auto& sl = k128_x_slot_for(dev);
    std::lock_guard<std::mutex> lk(sl.mu);
    sl.valid = false;
    if (need > sl.cap) {
        if (k128_stream_is_capturing(cs)) {
            return false;
        }
        size_t fb = 0, tb = 0;
        const size_t alloc = (need + 65535u) & ~size_t(65535u);
        if (cudaMemGetInfo(&fb, &tb) != cudaSuccess || fb + sl.cap < alloc + kMinFreeBytes) {
            (void) cudaGetLastError();
            return false;
        }
        if (sl.buf != nullptr) {
            const cudaError_t se = (sl.has_stream && sl.stream != stream)
                ? cudaDeviceSynchronize()
                : cudaStreamSynchronize(cs);
            if (se != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            (void) cudaFree(sl.buf);
            sl.buf = nullptr;
            sl.cap = 0;
            sl.stream = nullptr;
            sl.has_stream = false;
        }
        if (cudaMalloc(&sl.buf, alloc) != cudaSuccess || sl.buf == nullptr) {
            (void) cudaGetLastError();
            sl.buf = nullptr;
            sl.cap = 0;
            return false;
        }
        sl.cap = alloc;
    } else if (sl.buf != nullptr && sl.has_stream && sl.stream != stream) {
        if (k128_stream_is_capturing(cs)) {
            return false;
        }
        if (cudaDeviceSynchronize() != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    sl.sx_off = xi8_b;
    sl.key = y16_key;
    sl.T = T;
    sl.K = K;
    sl.stream = stream;
    sl.has_stream = true;
    x_i8_out = reinterpret_cast<int8_t*>(sl.buf);
    sx_out = reinterpret_cast<float*>(sl.buf + xi8_b);
    return true;
}

void pf_gdn_kgrp128_commit_x_slot_agx(int dev, const uint16_t* y16_key, int64_t T, int64_t K,
                                      void* stream) noexcept {
    if (dev < 0 || dev >= kK128SlotMaxDevs) return;
    auto& sl = k128_x_slot_for(dev);
    std::lock_guard<std::mutex> lk(sl.mu);
    if (sl.buf != nullptr && sl.key == y16_key && sl.T == T && sl.K == K &&
        sl.has_stream && sl.stream == stream) {
        sl.valid = true;
    }
}

bool pf_gdn_kgrp128_consume_x_slot_agx(int dev, const uint16_t* y16_key, int64_t T, int64_t K,
                                       void* stream, const int8_t*& x_i8_out, const float*& sx_out) noexcept {
    x_i8_out = nullptr;
    sx_out = nullptr;
    if (dev < 0 || dev >= kK128SlotMaxDevs || !y16_key) return false;
    auto& sl = k128_x_slot_for(dev);
    std::lock_guard<std::mutex> lk(sl.mu);
    if (!sl.valid || sl.buf == nullptr || sl.key != y16_key || sl.T != T || sl.K != K ||
        !sl.has_stream || sl.stream != stream) {
        return false;
    }
    sl.valid = false;
    x_i8_out = reinterpret_cast<const int8_t*>(sl.buf);
    sx_out = reinterpret_cast<const float*>(sl.buf + sl.sx_off);
    return true;
}

void pf_gdn_kgrp128_invalidate_x_slot_agx(void* stream) noexcept {
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kK128SlotMaxDevs) {
        (void) cudaGetLastError();
        return;
    }
    auto& sl = k128_x_slot_for(dev);
    std::lock_guard<std::mutex> lk(sl.mu);
    if ((sl.has_stream && sl.stream == stream) || stream == nullptr) sl.valid = false;
}

template <bool Z_BF16>
bool run_gdn_out_norm_impl(const float* y_in, const void* z_raw, const float* gamma,
                           float eps, uint16_t* y16, int64_t T, int hv, int head_dim,
                           int64_t ld16, bool out_bf16, void* stream) noexcept {
    if (!y_in || !z_raw || !gamma || !y16 || T <= 0 || hv <= 0 || (hv & 3) != 0 || head_dim != 128) return false;
    const int64_t eff_ld = (ld16 > 0) ? ld16 : static_cast<int64_t>(hv) * 128;
    const bool eff_bf16 = out_bf16 && (T >= 256);  // Gate BF16OUT strictly to T >= 256.
    const dim3 grid(static_cast<unsigned>(T), static_cast<unsigned>(hv >> 2), 1u);
    const cudaStream_t s = static_cast<cudaStream_t>(stream);

    int dev = -1;
    int8_t* k128_x = nullptr;
    float* k128_sx = nullptr;
    if (strata::agx::prefill_env().pf_kgrp128_out_sm89 && T >= 16 &&
        cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < kK128SlotMaxDevs) {
        (void) pf_gdn_kgrp128_alloc_x_slot_agx(dev, y16, T, static_cast<int64_t>(hv) * 128, stream, k128_x, k128_sx);
    }

    if (eff_bf16) {
        gdn_out_norm_bf16out_warp4_agx_kernel<true, Z_BF16><<<grid, 128u, 0, s>>>(
            y_in, z_raw, gamma, eps, y16, T, hv, eff_ld, k128_x, k128_sx);
    } else {
        gdn_out_norm_bf16out_warp4_agx_kernel<false, Z_BF16><<<grid, 128u, 0, s>>>(
            y_in, z_raw, gamma, eps, y16, T, hv, eff_ld, k128_x, k128_sx);
    }
    if (cudaGetLastError() != cudaSuccess) return false;
    if (k128_x != nullptr && dev >= 0) {
        pf_gdn_kgrp128_commit_x_slot_agx(dev, y16, T, static_cast<int64_t>(hv) * 128, stream);
    }
    return true;
}

bool gdn_out_norm_bf16out_agx(const float* y_in, const float* z, const float* gamma,
                              float eps, uint16_t* y16, int64_t T, int hv, int head_dim,
                              int64_t ld16, bool out_bf16, void* stream) noexcept {
    return run_gdn_out_norm_impl<false>(y_in, z, gamma, eps, y16, T, hv, head_dim, ld16, out_bf16, stream);
}

bool gdn_out_norm_zbf16_agx(const float* y_in, const uint16_t* z_bf16, const float* gamma,
                            float eps, uint16_t* y16, int64_t T, int hv, int head_dim,
                            int64_t ld16, bool out_bf16, void* stream) noexcept {
    return run_gdn_out_norm_impl<true>(y_in, z_bf16, gamma, eps, y16, T, hv, head_dim, ld16, out_bf16, stream);
}

}  // namespace strata::agx::cuda
