// src/agx/cuda/hc_wide_fused_agx.cu - Wide Coalesced Hyper-Connection Fusion Sidecar (SoA128),
// Unlocked BF16->FP32 Tensor Core Fused HC Down+SiLU (`STRATA_PF_HC_DOWN_SILU_BF16=1`), and
// K_GRP=32 INT8 IMMA Fused HC Down+SiLU (`STRATA_PF_HC_IMMA=1`, AoS Q8_0, SoA128 Q8_0 & BF16).
//
// Self-contained -rdc=false CUDA TU compiled into strata_kernels (0 B ptxas reg-spills on sm_86 & sm_89).

#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/env.hpp"
#include "strata/agx/env_prefill.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/fused_gr.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>

namespace strata::agx::cuda {
namespace {

constexpr int kHcN  = static_cast<int>(strata::core::kCompiledGeometry.n_embd); // 2048
constexpr int kHc   = static_cast<int>(strata::core::kCompiledGeometry.hc);     // 4
constexpr int kHcD  = kHcN * kHc;                                               // 8192
constexpr int kHcLR = static_cast<int>(strata::core::kCompiledGeometry.hc_lr);  // 256

// =================================================================================================
// 1. Retained Backwards-Compatible Entrypoint (`try_hc_wide_fused_agx`, agx_cuda_parity_test)
// =================================================================================================

__global__ void __launch_bounds__(256, 4)
hc_wide_fused_agx_kernel(const float* __restrict__ x,
                         const float* __restrict__ w,
                         float* __restrict__ out,
                         int rows, int cols, int n_streams) {
    const int r = static_cast<int>(blockIdx.y);
    if (r >= rows) return;
    const size_t x_row_off = static_cast<size_t>(r) * static_cast<size_t>(n_streams) * static_cast<size_t>(cols);
    const size_t o_row_off = static_cast<size_t>(r) * static_cast<size_t>(cols);
    const float* wr = w + static_cast<size_t>(r) * static_cast<size_t>(n_streams);

    const bool vec4 = ((cols & 3) == 0) &&
                      ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u);
    if (vec4) {
        const int c4 = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
        const int n4 = cols >> 2;
        if (c4 >= n4) return;
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int s = 0; s < n_streams; ++s) {
            const float ws = wr[s];
            const float4 xv = reinterpret_cast<const float4*>(x + x_row_off + static_cast<size_t>(s) * cols)[c4];
            acc.x = fmaf(ws, xv.x, acc.x);
            acc.y = fmaf(ws, xv.y, acc.y);
            acc.z = fmaf(ws, xv.z, acc.z);
            acc.w = fmaf(ws, xv.w, acc.w);
        }
        reinterpret_cast<float4*>(out + o_row_off)[c4] = acc;
    } else {
        const int c = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (c >= cols) return;
        float acc = 0.0f;
        for (int s = 0; s < n_streams; ++s) {
            acc = fmaf(wr[s], x[x_row_off + static_cast<size_t>(s) * cols + c], acc);
        }
        out[o_row_off + c] = acc;
    }
}

// =================================================================================================
// Shared Helpers for Prefill HC Down+SiLU Tensor Core Kernels (sm_80+)
// =================================================================================================

__device__ __forceinline__ uint16_t hc_f32_to_bf16(float v) {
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

// XOR swizzle for 64-byte SMEM rows (either 32 BF16 or 64 INT8 elements = 4 x 16B chunks/row).
__device__ __forceinline__ uint32_t hc_swz64_off(int row, int chunk16) {
    const int sw = chunk16 ^ ((row >> 1) & 3);
    return static_cast<uint32_t>((row << 6) | (sw << 4));
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void hc_cp16_z(uint32_t smem_dst, const void* gmem_src, int src_bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 : : "r"(smem_dst), "l"(gmem_src), "r"(src_bytes) : "memory");
}

__device__ __forceinline__ void hc_cp16_ca_z(uint32_t smem_dst, const void* gmem_src, int src_bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 : : "r"(smem_dst), "l"(gmem_src), "r"(src_bytes) : "memory");
}

__device__ __forceinline__ void hc_mma_bf16_m16n8k16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void hc_imma_s8_m16n8k32(int32_t (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    const int32_t z = 0;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
                   "r"(z), "r"(z), "r"(z), "r"(z));
}

__device__ __forceinline__ uint2 hc_bf16x8_to_q8_32(const uint4& v, float& out_scale) {
    const float f0 = __uint_as_float(v.x << 16);
    const float f1 = __uint_as_float(v.x & 0xffff0000u);
    const float f2 = __uint_as_float(v.y << 16);
    const float f3 = __uint_as_float(v.y & 0xffff0000u);
    const float f4 = __uint_as_float(v.z << 16);
    const float f5 = __uint_as_float(v.z & 0xffff0000u);
    const float f6 = __uint_as_float(v.w << 16);
    const float f7 = __uint_as_float(v.w & 0xffff0000u);
    float m = fmaxf(fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))),
                    fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7))));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
    out_scale = m * (1.0f / 127.0f);
    const float inv = (m > 1e-30f) ? (127.0f / m) : 0.0f;
    const int q0 = max(-127, min(127, __float2int_rn(f0 * inv)));
    const int q1 = max(-127, min(127, __float2int_rn(f1 * inv)));
    const int q2 = max(-127, min(127, __float2int_rn(f2 * inv)));
    const int q3 = max(-127, min(127, __float2int_rn(f3 * inv)));
    const int q4 = max(-127, min(127, __float2int_rn(f4 * inv)));
    const int q5 = max(-127, min(127, __float2int_rn(f5 * inv)));
    const int q6 = max(-127, min(127, __float2int_rn(f6 * inv)));
    const int q7 = max(-127, min(127, __float2int_rn(f7 * inv)));
    const uint32_t lo = (static_cast<uint32_t>(q0) & 0xffu) |
                        ((static_cast<uint32_t>(q1) & 0xffu) << 8) |
                        ((static_cast<uint32_t>(q2) & 0xffu) << 16) |
                        ((static_cast<uint32_t>(q3) & 0xffu) << 24);
    const uint32_t hi = (static_cast<uint32_t>(q4) & 0xffu) |
                        ((static_cast<uint32_t>(q5) & 0xffu) << 8) |
                        ((static_cast<uint32_t>(q6) & 0xffu) << 16) |
                        ((static_cast<uint32_t>(q7) & 0xffu) << 24);
    return make_uint2(lo, hi);
}
#endif

// =================================================================================================
// 2. Unlocked BF16->FP32 Tensor Core Fused HC Down + SiLU -> BF16 lo16
//    (`STRATA_PF_HC_DOWN_SILU_BF16=1`, default=0):
//    L2-optimal AM-GM tiling with circular multi-stage cp.async.ca (1 __syncthreads()/kc, 0 B ptxas reg-spills):
//      - BN=64,  STAGES=4 (T <= 2048): BM=64, BN=64,  BK=32, 256 thr (4M x 2N warps, 32 KiB SMEM,
//        128 CTAs @ T=2048 = 100% SM fill, 268 MB L2 vs 403 MB old / 570 MB 16x256, 2-stage prefetch).
//      - BN=128, STAGES=3 (T >  2048): BM=64, BN=128, BK=32, 256 thr (2M x 4N warps, 36 KiB SMEM,
//        128 CTAs @ T=4096 = 100% SM fill, 403 MB L2 vs 805 MB old, 2x B-fragment reuse).
//    Preserves exact upstream `* (1.0f / kHc)` before SiLU (matches prefill/kernels.cu gr_silu).
// =================================================================================================

constexpr int kBfBM = 64, kBfBK = 32;

template <int BN, int STAGES>
__global__ void __launch_bounds__(256, 2)
gr_down_silu_bf16_agx_kernel(const uint16_t* __restrict__ xn16, int64_t ldx,
                             const uint16_t* __restrict__ wd_bf16,
                             uint16_t* __restrict__ lo16,
                             int64_t T, int64_t D, int64_t LR) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800
    (void) xn16; (void) ldx; (void) wd_bf16; (void) lo16; (void) T; (void) D; (void) LR;
    return;
#else
    static_assert((BN == 64 && STAGES == 4) || (BN == 128 && STAGES == 3),
                  "gr_down_silu_bf16_agx_kernel supports <64,4> and <128,3>");
    constexpr int kTM          = (BN == 64) ? 1 : 2;
    constexpr int kBLoadIters  = BN / 64;             // 1 (BN=64) or 2 (BN=128)
    constexpr int kOutIters    = (kBfBM * BN) / (8 * 256);  // 2 (BN=64) or 4 (BN=128)
    constexpr int kRowVecShift = (BN == 64) ? 3 : 4;  // 8 or 16 uint4s per output row
    constexpr int kRowVecMask  = (1 << kRowVecShift) - 1;

    union BfSmem {
        struct {
            __align__(16) uint16_t sA[kBfBM][kBfBK];  // 4,096 B (64 B/row XOR-swizzled)
            __align__(16) uint16_t sB[BN][kBfBK];     // 4,096 B (BN=64) or 8,192 B (BN=128)
        } g[STAGES];                                  // 32,768 B (<64,4>) or 36,864 B (<128,3>)
        __align__(16) uint16_t sOut[kBfBM][BN];       //  8,192 B or 16,384 B epilogue staging
    };
    static_assert(sizeof(BfSmem) == static_cast<size_t>(STAGES) *
                                    (static_cast<size_t>(kBfBM + BN) * kBfBK * sizeof(uint16_t)),
                  "gr_down_silu_bf16_agx_kernel SMEM layout");
    __shared__ BfSmem sm;

    constexpr uint32_t kStageBytes = static_cast<uint32_t>(sizeof(sm.g[0]));
    const uint32_t sA_base = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.g[0].sA[0][0]));
    const uint32_t sB_base = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.g[0].sB[0][0]));

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = (BN == 64) ? (warp >> 1) : (warp >> 2);  // 0..3 (BN=64) or 0..1 (BN=128)
    const int wn   = (BN == 64) ? (warp & 1)  : (warp & 3);   // 0..1 (BN=64) or 0..3 (BN=128)
    const int ep_g = lane >> 2;
    const int ep_t = lane & 3;
    const int a_lane_row = lane & 15;
    const int a_lane_c   = (lane >> 4) & 1;
    const int b_lane_row = ((lane >> 4) << 3) | (lane & 7);
    const int b_lane_c   = (lane >> 3) & 1;

    const int n0 = static_cast<int>(blockIdx.x) * BN;
    const int64_t t0 = static_cast<int64_t>(blockIdx.y) * kBfBM;
    const int ld_row = tid >> 2;    // 0..63
    const int ld_ch  = tid & 3;     // 0..3 (16 B = 8 BF16 elems)
    const uint32_t ld_a_swz = hc_swz64_off(ld_row, ld_ch);
    const int64_t gm_a = t0 + ld_row;
    const bool ok_a = (gm_a < T);
    const uint16_t* const xn_row = xn16 + (ok_a ? gm_a : 0) * ldx + (ld_ch << 3);
    const int sb_a = ok_a ? 16 : 0;
    const int nk = static_cast<int>(D / kBfBK);

    float acc[kTM][4][4];
#pragma unroll
    for (int tm = 0; tm < kTM; ++tm) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            acc[tm][s][0] = 0.0f; acc[tm][s][1] = 0.0f;
            acc[tm][s][2] = 0.0f; acc[tm][s][3] = 0.0f;
        }
    }

    auto issue_stage = [&](int kc, int slot) {
        const uint32_t st_off = static_cast<uint32_t>(slot) * kStageBytes;
        const uint32_t sA_b = sA_base + st_off;
        const uint32_t sB_b = sB_base + st_off;
        const int64_t gk = static_cast<int64_t>(kc) * kBfBK;
        hc_cp16_ca_z(sA_b + ld_a_swz, xn_row + gk, sb_a);
#pragma unroll
        for (int it = 0; it < kBLoadIters; ++it) {
            const int br = ld_row + it * 64;
            const int gn = n0 + br;
            const int sb_b = (gn < LR) ? 16 : 0;
            hc_cp16_ca_z(sB_b + hc_swz64_off(br, ld_ch),
                         wd_bf16 + static_cast<size_t>(gn < LR ? gn : 0) * static_cast<size_t>(D) + gk + (ld_ch << 3),
                         sb_b);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    // Circular multi-stage ring prologue: STAGES=4 keeps 2 stages in flight; STAGES=3 keeps 1.
    // Every reused slot was last read at kc-2, strictly before the kc-1 __syncthreads() -> 0 WAR races.
    issue_stage(0, 0);
    if constexpr (STAGES == 4) {
        if (nk > 1) issue_stage(1, 1);
    }

    int cur_slot = 0;
    int nxt_slot = 1;
    (void) cur_slot;
    (void) nxt_slot;
#pragma unroll 1
    for (int kc = 0; kc < nk; ++kc) {
        int slot = 0;
        if constexpr (STAGES == 4) {
            if (kc + 2 < nk) {
                issue_stage(kc + 2, (kc + 2) & 3);
                asm volatile("cp.async.wait_group 2;\n" ::: "memory");
            } else if (kc + 1 < nk) {
                asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            }
            slot = kc & 3;
        } else {
            if (kc + 1 < nk) {
                issue_stage(kc + 1, nxt_slot);
                asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            }
            slot = cur_slot;
            if (++cur_slot == 3) cur_slot = 0;
            if (++nxt_slot == 3) nxt_slot = 0;
        }
        __syncthreads();

        const uint32_t st_off = static_cast<uint32_t>(slot) * kStageBytes;
        const uint32_t sA_b = sA_base + st_off;
        const uint32_t sB_b = sB_base + st_off;
        const int br0 = wn * 32 + b_lane_row;
        const int br1 = br0 + 16;
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint32_t b0[4], b1[4];
            const uint32_t b0_addr = sB_b + hc_swz64_off(br0, (ks << 1) | b_lane_c);
            const uint32_t b1_addr = sB_b + hc_swz64_off(br1, (ks << 1) | b_lane_c);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(b0[0]), "=r"(b0[1]), "=r"(b0[2]), "=r"(b0[3]) : "r"(b0_addr) : "memory");
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(b1[0]), "=r"(b1[1]), "=r"(b1[2]), "=r"(b1[3]) : "r"(b1_addr) : "memory");
#pragma unroll
            for (int tm = 0; tm < kTM; ++tm) {
                uint32_t a[4];
                const int ar = wm * (kTM * 16) + tm * 16 + a_lane_row;
                const uint32_t a_addr = sA_b + hc_swz64_off(ar, (ks << 1) | a_lane_c);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(a_addr) : "memory");
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const uint32_t bl = (s < 2) ? b0[s * 2]     : b1[(s - 2) * 2];
                    const uint32_t bh = (s < 2) ? b0[s * 2 + 1] : b1[(s - 2) * 2 + 1];
                    hc_mma_bf16_m16n8k16(acc[tm][s], a, bl, bh);
                }
            }
        }
    }
    __syncthreads();  // Separate last-kc SMEM reads from sm.sOut union writes.

    const float inv_hc = 1.0f / static_cast<float>(kHc);
#pragma unroll
    for (int tm = 0; tm < kTM; ++tm) {
        const int r0 = wm * (kTM * 16) + tm * 16 + ep_g;
        const int r1 = r0 + 8;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int col = wn * 32 + s * 8 + 2 * ep_t;
            const float x0 = acc[tm][s][0] * inv_hc, x1 = acc[tm][s][1] * inv_hc;
            const float x2 = acc[tm][s][2] * inv_hc, x3 = acc[tm][s][3] * inv_hc;
            const uint16_t h0 = hc_f32_to_bf16(x0 / (1.0f + __expf(-x0)));
            const uint16_t h1 = hc_f32_to_bf16(x1 / (1.0f + __expf(-x1)));
            const uint16_t h2 = hc_f32_to_bf16(x2 / (1.0f + __expf(-x2)));
            const uint16_t h3 = hc_f32_to_bf16(x3 / (1.0f + __expf(-x3)));
            *reinterpret_cast<uint32_t*>(&sm.sOut[r0][col]) = static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
            *reinterpret_cast<uint32_t*>(&sm.sOut[r1][col]) = static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16);
        }
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < kOutIters; ++k) {
        const int idx   = tid + k * 256;
        const int out_r = idx >> kRowVecShift;
        const int out_q = idx & kRowVecMask;
        const int64_t t = t0 + out_r;
        if (t < T && (n0 + (out_q << 3)) < LR) {
            *reinterpret_cast<uint4*>(lo16 + t * LR + n0 + (out_q << 3)) =
                *reinterpret_cast<const uint4*>(&sm.sOut[out_r][out_q << 3]);
        }
    }
#endif
}

// =================================================================================================
// 3. K_GRP=32 INT8 IMMA Fused HC Down + SiLU -> BF16 lo16
//    (`STRATA_PF_HC_IMMA=1`, T >= 256, default=0):
//    W_LAYOUT: 0 = AoS Q8_0 (34 B/32 elems, coalesced LDG.32 + shfl/funnelshift), 2 = BF16 Q8_32.
//    32x64 tile (2x2 warps = 128 thr, 13,824 B double-buffered SMEM, 4 CTAs/SM, STACK:0 LOCAL:0).
// =================================================================================================

constexpr int kGdiBM = 32, kGdiBN = 64, kGdiBK = 64;

template <int W_LAYOUT>
__global__ void __launch_bounds__(128, 4)
gr_down_silu_q8_imma_agx_kernel(const uint16_t* __restrict__ xn16, int64_t ldx,
                                const void* __restrict__ wd_raw,
                                uint16_t* __restrict__ lo16,
                                int64_t T) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800
    (void) xn16; (void) ldx; (void) wd_raw; (void) lo16; (void) T;
    return;
#else
    if constexpr ((kHcD % kGdiBK) != 0 || (kHcLR % kGdiBN) != 0) {
        (void) xn16; (void) ldx; (void) wd_raw; (void) lo16; (void) T;
        return;
    } else {
        union DownImmaSmem {
            struct {
                __align__(16) int8_t sA[kGdiBM][kGdiBK];   // 2,048 B (XOR-swizzled via hc_swz64_off)
                __align__(16) int8_t sB[kGdiBN][kGdiBK];   // 4,096 B (XOR-swizzled via hc_swz64_off)
                float sSx[kGdiBM][2];                      //   256 B
                float sSw[kGdiBN][2];                      //   512 B
            } g[2];                                        // 13,824 B double-buffered
            __align__(16) uint16_t sOut[kGdiBM][kGdiBN];   //  4,096 B
        };
        static_assert(sizeof(DownImmaSmem) == 13824u, "gr_down_silu_q8_imma_agx_kernel SMEM budget");
        __shared__ DownImmaSmem sm;

        const uint32_t sA_base0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.g[0].sA[0][0]));
        const uint32_t sA_base1 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.g[1].sA[0][0]));
        const uint32_t sB_base0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.g[0].sB[0][0]));
        const uint32_t sB_base1 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.g[1].sB[0][0]));

        const int tid  = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int wm   = warp >> 1;
        const int wn   = warp & 1;
        const int ep_g = lane >> 2;
        const int ep_t = lane & 3;
        const int a_lane_row = lane & 15;
        const int a_lane_c   = (lane >> 4) & 1;
        const int b_lane_row = ((lane >> 4) << 3) | (lane & 7);
        const int b_lane_c   = (lane >> 3) & 1;
        const int n0   = static_cast<int>(blockIdx.x) * kGdiBN;
        const int64_t t0 = static_cast<int64_t>(blockIdx.y) * kGdiBM;

        float acc[4][4];
#pragma unroll
        for (int s = 0; s < 4; ++s) acc[s][0] = acc[s][1] = acc[s][2] = acc[s][3] = 0.0f;

        const uint8_t*  const w_u8  = reinterpret_cast<const uint8_t*>(wd_raw);
        const uint16_t* const w_u16 = reinterpret_cast<const uint16_t*>(wd_raw);
        const int sub     = tid & 3;
        const int grp_tid = tid >> 2;  // 0..31
        const int hw      = tid >> 4;  // 0..7
        const int hl      = tid & 15;  // 0..15
        constexpr int kNK = kHcD / kGdiBK;

        auto load_tile = [&](int kc, int buf) {
            uint8_t* const sA_bytes = reinterpret_cast<uint8_t*>(&sm.g[buf].sA[0][0]);
            uint8_t* const sB_bytes = reinterpret_cast<uint8_t*>(&sm.g[buf].sB[0][0]);
#pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int blk_id = it * 32 + grp_tid;
                const int r  = blk_id >> 1;
                const int ks = blk_id & 1;
                const int64_t t = (t0 + r < T) ? (t0 + r) : (T - 1);
                const uint4 xv = *reinterpret_cast<const uint4*>(
                    xn16 + t * ldx + kc * kGdiBK + ks * 32 + (sub << 3));
                float sx = 0.0f;
                const uint2 qx = hc_bf16x8_to_q8_32(xv, sx);
                const uint32_t off = hc_swz64_off(r, (ks << 1) | (sub >> 1)) + static_cast<uint32_t>((sub & 1) << 3);
                *reinterpret_cast<uint2*>(sA_bytes + off) = qx;
                if (sub == 0) sm.g[buf].sSx[r][ks] = sx;
            }
            if constexpr (W_LAYOUT == 0) {
                // Coalesced 32-bit loads across 68 B (2 contiguous Q8_0 blocks): 0 LDG.U16, 0-way SMEM conflicts.
#pragma unroll 2
                for (int it = 0; it < 8; ++it) {
                    const int r = it * 8 + hw;
                    const int row = n0 + r;
                    const uint32_t* const p32 = reinterpret_cast<const uint32_t*>(
                        w_u8 + (static_cast<size_t>(row) * (kHcD / 32) + static_cast<size_t>(kc * 2)) * 34u);
                    const uint32_t u_cur  = __ldg(p32 + hl);
                    const uint32_t u_last = (hl == 15) ? __ldg(p32 + 16) : 0u;
                    const uint32_t u_next = __shfl_down_sync(0xffffffffu, u_cur, 1);
                    const uint32_t qw = (hl < 8) ? __funnelshift_r(u_cur, u_next, 16)
                                                 : ((hl < 15) ? u_next : u_last);
                    if (hl == 0) {
                        sm.g[buf].sSw[r][0] = __half2float(__ushort_as_half(static_cast<uint16_t>(u_cur & 0xffffu)));
                    }
                    if (hl == 8) {
                        sm.g[buf].sSw[r][1] = __half2float(__ushort_as_half(static_cast<uint16_t>(u_cur >> 16)));
                    }
                    const uint32_t off = hc_swz64_off(r, hl >> 2) + static_cast<uint32_t>((hl & 3) << 2);
                    *reinterpret_cast<uint32_t*>(sB_bytes + off) = qw;
                }
            } else if constexpr (W_LAYOUT == 1) {
                if constexpr ((kHcN % 1024) == 0) {
                    // Native SoA128 Q8_0 loader (matches gr_repack_hc_down_soa128_kernel for Q8_KC == 1024).
                    const int kchunk = kc >> 4;
                    const int b_in = (kc & 15) * 2 + (hl >> 3);
                    const int s_soa = b_in >> 2;
                    const int s_hi = s_soa >> 2;
                    const int comp = s_soa & 3;
                    const int lane_soa = ((b_in & 3) << 3) | (hl & 7);
                    const size_t q_off = static_cast<size_t>(kchunk) * 1024u +
                                         static_cast<size_t>(s_hi * 32 + lane_soa) * 16u +
                                         static_cast<size_t>(comp) * 4u;
                    const uint16_t* const d_base =
                        reinterpret_cast<const uint16_t*>(w_u8 + static_cast<size_t>(kHcLR) * static_cast<size_t>(kHcD));
#pragma unroll 2
                    for (int it = 0; it < 8; ++it) {
                        const int r = it * 8 + hw;
                        const int row = n0 + r;
                        const uint32_t qw = __ldg(reinterpret_cast<const uint32_t*>(
                            w_u8 + static_cast<size_t>(row) * static_cast<size_t>(kHcD) + q_off));
                        if (hl == 0 || hl == 8) {
                            const uint16_t* const d_row =
                                d_base + static_cast<size_t>(row) * static_cast<size_t>(kHcD / 32) + static_cast<size_t>(kc * 2);
                            sm.g[buf].sSw[r][hl >> 3] = __half2float(__ushort_as_half(__ldg(d_row + (hl >> 3))));
                        }
                        const uint32_t off = hc_swz64_off(r, hl >> 2) + static_cast<uint32_t>((hl & 3) << 2);
                        *reinterpret_cast<uint32_t*>(sB_bytes + off) = qw;
                    }
                }
            } else {
#pragma unroll 1
                for (int it = 0; it < 4; ++it) {
                    const int blk_id = it * 32 + grp_tid;
                    const int r   = blk_id >> 1;
                    const int ks  = blk_id & 1;
                    const int row = n0 + r;
                    const uint4 wv = *reinterpret_cast<const uint4*>(
                        w_u16 + static_cast<size_t>(row) * static_cast<size_t>(kHcD) + kc * kGdiBK + ks * 32 + (sub << 3));
                    float sw = 0.0f;
                    const uint2 qw = hc_bf16x8_to_q8_32(wv, sw);
                    if (sub == 0) sm.g[buf].sSw[r][ks] = sw;
                    const uint32_t off = hc_swz64_off(r, (ks << 1) | (sub >> 1)) + static_cast<uint32_t>((sub & 1) << 3);
                    *reinterpret_cast<uint2*>(sB_bytes + off) = qw;
                }
            }
        };

        auto compute_tile = [&](int buf) {
            const uint32_t sA_b = (buf == 0) ? sA_base0 : sA_base1;
            const uint32_t sB_b = (buf == 0) ? sB_base0 : sB_base1;
            const int ar  = wm * 16 + a_lane_row;
            const int br0 = wn * 32 + b_lane_row;
            const int br1 = br0 + 16;
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                uint32_t a[4], b0[4], b1[4];
                const uint32_t a_addr  = sA_b + hc_swz64_off(ar,  (ks << 1) | a_lane_c);
                const uint32_t b0_addr = sB_b + hc_swz64_off(br0, (ks << 1) | b_lane_c);
                const uint32_t b1_addr = sB_b + hc_swz64_off(br1, (ks << 1) | b_lane_c);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(a_addr) : "memory");
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(b0[0]), "=r"(b0[1]), "=r"(b0[2]), "=r"(b0[3]) : "r"(b0_addr) : "memory");
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(b1[0]), "=r"(b1[1]), "=r"(b1[2]), "=r"(b1[3]) : "r"(b1_addr) : "memory");
                const float sx0 = sm.g[buf].sSx[wm * 16 + ep_g][ks];
                const float sx1 = sm.g[buf].sSx[wm * 16 + ep_g + 8][ks];
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const int col_b = wn * 32 + s * 8 + ep_t * 2;
                    const float sw0 = sm.g[buf].sSw[col_b][ks];
                    const float sw1 = sm.g[buf].sSw[col_b + 1][ks];
                    const uint32_t bl = (s < 2) ? b0[s * 2]     : b1[(s - 2) * 2];
                    const uint32_t bh = (s < 2) ? b0[s * 2 + 1] : b1[(s - 2) * 2 + 1];
                    int32_t d[4];
                    hc_imma_s8_m16n8k32(d, a, bl, bh);
                    acc[s][0] = fmaf(static_cast<float>(d[0]), sx0 * sw0, acc[s][0]);
                    acc[s][1] = fmaf(static_cast<float>(d[1]), sx0 * sw1, acc[s][1]);
                    acc[s][2] = fmaf(static_cast<float>(d[2]), sx1 * sw0, acc[s][2]);
                    acc[s][3] = fmaf(static_cast<float>(d[3]), sx1 * sw1, acc[s][3]);
                }
            }
        };

        load_tile(0, 0);
        __syncthreads();
#pragma unroll 1
        for (int kc = 0; kc < kNK; ++kc) {
            const int buf = kc & 1;
            if (kc + 1 < kNK) load_tile(kc + 1, buf ^ 1);
            compute_tile(buf);
            __syncthreads();
        }

        const float inv_hc = 1.0f / static_cast<float>(kHc);
        const int r0 = wm * 16 + ep_g;
        const int r1 = r0 + 8;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int col = wn * 32 + s * 8 + 2 * ep_t;
            const float x0 = acc[s][0] * inv_hc, x1 = acc[s][1] * inv_hc;
            const float x2 = acc[s][2] * inv_hc, x3 = acc[s][3] * inv_hc;
            const uint16_t h0 = hc_f32_to_bf16(x0 / (1.0f + __expf(-x0)));
            const uint16_t h1 = hc_f32_to_bf16(x1 / (1.0f + __expf(-x1)));
            const uint16_t h2 = hc_f32_to_bf16(x2 / (1.0f + __expf(-x2)));
            const uint16_t h3 = hc_f32_to_bf16(x3 / (1.0f + __expf(-x3)));
            *reinterpret_cast<uint32_t*>(&sm.sOut[r0][col]) = static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
            *reinterpret_cast<uint32_t*>(&sm.sOut[r1][col]) = static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16);
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int idx   = tid + k * 128;
            const int out_r = idx >> 3;
            const int out_q = idx & 7;
            const int64_t t = t0 + out_r;
            if (t < T) {
                *reinterpret_cast<uint4*>(lo16 + t * kHcLR + n0 + (out_q << 3)) =
                    *reinterpret_cast<const uint4*>(&sm.sOut[out_r][out_q << 3]);
            }
        }
    }
#endif
}

bool hc_wide_stream_is_capturing_fail_closed(cudaStream_t s) noexcept {
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cap_st) != cudaSuccess) {
        (void) cudaGetLastError();
        return true;  // fail closed on capture-status query error
    }
    return cap_st != cudaStreamCaptureStatusNone;
}

bool ensure_down_silu_bf16_dev_ok(cudaStream_t s = nullptr) noexcept {
    static std::mutex mu;
    static std::atomic<int> dev_ok[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    int cur = dev_ok[dev].load(std::memory_order_acquire);
    if (cur != 0) return cur > 0;
    std::lock_guard<std::mutex> lk(mu);
    cur = dev_ok[dev].load(std::memory_order_relaxed);
    if (cur != 0) return cur > 0;
    // Never call cudaFuncSetAttribute during active CUDA Graph capture (fail closed without caching).
    if (hc_wide_stream_is_capturing_fail_closed(s)) return false;
    int maj = 0;
    const bool ok = (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) && (maj >= 8);
    if (ok) {
        (void) cudaFuncSetAttribute(gr_down_silu_bf16_agx_kernel<64, 4>,
                                    cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared);
        (void) cudaFuncSetAttribute(gr_down_silu_bf16_agx_kernel<128, 3>,
                                    cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared);
    }
    (void) cudaGetLastError();
    dev_ok[dev].store(ok ? 1 : -1, std::memory_order_release);
    return ok;
}

bool ensure_down_silu_q8_imma_dev_ok() noexcept {
    static std::mutex mu;
    static std::atomic<int> dev_ok[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    int cur = dev_ok[dev].load(std::memory_order_acquire);
    if (cur != 0) return cur > 0;
    std::lock_guard<std::mutex> lk(mu);
    cur = dev_ok[dev].load(std::memory_order_relaxed);
    if (cur != 0) return cur > 0;
    int maj = 0;
    const bool ok = (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) && (maj >= 8);
    (void) cudaGetLastError();
    dev_ok[dev].store(ok ? 1 : -1, std::memory_order_release);
    return ok;
}

}  // namespace

bool try_hc_wide_fused_agx(const void* x, const void* w, void* out,
                           int rows, int cols, int n_streams, void* stream) noexcept {
    if (x == nullptr || w == nullptr || out == nullptr) return false;
    if (rows <= 0 || cols <= 0 || n_streams <= 0) return false;
    const bool vec4 = ((cols & 3) == 0) &&
                      ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u);
    const int work_x = vec4 ? (cols >> 2) : cols;
    const dim3 grid(static_cast<unsigned>((work_x + 255) / 256), static_cast<unsigned>(rows));
    hc_wide_fused_agx_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(x), static_cast<const float*>(w), static_cast<float*>(out),
        rows, cols, n_streams);
    return cudaGetLastError() == cudaSuccess;
}

bool try_pf_hc_down_silu_bf16_direct_agx(const uint16_t* xn16, int64_t ldx, const uint16_t* wd_bf16,
                                         uint16_t* lo16, int64_t T, int64_t D, int64_t LR, void* stream) noexcept {
    if (!xn16 || !wd_bf16 || !lo16 || T <= 0 || D <= 0 || LR <= 0) return false;
    if ((D % kBfBK) != 0 || (LR % 64) != 0 || (ldx & 7) != 0 || ldx < D) return false;
    if (((reinterpret_cast<uintptr_t>(xn16) | reinterpret_cast<uintptr_t>(wd_bf16) |
          reinterpret_cast<uintptr_t>(lo16)) & 15u) != 0u) {
        return false;
    }
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (!ensure_down_silu_bf16_dev_ok(s)) return false;
    if (T > 2048 && (LR % 128) == 0) {
        const dim3 grid(static_cast<unsigned>(LR / 128),
                        static_cast<unsigned>((T + kBfBM - 1) / kBfBM));
        gr_down_silu_bf16_agx_kernel<128, 3><<<grid, 256u, 0, s>>>(
            xn16, ldx, wd_bf16, lo16, T, D, LR);
    } else {
        const dim3 grid(static_cast<unsigned>(LR / 64),
                        static_cast<unsigned>((T + kBfBM - 1) / kBfBM));
        gr_down_silu_bf16_agx_kernel<64, 4><<<grid, 256u, 0, s>>>(
            xn16, ldx, wd_bf16, lo16, T, D, LR);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool try_pf_hc_down_silu_q8_imma_direct_agx(const uint16_t* xn16, int64_t ldx, const void* wd_raw,
                                            int w_layout, uint16_t* lo16, int64_t T, int64_t D, int64_t LR,
                                            void* stream) noexcept {
    if (!xn16 || !wd_raw || !lo16 || T <= 0 || D != kHcD || LR != kHcLR) return false;
    if ((ldx & 7) != 0 || ldx < D) return false;
    if (((reinterpret_cast<uintptr_t>(xn16) | reinterpret_cast<uintptr_t>(lo16)) & 15u) != 0u) return false;
    if ((w_layout == 1 || w_layout == 2) && (reinterpret_cast<uintptr_t>(wd_raw) & 15u) != 0u) return false;
    if (w_layout == 1 && (kHcN % 1024) != 0) return false;
    if (w_layout == 0 && (reinterpret_cast<uintptr_t>(wd_raw) & 3u) != 0u) return false;
    if (!ensure_down_silu_q8_imma_dev_ok()) return false;

    const dim3 grid(static_cast<unsigned>(kHcLR / kGdiBN),
                    static_cast<unsigned>((T + kGdiBM - 1) / kGdiBM));
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (w_layout == 0) {
        gr_down_silu_q8_imma_agx_kernel<0><<<grid, 128u, 0, s>>>(xn16, ldx, wd_raw, lo16, T);
    } else if (w_layout == 1) {
        gr_down_silu_q8_imma_agx_kernel<1><<<grid, 128u, 0, s>>>(xn16, ldx, wd_raw, lo16, T);
    } else if (w_layout == 2) {
        gr_down_silu_q8_imma_agx_kernel<2><<<grid, 128u, 0, s>>>(xn16, ldx, wd_raw, lo16, T);
    } else {
        return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

bool try_pf_hc_down_silu_agx(const uint16_t* xn16, int64_t ldx,
                             const void* wd_bf16, const void* wd_hc_q8, bool wd_is_bf16,
                             uint16_t* lo16, int64_t T, int64_t D, int64_t LR, void* stream) noexcept {
    const auto& e = strata::agx::env();
    if (e.pf_hc_down_silu_bf16 && wd_is_bf16 && wd_bf16 != nullptr && T >= 16) {
        if (try_pf_hc_down_silu_bf16_direct_agx(
                xn16, ldx, static_cast<const uint16_t*>(wd_bf16), lo16, T, D, LR, stream)) {
            static std::atomic<bool> s_logged_hc_bf16{false};
            if (!s_logged_hc_bf16.exchange(true, std::memory_order_relaxed)) {
                std::fprintf(stderr, "[strata-agx] pf_hc_down_silu_bf16: active\n");
            }
            return true;
        }
    }
    if (e.pf_hc_imma && T >= 256) {
        if (wd_hc_q8 != nullptr) {
            const int layout = strata::kernels::fused_gr_hc_soa128_enabled() ? 1 : 0;
            if (try_pf_hc_down_silu_q8_imma_direct_agx(xn16, ldx, wd_hc_q8, layout, lo16, T, D, LR, stream)) {
                static std::atomic<bool> s_logged_hc_imma{false};
                if (!s_logged_hc_imma.exchange(true, std::memory_order_relaxed)) {
                    std::fprintf(stderr, "[strata-agx] pf_hc_imma: active (layout=%d)\n", layout);
                }
                return true;
            }
        }
        if (wd_is_bf16 && wd_bf16 != nullptr) {
            if (try_pf_hc_down_silu_q8_imma_direct_agx(xn16, ldx, wd_bf16, 2, lo16, T, D, LR, stream)) {
                static std::atomic<bool> s_logged_hc_imma_bf16{false};
                if (!s_logged_hc_imma_bf16.exchange(true, std::memory_order_relaxed)) {
                    std::fprintf(stderr, "[strata-agx] pf_hc_imma: active (layout=2)\n");
                }
                return true;
            }
        }
    }
    return false;
}

// =================================================================================================
// 4. Fused HC Up-Projection + Residual Mix -> Optional FP32/BF16/FP16 + Canonical 80B Q8_1 `Xa`
//    (`try_pf_hc_upmix_q8_agx`, `BM=32, BD=64, BK=32`, 256 thr, 36 KiB SMEM, 2 CTAs/SM, 0 B ptxas reg-spills):
//    - Emits exact 64-elem 80B canonical Q8_1 blocks (bit-identical to `quant_act_nat_kernel`) directly
//      from SMEM epilogue, skipping dead `mixed_f32` (16 MiB/L) and dead `mixed_h` (8 MiB/L) when null.
// =================================================================================================

namespace {

constexpr int kUqBM = 32;
constexpr int kUqBD = 64;
constexpr int kUqBK = 32;
constexpr int kUqHC = 4;

__device__ __forceinline__ uint16_t hc_f32_to_f16_sat(float x) {
    const float cl = isfinite(x) ? fminf(fmaxf(x, -65504.0f), 65504.0f) : 0.0f;
    return __half_as_ushort(__float2half_rn(cl));
}

__global__ void __launch_bounds__(256, 2)
gr_upmix_q8_agx_kernel(const uint16_t* __restrict__ lo16,
                       const uint16_t* __restrict__ wu_bf16,
                       const float* __restrict__ R,
                       const float* __restrict__ grs,
                       const float* __restrict__ w_norm,
                       float* __restrict__ mixed_f32,
                       uint16_t* __restrict__ mixed_bf,
                       uint16_t* __restrict__ mixed_h,
                       uint8_t* __restrict__ xq_q8_1,
                       int64_t T, int64_t N, int64_t LR) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800
    (void) lo16; (void) wu_bf16; (void) R; (void) grs; (void) w_norm;
    (void) mixed_f32; (void) mixed_bf; (void) mixed_h; (void) xq_q8_1;
    (void) T; (void) N; (void) LR;
    return;
#else
    union UpQ8Smem {
        struct {
            __align__(16) uint16_t sA[kUqBM][kUqBK];             //  2,048 B
            __align__(16) uint16_t sB[kUqHC * kUqBD][kUqBK];     // 16,384 B
        } g[2];                                                  // 36,864 B
        struct {
            __align__(16) float sR[kUqBM][kUqBD];                //  8,192 B (XOR-swizzled float4)
            __align__(16) float sRs[kUqBM][kUqHC];               //    512 B
            __align__(16) float sW[kUqHC][kUqBD];                //  1,024 B
            __align__(16) uint8_t pad_[8704];                    // pad to 18,432 B == sizeof(g[0])
        } ep[2];                                                 // 36,864 B
        __align__(16) float sF[kUqBM][kUqBD + 4];                //  8,704 B (0 bank conflicts)
    };
    static_assert(sizeof(UpQ8Smem) == 36864u, "gr_upmix_q8_agx_kernel SMEM budget");
    __shared__ UpQ8Smem sm;

    const uint32_t sA_b0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.g[0].sA[0][0]));
    const uint32_t sA_b1 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.g[1].sA[0][0]));
    const uint32_t sB_b0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.g[0].sB[0][0]));
    const uint32_t sB_b1 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.g[1].sB[0][0]));

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int wm   = warp >> 2;  // 0..1 (16 tokens/warp)
    const int wn   = warp & 3;   // 0..3 (16 cols/warp)
    const int ep_g = lane >> 2;  // 0..7
    const int ep_t = lane & 3;   // 0..3
    const int a_lane_row = lane & 15;
    const int a_lane_c   = (lane >> 4) & 1;
    const int b_lane_row = ((lane >> 4) << 3) | (lane & 7);
    const int b_lane_c   = (lane >> 3) & 1;

    const int64_t t0 = static_cast<int64_t>(blockIdx.y) * kUqBM;
    const int64_t d0 = static_cast<int64_t>(blockIdx.x) * kUqBD;
    const int64_t D  = N * kUqHC;
    const int nk     = static_cast<int>(LR / kUqBK);
    const int init_buf = ((nk - 1) & 1) ^ 1;

    auto stage_ab = [&](int kc, int buf) {
        const uint32_t sA_b = (buf == 0) ? sA_b0 : sA_b1;
        const uint32_t sB_b = (buf == 0) ? sB_b0 : sB_b1;
        if (tid < 128) {
            const int r  = tid >> 2;
            const int ch = tid & 3;
            const int64_t t = (t0 + r < T) ? (t0 + r) : (T - 1);
            hc_cp16_z(sA_b + hc_swz64_off(r, ch),
                      lo16 + t * LR + static_cast<int64_t>(kc) * kUqBK + (ch << 3), 16);
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i  = tid + k * 256;
            const int r  = i >> 2;      // 0..255
            const int ch = i & 3;       // 0..3
            const int c  = r >> 6;      // 0..3
            const int dl = r & 63;      // 0..63
            hc_cp16_z(sB_b + hc_swz64_off(r, ch),
                      wu_bf16 + (static_cast<size_t>(c) * static_cast<size_t>(N) + static_cast<size_t>(d0 + dl)) *
                                static_cast<size_t>(LR) + static_cast<size_t>(kc) * kUqBK + (ch << 3),
                      16);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    auto stage_R = [&](int c, int buf) {
        uint8_t* const sR_base = reinterpret_cast<uint8_t*>(&sm.ep[buf].sR[0][0]);
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int i  = tid + k * 256;
            const int r  = i >> 4;   // 0..31
            const int q  = i & 15;   // 0..15 (16 x float4 = 64 floats)
            const int64_t t = (t0 + r < T) ? (t0 + r) : (T - 1);
            const int q_sw = q ^ (r & 7);
            const uint32_t dst = static_cast<uint32_t>(
                __cvta_generic_to_shared(sR_base + (static_cast<size_t>(r) * kUqBD + static_cast<size_t>(q_sw << 2)) * 4u));
            hc_cp16_z(dst, R + t * D + static_cast<int64_t>(c) * N + d0 + (q << 2), 16);
        }
    };

    auto stage_rs_w = [&](int buf) {
        if (tid < kUqBM) {
            const int64_t t = (t0 + tid < T) ? (t0 + tid) : (T - 1);
            hc_cp16_z(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.ep[buf].sRs[tid][0])),
                      grs + t * kUqHC, 16);
        } else if (tid < kUqBM + kUqHC * (kUqBD / 4)) {
            const int j = tid - kUqBM;
            const int c = j >> 4;  // 0..3
            const int q = j & 15;  // 0..15
            hc_cp16_z(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.ep[buf].sW[c][q << 2])),
                      w_norm + static_cast<int64_t>(c) * N + d0 + (q << 2), 16);
        }
    };

    float acc[kUqHC][2][4];
#pragma unroll
    for (int c = 0; c < kUqHC; ++c)
#pragma unroll
        for (int s = 0; s < 2; ++s)
            acc[c][s][0] = acc[c][s][1] = acc[c][s][2] = acc[c][s][3] = 0.0f;

    stage_ab(0, 0);
#pragma unroll 1
    for (int kc = 0; kc < nk; ++kc) {
        const int buf = kc & 1;
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();
        if (kc + 1 < nk) {
            stage_ab(kc + 1, buf ^ 1);
        } else {
            stage_R(0, buf ^ 1);
            stage_rs_w(buf ^ 1);
            asm volatile("cp.async.commit_group;\n" ::: "memory");
        }

        const uint32_t sA_b = (buf == 0) ? sA_b0 : sA_b1;
        const uint32_t sB_b = (buf == 0) ? sB_b0 : sB_b1;
        const int ar = wm * 16 + a_lane_row;
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint32_t a[4];
            const uint32_t a_addr = sA_b + hc_swz64_off(ar, (ks << 1) | a_lane_c);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(a_addr) : "memory");
#pragma unroll
            for (int c = 0; c < kUqHC; ++c) {
                uint32_t b[4];
                const int br = c * kUqBD + wn * 16 + b_lane_row;
                const uint32_t b_addr = sB_b + hc_swz64_off(br, (ks << 1) | b_lane_c);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(b_addr) : "memory");
                hc_mma_bf16_m16n8k16(acc[c][0], a, b[0], b[1]);
                hc_mma_bf16_m16n8k16(acc[c][1], a, b[2], b[3]);
            }
        }
    }

    // Stream-pipelined mix epilogue in exact upstream gr_mix_r_kernel order.
    float smv[2][2][2];
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            smv[h][s][0] = 0.0f;
            smv[h][s][1] = 0.0f;
        }

#pragma unroll
    for (int c = 0; c < kUqHC; ++c) {
        const int rbuf = init_buf ^ (c & 1);
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();
        if (c + 1 < kUqHC) {
            stage_R(c + 1, rbuf ^ 1);
            asm volatile("cp.async.commit_group;\n" ::: "memory");
        }
        float2 w2_reg[2];
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int col = wn * 16 + s * 8 + ep_t * 2;
            w2_reg[s] = *reinterpret_cast<const float2*>(&sm.ep[init_buf].sW[c][col]);
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = wm * 16 + ep_g + h * 8;
            const float rsc = sm.ep[init_buf].sRs[r][c];
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int col = wn * 16 + s * 8 + ep_t * 2;
                const int sw_col = (((col >> 2) ^ (r & 7)) << 2) | (col & 3);
                const float2 r2 = *reinterpret_cast<const float2*>(&sm.ep[rbuf].sR[r][sw_col]);
                const float x0 = r2.x * rsc * w2_reg[s].x;
                const float x1 = r2.y * rsc * w2_reg[s].y;
                const float g0 = 1.0f / (1.0f + expf(-acc[c][s][h * 2 + 0]));
                const float g1 = 1.0f / (1.0f + expf(-acc[c][s][h * 2 + 1]));
                smv[h][s][0] = fmaf(x0, g0, smv[h][s][0]);
                smv[h][s][1] = fmaf(x1, g1, smv[h][s][1]);
            }
        }
    }
    __syncthreads();  // all ep[] reads complete before reusing SMEM for sF[32][68]

    constexpr float kInvHC = 1.0f / static_cast<float>(kUqHC);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int r = wm * 16 + ep_g + h * 8;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int col = wn * 16 + s * 8 + ep_t * 2;
            *reinterpret_cast<float2*>(&sm.sF[r][col]) =
                make_float2(smv[h][s][0] * kInvHC, smv[h][s][1] * kInvHC);
        }
    }
    __syncthreads();

    // 8-warp epilogue: 1 warp per 64-elem row -> optional mixed_f32/bf/h + canonical 80B Q8_1 xq_q8_1.
    const int64_t nblk_row = N >> 6;
    const int64_t blk_x = static_cast<int64_t>(blockIdx.x);
#pragma unroll 1
    for (int r = warp; r < kUqBM; r += 8) {
        const int64_t t = t0 + r;
        if (t >= T) continue;
        const float r0 = sm.sF[r][lane];
        const float r1 = sm.sF[r][32 + lane];
        const size_t base_col = static_cast<size_t>(t) * static_cast<size_t>(N) + static_cast<size_t>(d0);
        if (mixed_f32 != nullptr) {
            mixed_f32[base_col + lane]      = r0;
            mixed_f32[base_col + 32 + lane] = r1;
        }
        if (mixed_bf != nullptr) {
            mixed_bf[base_col + lane]      = hc_f32_to_bf16(r0);
            mixed_bf[base_col + 32 + lane] = hc_f32_to_bf16(r1);
        }
        if (mixed_h != nullptr) {
            mixed_h[base_col + lane]      = hc_f32_to_f16_sat(r0);
            mixed_h[base_col + 32 + lane] = hc_f32_to_f16_sat(r1);
        }
        if (xq_q8_1 != nullptr) {
            const float v0 = isfinite(r0) ? r0 : 0.0f;
            const float v1 = isfinite(r1) ? r1 : 0.0f;
            float a0 = fabsf(v0);
            float a1 = fabsf(v1);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                a0 = fmaxf(a0, __shfl_xor_sync(0xffffffffu, a0, o));
                a1 = fmaxf(a1, __shfl_xor_sync(0xffffffffu, a1, o));
            }
            const int c0 = (a0 > 0.0f && isfinite(a0)) ? max(-127, min(127, __float2int_rn(v0 * (127.0f / a0)))) : 0;
            const int c1 = (a1 > 0.0f && isfinite(a1)) ? max(-127, min(127, __float2int_rn(v1 * (127.0f / a1)))) : 0;
            uint8_t* const out_q = xq_q8_1 + (static_cast<size_t>(t) * static_cast<size_t>(nblk_row) +
                                              static_cast<size_t>(blk_x)) * 80u;
            out_q[lane]      = static_cast<uint8_t>(static_cast<int8_t>(c0));
            out_q[32 + lane] = static_cast<uint8_t>(static_cast<int8_t>(c1));
            int s0 = c0;
            int s1 = c1;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                s0 += __shfl_xor_sync(0xffffffffu, s0, o);
                s1 += __shfl_xor_sync(0xffffffffu, s1, o);
            }
            if (lane == 0) {
                *reinterpret_cast<float4*>(out_q + 64) = make_float4(
                    isfinite(a0) ? (a0 / 127.0f) : 0.0f,
                    isfinite(a1) ? (a1 / 127.0f) : 0.0f,
                    static_cast<float>(s0),
                    static_cast<float>(s1));
            }
        }
    }
#endif
}

bool ensure_upmix_q8_dev_ok(cudaStream_t s = nullptr) noexcept {
    static std::mutex mu;
    static std::atomic<int> dev_ok[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    int cur = dev_ok[dev].load(std::memory_order_acquire);
    if (cur != 0) return cur > 0;
    std::lock_guard<std::mutex> lk(mu);
    cur = dev_ok[dev].load(std::memory_order_relaxed);
    if (cur != 0) return cur > 0;
    // Never call cudaFuncSetAttribute during active CUDA Graph capture (fail closed without caching).
    if (hc_wide_stream_is_capturing_fail_closed(s)) return false;
    int maj = 0;
    const bool ok = (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) && (maj >= 8);
    if (ok) {
        (void) cudaFuncSetAttribute(gr_upmix_q8_agx_kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared);
    }
    (void) cudaGetLastError();
    dev_ok[dev].store(ok ? 1 : -1, std::memory_order_release);
    return ok;
}

}  // namespace

bool try_pf_hc_upmix_q8_direct_agx(const uint16_t* lo16, const uint16_t* wu_bf16,
                                   const float* R, const float* grs, const float* w_norm,
                                   float* mixed_f32, uint16_t* mixed_bf, uint16_t* mixed_h,
                                   uint8_t* xq_q8_1,
                                   int64_t T, int64_t N, int64_t HC, int64_t LR,
                                   void* stream) noexcept {
    if (!lo16 || !wu_bf16 || !R || !grs || !w_norm) return false;
    if (!mixed_f32 && !mixed_bf && !mixed_h && !xq_q8_1) return false;
    if (T <= 0 || N <= 0 || (N % kUqBD) != 0 || HC != kUqHC || LR <= 0 || (LR % kUqBK) != 0) return false;
    if (((reinterpret_cast<uintptr_t>(lo16) | reinterpret_cast<uintptr_t>(wu_bf16) |
          reinterpret_cast<uintptr_t>(R) | reinterpret_cast<uintptr_t>(grs) |
          reinterpret_cast<uintptr_t>(w_norm)) & 15u) != 0u) {
        return false;
    }
    if (xq_q8_1 != nullptr && (reinterpret_cast<uintptr_t>(xq_q8_1) & 15u) != 0u) return false;
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (!ensure_upmix_q8_dev_ok(s)) return false;

    const dim3 grid(static_cast<unsigned>(N / kUqBD),
                    static_cast<unsigned>((T + kUqBM - 1) / kUqBM));
    gr_upmix_q8_agx_kernel<<<grid, 256u, 0, s>>>(
        lo16, wu_bf16, R, grs, w_norm, mixed_f32, mixed_bf, mixed_h, xq_q8_1, T, N, LR);
    return cudaGetLastError() == cudaSuccess;
}

bool try_pf_hc_upmix_q8_agx(const uint16_t* lo16, const uint16_t* wu_bf16,
                            const float* R, const float* grs, const float* w_norm,
                            float* mixed_f32, uint16_t* mixed_bf, uint16_t* mixed_h,
                            uint8_t* xq_q8_1,
                            int64_t T, int64_t N, int64_t HC, int64_t LR,
                            void* stream) noexcept {
    if (!prefill_env().pf_hc_upmix_q8) return false;
    const bool ok = try_pf_hc_upmix_q8_direct_agx(
        lo16, wu_bf16, R, grs, w_norm, mixed_f32, mixed_bf, mixed_h, xq_q8_1, T, N, HC, LR, stream);
    if (ok) {
        static std::atomic<bool> s_logged_upmix_q8{false};
        if (!s_logged_upmix_q8.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr, "[strata-agx] pf_hc_upmix_q8: active (f32=%d, bf=%d, h=%d, q8=%d)\n",
                         mixed_f32 ? 1 : 0, mixed_bf ? 1 : 0, mixed_h ? 1 : 0, xq_q8_1 ? 1 : 0);
        }
    }
    return ok;
}

}  // namespace strata::agx::cuda
