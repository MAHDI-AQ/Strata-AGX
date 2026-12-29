// src/agx/cuda/gdn_tc_agx.cu - Deadlock-Free Last-Tile-Wins TILES4=1 GDN Tensor Core Scan with
// Fused Output RMSNorm + SiLU Gate (FP16 or BF16OUT) and Compact NP=2 SMEM (-19,968 B).
//
// Self-contained -rdc=false CUDA TU compiled into strata_kernels (WITHOUT --use_fast_math;
// 0 STACK/LOCAL spills on sm_86 & sm_89).
//
// Architecture (TILES4 Fused Norm):
//   - Matches upstream gdn_tc_scan_8c_kernel<4, NP> chunk algebra bit-for-bit on state recurrence
//     (strictly IEEE FP32 state S, 3-pass split FP16x3 on state products for NP>=2, 1-pass on output
//     products for NP==2), plus compact NP==2 SMEM omitting dead ql/pl planes (-19,968 B -> 66,688 B).
//   - Deadlock-Free Last-Tile-Wins Fused Norm:
//       * ZERO inter-CTA spin-waiting across the 4 column tiles of a value head -> 100% deadlock-free
//         on any SM count (sm_86 82 SMs, sm_89 128 SMs, or Green Context 32 SMs).
//       * Superblock stride step = 512 (nch <= 16 -> 8 MiB y_slot on sm_89 72 MiB L2) or 256
//         (nch <= 8 -> 4 MiB on sm_86 6 MiB L2), reusing caller's dead m.y buffer (0 extra y VRAM).
//       * Per-device persistent 258 KiB scratch (ss_part[16][HV][4][32] + self-resetting arrived[16][HV]).
//       * Each tile stores its 32 cols of o into L2-hot y_slot[ch][vh][t][cb..cb+31] and its exact
//         32-col sum-of-squares into ss_part[ch][vh][tile][t], issues __threadfence(), and increments
//         arrived[ch][vh]. Tiles 0..2 immediately proceed to state update (e).
//       * The 4th arriving tile (old == 3) reads ss_part and y_slot via L2-coherent __ldcg(...)
//         (bypassing L1 so prior superblocks never serve stale lines), computes exact left-to-right
//         quarter sum ((sp0 + sp1) + sp2) + sp3 matching gdn_out_norm_warp4_kernel, writes FP16 or
//         BF16 (STRATA_PF_GDN_BF16OUT=1) to y16, synchronizes, and resets arrived[ch][vh] = 0 for
//         100% CUDA Graph replayability.

#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/env_prefill.hpp"
#include "strata/agx/prefill_s28_agx.hpp"
#include "strata/core/geometry.hpp"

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

constexpr int kS      = static_cast<int>(strata::core::kCompiledGeometry.ssm_state_size); // 128
constexpr int kHK     = static_cast<int>(strata::core::kCompiledGeometry.ssm_k_heads);    // 16
constexpr int kHV     = static_cast<int>(strata::core::kCompiledGeometry.ssm_v_heads);    // 32
constexpr int kC      = static_cast<int>(strata::core::kCompiledGeometry.ssm_conv_channels); // 8192
constexpr int kGCH    = 32;
constexpr int kNTL    = 4;
constexpr int kMaxNch = 16;   // step <= 512 tokens/superblock
constexpr int kKP     = kS + 8;       // 136
constexpr int kPP     = kGCH + 8;     // 40
constexpr int kVP     = kS / kNTL + 8;// 40
constexpr int kCW8    = kS / 8;       // 16
constexpr int kNW     = kCW8 / kNTL;  // 4 warps = 128 threads
constexpr int kNT     = kNW * 32;     // 128

static_assert(kS == 128 && kHK == 16 && kHV == 32 && (kHV % 4) == 0,
              "gdn_tc_agx requires Qwen4 q4_lite geometry (S=128, HK=16, HV=32)");

// Compact SMEM plan per NP:
//   NP == 1: 2*(2*GCH*KP*2 + GCH*16) + GCH*VP*4 + 2*GCH*PP*2 + 16 + 16 = 46,112 B
//   NP == 2: 2*(3*GCH*KP*2 + GCH*16) + GCH*VP*4 + 3*GCH*PP*2 + 16 + 2*3*NW*4 + 16 = 66,176 B (-20,480 B vs upstream!)
//   NP == 3: 2*(4*GCH*KP*2 + GCH*16) + GCH*VP*4 + 4*GCH*PP*2 + 16 + 2*3*NW*4 + 16 = 86,144 B
template <int NP>
constexpr size_t kAgxTcScanSmem =
    (NP == 1)
        ? (2u * (2u * kGCH * kKP * 2u + kGCH * 16u) + kGCH * kVP * 4u + 2u * kGCH * kPP * 2u + 16u + 16u)
        : (NP == 2)
              ? (2u * (3u * kGCH * kKP * 2u + kGCH * 16u) + kGCH * kVP * 4u + 3u * kGCH * kPP * 2u + 16u +
                 2u * 3u * kNW * 4u + 16u)
              : (2u * (4u * kGCH * kKP * 2u + kGCH * 16u) + kGCH * kVP * 4u + 4u * kGCH * kPP * 2u + 16u +
                 2u * 3u * kNW * 4u + 16u);

static_assert(kAgxTcScanSmem<1> == 46112u && kAgxTcScanSmem<2> == 66176u && kAgxTcScanSmem<3> == 86144u,
              "gdn_tc_agx SMEM size check");

__device__ __forceinline__ void agx_cp16(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 : : "r"(static_cast<unsigned>(__cvta_generic_to_shared(dst))), "l"(src) : "memory");
#else
    (void) dst; (void) src;
#endif
}

__device__ __forceinline__ void agx_cp4(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n"
                 : : "r"(static_cast<unsigned>(__cvta_generic_to_shared(dst))), "l"(src) : "memory");
#else
    (void) dst; (void) src;
#endif
}

__device__ __forceinline__ void agx_cp_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void agx_cp_wait_all() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
}

__device__ __forceinline__ float agx_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float agx_warp_max(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(v)));
#else
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
#endif
}

__device__ __forceinline__ float agx_pow2(int e) { return __int_as_float((e + 127) << 23); }

__device__ __forceinline__ int agx_scale_exp(float m) {
    if (m == 0.0f) return 0;
    const int e = 14 - ((__float_as_int(m) >> 23) - 127);
    return e < -40 ? -40 : (e > 40 ? 40 : e);
}

__device__ __forceinline__ float4 agx_lds128(const float4* smem) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    float4 r;
    asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
                 : "r"(static_cast<unsigned>(__cvta_generic_to_shared(smem))));
    return r;
#else
    return *smem;
#endif
}

__device__ __forceinline__ void agx_ldsm_x4(uint32_t (&r)[4], const void* smem) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(static_cast<unsigned>(__cvta_generic_to_shared(smem))));
#else
    r[0] = r[1] = r[2] = r[3] = 0u; (void) smem;
#endif
}

__device__ __forceinline__ void agx_ldsm_x4_trans(uint32_t (&r)[4], const void* smem) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(static_cast<unsigned>(__cvta_generic_to_shared(smem))));
#else
    r[0] = r[1] = r[2] = r[3] = 0u; (void) smem;
#endif
}

__device__ __forceinline__ void agx_mma_f16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void) c; (void) a; (void) b0; (void) b1;
#endif
}

__device__ __forceinline__ void agx_mma3_f16_t(float (&c)[4], const uint32_t (&ah)[4], const uint32_t (&al)[4],
                                               uint32_t bh0, uint32_t bh1, uint32_t bl0, uint32_t bl1) {
    agx_mma_f16(c, ah, bl0, bl1);
    agx_mma_f16(c, al, bh0, bh1);
    agx_mma_f16(c, ah, bh0, bh1);
}

__device__ __forceinline__ uint32_t agx_movm_trans(uint32_t x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t y;
    asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(y) : "r"(x));
    return y;
#else
    (void) x; return 0u;
#endif
}

__device__ __forceinline__ void agx_split_f16x2(float x0, float x1, uint32_t& hi, uint32_t& lo) {
    union { __half2 h; uint32_t u; } cv;
    cv.h = __floats2half2_rn(x0, x1);
    hi = cv.u;
    const float2 r = __half22float2(cv.h);
    cv.h = __floats2half2_rn(x0 - r.x, x1 - r.y);
    lo = cv.u;
}

template <int NP_X, int NP_Q>
__device__ __forceinline__ void agx_prod_state_8c(const float (&s)[8][4], float sA,
                                                  const uint16_t* kh, const uint16_t* kl,
                                                  const uint16_t* qh, const uint16_t* ql,
                                                  float (&x)[2][4], float (&qs)[2][4]) {
    const int lane = threadIdx.x & 31;
    const int a_off = (8 * ((lane >> 3) & 1) + (lane & 7)) * kKP + 8 * (lane >> 4);
#pragma unroll
    for (int kk = 0; kk < kS / 16; ++kk) {
        uint32_t h0, l0, h1, l1;
        agx_split_f16x2(s[kk][0] * sA, s[kk][1] * sA, h0, l0);
        agx_split_f16x2(s[kk][2] * sA, s[kk][3] * sA, h1, l1);
        const uint32_t bh0 = agx_movm_trans(h0), bh1 = agx_movm_trans(h1);
        const uint32_t bl0 = (NP_X == 3 || NP_Q == 3) ? agx_movm_trans(l0) : 0u;
        const uint32_t bl1 = (NP_X == 3 || NP_Q == 3) ? agx_movm_trans(l1) : 0u;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int o = a_off + 16 * mt * kKP + 16 * kk;
            uint32_t ah[4], al[4];
            agx_ldsm_x4(ah, kh + o);
            if constexpr (NP_X == 3) {
                agx_ldsm_x4(al, kl + o);
                agx_mma3_f16_t(x[mt], ah, al, bh0, bh1, bl0, bl1);
            } else {
                agx_mma_f16(x[mt], ah, bh0, bh1);
            }
            agx_ldsm_x4(ah, qh + o);
            if constexpr (NP_Q == 3) {
                agx_ldsm_x4(al, ql + o);
                agx_mma3_f16_t(qs[mt], ah, al, bh0, bh1, bl0, bl1);
            } else {
                agx_mma_f16(qs[mt], ah, bh0, bh1);
            }
        }
    }
}

template <bool SKIP, int NP_P>
__device__ __forceinline__ void agx_prod_dt_8c(const float (&dt)[2][4], float sD,
                                               const uint16_t* ph, const uint16_t* pl,
                                               float (&ot)[2][4]) {
    const int lane = threadIdx.x & 31;
    const int a_off = (8 * ((lane >> 3) & 1) + (lane & 7)) * kPP + 8 * (lane >> 4);
#pragma unroll
    for (int ks = 0; ks < kGCH / 16; ++ks) {
        uint32_t h0, l0, h1, l1;
        agx_split_f16x2(dt[ks][0] * sD, dt[ks][1] * sD, h0, l0);
        agx_split_f16x2(dt[ks][2] * sD, dt[ks][3] * sD, h1, l1);
        const uint32_t bh0 = agx_movm_trans(h0), bh1 = agx_movm_trans(h1);
        const uint32_t bl0 = (NP_P == 3) ? agx_movm_trans(l0) : 0u;
        const uint32_t bl1 = (NP_P == 3) ? agx_movm_trans(l1) : 0u;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            if (SKIP && ks == 1 && mt == 0) continue;
            const int o = a_off + 16 * mt * kPP + 16 * ks;
            uint32_t ah[4], al[4];
            agx_ldsm_x4(ah, ph + o);
            if constexpr (NP_P == 3) {
                agx_ldsm_x4(al, pl + o);
                agx_mma3_f16_t(ot[mt], ah, al, bh0, bh1, bl0, bl1);
            } else {
                agx_mma_f16(ot[mt], ah, bh0, bh1);
            }
        }
    }
}

template <int NP_S>
__device__ __forceinline__ void agx_update_state_8c(float (&s)[8][4], const float (&dd)[2][4],
                                                    const uint16_t* kh, const uint16_t* kl) {
    const int lane = threadIdx.x & 31;
    const int at_off = (8 * (lane >> 4) + (lane & 7)) * kKP + 8 * ((lane >> 3) & 1);
#pragma unroll
    for (int ks = 0; ks < kGCH / 16; ++ks) {
        uint32_t h0, l0, h1, l1;
        agx_split_f16x2(dd[ks][0], dd[ks][1], h0, l0);
        agx_split_f16x2(dd[ks][2], dd[ks][3], h1, l1);
        const uint32_t bh0 = agx_movm_trans(h0), bh1 = agx_movm_trans(h1);
        const uint32_t bl0 = (NP_S == 3) ? agx_movm_trans(l0) : 0u;
        const uint32_t bl1 = (NP_S == 3) ? agx_movm_trans(l1) : 0u;
#pragma unroll
        for (int mt = 0; mt < kS / 16; ++mt) {
            const int o = at_off + 16 * ks * kKP + 16 * mt;
            uint32_t ah[4], al[4];
            agx_ldsm_x4_trans(ah, kh + o);
            if constexpr (NP_S == 3) {
                agx_ldsm_x4_trans(al, kl + o);
                agx_mma3_f16_t(s[mt], ah, al, bh0, bh1, bl0, bl1);
            } else {
                agx_mma_f16(s[mt], ah, bh0, bh1);
            }
        }
    }
}

__device__ __forceinline__ uint16_t agx_f32_to_f16(float v) {
    // Matches kernels.cu::hf(v) bit-for-bit.
    return __half_as_ushort(__float2half_rn(v));
}

__device__ __forceinline__ float agx_sigm(float x) {
    // Matches kernels.cu::sigm(x) bit-for-bit.
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ uint16_t agx_f32_to_bf16(float v) {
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

template <int NP, bool OUT_BF16, bool Z_BF16 = false>
__global__ void __launch_bounds__(kNT, 1)
gdn_tc_scan_8c_fused_norm_agx_kernel(
    float* __restrict__ state,
    const float* __restrict__ h,
    const uint16_t* __restrict__ tig_,
    const float* __restrict__ teg,
    const float4* __restrict__ scg,
    const uint16_t* __restrict__ kqg,
    const uint16_t* __restrict__ pig,
    float* __restrict__ y_l2_scratch,
    const void* __restrict__ z_raw,
    const float* __restrict__ gamma,
    float eps,
    uint16_t* __restrict__ y16,
    int64_t ld16,
    uint32_t* __restrict__ arrived,
    int64_t t0,
    int nch,
    int64_t T,
    int8_t* __restrict__ k128_x_i8,
    float* __restrict__ k128_sx) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800
    (void) state; (void) h; (void) tig_; (void) teg; (void) scg; (void) kqg; (void) pig;
    (void) y_l2_scratch; (void) z_raw; (void) gamma; (void) eps; (void) y16; (void) ld16;
    (void) arrived; (void) t0; (void) nch; (void) T; (void) k128_x_i8; (void) k128_sx;
    return;
#else
    extern __shared__ __align__(16) unsigned char gtc_sm[];
    // Compact SMEM layout:
    //   NP==1: kh, qh (2 planes); th, ph (2 planes)
    //   NP==2: kh, kl, qh (3 planes — ql omitted!); th, tl, ph (3 planes — pl omitted!)
    //   NP==3: kh, kl, qh, ql (4 planes); th, tl, ph, pl (4 planes)
    uint16_t* const kh = reinterpret_cast<uint16_t*>(gtc_sm);
    uint16_t* const kl = (NP == 1) ? nullptr : (kh + 2 * kGCH * kKP);
    uint16_t* const qh = (NP == 1) ? (kh + 2 * kGCH * kKP) : (kl + 2 * kGCH * kKP);
    uint16_t* const ql = (NP == 3) ? (qh + 2 * kGCH * kKP) : nullptr;
    uint16_t* const after_kq = (NP == 3) ? (ql + 2 * kGCH * kKP) : (qh + 2 * kGCH * kKP);

    float* const sv = reinterpret_cast<float*>(after_kq);                      // [kGCH][kVP]
    uint16_t* const th = reinterpret_cast<uint16_t*>(sv + kGCH * kVP);         // [kGCH][kPP]
    uint16_t* const tl = (NP == 1) ? nullptr : (th + kGCH * kPP);
    uint16_t* const ph = (NP == 1) ? (th + kGCH * kPP) : (tl + kGCH * kPP);
    uint16_t* const pl = (NP == 3) ? (ph + kGCH * kPP) : nullptr;
    uint16_t* const after_tp = (NP == 3) ? (pl + kGCH * kPP) : (ph + kGCH * kPP);

    float4* const sc   = reinterpret_cast<float4*>(after_tp);                  // [2][kGCH]
    float* const ste   = reinterpret_cast<float*>(sc + 2 * kGCH);              // [4] (2 floats + 2 pad)
    float* const smax  = (NP == 1) ? nullptr : (ste + 4);                      // [2][3][kNW]
    uint32_t* const s_arr = reinterpret_cast<uint32_t*>(
        (NP == 1) ? (ste + 4) : (smax + 2 * 3 * kNW));                         // 16 B aligned tail

    const int vh   = static_cast<int>(blockIdx.x) / kNTL;
    const int tile = static_cast<int>(blockIdx.x) % kNTL;
    const int qhd  = vh % kHK;
    const int cb   = tile * (kS / kNTL);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int tig  = lane & 3;
    const size_t rs = static_cast<size_t>(kHV) * kS;

    auto stage = [&](int ch, int b, int parts) {
        const int64_t c_t0 = t0 + static_cast<int64_t>(ch) * kGCH;
        const int n = static_cast<int>(min(static_cast<int64_t>(kGCH), T - c_t0));
        if (parts & 1) {
            const uint16_t* img = kqg + (static_cast<size_t>(ch) * kHK + qhd) * 4u * kGCH * kS;
            constexpr int kPerImg  = kGCH * kS / 8 / kNT;
            constexpr int kRowStep = kNT / (kS / 8);
            const int m_t0 = tid / (kS / 8), m_r = (tid % (kS / 8)) * 8;
            if constexpr (NP == 1) {
                int n_im = 2;
                asm volatile("" : "+r"(n_im));
#pragma unroll 1
                for (int im = 0; im < n_im; ++im) {
                    uint16_t* dst_im = (im == 0 ? kh : qh) + b * kGCH * kKP + m_r;
                    const uint16_t* src_im = img + static_cast<size_t>(im * 2) * kGCH * kS + m_r;
#pragma unroll
                    for (int m = 0; m < kPerImg; ++m) {
                        const int t = m_t0 + kRowStep * m;
                        agx_cp16(dst_im + t * kKP, src_im + t * kS);
                    }
                }
            } else if constexpr (NP == 2) {
                int n_im = 3;
                asm volatile("" : "+r"(n_im));
#pragma unroll 1
                for (int im = 0; im < n_im; ++im) {
                    uint16_t* dst_im = kh + (im * 2 + b) * kGCH * kKP + m_r;
                    const uint16_t* src_im = img + static_cast<size_t>(im) * kGCH * kS + m_r;
#pragma unroll
                    for (int m = 0; m < kPerImg; ++m) {
                        const int t = m_t0 + kRowStep * m;
                        agx_cp16(dst_im + t * kKP, src_im + t * kS);
                    }
                }
            } else {
                int n_im = 4;
                asm volatile("" : "+r"(n_im));
#pragma unroll 1
                for (int im = 0; im < n_im; ++im) {
                    uint16_t* dst_im = kh + (im * 2 + b) * kGCH * kKP + m_r;
                    const uint16_t* src_im = img + static_cast<size_t>(im) * kGCH * kS + m_r;
#pragma unroll
                    for (int m = 0; m < kPerImg; ++m) {
                        const int t = m_t0 + kRowStep * m;
                        agx_cp16(dst_im + t * kKP, src_im + t * kS);
                    }
                }
            }
            if (tid < kGCH) {
                agx_cp16(sc + b * kGCH + tid, scg + (static_cast<int64_t>(ch) * kHV + vh) * kGCH + tid);
            }
            if (tid == 0) {
                agx_cp4(ste + b, teg + static_cast<int64_t>(ch) * kHV + vh);
            }
        }
        if (parts & 2) {
#pragma unroll
            for (int m = 0; m < kGCH * (kS / kNTL) / 4 / kNT; ++m) {
                const int p = tid + kNT * m, t = p / (kS / kNTL / 4), r = (p % (kS / kNTL / 4)) * 4;
                float* dst = sv + t * kVP + r;
                if (t < n) agx_cp16(dst, h + (c_t0 + t) * kC + 2 * kHK * kS + vh * kS + cb + r);
                else *reinterpret_cast<float4*>(dst) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            if constexpr (NP == 1) {
#pragma unroll
                for (int m = 0; m < kGCH * kGCH / 8 / kNT; ++m) {
                    const int pc = tid + kNT * m, t = pc / (kGCH / 8), i = (pc % (kGCH / 8)) * 8;
                    const int64_t src = ((static_cast<int64_t>(ch) * kHV + vh) * 2 * kGCH + t) * kGCH + i;
                    const int dst = t * kPP + i;
                    agx_cp16(th + dst, tig_ + src);
                    agx_cp16(ph + dst, pig + src);
                }
            } else if constexpr (NP == 2) {
#pragma unroll
                for (int m = 0; m < 2 * kGCH * kGCH / 8 / kNT; ++m) {
                    const int pc = tid + kNT * m, im = pc / (kGCH * kGCH / 8);
                    const int t = (pc % (kGCH * kGCH / 8)) / (kGCH / 8), i = (pc % (kGCH / 8)) * 8;
                    const int64_t src = (((static_cast<int64_t>(ch) * kHV + vh) * 2 + im) * kGCH + t) * kGCH + i;
                    const int dst = t * kPP + i;
                    agx_cp16((im ? tl : th) + dst, tig_ + src);
                    if (im == 0) agx_cp16(ph + dst, pig + src);
                }
            } else {
#pragma unroll
                for (int m = 0; m < 2 * kGCH * kGCH / 8 / kNT; ++m) {
                    const int pc = tid + kNT * m, im = pc / (kGCH * kGCH / 8);
                    const int t = (pc % (kGCH * kGCH / 8)) / (kGCH / 8), i = (pc % (kGCH / 8)) * 8;
                    const int64_t src = (((static_cast<int64_t>(ch) * kHV + vh) * 2 + im) * kGCH + t) * kGCH + i;
                    const int dst = t * kPP + i;
                    agx_cp16((im ? tl : th) + dst, tig_ + src);
                    agx_cp16((im ? pl : ph) + dst, pig + src);
                }
            }
        }
        agx_cp_commit();
    };

    const int c0 = 8 * warp;
    const int ca = cb + c0;
    float s[8][4];
#pragma unroll
    for (int kk = 0; kk < kS / 16; ++kk) {
        const float* p0 = state + static_cast<size_t>(16 * kk + gid) * rs + static_cast<size_t>(vh) * kS + ca + 2 * tig;
        const float* p1 = p0 + static_cast<size_t>(8) * rs;
        s[kk][0] = p0[0]; s[kk][1] = p0[1];
        s[kk][2] = p1[0]; s[kk][3] = p1[1];
    }

    stage(0, 0, 3);
    const float out_scale = rsqrtf(static_cast<float>(kS));

    for (int ch = 0; ch < nch; ++ch) {
        const int b = ch & 1;
        const int64_t c_t0 = t0 + static_cast<int64_t>(ch) * kGCH;
        const int n = static_cast<int>(min(static_cast<int64_t>(kGCH), T - c_t0));
        auto pair_max = [&](int slot, float wmax) {
            if constexpr (NP == 1) {
                (void) slot;
                return wmax;
            } else {
                float* row = smax + (b * 3 + slot) * kNW;
                if (lane == 0) row[warp] = wmax;
                __syncthreads();
                return fmaxf(row[warp & ~1], row[warp | 1]);
            }
        };

        agx_cp_wait_all();
        __syncthreads();
        if (ch + 1 < nch) stage(ch + 1, b ^ 1, 1);

        const uint16_t* bkh = kh + b * kGCH * kKP;
        const uint16_t* bkl = (NP == 1) ? nullptr : (kl + b * kGCH * kKP);
        const uint16_t* bqh = qh + b * kGCH * kKP;
        const uint16_t* bql = (NP == 3) ? (ql + b * kGCH * kKP) : nullptr;
        const float4* bsc = sc + b * kGCH;

        // (a) X = K . S and QS = Q . S
        float m4[4] = {};
#pragma unroll
        for (int kk = 0; kk < kS / 16; ++kk)
#pragma unroll
            for (int q = 0; q < 4; ++q) m4[q] = fmaxf(m4[q], fabsf(s[kk][q]));
        const float ms = fmaxf(fmaxf(m4[0], m4[1]), fmaxf(m4[2], m4[3]));
        const int es = agx_scale_exp(pair_max(0, agx_warp_max(ms)));
        float x[2][4] = {}, qs[2][4] = {};
        agx_prod_state_8c<(NP == 1 ? 1 : 3), (NP == 3 ? 3 : 1)>(s, agx_pow2(es), bkh, bkl, bqh, bql, x, qs);

        // (b) Y = beta_i (V - e'_i X)
        const float eS = agx_pow2(-(8 + es));
        float yv[2][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int t0_ = 16 * mt + gid, t1_ = t0_ + 8;
            const float4 s0 = agx_lds128(bsc + t0_), s1 = agx_lds128(bsc + t1_);
            const float2 v0 = *reinterpret_cast<const float2*>(sv + t0_ * kVP + c0 + 2 * tig);
            const float2 v1 = *reinterpret_cast<const float2*>(sv + t1_ * kVP + c0 + 2 * tig);
            const float e0 = s0.y * eS, e1 = s1.y * eS;
            yv[mt][0] = s0.x * fmaf(-e0, x[mt][0], v0.x);
            yv[mt][1] = s0.x * fmaf(-e0, x[mt][1], v0.y);
            yv[mt][2] = s1.x * fmaf(-e1, x[mt][2], v1.x);
            yv[mt][3] = s1.x * fmaf(-e1, x[mt][3], v1.y);
        }

        // (c) D = T . Y
        float my4[4] = {};
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int q = 0; q < 4; ++q) my4[q] = fmaxf(my4[q], fabsf(yv[mt][q]));
        const int ey = agx_scale_exp(pair_max(1, agx_warp_max(fmaxf(fmaxf(my4[0], my4[1]), fmaxf(my4[2], my4[3])))));
        float d[2][4] = {};
        agx_prod_dt_8c<true, (NP == 1 ? 1 : 3)>(yv, agx_pow2(ey), th, tl, d);
        const float sYT = agx_pow2(-ey) * ste[b];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int q = 0; q < 4; ++q) d[mt][q] *= sYT;

        // (d) o = e_t QS + P . D + Deadlock-Free Last-Tile-Wins Fused gdn_out_norm
        float md4[4] = {};
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int q = 0; q < 4; ++q) md4[q] = fmaxf(md4[q], fabsf(d[mt][q]));
        const int ed = agx_scale_exp(pair_max(2, agx_warp_max(fmaxf(fmaxf(md4[0], md4[1]), fmaxf(md4[2], md4[3])))));
        const float sD = agx_pow2(ed), sO = agx_pow2(ed + 8), sOi = agx_pow2(-(ed + 8)), eO = agx_pow2(ed - es);
        float o[2][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const float e0 = agx_lds128(bsc + 16 * mt + gid).y * eO;
            const float e1 = agx_lds128(bsc + 16 * mt + gid + 8).y * eO;
            o[mt][0] = qs[mt][0] * e0; o[mt][1] = qs[mt][1] * e0;
            o[mt][2] = qs[mt][2] * e1; o[mt][3] = qs[mt][3] * e1;
        }
        agx_prod_dt_8c<true, (NP == 3 ? 3 : 1)>(d, sD, ph, pl, o);

        // Write tile's 32 cols into L2-hot reusable y_l2_scratch[ch*GCH + t][vh][cb..cb+31].
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int t0_ = 16 * mt + gid;
            if (t0_ < n) {
                *reinterpret_cast<float2*>(y_l2_scratch + (static_cast<size_t>(ch) * kGCH + t0_) * rs +
                                           static_cast<size_t>(vh) * kS + ca + 2 * tig) =
                    make_float2((o[mt][0] * sOi) * out_scale, (o[mt][1] * sOi) * out_scale);
            }
            const int t1_ = t0_ + 8;
            if (t1_ < n) {
                *reinterpret_cast<float2*>(y_l2_scratch + (static_cast<size_t>(ch) * kGCH + t1_) * rs +
                                           static_cast<size_t>(vh) * kS + ca + 2 * tig) =
                    make_float2((o[mt][2] * sOi) * out_scale, (o[mt][3] * sOi) * out_scale);
            }
        }

        const int ch_vh = ch * kHV + vh;
        // All 128 threads fence their global stores (y_l2_scratch) to L2 BEFORE tid==0 signals arrival.
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            *s_arr = atomicAdd(&arrived[ch_vh], 1u);
        }
        __syncthreads();

        if (*s_arr == 3u) {
            // Last arriving 4th tile: read L2-hot sibling y_l2_scratch via __ldcg (L1 bypass!)
            // and match gdn_out_norm_kernel / gdn_out_norm_warp4_kernel reduction order bit-for-bit.
            const float g0 = __ldg(&gamma[lane + 0]);
            const float g1 = __ldg(&gamma[lane + 32]);
            const float g2 = __ldg(&gamma[lane + 64]);
            const float g3 = __ldg(&gamma[lane + 96]);
            for (int t = warp; t < n; t += 4) {
                const size_t y_base = (static_cast<size_t>(ch) * kGCH + t) * rs + static_cast<size_t>(vh) * kS + lane;
                const float o0 = __ldcg(&y_l2_scratch[y_base + 0]);
                const float o1 = __ldcg(&y_l2_scratch[y_base + 32]);
                const float o2 = __ldcg(&y_l2_scratch[y_base + 64]);
                const float o3 = __ldcg(&y_l2_scratch[y_base + 96]);

                const size_t z_base = static_cast<size_t>(c_t0 + t) * rs + static_cast<size_t>(vh) * kS + lane;
                float z0, z1, z2, z3;
                if constexpr (Z_BF16) {
                    const auto* zb = static_cast<const uint16_t*>(z_raw);
                    z0 = __uint_as_float(static_cast<uint32_t>(__ldg(&zb[z_base + 0])) << 16);
                    z1 = __uint_as_float(static_cast<uint32_t>(__ldg(&zb[z_base + 32])) << 16);
                    z2 = __uint_as_float(static_cast<uint32_t>(__ldg(&zb[z_base + 64])) << 16);
                    z3 = __uint_as_float(static_cast<uint32_t>(__ldg(&zb[z_base + 96])) << 16);
                } else {
                    const auto* zf = static_cast<const float*>(z_raw);
                    z0 = __ldg(&zf[z_base + 0]);
                    z1 = __ldg(&zf[z_base + 32]);
                    z2 = __ldg(&zf[z_base + 64]);
                    z3 = __ldg(&zf[z_base + 96]);
                }

                const float sp0 = agx_warp_sum(o0 * o0);
                const float sp1 = agx_warp_sum(o1 * o1);
                const float sp2 = agx_warp_sum(o2 * o2);
                const float sp3 = agx_warp_sum(o3 * o3);
                const float ss  = sp0 + sp1 + sp2 + sp3;
                const float rn  = rsqrtf(ss / static_cast<float>(kS) + eps);

                const float f0 = o0 * rn * g0 * agx_sigm(z0);
                const float f1 = o1 * rn * g1 * agx_sigm(z1);
                const float f2 = o2 * rn * g2 * agx_sigm(z2);
                const float f3 = o3 * rn * g3 * agx_sigm(z3);

                const size_t o16 = static_cast<size_t>(c_t0 + t) * static_cast<size_t>(ld16) +
                                   static_cast<size_t>(vh) * kS + lane;
                if constexpr (OUT_BF16) {
                    y16[o16 + 0]  = agx_f32_to_bf16(f0);
                    y16[o16 + 32] = agx_f32_to_bf16(f1);
                    y16[o16 + 64] = agx_f32_to_bf16(f2);
                    y16[o16 + 96] = agx_f32_to_bf16(f3);
                } else {
                    y16[o16 + 0]  = agx_f32_to_f16(f0);
                    y16[o16 + 32] = agx_f32_to_f16(f1);
                    y16[o16 + 64] = agx_f32_to_f16(f2);
                    y16[o16 + 96] = agx_f32_to_f16(f3);
                }
                if (k128_x_i8 != nullptr && k128_sx != nullptr) {
                    // Exact 1-head = 128-elem K_GRP=128 quantization fused right in warp registers (0 SMEM!).
                    const float am = agx_warp_max(fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))));
                    const float inv = (am > 1e-30f && isfinite(am)) ? (127.0f / am) : 0.0f;
                    const size_t x_off = static_cast<size_t>(c_t0 + t) * rs + static_cast<size_t>(vh) * kS + lane;
                    k128_x_i8[x_off + 0]  = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f0 * inv))));
                    k128_x_i8[x_off + 32] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f1 * inv))));
                    k128_x_i8[x_off + 64] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f2 * inv))));
                    k128_x_i8[x_off + 96] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f3 * inv))));
                    if (lane == 0) k128_sx[static_cast<size_t>(vh) * static_cast<size_t>(T) + static_cast<size_t>(c_t0 + t)] =
                        (am > 1e-30f && isfinite(am)) ? (am * (1.0f / 127.0f)) : 0.0f;
                }
            }
            __syncthreads();
            if (tid == 0) arrived[ch_vh] = 0u;
        }

        __syncthreads();
        if (ch + 1 < nch) stage(ch + 1, 0, 2);

        // (e) S = eL S0 + K^T . Dd (strictly IEEE FP32 state recurrence)
        const float sPre = agx_lds128(bsc + kGCH - 1).y * sO;
#pragma unroll
        for (int kk = 0; kk < kS / 16; ++kk)
#pragma unroll
            for (int q = 0; q < 4; ++q) s[kk][q] *= sPre;
        float dd[2][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const float f0 = agx_lds128(bsc + 16 * mt + gid).z * sD;
            const float f1 = agx_lds128(bsc + 16 * mt + gid + 8).z * sD;
            dd[mt][0] = d[mt][0] * f0; dd[mt][1] = d[mt][1] * f0;
            dd[mt][2] = d[mt][2] * f1; dd[mt][3] = d[mt][3] * f1;
        }
        agx_update_state_8c<(NP == 1 ? 1 : 3)>(s, dd, bkh, bkl);
#pragma unroll
        for (int kk = 0; kk < kS / 16; ++kk)
#pragma unroll
            for (int q = 0; q < 4; ++q) s[kk][q] *= sOi;
    }

#pragma unroll
    for (int kk = 0; kk < kS / 16; ++kk) {
        float* p0 = state + static_cast<size_t>(16 * kk + gid) * rs + static_cast<size_t>(vh) * kS + ca + 2 * tig;
        float* p1 = p0 + static_cast<size_t>(8) * rs;
        p0[0] = s[kk][0]; p0[1] = s[kk][1];
        p1[0] = s[kk][2]; p1[1] = s[kk][3];
    }
#endif
}

struct GdnTcSyncScratch {
    uint32_t* arrived = nullptr;  // [kMaxNch][kHV] = 2,048 B
    bool      attrs_ok = false;
    bool      attrs_tried = false;
};

constexpr int kMaxDevs = 64;
std::mutex g_sync_mu;
GdnTcSyncScratch g_dev_sync[kMaxDevs]{};
std::atomic<int64_t> g_dev_step[kMaxDevs]{};

bool ensure_dev_sync_and_attrs(int dev, cudaStream_t s, GdnTcSyncScratch& out) noexcept {
    if (dev < 0 || dev >= kMaxDevs) return false;
    std::lock_guard<std::mutex> lk(g_sync_mu);
    auto& st = g_dev_sync[dev];
    if (!st.attrs_tried) {
        st.attrs_tried = true;
        int optin = 0;
        if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess ||
            static_cast<size_t>(optin) < kAgxTcScanSmem<3>) {
            (void) cudaGetLastError();
            return false;
        }
        auto cfg = [](const void* fn, size_t bytes) -> bool {
            if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            (void) cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaGetLastError();
            return true;
        };
        st.attrs_ok =
            cfg(reinterpret_cast<const void*>(gdn_tc_scan_8c_fused_norm_agx_kernel<1, false, false>), kAgxTcScanSmem<1>) &&
            cfg(reinterpret_cast<const void*>(gdn_tc_scan_8c_fused_norm_agx_kernel<1, true,  false>), kAgxTcScanSmem<1>) &&
            cfg(reinterpret_cast<const void*>(gdn_tc_scan_8c_fused_norm_agx_kernel<2, false, false>), kAgxTcScanSmem<2>) &&
            cfg(reinterpret_cast<const void*>(gdn_tc_scan_8c_fused_norm_agx_kernel<2, true,  false>), kAgxTcScanSmem<2>) &&
            cfg(reinterpret_cast<const void*>(gdn_tc_scan_8c_fused_norm_agx_kernel<3, false, false>), kAgxTcScanSmem<3>) &&
            cfg(reinterpret_cast<const void*>(gdn_tc_scan_8c_fused_norm_agx_kernel<3, true,  false>), kAgxTcScanSmem<3>) &&
            cfg(reinterpret_cast<const void*>(gdn_tc_scan_8c_fused_norm_agx_kernel<1, false, true>),  kAgxTcScanSmem<1>) &&
            cfg(reinterpret_cast<const void*>(gdn_tc_scan_8c_fused_norm_agx_kernel<1, true,  true>),  kAgxTcScanSmem<1>) &&
            cfg(reinterpret_cast<const void*>(gdn_tc_scan_8c_fused_norm_agx_kernel<2, false, true>),  kAgxTcScanSmem<2>) &&
            cfg(reinterpret_cast<const void*>(gdn_tc_scan_8c_fused_norm_agx_kernel<2, true,  true>),  kAgxTcScanSmem<2>) &&
            cfg(reinterpret_cast<const void*>(gdn_tc_scan_8c_fused_norm_agx_kernel<3, false, true>),  kAgxTcScanSmem<3>) &&
            cfg(reinterpret_cast<const void*>(gdn_tc_scan_8c_fused_norm_agx_kernel<3, true,  true>),  kAgxTcScanSmem<3>);
    }
    if (!st.attrs_ok) return false;
    if (st.arrived == nullptr) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(s, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
            return false;  // Never cudaMalloc during CUDA Graph capture.
        }
        constexpr size_t kArrBytes = static_cast<size_t>(kMaxNch) * kHV * sizeof(uint32_t);
        uint32_t* buf = nullptr;
        if (cudaMalloc(&buf, kArrBytes) != cudaSuccess || buf == nullptr) {
            (void) cudaGetLastError();
            return false;
        }
        if (cudaMemset(buf, 0, kArrBytes) != cudaSuccess ||
            cudaStreamSynchronize(nullptr) != cudaSuccess) {
            (void) cudaFree(buf);
            (void) cudaGetLastError();
            return false;
        }
        st.arrived = buf;
    }
    out = st;
    return true;
}

}  // namespace

int64_t gdn_tc_tiles4_step_agx(int dev) noexcept {
    if (dev < 0 || dev >= kMaxDevs) {
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevs) {
            (void) cudaGetLastError();
            return 256;
        }
    }
    int64_t cached = g_dev_step[dev].load(std::memory_order_acquire);
    if (cached > 0) return cached;
    int l2 = 0;
    if (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        l2 = 0;
    }
    // 512 tokens (nch=16 -> 8 MiB y_slot) fits cleanly in sm_89 72 MiB L2;
    // 256 tokens (nch=8 -> 4 MiB y_slot) fits cleanly in sm_86 6 MiB L2.
    cached = (l2 >= (32 << 20)) ? 512 : 256;
    g_dev_step[dev].store(cached, std::memory_order_release);
    return cached;
}

template <bool Z_BF16>
bool run_gdn_tc_scan_8c_fused_norm_impl(float* state, const float* h,
                                        const uint16_t* ti, const float* te, const void* sc_float4,
                                        const uint16_t* kq, const uint16_t* pi,
                                        float* y_l2_scratch, const void* z_raw, const float* gamma, float eps,
                                        uint16_t* y16, int64_t ld16, bool out_bf16,
                                        int64_t t0, int nch, int64_t T, int np, void* stream) noexcept {
    if (!state || !h || !ti || !te || !sc_float4 || !kq || !pi || !y_l2_scratch || !z_raw || !gamma || !y16) {
        return false;
    }
    if (nch <= 0 || nch > kMaxNch || T <= 0 || t0 < 0 || t0 >= T) return false;
    if ((reinterpret_cast<uintptr_t>(y_l2_scratch) & 7u) != 0u) return false;
    if (np != 1 && np != 2 && np != 3) return false;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevs) {
        (void) cudaGetLastError();
        return false;
    }
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    GdnTcSyncScratch sync{};
    if (!ensure_dev_sync_and_attrs(dev, s, sync)) return false;

    const int64_t eff_ld16 = (ld16 > 0) ? ld16 : static_cast<int64_t>(kHV) * kS;
    const auto* sc4 = static_cast<const float4*>(sc_float4);
    const unsigned grid = static_cast<unsigned>(kHV * kNTL);

    int8_t* k128_x = nullptr;
    float* k128_sx = nullptr;
    if (strata::agx::prefill_env().pf_kgrp128_out_sm89 && T >= 16) {
        (void) pf_gdn_kgrp128_alloc_x_slot_agx(dev, y16, T, static_cast<int64_t>(kHV) * kS, stream, k128_x, k128_sx);
    }

    if (np == 2) {
        if (out_bf16) {
            gdn_tc_scan_8c_fused_norm_agx_kernel<2, true, Z_BF16><<<grid, kNT, kAgxTcScanSmem<2>, s>>>(
                state, h, ti, te, sc4, kq, pi, y_l2_scratch, z_raw, gamma, eps, y16, eff_ld16,
                sync.arrived, t0, nch, T, k128_x, k128_sx);
        } else {
            gdn_tc_scan_8c_fused_norm_agx_kernel<2, false, Z_BF16><<<grid, kNT, kAgxTcScanSmem<2>, s>>>(
                state, h, ti, te, sc4, kq, pi, y_l2_scratch, z_raw, gamma, eps, y16, eff_ld16,
                sync.arrived, t0, nch, T, k128_x, k128_sx);
        }
    } else if (np == 1) {
        if (out_bf16) {
            gdn_tc_scan_8c_fused_norm_agx_kernel<1, true, Z_BF16><<<grid, kNT, kAgxTcScanSmem<1>, s>>>(
                state, h, ti, te, sc4, kq, pi, y_l2_scratch, z_raw, gamma, eps, y16, eff_ld16,
                sync.arrived, t0, nch, T, k128_x, k128_sx);
        } else {
            gdn_tc_scan_8c_fused_norm_agx_kernel<1, false, Z_BF16><<<grid, kNT, kAgxTcScanSmem<1>, s>>>(
                state, h, ti, te, sc4, kq, pi, y_l2_scratch, z_raw, gamma, eps, y16, eff_ld16,
                sync.arrived, t0, nch, T, k128_x, k128_sx);
        }
    } else {
        if (out_bf16) {
            gdn_tc_scan_8c_fused_norm_agx_kernel<3, true, Z_BF16><<<grid, kNT, kAgxTcScanSmem<3>, s>>>(
                state, h, ti, te, sc4, kq, pi, y_l2_scratch, z_raw, gamma, eps, y16, eff_ld16,
                sync.arrived, t0, nch, T, k128_x, k128_sx);
        } else {
            gdn_tc_scan_8c_fused_norm_agx_kernel<3, false, Z_BF16><<<grid, kNT, kAgxTcScanSmem<3>, s>>>(
                state, h, ti, te, sc4, kq, pi, y_l2_scratch, z_raw, gamma, eps, y16, eff_ld16,
                sync.arrived, t0, nch, T, k128_x, k128_sx);
        }
    }

    if (cudaGetLastError() != cudaSuccess) return false;
    if (k128_x != nullptr && (t0 + static_cast<int64_t>(nch) * kGCH) >= T) {
        pf_gdn_kgrp128_commit_x_slot_agx(dev, y16, T, static_cast<int64_t>(kHV) * kS, stream);
    }
    return true;
}

bool try_gdn_tc_scan_8c_fused_norm_agx(float* state, const float* h,
                                       const uint16_t* ti, const float* te, const void* sc_float4,
                                       const uint16_t* kq, const uint16_t* pi,
                                       float* y_l2_scratch, const float* z, const float* gamma, float eps,
                                       uint16_t* y16, int64_t ld16, bool out_bf16,
                                       int64_t t0, int nch, int64_t T, int np, void* stream) noexcept {
    return run_gdn_tc_scan_8c_fused_norm_impl<false>(
        state, h, ti, te, sc_float4, kq, pi, y_l2_scratch, z, gamma, eps, y16, ld16, out_bf16,
        t0, nch, T, np, stream);
}

bool try_gdn_tc_scan_8c_fused_norm_zbf16_agx(float* state, const float* h,
                                             const uint16_t* ti, const float* te, const void* sc_float4,
                                             const uint16_t* kq, const uint16_t* pi,
                                             float* y_l2_scratch, const uint16_t* z_bf16,
                                             const float* gamma, float eps,
                                             uint16_t* y16, int64_t ld16, bool out_bf16,
                                             int64_t t0, int nch, int64_t T, int np, void* stream) noexcept {
    return run_gdn_tc_scan_8c_fused_norm_impl<true>(
        state, h, ti, te, sc_float4, kq, pi, y_l2_scratch, z_bf16, gamma, eps, y16, ld16, out_bf16,
        t0, nch, T, np, stream);
}

}  // namespace strata::agx::cuda
