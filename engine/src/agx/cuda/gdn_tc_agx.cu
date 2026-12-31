// src/agx/cuda/gdn_tc_agx.cu - Deadlock-free Last-Tile-Wins TILES4=1 GDN Tensor Core scan with
// fused output RMSNorm + SiLU gate (FP16 or BF16OUT) and compact NP=2 SMEM (-19,968 B).
// Compiled without `--use_fast_math` (0 B ptxas local-memory register spills on sm_86/sm_89).
// Uses atomic arrival counters (zero inter-CTA spin-waiting), coherent `__ldcg` reads on the
// 4th arriving column tile, and self-resetting counters for CUDA Graph replayability.

#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/device_profile.hpp"
#include "strata/agx/env_prefill.hpp"
#include "strata/agx/gdn_transposed_zbarrier.hpp"
#include "strata/agx/prefill_s28_agx.hpp"
#include "strata/core/geometry.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace strata::agx::cuda {
namespace {

constexpr int kS      = static_cast<int>(strata::core::kCompiledGeometry.ssm_state_size); // 128
constexpr int kHK     = static_cast<int>(strata::core::kCompiledGeometry.ssm_k_heads);    // 16
constexpr int kHV     = static_cast<int>(strata::core::kCompiledGeometry.ssm_v_heads);    // 32
constexpr int kC      = static_cast<int>(strata::core::kCompiledGeometry.ssm_conv_channels); // 8192
constexpr int kGCH    = 32;
constexpr int kMaxNch = 32;   // step <= 1024 tokens/superblock (lockstep with gdn_tc_fp16_cross_agx.cu)
constexpr int kKP     = kS + 8;       // 136
constexpr int kPP     = kGCH + 8;     // 40
constexpr int kCW8    = kS / 8;       // 16
constexpr int kVPK    = kHV / kHK;    // 2
constexpr int kGTP    = kGCH + 1;     // 33
constexpr int kGdnVarlenMaxSlices = 32;

static_assert(kS == 128 && kHK == 16 && kHV == 32 && (kHV % 4) == 0 && kVPK == 2,
              "gdn_tc_agx requires Qwen4 q4_lite geometry (S=128, HK=16, HV=32)");
static_assert(kMaxNch * kGCH == 1024, "gdn_tc_agx: kMaxNch must cover tc_step=1024");

constexpr size_t kAgxTcPrepSmem =
    4u * static_cast<size_t>(kGCH) * kKP * 2u + 2u * static_cast<size_t>(kGCH) * kGTP * 4u;
static_assert(kAgxTcPrepSmem == 43264u, "gdn_tc_agx: prep SMEM size check");
static_assert(static_cast<size_t>(kVPK) * kGCH * kGTP * 4u <= 4u * static_cast<size_t>(kGCH) * kKP * 2u,
              "gdn_tc_agx: prep A scratch fits over dead K/Q SMEM");

template <int NTL>
constexpr int kAgxVp = kS / NTL + 8;

template <int NTL>
constexpr int kAgxNw = kCW8 / NTL;

template <int NTL>
constexpr int kAgxNt = kAgxNw<NTL> * 32;

// Compact SMEM plan per (NP, NTL in {2, 4, 8}):
//   NTL=2, NP==2: 70,368 B (kNW=8, 256T, 1 CTA/SM, 31,008 B L1 headroom on 100 KiB SM; NP==1 forbidden).
//   NTL=4, NP==1: 46,112 B; NP==2: 66,176 B; NP==3: 86,144 B.
template <int NP, int NTL = 4>
constexpr size_t kAgxTcScanSmem =
    (NP == 1)
        ? (2u * (2u * kGCH * kKP * 2u + kGCH * 16u) + kGCH * kAgxVp<NTL> * 4u + 2u * kGCH * kPP * 2u + 16u + 16u)
        : (NP == 2)
              ? (2u * (3u * kGCH * kKP * 2u + kGCH * 16u) + kGCH * kAgxVp<NTL> * 4u + 3u * kGCH * kPP * 2u + 16u +
                 2u * 3u * kAgxNw<NTL> * 4u + 16u)
              : (2u * (4u * kGCH * kKP * 2u + kGCH * 16u) + kGCH * kAgxVp<NTL> * 4u + 4u * kGCH * kPP * 2u + 16u +
                 2u * 3u * kAgxNw<NTL> * 4u + 16u);

static_assert(kAgxTcScanSmem<1, 4> == 46112u && kAgxTcScanSmem<2, 4> == 66176u && kAgxTcScanSmem<3, 4> == 86144u,
              "gdn_tc_agx SMEM size check");
static_assert(kAgxTcScanSmem<2, 2> == 70368u && kAgxTcScanSmem<2, 2> <= 72u * 1024u &&
                  kAgxTcScanSmem<2, 2> + 1024u <= 102400u,
              "gdn_tc_agx: NP==2 NTL==2 SMEM must be 70,368 B (<= 72 KiB, fits 100 KiB opt-in + 1 KiB reserve)");
static_assert((2 * kGCH * kGCH / 8) == kAgxNt<2>,
              "gdn_tc_agx: NP==2 NTL==2 must cover T/P staging in exactly 1 iteration per thread");

// Compact double-buffered NP=2, NTL=4 SMEM plan (77,936 B exact, -8,192 B vs single-buffered 86,128 B):
//   kh/kl/qh[2]   = 52,224 B (ql stripped)
//   sv[2][32][36] =  9,216 B (double-buffered V)
//   th/tl/ph[2]   = 15,360 B (3 planes/buf, stride 3*b*kGCH*kPP; pl stripped)
//   sc[2][32]     =  1,024 B (ph + 4*kGCH*kPP == th + 6*kGCH*kPP)
//   ste[4]        =     16 B (ste[0..1]=te, ste[2]=s_arr)
//   smax[2][3][4] =     96 B
constexpr int kAgxDoubleVp = 36;
constexpr size_t kAgxTcScanDoubleNp2Smem =
    2u * (3u * kGCH * kKP * 2u + kGCH * 16u) +
    2u * kGCH * kAgxDoubleVp * 4u +
    2u * 3u * kGCH * kPP * 2u +
    16u + 2u * 3u * kAgxNw<4> * 4u;
static_assert(kAgxTcScanDoubleNp2Smem == 77936u,
              "gdn_tc_agx: compact double-buffered NP=2 NTL=4 SMEM must be exactly 77,936 B");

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

__device__ __forceinline__ void agx_mma3_f16(float (&c)[4], const uint32_t (&ah)[4], const uint32_t (&al)[4],
                                             uint32_t bh0, uint32_t bh1, uint32_t bl0, uint32_t bl1) {
    agx_mma_f16(c, al, bh0, bh1);
    agx_mma_f16(c, ah, bl0, bl1);
    agx_mma_f16(c, ah, bh0, bh1);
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

__device__ __forceinline__ void agx_hi_store4(uint16_t* hi, float4 v, float scale) {
    const __half2 h0 = __floats2half2_rn(v.x * scale, v.y * scale);
    const __half2 h1 = __floats2half2_rn(v.z * scale, v.w * scale);
    *reinterpret_cast<uint2*>(hi) = make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                                               *reinterpret_cast<const uint32_t*>(&h1));
}

__device__ __forceinline__ void agx_split_store4(uint16_t* hi, uint16_t* lo, float4 v, float scale) {
    uint32_t h0, l0, h1, l1;
    agx_split_f16x2(v.x * scale, v.y * scale, h0, l0);
    agx_split_f16x2(v.z * scale, v.w * scale, h1, l1);
    *reinterpret_cast<uint2*>(hi) = make_uint2(h0, h1);
    *reinterpret_cast<uint2*>(lo) = make_uint2(l0, l1);
}

__device__ __forceinline__ float agx_l2_warp_sq(float v) {
    // Matches kernels.cu::l2_warp_sq / gdn_l2_kernel bit-for-bit.
    float sq = __fmaf_rn(v, v, __shfl_xor_sync(0xffffffffu, __fmul_rn(v, v), 16));
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) sq = __fadd_rn(sq, __shfl_xor_sync(0xffffffffu, sq, o));
    return sq;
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

template <int NP, bool OUT_BF16, bool Z_BF16 = false, int NTL = 4, int S_FENCE_MODE = 0, bool DOUBLE_BUF = false>
__global__ void __launch_bounds__(kAgxNt<NTL>, 1)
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
    static_assert(NTL == 2 || NTL == 4 || NTL == 8,
                  "gdn_tc_scan_8c_fused_norm_agx_kernel: NTL must be in {2, 4, 8} ({3, 5, 6} banned)");
    static_assert(!(NTL == 2 && NP == 1),
                  "gdn_tc_scan_8c_fused_norm_agx_kernel: NP==1 with NTL==2 is forbidden (truncates cp.async iters)");
    static_assert(!DOUBLE_BUF || (NP == 2 && NTL == 4),
                  "gdn_tc_scan_8c_fused_norm_agx_kernel: compact DOUBLE_BUF requires NP=2, NTL=4");
    constexpr int kVP = DOUBLE_BUF ? kAgxDoubleVp : kAgxVp<NTL>;
    constexpr int kNW = kAgxNw<NTL>;
    constexpr int kNT = kAgxNt<NTL>;
    extern __shared__ __align__(16) unsigned char gtc_sm[];
    // Compact SMEM layout:
    //   NP==1: kh, qh (2 planes); th, ph (2 planes)
    //   NP==2 (single-buf): kh, kl, qh (3 planes); sv[1][32][40]; th, tl, ph (3 planes) -> 66,176 B
    //   NP==2 (DOUBLE_BUF): kh, kl, qh (3 planes); sv[2][32][36]; th/tl/ph[2] stride 3*b*kGCH*kPP -> 77,936 B
    //   NP==3: kh, kl, qh, ql (4 planes); th, tl, ph, pl (4 planes)
    uint16_t* const kh = reinterpret_cast<uint16_t*>(gtc_sm);
    uint16_t* const kl = (NP == 1) ? nullptr : (kh + 2 * kGCH * kKP);
    uint16_t* const qh = (NP == 1) ? (kh + 2 * kGCH * kKP) : (kl + 2 * kGCH * kKP);
    uint16_t* const ql = (NP == 3) ? (qh + 2 * kGCH * kKP) : nullptr;
    uint16_t* const after_kq = (NP == 3) ? (ql + 2 * kGCH * kKP) : (qh + 2 * kGCH * kKP);

    float* const sv = reinterpret_cast<float*>(after_kq);                      // [DOUBLE_BUF ? 2 : 1][kGCH][kVP]
    uint16_t* const th = reinterpret_cast<uint16_t*>(sv + (DOUBLE_BUF ? 2 : 1) * kGCH * kVP);
    uint16_t* const tl = (NP == 1) ? nullptr : (th + kGCH * kPP);
    uint16_t* const ph = (NP == 1) ? (th + kGCH * kPP) : (tl + kGCH * kPP);
    uint16_t* const pl = (NP == 3) ? (ph + kGCH * kPP) : nullptr;
    uint16_t* const after_tp = DOUBLE_BUF
        ? (ph + 4 * kGCH * kPP)
        : ((NP == 3) ? (pl + kGCH * kPP) : (ph + kGCH * kPP));

    float4* const sc   = reinterpret_cast<float4*>(after_tp);                  // [2][kGCH]
    float* const ste   = reinterpret_cast<float*>(sc + 2 * kGCH);              // [4] (2 floats + 2 pad)
    float* const smax  = (NP == 1) ? nullptr : (ste + 4);                      // [2][3][kNW]
    // In DOUBLE_BUF mode, s_arr reuses ste[2] (unused pad slot) so total SMEM stays exactly 77,936 B.
    uint32_t* const s_arr = DOUBLE_BUF
        ? reinterpret_cast<uint32_t*>(ste + 2)
        : reinterpret_cast<uint32_t*>((NP == 1) ? (ste + 4) : (smax + 2 * 3 * kNW));

    const int vh   = static_cast<int>(blockIdx.x) / NTL;
    const int tile = static_cast<int>(blockIdx.x) % NTL;
    const int qhd  = vh % kHK;
    const int cb   = tile * (kS / NTL);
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
            for (int m = 0; m < kGCH * (kS / NTL) / 4 / kNT; ++m) {
                const int p = tid + kNT * m, t = p / (kS / NTL / 4), r = (p % (kS / NTL / 4)) * 4;
                float* dst = sv + ((DOUBLE_BUF ? b : 0) * kGCH + t) * kVP + r;
                if (t < n) agx_cp16(dst, h + (c_t0 + t) * kC + 2 * kHK * kS + vh * kS + cb + r);
                else *reinterpret_cast<float4*>(dst) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            if constexpr (NP == 1) {
#pragma unroll
                for (int pc = tid; pc < kGCH * kGCH / 8; pc += kNT) {
                    const int t = pc / (kGCH / 8), i = (pc % (kGCH / 8)) * 8;
                    const int64_t src = ((static_cast<int64_t>(ch) * kHV + vh) * 2 * kGCH + t) * kGCH + i;
                    const int dst = t * kPP + i;
                    agx_cp16(th + dst, tig_ + src);
                    agx_cp16(ph + dst, pig + src);
                }
            } else if constexpr (NP == 2) {
#pragma unroll
                for (int pc = tid; pc < 2 * kGCH * kGCH / 8; pc += kNT) {
                    const int im = pc / (kGCH * kGCH / 8);
                    const int t = (pc % (kGCH * kGCH / 8)) / (kGCH / 8), i = (pc % (kGCH / 8)) * 8;
                    const int64_t src = (((static_cast<int64_t>(ch) * kHV + vh) * 2 + im) * kGCH + t) * kGCH + i;
                    const int dst = ((DOUBLE_BUF ? 3 * b : 0) * kGCH + t) * kPP + i;
                    agx_cp16((im ? tl : th) + dst, tig_ + src);
                    if (im == 0) agx_cp16(ph + dst, pig + src);
                }
            } else {
#pragma unroll
                for (int pc = tid; pc < 2 * kGCH * kGCH / 8; pc += kNT) {
                    const int im = pc / (kGCH * kGCH / 8);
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
        if (ch + 1 < nch) stage(ch + 1, b ^ 1, DOUBLE_BUF ? 3 : 1);

        const uint16_t* bkh = kh + b * kGCH * kKP;
        const uint16_t* bkl = (NP == 1) ? nullptr : (kl + b * kGCH * kKP);
        const uint16_t* bqh = qh + b * kGCH * kKP;
        const uint16_t* bql = (NP == 3) ? (ql + b * kGCH * kKP) : nullptr;
        const uint16_t* bth = th + (DOUBLE_BUF ? (b * 3 * kGCH * kPP) : 0);
        const uint16_t* btl = (NP == 1) ? nullptr : (tl + (DOUBLE_BUF ? (b * 3 * kGCH * kPP) : 0));
        const uint16_t* bph = ph + (DOUBLE_BUF ? (b * 3 * kGCH * kPP) : 0);
        const uint16_t* bpl = (NP == 3) ? pl : nullptr;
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
            const float2 v0 = *reinterpret_cast<const float2*>(sv + ((DOUBLE_BUF ? b : 0) * kGCH + t0_) * kVP + c0 + 2 * tig);
            const float2 v1 = *reinterpret_cast<const float2*>(sv + ((DOUBLE_BUF ? b : 0) * kGCH + t1_) * kVP + c0 + 2 * tig);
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
        agx_prod_dt_8c<true, (NP == 1 ? 1 : 3)>(yv, agx_pow2(ey), bth, btl, d);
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
        agx_prod_dt_8c<true, (NP == 3 ? 3 : 1)>(d, sD, bph, bpl, o);

        if constexpr (!DOUBLE_BUF) {
            // Single-buffered sv/th/tl/ph: synchronize before staging next chunk's V/T/P.
            __syncthreads();
            if (ch + 1 < nch) stage(ch + 1, 0, 2);
        }

        // (d1) Write tile's 32 cols into L2-hot reusable y_l2_scratch[ch*GCH + t][vh][cb..cb+31].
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

        // (e) S = eL S0 + K^T . Dd (strictly IEEE FP32 state recurrence; reads only private regs + SMEM buf b)
        auto run_state_decay = [&]() {
            const float sPre = agx_lds128(bsc + kGCH - 1).y * sO;
#pragma unroll
            for (int kk = 0; kk < kS / 16; ++kk)
#pragma unroll
                for (int q = 0; q < 4; ++q) s[kk][q] *= sPre;
        };
        auto run_state_mma = [&]() {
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
        };

        // Opt-in state-before-fence overlap (0-ULP, race-free):
        //   mode 1 (STRATA_GDN_S_BEFORE_FENCE_DECAY_ONLY=1): ~40-cycle s*=sPre decay pre-fence; 48 MMAs stay post-atomicAdd.
        //   mode 2 (STRATA_GDN_S_BEFORE_FENCE=1): full state update pre-fence.
        if constexpr (S_FENCE_MODE == 1) {
            run_state_decay();
        } else if constexpr (S_FENCE_MODE == 2) {
            run_state_decay();
            run_state_mma();
        }

        const int ch_vh = ch * kHV + vh;
        // (d2) All 128 threads fence their global stores (y_l2_scratch) to L2 BEFORE tid==0 signals arrival.
        __threadfence();
        __syncthreads();
        if (tid == 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            uint32_t prev = 0u;
            asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                         : "=r"(prev) : "l"(&arrived[ch_vh]) : "memory");
            *s_arr = prev;
#else
            *s_arr = atomicAdd(&arrived[ch_vh], 1u);
#endif
        }
        __syncthreads();

        if (*s_arr == static_cast<uint32_t>(NTL - 1)) {
            // Last arriving NTL-th tile: read L2-hot sibling y_l2_scratch via __ldcg (L1 bypass)
            // and match gdn_out_norm_kernel / gdn_out_norm_warp4_kernel reduction order bit-for-bit.
            const float g0 = __ldg(&gamma[lane + 0]);
            const float g1 = __ldg(&gamma[lane + 32]);
            const float g2 = __ldg(&gamma[lane + 64]);
            const float g3 = __ldg(&gamma[lane + 96]);
            for (int t = warp; t < n; t += kNW) {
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
                const float ss  = ((sp0 + sp1) + sp2) + sp3;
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
                    // Exact 1-head = 128-elem K_GRP=128 quantization fused right in warp registers (0 SMEM).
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

        if constexpr (S_FENCE_MODE == 0) {
            run_state_decay();
            run_state_mma();
        } else if constexpr (S_FENCE_MODE == 1) {
            run_state_mma();
        }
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

struct GdnVarlenConvDesc {
    int32_t cu_seqlens[kGdnVarlenMaxSlices + 1];
    float*  conv_ptrs[kGdnVarlenMaxSlices];
    int32_t n_slices;
};

struct GdnVarlenScanDesc {
    int32_t cu_seqlens[kGdnVarlenMaxSlices + 1];
    int32_t cu_chunks[kGdnVarlenMaxSlices + 1];
    float*  state_ptrs[kGdnVarlenMaxSlices];
    int32_t n_slices;
};

// Phase 1 varlen causal depthwise conv1d(4) + SiLU + bit-exact Q/K L2 norm + conv history update.
// Reads ONLY qkv + conv_w + conv_ptrs[s], writes ONLY disjoint hbuf + conv_ptrs[s] (STRATA_PF_ALIAS=1 safe).
// Grid: dim3(kC / 128, n_slices), Block: 128. Single CTA per (head, slice) eliminates history WAR races.
__global__ void __launch_bounds__(128, 8)
gdn_conv_l2_varlen_packed_kernel(
    GdnVarlenConvDesc desc,
    const float* __restrict__ qkv,
    const float* __restrict__ conv_w,
    float* __restrict__ hbuf,
    float eps) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int head = static_cast<int>(blockIdx.x);
    const int sl   = static_cast<int>(blockIdx.y);
    if (sl >= desc.n_slices) return;
    const int64_t t_beg = static_cast<int64_t>(desc.cu_seqlens[sl]);
    const int64_t t_end = static_cast<int64_t>(desc.cu_seqlens[sl + 1]);
    if (t_beg >= t_end) return;

    const int c = head * 128 + tid;
    float* const hist = desc.conv_ptrs[sl];
    float v0 = hist[c * 3 + 0];
    float v1 = hist[c * 3 + 1];
    float v2 = hist[c * 3 + 2];
    const float w0 = conv_w[c * 4 + 0];
    const float w1 = conv_w[c * 4 + 1];
    const float w2 = conv_w[c * 4 + 2];
    const float w3 = conv_w[c * 4 + 3];

    if (head >= 2 * kHK) {
        int64_t t = t_beg;
        for (; t + 3 < t_end; t += 4) {
            const float x0 = qkv[(t + 0) * kC + c];
            const float x1 = qkv[(t + 1) * kC + c];
            const float x2 = qkv[(t + 2) * kC + c];
            const float x3 = qkv[(t + 3) * kC + c];
            const float s0 = v0 * w0 + v1 * w1 + v2 * w2 + x0 * w3;
            const float s1 = v1 * w0 + v2 * w1 + x0 * w2 + x1 * w3;
            const float s2 = v2 * w0 + x0 * w1 + x1 * w2 + x2 * w3;
            const float s3 = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
            hbuf[(t + 0) * kC + c] = s0 / (1.0f + __expf(-s0));
            hbuf[(t + 1) * kC + c] = s1 / (1.0f + __expf(-s1));
            hbuf[(t + 2) * kC + c] = s2 / (1.0f + __expf(-s2));
            hbuf[(t + 3) * kC + c] = s3 / (1.0f + __expf(-s3));
            v0 = x1; v1 = x2; v2 = x3;
        }
        for (; t < t_end; ++t) {
            const float x = qkv[t * kC + c];
            const float s = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
            hbuf[t * kC + c] = s / (1.0f + __expf(-s));
            v0 = v1; v1 = v2; v2 = x;
        }
        hist[c * 3 + 0] = v0;
        hist[c * 3 + 1] = v1;
        hist[c * 3 + 2] = v2;
        return;
    }

    __shared__ float part[2][4][4];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    int buf = 0;
    int64_t t = t_beg;
    for (; t + 3 < t_end; t += 4, buf ^= 1) {
        const float x0 = qkv[(t + 0) * kC + c];
        const float x1 = qkv[(t + 1) * kC + c];
        const float x2 = qkv[(t + 2) * kC + c];
        const float x3 = qkv[(t + 3) * kC + c];
        const float s0 = v0 * w0 + v1 * w1 + v2 * w2 + x0 * w3;
        const float s1 = v1 * w0 + v2 * w1 + x0 * w2 + x1 * w3;
        const float s2 = v2 * w0 + x0 * w1 + x1 * w2 + x2 * w3;
        const float s3 = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
        const float o0 = s0 / (1.0f + __expf(-s0));
        const float o1 = s1 / (1.0f + __expf(-s1));
        const float o2 = s2 / (1.0f + __expf(-s2));
        const float o3 = s3 / (1.0f + __expf(-s3));
        v0 = x1; v1 = x2; v2 = x3;
        const float q0 = agx_l2_warp_sq(o0);
        const float q1 = agx_l2_warp_sq(o1);
        const float q2 = agx_l2_warp_sq(o2);
        const float q3 = agx_l2_warp_sq(o3);
        if (lane == 0) {
            part[buf][0][warp] = q0;
            part[buf][1][warp] = q1;
            part[buf][2][warp] = q2;
            part[buf][3][warp] = q3;
        }
        __syncthreads();
        const float ss0 = ((part[buf][0][0] + part[buf][0][1]) + part[buf][0][2]) + part[buf][0][3];
        const float ss1 = ((part[buf][1][0] + part[buf][1][1]) + part[buf][1][2]) + part[buf][1][3];
        const float ss2 = ((part[buf][2][0] + part[buf][2][1]) + part[buf][2][2]) + part[buf][2][3];
        const float ss3 = ((part[buf][3][0] + part[buf][3][1]) + part[buf][3][2]) + part[buf][3][3];
        hbuf[(t + 0) * kC + c] = o0 * rsqrtf(ss0 + eps);
        hbuf[(t + 1) * kC + c] = o1 * rsqrtf(ss1 + eps);
        hbuf[(t + 2) * kC + c] = o2 * rsqrtf(ss2 + eps);
        hbuf[(t + 3) * kC + c] = o3 * rsqrtf(ss3 + eps);
    }
    for (; t < t_end; ++t, buf ^= 1) {
        const float x = qkv[t * kC + c];
        const float s = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
        const float o = s / (1.0f + __expf(-s));
        v0 = v1; v1 = v2; v2 = x;
        const float q = agx_l2_warp_sq(o);
        if (lane == 0) part[buf][0][warp] = q;
        __syncthreads();
        const float ss = ((part[buf][0][0] + part[buf][0][1]) + part[buf][0][2]) + part[buf][0][3];
        hbuf[t * kC + c] = o * rsqrtf(ss + eps);
    }
    hist[c * 3 + 0] = v0;
    hist[c * 3 + 1] = v1;
    hist[c * 3 + 2] = v2;
}

// Phase 2a varlen GDN TC prep (reads ONLY disjoint hbuf, gate, beta; writes superblock scratch).
// Matches gdn_tc_prep_kernel<NP_PREP> chunk algebra bit-for-bit across packed cu_seqlens slices.
// kAgxTcPrepSmem (43,264 B) caps residency to 2 CTAs/SM on 100 KiB sm_86/sm_89; pin minBlocks=2 so
// ptxas does not target 5 CTAs/SM (48 regs) and spill local stack on NP_PREP==1.
template <int NP_PREP>
__global__ void __launch_bounds__(256, 2)
gdn_tc_prep_varlen_packed_kernel(
    GdnVarlenScanDesc desc,
    int gch0,
    const float* __restrict__ h,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    uint16_t* __restrict__ ti,
    float* __restrict__ te,
    float4* __restrict__ sc,
    uint16_t* __restrict__ kq,
    uint16_t* __restrict__ pi) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800
    (void) desc; (void) gch0; (void) h; (void) gate; (void) beta;
    (void) ti; (void) te; (void) sc; (void) kq; (void) pi;
    return;
#else
    extern __shared__ __align__(16) float gsm[];
    uint16_t* const im = reinterpret_cast<uint16_t*>(gsm);        // [4][kGCH][kKP]
    float* const skk   = gsm + 4 * kGCH * kKP / 2;                // [kGCH][kGTP]
    float* const sqk   = skk + kGCH * kGTP;                       // [kGCH][kGTP]
    float* const sa    = gsm;                                     // [kVPK][kGCH][kGTP]

    const int sb_ch = static_cast<int>(blockIdx.x);
    const int qh    = static_cast<int>(blockIdx.y);
    const int gch   = gch0 + sb_ch;
    int sl = 0;
    for (int k = 0; k < desc.n_slices; ++k) {
        if (gch >= desc.cu_chunks[k] && gch < desc.cu_chunks[k + 1]) {
            sl = k;
            break;
        }
    }
    const int lch = gch - desc.cu_chunks[sl];
    const int64_t tb    = static_cast<int64_t>(desc.cu_seqlens[sl]) + static_cast<int64_t>(lch) * kGCH;
    const int64_t t_end = static_cast<int64_t>(desc.cu_seqlens[sl + 1]);
    const int n = static_cast<int>(min(static_cast<int64_t>(kGCH), t_end - tb));

    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int j    = warp % kVPK;
    const int vh   = qh + j * kHK;
    const int i    = lane;
    const bool pv  = (warp < 2 * kVPK) && (i < n);
    const float b  = pv ? beta[(tb + i) * kHV + vh] : 0.0f;
    float gam      = pv ? gate[(tb + i) * kHV + vh] : 0.0f;

    uint16_t* const img = kq + (static_cast<size_t>(sb_ch) * kHK + qh) * 4u * kGCH * kS;
    {
        constexpr int kLoad4 = kGCH * kS / 4 / 256;
        float4 kv[kLoad4], qv[kLoad4];
#pragma unroll
        for (int m = 0; m < kLoad4; ++m) {
            const int p = tid + 256 * m;
            const int t = p / (kS / 4);
            const int r = (p % (kS / 4)) * 4;
            kv[m] = (t < n) ? *reinterpret_cast<const float4*>(h + (tb + t) * kC + kHK * kS + qh * kS + r)
                            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            qv[m] = (t < n) ? *reinterpret_cast<const float4*>(h + (tb + t) * kC + qh * kS + r)
                            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
#pragma unroll
        for (int m = 0; m < kLoad4; ++m) {
            const int p = tid + 256 * m;
            const int t = p / (kS / 4);
            const int r = (p % (kS / 4)) * 4;
            const int o = t * kKP + r;
            if constexpr (NP_PREP == 1) {
                agx_hi_store4(im + o, kv[m], 256.0f);
                agx_hi_store4(im + 2 * kGCH * kKP + o, qv[m], 256.0f);
                agx_hi_store4(img + t * kS + r, kv[m], 256.0f);
                agx_hi_store4(img + 2 * kGCH * kS + t * kS + r, qv[m], 256.0f);
            } else {
                agx_split_store4(im + o, im + kGCH * kKP + o, kv[m], 256.0f);
                agx_split_store4(im + 2 * kGCH * kKP + o, im + 3 * kGCH * kKP + o, qv[m], 256.0f);
                agx_split_store4(img + t * kS + r, img + kGCH * kS + t * kS + r, kv[m], 256.0f);
                if constexpr (NP_PREP == 3) {
                    agx_split_store4(img + 2 * kGCH * kS + t * kS + r, img + 3 * kGCH * kS + t * kS + r, qv[m], 256.0f);
                } else {
                    agx_hi_store4(img + 2 * kGCH * kS + t * kS + r, qv[m], 256.0f);
                }
            }
        }
    }
    __syncthreads();
    {
        const int pr = warp >> 2;
        const int mt = (warp >> 1) & 1;
        const int np_w = warp & 1;
        const uint16_t* const ah_ = im + 2 * pr * kGCH * kKP +
                                    (16 * mt + (lane & 7) + 8 * ((lane >> 3) & 1)) * kKP + 8 * (lane >> 4);
        const uint16_t* const bh_ = im + (16 * np_w + 8 * (lane >> 4) + (lane & 7)) * kKP + 8 * ((lane >> 3) & 1);
        float c[2][4] = {};
#pragma unroll
        for (int kk = 0; kk < kS / 16; ++kk) {
            uint32_t ah[4], bh[4];
            agx_ldsm_x4(ah, ah_ + 16 * kk);
            agx_ldsm_x4(bh, bh_ + 16 * kk);
            if constexpr (NP_PREP == 1) {
                agx_mma_f16(c[0], ah, bh[0], bh[1]);
                agx_mma_f16(c[1], ah, bh[2], bh[3]);
            } else {
                uint32_t al[4], bl[4];
                agx_ldsm_x4(al, ah_ + kGCH * kKP + 16 * kk);
                agx_ldsm_x4(bl, bh_ + kGCH * kKP + 16 * kk);
                agx_mma3_f16(c[0], ah, al, bh[0], bh[1], bl[0], bl[1]);
                agx_mma3_f16(c[1], ah, al, bh[2], bh[3], bl[2], bl[3]);
            }
        }
        float* const g = pr ? sqk : skk;
        const int gid = lane >> 2;
        const int tig = lane & 3;
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int t = 16 * mt + gid + 8 * (q >> 1);
                const int c_col = 16 * np_w + 8 * jj + 2 * tig + (q & 1);
                g[t * kGTP + c_col] = (c_col <= t) ? (c[jj][q] * agx_pow2(-16)) : 0.0f;
            }
        }
    }
    __syncthreads();
    if (warp >= 2 * kVPK) return;

#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const float u = __shfl_up_sync(0xffffffffu, gam, o);
        if (lane >= o) gam += u;
    }
    if (warp >= kVPK) {
        uint16_t* const Ph = pi + (static_cast<int64_t>(sb_ch) * kHV + vh) * 2 * kGCH * kGCH;
        uint16_t* const Pl = Ph + kGCH * kGCH;
#pragma unroll
        for (int t = 0; t < kGCH; ++t) {
            const float gt = __shfl_sync(0xffffffffu, gam, t);
            const float p = (i <= t ? expf(gt - gam) * sqk[t * kGTP + i] : 0.0f) * 256.0f;
            const __half hi = __float2half_rn(p);
            Ph[t * kGCH + i] = __half_as_ushort(hi);
            if constexpr (NP_PREP == 3) {
                Pl[t * kGCH + i] = __half_as_ushort(__float2half_rn(p - __half2float(hi)));
            }
        }
        const float gL = __shfl_sync(0xffffffffu, gam, kGCH - 1);
        sc[(static_cast<int64_t>(sb_ch) * kHV + vh) * kGCH + i] = make_float4(b, expf(gam), expf(gL - gam), gam);
        return;
    }

    float* const a = sa + j * kGCH * kGTP;
#pragma unroll
    for (int t = 0; t < kGCH; ++t) {
        const float gt = __shfl_sync(0xffffffffu, gam, t);
        const float bt = __shfl_sync(0xffffffffu, b, t);
        a[t * kGTP + i] = (i < t) ? (bt * expf(gt - gam) * skk[t * kGTP + i]) : ((i == t) ? 1.0f : 0.0f);
    }
    __syncwarp();

    float tv[kGCH];
    tv[0] = (i == 0) ? 1.0f : 0.0f;
#pragma unroll
    for (int t = 1; t < kGCH; ++t) {
        float v = 0.0f;
#pragma unroll
        for (int k = 0; k < t; ++k) v = fmaf(-a[t * kGTP + k], tv[k], v);
        tv[t] = (i < t) ? v : ((i == t) ? 1.0f : 0.0f);
    }
    float mt4[4] = {};
#pragma unroll
    for (int t = 0; t < kGCH; ++t) mt4[t & 3] = fmaxf(mt4[t & 3], fabsf(tv[t]));
    const int et = agx_scale_exp(agx_warp_max(fmaxf(fmaxf(mt4[0], mt4[1]), fmaxf(mt4[2], mt4[3]))));
    const float sT = agx_pow2(et);
    uint16_t* const Th = ti + (static_cast<int64_t>(sb_ch) * kHV + vh) * 2 * kGCH * kGCH;
    uint16_t* const Tl = Th + kGCH * kGCH;
#pragma unroll
    for (int t = 0; t < kGCH; ++t) {
        const float x = tv[t] * sT;
        const __half hi = __float2half_rn(x);
        Th[t * kGCH + i] = __half_as_ushort(hi);
        if constexpr (NP_PREP >= 2) {
            Tl[t * kGCH + i] = __half_as_ushort(__float2half_rn(x - __half2float(hi)));
        }
    }
    if (i == 0) te[static_cast<int64_t>(sb_ch) * kHV + vh] = agx_pow2(-et);
#endif
}

// Phase 2b varlen GDN TC scan with deadlock-free Last-Tile-Wins fused RMSNorm + SiLU gate.
// Grid: dim3(kHV * NTL, n_active_slices), Block: kAgxNt<NTL>, SMEM: kAgxTcScanSmem<NP, NTL>.
// Preserves STRATA_PF_ALIAS=1 (never touches m.qkv), parameterized *s_arr == NTL - 1u, t += kNW,
// arrival sync barrier, exact ((sp0 + sp1) + sp2) + sp3 order, and forbids NP==1 with NTL==2.
template <int NP, bool OUT_BF16, int NTL>
__global__ void __launch_bounds__(kAgxNt<NTL>, 1)
gdn_tc_scan_varlen_packed_kernel(
    GdnVarlenScanDesc desc,
    int s_first,
    int gch0,
    int gch1,
    const float* __restrict__ h,
    const uint16_t* __restrict__ tig_,
    const float* __restrict__ teg,
    const float4* __restrict__ scg,
    const uint16_t* __restrict__ kqg,
    const uint16_t* __restrict__ pig,
    float* __restrict__ y_l2_scratch,
    const float* __restrict__ z,
    const float* __restrict__ gamma,
    float eps,
    uint16_t* __restrict__ y16,
    int64_t ld16,
    uint32_t* __restrict__ arrived) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800
    (void) desc; (void) s_first; (void) gch0; (void) gch1; (void) h; (void) tig_; (void) teg;
    (void) scg; (void) kqg; (void) pig; (void) y_l2_scratch; (void) z; (void) gamma; (void) eps;
    (void) y16; (void) ld16; (void) arrived;
    return;
#else
    static_assert(NTL == 2 || NTL == 4,
                  "gdn_tc_scan_varlen_packed_kernel: NTL must be in {2, 4}");
    static_assert(!(NTL == 2 && NP == 1),
                  "gdn_tc_scan_varlen_packed_kernel: NP==1 with NTL==2 is forbidden");
    constexpr int kVP = kAgxVp<NTL>;
    constexpr int kNW = kAgxNw<NTL>;
    constexpr int kNT = kAgxNt<NTL>;

    const int sl = s_first + static_cast<int>(blockIdx.y);
    if (sl >= desc.n_slices) return;
    const int gch_beg = max(gch0, desc.cu_chunks[sl]);
    const int gch_end = min(gch1, desc.cu_chunks[sl + 1]);
    const int nch     = gch_end - gch_beg;
    if (nch <= 0) return;

    const int sb_ch0    = gch_beg - gch0;
    const int64_t t0    = static_cast<int64_t>(desc.cu_seqlens[sl]) +
                          static_cast<int64_t>(gch_beg - desc.cu_chunks[sl]) * kGCH;
    const int64_t T_end = static_cast<int64_t>(desc.cu_seqlens[sl + 1]);
    float* const state  = desc.state_ptrs[sl];

    extern __shared__ __align__(16) unsigned char gtc_sm[];
    uint16_t* const kh = reinterpret_cast<uint16_t*>(gtc_sm);
    uint16_t* const kl = (NP == 1) ? nullptr : (kh + 2 * kGCH * kKP);
    uint16_t* const qh = (NP == 1) ? (kh + 2 * kGCH * kKP) : (kl + 2 * kGCH * kKP);
    uint16_t* const ql = (NP == 3) ? (qh + 2 * kGCH * kKP) : nullptr;
    uint16_t* const after_kq = (NP == 3) ? (ql + 2 * kGCH * kKP) : (qh + 2 * kGCH * kKP);

    float* const sv = reinterpret_cast<float*>(after_kq);
    uint16_t* const th = reinterpret_cast<uint16_t*>(sv + kGCH * kVP);
    uint16_t* const tl = (NP == 1) ? nullptr : (th + kGCH * kPP);
    uint16_t* const ph = (NP == 1) ? (th + kGCH * kPP) : (tl + kGCH * kPP);
    uint16_t* const pl = (NP == 3) ? (ph + kGCH * kPP) : nullptr;
    uint16_t* const after_tp = (NP == 3) ? (pl + kGCH * kPP) : (ph + kGCH * kPP);

    float4* const sc   = reinterpret_cast<float4*>(after_tp);
    float* const ste   = reinterpret_cast<float*>(sc + 2 * kGCH);
    float* const smax  = (NP == 1) ? nullptr : (ste + 4);
    uint32_t* const s_arr = reinterpret_cast<uint32_t*>((NP == 1) ? (ste + 4) : (smax + 2 * 3 * kNW));

    const int vh   = static_cast<int>(blockIdx.x) / NTL;
    const int tile = static_cast<int>(blockIdx.x) % NTL;
    const int qhd  = vh % kHK;
    const int cb   = tile * (kS / NTL);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int tig  = lane & 3;
    const size_t rs = static_cast<size_t>(kHV) * kS;

    auto stage = [&](int ch, int b, int parts) {
        const int sb_ch = sb_ch0 + ch;
        const int64_t c_t0 = t0 + static_cast<int64_t>(ch) * kGCH;
        const int n = static_cast<int>(min(static_cast<int64_t>(kGCH), T_end - c_t0));
        if (parts & 1) {
            const uint16_t* img = kqg + (static_cast<size_t>(sb_ch) * kHK + qhd) * 4u * kGCH * kS;
            constexpr int kPerImg  = kGCH * kS / 8 / kNT;
            constexpr int kRowStep = kNT / (kS / 8);
            const int m_t0 = tid / (kS / 8);
            const int m_r  = (tid % (kS / 8)) * 8;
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
                agx_cp16(sc + b * kGCH + tid, scg + (static_cast<int64_t>(sb_ch) * kHV + vh) * kGCH + tid);
            }
            if (tid == 0) {
                agx_cp4(ste + b, teg + static_cast<int64_t>(sb_ch) * kHV + vh);
            }
        }
        if (parts & 2) {
#pragma unroll
            for (int m = 0; m < kGCH * (kS / NTL) / 4 / kNT; ++m) {
                const int p = tid + kNT * m;
                const int t = p / (kS / NTL / 4);
                const int r = (p % (kS / NTL / 4)) * 4;
                float* dst = sv + t * kVP + r;
                if (t < n) agx_cp16(dst, h + (c_t0 + t) * kC + 2 * kHK * kS + vh * kS + cb + r);
                else *reinterpret_cast<float4*>(dst) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            if constexpr (NP == 1) {
#pragma unroll
                for (int pc = tid; pc < kGCH * kGCH / 8; pc += kNT) {
                    const int t = pc / (kGCH / 8), i = (pc % (kGCH / 8)) * 8;
                    const int64_t src = ((static_cast<int64_t>(sb_ch) * kHV + vh) * 2 * kGCH + t) * kGCH + i;
                    const int dst = t * kPP + i;
                    agx_cp16(th + dst, tig_ + src);
                    agx_cp16(ph + dst, pig + src);
                }
            } else if constexpr (NP == 2) {
#pragma unroll
                for (int pc = tid; pc < 2 * kGCH * kGCH / 8; pc += kNT) {
                    const int im = pc / (kGCH * kGCH / 8);
                    const int t = (pc % (kGCH * kGCH / 8)) / (kGCH / 8), i = (pc % (kGCH / 8)) * 8;
                    const int64_t src = (((static_cast<int64_t>(sb_ch) * kHV + vh) * 2 + im) * kGCH + t) * kGCH + i;
                    const int dst = t * kPP + i;
                    agx_cp16((im ? tl : th) + dst, tig_ + src);
                    if (im == 0) agx_cp16(ph + dst, pig + src);
                }
            } else {
#pragma unroll
                for (int pc = tid; pc < 2 * kGCH * kGCH / 8; pc += kNT) {
                    const int im = pc / (kGCH * kGCH / 8);
                    const int t = (pc % (kGCH * kGCH / 8)) / (kGCH / 8), i = (pc % (kGCH / 8)) * 8;
                    const int64_t src = (((static_cast<int64_t>(sb_ch) * kHV + vh) * 2 + im) * kGCH + t) * kGCH + i;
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
        const int sb_ch = sb_ch0 + ch;
        const int64_t c_t0 = t0 + static_cast<int64_t>(ch) * kGCH;
        const int n = static_cast<int>(min(static_cast<int64_t>(kGCH), T_end - c_t0));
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
        const uint16_t* bth = th;
        const uint16_t* btl = (NP == 1) ? nullptr : tl;
        const uint16_t* bph = ph;
        const uint16_t* bpl = (NP == 3) ? pl : nullptr;
        const float4* bsc   = sc + b * kGCH;

        float m4[4] = {};
#pragma unroll
        for (int kk = 0; kk < kS / 16; ++kk)
#pragma unroll
            for (int q = 0; q < 4; ++q) m4[q] = fmaxf(m4[q], fabsf(s[kk][q]));
        const float ms = fmaxf(fmaxf(m4[0], m4[1]), fmaxf(m4[2], m4[3]));
        const int es = agx_scale_exp(pair_max(0, agx_warp_max(ms)));
        float x[2][4] = {}, qs[2][4] = {};
        agx_prod_state_8c<(NP == 1 ? 1 : 3), (NP == 3 ? 3 : 1)>(s, agx_pow2(es), bkh, bkl, bqh, bql, x, qs);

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

        float my4[4] = {};
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int q = 0; q < 4; ++q) my4[q] = fmaxf(my4[q], fabsf(yv[mt][q]));
        const int ey = agx_scale_exp(pair_max(1, agx_warp_max(fmaxf(fmaxf(my4[0], my4[1]), fmaxf(my4[2], my4[3])))));
        float d[2][4] = {};
        agx_prod_dt_8c<true, (NP == 1 ? 1 : 3)>(yv, agx_pow2(ey), bth, btl, d);
        const float sYT = agx_pow2(-ey) * ste[b];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int q = 0; q < 4; ++q) d[mt][q] *= sYT;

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
        agx_prod_dt_8c<true, (NP == 3 ? 3 : 1)>(d, sD, bph, bpl, o);

        __syncthreads();
        if (ch + 1 < nch) stage(ch + 1, 0, 2);

        // Write tile's columns into disjoint per-token y_l2_scratch[c_t0 + t][vh][ca + 2*tig].
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int t0_ = 16 * mt + gid;
            if (t0_ < n) {
                *reinterpret_cast<float2*>(y_l2_scratch + static_cast<size_t>(c_t0 + t0_) * rs +
                                           static_cast<size_t>(vh) * kS + ca + 2 * tig) =
                    make_float2((o[mt][0] * sOi) * out_scale, (o[mt][1] * sOi) * out_scale);
            }
            const int t1_ = t0_ + 8;
            if (t1_ < n) {
                *reinterpret_cast<float2*>(y_l2_scratch + static_cast<size_t>(c_t0 + t1_) * rs +
                                           static_cast<size_t>(vh) * kS + ca + 2 * tig) =
                    make_float2((o[mt][2] * sOi) * out_scale, (o[mt][3] * sOi) * out_scale);
            }
        }

        const int ch_vh = sb_ch * kHV + vh;
        __threadfence();
        __syncthreads();
        if (tid == 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            uint32_t prev = 0u;
            asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                         : "=r"(prev) : "l"(&arrived[ch_vh]) : "memory");
            *s_arr = prev;
#else
            *s_arr = atomicAdd(&arrived[ch_vh], 1u);
#endif
        }
        __syncthreads();

        if (*s_arr == static_cast<uint32_t>(NTL - 1)) {
            const float g0 = __ldg(&gamma[lane + 0]);
            const float g1 = __ldg(&gamma[lane + 32]);
            const float g2 = __ldg(&gamma[lane + 64]);
            const float g3 = __ldg(&gamma[lane + 96]);
            for (int t = warp; t < n; t += kNW) {
                const size_t tok_base = static_cast<size_t>(c_t0 + t) * rs + static_cast<size_t>(vh) * kS + lane;
                const float o0 = __ldcg(&y_l2_scratch[tok_base + 0]);
                const float o1 = __ldcg(&y_l2_scratch[tok_base + 32]);
                const float o2 = __ldcg(&y_l2_scratch[tok_base + 64]);
                const float o3 = __ldcg(&y_l2_scratch[tok_base + 96]);

                const float z0 = __ldg(&z[tok_base + 0]);
                const float z1 = __ldg(&z[tok_base + 32]);
                const float z2 = __ldg(&z[tok_base + 64]);
                const float z3 = __ldg(&z[tok_base + 96]);

                const float sp0 = agx_warp_sum(o0 * o0);
                const float sp1 = agx_warp_sum(o1 * o1);
                const float sp2 = agx_warp_sum(o2 * o2);
                const float sp3 = agx_warp_sum(o3 * o3);
                const float ss  = ((sp0 + sp1) + sp2) + sp3;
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
            }
            __syncthreads();
            if (tid == 0) arrived[ch_vh] = 0u;
        }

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
    uint32_t* arrived = nullptr;  // [kMaxNch][kHV] = 4,096 B
    bool      attrs_ok[3] = {};
    bool      attrs_tried[3] = {};
    bool      double_np2_attrs_ok = false;
    bool      double_np2_attrs_tried = false;
    bool      varlen_attrs_ok[2] = {};    // [0] = NTL=2 (NP=2 only), [1] = NTL=4 (NP=1..3)
    bool      varlen_attrs_tried[2] = {};
};

constexpr int kMaxDevs = 64;
std::mutex g_sync_mu;
GdnTcSyncScratch g_dev_sync[kMaxDevs]{};
// Per-device hardware superblock tier:
//   0 = uninitialized
//   1 = small-L2 / sm_86 tier (strictly capped at 256 tokens -> 4 MiB y_slot in 6 MiB L2)
//   2 = large-L2 (>= 32 MiB) non-sm_89+ tier (512 tokens -> 8 MiB y_slot)
//   3 = sm_89+ with >= 48 MiB L2 (512 default; 1024 opt-in via STRATA_GDN_TC_STEP1024=1)
std::atomic<int> g_dev_step_tier[kMaxDevs]{};

bool gdn_tc_step1024_enabled() noexcept {
    const char* v = std::getenv("STRATA_GDN_TC_STEP1024");
    if (v == nullptr || v[0] == '\0') return false;
    if (v[0] == '0' && v[1] == '\0') return false;
    if (v[0] == '1' && v[1] == '\0') return true;
    return std::strcmp(v, "true") == 0 || std::strcmp(v, "TRUE") == 0 || std::strcmp(v, "on") == 0;
}

bool parse_gdn_env_bool(const char* name) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return false;
    if (v[0] == '0' && v[1] == '\0') return false;
    if (v[0] == '1' && v[1] == '\0') return true;
    return std::strcmp(v, "true") == 0 || std::strcmp(v, "TRUE") == 0 || std::strcmp(v, "on") == 0;
}

bool gdn_tc_s_before_fence_enabled() noexcept {
    static std::atomic<int> cached{-1};
    int val = cached.load(std::memory_order_acquire);
    if (val < 0) {
        val = parse_gdn_env_bool("STRATA_GDN_S_BEFORE_FENCE") ? 1 : 0;
        cached.store(val, std::memory_order_release);
    }
    return val != 0;
}

bool gdn_tc_s_before_fence_decay_only_enabled() noexcept {
    static std::atomic<int> cached{-1};
    int val = cached.load(std::memory_order_acquire);
    if (val < 0) {
        val = parse_gdn_env_bool("STRATA_GDN_S_BEFORE_FENCE_DECAY_ONLY") ? 1 : 0;
        cached.store(val, std::memory_order_release);
    }
    return val != 0;
}

int gdn_tc_s_before_fence_mode() noexcept {
    if (gdn_tc_s_before_fence_decay_only_enabled()) return 1;
    if (gdn_tc_s_before_fence_enabled()) return 2;
    return 0;
}

std::atomic<bool> g_logged_s_before_fence{false};
std::atomic<bool> g_logged_ntl2_active{false};
std::atomic<bool> g_logged_varlen_packed{false};
std::atomic<int>  g_dev_sm_count[kMaxDevs]{};

// Opt-in NTL=2 selector for NP==2 GDN TC scan (default 0 / OFF = upstream-identical):
//   0 = off (use caller's ntl; direct ntl==2 calls still work for NP==2 and reject NP==1)
//   1 = force NTL=2 when NP==2 (64 CTAs, 256T, 70,368 B SMEM, 1 CTA/SM, -50% K/Q/T/P L2 reloads)
//   2 / auto = select NTL=2 when NP==2 and sm_count < 4 * kHV (e.g. 82-SM sm_86 -> 1 wave; 128-SM sm_89 keeps NTL=4)
int gdn_tc_scan_ntl2_mode() noexcept {
    static std::atomic<int> cached{-1};
    int val = cached.load(std::memory_order_acquire);
    if (val < 0) {
        const char* v = std::getenv("STRATA_GDN_TC_SCAN_NTL2");
        int parsed = 0;
        if (v != nullptr && v[0] != '\0') {
            if (std::strcmp(v, "auto") == 0 || std::strcmp(v, "AUTO") == 0 ||
                (v[0] == '2' && v[1] == '\0')) {
                parsed = 2;
            } else if ((v[0] == '1' && v[1] == '\0') ||
                       std::strcmp(v, "true") == 0 || std::strcmp(v, "TRUE") == 0 || std::strcmp(v, "on") == 0) {
                parsed = 1;
            }
        }
        cached.store(parsed, std::memory_order_release);
        val = parsed;
    }
    return val;
}

int gdn_tc_device_sm_count(int dev) noexcept {
    if (dev < 0 || dev >= kMaxDevs) return 0;
    int sms = g_dev_sm_count[dev].load(std::memory_order_acquire);
    if (sms > 0) return sms;
    const strata::agx::DeviceProfile prof = strata::agx::device_profile_agx(dev);
    sms = prof.is_initialized() ? prof.sm_count : 0;
    if (sms <= 0) {
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
            (void) cudaGetLastError();
            sms = 0;
        }
    }
    if (sms > 0) g_dev_sm_count[dev].store(sms, std::memory_order_release);
    return sms;
}

int gdn_tc_varlen_np_env() noexcept {
    static std::atomic<int> cached{-1};
    int val = cached.load(std::memory_order_acquire);
    if (val < 0) {
        const char* v = std::getenv("STRATA_GDN_TC_NP");
        int x = (v != nullptr && v[0] != '\0') ? std::atoi(v) : 3;
        val = (x == 1 || x == 2) ? x : 3;
        cached.store(val, std::memory_order_release);
    }
    return val;
}

bool gdn_tc_scan_double_np2_enabled() noexcept {
    const char* v = std::getenv("STRATA_GDN_SCAN_DOUBLE_NP2");
    if (v == nullptr || v[0] == '\0') return false;
    if (v[0] == '0' && v[1] == '\0') return false;
    if (v[0] == '1' && v[1] == '\0') return true;
    return std::strcmp(v, "true") == 0 || std::strcmp(v, "TRUE") == 0 || std::strcmp(v, "on") == 0;
}

template <typename Fn>
bool ensure_gdn_tc_kernel_smem_attr(Fn fn, size_t bytes, int block_threads) noexcept {
    if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    (void) cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    // Live driver occupancy query accounts for the +1,024 B/CTA driver SMEM carveout.
    int occ = 0;
    const cudaError_t oe = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, fn, block_threads, bytes);
    (void) cudaGetLastError();
    return (oe == cudaSuccess && occ >= 1);
}

template <int NTL, int S_FENCE_MODE>
bool configure_gdn_tc_ntl_attrs_mode(size_t optin_bytes) noexcept {
    constexpr int kT = kAgxNt<NTL>;
    if constexpr (NTL == 2) {
        // NTL==2 strictly supports NP==2 only (70,368 B <= 72 KiB, 256T, 1 CTA/SM; NP==1 forbidden).
        if (optin_bytes < kAgxTcScanSmem<2, 2>) return false;
        return ensure_gdn_tc_kernel_smem_attr(gdn_tc_scan_8c_fused_norm_agx_kernel<2, false, false, 2, S_FENCE_MODE>, kAgxTcScanSmem<2, 2>, kT) &&
               ensure_gdn_tc_kernel_smem_attr(gdn_tc_scan_8c_fused_norm_agx_kernel<2, true,  false, 2, S_FENCE_MODE>, kAgxTcScanSmem<2, 2>, kT) &&
               ensure_gdn_tc_kernel_smem_attr(gdn_tc_scan_8c_fused_norm_agx_kernel<2, false, true,  2, S_FENCE_MODE>, kAgxTcScanSmem<2, 2>, kT) &&
               ensure_gdn_tc_kernel_smem_attr(gdn_tc_scan_8c_fused_norm_agx_kernel<2, true,  true,  2, S_FENCE_MODE>, kAgxTcScanSmem<2, 2>, kT);
    } else {
        if (optin_bytes < kAgxTcScanSmem<3, NTL>) return false;
        return ensure_gdn_tc_kernel_smem_attr(gdn_tc_scan_8c_fused_norm_agx_kernel<1, false, false, NTL, S_FENCE_MODE>, kAgxTcScanSmem<1, NTL>, kT) &&
               ensure_gdn_tc_kernel_smem_attr(gdn_tc_scan_8c_fused_norm_agx_kernel<1, true,  false, NTL, S_FENCE_MODE>, kAgxTcScanSmem<1, NTL>, kT) &&
               ensure_gdn_tc_kernel_smem_attr(gdn_tc_scan_8c_fused_norm_agx_kernel<2, false, false, NTL, S_FENCE_MODE>, kAgxTcScanSmem<2, NTL>, kT) &&
               ensure_gdn_tc_kernel_smem_attr(gdn_tc_scan_8c_fused_norm_agx_kernel<2, true,  false, NTL, S_FENCE_MODE>, kAgxTcScanSmem<2, NTL>, kT) &&
               ensure_gdn_tc_kernel_smem_attr(gdn_tc_scan_8c_fused_norm_agx_kernel<3, false, false, NTL, S_FENCE_MODE>, kAgxTcScanSmem<3, NTL>, kT) &&
               ensure_gdn_tc_kernel_smem_attr(gdn_tc_scan_8c_fused_norm_agx_kernel<3, true,  false, NTL, S_FENCE_MODE>, kAgxTcScanSmem<3, NTL>, kT) &&
               ensure_gdn_tc_kernel_smem_attr(gdn_tc_scan_8c_fused_norm_agx_kernel<1, false, true,  NTL, S_FENCE_MODE>, kAgxTcScanSmem<1, NTL>, kT) &&
               ensure_gdn_tc_kernel_smem_attr(gdn_tc_scan_8c_fused_norm_agx_kernel<1, true,  true,  NTL, S_FENCE_MODE>, kAgxTcScanSmem<1, NTL>, kT) &&
               ensure_gdn_tc_kernel_smem_attr(gdn_tc_scan_8c_fused_norm_agx_kernel<2, false, true,  NTL, S_FENCE_MODE>, kAgxTcScanSmem<2, NTL>, kT) &&
               ensure_gdn_tc_kernel_smem_attr(gdn_tc_scan_8c_fused_norm_agx_kernel<2, true,  true,  NTL, S_FENCE_MODE>, kAgxTcScanSmem<2, NTL>, kT) &&
               ensure_gdn_tc_kernel_smem_attr(gdn_tc_scan_8c_fused_norm_agx_kernel<3, false, true,  NTL, S_FENCE_MODE>, kAgxTcScanSmem<3, NTL>, kT) &&
               ensure_gdn_tc_kernel_smem_attr(gdn_tc_scan_8c_fused_norm_agx_kernel<3, true,  true,  NTL, S_FENCE_MODE>, kAgxTcScanSmem<3, NTL>, kT);
    }
}

template <int NTL>
bool configure_gdn_tc_varlen_attrs(size_t optin_bytes) noexcept {
    if (optin_bytes < kAgxTcPrepSmem) return false;
    const bool prep_ok =
        ensure_gdn_tc_kernel_smem_attr(gdn_tc_prep_varlen_packed_kernel<1>, kAgxTcPrepSmem, 256) &&
        ensure_gdn_tc_kernel_smem_attr(gdn_tc_prep_varlen_packed_kernel<2>, kAgxTcPrepSmem, 256) &&
        ensure_gdn_tc_kernel_smem_attr(gdn_tc_prep_varlen_packed_kernel<3>, kAgxTcPrepSmem, 256);
    if (!prep_ok) return false;
    constexpr int kT = kAgxNt<NTL>;
    if constexpr (NTL == 2) {
        if (optin_bytes < kAgxTcScanSmem<2, 2>) return false;
        return ensure_gdn_tc_kernel_smem_attr(gdn_tc_scan_varlen_packed_kernel<2, false, 2>, kAgxTcScanSmem<2, 2>, kT) &&
               ensure_gdn_tc_kernel_smem_attr(gdn_tc_scan_varlen_packed_kernel<2, true,  2>, kAgxTcScanSmem<2, 2>, kT);
    } else {
        if (optin_bytes < kAgxTcScanSmem<3, 4>) return false;
        return ensure_gdn_tc_kernel_smem_attr(gdn_tc_scan_varlen_packed_kernel<1, false, 4>, kAgxTcScanSmem<1, 4>, kT) &&
               ensure_gdn_tc_kernel_smem_attr(gdn_tc_scan_varlen_packed_kernel<1, true,  4>, kAgxTcScanSmem<1, 4>, kT) &&
               ensure_gdn_tc_kernel_smem_attr(gdn_tc_scan_varlen_packed_kernel<2, false, 4>, kAgxTcScanSmem<2, 4>, kT) &&
               ensure_gdn_tc_kernel_smem_attr(gdn_tc_scan_varlen_packed_kernel<2, true,  4>, kAgxTcScanSmem<2, 4>, kT) &&
               ensure_gdn_tc_kernel_smem_attr(gdn_tc_scan_varlen_packed_kernel<3, false, 4>, kAgxTcScanSmem<3, 4>, kT) &&
               ensure_gdn_tc_kernel_smem_attr(gdn_tc_scan_varlen_packed_kernel<3, true,  4>, kAgxTcScanSmem<3, 4>, kT);
    }
}

template <int NTL>
bool configure_gdn_tc_ntl_attrs(size_t optin_bytes) noexcept {
    return configure_gdn_tc_ntl_attrs_mode<NTL, 0>(optin_bytes) &&
           configure_gdn_tc_ntl_attrs_mode<NTL, 1>(optin_bytes) &&
           configure_gdn_tc_ntl_attrs_mode<NTL, 2>(optin_bytes);
}

template <int S_FENCE_MODE>
bool configure_gdn_tc_double_np2_attrs_mode(size_t optin_bytes) noexcept {
    if (optin_bytes < kAgxTcScanDoubleNp2Smem) return false;
    constexpr int kT = kAgxNt<4>;
    return ensure_gdn_tc_kernel_smem_attr(gdn_tc_scan_8c_fused_norm_agx_kernel<2, false, false, 4, S_FENCE_MODE, true>, kAgxTcScanDoubleNp2Smem, kT) &&
           ensure_gdn_tc_kernel_smem_attr(gdn_tc_scan_8c_fused_norm_agx_kernel<2, true,  false, 4, S_FENCE_MODE, true>, kAgxTcScanDoubleNp2Smem, kT) &&
           ensure_gdn_tc_kernel_smem_attr(gdn_tc_scan_8c_fused_norm_agx_kernel<2, false, true,  4, S_FENCE_MODE, true>, kAgxTcScanDoubleNp2Smem, kT) &&
           ensure_gdn_tc_kernel_smem_attr(gdn_tc_scan_8c_fused_norm_agx_kernel<2, true,  true,  4, S_FENCE_MODE, true>, kAgxTcScanDoubleNp2Smem, kT);
}

bool configure_gdn_tc_double_np2_attrs(size_t optin_bytes) noexcept {
    return configure_gdn_tc_double_np2_attrs_mode<0>(optin_bytes) &&
           configure_gdn_tc_double_np2_attrs_mode<1>(optin_bytes) &&
           configure_gdn_tc_double_np2_attrs_mode<2>(optin_bytes);
}

bool gdn_tc_stream_is_capturing(cudaStream_t s) noexcept {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cap) != cudaSuccess) {
        (void) cudaGetLastError();
        return true;  // Fail closed on capture query error.
    }
    return cap != cudaStreamCaptureStatusNone;
}

bool ensure_dev_sync_and_attrs(int dev, int ntl, cudaStream_t s, GdnTcSyncScratch& out) noexcept {
    if (dev < 0 || dev >= kMaxDevs) return false;
    if (ntl != 2 && ntl != 4 && ntl != 8) return false;
    const int ntl_idx = (ntl == 2) ? 0 : ((ntl == 4) ? 1 : 2);
    std::lock_guard<std::mutex> lk(g_sync_mu);
    auto& st = g_dev_sync[dev];
    if (!st.attrs_tried[ntl_idx] || (ntl == 4 && !st.double_np2_attrs_tried)) {
        if (gdn_tc_stream_is_capturing(s)) {
            return false;  // Pre-warm attributes strictly outside CUDA Graph capture.
        }
        const strata::agx::DeviceProfile prof = strata::agx::device_profile_agx(dev);
        int optin = prof.is_initialized() ? prof.max_smem_optin_bytes : 0;
        if (optin <= 0) {
            if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
                (void) cudaGetLastError();
                optin = 0;
            }
        }
        const size_t optin_b = optin > 0 ? static_cast<size_t>(optin) : 0u;
        if (!st.attrs_tried[ntl_idx]) {
            st.attrs_tried[ntl_idx] = true;
            st.attrs_ok[ntl_idx] =
                (ntl == 2) ? configure_gdn_tc_ntl_attrs<2>(optin_b)
                           : ((ntl == 4) ? configure_gdn_tc_ntl_attrs<4>(optin_b)
                                         : configure_gdn_tc_ntl_attrs<8>(optin_b));
        }
        if (ntl == 4 && !st.double_np2_attrs_tried) {
            st.double_np2_attrs_tried = true;
            st.double_np2_attrs_ok = configure_gdn_tc_double_np2_attrs(optin_b);
        }
    }
    if (!st.attrs_ok[ntl_idx]) return false;
    if (st.arrived == nullptr) {
        if (gdn_tc_stream_is_capturing(s)) {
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

bool ensure_dev_varlen_sync_and_attrs(int dev, int ntl, cudaStream_t s, GdnTcSyncScratch& out) noexcept {
    if (dev < 0 || dev >= kMaxDevs) return false;
    if (ntl != 2 && ntl != 4) return false;
    const int v_idx = (ntl == 2) ? 0 : 1;
    std::lock_guard<std::mutex> lk(g_sync_mu);
    auto& st = g_dev_sync[dev];
    if (!st.varlen_attrs_tried[v_idx]) {
        if (gdn_tc_stream_is_capturing(s)) {
            return false;
        }
        const strata::agx::DeviceProfile prof = strata::agx::device_profile_agx(dev);
        int optin = prof.is_initialized() ? prof.max_smem_optin_bytes : 0;
        if (optin <= 0) {
            if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
                (void) cudaGetLastError();
                optin = 0;
            }
        }
        const size_t optin_b = optin > 0 ? static_cast<size_t>(optin) : 0u;
        st.varlen_attrs_tried[v_idx] = true;
        st.varlen_attrs_ok[v_idx] =
            (ntl == 2) ? configure_gdn_tc_varlen_attrs<2>(optin_b)
                       : configure_gdn_tc_varlen_attrs<4>(optin_b);
    }
    if (!st.varlen_attrs_ok[v_idx]) return false;
    if (st.arrived == nullptr) {
        if (gdn_tc_stream_is_capturing(s)) {
            return false;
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

template <bool Z_BF16, int NTL, int S_FENCE_MODE>
void launch_gdn_tc_scan_8c_fused_ntl_mode(
    float* state, const float* h, const uint16_t* ti, const float* te, const float4* sc4,
    const uint16_t* kq, const uint16_t* pi, float* y_l2_scratch, const void* z_raw,
    const float* gamma, float eps, uint16_t* y16, int64_t eff_ld16, uint32_t* arrived,
    int64_t t0, int nch, int64_t T, int np, bool out_bf16,
    int8_t* k128_x, float* k128_sx, cudaStream_t s) noexcept {
    constexpr unsigned kGrid = static_cast<unsigned>(kHV * NTL);
    constexpr unsigned kT    = static_cast<unsigned>(kAgxNt<NTL>);
    if constexpr (NTL == 2) {
        // NTL==2 is strictly NP==2 only (NP==1 forbidden by static_assert and caller guard).
        (void) np;
        if (out_bf16) {
            gdn_tc_scan_8c_fused_norm_agx_kernel<2, true, Z_BF16, 2, S_FENCE_MODE><<<kGrid, kT, kAgxTcScanSmem<2, 2>, s>>>(
                state, h, ti, te, sc4, kq, pi, y_l2_scratch, z_raw, gamma, eps, y16, eff_ld16,
                arrived, t0, nch, T, k128_x, k128_sx);
        } else {
            gdn_tc_scan_8c_fused_norm_agx_kernel<2, false, Z_BF16, 2, S_FENCE_MODE><<<kGrid, kT, kAgxTcScanSmem<2, 2>, s>>>(
                state, h, ti, te, sc4, kq, pi, y_l2_scratch, z_raw, gamma, eps, y16, eff_ld16,
                arrived, t0, nch, T, k128_x, k128_sx);
        }
    } else if (np == 2) {
        if (out_bf16) {
            gdn_tc_scan_8c_fused_norm_agx_kernel<2, true, Z_BF16, NTL, S_FENCE_MODE><<<kGrid, kT, kAgxTcScanSmem<2, NTL>, s>>>(
                state, h, ti, te, sc4, kq, pi, y_l2_scratch, z_raw, gamma, eps, y16, eff_ld16,
                arrived, t0, nch, T, k128_x, k128_sx);
        } else {
            gdn_tc_scan_8c_fused_norm_agx_kernel<2, false, Z_BF16, NTL, S_FENCE_MODE><<<kGrid, kT, kAgxTcScanSmem<2, NTL>, s>>>(
                state, h, ti, te, sc4, kq, pi, y_l2_scratch, z_raw, gamma, eps, y16, eff_ld16,
                arrived, t0, nch, T, k128_x, k128_sx);
        }
    } else if (np == 1) {
        if (out_bf16) {
            gdn_tc_scan_8c_fused_norm_agx_kernel<1, true, Z_BF16, NTL, S_FENCE_MODE><<<kGrid, kT, kAgxTcScanSmem<1, NTL>, s>>>(
                state, h, ti, te, sc4, kq, pi, y_l2_scratch, z_raw, gamma, eps, y16, eff_ld16,
                arrived, t0, nch, T, k128_x, k128_sx);
        } else {
            gdn_tc_scan_8c_fused_norm_agx_kernel<1, false, Z_BF16, NTL, S_FENCE_MODE><<<kGrid, kT, kAgxTcScanSmem<1, NTL>, s>>>(
                state, h, ti, te, sc4, kq, pi, y_l2_scratch, z_raw, gamma, eps, y16, eff_ld16,
                arrived, t0, nch, T, k128_x, k128_sx);
        }
    } else {
        if (out_bf16) {
            gdn_tc_scan_8c_fused_norm_agx_kernel<3, true, Z_BF16, NTL, S_FENCE_MODE><<<kGrid, kT, kAgxTcScanSmem<3, NTL>, s>>>(
                state, h, ti, te, sc4, kq, pi, y_l2_scratch, z_raw, gamma, eps, y16, eff_ld16,
                arrived, t0, nch, T, k128_x, k128_sx);
        } else {
            gdn_tc_scan_8c_fused_norm_agx_kernel<3, false, Z_BF16, NTL, S_FENCE_MODE><<<kGrid, kT, kAgxTcScanSmem<3, NTL>, s>>>(
                state, h, ti, te, sc4, kq, pi, y_l2_scratch, z_raw, gamma, eps, y16, eff_ld16,
                arrived, t0, nch, T, k128_x, k128_sx);
        }
    }
}

template <bool Z_BF16, int S_FENCE_MODE>
void launch_gdn_tc_scan_8c_fused_double_np2_mode(
    float* state, const float* h, const uint16_t* ti, const float* te, const float4* sc4,
    const uint16_t* kq, const uint16_t* pi, float* y_l2_scratch, const void* z_raw,
    const float* gamma, float eps, uint16_t* y16, int64_t eff_ld16, uint32_t* arrived,
    int64_t t0, int nch, int64_t T, bool out_bf16,
    int8_t* k128_x, float* k128_sx, cudaStream_t s) noexcept {
    constexpr unsigned kGrid = static_cast<unsigned>(kHV * 4);
    constexpr unsigned kT    = static_cast<unsigned>(kAgxNt<4>);
    if (out_bf16) {
        gdn_tc_scan_8c_fused_norm_agx_kernel<2, true, Z_BF16, 4, S_FENCE_MODE, true><<<kGrid, kT, kAgxTcScanDoubleNp2Smem, s>>>(
            state, h, ti, te, sc4, kq, pi, y_l2_scratch, z_raw, gamma, eps, y16, eff_ld16,
            arrived, t0, nch, T, k128_x, k128_sx);
    } else {
        gdn_tc_scan_8c_fused_norm_agx_kernel<2, false, Z_BF16, 4, S_FENCE_MODE, true><<<kGrid, kT, kAgxTcScanDoubleNp2Smem, s>>>(
            state, h, ti, te, sc4, kq, pi, y_l2_scratch, z_raw, gamma, eps, y16, eff_ld16,
            arrived, t0, nch, T, k128_x, k128_sx);
    }
}

template <bool Z_BF16>
void launch_gdn_tc_scan_8c_fused_double_np2(
    float* state, const float* h, const uint16_t* ti, const float* te, const float4* sc4,
    const uint16_t* kq, const uint16_t* pi, float* y_l2_scratch, const void* z_raw,
    const float* gamma, float eps, uint16_t* y16, int64_t eff_ld16, uint32_t* arrived,
    int64_t t0, int nch, int64_t T, bool out_bf16,
    int8_t* k128_x, float* k128_sx, int s_fence_mode, cudaStream_t s) noexcept {
    if (s_fence_mode == 1) {
        launch_gdn_tc_scan_8c_fused_double_np2_mode<Z_BF16, 1>(
            state, h, ti, te, sc4, kq, pi, y_l2_scratch, z_raw, gamma, eps, y16, eff_ld16,
            arrived, t0, nch, T, out_bf16, k128_x, k128_sx, s);
    } else if (s_fence_mode == 2) {
        launch_gdn_tc_scan_8c_fused_double_np2_mode<Z_BF16, 2>(
            state, h, ti, te, sc4, kq, pi, y_l2_scratch, z_raw, gamma, eps, y16, eff_ld16,
            arrived, t0, nch, T, out_bf16, k128_x, k128_sx, s);
    } else {
        launch_gdn_tc_scan_8c_fused_double_np2_mode<Z_BF16, 0>(
            state, h, ti, te, sc4, kq, pi, y_l2_scratch, z_raw, gamma, eps, y16, eff_ld16,
            arrived, t0, nch, T, out_bf16, k128_x, k128_sx, s);
    }
}

template <bool Z_BF16, int NTL>
void launch_gdn_tc_scan_8c_fused_ntl(
    float* state, const float* h, const uint16_t* ti, const float* te, const float4* sc4,
    const uint16_t* kq, const uint16_t* pi, float* y_l2_scratch, const void* z_raw,
    const float* gamma, float eps, uint16_t* y16, int64_t eff_ld16, uint32_t* arrived,
    int64_t t0, int nch, int64_t T, int np, bool out_bf16,
    int8_t* k128_x, float* k128_sx, int s_fence_mode, cudaStream_t s) noexcept {
    if (s_fence_mode == 1) {
        launch_gdn_tc_scan_8c_fused_ntl_mode<Z_BF16, NTL, 1>(
            state, h, ti, te, sc4, kq, pi, y_l2_scratch, z_raw, gamma, eps, y16, eff_ld16,
            arrived, t0, nch, T, np, out_bf16, k128_x, k128_sx, s);
    } else if (s_fence_mode == 2) {
        launch_gdn_tc_scan_8c_fused_ntl_mode<Z_BF16, NTL, 2>(
            state, h, ti, te, sc4, kq, pi, y_l2_scratch, z_raw, gamma, eps, y16, eff_ld16,
            arrived, t0, nch, T, np, out_bf16, k128_x, k128_sx, s);
    } else {
        launch_gdn_tc_scan_8c_fused_ntl_mode<Z_BF16, NTL, 0>(
            state, h, ti, te, sc4, kq, pi, y_l2_scratch, z_raw, gamma, eps, y16, eff_ld16,
            arrived, t0, nch, T, np, out_bf16, k128_x, k128_sx, s);
    }
}

}  // namespace

int64_t gdn_tc_tiles4_step_agx(int dev) noexcept {
    if (dev < 0 || dev >= kMaxDevs) {
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevs) {
            (void) cudaGetLastError();
            return 256;
        }
    }
    int tier = g_dev_step_tier[dev].load(std::memory_order_acquire);
    if (tier == 0) {
        const strata::agx::DeviceProfile prof = strata::agx::device_profile_agx(dev);
        int l2 = prof.is_initialized() ? prof.l2_cache_bytes : 0;
        if (l2 <= 0) {
            if (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev) != cudaSuccess) {
                (void) cudaGetLastError();
                l2 = 0;
            }
        }
        int cc = prof.is_initialized() ? prof.cc : 0;
        if (cc <= 0) {
            int maj = 0, minr = 0;
            if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
                cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
                (void) cudaGetLastError();
                maj = 0;
                minr = 0;
            }
            cc = maj * 10 + minr;
        }
        // sm_89+ with >= 48 MiB L2 (e.g. 72 MiB L2): 512 default, 1024 opt-in (nch=32 -> 16 MiB y_slot).
        // sm_86 (6 MiB L2) and small-L2 devices remain strictly capped at 256 (nch=8 -> 4 MiB y_slot).
        if (cc >= 89 && l2 >= (48 << 20)) {
            tier = 3;
        } else if (l2 >= (32 << 20)) {
            tier = 2;
        } else {
            tier = 1;
        }
        g_dev_step_tier[dev].store(tier, std::memory_order_release);
    }
    const int64_t step = (tier == 3)
        ? (gdn_tc_step1024_enabled() ? 1024 : 512)
        : ((tier == 2) ? 512 : 256);
    return std::min<int64_t>(step, static_cast<int64_t>(kMaxNch) * kGCH);
}

template <bool Z_BF16>
bool run_gdn_tc_scan_8c_fused_norm_impl(float* state, const float* h,
                                        const uint16_t* ti, const float* te, const void* sc_float4,
                                        const uint16_t* kq, const uint16_t* pi,
                                        float* y_l2_scratch, const void* z_raw, const float* gamma, float eps,
                                        uint16_t* y16, int64_t ld16, bool out_bf16,
                                        int64_t t0, int nch, int64_t T, int np, void* stream,
                                        int ntl) noexcept {
    if (!state || !h || !ti || !te || !sc_float4 || !kq || !pi || !y_l2_scratch || !z_raw || !gamma || !y16) {
        return false;
    }
    if (nch <= 0 || nch > kMaxNch || T <= 0 || t0 < 0 || t0 >= T) return false;
    if ((reinterpret_cast<uintptr_t>(y_l2_scratch) & 7u) != 0u) return false;
    if (np != 1 && np != 2 && np != 3) return false;
    if (!strata::agx::is_valid_gdn_tc_tiles_per_head(ntl)) return false;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevs) {
        (void) cudaGetLastError();
        return false;
    }

    int eff_ntl = ntl;
    const int ntl2_mode = gdn_tc_scan_ntl2_mode();
    if (np == 2 && eff_ntl == 4 && ntl2_mode != 0) {
        if (ntl2_mode == 1) {
            eff_ntl = 2;
        } else if (ntl2_mode == 2) {
            const int sms = gdn_tc_device_sm_count(dev);
            if (sms > 0 && sms < 4 * kHV) eff_ntl = 2;
        }
    }
    // Strictly forbid NP==1 (or NP!=2) with NTL==2 (guards cp.async 0-iteration truncation).
    if (eff_ntl == 2 && np != 2) return false;

    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    GdnTcSyncScratch sync{};
    if (!ensure_dev_sync_and_attrs(dev, eff_ntl, s, sync)) return false;

    const int64_t eff_ld16 = (ld16 > 0) ? ld16 : static_cast<int64_t>(kHV) * kS;
    const auto* sc4 = static_cast<const float4*>(sc_float4);

    // Fix mixed 4090+3090 16+ MiB k128_x VRAM leak by requiring prof.cc >= 89.
    int8_t* k128_x = nullptr;
    float* k128_sx = nullptr;
    if (strata::agx::prefill_env().pf_kgrp128_out_sm89 &&
        strata::agx::device_profile_agx(dev).cc >= 89 && T >= 16) {
        (void) pf_gdn_kgrp128_alloc_x_slot_agx(dev, y16, T, static_cast<int64_t>(kHV) * kS, stream, k128_x, k128_sx);
    }

    const bool use_double_np2 =
        gdn_tc_scan_double_np2_enabled() &&
        sync.double_np2_attrs_ok &&
        np == 2 && eff_ntl == 4 &&
        kC == 8192 && kHV == 32 && kS == 128 &&
        ((reinterpret_cast<uintptr_t>(h) & 15u) == 0u);

    const int s_fence_mode = gdn_tc_s_before_fence_mode();
    if (use_double_np2) {
        launch_gdn_tc_scan_8c_fused_double_np2<Z_BF16>(
            state, h, ti, te, sc4, kq, pi, y_l2_scratch, z_raw, gamma, eps, y16, eff_ld16,
            sync.arrived, t0, nch, T, out_bf16, k128_x, k128_sx, s_fence_mode, s);
    } else if (eff_ntl == 4) {
        launch_gdn_tc_scan_8c_fused_ntl<Z_BF16, 4>(
            state, h, ti, te, sc4, kq, pi, y_l2_scratch, z_raw, gamma, eps, y16, eff_ld16,
            sync.arrived, t0, nch, T, np, out_bf16, k128_x, k128_sx, s_fence_mode, s);
    } else if (eff_ntl == 2) {
        launch_gdn_tc_scan_8c_fused_ntl<Z_BF16, 2>(
            state, h, ti, te, sc4, kq, pi, y_l2_scratch, z_raw, gamma, eps, y16, eff_ld16,
            sync.arrived, t0, nch, T, np, out_bf16, k128_x, k128_sx, s_fence_mode, s);
    } else {
        launch_gdn_tc_scan_8c_fused_ntl<Z_BF16, 8>(
            state, h, ti, te, sc4, kq, pi, y_l2_scratch, z_raw, gamma, eps, y16, eff_ld16,
            sync.arrived, t0, nch, T, np, out_bf16, k128_x, k128_sx, s_fence_mode, s);
    }

    if (cudaGetLastError() != cudaSuccess) return false;
    if (eff_ntl == 2 && !g_logged_ntl2_active.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr,
                     "[strata-agx] gdn_tc_scan: NTL=2 active (np=%d, smem=%zu B, 64 CTAs, 256T)\n",
                     np, kAgxTcScanSmem<2, 2>);
    }
    if (s_fence_mode != 0 && !g_logged_s_before_fence.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr,
                     "[strata-agx] gdn_tc_scan: s_before_fence=%s active (ntl=%d, np=%d, double_np2=%d)\n",
                     (s_fence_mode == 1) ? "decay_only" : "full",
                     eff_ntl, np, use_double_np2 ? 1 : 0);
    }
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
                                       int64_t t0, int nch, int64_t T, int np, void* stream,
                                       int ntl) noexcept {
    return run_gdn_tc_scan_8c_fused_norm_impl<false>(
        state, h, ti, te, sc_float4, kq, pi, y_l2_scratch, z, gamma, eps, y16, ld16, out_bf16,
        t0, nch, T, np, stream, ntl);
}

bool try_gdn_tc_scan_8c_fused_norm_zbf16_agx(float* state, const float* h,
                                             const uint16_t* ti, const float* te, const void* sc_float4,
                                             const uint16_t* kq, const uint16_t* pi,
                                             float* y_l2_scratch, const uint16_t* z_bf16,
                                             const float* gamma, float eps,
                                             uint16_t* y16, int64_t ld16, bool out_bf16,
                                             int64_t t0, int nch, int64_t T, int np, void* stream,
                                             int ntl) noexcept {
    return run_gdn_tc_scan_8c_fused_norm_impl<true>(
        state, h, ti, te, sc_float4, kq, pi, y_l2_scratch, z_bf16, gamma, eps, y16, ld16, out_bf16,
        t0, nch, T, np, stream, ntl);
}

bool try_gdn_varlen_packed_agx(int n_slices,
                               const int32_t* cu_seqlens_host,
                               float* const* state_ptrs_host,
                               float* const* conv_ptrs_host,
                               const float* qkv,
                               const float* conv_w,
                               float* hbuf,
                               const float* gate,
                               const float* beta,
                               const float* z,
                               const float* gamma,
                               float eps,
                               float* y_l2_scratch,
                               uint16_t* y16,
                               int64_t ld16,
                               bool out_bf16,
                               void* tc_scratch,
                               size_t tc_scratch_bytes,
                               void* stream) noexcept {
    if (n_slices < 2 || n_slices > kGdnVarlenMaxSlices) return false;
    if (!cu_seqlens_host || !state_ptrs_host || !conv_ptrs_host) return false;
    if (!qkv || !conv_w || !hbuf || !gate || !beta || !z || !gamma || !y_l2_scratch || !y16 || !tc_scratch) {
        return false;
    }
    if (gdn_state_transposed_enabled_agx()) return false;
    if (((reinterpret_cast<uintptr_t>(hbuf) | reinterpret_cast<uintptr_t>(tc_scratch)) & 15u) != 0u) return false;
    if ((reinterpret_cast<uintptr_t>(y_l2_scratch) & 7u) != 0u) return false;
    if (cu_seqlens_host[0] != 0) return false;

    GdnVarlenConvDesc conv_desc{};
    GdnVarlenScanDesc scan_desc{};
    conv_desc.n_slices = n_slices;
    scan_desc.n_slices = n_slices;
    conv_desc.cu_seqlens[0] = 0;
    scan_desc.cu_seqlens[0] = 0;
    scan_desc.cu_chunks[0]  = 0;

    int total_chunks = 0;
    for (int s = 0; s < n_slices; ++s) {
        const int32_t t0 = cu_seqlens_host[s];
        const int32_t t1 = cu_seqlens_host[s + 1];
        if (t1 <= t0 || !state_ptrs_host[s] || !conv_ptrs_host[s]) return false;
        conv_desc.cu_seqlens[s + 1] = t1;
        scan_desc.cu_seqlens[s + 1] = t1;
        conv_desc.conv_ptrs[s]  = conv_ptrs_host[s];
        scan_desc.state_ptrs[s] = state_ptrs_host[s];
        const int nch_s = (t1 - t0 + kGCH - 1) / kGCH;
        total_chunks += nch_s;
        scan_desc.cu_chunks[s + 1] = total_chunks;
    }
    if (total_chunks <= 0) return false;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevs) {
        (void) cudaGetLastError();
        return false;
    }
    int cc_maj = 0;
    if (cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess || cc_maj < 8) {
        (void) cudaGetLastError();
        return false;
    }

    const int np = gdn_tc_varlen_np_env();
    int ntl = 4;
    if (np == 2) {
        const int ntl2_mode = gdn_tc_scan_ntl2_mode();
        if (ntl2_mode == 1) {
            ntl = 2;
        } else if (ntl2_mode == 2) {
            const int sms = gdn_tc_device_sm_count(dev);
            if (sms > 0 && sms < 4 * kHV) ntl = 2;
        }
    }
    // Strictly forbid NP==1 (or NP!=2) with NTL==2.
    if (ntl == 2 && np != 2) return false;

    auto align256 = [](size_t b) noexcept -> size_t { return (b + 255u) & ~size_t(255u); };
    auto scratch_need_for_chunks = [&](int cap) noexcept -> size_t {
        const size_t c = static_cast<size_t>(cap);
        const size_t ti_b = align256(c * kHV * 2u * kGCH * kGCH * sizeof(uint16_t));
        const size_t te_b = align256(c * kHV * sizeof(float));
        const size_t sc_b = align256(c * kHV * kGCH * sizeof(float4));
        const size_t kq_b = align256(c * kHK * 4u * kGCH * kS * sizeof(uint16_t));
        const size_t pi_b = align256(c * kHV * 2u * kGCH * kGCH * sizeof(uint16_t));
        return ti_b + te_b + sc_b + kq_b + pi_b;
    };

    const int hw_sb_cap = std::max(1, std::min(kMaxNch, static_cast<int>(gdn_tc_tiles4_step_agx(dev) / kGCH)));
    int sb_cap = std::min(total_chunks, hw_sb_cap);
    while (sb_cap > 0 && scratch_need_for_chunks(sb_cap) > tc_scratch_bytes) {
        --sb_cap;
    }
    if (sb_cap <= 0) return false;

    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    GdnTcSyncScratch sync{};
    if (!ensure_dev_varlen_sync_and_attrs(dev, ntl, cs, sync)) return false;

    // Carve superblock TC scratch strictly inside caller's dead tail of m.region (+0 B extra VRAM).
    const size_t c_cap = static_cast<size_t>(sb_cap);
    const size_t ti_b = align256(c_cap * kHV * 2u * kGCH * kGCH * sizeof(uint16_t));
    const size_t te_b = align256(c_cap * kHV * sizeof(float));
    const size_t sc_b = align256(c_cap * kHV * kGCH * sizeof(float4));
    const size_t kq_b = align256(c_cap * kHK * 4u * kGCH * kS * sizeof(uint16_t));
    auto* base = static_cast<unsigned char*>(tc_scratch);
    auto* d_ti = reinterpret_cast<uint16_t*>(base);
    auto* d_te = reinterpret_cast<float*>(base + ti_b);
    auto* d_sc = reinterpret_cast<float4*>(base + ti_b + te_b);
    auto* d_kq = reinterpret_cast<uint16_t*>(base + ti_b + te_b + sc_b);
    auto* d_pi = reinterpret_cast<uint16_t*>(base + ti_b + te_b + sc_b + kq_b);

    const int64_t eff_ld16 = (ld16 > 0) ? ld16 : static_cast<int64_t>(kHV) * kS;

    // Phase 1: Single varlen gdn_conv + L2 norm + conv history update across all K slices.
    // Strictly reads m.qkv -> writes disjoint m.hbuf; NEVER writes aliased m.y / m.y_h.
    gdn_conv_l2_varlen_packed_kernel<<<dim3(static_cast<unsigned>(kC / 128), static_cast<unsigned>(n_slices)),
                                       128u, 0u, cs>>>(conv_desc, qkv, conv_w, hbuf, eps);

    // Alias barrier: CUDA stream FIFO ordering guarantees Phase 1 finished reading m.qkv across all slices
    // before Phase 2 writes m.y (y_l2_scratch) and m.y_h (y16) under STRATA_PF_ALIAS=1.
    for (int gch0 = 0; gch0 < total_chunks; gch0 += sb_cap) {
        const int gch1 = std::min(total_chunks, gch0 + sb_cap);
        const int n_sb = gch1 - gch0;
        int s_first = n_slices;
        int s_last  = -1;
        for (int s = 0; s < n_slices; ++s) {
            if (scan_desc.cu_chunks[s + 1] > gch0 && scan_desc.cu_chunks[s] < gch1) {
                if (s < s_first) s_first = s;
                s_last = s;
            }
        }
        const int n_active = s_last - s_first + 1;
        if (n_active <= 0) continue;

        const dim3 prep_grid(static_cast<unsigned>(n_sb), static_cast<unsigned>(kHK));
        if (np == 2) {
            gdn_tc_prep_varlen_packed_kernel<2><<<prep_grid, 256u, kAgxTcPrepSmem, cs>>>(
                scan_desc, gch0, hbuf, gate, beta, d_ti, d_te, d_sc, d_kq, d_pi);
        } else if (np == 1) {
            gdn_tc_prep_varlen_packed_kernel<1><<<prep_grid, 256u, kAgxTcPrepSmem, cs>>>(
                scan_desc, gch0, hbuf, gate, beta, d_ti, d_te, d_sc, d_kq, d_pi);
        } else {
            gdn_tc_prep_varlen_packed_kernel<3><<<prep_grid, 256u, kAgxTcPrepSmem, cs>>>(
                scan_desc, gch0, hbuf, gate, beta, d_ti, d_te, d_sc, d_kq, d_pi);
        }

        if (ntl == 2) {
            const dim3 scan_grid(static_cast<unsigned>(kHV * 2), static_cast<unsigned>(n_active));
            if (out_bf16) {
                gdn_tc_scan_varlen_packed_kernel<2, true, 2><<<scan_grid, kAgxNt<2>, kAgxTcScanSmem<2, 2>, cs>>>(
                    scan_desc, s_first, gch0, gch1, hbuf, d_ti, d_te, d_sc, d_kq, d_pi,
                    y_l2_scratch, z, gamma, eps, y16, eff_ld16, sync.arrived);
            } else {
                gdn_tc_scan_varlen_packed_kernel<2, false, 2><<<scan_grid, kAgxNt<2>, kAgxTcScanSmem<2, 2>, cs>>>(
                    scan_desc, s_first, gch0, gch1, hbuf, d_ti, d_te, d_sc, d_kq, d_pi,
                    y_l2_scratch, z, gamma, eps, y16, eff_ld16, sync.arrived);
            }
        } else {
            const dim3 scan_grid(static_cast<unsigned>(kHV * 4), static_cast<unsigned>(n_active));
            if (np == 2) {
                if (out_bf16) {
                    gdn_tc_scan_varlen_packed_kernel<2, true, 4><<<scan_grid, kAgxNt<4>, kAgxTcScanSmem<2, 4>, cs>>>(
                        scan_desc, s_first, gch0, gch1, hbuf, d_ti, d_te, d_sc, d_kq, d_pi,
                        y_l2_scratch, z, gamma, eps, y16, eff_ld16, sync.arrived);
                } else {
                    gdn_tc_scan_varlen_packed_kernel<2, false, 4><<<scan_grid, kAgxNt<4>, kAgxTcScanSmem<2, 4>, cs>>>(
                        scan_desc, s_first, gch0, gch1, hbuf, d_ti, d_te, d_sc, d_kq, d_pi,
                        y_l2_scratch, z, gamma, eps, y16, eff_ld16, sync.arrived);
                }
            } else if (np == 1) {
                if (out_bf16) {
                    gdn_tc_scan_varlen_packed_kernel<1, true, 4><<<scan_grid, kAgxNt<4>, kAgxTcScanSmem<1, 4>, cs>>>(
                        scan_desc, s_first, gch0, gch1, hbuf, d_ti, d_te, d_sc, d_kq, d_pi,
                        y_l2_scratch, z, gamma, eps, y16, eff_ld16, sync.arrived);
                } else {
                    gdn_tc_scan_varlen_packed_kernel<1, false, 4><<<scan_grid, kAgxNt<4>, kAgxTcScanSmem<1, 4>, cs>>>(
                        scan_desc, s_first, gch0, gch1, hbuf, d_ti, d_te, d_sc, d_kq, d_pi,
                        y_l2_scratch, z, gamma, eps, y16, eff_ld16, sync.arrived);
                }
            } else {
                if (out_bf16) {
                    gdn_tc_scan_varlen_packed_kernel<3, true, 4><<<scan_grid, kAgxNt<4>, kAgxTcScanSmem<3, 4>, cs>>>(
                        scan_desc, s_first, gch0, gch1, hbuf, d_ti, d_te, d_sc, d_kq, d_pi,
                        y_l2_scratch, z, gamma, eps, y16, eff_ld16, sync.arrived);
                } else {
                    gdn_tc_scan_varlen_packed_kernel<3, false, 4><<<scan_grid, kAgxNt<4>, kAgxTcScanSmem<3, 4>, cs>>>(
                        scan_desc, s_first, gch0, gch1, hbuf, d_ti, d_te, d_sc, d_kq, d_pi,
                        y_l2_scratch, z, gamma, eps, y16, eff_ld16, sync.arrived);
                }
            }
        }
    }

    if (cudaGetLastError() != cudaSuccess) return false;
    if (!g_logged_varlen_packed.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr,
                     "[strata-agx] gdn_varlen_packed: active (K=%d, chunks=%d, sb_cap=%d, np=%d, ntl=%d)\n",
                     n_slices, total_chunks, sb_cap, np, ntl);
    }
    return true;
}

}  // namespace strata::agx::cuda
