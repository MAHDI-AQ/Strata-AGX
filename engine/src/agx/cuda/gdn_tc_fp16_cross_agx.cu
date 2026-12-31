// src/agx/cuda/gdn_tc_fp16_cross_agx.cu - 2x-Rate FP16-Accumulated Cross-Terms with Per-k16
// FP32 Fold (`STRATA_GDN_TC_FP16_CROSS=1`) and Pure-SFU Base-2 MUFU.EX2 / MUFU.RCP GDN Gates &
// Prep (`STRATA_GDN_TC_BASE2_EX2=1`), compiled into `strata_kernels` WITHOUT `-use_fast_math`.
//
// Invariants:
//   - 0 B ptxas reg-spills on sm_86 and sm_89.
//   - 0 accidental FP64 instructions in device code.
//   - Exact IEEE FP16 subnormal preservation (no `-use_fast_math`, no `.ftz` on HMUL2).
//   - Mandatory per-k16 FP32 fold of cross-term FP16 accumulators (`|d16| <= 8,192 << 65,504`).
//   - Preserves exact base-e `gate` & `sc.w` ABI across all GDN fallback and fused paths.

#include "strata/agx/gdn_tc_fp16_cross.hpp"
#include "strata/agx/device_profile.hpp"
#include "strata/agx/env.hpp"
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
#include <cstdio>
#include <cstring>
#include <mutex>

namespace strata::agx::cuda {
namespace {

constexpr int kS      = static_cast<int>(strata::core::kCompiledGeometry.ssm_state_size);    // 128
constexpr int kHK     = static_cast<int>(strata::core::kCompiledGeometry.ssm_k_heads);       // 16
constexpr int kHV     = static_cast<int>(strata::core::kCompiledGeometry.ssm_v_heads);       // 32
constexpr int kC      = static_cast<int>(strata::core::kCompiledGeometry.ssm_conv_channels); // 8192
constexpr int kVPK    = kHV / kHK;                                                           // 2
constexpr int kGCH    = 32;
constexpr int kGTP    = kGCH + 1;                                                            // 33
constexpr int kMaxNch = 32;                                                                  // step <= 1024 for fused-norm (lockstep with gdn_tc_agx.cu)
constexpr int kKP     = kS + 8;                                                              // 136
constexpr int kPP     = kGCH + 8;                                                            // 40
constexpr int kCW8    = kS / 8;                                                              // 16

static_assert(kS == 128 && kHK == 16 && kHV == 32 && (kHV % 4) == 0 && kMaxNch * kGCH == 1024,
              "gdn_tc_fp16_cross_agx requires q4_lite GDN geometry (S=128, HK=16, HV=32, max_step=1024)");

template <int NTL>
constexpr int kCrossVp = kS / NTL + 8;

template <int NTL>
constexpr int kCrossNw = kCW8 / NTL;

template <int NTL>
constexpr int kCrossNt = kCrossNw<NTL> * 32;

constexpr size_t kPrepSmemBytes =
    static_cast<size_t>(4) * kGCH * kKP * 2u + static_cast<size_t>(2) * kGCH * kGTP * 4u;
static_assert(kVPK * kGCH * kGTP * 4 <= 4 * kGCH * kKP * 2,
              "gdn_tc_fp16_cross_agx: A buffer must fit inside shared image region");

// Compact SMEM plan per (NP, NTL in {2, 4, 8}): NP=2 drops unused ql/pl planes (66,176 B at NTL=4); NP=3 -> 86,144 B.
template <int NP, int NTL = 4>
constexpr size_t kScan8cCrossSmemBytes =
    (NP == 2)
        ? (2u * (3u * kGCH * kKP * 2u + kGCH * 16u) + kGCH * kCrossVp<NTL> * 4u + 3u * kGCH * kPP * 2u + 16u +
           2u * 3u * kCrossNw<NTL> * 4u + 16u)
        : (2u * (4u * kGCH * kKP * 2u + kGCH * 16u) + kGCH * kCrossVp<NTL> * 4u + 4u * kGCH * kPP * 2u + 16u +
           2u * 3u * kCrossNw<NTL> * 4u + 16u);

static_assert(kScan8cCrossSmemBytes<2, 4> == 66176u && kScan8cCrossSmemBytes<3, 4> == 86144u,
              "gdn_tc_fp16_cross_agx SMEM size check");

__device__ __forceinline__ void gcross_cp16(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 : : "r"(static_cast<unsigned>(__cvta_generic_to_shared(dst))), "l"(src) : "memory");
#else
    (void) dst; (void) src;
#endif
}

__device__ __forceinline__ void gcross_cp4(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n"
                 : : "r"(static_cast<unsigned>(__cvta_generic_to_shared(dst))), "l"(src) : "memory");
#else
    (void) dst; (void) src;
#endif
}

__device__ __forceinline__ void gcross_cp_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void gcross_cp_wait_all() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
}

__device__ __forceinline__ float gcross_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float gcross_warp_max(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(v)));
#else
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
#endif
}

__device__ __forceinline__ float gcross_pow2(int e) { return __int_as_float((e + 127) << 23); }

__device__ __forceinline__ int gcross_scale_exp(float m) {
    if (m == 0.0f) return 0;
    const int e = 14 - ((__float_as_int(m) >> 23) - 127);
    return e < -40 ? -40 : (e > 40 ? 40 : e);
}

__device__ __forceinline__ float4 gcross_lds128(const float4* smem) {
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

__device__ __forceinline__ void gcross_ldsm_x4(uint32_t (&r)[4], const void* smem) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(static_cast<unsigned>(__cvta_generic_to_shared(smem))));
#else
    r[0] = r[1] = r[2] = r[3] = 0u; (void) smem;
#endif
}

__device__ __forceinline__ void gcross_ldsm_x4_trans(uint32_t (&r)[4], const void* smem) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(static_cast<unsigned>(__cvta_generic_to_shared(smem))));
#else
    r[0] = r[1] = r[2] = r[3] = 0u; (void) smem;
#endif
}

__device__ __forceinline__ uint32_t gcross_movm_trans(uint32_t x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t y;
    asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(y) : "r"(x));
    return y;
#else
    (void) x; return 0u;
#endif
}

__device__ __forceinline__ void gcross_split_f16x2_unscaled(float x0, float x1, uint32_t& hi, uint32_t& lo) {
    union { __half2 h; uint32_t u; } cv;
    cv.h = __floats2half2_rn(x0, x1);
    hi = cv.u;
    const float2 r = __half22float2(cv.h);
    cv.h = __floats2half2_rn(x0 - r.x, x1 - r.y);
    lo = cv.u;
}

__device__ __forceinline__ void gcross_hi_store4(uint16_t* hi, float4 v, float scale) {
    const __half2 h0 = __floats2half2_rn(v.x * scale, v.y * scale);
    const __half2 h1 = __floats2half2_rn(v.z * scale, v.w * scale);
    *reinterpret_cast<uint2*>(hi) = make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                                               *reinterpret_cast<const uint32_t*>(&h1));
}

__device__ __forceinline__ void gcross_split_store4(uint16_t* hi, uint16_t* lo, float4 v, float scale) {
    uint32_t h0, l0, h1, l1;
    gcross_split_f16x2_unscaled(v.x * scale, v.y * scale, h0, l0);
    gcross_split_f16x2_unscaled(v.z * scale, v.w * scale, h1, l1);
    *reinterpret_cast<uint2*>(hi) = make_uint2(h0, h1);
    *reinterpret_cast<uint2*>(lo) = make_uint2(l0, l1);
}

__device__ __forceinline__ void gcross_mma3_f32_ref(float (&c)[4], const uint32_t (&ah)[4], const uint32_t (&al)[4],
                                                    uint32_t bh0, uint32_t bh1, uint32_t bl0, uint32_t bl1) {
    gdn_tc_mma_f32_acc_m16n8k16(c, al, bh0, bh1);
    gdn_tc_mma_f32_acc_m16n8k16(c, ah, bl0, bl1);
    gdn_tc_mma_f32_acc_m16n8k16(c, ah, bh0, bh1);
}

__device__ __forceinline__ void gcross_mma3_f32_t_ref(float (&c)[4], const uint32_t (&ah)[4], const uint32_t (&al)[4],
                                                      uint32_t bh0, uint32_t bh1, uint32_t bl0, uint32_t bl1) {
    gdn_tc_mma_f32_acc_m16n8k16(c, ah, bl0, bl1);
    gdn_tc_mma_f32_acc_m16n8k16(c, al, bh0, bh1);
    gdn_tc_mma_f32_acc_m16n8k16(c, ah, bh0, bh1);
}

__device__ __forceinline__ uint16_t gcross_f32_to_f16(float f) {
    return __half_as_ushort(__float2half_rn(f));
}

__device__ __forceinline__ uint16_t gcross_f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 64u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

// ---- Kernel 1: Pure-SFU GDN Gates (`MUFU.EX2` + `MUFU.LG2` + `MUFU.RCP`) ----
template <bool USE_SFU, bool PRE_SCALE_LOG2>
__global__ void __launch_bounds__(256, 4)
gdn_gates4_base2_sfu_agx_kernel(const float4* __restrict__ ab,
                                const float4* __restrict__ dt,
                                const float4* __restrict__ ssm_a,
                                float4* __restrict__ gate,
                                float4* __restrict__ beta,
                                int64_t T) {
    constexpr int kHV4 = kHV / 4;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= T * kHV4) return;
    const int64_t t = i / kHV4;
    const int h = static_cast<int>(i % kHV4);
    const float4 a4 = ab[t * 2 * kHV4 + h];
    const float4 b4 = ab[t * 2 * kHV4 + kHV4 + h];
    const float4 d4 = dt[h];
    const float4 s4 = ssm_a[h];
    const float post = PRE_SCALE_LOG2 ? kGdnLog2E : 1.0f;
    const float v0 = a4.x + d4.x, v1 = a4.y + d4.y, v2 = a4.z + d4.z, v3 = a4.w + d4.w;
    float g0, g1, g2, g3, b0, b1, b2, b3;
    if constexpr (USE_SFU) {
        g0 = (gdn_tc_softplus_base2_sfu(v0) * s4.x) * post;
        g1 = (gdn_tc_softplus_base2_sfu(v1) * s4.y) * post;
        g2 = (gdn_tc_softplus_base2_sfu(v2) * s4.z) * post;
        g3 = (gdn_tc_softplus_base2_sfu(v3) * s4.w) * post;
        b0 = gdn_tc_sigmoid_base2_sfu(b4.x);
        b1 = gdn_tc_sigmoid_base2_sfu(b4.y);
        b2 = gdn_tc_sigmoid_base2_sfu(b4.z);
        b3 = gdn_tc_sigmoid_base2_sfu(b4.w);
    } else {
        g0 = ((v0 > 20.0f ? v0 : log1pf(__expf(v0))) * s4.x) * post;
        g1 = ((v1 > 20.0f ? v1 : log1pf(__expf(v1))) * s4.y) * post;
        g2 = ((v2 > 20.0f ? v2 : log1pf(__expf(v2))) * s4.z) * post;
        g3 = ((v3 > 20.0f ? v3 : log1pf(__expf(v3))) * s4.w) * post;
        b0 = 1.0f / (1.0f + __expf(-b4.x));
        b1 = 1.0f / (1.0f + __expf(-b4.y));
        b2 = 1.0f / (1.0f + __expf(-b4.z));
        b3 = 1.0f / (1.0f + __expf(-b4.w));
    }
    gate[i] = make_float4(g0, g1, g2, g3);
    beta[i] = make_float4(b0, b1, b2, b3);
}

// ---- Kernel 2: GDN TC Prep with Base-2 MUFU.EX2 + Optional 2x-Rate FP16-Acc Cross-Term Gram ----
template <bool FUSE_QK, int NP_PREP, bool BASE2_EX2, bool FP16_CROSS>
__global__ void __launch_bounds__(256, 2)
gdn_tc_prep_cross_agx_kernel(const float* __restrict__ h,
                             const float* __restrict__ gate,
                             const float* __restrict__ beta,
                             uint16_t* __restrict__ ti,
                             float* __restrict__ te,
                             float4* __restrict__ sc,
                             uint16_t* __restrict__ kq,
                             uint16_t* __restrict__ pi,
                             int64_t t0,
                             int64_t T,
                             const float* __restrict__ qkv,
                             const float* __restrict__ conv_w,
                             const float* __restrict__ hist,
                             float l2eps) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) float gsm[];
    uint16_t* im  = reinterpret_cast<uint16_t*>(gsm);  // [4][kGCH][kKP]
    float* skk    = gsm + 4 * kGCH * kKP / 2;          // [kGCH][kGTP]
    float* sqk    = skk + kGCH * kGTP;                 // [kGCH][kGTP]
    float* sa     = gsm;                               // [kVPK][kGCH][kGTP]

    const int qh = blockIdx.y;
    const int ch = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int64_t tb = t0 + static_cast<int64_t>(ch) * kGCH;
    const int n = static_cast<int>(min(static_cast<int64_t>(kGCH), T - tb));

    const int j  = warp % kVPK;
    const int vh = qh + j * kHK;
    const int i  = lane;
    const bool pv = (warp < 2 * kVPK) && (i < n);
    const float b = pv ? beta[(tb + i) * kHV + vh] : 0.0f;
    // Hoist LOG2E pre-multiply ONCE on load (outside all 32-element P and A loops).
    float gam = pv ? (BASE2_EX2 ? (gate[(tb + i) * kHV + vh] * kGdnLog2E) : gate[(tb + i) * kHV + vh]) : 0.0f;
    uint16_t* img = kq + (static_cast<size_t>(ch) * kHK + qh) * 4 * kGCH * kS;

    if constexpr (FUSE_QK) {
        (void) h;
        const int is_k    = warp >> 2;
        const int w_sub   = warp & 3;
        const int t_start = w_sub * 8;
        const int c0      = (is_k ? kHK * kS : 0) + qh * kS + lane * 4;
        float wr[4][4];
#pragma unroll
        for (int ii = 0; ii < 4; ++ii)
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) wr[ii][kk] = conv_w[(c0 + ii) * 4 + kk];
        auto input = [&](int64_t gt) -> float4 {
            if (gt >= 0) return *reinterpret_cast<const float4*>(qkv + gt * kC + c0);
            return make_float4(hist[(c0 + 0) * 3 + static_cast<int>(gt + 3)],
                               hist[(c0 + 1) * 3 + static_cast<int>(gt + 3)],
                               hist[(c0 + 2) * 3 + static_cast<int>(gt + 3)],
                               hist[(c0 + 3) * 3 + static_cast<int>(gt + 3)]);
        };
        float4 p0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), p1 = p0, p2 = p0;
        if (t_start < n) {
            p0 = input(tb + t_start - 3);
            p1 = input(tb + t_start - 2);
            p2 = input(tb + t_start - 1);
        }
        const int im_base  = is_k ? 0 : (2 * kGCH * kKP);
        const int img_base = is_k ? 0 : (2 * kGCH * kS);
        const int r = lane * 4;
#pragma unroll 1
        for (int t = t_start; t < t_start + 8; ++t) {
            float4 fv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (t < n) {
                const float4 x = *reinterpret_cast<const float4*>(qkv + (tb + t) * kC + c0);
                const float xv[4] = {x.x, x.y, x.z, x.w};
                const float a0[4] = {p0.x, p0.y, p0.z, p0.w};
                const float a1[4] = {p1.x, p1.y, p1.z, p1.w};
                const float a2[4] = {p2.x, p2.y, p2.z, p2.w};
                float o[4];
                float sq = 0.0f;
#pragma unroll
                for (int ii = 0; ii < 4; ++ii) {
                    const float sv = a0[ii] * wr[ii][0] + a1[ii] * wr[ii][1] + a2[ii] * wr[ii][2] + xv[ii] * wr[ii][3];
                    if constexpr (BASE2_EX2) {
                        o[ii] = sv * gdn_tc_sigmoid_base2_sfu(sv);
                    } else {
                        o[ii] = sv / (1.0f + __expf(-sv));
                    }
                    sq = fmaf(o[ii], o[ii], sq);
                }
#pragma unroll
                for (int m = 16; m > 0; m >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, m);
                const float rn = rsqrtf(sq + l2eps);
                fv = make_float4(o[0] * rn, o[1] * rn, o[2] * rn, o[3] * rn);
                p0 = p1; p1 = p2; p2 = x;
            }
            const int o_im = im_base + t * kKP + r;
            gcross_split_store4(im + o_im, im + o_im + kGCH * kKP, fv, 256.0f);
            const int o_img = img_base + t * kS + r;
            gcross_split_store4(img + o_img, img + o_img + kGCH * kS, fv, 256.0f);
        }
    } else {
        (void) qkv; (void) conv_w; (void) hist; (void) l2eps;
        constexpr int kNP = kGCH * kS / 4 / 256;
        float4 kv[kNP], qv[kNP];
#pragma unroll
        for (int m = 0; m < kNP; ++m) {
            const int p = tid + 256 * m, t = p / (kS / 4), r = (p % (kS / 4)) * 4;
            kv[m] = t < n ? *reinterpret_cast<const float4*>(h + (tb + t) * kC + kHK * kS + qh * kS + r)
                          : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            qv[m] = t < n ? *reinterpret_cast<const float4*>(h + (tb + t) * kC + qh * kS + r)
                          : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
#pragma unroll
        for (int m = 0; m < kNP; ++m) {
            const int p = tid + 256 * m, t = p / (kS / 4), r = (p % (kS / 4)) * 4;
            const int o = t * kKP + r;
            if constexpr (NP_PREP == 1) {
                gcross_hi_store4(im + o, kv[m], 256.0f);
                gcross_hi_store4(im + 2 * kGCH * kKP + o, qv[m], 256.0f);
                gcross_hi_store4(img + t * kS + r, kv[m], 256.0f);
                gcross_hi_store4(img + 2 * kGCH * kS + t * kS + r, qv[m], 256.0f);
            } else {
                gcross_split_store4(im + o, im + kGCH * kKP + o, kv[m], 256.0f);
                gcross_split_store4(im + 2 * kGCH * kKP + o, im + 3 * kGCH * kKP + o, qv[m], 256.0f);
                gcross_split_store4(img + t * kS + r, img + kGCH * kS + t * kS + r, kv[m], 256.0f);
                if constexpr (NP_PREP == 3) {
                    gcross_split_store4(img + 2 * kGCH * kS + t * kS + r, img + 3 * kGCH * kS + t * kS + r, qv[m], 256.0f);
                } else {
                    gcross_hi_store4(img + 2 * kGCH * kS + t * kS + r, qv[m], 256.0f);
                }
            }
        }
    }
    __syncthreads();

    // Gram products k_t.k_i and q_t.k_i.
    {
        const int pr = warp >> 2, mt = (warp >> 1) & 1, np = warp & 1;
        const uint16_t* ah_ = im + 2 * pr * kGCH * kKP + (16 * mt + (lane & 7) + 8 * ((lane >> 3) & 1)) * kKP + 8 * (lane >> 4);
        const uint16_t* bh_ = im + (16 * np + 8 * (lane >> 4) + (lane & 7)) * kKP + 8 * ((lane >> 3) & 1);
        float c[2][4] = {};
#pragma unroll
        for (int kk = 0; kk < kS / 16; ++kk) {
            uint32_t ah[4], bh[4];
            gcross_ldsm_x4(ah, ah_ + 16 * kk);
            gcross_ldsm_x4(bh, bh_ + 16 * kk);
            if constexpr (NP_PREP == 1) {
                gdn_tc_mma_f32_acc_m16n8k16(c[0], ah, bh[0], bh[1]);
                gdn_tc_mma_f32_acc_m16n8k16(c[1], ah, bh[2], bh[3]);
            } else {
                uint32_t al[4], bl[4];
                gcross_ldsm_x4(al, ah_ + kGCH * kKP + 16 * kk);
                gcross_ldsm_x4(bl, bh_ + kGCH * kKP + 16 * kk);
                if constexpr (FP16_CROSS) {
                    const uint32_t al_s[4] = {
                        gdn_tc_scale_lo_h2(al[0]),
                        gdn_tc_scale_lo_h2(al[1]),
                        gdn_tc_scale_lo_h2(al[2]),
                        gdn_tc_scale_lo_h2(al[3]),
                    };
                    gdn_tc_mma3_fp16_cross_prescaled_a(c[0], ah, al_s, bh[0], bh[1], bl[0], bl[1]);
                    gdn_tc_mma3_fp16_cross_prescaled_a(c[1], ah, al_s, bh[2], bh[3], bl[2], bl[3]);
                } else {
                    gcross_mma3_f32_ref(c[0], ah, al, bh[0], bh[1], bl[0], bl[1]);
                    gcross_mma3_f32_ref(c[1], ah, al, bh[2], bh[3], bl[2], bl[3]);
                }
            }
        }
        float* g = pr ? sqk : skk;
        const int gid = lane >> 2, tig = lane & 3;
#pragma unroll
        for (int jj = 0; jj < 2; ++jj)
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int t = 16 * mt + gid + 8 * (q >> 1);
                const int ii = 16 * np + 8 * jj + 2 * tig + (q & 1);
                g[t * kGTP + ii] = (ii <= t) ? (c[jj][q] * gcross_pow2(-16)) : 0.0f;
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
        uint16_t* Ph = pi + (static_cast<int64_t>(ch) * kHV + vh) * 2 * kGCH * kGCH;
        uint16_t* Pl = Ph + kGCH * kGCH;
#pragma unroll
        for (int t = 0; t < kGCH; ++t) {
            const float gt = __shfl_sync(0xffffffffu, gam, t);
            const float decay = BASE2_EX2 ? gdn_tc_ex2_ftz(gt - gam) : expf(gt - gam);
            const float p = (i <= t ? decay * sqk[t * kGTP + i] : 0.0f) * 256.0f;
            const __half hi = __float2half_rn(p);
            Ph[t * kGCH + i] = __half_as_ushort(hi);
            if constexpr (NP_PREP == 3) {
                Pl[t * kGCH + i] = __half_as_ushort(__float2half_rn(p - __half2float(hi)));
            }
        }
        const float gL = __shfl_sync(0xffffffffu, gam, kGCH - 1);
        const float eg = BASE2_EX2 ? gdn_tc_ex2_ftz(gam) : expf(gam);
        const float ef = BASE2_EX2 ? gdn_tc_ex2_ftz(gL - gam) : expf(gL - gam);
        // Preserve exact base-e sc.w ABI for all downstream readers.
        const float gw = BASE2_EX2 ? (gam * kGdnLn2) : gam;
        sc[(static_cast<int64_t>(ch) * kHV + vh) * kGCH + i] = make_float4(b, eg, ef, gw);
        return;
    }

    float* a = sa + j * kGCH * kGTP;
#pragma unroll
    for (int t = 0; t < kGCH; ++t) {
        const float gt = __shfl_sync(0xffffffffu, gam, t);
        const float bt = __shfl_sync(0xffffffffu, b, t);
        const float decay = BASE2_EX2 ? gdn_tc_ex2_ftz(gt - gam) : expf(gt - gam);
        a[t * kGTP + i] = (i < t) ? (bt * decay * skk[t * kGTP + i]) : (i == t ? 1.0f : 0.0f);
    }
    __syncwarp();

    float tv[kGCH];
    tv[0] = (i == 0) ? 1.0f : 0.0f;
#pragma unroll
    for (int t = 1; t < kGCH; ++t) {
        float v = 0.0f;
#pragma unroll
        for (int k = 0; k < t; ++k) v = fmaf(-a[t * kGTP + k], tv[k], v);
        tv[t] = (i < t) ? v : (i == t ? 1.0f : 0.0f);
    }

    float mt4[4] = {};
#pragma unroll
    for (int t = 0; t < kGCH; ++t) mt4[t & 3] = fmaxf(mt4[t & 3], fabsf(tv[t]));
    const int et = gcross_scale_exp(gcross_warp_max(fmaxf(fmaxf(mt4[0], mt4[1]), fmaxf(mt4[2], mt4[3]))));
    const float sT = gcross_pow2(et);
    uint16_t* Th = ti + (static_cast<int64_t>(ch) * kHV + vh) * 2 * kGCH * kGCH;
    uint16_t* Tl = Th + kGCH * kGCH;
#pragma unroll
    for (int t = 0; t < kGCH; ++t) {
        const float x = tv[t] * sT;
        const __half hi = __float2half_rn(x);
        Th[t * kGCH + i] = __half_as_ushort(hi);
        if constexpr (NP_PREP >= 2) {
            Tl[t * kGCH + i] = __half_as_ushort(__float2half_rn(x - __half2float(hi)));
        }
    }
    if (i == 0) te[static_cast<int64_t>(ch) * kHV + vh] = gcross_pow2(-et);
#else
    (void) h; (void) gate; (void) beta; (void) ti; (void) te; (void) sc; (void) kq; (void) pi;
    (void) t0; (void) T; (void) qkv; (void) conv_w; (void) hist; (void) l2eps;
#endif
}

// ---- Transposed 8-Col/Warp Products (FP16-Acc Cross Terms w/ Per-k16 FP32 Fold vs FP32 Ref) ----
template <int NP_X, int NP_Q, bool FP16_CROSS>
__device__ __forceinline__ void gcross_prod_state_8c(const float (&s)[8][4],
                                                     float sA,
                                                     const uint16_t* kh,
                                                     const uint16_t* kl,
                                                     const uint16_t* qh,
                                                     const uint16_t* ql,
                                                     float (&x)[2][4],
                                                     float (&qs)[2][4]) {
    const int lane = threadIdx.x & 31;
    const int a_off = (8 * ((lane >> 3) & 1) + (lane & 7)) * kKP + 8 * (lane >> 4);
#pragma unroll
    for (int kk = 0; kk < kS / 16; ++kk) {
        uint32_t h0, l0, h1, l1;
        if constexpr (FP16_CROSS) {
            gdn_tc_split_f16x2_lo_scaled(s[kk][0] * sA, s[kk][1] * sA, h0, l0);
            gdn_tc_split_f16x2_lo_scaled(s[kk][2] * sA, s[kk][3] * sA, h1, l1);
        } else {
            gcross_split_f16x2_unscaled(s[kk][0] * sA, s[kk][1] * sA, h0, l0);
            gcross_split_f16x2_unscaled(s[kk][2] * sA, s[kk][3] * sA, h1, l1);
        }
        const uint32_t bh0 = gcross_movm_trans(h0);
        const uint32_t bh1 = gcross_movm_trans(h1);
        const uint32_t bl0 = (NP_X == 3 || NP_Q == 3) ? gcross_movm_trans(l0) : 0u;
        const uint32_t bl1 = (NP_X == 3 || NP_Q == 3) ? gcross_movm_trans(l1) : 0u;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int o = a_off + 16 * mt * kKP + 16 * kk;
            uint32_t ah[4], al[4];
            gcross_ldsm_x4(ah, kh + o);
            if constexpr (NP_X == 3) {
                gcross_ldsm_x4(al, kl + o);
                if constexpr (FP16_CROSS) {
                    gdn_tc_mma3_fp16_cross_t_prescaled_b(x[mt], ah, al, bh0, bh1, bl0, bl1);
                } else {
                    gcross_mma3_f32_t_ref(x[mt], ah, al, bh0, bh1, bl0, bl1);
                }
            } else {
                gdn_tc_mma_f32_acc_m16n8k16(x[mt], ah, bh0, bh1);
            }
            gcross_ldsm_x4(ah, qh + o);
            if constexpr (NP_Q == 3) {
                gcross_ldsm_x4(al, ql + o);
                if constexpr (FP16_CROSS) {
                    gdn_tc_mma3_fp16_cross_t_prescaled_b(qs[mt], ah, al, bh0, bh1, bl0, bl1);
                } else {
                    gcross_mma3_f32_t_ref(qs[mt], ah, al, bh0, bh1, bl0, bl1);
                }
            } else {
                gdn_tc_mma_f32_acc_m16n8k16(qs[mt], ah, bh0, bh1);
            }
        }
    }
}

template <bool SKIP, int NP_P, bool FP16_CROSS>
__device__ __forceinline__ void gcross_prod_dt_8c(const float (&dt)[2][4],
                                                  float sD,
                                                  const uint16_t* ph,
                                                  const uint16_t* pl,
                                                  float (&ot)[2][4]) {
    const int lane = threadIdx.x & 31;
    const int a_off = (8 * ((lane >> 3) & 1) + (lane & 7)) * kPP + 8 * (lane >> 4);
#pragma unroll
    for (int ks = 0; ks < kGCH / 16; ++ks) {
        uint32_t h0, l0, h1, l1;
        if constexpr (FP16_CROSS) {
            gdn_tc_split_f16x2_lo_scaled(dt[ks][0] * sD, dt[ks][1] * sD, h0, l0);
            gdn_tc_split_f16x2_lo_scaled(dt[ks][2] * sD, dt[ks][3] * sD, h1, l1);
        } else {
            gcross_split_f16x2_unscaled(dt[ks][0] * sD, dt[ks][1] * sD, h0, l0);
            gcross_split_f16x2_unscaled(dt[ks][2] * sD, dt[ks][3] * sD, h1, l1);
        }
        const uint32_t bh0 = gcross_movm_trans(h0);
        const uint32_t bh1 = gcross_movm_trans(h1);
        const uint32_t bl0 = (NP_P == 3) ? gcross_movm_trans(l0) : 0u;
        const uint32_t bl1 = (NP_P == 3) ? gcross_movm_trans(l1) : 0u;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            if (SKIP && ks == 1 && mt == 0) continue;
            const int o = a_off + 16 * mt * kPP + 16 * ks;
            uint32_t ah[4], al[4];
            gcross_ldsm_x4(ah, ph + o);
            if constexpr (NP_P == 3) {
                gcross_ldsm_x4(al, pl + o);
                if constexpr (FP16_CROSS) {
                    gdn_tc_mma3_fp16_cross_t_prescaled_b(ot[mt], ah, al, bh0, bh1, bl0, bl1);
                } else {
                    gcross_mma3_f32_t_ref(ot[mt], ah, al, bh0, bh1, bl0, bl1);
                }
            } else {
                gdn_tc_mma_f32_acc_m16n8k16(ot[mt], ah, bh0, bh1);
            }
        }
    }
}

template <int NP_S, bool FP16_CROSS>
__device__ __forceinline__ void gcross_update_state_8c(float (&s)[8][4],
                                                       const float (&dd)[2][4],
                                                       const uint16_t* kh,
                                                       const uint16_t* kl) {
    const int lane = threadIdx.x & 31;
    const int at_off = (8 * (lane >> 4) + (lane & 7)) * kKP + 8 * ((lane >> 3) & 1);
#pragma unroll
    for (int ks = 0; ks < kGCH / 16; ++ks) {
        uint32_t h0, l0, h1, l1;
        if constexpr (FP16_CROSS) {
            gdn_tc_split_f16x2_lo_scaled(dd[ks][0], dd[ks][1], h0, l0);
            gdn_tc_split_f16x2_lo_scaled(dd[ks][2], dd[ks][3], h1, l1);
        } else {
            gcross_split_f16x2_unscaled(dd[ks][0], dd[ks][1], h0, l0);
            gcross_split_f16x2_unscaled(dd[ks][2], dd[ks][3], h1, l1);
        }
        const uint32_t bh0 = gcross_movm_trans(h0);
        const uint32_t bh1 = gcross_movm_trans(h1);
        const uint32_t bl0 = (NP_S == 3) ? gcross_movm_trans(l0) : 0u;
        const uint32_t bl1 = (NP_S == 3) ? gcross_movm_trans(l1) : 0u;
#pragma unroll
        for (int mt = 0; mt < kS / 16; ++mt) {
            const int o = at_off + 16 * ks * kKP + 16 * mt;
            uint32_t ah[4], al[4];
            gcross_ldsm_x4_trans(ah, kh + o);
            if constexpr (NP_S == 3) {
                gcross_ldsm_x4_trans(al, kl + o);
                if constexpr (FP16_CROSS) {
                    gdn_tc_mma3_fp16_cross_t_prescaled_b(s[mt], ah, al, bh0, bh1, bl0, bl1);
                } else {
                    gcross_mma3_f32_t_ref(s[mt], ah, al, bh0, bh1, bl0, bl1);
                }
            } else {
                gdn_tc_mma_f32_acc_m16n8k16(s[mt], ah, bh0, bh1);
            }
        }
    }
}

// ---- Kernel 3: 8-Col/Warp Split GDN TC Scan (Standalone + Optional Last-Tile-Wins Fused Norm) ----
template <int NP, bool FP16_CROSS, bool FUSED_NORM, bool OUT_BF16, bool BASE2_SIGM, bool Z_BF16 = false, int NTL = 4>
__global__ void __launch_bounds__(kCrossNt<NTL>, 1)
gdn_tc_scan_8c_cross_agx_kernel(float* __restrict__ state,
                                const float* __restrict__ h,
                                const uint16_t* __restrict__ tig_,
                                const float* __restrict__ teg,
                                const float4* __restrict__ scg,
                                const uint16_t* __restrict__ kqg,
                                const uint16_t* __restrict__ pig,
                                float* __restrict__ oc_out,
                                const void* __restrict__ z_raw,
                                const float* __restrict__ gamma,
                                float eps,
                                uint16_t* __restrict__ y16,
                                int64_t ld16,
                                unsigned int* __restrict__ arrived,
                                int64_t t0,
                                int nch,
                                int64_t T,
                                int8_t* __restrict__ k128_x_i8,
                                float* __restrict__ k128_sx) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(NP == 2 || NP == 3, "gdn_tc_scan_8c_cross_agx_kernel supports NP in {2, 3}");
    static_assert(NTL == 2 || NTL == 4 || NTL == 8,
                  "gdn_tc_scan_8c_cross_agx_kernel: NTL must be in {2, 4, 8} ({3, 5, 6} banned)");
    constexpr int kVP = kCrossVp<NTL>;
    constexpr int kNW = kCrossNw<NTL>;
    constexpr int kNT = kCrossNt<NTL>;
    extern __shared__ __align__(16) unsigned char sm[];

    uint16_t* kh = reinterpret_cast<uint16_t*>(sm);
    uint16_t* kl = kh + 2 * kGCH * kKP;
    uint16_t* qh = kl + 2 * kGCH * kKP;
    uint16_t* ql = (NP == 3) ? (qh + 2 * kGCH * kKP) : nullptr;
    float* sv    = reinterpret_cast<float*>((NP == 3 ? ql : qh) + 2 * kGCH * kKP);
    uint16_t* th = reinterpret_cast<uint16_t*>(sv + kGCH * kVP);
    uint16_t* tl = th + kGCH * kPP;
    uint16_t* ph = tl + kGCH * kPP;
    uint16_t* pl = (NP == 3) ? (ph + kGCH * kPP) : nullptr;
    float4* sc   = reinterpret_cast<float4*>((NP == 3 ? pl : ph) + kGCH * kPP);
    float* ste   = reinterpret_cast<float*>(sc + 2 * kGCH);
    float* smax  = ste + 4;
    unsigned int* s_arr = reinterpret_cast<unsigned int*>(smax + 2 * 3 * kNW);

    const int vh = blockIdx.x / NTL;
    const int qhd = vh % kHK;
    const int cb = (blockIdx.x % NTL) * (kS / NTL);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const size_t rs = static_cast<size_t>(kHV) * kS;

    auto stage = [&](int ch, int b, int parts) {
        const int64_t c_t0 = t0 + static_cast<int64_t>(ch) * kGCH;
        const int n = static_cast<int>(min(static_cast<int64_t>(kGCH), T - c_t0));
        if (parts & 1) {
            const uint16_t* img = kqg + (static_cast<size_t>(ch) * kHK + qhd) * 4 * kGCH * kS;
            constexpr int kPerImg  = kGCH * kS / 8 / kNT;
            constexpr int kRowStep = kNT / (kS / 8);
            const int m_t0 = tid / (kS / 8);
            const int m_r  = (tid % (kS / 8)) * 8;
            constexpr int kNIm = (NP == 2) ? 3 : 4;
            int n_im = kNIm;
            asm volatile("" : "+r"(n_im));
#pragma unroll 1
            for (int im = 0; im < n_im; ++im) {
                uint16_t* dst_im = kh + (im * 2 + b) * kGCH * kKP + m_r;
                const uint16_t* src_im = img + static_cast<size_t>(im) * kGCH * kS + m_r;
#pragma unroll
                for (int m = 0; m < kPerImg; ++m) {
                    const int t = m_t0 + kRowStep * m;
                    gcross_cp16(dst_im + t * kKP, src_im + t * kS);
                }
            }
            if (tid < kGCH) {
                gcross_cp16(sc + b * kGCH + tid, scg + (static_cast<int64_t>(ch) * kHV + vh) * kGCH + tid);
            }
            if (tid == 0) {
                gcross_cp4(ste + b, teg + static_cast<int64_t>(ch) * kHV + vh);
            }
        }
        if (parts & 2) {
#pragma unroll
            for (int m = 0; m < kGCH * (kS / NTL) / 4 / kNT; ++m) {
                const int p = tid + kNT * m, t = p / (kS / NTL / 4), r = (p % (kS / NTL / 4)) * 4;
                float* dst = sv + t * kVP + r;
                if (t < n) gcross_cp16(dst, h + (c_t0 + t) * kC + 2 * kHK * kS + vh * kS + cb + r);
                else *reinterpret_cast<float4*>(dst) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
#pragma unroll
            for (int pc = tid; pc < 2 * kGCH * kGCH / 8; pc += kNT) {
                const int im = pc / (kGCH * kGCH / 8);
                const int t  = (pc % (kGCH * kGCH / 8)) / (kGCH / 8);
                const int ii = (pc % (kGCH / 8)) * 8;
                const int64_t src = (((static_cast<int64_t>(ch) * kHV + vh) * 2 + im) * kGCH + t) * kGCH + ii;
                const int dst = t * kPP + ii;
                gcross_cp16((im ? tl : th) + dst, tig_ + src);
                if constexpr (NP == 3) {
                    gcross_cp16((im ? pl : ph) + dst, pig + src);
                } else {
                    if (im == 0) gcross_cp16(ph + dst, pig + src);
                }
            }
        }
        gcross_cp_commit();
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
            float* row = smax + (b * 3 + slot) * kNW;
            if (lane == 0) row[warp] = wmax;
            __syncthreads();
            return fmaxf(row[warp & ~1], row[warp | 1]);
        };

        gcross_cp_wait_all();
        __syncthreads();
        if (ch + 1 < nch) stage(ch + 1, b ^ 1, 1);

        const uint16_t* bkh = kh + b * kGCH * kKP;
        const uint16_t* bkl = kl + b * kGCH * kKP;
        const uint16_t* bqh = qh + b * kGCH * kKP;
        const uint16_t* bql = (NP == 3) ? (ql + b * kGCH * kKP) : nullptr;
        const float4* bsc   = sc + b * kGCH;

        // (a) X = K . S and QS = Q . S
        float m4[4] = {};
#pragma unroll
        for (int kk = 0; kk < kS / 16; ++kk)
#pragma unroll
            for (int q = 0; q < 4; ++q) m4[q] = fmaxf(m4[q], fabsf(s[kk][q]));
        const float ms = fmaxf(fmaxf(m4[0], m4[1]), fmaxf(m4[2], m4[3]));
        const int es = gcross_scale_exp(pair_max(0, gcross_warp_max(ms)));
        float x[2][4] = {}, qs[2][4] = {};
        gcross_prod_state_8c<3, (NP == 3 ? 3 : 1), FP16_CROSS>(s, gcross_pow2(es), bkh, bkl, bqh, bql, x, qs);

        // (b) Y = beta_i (V - e'_i X)
        const float eS = gcross_pow2(-(8 + es));
        float yv[2][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int t0_ = 16 * mt + gid, t1_ = t0_ + 8;
            const float4 s0 = gcross_lds128(bsc + t0_), s1 = gcross_lds128(bsc + t1_);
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
        const int ey = gcross_scale_exp(pair_max(1, gcross_warp_max(fmaxf(fmaxf(my4[0], my4[1]), fmaxf(my4[2], my4[3])))));
        float d[2][4] = {};
        gcross_prod_dt_8c<true, 3, FP16_CROSS>(yv, gcross_pow2(ey), th, tl, d);
        const float sYT = gcross_pow2(-ey) * ste[b];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int q = 0; q < 4; ++q) d[mt][q] *= sYT;

        // (d) o = e_t QS + P . D
        float md4[4] = {};
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int q = 0; q < 4; ++q) md4[q] = fmaxf(md4[q], fabsf(d[mt][q]));
        const int ed = gcross_scale_exp(pair_max(2, gcross_warp_max(fmaxf(fmaxf(md4[0], md4[1]), fmaxf(md4[2], md4[3])))));
        const float sD = gcross_pow2(ed), sO = gcross_pow2(ed + 8), sOi = gcross_pow2(-(ed + 8)), eO = gcross_pow2(ed - es);
        float o[2][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const float e0 = gcross_lds128(bsc + 16 * mt + gid).y * eO;
            const float e1 = gcross_lds128(bsc + 16 * mt + gid + 8).y * eO;
            o[mt][0] = qs[mt][0] * e0; o[mt][1] = qs[mt][1] * e0;
            o[mt][2] = qs[mt][2] * e1; o[mt][3] = qs[mt][3] * e1;
        }
        gcross_prod_dt_8c<true, (NP == 3 ? 3 : 1), FP16_CROSS>(d, sD, ph, pl, o);

        if constexpr (FUSED_NORM) {
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int t0_ = 16 * mt + gid;
                if (t0_ < n) {
                    *reinterpret_cast<float2*>(oc_out + (static_cast<size_t>(ch) * kGCH + t0_) * rs +
                                               static_cast<size_t>(vh) * kS + ca + 2 * tig) =
                        make_float2((o[mt][0] * sOi) * out_scale, (o[mt][1] * sOi) * out_scale);
                }
                const int t1_ = t0_ + 8;
                if (t1_ < n) {
                    *reinterpret_cast<float2*>(oc_out + (static_cast<size_t>(ch) * kGCH + t1_) * rs +
                                               static_cast<size_t>(vh) * kS + ca + 2 * tig) =
                        make_float2((o[mt][2] * sOi) * out_scale, (o[mt][3] * sOi) * out_scale);
                }
            }
            const int ch_vh = ch * kHV + vh;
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
                    const size_t y_base = (static_cast<size_t>(ch) * kGCH + t) * rs + static_cast<size_t>(vh) * kS + lane;
                    const float o0 = __ldcg(&oc_out[y_base + 0]);
                    const float o1 = __ldcg(&oc_out[y_base + 32]);
                    const float o2 = __ldcg(&oc_out[y_base + 64]);
                    const float o3 = __ldcg(&oc_out[y_base + 96]);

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

                    const float sp0 = gcross_warp_sum(o0 * o0);
                    const float sp1 = gcross_warp_sum(o1 * o1);
                    const float sp2 = gcross_warp_sum(o2 * o2);
                    const float sp3 = gcross_warp_sum(o3 * o3);
                    const float rn  = rsqrtf((sp0 + sp1 + sp2 + sp3) / static_cast<float>(kS) + eps);

                    const float sz0 = BASE2_SIGM ? gdn_tc_sigmoid_base2_sfu(z0) : (1.0f / (1.0f + __expf(-z0)));
                    const float sz1 = BASE2_SIGM ? gdn_tc_sigmoid_base2_sfu(z1) : (1.0f / (1.0f + __expf(-z1)));
                    const float sz2 = BASE2_SIGM ? gdn_tc_sigmoid_base2_sfu(z2) : (1.0f / (1.0f + __expf(-z2)));
                    const float sz3 = BASE2_SIGM ? gdn_tc_sigmoid_base2_sfu(z3) : (1.0f / (1.0f + __expf(-z3)));
                    const float f0 = o0 * rn * g0 * sz0;
                    const float f1 = o1 * rn * g1 * sz1;
                    const float f2 = o2 * rn * g2 * sz2;
                    const float f3 = o3 * rn * g3 * sz3;

                    const size_t o16 = static_cast<size_t>(c_t0 + t) * static_cast<size_t>(ld16) +
                                       static_cast<size_t>(vh) * kS + lane;
                    if constexpr (OUT_BF16) {
                        y16[o16 + 0]  = gcross_f32_to_bf16(f0);
                        y16[o16 + 32] = gcross_f32_to_bf16(f1);
                        y16[o16 + 64] = gcross_f32_to_bf16(f2);
                        y16[o16 + 96] = gcross_f32_to_bf16(f3);
                    } else {
                        y16[o16 + 0]  = gcross_f32_to_f16(f0);
                        y16[o16 + 32] = gcross_f32_to_f16(f1);
                        y16[o16 + 64] = gcross_f32_to_f16(f2);
                        y16[o16 + 96] = gcross_f32_to_f16(f3);
                    }
                    if (k128_x_i8 != nullptr && k128_sx != nullptr) {
                        // Exact 1-head = 128-elem K_GRP=128 quantization fused right in warp registers (0 SMEM).
                        const float am = gcross_warp_max(fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))));
                        const float inv = (am > 1e-30f && isfinite(am)) ? (127.0f / am) : 0.0f;
                        const size_t x_off = static_cast<size_t>(c_t0 + t) * rs + static_cast<size_t>(vh) * kS + lane;
                        k128_x_i8[x_off + 0]  = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f0 * inv))));
                        k128_x_i8[x_off + 32] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f1 * inv))));
                        k128_x_i8[x_off + 64] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f2 * inv))));
                        k128_x_i8[x_off + 96] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f3 * inv))));
                        if (lane == 0) {
                            k128_sx[static_cast<size_t>(vh) * static_cast<size_t>(T) + static_cast<size_t>(c_t0 + t)] =
                                (am > 1e-30f && isfinite(am)) ? (am * (1.0f / 127.0f)) : 0.0f;
                        }
                    }
                }
                __syncthreads();
                if (tid == 0) arrived[ch_vh] = 0u;
            }
        } else {
            (void) z_raw; (void) gamma; (void) eps; (void) y16; (void) ld16; (void) arrived; (void) s_arr;
            (void) k128_x_i8; (void) k128_sx;
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int t0_ = 16 * mt + gid;
                if (t0_ < n) {
                    *reinterpret_cast<float2*>(oc_out + (c_t0 + t0_) * rs + static_cast<size_t>(vh) * kS + ca + 2 * tig) =
                        make_float2((o[mt][0] * sOi) * out_scale, (o[mt][1] * sOi) * out_scale);
                }
                const int t1_ = t0_ + 8;
                if (t1_ < n) {
                    *reinterpret_cast<float2*>(oc_out + (c_t0 + t1_) * rs + static_cast<size_t>(vh) * kS + ca + 2 * tig) =
                        make_float2((o[mt][2] * sOi) * out_scale, (o[mt][3] * sOi) * out_scale);
                }
            }
        }

        __syncthreads();
        if (ch + 1 < nch) stage(ch + 1, 0, 2);

        // (e) S = eL S0 + K^T . Dd
        const float sPre = gcross_lds128(bsc + kGCH - 1).y * sO;
#pragma unroll
        for (int kk = 0; kk < kS / 16; ++kk)
#pragma unroll
            for (int q = 0; q < 4; ++q) s[kk][q] *= sPre;

        float dd[2][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const float f0 = gcross_lds128(bsc + 16 * mt + gid).z * sD;
            const float f1 = gcross_lds128(bsc + 16 * mt + gid + 8).z * sD;
            dd[mt][0] = d[mt][0] * f0; dd[mt][1] = d[mt][1] * f0;
            dd[mt][2] = d[mt][2] * f1; dd[mt][3] = d[mt][3] * f1;
        }
        gcross_update_state_8c<3, FP16_CROSS>(s, dd, bkh, bkl);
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
#else
    (void) state; (void) h; (void) tig_; (void) teg; (void) scg; (void) kqg; (void) pig;
    (void) oc_out; (void) z_raw; (void) gamma; (void) eps; (void) y16; (void) ld16; (void) arrived;
    (void) t0; (void) nch; (void) T; (void) k128_x_i8; (void) k128_sx;
#endif
}

// ---- Per-Device Dynamic SMEM Attribute & Arrival Scratch Management ----
constexpr int kMaxDevs = strata::agx::kDeviceProfileMaxDevices;  // 64
std::mutex    g_gdn_cross_mu;
bool          g_scan_attrs_set[kMaxDevs][3] = {};
int           g_scan_cc[kMaxDevs]           = {};
unsigned int* g_arrived_dev[kMaxDevs]       = {};
std::atomic<bool> g_logged_base2_ex2{false};
std::atomic<bool> g_logged_fp16_cross{false};

bool stream_capturing(cudaStream_t cs) noexcept {
    if (cs == nullptr) return false;
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cs, &st) != cudaSuccess) {
        (void) cudaGetLastError();
        return true;  // fail closed on query error
    }
    return st != cudaStreamCaptureStatusNone;
}

template <typename Fn>
bool ensure_kernel_smem_attr(Fn fn, size_t bytes, int block_threads) noexcept {
    cudaFuncAttributes fa{};
    if (cudaFuncGetAttributes(&fa, fn) != cudaSuccess || fa.binaryVersion < 80 || fa.ptxVersion < 80) {
        (void) cudaGetLastError();
        return false;
    }
    if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    // Live driver occupancy query enforces the real +1,024 B/CTA driver SMEM carveout.
    int occ = 0;
    const cudaError_t oe = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, fn, block_threads, bytes);
    (void) cudaGetLastError();
    return (oe == cudaSuccess && occ >= 1);
}

template <int NTL>
bool configure_cross_ntl_attrs(size_t smem_optin_bytes) noexcept {
    if (smem_optin_bytes < kScan8cCrossSmemBytes<3, NTL>) return false;
    constexpr int kT = kCrossNt<NTL>;
    return ensure_kernel_smem_attr(gdn_tc_scan_8c_cross_agx_kernel<3, true,  false, false, false, false, NTL>, kScan8cCrossSmemBytes<3, NTL>, kT) &&
           ensure_kernel_smem_attr(gdn_tc_scan_8c_cross_agx_kernel<2, true,  false, false, false, false, NTL>, kScan8cCrossSmemBytes<2, NTL>, kT) &&
           ensure_kernel_smem_attr(gdn_tc_scan_8c_cross_agx_kernel<3, false, false, false, false, false, NTL>, kScan8cCrossSmemBytes<3, NTL>, kT) &&
           ensure_kernel_smem_attr(gdn_tc_scan_8c_cross_agx_kernel<2, false, false, false, false, false, NTL>, kScan8cCrossSmemBytes<2, NTL>, kT) &&
           ensure_kernel_smem_attr(gdn_tc_scan_8c_cross_agx_kernel<3, true,  true,  false, false, false, NTL>, kScan8cCrossSmemBytes<3, NTL>, kT) &&
           ensure_kernel_smem_attr(gdn_tc_scan_8c_cross_agx_kernel<2, true,  true,  false, false, false, NTL>, kScan8cCrossSmemBytes<2, NTL>, kT) &&
           ensure_kernel_smem_attr(gdn_tc_scan_8c_cross_agx_kernel<3, true,  true,  true,  false, false, NTL>, kScan8cCrossSmemBytes<3, NTL>, kT) &&
           ensure_kernel_smem_attr(gdn_tc_scan_8c_cross_agx_kernel<2, true,  true,  true,  false, false, NTL>, kScan8cCrossSmemBytes<2, NTL>, kT) &&
           ensure_kernel_smem_attr(gdn_tc_scan_8c_cross_agx_kernel<3, true,  true,  false, true,  false, NTL>, kScan8cCrossSmemBytes<3, NTL>, kT) &&
           ensure_kernel_smem_attr(gdn_tc_scan_8c_cross_agx_kernel<2, true,  true,  false, true,  false, NTL>, kScan8cCrossSmemBytes<2, NTL>, kT) &&
           ensure_kernel_smem_attr(gdn_tc_scan_8c_cross_agx_kernel<3, true,  true,  true,  true,  false, NTL>, kScan8cCrossSmemBytes<3, NTL>, kT) &&
           ensure_kernel_smem_attr(gdn_tc_scan_8c_cross_agx_kernel<2, true,  true,  true,  true,  false, NTL>, kScan8cCrossSmemBytes<2, NTL>, kT) &&
           ensure_kernel_smem_attr(gdn_tc_scan_8c_cross_agx_kernel<3, true,  true,  false, false, true,  NTL>, kScan8cCrossSmemBytes<3, NTL>, kT) &&
           ensure_kernel_smem_attr(gdn_tc_scan_8c_cross_agx_kernel<2, true,  true,  false, false, true,  NTL>, kScan8cCrossSmemBytes<2, NTL>, kT) &&
           ensure_kernel_smem_attr(gdn_tc_scan_8c_cross_agx_kernel<3, true,  true,  true,  false, true,  NTL>, kScan8cCrossSmemBytes<3, NTL>, kT) &&
           ensure_kernel_smem_attr(gdn_tc_scan_8c_cross_agx_kernel<2, true,  true,  true,  false, true,  NTL>, kScan8cCrossSmemBytes<2, NTL>, kT) &&
           ensure_kernel_smem_attr(gdn_tc_scan_8c_cross_agx_kernel<3, true,  true,  false, true,  true,  NTL>, kScan8cCrossSmemBytes<3, NTL>, kT) &&
           ensure_kernel_smem_attr(gdn_tc_scan_8c_cross_agx_kernel<2, true,  true,  false, true,  true,  NTL>, kScan8cCrossSmemBytes<2, NTL>, kT) &&
           ensure_kernel_smem_attr(gdn_tc_scan_8c_cross_agx_kernel<3, true,  true,  true,  true,  true,  NTL>, kScan8cCrossSmemBytes<3, NTL>, kT) &&
           ensure_kernel_smem_attr(gdn_tc_scan_8c_cross_agx_kernel<2, true,  true,  true,  true,  true,  NTL>, kScan8cCrossSmemBytes<2, NTL>, kT);
}

bool ensure_scan_attrs_and_sm80(int dev, int ntl, cudaStream_t cs) noexcept {
    if (dev < 0 || dev >= kMaxDevs) return false;
    if (ntl != 2 && ntl != 4 && ntl != 8) return false;
    const int ntl_idx = (ntl == 2) ? 0 : ((ntl == 4) ? 1 : 2);
    std::lock_guard<std::mutex> lk(g_gdn_cross_mu);
    if (g_scan_attrs_set[dev][ntl_idx]) return true;
    if (stream_capturing(cs)) return false;
    const strata::agx::DeviceProfile prof = strata::agx::device_profile_agx(dev);
    int maj = prof.is_initialized() ? prof.cc_major() : 0;
    int min = prof.is_initialized() ? prof.cc_minor() : 0;
    int smem = prof.is_initialized() ? prof.max_smem_optin_bytes : 0;
    if (maj <= 0 || smem <= 0) {
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    if (maj < 8 || smem <= 0) return false;
    const size_t optin_b = static_cast<size_t>(smem);
    const bool ok =
        (ntl == 2) ? configure_cross_ntl_attrs<2>(optin_b)
                   : ((ntl == 4) ? configure_cross_ntl_attrs<4>(optin_b)
                                 : configure_cross_ntl_attrs<8>(optin_b));
    (void) cudaGetLastError();
    if (!ok) return false;
    g_scan_cc[dev] = maj * 10 + min;
    g_scan_attrs_set[dev][ntl_idx] = true;
    return true;
}

bool current_device_supports_fp16_cross_sm89() noexcept {
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevs) {
        (void) cudaGetLastError();
        return false;
    }
    const strata::agx::DeviceProfile prof = strata::agx::device_profile_agx(dev);
    if (prof.is_initialized()) {
        return prof.is_cuda() && prof.cc >= 89;
    }
    int maj = 0, min = 0;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return (maj * 10 + min) >= 89;
}

template <bool Z_BF16, int NTL>
void launch_cross_fused_norm_ntl(
    float* state, const float* h, const uint16_t* ti, const float* te, const float4* sc4,
    const uint16_t* kq, const uint16_t* pi, float* y_l2_scratch, const void* z_raw,
    const float* gamma, float eps, uint16_t* y16, int64_t eff_ld16, unsigned int* arrived,
    int64_t t0, int nch, int64_t T, int np, bool out_bf16, bool base2_sigm,
    int8_t* k128_x, float* k128_sx, cudaStream_t cs) noexcept {
    constexpr unsigned kGrid = static_cast<unsigned>(kHV * NTL);
    constexpr unsigned kT    = static_cast<unsigned>(kCrossNt<NTL>);
    if (np == 2) {
        constexpr size_t kSm = kScan8cCrossSmemBytes<2, NTL>;
        if (out_bf16 && base2_sigm) {
            gdn_tc_scan_8c_cross_agx_kernel<2, true, true, true, true, Z_BF16, NTL><<<kGrid, kT, kSm, cs>>>(
                state, h, ti, te, sc4, kq, pi, y_l2_scratch, z_raw, gamma, eps, y16, eff_ld16, arrived, t0, nch, T, k128_x, k128_sx);
        } else if (out_bf16) {
            gdn_tc_scan_8c_cross_agx_kernel<2, true, true, true, false, Z_BF16, NTL><<<kGrid, kT, kSm, cs>>>(
                state, h, ti, te, sc4, kq, pi, y_l2_scratch, z_raw, gamma, eps, y16, eff_ld16, arrived, t0, nch, T, k128_x, k128_sx);
        } else if (base2_sigm) {
            gdn_tc_scan_8c_cross_agx_kernel<2, true, true, false, true, Z_BF16, NTL><<<kGrid, kT, kSm, cs>>>(
                state, h, ti, te, sc4, kq, pi, y_l2_scratch, z_raw, gamma, eps, y16, eff_ld16, arrived, t0, nch, T, k128_x, k128_sx);
        } else {
            gdn_tc_scan_8c_cross_agx_kernel<2, true, true, false, false, Z_BF16, NTL><<<kGrid, kT, kSm, cs>>>(
                state, h, ti, te, sc4, kq, pi, y_l2_scratch, z_raw, gamma, eps, y16, eff_ld16, arrived, t0, nch, T, k128_x, k128_sx);
        }
    } else {
        constexpr size_t kSm = kScan8cCrossSmemBytes<3, NTL>;
        if (out_bf16 && base2_sigm) {
            gdn_tc_scan_8c_cross_agx_kernel<3, true, true, true, true, Z_BF16, NTL><<<kGrid, kT, kSm, cs>>>(
                state, h, ti, te, sc4, kq, pi, y_l2_scratch, z_raw, gamma, eps, y16, eff_ld16, arrived, t0, nch, T, k128_x, k128_sx);
        } else if (out_bf16) {
            gdn_tc_scan_8c_cross_agx_kernel<3, true, true, true, false, Z_BF16, NTL><<<kGrid, kT, kSm, cs>>>(
                state, h, ti, te, sc4, kq, pi, y_l2_scratch, z_raw, gamma, eps, y16, eff_ld16, arrived, t0, nch, T, k128_x, k128_sx);
        } else if (base2_sigm) {
            gdn_tc_scan_8c_cross_agx_kernel<3, true, true, false, true, Z_BF16, NTL><<<kGrid, kT, kSm, cs>>>(
                state, h, ti, te, sc4, kq, pi, y_l2_scratch, z_raw, gamma, eps, y16, eff_ld16, arrived, t0, nch, T, k128_x, k128_sx);
        } else {
            gdn_tc_scan_8c_cross_agx_kernel<3, true, true, false, false, Z_BF16, NTL><<<kGrid, kT, kSm, cs>>>(
                state, h, ti, te, sc4, kq, pi, y_l2_scratch, z_raw, gamma, eps, y16, eff_ld16, arrived, t0, nch, T, k128_x, k128_sx);
        }
    }
}

template <int NTL>
void launch_cross_scan_only_ntl(
    float* state, const float* h, const uint16_t* ti, const float* te, const float4* sc4,
    const uint16_t* kq, const uint16_t* pi, float* oc_out, int64_t t0, int nch, int64_t T,
    int np, bool fp16_cross, cudaStream_t cs) noexcept {
    constexpr unsigned kGrid = static_cast<unsigned>(kHV * NTL);
    constexpr unsigned kT    = static_cast<unsigned>(kCrossNt<NTL>);
    if (np == 2) {
        constexpr size_t kSm = kScan8cCrossSmemBytes<2, NTL>;
        if (fp16_cross) {
            gdn_tc_scan_8c_cross_agx_kernel<2, true, false, false, false, false, NTL><<<kGrid, kT, kSm, cs>>>(
                state, h, ti, te, sc4, kq, pi, oc_out, nullptr, nullptr, 0.0f, nullptr, 0, nullptr, t0, nch, T, nullptr, nullptr);
        } else {
            gdn_tc_scan_8c_cross_agx_kernel<2, false, false, false, false, false, NTL><<<kGrid, kT, kSm, cs>>>(
                state, h, ti, te, sc4, kq, pi, oc_out, nullptr, nullptr, 0.0f, nullptr, 0, nullptr, t0, nch, T, nullptr, nullptr);
        }
    } else {
        constexpr size_t kSm = kScan8cCrossSmemBytes<3, NTL>;
        if (fp16_cross) {
            gdn_tc_scan_8c_cross_agx_kernel<3, true, false, false, false, false, NTL><<<kGrid, kT, kSm, cs>>>(
                state, h, ti, te, sc4, kq, pi, oc_out, nullptr, nullptr, 0.0f, nullptr, 0, nullptr, t0, nch, T, nullptr, nullptr);
        } else {
            gdn_tc_scan_8c_cross_agx_kernel<3, false, false, false, false, false, NTL><<<kGrid, kT, kSm, cs>>>(
                state, h, ti, te, sc4, kq, pi, oc_out, nullptr, nullptr, 0.0f, nullptr, 0, nullptr, t0, nch, T, nullptr, nullptr);
        }
    }
}

unsigned int* ensure_arrived_scratch(int dev, cudaStream_t cs) noexcept {
    if (dev < 0 || dev >= kMaxDevs) return nullptr;
    std::lock_guard<std::mutex> lk(g_gdn_cross_mu);
    if (g_arrived_dev[dev] != nullptr) return g_arrived_dev[dev];
    if (stream_capturing(cs)) return nullptr;
    const size_t bytes = static_cast<size_t>(kMaxNch) * kHV * sizeof(unsigned int);
    unsigned int* p = nullptr;
    if (cudaMalloc(reinterpret_cast<void**>(&p), bytes) != cudaSuccess ||
        cudaMemsetAsync(p, 0, bytes, cs) != cudaSuccess ||
        cudaStreamSynchronize(cs) != cudaSuccess) {
        if (p != nullptr) (void) cudaFree(p);
        (void) cudaGetLastError();
        return nullptr;
    }
    g_arrived_dev[dev] = p;
    return p;
}

template <bool FUSE_QK, int NP_PREP>
bool launch_prep_impl(const float* h,
                      const float* gate,
                      const float* beta,
                      uint16_t* ti,
                      float* te,
                      float4* sc,
                      uint16_t* kq,
                      uint16_t* pi,
                      int64_t t0,
                      int nch,
                      int64_t T,
                      bool base2_ex2,
                      bool fp16_cross,
                      const float* fqk_qkv,
                      const float* fqk_conv_w,
                      const float* fqk_hist,
                      float fqk_l2eps,
                      cudaStream_t cs) noexcept {
    const dim3 grid(static_cast<unsigned>(nch), kHK);
    if (base2_ex2 && fp16_cross) {
        gdn_tc_prep_cross_agx_kernel<FUSE_QK, NP_PREP, true, true><<<grid, 256, kPrepSmemBytes, cs>>>(
            h, gate, beta, ti, te, sc, kq, pi, t0, T, fqk_qkv, fqk_conv_w, fqk_hist, fqk_l2eps);
    } else if (base2_ex2) {
        gdn_tc_prep_cross_agx_kernel<FUSE_QK, NP_PREP, true, false><<<grid, 256, kPrepSmemBytes, cs>>>(
            h, gate, beta, ti, te, sc, kq, pi, t0, T, fqk_qkv, fqk_conv_w, fqk_hist, fqk_l2eps);
    } else if (fp16_cross) {
        gdn_tc_prep_cross_agx_kernel<FUSE_QK, NP_PREP, false, true><<<grid, 256, kPrepSmemBytes, cs>>>(
            h, gate, beta, ti, te, sc, kq, pi, t0, T, fqk_qkv, fqk_conv_w, fqk_hist, fqk_l2eps);
    } else {
        gdn_tc_prep_cross_agx_kernel<FUSE_QK, NP_PREP, false, false><<<grid, 256, kPrepSmemBytes, cs>>>(
            h, gate, beta, ti, te, sc, kq, pi, t0, T, fqk_qkv, fqk_conv_w, fqk_hist, fqk_l2eps);
    }
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace

bool try_gdn_gates4_base2_sfu_agx(const float* ab,
                                  const float* dt,
                                  const float* ssm_a,
                                  float* gate,
                                  float* beta,
                                  int64_t T,
                                  void* stream) noexcept {
    if (!env().gdn_tc_base2_ex2 || T <= 0) return false;
    const uintptr_t bits = reinterpret_cast<uintptr_t>(ab) | reinterpret_cast<uintptr_t>(dt) |
                           reinterpret_cast<uintptr_t>(ssm_a) | reinterpret_cast<uintptr_t>(gate) |
                           reinterpret_cast<uintptr_t>(beta);
    if ((bits & 15u) != 0u) return false;
    const bool ok = run_gdn_gates4_agx_for_test(ab, dt, ssm_a, gate, beta, T, /*use_sfu=*/true, /*pre_scale_log2=*/false, stream);
    if (ok && !stream_capturing(static_cast<cudaStream_t>(stream)) &&
        !g_logged_base2_ex2.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr, "[strata-agx] gdn_tc_base2_ex2: active (MUFU.EX2 + MUFU.LG2 + MUFU.RCP gates & prep)\n");
    }
    return ok;
}

bool try_gdn_tc_prep_agx(const float* h,
                         const float* gate,
                         const float* beta,
                         uint16_t* ti,
                         float* te,
                         void* sc,
                         uint16_t* kq,
                         uint16_t* pi,
                         int64_t t0,
                         int nch,
                         int64_t T,
                         int np,
                         const float* fqk_qkv,
                         const float* fqk_conv_w,
                         const float* fqk_hist,
                         float fqk_l2eps,
                         void* stream) noexcept {
    const bool b2 = env().gdn_tc_base2_ex2;
    const bool fc = env().gdn_tc_fp16_cross && current_device_supports_fp16_cross_sm89();
    if ((!b2 && !fc) || nch <= 0 || T <= 0) return false;

    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    float4* sc4 = reinterpret_cast<float4*>(sc);
    const bool fuse_qk = (fqk_qkv != nullptr && fqk_conv_w != nullptr && fqk_hist != nullptr);
    if (fuse_qk) {
        if (np == 1) return launch_prep_impl<true, 1>(h, gate, beta, ti, te, sc4, kq, pi, t0, nch, T, b2, fc, fqk_qkv, fqk_conv_w, fqk_hist, fqk_l2eps, cs);
        if (np == 2) return launch_prep_impl<true, 2>(h, gate, beta, ti, te, sc4, kq, pi, t0, nch, T, b2, fc, fqk_qkv, fqk_conv_w, fqk_hist, fqk_l2eps, cs);
        return launch_prep_impl<true, 3>(h, gate, beta, ti, te, sc4, kq, pi, t0, nch, T, b2, fc, fqk_qkv, fqk_conv_w, fqk_hist, fqk_l2eps, cs);
    }
    if (np == 1) return launch_prep_impl<false, 1>(h, gate, beta, ti, te, sc4, kq, pi, t0, nch, T, b2, fc, nullptr, nullptr, nullptr, 1e-6f, cs);
    if (np == 2) return launch_prep_impl<false, 2>(h, gate, beta, ti, te, sc4, kq, pi, t0, nch, T, b2, fc, nullptr, nullptr, nullptr, 1e-6f, cs);
    return launch_prep_impl<false, 3>(h, gate, beta, ti, te, sc4, kq, pi, t0, nch, T, b2, fc, nullptr, nullptr, nullptr, 1e-6f, cs);
}

bool try_gdn_tc_scan_8c_cross_agx(float* state,
                                  const float* h,
                                  const uint16_t* ti,
                                  const float* te,
                                  const void* sc,
                                  const uint16_t* kq,
                                  const uint16_t* pi,
                                  float* oc_out,
                                  int64_t t0,
                                  int nch,
                                  int64_t T,
                                  int np,
                                  void* stream,
                                  int ntl) noexcept {
    // r3 guard: FP16_CROSS is strictly cc >= 89 (hard-banned on sm_86 due to KL=1.032).
    if (!env().gdn_tc_fp16_cross || !current_device_supports_fp16_cross_sm89() ||
        np < 2 || nch <= 0 || T <= 0 || t0 < 0 || t0 >= T ||
        !strata::agx::is_valid_gdn_tc_tiles_per_head(ntl)) {
        return false;
    }
    if (state == nullptr || h == nullptr || ti == nullptr || te == nullptr ||
        sc == nullptr || kq == nullptr || pi == nullptr || oc_out == nullptr) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(oc_out) & 7u) != 0u) return false;
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || !ensure_scan_attrs_and_sm80(dev, ntl, cs)) {
        (void) cudaGetLastError();
        return false;
    }
    const float4* sc4 = reinterpret_cast<const float4*>(sc);
    if (ntl == 4) {
        launch_cross_scan_only_ntl<4>(state, h, ti, te, sc4, kq, pi, oc_out, t0, nch, T, np, true, cs);
    } else if (ntl == 2) {
        launch_cross_scan_only_ntl<2>(state, h, ti, te, sc4, kq, pi, oc_out, t0, nch, T, np, true, cs);
    } else {
        launch_cross_scan_only_ntl<8>(state, h, ti, te, sc4, kq, pi, oc_out, t0, nch, T, np, true, cs);
    }
    const bool ok = (cudaGetLastError() == cudaSuccess);
    if (ok && !stream_capturing(cs) &&
        !g_logged_fp16_cross.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr, "[strata-agx] gdn_tc_fp16_cross: active (2x-rate FP16-acc cross-terms, 2^-10 per-k16 fold, np=%d, ntl=%d)\n",
                     np, ntl);
    }
    return ok;
}

bool try_gdn_tc_scan_8c_cross_fused_norm_zbf16_agx(float* state,
                                                   const float* h,
                                                   const uint16_t* ti,
                                                   const float* te,
                                                   const void* sc,
                                                   const uint16_t* kq,
                                                   const uint16_t* pi,
                                                   float* y_l2_scratch,
                                                   const uint16_t* z_bf16,
                                                   const float* gamma,
                                                   float eps,
                                                   uint16_t* y16,
                                                   int64_t ld16,
                                                   bool out_bf16,
                                                   int64_t t0,
                                                   int nch,
                                                   int64_t T,
                                                   int np,
                                                   void* stream,
                                                   int ntl) noexcept {
    if (!env().gdn_tc_fp16_cross || !current_device_supports_fp16_cross_sm89()) return false;
    if (np < 2 || nch <= 0 || nch > kMaxNch || T <= 0 || t0 < 0 || t0 >= T ||
        !strata::agx::is_valid_gdn_tc_tiles_per_head(ntl)) return false;
    if (state == nullptr || h == nullptr || ti == nullptr || te == nullptr ||
        sc == nullptr || kq == nullptr || pi == nullptr ||
        y_l2_scratch == nullptr || z_bf16 == nullptr || gamma == nullptr || y16 == nullptr) return false;
    if ((reinterpret_cast<uintptr_t>(y_l2_scratch) & 7u) != 0u) return false;

    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || !ensure_scan_attrs_and_sm80(dev, ntl, cs)) {
        (void) cudaGetLastError();
        return false;
    }
    unsigned int* arrived = ensure_arrived_scratch(dev, cs);
    if (arrived == nullptr) return false;

    const int64_t eff_ld16 = (ld16 > 0) ? ld16 : static_cast<int64_t>(kHV) * kS;
    const float4* sc4 = reinterpret_cast<const float4*>(sc);
    const bool base2_sigm = env().gdn_tc_base2_ex2;

    int8_t* k128_x = nullptr;
    float* k128_sx = nullptr;
    if (strata::agx::prefill_env().pf_kgrp128_out_sm89 &&
        strata::agx::device_profile_agx(dev).cc >= 89 && T >= 16) {
        (void) pf_gdn_kgrp128_alloc_x_slot_agx(dev, y16, T, static_cast<int64_t>(kHV) * kS, stream, k128_x, k128_sx);
    }

    if (ntl == 4) {
        launch_cross_fused_norm_ntl<true, 4>(
            state, h, ti, te, sc4, kq, pi, y_l2_scratch, z_bf16, gamma, eps, y16, eff_ld16,
            arrived, t0, nch, T, np, out_bf16, base2_sigm, k128_x, k128_sx, cs);
    } else if (ntl == 2) {
        launch_cross_fused_norm_ntl<true, 2>(
            state, h, ti, te, sc4, kq, pi, y_l2_scratch, z_bf16, gamma, eps, y16, eff_ld16,
            arrived, t0, nch, T, np, out_bf16, base2_sigm, k128_x, k128_sx, cs);
    } else {
        launch_cross_fused_norm_ntl<true, 8>(
            state, h, ti, te, sc4, kq, pi, y_l2_scratch, z_bf16, gamma, eps, y16, eff_ld16,
            arrived, t0, nch, T, np, out_bf16, base2_sigm, k128_x, k128_sx, cs);
    }
    if (cudaGetLastError() != cudaSuccess) return false;
    if (k128_x != nullptr && (t0 + static_cast<int64_t>(nch) * kGCH) >= T) {
        pf_gdn_kgrp128_commit_x_slot_agx(dev, y16, T, static_cast<int64_t>(kHV) * kS, stream);
    }
    return true;
}

bool try_gdn_tc_scan_8c_cross_fused_norm_agx(float* state,
                                             const float* h,
                                             const uint16_t* ti,
                                             const float* te,
                                             const void* sc,
                                             const uint16_t* kq,
                                             const uint16_t* pi,
                                             float* y_l2_scratch,
                                             const float* z,
                                             const float* gamma,
                                             float eps,
                                             uint16_t* y16,
                                             int64_t ld16,
                                             bool out_bf16,
                                             int64_t t0,
                                             int nch,
                                             int64_t T,
                                             int np,
                                             void* stream,
                                             int ntl) noexcept {
    if (!env().gdn_tc_fp16_cross || !current_device_supports_fp16_cross_sm89()) return false;
    if (np < 2 || nch <= 0 || nch > kMaxNch || T <= 0 || t0 < 0 || t0 >= T ||
        !strata::agx::is_valid_gdn_tc_tiles_per_head(ntl)) return false;
    if (state == nullptr || h == nullptr || ti == nullptr || te == nullptr ||
        sc == nullptr || kq == nullptr || pi == nullptr ||
        y_l2_scratch == nullptr || z == nullptr || gamma == nullptr || y16 == nullptr) return false;
    if ((reinterpret_cast<uintptr_t>(y_l2_scratch) & 7u) != 0u) return false;

    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || !ensure_scan_attrs_and_sm80(dev, ntl, cs)) {
        (void) cudaGetLastError();
        return false;
    }
    unsigned int* arrived = ensure_arrived_scratch(dev, cs);
    if (arrived == nullptr) return false;

    const int64_t eff_ld16 = (ld16 > 0) ? ld16 : static_cast<int64_t>(kHV) * kS;
    const float4* sc4 = reinterpret_cast<const float4*>(sc);
    const bool b2 = env().gdn_tc_base2_ex2;

    int8_t* k128_x = nullptr;
    float* k128_sx = nullptr;
    if (strata::agx::prefill_env().pf_kgrp128_out_sm89 &&
        strata::agx::device_profile_agx(dev).cc >= 89 && T >= 16) {
        (void) pf_gdn_kgrp128_alloc_x_slot_agx(dev, y16, T, static_cast<int64_t>(kHV) * kS, stream, k128_x, k128_sx);
    }

    if (ntl == 4) {
        launch_cross_fused_norm_ntl<false, 4>(
            state, h, ti, te, sc4, kq, pi, y_l2_scratch, z, gamma, eps, y16, eff_ld16,
            arrived, t0, nch, T, np, out_bf16, b2, k128_x, k128_sx, cs);
    } else if (ntl == 2) {
        launch_cross_fused_norm_ntl<false, 2>(
            state, h, ti, te, sc4, kq, pi, y_l2_scratch, z, gamma, eps, y16, eff_ld16,
            arrived, t0, nch, T, np, out_bf16, b2, k128_x, k128_sx, cs);
    } else {
        launch_cross_fused_norm_ntl<false, 8>(
            state, h, ti, te, sc4, kq, pi, y_l2_scratch, z, gamma, eps, y16, eff_ld16,
            arrived, t0, nch, T, np, out_bf16, b2, k128_x, k128_sx, cs);
    }
    if (cudaGetLastError() != cudaSuccess) return false;
    if (k128_x != nullptr && (t0 + static_cast<int64_t>(nch) * kGCH) >= T) {
        pf_gdn_kgrp128_commit_x_slot_agx(dev, y16, T, static_cast<int64_t>(kHV) * kS, stream);
    }
    if (!stream_capturing(cs) &&
        !g_logged_fp16_cross.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr, "[strata-agx] gdn_tc_fp16_cross: active (fused-norm, 2x-rate FP16-acc cross-terms, np=%d, ntl=%d, bf16=%d, base2=%d)\n",
                     np, ntl, out_bf16 ? 1 : 0, b2 ? 1 : 0);
    }
    return true;
}

bool run_gdn_tc_scan_8c_fused_norm_agx_for_test(float* state,
                                                const float* h,
                                                const uint16_t* ti,
                                                const float* te,
                                                const void* sc,
                                                const uint16_t* kq,
                                                const uint16_t* pi,
                                                float* y_l2_scratch,
                                                const float* z,
                                                const float* gamma,
                                                float eps,
                                                uint16_t* y16,
                                                int64_t ld16,
                                                bool out_bf16,
                                                bool base2_sigm,
                                                int64_t t0,
                                                int nch,
                                                int64_t T,
                                                int np,
                                                void* stream) noexcept {
    if (np < 2 || nch <= 0 || nch > kMaxNch || T <= 0 || t0 < 0 || t0 >= T) return false;
    if (state == nullptr || h == nullptr || ti == nullptr || te == nullptr ||
        sc == nullptr || kq == nullptr || pi == nullptr ||
        y_l2_scratch == nullptr || z == nullptr || gamma == nullptr || y16 == nullptr) return false;
    if ((reinterpret_cast<uintptr_t>(y_l2_scratch) & 7u) != 0u) return false;

    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || !ensure_scan_attrs_and_sm80(dev, 4, cs)) {
        (void) cudaGetLastError();
        return false;
    }
    unsigned int* arrived = ensure_arrived_scratch(dev, cs);
    if (arrived == nullptr) return false;

    // Match upstream kernels.cu / gdn_tc_agx.cu: ld16 == 0 means tightly packed kHV * kS stride.
    const int64_t eff_ld16 = (ld16 > 0) ? ld16 : static_cast<int64_t>(kHV) * kS;
    const float4* sc4 = reinterpret_cast<const float4*>(sc);

    int8_t* k128_x = nullptr;
    float* k128_sx = nullptr;
    if (strata::agx::prefill_env().pf_kgrp128_out_sm89 &&
        strata::agx::device_profile_agx(dev).cc >= 89 && T >= 16) {
        (void) pf_gdn_kgrp128_alloc_x_slot_agx(dev, y16, T, static_cast<int64_t>(kHV) * kS, stream, k128_x, k128_sx);
    }

    launch_cross_fused_norm_ntl<false, 4>(
        state, h, ti, te, sc4, kq, pi, y_l2_scratch, z, gamma, eps, y16, eff_ld16,
        arrived, t0, nch, T, np, out_bf16, base2_sigm, k128_x, k128_sx, cs);
    if (cudaGetLastError() != cudaSuccess) return false;
    if (k128_x != nullptr && (t0 + static_cast<int64_t>(nch) * kGCH) >= T) {
        pf_gdn_kgrp128_commit_x_slot_agx(dev, y16, T, static_cast<int64_t>(kHV) * kS, stream);
    }
    return true;
}

bool run_gdn_gates4_agx_for_test(const float* ab,
                                 const float* dt,
                                 const float* ssm_a,
                                 float* gate,
                                 float* beta,
                                 int64_t T,
                                 bool use_sfu,
                                 bool pre_scale_log2,
                                 void* stream) noexcept {
    if (T <= 0 || ab == nullptr || dt == nullptr || ssm_a == nullptr || gate == nullptr || beta == nullptr) {
        return false;
    }
    const int64_t n4 = T * (kHV / 4);
    const unsigned blocks = static_cast<unsigned>((n4 + 255) / 256);
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const float4* ab4 = reinterpret_cast<const float4*>(ab);
    const float4* dt4 = reinterpret_cast<const float4*>(dt);
    const float4* sa4 = reinterpret_cast<const float4*>(ssm_a);
    float4* g4 = reinterpret_cast<float4*>(gate);
    float4* b4 = reinterpret_cast<float4*>(beta);
    if (use_sfu && pre_scale_log2) {
        gdn_gates4_base2_sfu_agx_kernel<true, true><<<blocks, 256, 0, cs>>>(ab4, dt4, sa4, g4, b4, T);
    } else if (use_sfu) {
        gdn_gates4_base2_sfu_agx_kernel<true, false><<<blocks, 256, 0, cs>>>(ab4, dt4, sa4, g4, b4, T);
    } else if (pre_scale_log2) {
        gdn_gates4_base2_sfu_agx_kernel<false, true><<<blocks, 256, 0, cs>>>(ab4, dt4, sa4, g4, b4, T);
    } else {
        gdn_gates4_base2_sfu_agx_kernel<false, false><<<blocks, 256, 0, cs>>>(ab4, dt4, sa4, g4, b4, T);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool run_gdn_tc_prep_agx_for_test(const float* h,
                                  const float* gate,
                                  const float* beta,
                                  uint16_t* ti,
                                  float* te,
                                  void* sc,
                                  uint16_t* kq,
                                  uint16_t* pi,
                                  int64_t t0,
                                  int nch,
                                  int64_t T,
                                  int np,
                                  bool base2_ex2,
                                  bool fp16_cross,
                                  void* stream) noexcept {
    if (nch <= 0 || T <= 0) return false;
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    float4* sc4 = reinterpret_cast<float4*>(sc);
    if (np == 1) return launch_prep_impl<false, 1>(h, gate, beta, ti, te, sc4, kq, pi, t0, nch, T, base2_ex2, fp16_cross, nullptr, nullptr, nullptr, 1e-6f, cs);
    if (np == 2) return launch_prep_impl<false, 2>(h, gate, beta, ti, te, sc4, kq, pi, t0, nch, T, base2_ex2, fp16_cross, nullptr, nullptr, nullptr, 1e-6f, cs);
    return launch_prep_impl<false, 3>(h, gate, beta, ti, te, sc4, kq, pi, t0, nch, T, base2_ex2, fp16_cross, nullptr, nullptr, nullptr, 1e-6f, cs);
}

bool run_gdn_tc_scan_8c_agx_for_test(float* state,
                                     const float* h,
                                     const uint16_t* ti,
                                     const float* te,
                                     const void* sc,
                                     const uint16_t* kq,
                                     const uint16_t* pi,
                                     float* oc_out,
                                     int64_t t0,
                                     int nch,
                                     int64_t T,
                                     int np,
                                     bool fp16_cross,
                                     void* stream) noexcept {
    if (np < 2 || nch <= 0 || T <= 0) return false;
    if ((reinterpret_cast<uintptr_t>(oc_out) & 7u) != 0u) return false;
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || !ensure_scan_attrs_and_sm80(dev, 4, cs)) {
        (void) cudaGetLastError();
        return false;
    }
    const float4* sc4 = reinterpret_cast<const float4*>(sc);
    launch_cross_scan_only_ntl<4>(state, h, ti, te, sc4, kq, pi, oc_out, t0, nch, T, np, fp16_cross, cs);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace strata::agx::cuda
