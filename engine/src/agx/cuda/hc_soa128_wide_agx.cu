// src/agx/cuda/hc_soa128_wide_agx.cu - Single-weight-read T=9..64 SoA128 wide Hyper-Connection kernels
// (`STRATA_HC_SOA128_WIDE=1`, default 0; 0-ULP FP parity vs upstream 8-token SoA128 slices).
// Compiled without `-use_fast_math` (defines `STRATA_Q81_FASTMATH_DIV=1` matching `fused_gr.cu`).
// Contains down (`STRATA_HC_SOA128_DOWN_T4_4CTA`), mid, and up (`STRATA_HC_SOA128_UP_8CTA`) kernels
// with 0 B ptxas local-memory register spills on sm_86/sm_89, using caller `xn_scratch` (CUDA-Graph safe).

#define STRATA_Q81_FASTMATH_DIV 1
#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/decode_epilogue_fused.hpp"
#include "strata/agx/env.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::agx::cuda {
namespace {

constexpr int kN       = static_cast<int>(strata::core::kCompiledGeometry.n_embd);
constexpr int kHC      = static_cast<int>(strata::core::kCompiledGeometry.hc);
constexpr int kLR      = static_cast<int>(strata::core::kCompiledGeometry.hc_lr);
constexpr int kD       = kN * kHC;
constexpr int kPR      = kLR + kHC;
constexpr int kQ8B     = 34;
constexpr int kQ8Kc    = 1024;
constexpr int kQ8Nkc   = kD / kQ8Kc;       // 8
constexpr int kQ8Cps   = kN / kQ8Kc;       // 2
constexpr int kQ8Spb   = kQ8Kc / 128;      // 8
constexpr int kNbUp    = kLR / 32;         // 8
constexpr int kThreads = 256;
constexpr int kWarps   = kThreads / 32;    // 8
constexpr int kDownRpw = 2;
constexpr int kDownRg  = kLR / (kWarps * kDownRpw);  // 16
constexpr int kMaxWideT = 64;

constexpr bool kGeomOk = (kN == 2048 && kHC == 4 && kLR == 256);

#if !defined(__HIPCC__) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800)
#define STRATA_HC_WIDE_SM80 1
#else
#define STRATA_HC_WIDE_SM80 0
#endif

// Exact match to fused_gr.cu:2362-2371 for sm_89 pre-CUDA-13.2 sum-of-squares contraction order.
#if defined(__CUDACC_VER_MAJOR__) && !defined(__HIPCC__) && \
    (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2))
#define STRATA_HC_WIDE_SSP_LOCKED 1
#else
#define STRATA_HC_WIDE_SSP_LOCKED 0
#endif

#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__) && defined(__CUDA_ARCH__) && \
    __CUDA_ARCH__ == 890 && !STRATA_HC_WIDE_SSP_LOCKED
static constexpr bool kGrSspXFirst = true;
#else
static constexpr bool kGrSspXFirst = false;
#endif

struct GrQ81Block {
    __half2 ds;
    int8_t  qs[32];
};
static_assert(sizeof(GrQ81Block) == 36, "GrQ81Block must be 36 bytes");

struct HcSoa128WideParam {
    const float*    R;
    float*          R_out;
    const float*    bo_prev;
    const float*    inj_prev;
    const float*    w_norm;
    const uint8_t*  q8_down;
    const uint8_t*  q8_up;
    const uint8_t*  q8_inject;
    const uint16_t* w_inject;
    float*          lo;
    float*          rs;
    float*          inject_out;
    float*          mixed;
    uint8_t*        q8_mixed;
    unsigned*       q8_cnt;
    float           eps;
    int             n_tok;
    uint8_t         apply;
    uint8_t         has_inj;
    uint8_t         inj_bf16;
    uint8_t         want_q8;
};

__device__ __forceinline__ float hc_sigmoidf(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ uint32_t hc_ld16(const uint8_t* p) {
    return __ldg(reinterpret_cast<const uint16_t*>(p));
}

__device__ __forceinline__ uint4 hc_ld_u4_cs(const uint4* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return __ldcs(p);
#else
    return __ldg(p);
#endif
}

__device__ __forceinline__ uint32_t hc_ld_u16_cs(const uint16_t* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return static_cast<uint32_t>(__ldcs(p));
#else
    return static_cast<uint32_t>(__ldg(p));
#endif
}

__device__ __forceinline__ float hc_q8_half(uint32_t h) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(h)));
}

__device__ __forceinline__ float4 hc_q8_four(uint32_t q, float d) {
    return make_float4(
        d * static_cast<float>(static_cast<int8_t>(q & 255u)),
        d * static_cast<float>(static_cast<int8_t>((q >> 8) & 255u)),
        d * static_cast<float>(static_cast<int8_t>((q >> 16) & 255u)),
        d * static_cast<float>(static_cast<int8_t>(q >> 24)));
}

__device__ __forceinline__ uint32_t hc_sel_u32_8(uint4 a, uint4 b, int s) {
    const uint32_t lo = (s & 2) ? ((s & 1) ? a.w : a.z) : ((s & 1) ? a.y : a.x);
    const uint32_t hi = (s & 2) ? ((s & 1) ? b.w : b.z) : ((s & 1) ? b.y : b.x);
    return (s & 4) ? hi : lo;
}

__device__ __forceinline__ uint2 hc_sel_u2_8(uint4 a, uint4 b, uint4 c, uint4 d, int s) {
    const uint2 a01 = (s & 1) ? make_uint2(a.z, a.w) : make_uint2(a.x, a.y);
    const uint2 b01 = (s & 1) ? make_uint2(b.z, b.w) : make_uint2(b.x, b.y);
    const uint2 c01 = (s & 1) ? make_uint2(c.z, c.w) : make_uint2(c.x, c.y);
    const uint2 d01 = (s & 1) ? make_uint2(d.z, d.w) : make_uint2(d.x, d.y);
    const uint2 lo  = (s & 2) ? b01 : a01;
    const uint2 hi  = (s & 2) ? d01 : c01;
    return (s & 4) ? hi : lo;
}

__device__ __forceinline__ float hc_ssp4_locked(float4 r, bool x_first) {
    if (x_first) {
        return fmaf(r.w, r.w, fmaf(r.z, r.z, fmaf(r.y, r.y, __fmul_rn(r.x, r.x))));
    }
    return fmaf(r.w, r.w, fmaf(r.z, r.z, fmaf(r.x, r.x, __fmul_rn(r.y, r.y))));
}

// Bit-exact match to s26_tsum.cuh::tsum<8>: reduces 8 per-lane floats simultaneously in
// offsets (16, 8, 4, 2, 1); token tk = (lane >> 2) & 7 ends in lanes [4*tk .. 4*tk+3].
__device__ __forceinline__ float hc_tsum8(float (&v)[8], int lane) {
    const bool h4 = (lane & 16) != 0;
    const bool h3 = (lane & 8) != 0;
    const bool h2 = (lane & 4) != 0;
    float b[4], c[2];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float send = h4 ? v[j] : v[j + 4];
        const float keep = h4 ? v[j + 4] : v[j];
        b[j] = keep + __shfl_xor_sync(0xffffffffu, send, 16);
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float send = h3 ? b[j] : b[j + 2];
        const float keep = h3 ? b[j + 2] : b[j];
        c[j] = keep + __shfl_xor_sync(0xffffffffu, send, 8);
    }
    const float send = h2 ? c[0] : c[1];
    const float keep = h2 ? c[1] : c[0];
    float d = keep + __shfl_xor_sync(0xffffffffu, send, 4);
    d += __shfl_xor_sync(0xffffffffu, d, 2);
    d += __shfl_xor_sync(0xffffffffu, d, 1);
    return d;
}

// Bit-exact match to s26_tsum.cuh::tsum<4> (and per-token butterfly of hc_tsum8): reduces 4 per-lane
// floats simultaneously in offsets (16, 8, 4, 2, 1); token tk = (lane >> 3) & 3 ends in lanes [8*tk .. 8*tk+7].
__device__ __forceinline__ float hc_tsum4(float (&v)[4], int lane) {
    const bool h4 = (lane & 16) != 0;
    const bool h3 = (lane & 8) != 0;
    float b[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float send = h4 ? v[j] : v[j + 2];
        const float keep = h4 ? v[j + 2] : v[j];
        b[j] = keep + __shfl_xor_sync(0xffffffffu, send, 16);
    }
    const float send = h3 ? b[0] : b[1];
    const float keep = h3 ? b[1] : b[0];
    float d = keep + __shfl_xor_sync(0xffffffffu, send, 8);
    d += __shfl_xor_sync(0xffffffffu, d, 4);
    d += __shfl_xor_sync(0xffffffffu, d, 2);
    d += __shfl_xor_sync(0xffffffffu, d, 1);
    return d;
}

#if STRATA_HC_WIDE_SM80
__device__ __forceinline__ void hc_mma_s8_m16n8k32(int32_t (&d)[4], uint32_t a0, uint32_t a1,
                                                   uint32_t a2, uint32_t a3,
                                                   uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

// Stage 1: Single-weight-read SoA128 wide down projection (128 down CTAs + 8 optional inject CTAs).
// `__launch_bounds__(256, 2)` + `cudaSharedmemCarveoutMaxShared` (100 KiB SMEM on sm_86/sm_89) runs
// 2 CTAs/SM (66,048 B <= 100 KiB) so all 136 CTAs fit in ONE SINGLE WAVE on both 4090 (256 slots)
// and 3090 (164 slots), eliminating the 8-CTA wave-2 inject tail.
template <bool APPLY>
__global__ void __launch_bounds__(kThreads, 2)
hc_soa128_wide_down_kernel(HcSoa128WideParam p, float* __restrict__ part, float* __restrict__ ssg) {
#if STRATA_HC_WIDE_SM80
    __shared__ __align__(16) float xs[8][kQ8Kc];   // 32 KiB static SMEM
    __shared__ float red[kWarps][8];               // 256 B

    const int t    = static_cast<int>(threadIdx.x);
    const int lane = t & 31;
    const int warp = t >> 5;
    const int rg   = static_cast<int>(blockIdx.x);
    const int kc   = static_cast<int>(blockIdx.y);
    const int c    = kc / kQ8Cps;
    const bool inj = (rg == kDownRg);
    const int nrows = inj ? ((p.has_inj && warp < kHC) ? 1 : 0) : kDownRpw;
    const int row0  = inj ? warp : (rg * kWarps + warp) * kDownRpw;
    const int sub   = lane & 7;
    const int bl    = lane >> 3;
    const int tk_o  = (lane >> 2) & 7;
    const bool lane_owner = ((lane & 3) == 0);

    // Preload w_norm slice and all weights for this (warp, kc) ONCE across all T tokens (18 + 4 regs).
    const int col = kc * kQ8Kc + 4 * t;
    const float4 g_norm = __ldg(reinterpret_cast<const float4*>(p.w_norm + col));

    uint4 w0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 w1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 w2 = make_uint4(0u, 0u, 0u, 0u);
    uint4 w3 = make_uint4(0u, 0u, 0u, 0u);
    float d0 = 0.0f;
    float d1 = 0.0f;

    if (!inj) {
        const uint8_t* soa_q_base = p.q8_down;
        const uint16_t* soa_d_base = reinterpret_cast<const uint16_t*>(p.q8_down + static_cast<size_t>(kLR) * kD);

        const uint4* q4_r0 = reinterpret_cast<const uint4*>(
            soa_q_base + static_cast<size_t>(row0) * kD + static_cast<size_t>(kc) * kQ8Kc);
        const uint16_t* d_r0 = soa_d_base + static_cast<size_t>(row0) * (kD / 32) +
                               static_cast<size_t>(kc) * (kQ8Kc / 32);
        w0 = hc_ld_u4_cs(q4_r0 + lane);
        w1 = hc_ld_u4_cs(q4_r0 + 32 + lane);
        d0 = hc_q8_half(hc_ld_u16_cs(d_r0 + lane));

        const uint4* q4_r1 = reinterpret_cast<const uint4*>(
            soa_q_base + static_cast<size_t>(row0 + 1) * kD + static_cast<size_t>(kc) * kQ8Kc);
        const uint16_t* d_r1 = soa_d_base + static_cast<size_t>(row0 + 1) * (kD / 32) +
                               static_cast<size_t>(kc) * (kQ8Kc / 32);
        w2 = hc_ld_u4_cs(q4_r1 + lane);
        w3 = hc_ld_u4_cs(q4_r1 + 32 + lane);
        d1 = hc_q8_half(hc_ld_u16_cs(d_r1 + lane));
    } else if (nrows > 0) {
        if (p.inj_bf16) {
            const uint16_t* wbase = p.w_inject + static_cast<size_t>(row0) * kD + static_cast<size_t>(kc) * kQ8Kc;
            const uint2 b0 = *reinterpret_cast<const uint2*>(wbase + 32 * (0 + bl) + 4 * sub);
            const uint2 b1 = *reinterpret_cast<const uint2*>(wbase + 32 * (4 + bl) + 4 * sub);
            const uint2 b2 = *reinterpret_cast<const uint2*>(wbase + 32 * (8 + bl) + 4 * sub);
            const uint2 b3 = *reinterpret_cast<const uint2*>(wbase + 32 * (12 + bl) + 4 * sub);
            const uint2 b4 = *reinterpret_cast<const uint2*>(wbase + 32 * (16 + bl) + 4 * sub);
            const uint2 b5 = *reinterpret_cast<const uint2*>(wbase + 32 * (20 + bl) + 4 * sub);
            const uint2 b6 = *reinterpret_cast<const uint2*>(wbase + 32 * (24 + bl) + 4 * sub);
            const uint2 b7 = *reinterpret_cast<const uint2*>(wbase + 32 * (28 + bl) + 4 * sub);
            w0 = make_uint4(b0.x, b0.y, b1.x, b1.y);
            w1 = make_uint4(b2.x, b2.y, b3.x, b3.y);
            w2 = make_uint4(b4.x, b4.y, b5.x, b5.y);
            w3 = make_uint4(b6.x, b6.y, b7.x, b7.y);
        } else {
            const uint8_t* rbase = p.q8_inject + static_cast<size_t>(row0) * (kD / 32) * kQ8B +
                                   static_cast<size_t>(kc) * (kQ8Kc / 32) * kQ8B;
            uint32_t qv[8];
            uint32_t db[8];
#pragma unroll
            for (int s = 0; s < kQ8Spb; ++s) {
                const uint8_t* blk = rbase + (4 * s + bl) * kQ8B;
                db[s] = __float_as_uint(hc_q8_half(hc_ld16(blk)));
                qv[s] = hc_ld16(blk + 2 + 4 * sub) | (hc_ld16(blk + 4 + 4 * sub) << 16);
            }
            w0 = make_uint4(qv[0], qv[1], qv[2], qv[3]);
            w1 = make_uint4(qv[4], qv[5], qv[6], qv[7]);
            w2 = make_uint4(db[0], db[1], db[2], db[3]);
            w3 = make_uint4(db[4], db[5], db[6], db[7]);
        }
    }

    const int col_in_stream = col - c * kN;

    for (int t0 = 0; t0 < p.n_tok; t0 += 8) {
        const int nt = (p.n_tok - t0 < 8) ? (p.n_tok - t0) : 8;
        const bool x_first = kGrSspXFirst && (nt <= 2);

        float ssp[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) ssp[k] = 0.0f;

        // 2-token pipelined staging into xs[0..nt-1][4*t] (0 B ptxas reg-spills, exact gr_down_q8_soa128_kernel order).
#pragma unroll
        for (int k0 = 0; k0 < 8; k0 += 2) {
            float4 rr[2];
            [[maybe_unused]] float4 bb[2];
            [[maybe_unused]] float  gwk[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int k = k0 + j;
                if (k < nt) {
                    const int tk = t0 + k;
                    rr[j] = *reinterpret_cast<const float4*>(p.R + static_cast<size_t>(tk) * kD + col);
                    if constexpr (APPLY) {
                        bb[j] = *reinterpret_cast<const float4*>(p.bo_prev + static_cast<size_t>(tk) * kN + col_in_stream);
                        gwk[j] = 2.0f * hc_sigmoidf(p.inj_prev[static_cast<size_t>(tk) * kHC + c] / static_cast<float>(kHC));
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int k = k0 + j;
                if (k < nt) {
                    float4 r = rr[j];
                    if constexpr (APPLY) {
                        const float4 b = bb[j];
                        r.x = fmaf(b.x, gwk[j], r.x);
                        r.y = fmaf(b.y, gwk[j], r.y);
                        r.z = fmaf(b.z, gwk[j], r.z);
                        r.w = fmaf(b.w, gwk[j], r.w);
                    }
                    if (rg == 0) ssp[k] = hc_ssp4_locked(r, x_first);
                    *reinterpret_cast<float4*>(&xs[k][4 * t]) =
                        make_float4(r.x * g_norm.x, r.y * g_norm.y, r.z * g_norm.z, r.w * g_norm.w);
                }
            }
            asm volatile("" : "+f"(ssp[k0]), "+f"(ssp[k0 + 1]) :: "memory");
        }

        if (rg == 0) {
            const float sv = hc_tsum8(ssp, lane);
            if (lane_owner && tk_o < nt) red[warp][tk_o] = sv;
        }
        __syncthreads();

        if (rg == 0 && t < nt) {
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) s += red[w][t];
            ssg[static_cast<size_t>(t0 + t) * kQ8Nkc + kc] = s;
        }

        if (!inj) {
            // Row 0 of this warp (`#pragma unroll 1` over s keeps <= 96 regs, 0 B stack, 2 CTAs/SM)
            {
                float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
                for (int s = 0; s < kQ8Spb; ++s) {
                    const int bidx = 4 * s + bl;
                    const float dw = __shfl_sync(0xffffffffu, d0, bidx);
                    const float4 w = hc_q8_four(hc_sel_u32_8(w0, w1, s), dw);
                    const int v = 32 * bidx + 4 * sub;
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        if (k < nt) {
                            const float4 x = *reinterpret_cast<const float4*>(&xs[k][v]);
                            acc[k] = fmaf(w.x, x.x, acc[k]);
                            acc[k] = fmaf(w.y, x.y, acc[k]);
                            acc[k] = fmaf(w.z, x.z, acc[k]);
                            acc[k] = fmaf(w.w, x.w, acc[k]);
                        }
                    }
                }
                const float rv = hc_tsum8(acc, lane);
                if (lane_owner && tk_o < nt) {
                    part[(static_cast<size_t>(t0 + tk_o) * kQ8Nkc + kc) * kPR + row0] = rv;
                }
            }
            // Row 1 of this warp
            {
                float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
                for (int s = 0; s < kQ8Spb; ++s) {
                    const int bidx = 4 * s + bl;
                    const float dw = __shfl_sync(0xffffffffu, d1, bidx);
                    const float4 w = hc_q8_four(hc_sel_u32_8(w2, w3, s), dw);
                    const int v = 32 * bidx + 4 * sub;
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        if (k < nt) {
                            const float4 x = *reinterpret_cast<const float4*>(&xs[k][v]);
                            acc[k] = fmaf(w.x, x.x, acc[k]);
                            acc[k] = fmaf(w.y, x.y, acc[k]);
                            acc[k] = fmaf(w.z, x.z, acc[k]);
                            acc[k] = fmaf(w.w, x.w, acc[k]);
                        }
                    }
                }
                const float rv = hc_tsum8(acc, lane);
                if (lane_owner && tk_o < nt) {
                    part[(static_cast<size_t>(t0 + tk_o) * kQ8Nkc + kc) * kPR + (row0 + 1)] = rv;
                }
            }
        } else if (nrows > 0) {
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            if (p.inj_bf16) {
#pragma unroll 1
                for (int s = 0; s < kQ8Spb; ++s) {
                    const int v = 32 * (4 * s + bl) + 4 * sub;
                    const uint2 bfs = hc_sel_u2_8(w0, w1, w2, w3, s);
                    const float4 w = make_float4(
                        __uint_as_float(bfs.x << 16), __uint_as_float(bfs.x & 0xffff0000u),
                        __uint_as_float(bfs.y << 16), __uint_as_float(bfs.y & 0xffff0000u));
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        if (k < nt) {
                            const float4 x = *reinterpret_cast<const float4*>(&xs[k][v]);
                            acc[k] = fmaf(w.x, x.x, acc[k]);
                            acc[k] = fmaf(w.y, x.y, acc[k]);
                            acc[k] = fmaf(w.z, x.z, acc[k]);
                            acc[k] = fmaf(w.w, x.w, acc[k]);
                        }
                    }
                }
            } else {
#pragma unroll 1
                for (int s = 0; s < kQ8Spb; ++s) {
                    const int v = 32 * (4 * s + bl) + 4 * sub;
                    const float4 w = hc_q8_four(hc_sel_u32_8(w0, w1, s),
                                                __uint_as_float(hc_sel_u32_8(w2, w3, s)));
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        if (k < nt) {
                            const float4 x = *reinterpret_cast<const float4*>(&xs[k][v]);
                            acc[k] = fmaf(w.x, x.x, acc[k]);
                            acc[k] = fmaf(w.y, x.y, acc[k]);
                            acc[k] = fmaf(w.z, x.z, acc[k]);
                            acc[k] = fmaf(w.w, x.w, acc[k]);
                        }
                    }
                }
            }
            const float rv = hc_tsum8(acc, lane);
            if (lane_owner && tk_o < nt) {
                part[(static_cast<size_t>(t0 + tk_o) * kQ8Nkc + kc) * kPR + (kLR + warp)] = rv;
            }
        }

        if (t0 + 8 < p.n_tok) __syncthreads();
    }
#else
    (void) p; (void) part; (void) ssg;
#endif
}

// Stage 1 (opt-in `STRATA_HC_SOA128_DOWN_T4_4CTA=1`, default 0): 4-token-tile 4-CTA/SM SoA128 wide down
// projection (`__launch_bounds__(256, 4)`, `xs[4][1024]` = 16 KiB SMEM -> ~69 KiB <= 100 KiB opt-in
// carveout on sm_86/sm_89, <= 64 GPRs, 0 B ptxas reg-spills, `kDownRpw=2`, inject stays on `rg == kDownRg`, and
// `tail8 = p.n_tok - (t0 & ~7)` preserves 0-ULP `x_first` parity vs 8-token chunks on sm_89).
template <bool APPLY>
__global__ void __launch_bounds__(kThreads, 4)
hc_down_q8_0_t4_4cta_kernel(HcSoa128WideParam p, float* __restrict__ part, float* __restrict__ ssg) {
#if STRATA_HC_WIDE_SM80
    __shared__ __align__(16) float xs[4][kQ8Kc];   // 16 KiB static SMEM
    __shared__ float red[kWarps][4];               // 128 B (total 16,512 B -> 4 CTAs/SM <= 100 KiB opt-in)

    const int t    = static_cast<int>(threadIdx.x);
    const int lane = t & 31;
    const int warp = t >> 5;
    const int rg   = static_cast<int>(blockIdx.x);
    const int kc   = static_cast<int>(blockIdx.y);
    const bool inj = (rg == kDownRg);
    const int nrows = inj ? ((p.has_inj && warp < kHC) ? 1 : 0) : kDownRpw;
    const int row0  = inj ? warp : (rg * kWarps + warp) * kDownRpw;
    const int sub   = lane & 7;
    const int bl    = lane >> 3;
    const int tk_o  = (lane >> 3) & 3;
    const bool lane_owner = ((lane & 7) == 0);

    // Preload w_norm slice and all weights for this (warp, kc) ONCE across all T tokens (18 + 4 regs).
    // Inject weights stay isolated in `rg == kDownRg` (never preloaded inside `rg == 0`).
    const int col = kc * kQ8Kc + 4 * t;
    const float4 g_norm = __ldg(reinterpret_cast<const float4*>(p.w_norm + col));

    uint4 w0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 w1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 w2 = make_uint4(0u, 0u, 0u, 0u);
    uint4 w3 = make_uint4(0u, 0u, 0u, 0u);
    float d0 = 0.0f;
    float d1 = 0.0f;

    if (!inj) {
        const uint8_t* soa_q_base = p.q8_down;
        const uint16_t* soa_d_base = reinterpret_cast<const uint16_t*>(p.q8_down + static_cast<size_t>(kLR) * kD);

        const uint4* q4_r0 = reinterpret_cast<const uint4*>(
            soa_q_base + static_cast<size_t>(row0) * kD + static_cast<size_t>(kc) * kQ8Kc);
        const uint16_t* d_r0 = soa_d_base + static_cast<size_t>(row0) * (kD / 32) +
                               static_cast<size_t>(kc) * (kQ8Kc / 32);
        w0 = hc_ld_u4_cs(q4_r0 + lane);
        w1 = hc_ld_u4_cs(q4_r0 + 32 + lane);
        d0 = hc_q8_half(hc_ld_u16_cs(d_r0 + lane));

        const uint4* q4_r1 = reinterpret_cast<const uint4*>(
            soa_q_base + static_cast<size_t>(row0 + 1) * kD + static_cast<size_t>(kc) * kQ8Kc);
        const uint16_t* d_r1 = soa_d_base + static_cast<size_t>(row0 + 1) * (kD / 32) +
                               static_cast<size_t>(kc) * (kQ8Kc / 32);
        w2 = hc_ld_u4_cs(q4_r1 + lane);
        w3 = hc_ld_u4_cs(q4_r1 + 32 + lane);
        d1 = hc_q8_half(hc_ld_u16_cs(d_r1 + lane));
    } else if (nrows > 0) {
        if (p.inj_bf16) {
            const uint16_t* wbase = p.w_inject + static_cast<size_t>(row0) * kD + static_cast<size_t>(kc) * kQ8Kc;
            const uint2 b0 = *reinterpret_cast<const uint2*>(wbase + 32 * (0 + bl) + 4 * sub);
            const uint2 b1 = *reinterpret_cast<const uint2*>(wbase + 32 * (4 + bl) + 4 * sub);
            const uint2 b2 = *reinterpret_cast<const uint2*>(wbase + 32 * (8 + bl) + 4 * sub);
            const uint2 b3 = *reinterpret_cast<const uint2*>(wbase + 32 * (12 + bl) + 4 * sub);
            const uint2 b4 = *reinterpret_cast<const uint2*>(wbase + 32 * (16 + bl) + 4 * sub);
            const uint2 b5 = *reinterpret_cast<const uint2*>(wbase + 32 * (20 + bl) + 4 * sub);
            const uint2 b6 = *reinterpret_cast<const uint2*>(wbase + 32 * (24 + bl) + 4 * sub);
            const uint2 b7 = *reinterpret_cast<const uint2*>(wbase + 32 * (28 + bl) + 4 * sub);
            w0 = make_uint4(b0.x, b0.y, b1.x, b1.y);
            w1 = make_uint4(b2.x, b2.y, b3.x, b3.y);
            w2 = make_uint4(b4.x, b4.y, b5.x, b5.y);
            w3 = make_uint4(b6.x, b6.y, b7.x, b7.y);
        } else {
            const uint8_t* rbase = p.q8_inject + static_cast<size_t>(row0) * (kD / 32) * kQ8B +
                                   static_cast<size_t>(kc) * (kQ8Kc / 32) * kQ8B;
            uint32_t qv[8];
            uint32_t db[8];
#pragma unroll
            for (int s = 0; s < kQ8Spb; ++s) {
                const uint8_t* blk = rbase + (4 * s + bl) * kQ8B;
                db[s] = __float_as_uint(hc_q8_half(hc_ld16(blk)));
                qv[s] = hc_ld16(blk + 2 + 4 * sub) | (hc_ld16(blk + 4 + 4 * sub) << 16);
            }
            w0 = make_uint4(qv[0], qv[1], qv[2], qv[3]);
            w1 = make_uint4(qv[4], qv[5], qv[6], qv[7]);
            w2 = make_uint4(db[0], db[1], db[2], db[3]);
            w3 = make_uint4(db[4], db[5], db[6], db[7]);
        }
    }

    for (int t0 = 0; t0 < p.n_tok; t0 += 4) {
        const int nt    = (p.n_tok - t0 < 4) ? (p.n_tok - t0) : 4;
        const int tail8 = p.n_tok - (t0 & ~7);
        const bool x_first = kGrSspXFirst && (tail8 <= 2);

        float ssp[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        if constexpr (APPLY) {
            // Compute stream index / offset locally (not live across weight preload) and evaluate
            // gwk before loading r/b so APPLY=true stays <= 64 GPRs with 0 B stack on sm_86 & sm_89.
            const unsigned cu = static_cast<unsigned>(blockIdx.y) / static_cast<unsigned>(kQ8Cps);
            const int col_in_stream = col - static_cast<int>(cu) * kN;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (k < nt) {
                    const int tk = t0 + k;
                    const float gwk = 2.0f * hc_sigmoidf(p.inj_prev[static_cast<size_t>(tk) * kHC + cu] / static_cast<float>(kHC));
                    float4 r = *reinterpret_cast<const float4*>(p.R + static_cast<size_t>(tk) * kD + col);
                    const float4 b = *reinterpret_cast<const float4*>(p.bo_prev + static_cast<size_t>(tk) * kN + col_in_stream);
                    r.x = fmaf(b.x, gwk, r.x);
                    r.y = fmaf(b.y, gwk, r.y);
                    r.z = fmaf(b.z, gwk, r.z);
                    r.w = fmaf(b.w, gwk, r.w);
                    if (rg == 0) ssp[k] = hc_ssp4_locked(r, x_first);
                    *reinterpret_cast<float4*>(&xs[k][4 * t]) =
                        make_float4(r.x * g_norm.x, r.y * g_norm.y, r.z * g_norm.z, r.w * g_norm.w);
                }
                asm volatile("" : "+f"(ssp[k]) :: "memory");
            }
        } else {
            // 2-token pipelined staging on APPLY=false (0 B ptxas reg-spills, <= 64 GPRs at 4 CTAs/SM).
#pragma unroll
            for (int k0 = 0; k0 < 4; k0 += 2) {
                float4 rr[2];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int k = k0 + j;
                    if (k < nt) {
                        const int tk = t0 + k;
                        rr[j] = *reinterpret_cast<const float4*>(p.R + static_cast<size_t>(tk) * kD + col);
                    }
                }
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int k = k0 + j;
                    if (k < nt) {
                        const float4 r = rr[j];
                        if (rg == 0) ssp[k] = hc_ssp4_locked(r, x_first);
                        *reinterpret_cast<float4*>(&xs[k][4 * t]) =
                            make_float4(r.x * g_norm.x, r.y * g_norm.y, r.z * g_norm.z, r.w * g_norm.w);
                    }
                }
                asm volatile("" : "+f"(ssp[k0]), "+f"(ssp[k0 + 1]) :: "memory");
            }
        }

        if (rg == 0) {
            const float sv = hc_tsum4(ssp, lane);
            if (lane_owner && tk_o < nt) red[warp][tk_o] = sv;
        }
        __syncthreads();

        if (rg == 0 && t < nt) {
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) s += red[w][t];
            ssg[static_cast<size_t>(t0 + t) * kQ8Nkc + kc] = s;
        }

        if (!inj) {
            // Row 0 of this warp (`#pragma unroll 1` over s keeps <= 64 GPRs, 0 B stack, 4 CTAs/SM).
            {
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
                for (int s = 0; s < kQ8Spb; ++s) {
                    const int bidx = 4 * s + bl;
                    const float dw = __shfl_sync(0xffffffffu, d0, bidx);
                    const float4 w = hc_q8_four(hc_sel_u32_8(w0, w1, s), dw);
                    const int v = 32 * bidx + 4 * sub;
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        if (k < nt) {
                            const float4 x = *reinterpret_cast<const float4*>(&xs[k][v]);
                            acc[k] = fmaf(w.x, x.x, acc[k]);
                            acc[k] = fmaf(w.y, x.y, acc[k]);
                            acc[k] = fmaf(w.z, x.z, acc[k]);
                            acc[k] = fmaf(w.w, x.w, acc[k]);
                        }
                    }
                }
                const float rv = hc_tsum4(acc, lane);
                if (lane_owner && tk_o < nt) {
                    part[(static_cast<size_t>(t0 + tk_o) * kQ8Nkc + kc) * kPR + row0] = rv;
                }
            }
            // Row 1 of this warp
            {
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
                for (int s = 0; s < kQ8Spb; ++s) {
                    const int bidx = 4 * s + bl;
                    const float dw = __shfl_sync(0xffffffffu, d1, bidx);
                    const float4 w = hc_q8_four(hc_sel_u32_8(w2, w3, s), dw);
                    const int v = 32 * bidx + 4 * sub;
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        if (k < nt) {
                            const float4 x = *reinterpret_cast<const float4*>(&xs[k][v]);
                            acc[k] = fmaf(w.x, x.x, acc[k]);
                            acc[k] = fmaf(w.y, x.y, acc[k]);
                            acc[k] = fmaf(w.z, x.z, acc[k]);
                            acc[k] = fmaf(w.w, x.w, acc[k]);
                        }
                    }
                }
                const float rv = hc_tsum4(acc, lane);
                if (lane_owner && tk_o < nt) {
                    part[(static_cast<size_t>(t0 + tk_o) * kQ8Nkc + kc) * kPR + (row0 + 1)] = rv;
                }
            }
        } else if (nrows > 0) {
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (p.inj_bf16) {
#pragma unroll 1
                for (int s = 0; s < kQ8Spb; ++s) {
                    const int v = 32 * (4 * s + bl) + 4 * sub;
                    const uint2 bfs = hc_sel_u2_8(w0, w1, w2, w3, s);
                    const float4 w = make_float4(
                        __uint_as_float(bfs.x << 16), __uint_as_float(bfs.x & 0xffff0000u),
                        __uint_as_float(bfs.y << 16), __uint_as_float(bfs.y & 0xffff0000u));
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        if (k < nt) {
                            const float4 x = *reinterpret_cast<const float4*>(&xs[k][v]);
                            acc[k] = fmaf(w.x, x.x, acc[k]);
                            acc[k] = fmaf(w.y, x.y, acc[k]);
                            acc[k] = fmaf(w.z, x.z, acc[k]);
                            acc[k] = fmaf(w.w, x.w, acc[k]);
                        }
                    }
                }
            } else {
#pragma unroll 1
                for (int s = 0; s < kQ8Spb; ++s) {
                    const int v = 32 * (4 * s + bl) + 4 * sub;
                    const float4 w = hc_q8_four(hc_sel_u32_8(w0, w1, s),
                                                __uint_as_float(hc_sel_u32_8(w2, w3, s)));
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        if (k < nt) {
                            const float4 x = *reinterpret_cast<const float4*>(&xs[k][v]);
                            acc[k] = fmaf(w.x, x.x, acc[k]);
                            acc[k] = fmaf(w.y, x.y, acc[k]);
                            acc[k] = fmaf(w.z, x.z, acc[k]);
                            acc[k] = fmaf(w.w, x.w, acc[k]);
                        }
                    }
                }
            }
            const float rv = hc_tsum4(acc, lane);
            if (lane_owner && tk_o < nt) {
                part[(static_cast<size_t>(t0 + tk_o) * kQ8Nkc + kc) * kPR + (kLR + warp)] = rv;
            }
        }

        if (t0 + 4 < p.n_tok) __syncthreads();
    }
#else
    (void) p; (void) part; (void) ssg;
#endif
}

// Stage 2: Mid reduction + SiLU + int8 quantization (`n_tok` CTAs, bit-identical to gr_mid_q8_tc_q4_fast_kernel).
__global__ void __launch_bounds__(kThreads, 2)
hc_soa128_wide_mid_kernel(HcSoa128WideParam p, const float* __restrict__ part,
                          const float* __restrict__ ssg, float* __restrict__ mid_rs,
                          float* __restrict__ mid_lod, int8_t* __restrict__ mid_loq) {
#if STRATA_HC_WIDE_SM80
    __shared__ float rsS[kHC];
    const int t    = static_cast<int>(threadIdx.x);
    const int lane = t & 31;
    const int warp = t >> 5;
    const int k    = static_cast<int>(blockIdx.x);

    if (t < kHC) {
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < kQ8Cps; ++j) ss += ssg[static_cast<size_t>(k) * kQ8Nkc + t * kQ8Cps + j];
        const float r = rsqrtf(fmaf(ss, 1.0f / static_cast<float>(kN), p.eps));
        rsS[t] = r;
        p.rs[static_cast<size_t>(k) * kHC + t] = r;
        if (mid_rs != p.rs) {
            mid_rs[static_cast<size_t>(k) * kHC + t] = r;
        }
    }
    __syncthreads();

    if (warp < kNbUp) {
        const int b = warp;
        const int r = b * 32 + lane;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < kHC; ++c) {
            float ps = 0.0f;
#pragma unroll
            for (int j = 0; j < kQ8Cps; ++j) {
                ps += part[(static_cast<size_t>(k) * kQ8Nkc + c * kQ8Cps + j) * kPR + r];
            }
            sum = fmaf(rsS[c], ps, sum);
        }
        const float x = sum / static_cast<float>(kHC);
        const float xv = x / (1.0f + __expf(-x));
        if (p.lo != nullptr) {
            p.lo[static_cast<size_t>(k) * kLR + r] = xv;
        }
        float amax = fabsf(xv);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float dx = amax * (1.0f / 127.0f);
        const float inv = dx > 0.0f ? (1.0f / dx) : 0.0f;
        int qv = dx > 0.0f ? __float2int_rn(xv * inv) : 0;
        qv = max(-127, min(127, qv));
        mid_loq[static_cast<size_t>(k) * kLR + r] = static_cast<int8_t>(qv);
        if (lane == 0) mid_lod[static_cast<size_t>(k) * kNbUp + b] = dx;
    }

    if (p.has_inj && t < kHC) {
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < kHC; ++c) {
            float ps = 0.0f;
#pragma unroll
            for (int j = 0; j < kQ8Cps; ++j) {
                ps += part[(static_cast<size_t>(k) * kQ8Nkc + c * kQ8Cps + j) * kPR + kLR + t];
            }
            sum = fmaf(rsS[c], ps, sum);
        }
        p.inject_out[static_cast<size_t>(k) * kHC + t] = sum;
    }
#else
    (void) p; (void) part; (void) ssg; (void) mid_rs; (void) mid_lod; (void) mid_loq;
#endif
}

// Shared device body for Stage 3 SoA128 wide up projection (128 threads = 4 warps, 512 CTAs, 0 B ptxas reg-spills).
// Scalar `ep_dd=0..3` epilogue already coalesces into 16B sectors without per-thread float4 register bloat,
// keeping live GPRs <= 64 for both 4-CTA/SM and 8-CTA/SM launch bounds.
template <bool APPLY, bool WANT_Q8>
__device__ __forceinline__ void hc_up_q8_0_body(HcSoa128WideParam p, const float* __restrict__ mid_rs,
                                                const float* __restrict__ mid_lod,
                                                const int8_t* __restrict__ mid_loq,
                                                float (&p_acc)[4][kHC][8][4], int& last) {
#if STRATA_HC_WIDE_SM80
    const int t    = static_cast<int>(threadIdx.x);
    const int lane = t & 31;
    const int warp = t >> 5;
    const int d0   = static_cast<int>(blockIdx.x) * 4;
    const int kh   = warp;
    const int b0   = kh * 2;
    const int b1   = b0 + 1;
    const int g    = lane >> 2;
    const int tig  = lane & 3;
    const int lt0  = 2 * tig;
    const int lt1  = lt0 + 1;

    // 1. Load q8_up SoA128 weights, scales, and epilogue w_norm ONCE across all T tokens (13 regs).
    const size_t widx = (static_cast<size_t>(blockIdx.x) * 4 + warp) * 32 + lane;
    const uint4* qptr = reinterpret_cast<const uint4*>(p.q8_up) + widx * 2;
    const uint16_t* dptr = reinterpret_cast<const uint16_t*>(p.q8_up + static_cast<size_t>(kHC) * kN * kLR) +
                           (static_cast<size_t>(blockIdx.x) * 4 + warp) * 32;
    const uint4 frag_b0 = hc_ld_u4_cs(qptr);
    const uint4 frag_b1 = hc_ld_u4_cs(qptr + 1);
    const float my_d    = hc_q8_half(hc_ld_u16_cs(dptr + lane));

    const float dw0_b0 = __shfl_sync(0xffffffffu, my_d, g);
    const float dw1_b0 = __shfl_sync(0xffffffffu, my_d, 8 + g);
    const float dw0_b1 = __shfl_sync(0xffffffffu, my_d, 16 + g);
    const float dw1_b1 = __shfl_sync(0xffffffffu, my_d, 24 + g);

    const int ep_sc    = (t >> 2) & 3;
    const int ep_dd    = t & 3;
    const int ep_r_idx = ep_sc * kN + d0 + ep_dd;
    const float wn_ep  = __ldg(p.w_norm + ep_r_idx);
    const int s0       = g >> 2;
    const int s1       = 2 + s0;
    const int dd_m     = g & 3;
    const unsigned hm  = (lane < 16) ? 0x0000ffffu : 0xffff0000u;

    // 2. Stream tokens in 8-token chunks keeping weights pinned in registers (0-ULP vs gr_up_q8_soa4_kernel).
    for (int t0 = 0; t0 < p.n_tok; t0 += 8) {
        const int nt = (p.n_tok - t0 < 8) ? (p.n_tok - t0) : 8;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        {
            const uint32_t bv0 = (g < nt)
                ? *reinterpret_cast<const uint32_t*>(mid_loq + static_cast<size_t>(t0 + g) * kLR + b0 * 32 + tig * 4)
                : 0u;
            const uint32_t bv1 = (g < nt)
                ? *reinterpret_cast<const uint32_t*>(mid_loq + static_cast<size_t>(t0 + g) * kLR + b0 * 32 + 16 + tig * 4)
                : 0u;
            int32_t d[4] = {0, 0, 0, 0};
            hc_mma_s8_m16n8k32(d, frag_b0.x, frag_b0.y, frag_b0.z, frag_b0.w, bv0, bv1);
            if (lt0 < nt) {
                const float dx0 = mid_lod[static_cast<size_t>(t0 + lt0) * kNbUp + b0];
                acc[0] = fmaf(dw0_b0 * dx0, static_cast<float>(d[0]), acc[0]);
                acc[2] = fmaf(dw1_b0 * dx0, static_cast<float>(d[2]), acc[2]);
            }
            if (lt1 < nt) {
                const float dx1 = mid_lod[static_cast<size_t>(t0 + lt1) * kNbUp + b0];
                acc[1] = fmaf(dw0_b0 * dx1, static_cast<float>(d[1]), acc[1]);
                acc[3] = fmaf(dw1_b0 * dx1, static_cast<float>(d[3]), acc[3]);
            }
        }
        {
            const uint32_t bv0 = (g < nt)
                ? *reinterpret_cast<const uint32_t*>(mid_loq + static_cast<size_t>(t0 + g) * kLR + b1 * 32 + tig * 4)
                : 0u;
            const uint32_t bv1 = (g < nt)
                ? *reinterpret_cast<const uint32_t*>(mid_loq + static_cast<size_t>(t0 + g) * kLR + b1 * 32 + 16 + tig * 4)
                : 0u;
            int32_t d[4] = {0, 0, 0, 0};
            hc_mma_s8_m16n8k32(d, frag_b1.x, frag_b1.y, frag_b1.z, frag_b1.w, bv0, bv1);
            if (lt0 < nt) {
                const float dx0 = mid_lod[static_cast<size_t>(t0 + lt0) * kNbUp + b1];
                acc[0] = fmaf(dw0_b1 * dx0, static_cast<float>(d[0]), acc[0]);
                acc[2] = fmaf(dw1_b1 * dx0, static_cast<float>(d[2]), acc[2]);
            }
            if (lt1 < nt) {
                const float dx1 = mid_lod[static_cast<size_t>(t0 + lt1) * kNbUp + b1];
                acc[1] = fmaf(dw0_b1 * dx1, static_cast<float>(d[1]), acc[1]);
                acc[3] = fmaf(dw1_b1 * dx1, static_cast<float>(d[3]), acc[3]);
            }
        }

        if (lt0 < nt) {
            p_acc[kh][s0][lt0][dd_m] = acc[0];
            p_acc[kh][s1][lt0][dd_m] = acc[2];
        }
        if (lt1 < nt) {
            p_acc[kh][s0][lt1][dd_m] = acc[1];
            p_acc[kh][s1][lt1][dd_m] = acc[3];
        }
        __syncthreads();

        const int tk_loc = t >> 4;
        if (tk_loc < nt) {
            const int tk = t0 + tk_loc;
            const float dot = (p_acc[0][ep_sc][tk_loc][ep_dd] + p_acc[1][ep_sc][tk_loc][ep_dd]) +
                              (p_acc[2][ep_sc][tk_loc][ep_dd] + p_acc[3][ep_sc][tk_loc][ep_dd]);
            float rv = p.R[static_cast<size_t>(tk) * kD + ep_r_idx];
            if constexpr (APPLY) {
                const float gw = 2.0f * hc_sigmoidf(p.inj_prev[static_cast<size_t>(tk) * kHC + ep_sc] / static_cast<float>(kHC));
                rv = fmaf(p.bo_prev[static_cast<size_t>(tk) * kN + d0 + ep_dd], gw, rv);
                p.R_out[static_cast<size_t>(tk) * kD + ep_r_idx] = rv;
            }
            const float rs = mid_rs[static_cast<size_t>(tk) * kHC + ep_sc];
            const float g0 = (rv * wn_ep * rs) * hc_sigmoidf(dot);
            const float g1 = __shfl_down_sync(hm, g0, 4, 16);
            const float g2 = __shfl_down_sync(hm, g0, 8, 16);
            const float g3 = __shfl_down_sync(hm, g0, 12, 16);
            if (ep_sc == 0) {
                float sum = 0.0f;
                sum += g0;
                sum += g1;
                sum += g2;
                sum += g3;
                p.mixed[static_cast<size_t>(tk) * kN + d0 + ep_dd] = sum / static_cast<float>(kHC);
            }
        }
        if (t0 + 8 < p.n_tok) __syncthreads();
    }

    // 3. Single-pass 8-CTA Q8_1 quantization tail covering all n_tok rows (0-ULP vs gr_q8_tail_n_4w<8>).
    if constexpr (WANT_Q8) {
        __threadfence();
        __syncthreads();
        if (t == 0) {
            unsigned* cnt = p.q8_cnt + (d0 / 32);
            last = (atomicAdd(cnt, 1u) == 7u) ? 1 : 0;
            if (last) atomicExch(cnt, 0u);
        }
        __syncthreads();
        if (!last) return;
        __threadfence();

        const int c0 = (d0 / 32) * 32;
        constexpr size_t kBlocksPerRow = static_cast<size_t>(kN / 32);
        for (int tk = warp; tk < p.n_tok; tk += 4) {
            const float xi = *reinterpret_cast<const volatile float*>(
                p.mixed + static_cast<size_t>(tk) * kN + c0 + lane);
            float amax = fabsf(xi), sum = xi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            const float d = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
            const int8_t q = strata::kernels::q8_1_quant(xi, d, amax);
            GrQ81Block* y = reinterpret_cast<GrQ81Block*>(p.q8_mixed) +
                            static_cast<size_t>(tk) * kBlocksPerRow + (c0 / 32);
            y->qs[lane] = q;
            if (lane == 0) y->ds = strata::kernels::q8_1_ds(d, sum);
        }
    }
#else
    (void) p; (void) mid_rs; (void) mid_lod; (void) mid_loq; (void) p_acc; (void) last;
#endif
}

// Stage 3 (default): Single-weight-read SoA128 wide up projection (`__launch_bounds__(128, 4)`, 512 CTAs).
template <bool APPLY, bool WANT_Q8>
__global__ void __launch_bounds__(128, 4)
hc_soa128_wide_up_kernel(HcSoa128WideParam p, const float* __restrict__ mid_rs,
                         const float* __restrict__ mid_lod, const int8_t* __restrict__ mid_loq) {
#if STRATA_HC_WIDE_SM80
    __shared__ float p_acc[4][kHC][8][4];   // 2,048 B
    __shared__ int last;
    hc_up_q8_0_body<APPLY, WANT_Q8>(p, mid_rs, mid_lod, mid_loq, p_acc, last);
#else
    (void) p; (void) mid_rs; (void) mid_lod; (void) mid_loq;
#endif
}

// Stage 3 (opt-in `STRATA_HC_SOA128_UP_8CTA=1`, default 0): 8-CTA/SM up projection (`__launch_bounds__(128, 8)`,
// <= 64 GPRs, 24 KiB SMEM/SM -> 656 CTA slots on 82-SM sm_86 collapsing 512 CTAs from 1.56 waves to 1.0 wave).
template <bool APPLY, bool WANT_Q8>
__global__ void __launch_bounds__(128, 8)
hc_up_q8_0_8cta_kernel(HcSoa128WideParam p, const float* __restrict__ mid_rs,
                       const float* __restrict__ mid_lod, const int8_t* __restrict__ mid_loq) {
#if STRATA_HC_WIDE_SM80
    __shared__ float p_acc[4][kHC][8][4];   // 2,048 B
    __shared__ int last;
    hc_up_q8_0_body<APPLY, WANT_Q8>(p, mid_rs, mid_lod, mid_loq, p_acc, last);
#else
    (void) p; (void) mid_rs; (void) mid_lod; (void) mid_loq;
#endif
}

bool hc_parse_bool_env(const char* name) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return false;
    if ((v[0] == '0' && v[1] == '\0') || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') {
        return false;
    }
    return true;
}

bool hc_soa128_up_8cta_enabled() noexcept {
    static std::atomic<int> s_cached{-1};
    int cur = s_cached.load(std::memory_order_acquire);
    if (cur < 0) {
        cur = hc_parse_bool_env("STRATA_HC_SOA128_UP_8CTA") ? 1 : 0;
        s_cached.store(cur, std::memory_order_release);
    }
    return cur != 0;
}

bool hc_soa128_down_t4_4cta_enabled() noexcept {
    static std::atomic<int> s_cached{-1};
    int cur = s_cached.load(std::memory_order_acquire);
    if (cur < 0) {
        cur = hc_parse_bool_env("STRATA_HC_SOA128_DOWN_T4_4CTA") ? 1 : 0;
        s_cached.store(cur, std::memory_order_release);
    }
    return cur != 0;
}

bool hc_soa128_wide_device_ok() noexcept {
    if constexpr (!kGeomOk) return false;
    static std::atomic<int> s_ok[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    int cur = s_ok[dev].load(std::memory_order_acquire);
    if (cur == 0) {
        cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
        int major = 0;
        cudaFuncAttributes fa{};
        const bool good = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                          major >= 8 &&
                          cudaFuncGetAttributes(&fa, hc_soa128_wide_up_kernel<true, true>) == cudaSuccess &&
                          fa.ptxVersion >= 80 && fa.binaryVersion >= 80;
        if (good) {
            // Enable 100 KiB SMEM carveout on sm_86/sm_89 so 2 CTAs/SM (66,048 B) of t8 down and
            // 4 CTAs/SM (~69 KiB) of t4 down fit -> 1-wave 136-CTA down on both sm_86 and sm_89.
            (void) cudaFuncSetAttribute(hc_soa128_wide_down_kernel<false>,
                                        cudaFuncAttributePreferredSharedMemoryCarveout,
                                        cudaSharedmemCarveoutMaxShared);
            (void) cudaFuncSetAttribute(hc_soa128_wide_down_kernel<true>,
                                        cudaFuncAttributePreferredSharedMemoryCarveout,
                                        cudaSharedmemCarveoutMaxShared);
            (void) cudaFuncSetAttribute(hc_down_q8_0_t4_4cta_kernel<false>,
                                        cudaFuncAttributePreferredSharedMemoryCarveout,
                                        cudaSharedmemCarveoutMaxShared);
            (void) cudaFuncSetAttribute(hc_down_q8_0_t4_4cta_kernel<true>,
                                        cudaFuncAttributePreferredSharedMemoryCarveout,
                                        cudaSharedmemCarveoutMaxShared);
            (void) cudaGetLastError();
        } else {
            (void) cudaGetLastError();
        }
        if (swapped) (void) cudaThreadExchangeStreamCaptureMode(&prev_mode);
        cur = good ? 1 : -1;
        s_ok[dev].store(cur, std::memory_order_release);
    }
    return cur > 0;
}

bool launch_hc_soa128_wide_pipeline(const HcSoa128WideParam& p, float* part, float* ssg,
                                    float* mid_rs, float* mid_lod, int8_t* mid_loq,
                                    cudaStream_t st) noexcept {
    const unsigned down_gx = static_cast<unsigned>(kDownRg + (p.has_inj ? 1 : 0));
    const bool down_t4_4cta = hc_soa128_down_t4_4cta_enabled() && (p.n_tok <= 4);
    const bool up_8cta      = hc_soa128_up_8cta_enabled();

    if (down_t4_4cta) {
        static std::atomic<bool> s_logged_down_t4{false};
        if (!s_logged_down_t4.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr, "[strata-agx] hc_down_q8_0_t4_4cta: active (n_tok=%d, apply=%u, has_inj=%u)\n",
                         p.n_tok, static_cast<unsigned>(p.apply), static_cast<unsigned>(p.has_inj));
        }
        if (p.apply) {
            hc_down_q8_0_t4_4cta_kernel<true><<<dim3(down_gx, static_cast<unsigned>(kQ8Nkc)), kThreads, 0, st>>>(p, part, ssg);
        } else {
            hc_down_q8_0_t4_4cta_kernel<false><<<dim3(down_gx, static_cast<unsigned>(kQ8Nkc)), kThreads, 0, st>>>(p, part, ssg);
        }
    } else {
        if (p.apply) {
            hc_soa128_wide_down_kernel<true><<<dim3(down_gx, static_cast<unsigned>(kQ8Nkc)), kThreads, 0, st>>>(p, part, ssg);
        } else {
            hc_soa128_wide_down_kernel<false><<<dim3(down_gx, static_cast<unsigned>(kQ8Nkc)), kThreads, 0, st>>>(p, part, ssg);
        }
    }

    hc_soa128_wide_mid_kernel<<<static_cast<unsigned>(p.n_tok), kThreads, 0, st>>>(p, part, ssg, mid_rs, mid_lod, mid_loq);

    if (up_8cta) {
        static std::atomic<bool> s_logged_up_8cta{false};
        if (!s_logged_up_8cta.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr, "[strata-agx] hc_up_q8_0_8cta: active (n_tok=%d, apply=%u, q8=%u)\n",
                         p.n_tok, static_cast<unsigned>(p.apply), static_cast<unsigned>(p.want_q8));
        }
        if (p.apply) {
            if (p.want_q8) {
                hc_up_q8_0_8cta_kernel<true, true><<<static_cast<unsigned>(kN / 4), 128, 0, st>>>(p, mid_rs, mid_lod, mid_loq);
            } else {
                hc_up_q8_0_8cta_kernel<true, false><<<static_cast<unsigned>(kN / 4), 128, 0, st>>>(p, mid_rs, mid_lod, mid_loq);
            }
        } else {
            if (p.want_q8) {
                hc_up_q8_0_8cta_kernel<false, true><<<static_cast<unsigned>(kN / 4), 128, 0, st>>>(p, mid_rs, mid_lod, mid_loq);
            } else {
                hc_up_q8_0_8cta_kernel<false, false><<<static_cast<unsigned>(kN / 4), 128, 0, st>>>(p, mid_rs, mid_lod, mid_loq);
            }
        }
    } else {
        if (p.apply) {
            if (p.want_q8) {
                hc_soa128_wide_up_kernel<true, true><<<static_cast<unsigned>(kN / 4), 128, 0, st>>>(p, mid_rs, mid_lod, mid_loq);
            } else {
                hc_soa128_wide_up_kernel<true, false><<<static_cast<unsigned>(kN / 4), 128, 0, st>>>(p, mid_rs, mid_lod, mid_loq);
            }
        } else {
            if (p.want_q8) {
                hc_soa128_wide_up_kernel<false, true><<<static_cast<unsigned>(kN / 4), 128, 0, st>>>(p, mid_rs, mid_lod, mid_loq);
            } else {
                hc_soa128_wide_up_kernel<false, false><<<static_cast<unsigned>(kN / 4), 128, 0, st>>>(p, mid_rs, mid_lod, mid_loq);
            }
        }
    }
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace

bool hc_soa128_wide_enabled_agx() noexcept {
    if constexpr (!kGeomOk) return false;
    return env().hc_soa128_wide;
}

bool hc_soa128_wide_direct_agx(const strata::kernels::FusedGrArgs* a, int n_tok, float* xn_scratch,
                               void* stream, bool* used_q8) noexcept {
    if constexpr (!kGeomOk) return false;
    if (a == nullptr || xn_scratch == nullptr || n_tok < 1 || n_tok > kMaxWideT) return false;
    if ((reinterpret_cast<uintptr_t>(xn_scratch) & 15u) != 0) return false;
    if (!hc_soa128_wide_device_ok()) return false;

    const auto& a0 = a[0];
    if (a0.R == nullptr || a0.w_norm == nullptr || a0.q8_down == nullptr || a0.q8_up == nullptr ||
        a0.lo == nullptr || a0.rs == nullptr || a0.mixed == nullptr) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(a0.q8_down) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(a0.q8_up) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(a0.R) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(a0.w_norm) & 15u) != 0) {
        return false;
    }

    const bool apply   = a0.apply;
    const bool has_inj = (a0.q8_inject != nullptr || a0.w_inject != nullptr);
    const bool inj_bf16 = has_inj && (a0.q8_inject == nullptr);
    if (apply && (a0.R_out == nullptr || a0.bo_prev == nullptr || a0.inj_prev == nullptr ||
                  (reinterpret_cast<uintptr_t>(a0.R_out) & 15u) != 0u ||
                  (reinterpret_cast<uintptr_t>(a0.bo_prev) & 15u) != 0u)) {
        return false;
    }
    if (has_inj && a0.inject_out == nullptr) return false;
    if (a0.q8_inject != nullptr && (reinterpret_cast<uintptr_t>(a0.q8_inject) & 1u) != 0u) return false;
    if (a0.w_inject != nullptr && (reinterpret_cast<uintptr_t>(a0.w_inject) & 7u) != 0) return false;
    if (apply && has_inj && a0.inj_prev == a0.inject_out) return false;

    const bool any_q8_ptr = (a0.q8_mixed != nullptr);
    const bool want_q8    = any_q8_ptr && (a0.q8_cnt != nullptr);
    if (want_q8 && (reinterpret_cast<uintptr_t>(a0.q8_mixed) & 3u) != 0) return false;

    constexpr size_t kQ8RowBytes = static_cast<size_t>(kN / 32) * sizeof(GrQ81Block);
    for (int t = 0; t < n_tok; ++t) {
        const auto& x = a[t];
        if (x.apply != apply || x.w_norm != a0.w_norm || x.q8_down != a0.q8_down || x.q8_up != a0.q8_up ||
            x.q8_inject != a0.q8_inject || x.w_inject != a0.w_inject || x.eps != a0.eps || x.lo == nullptr) {
            return false;
        }
        if (want_q8 && x.q8_cnt != nullptr && x.q8_cnt != a0.q8_cnt) return false;
        if (x.R != a0.R + static_cast<size_t>(t) * kD ||
            x.mixed != a0.mixed + static_cast<size_t>(t) * kN ||
            x.lo != a0.lo + static_cast<size_t>(t) * kLR ||
            x.rs != a0.rs + static_cast<size_t>(t) * kHC) {
            return false;
        }
        if (apply && (x.R_out != a0.R_out + static_cast<size_t>(t) * kD ||
                      x.bo_prev != a0.bo_prev + static_cast<size_t>(t) * kN ||
                      x.inj_prev != a0.inj_prev + static_cast<size_t>(t) * kHC)) {
            return false;
        }
        if (has_inj && x.inject_out != a0.inject_out + static_cast<size_t>(t) * kHC) return false;
        if (any_q8_ptr) {
            if (x.q8_mixed == nullptr) return false;
            if (want_q8 && x.q8_mixed != a0.q8_mixed + static_cast<size_t>(t) * kQ8RowBytes) return false;
        } else {
            if (x.q8_mixed != nullptr) return false;
        }
    }

    // Partition caller xn_scratch (n_tok * 8192 floats available; needs n_tok * 2164 floats, 16B aligned).
    auto align4 = [](size_t n) -> size_t { return (n + 3u) & ~size_t(3u); };
    const size_t part_n   = align4(static_cast<size_t>(n_tok) * kQ8Nkc * kPR);
    const size_t ssg_n    = align4(static_cast<size_t>(n_tok) * kQ8Nkc);
    const size_t mid_rs_n = align4(static_cast<size_t>(n_tok) * kHC);
    const size_t mid_ld_n = align4(static_cast<size_t>(n_tok) * kNbUp);
    const size_t mid_lq_n = align4(static_cast<size_t>(n_tok) * (kLR / 4));
    if (part_n + ssg_n + mid_rs_n + mid_ld_n + mid_lq_n > static_cast<size_t>(n_tok) * kD) {
        return false;
    }

    float* part    = xn_scratch;
    float* ssg     = part + part_n;
    float* mid_rs  = ssg + ssg_n;
    float* mid_lod = mid_rs + mid_rs_n;
    int8_t* mid_loq = reinterpret_cast<int8_t*>(mid_lod + mid_ld_n);

    HcSoa128WideParam p{};
    p.R          = a0.R;
    p.R_out      = apply ? a0.R_out : nullptr;
    p.bo_prev    = apply ? a0.bo_prev : nullptr;
    p.inj_prev   = apply ? a0.inj_prev : nullptr;
    p.w_norm     = a0.w_norm;
    p.q8_down    = a0.q8_down;
    p.q8_up      = a0.q8_up;
    p.q8_inject  = a0.q8_inject;
    p.w_inject   = a0.w_inject;
    p.lo         = a0.lo;
    p.rs         = a0.rs;
    p.inject_out = has_inj ? a0.inject_out : nullptr;
    p.mixed      = a0.mixed;
    p.q8_mixed   = want_q8 ? a0.q8_mixed : nullptr;
    p.q8_cnt     = want_q8 ? a0.q8_cnt : nullptr;
    p.eps        = a0.eps;
    p.n_tok      = n_tok;
    p.apply      = apply ? 1u : 0u;
    p.has_inj    = has_inj ? 1u : 0u;
    p.inj_bf16   = inj_bf16 ? 1u : 0u;
    p.want_q8    = want_q8 ? 1u : 0u;

    cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (!launch_hc_soa128_wide_pipeline(p, part, ssg, mid_rs, mid_lod, mid_loq, st)) return false;
    if (used_q8 != nullptr) *used_q8 = want_q8;
    return true;
}

bool try_hc_soa128_wide_fused_agx(const DecodeHcFusedArgs& a, unsigned* q8_cnt) noexcept {
    if constexpr (!kGeomOk) {
        (void) a; (void) q8_cnt;
        return false;
    } else {
        if (a.n_tok < 1 || a.n_tok > kMaxWideT) return false;
        if (a.n_embd != kN || a.hc != kHC || a.hc_lr != kLR) return false;
        if (a.R_in == nullptr || a.w_norm == nullptr || a.q8_down == nullptr || a.q8_up == nullptr ||
            a.rs_out == nullptr || a.mixed_out == nullptr || a.down_part == nullptr ||
            a.ssg_buf == nullptr || a.mid_lod == nullptr || a.mid_loq == nullptr) {
            return false;
        }
        if ((reinterpret_cast<uintptr_t>(a.R_in) & 15u) != 0u ||
            (reinterpret_cast<uintptr_t>(a.w_norm) & 15u) != 0u ||
            (reinterpret_cast<uintptr_t>(a.q8_down) & 15u) != 0u ||
            (reinterpret_cast<uintptr_t>(a.q8_up) & 15u) != 0u) {
            return false;
        }
        if (a.q8_mixed_nat80 != nullptr || a.peer_bcast.n_dst > 0) return false;
        if (!hc_soa128_wide_device_ok()) return false;

        const bool apply    = a.apply;
        const bool has_inj  = (a.inject_out != nullptr) && (a.q8_inject != nullptr || a.bf16_inject != nullptr);
        const bool inj_bf16 = has_inj && (a.q8_inject == nullptr);
        if (apply && (a.R_out == nullptr || a.bo_prev == nullptr || a.inj_prev == nullptr ||
                      (reinterpret_cast<uintptr_t>(a.R_out) & 15u) != 0u ||
                      (reinterpret_cast<uintptr_t>(a.bo_prev) & 15u) != 0u)) {
            return false;
        }
        if (has_inj && !inj_bf16 && (reinterpret_cast<uintptr_t>(a.q8_inject) & 1u) != 0u) return false;
        if (inj_bf16 && (reinterpret_cast<uintptr_t>(a.bf16_inject) & 7u) != 0u) return false;
        if (apply && has_inj && a.inj_prev == a.inject_out) return false;

        const bool want_q8 = (a.q8_mixed_36 != nullptr);
        if (want_q8 && (q8_cnt == nullptr || (reinterpret_cast<uintptr_t>(a.q8_mixed_36) & 3u) != 0u)) {
            return false;
        }

        HcSoa128WideParam p{};
        p.R          = a.R_in;
        p.R_out      = apply ? a.R_out : nullptr;
        p.bo_prev    = apply ? a.bo_prev : nullptr;
        p.inj_prev   = apply ? a.inj_prev : nullptr;
        p.w_norm     = a.w_norm;
        p.q8_down    = a.q8_down;
        p.q8_up      = a.q8_up;
        p.q8_inject  = has_inj ? a.q8_inject : nullptr;
        p.w_inject   = inj_bf16 ? a.bf16_inject : nullptr;
        p.lo         = a.lo_out;
        p.rs         = a.rs_out;
        p.inject_out = has_inj ? a.inject_out : nullptr;
        p.mixed      = a.mixed_out;
        p.q8_mixed   = want_q8 ? reinterpret_cast<uint8_t*>(a.q8_mixed_36) : nullptr;
        p.q8_cnt     = want_q8 ? q8_cnt : nullptr;
        p.eps        = a.eps;
        p.n_tok      = a.n_tok;
        p.apply      = apply ? 1u : 0u;
        p.has_inj    = has_inj ? 1u : 0u;
        p.inj_bf16   = inj_bf16 ? 1u : 0u;
        p.want_q8    = want_q8 ? 1u : 0u;

        return launch_hc_soa128_wide_pipeline(
            p, a.down_part, a.ssg_buf, a.rs_out, a.mid_lod, a.mid_loq, static_cast<cudaStream_t>(a.stream));
    }
}

bool hc_soa128_wide_query_down_occupancy_agx(int* blocks_per_sm_no_apply, int* blocks_per_sm_apply) noexcept {
    if (!hc_soa128_wide_device_ok()) return false;
    int b0 = 0, b1 = 0;
    const bool down_t4_4cta = hc_soa128_down_t4_4cta_enabled();
    const cudaError_t e0 = down_t4_4cta
        ? cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b0, hc_down_q8_0_t4_4cta_kernel<false>, kThreads, 0)
        : cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b0, hc_soa128_wide_down_kernel<false>, kThreads, 0);
    const cudaError_t e1 = down_t4_4cta
        ? cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b1, hc_down_q8_0_t4_4cta_kernel<true>, kThreads, 0)
        : cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b1, hc_soa128_wide_down_kernel<true>, kThreads, 0);
    if (e0 != cudaSuccess || e1 != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (blocks_per_sm_no_apply != nullptr) *blocks_per_sm_no_apply = b0;
    if (blocks_per_sm_apply != nullptr) *blocks_per_sm_apply = b1;
    return true;
}

bool try_hc_soa128_wide_agx(const strata::kernels::FusedGrArgs* a, int n_tok, float* xn_scratch,
                            void* stream, bool* used_q8) noexcept {
    if (!hc_soa128_wide_enabled_agx() || n_tok <= strata::kernels::kFusedGrMaxT || n_tok > kMaxWideT) {
        return false;
    }
    const bool ok = hc_soa128_wide_direct_agx(a, n_tok, xn_scratch, stream, used_q8);
    if (ok) {
        static std::atomic<bool> s_logged{false};
        if (!s_logged.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr, "[strata-agx] hc_soa128_wide: active (n_tok=%d, q8=%d)\n",
                         n_tok, (used_q8 != nullptr && *used_q8) ? 1 : 0);
        }
    }
    return ok;
}

}  // namespace strata::agx::cuda
