// src/agx/cuda/hc_bf16tc_wide_agx.cu - Single-weight-read T=9..64 BF16 Tensor Core wide Hyper-Connection kernels
// (active under upstream `STRATA_HC_BF16TC=1`, kill-switch `STRATA_HC_BF16TC_WIDE=0`, 0.0-ULP `memcmp == 0`
// vs upstream 8-token `launch_bf16tc_native` slices).
//
// Self-contained `-rdc=false` CUDA TU compiled into `strata_kernels` WITHOUT `-use_fast_math`
// (defines `STRATA_Q81_FASTMATH_DIV=1` before `q8_1_finite.hpp` matching `fused_gr.cu:9`).
//
// Microarchitecture (q4_lite geometry: N=2048, HC=4, D=8192, LR=256, BF_KC=512, BF_NKC=16, BF_CPS=4):
//   1. `hc_bf16tc_wide_down_kernel<APPLY>` (`__launch_bounds__(256, 2)`, dim3(5, 16) = 80 CTAs):
//      Computes `xs_bf[n_tok][512]` (32 KiB static SMEM for n_tok <= 32) and `ssg[n_tok][16]` ONCE,
//      then for each of the 4 16-row `w_down` tiles loads the 16x64 BF16 weights ONCE from HBM through
//      a half-tile bank-conflict-free 9 KiB scratch (`s_w[8][8][36]`, unioned with `p_acc` and `red_b` ->
//      41.0 KiB total static SMEM, 0 opt-in SMEM, >=2 CTAs/SM on sm_86/sm_89, 0 B spills!) into 16
//      uint32 MMA fragment registers and loops `t0 = 0; t0 < n_tok; t0 += 8` with exact
//      `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` and `p_acc` warp reduction.
//      Inject CTA (`rg == 4`) preloads `w_inject` (16 floats/lane) ONCE and loops `t0 += 8` in exact FMA order.
//   2. `hc_bf16tc_wide_part_reduce_kernel` (`__launch_bounds__(256, 4)`, `n_tok` CTAs):
//      Flat contiguous clone of `gr_part_reduce_bf16_kernel` (`rs`, `lo`, `inject_out`, 0 B spills).
//   3. `hc_bf16tc_wide_up_kernel<APPLY, WANT_Q8>` (`__launch_bounds__(256, 2)`, 128 CTAs):
//      Loads `lo_bf[32][256]` (16 KiB) + `rsS[32][4]` (512 B) + `w_up` (16x128 BF16 per warp via 9 KiB
//      unioned `s_w[8][8][36]` into 32 uint32 fragment regs) + `w_norm` ONCE per CTA (25.5 KiB total static
//      SMEM, 0 B spills!), then loops `t0 += 8` emitting exact `R_out` (if `APPLY`) and `mixed`, followed
//      by a single multi-token `q8_cnt` atomic tail quantizing all `n_tok` rows (`0.0-ULP`, `memcmp == 0`).
//   4. 100% CUDA-Graph-capture safe: uses caller `xn_scratch` (`n_tok * 4176 <= n_tok * 8192` floats),
//      zero `cudaMalloc`, zero host synchronization, zero `cp.async` cache_hint instructions.

#define STRATA_Q81_FASTMATH_DIV 1
#include "strata/agx/hc_bf16tc_wide.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/q8_1_finite.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::agx::cuda {
namespace {

constexpr int kN          = static_cast<int>(strata::core::kCompiledGeometry.n_embd);
constexpr int kHC         = static_cast<int>(strata::core::kCompiledGeometry.hc);
constexpr int kLR         = static_cast<int>(strata::core::kCompiledGeometry.hc_lr);
constexpr int kD          = kN * kHC;
constexpr int kPR         = kLR + kHC;
constexpr int kBfKc       = 512;
constexpr int kBfNb       = kBfKc / 32;        // 16
constexpr int kBfCps      = kN / kBfKc;        // 4
constexpr int kBfNkc      = kD / kBfKc;        // 16
constexpr int kBfRg64     = kLR / 64;          // 4
constexpr int kBfSwStride = 36;                // 32 uint32s (64 BF16) + 4 pad -> 0 bank conflicts
constexpr int kUpmCols    = 16;
constexpr int kUpmBlocks  = kN / kUpmCols;     // 128
constexpr int kThreads    = 256;
constexpr int kWarps      = kThreads / 32;     // 8
constexpr int kMaxChunkT  = 32;
constexpr int kMaxWideT   = 64;

constexpr bool kGeomOk =
    (kN == 2048 && kHC == 4 && kLR == 256 &&
     (kN % kBfKc == 0) && (kLR % 128 == 0) && ((kBfKc / kWarps) == 64));

#if !defined(__HIPCC__) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800)
#define STRATA_HC_BF16_WIDE_SM80 1
#else
#define STRATA_HC_BF16_WIDE_SM80 0
#endif

struct GrQ81Block {
    __half2 ds;
    int8_t  qs[32];
};
static_assert(sizeof(GrQ81Block) == 36, "GrQ81Block must be 36 bytes");

constexpr size_t kQ8RowBytes = static_cast<size_t>(kN / 32) * sizeof(GrQ81Block);

struct HcBf16TcWideParam {
    const float*    R;
    float*          R_out;
    const float*    bo_prev;
    const float*    inj_prev;
    const float*    w_norm;
    const uint16_t* w_down;
    const uint16_t* w_up;
    const uint16_t* w_inject;
    float*          lo;
    float*          rs;
    float*          inject_out;
    float*          mixed;
    uint8_t*        q8_mixed;
    unsigned*       q8_cnt;
    float           eps;
    int             n_tok;
    uint8_t         has_inj;
};

__device__ __forceinline__ float hc_bf_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, o);
    }
    return v;
}

__device__ __forceinline__ float hc_bf_sigmoidf(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ uint4 hc_bf_ldg_v4(const uint4* p) {
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
#else
    return *p;
#endif
}

#if STRATA_HC_BF16_WIDE_SM80
__device__ __forceinline__ void hc_bf_mma_m16n8k16(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

// =================================================================================================
// 1. Wide BF16TC Down + Norm + Inject (`dim3(5, 16) = 80 CTAs`, `256` threads, `41.0 KiB` SMEM)
//    Reads `R`, `w_norm`, `w_down`, `w_inject` ONCE across `n_tok in [1, 32]`; 0.0-ULP vs 8-tok slices.
// =================================================================================================
template <bool APPLY>
__global__ void __launch_bounds__(kThreads, 2)
hc_bf16tc_wide_down_kernel(HcBf16TcWideParam p, float* __restrict__ part, float* __restrict__ ssg) {
#if STRATA_HC_BF16_WIDE_SM80
    __shared__ alignas(16) uint16_t xs_bf[kMaxChunkT][kBfKc];  // 32 KiB
    __shared__ alignas(16) union {
        float    red_b[kMaxChunkT][kBfNb];                     // 2 KiB
        uint32_t s_w[kWarps][8][kBfSwStride];                  // 9 KiB (half-tile bank-conflict-free)
        float    p_acc[kWarps][8][16];                         // 4 KiB
    } u;

    const int t    = static_cast<int>(threadIdx.x);
    const int lane = t & 31;
    const int warp = t >> 5;
    const int rg   = static_cast<int>(blockIdx.x);
    const int kc   = static_cast<int>(blockIdx.y);
    const int c    = kc / kBfCps;
    const int n_tok = p.n_tok;
    const bool inj  = (rg == kBfRg64);

    // Stage 1: Compute xs_bf[0..n_tok-1][0..511] and ssg[0..n_tok-1][kc] ONCE.
    for (int kb = warp; kb < n_tok * kBfNb; kb += kWarps) {
        const int k   = kb / kBfNb;
        const int b   = kb - k * kBfNb;
        const int col = kc * kBfKc + b * 32 + lane;
        float r = p.R[static_cast<size_t>(k) * kD + col];
        if constexpr (APPLY) {
            const float gw = 2.0f * hc_bf_sigmoidf(p.inj_prev[static_cast<size_t>(k) * kHC + c] / static_cast<float>(kHC));
            r = fmaf(p.bo_prev[static_cast<size_t>(k) * kN + (col - c * kN)], gw, r);
        }
        const float ss_blk = hc_bf_warp_sum(r * r);
        if (rg == 0 && lane == 0) u.red_b[k][b] = ss_blk;
        const float xv = r * p.w_norm[col];
        xs_bf[k][b * 32 + lane] = __bfloat16_as_ushort(__float2bfloat16_rn(xv));
    }
    __syncthreads();

    if (inj) {
        if (!p.has_inj || warp >= kHC) return;
        const int r = warp;
        const uint16_t* wr = p.w_inject + static_cast<size_t>(r) * kD + static_cast<size_t>(kc) * kBfKc;
        float wv[kBfNb];
#pragma unroll
        for (int b = 0; b < kBfNb; ++b) {
            wv[b] = __uint_as_float(static_cast<uint32_t>(__ldg(wr + b * 32 + lane)) << 16);
        }
        for (int t0 = 0; t0 < n_tok; t0 += 8) {
            const int nt = (n_tok - t0 < 8) ? (n_tok - t0) : 8;
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int b = 0; b < kBfNb; ++b) {
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    if (k < nt) {
                        const float xv = __uint_as_float(static_cast<uint32_t>(xs_bf[t0 + k][b * 32 + lane]) << 16);
                        acc[k] = fmaf(wv[b], xv, acc[k]);
                    }
                }
            }
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (k < nt) {
                    const float v = hc_bf_warp_sum(acc[k]);
                    if (lane == 0) {
                        part[(static_cast<size_t>(t0 + k) * kBfNkc + kc) * kPR + kLR + r] = v;
                    }
                }
            }
        }
        return;
    }

    if (rg == 0 && t < n_tok) {
        float s = 0.0f;
#pragma unroll
        for (int b = 0; b < kBfNb; ++b) s += u.red_b[t][b];
        ssg[static_cast<size_t>(t) * kBfNkc + kc] = s;
    }
    if (rg == 0) __syncthreads();  // Finish reading u.red_b before writing u.s_w

    const int g    = lane >> 2;   // 0..7
    const int tig  = lane & 3;    // 0..3
    const int tr0  = 2 * tig;
    const int tr1  = tr0 + 1;
    const int ld_r = lane >> 3;   // 0..3
    const int ld_v = lane & 7;    // 0..7 (8 uint4 = 128 B = 64 BF16)
    constexpr int kKPerWarp = kBfKc / kWarps;  // 64 BF16 per warp
    const int k_start = warp * kKPerWarp;
    const uint16_t* w_kc = p.w_down + static_cast<size_t>(kc) * kBfKc + k_start;

    // Prologue: prefetch first 16-row tile of w_down.
    uint4 pref[4];
    {
        const int r_base = rg * 64;
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const uint4* src4 = reinterpret_cast<const uint4*>(w_kc + static_cast<size_t>(r_base + ri * 4 + ld_r) * kD);
            pref[ri] = hc_bf_ldg_v4(src4 + ld_v);
        }
    }

#pragma unroll
    for (int tile = 0; tile < 4; ++tile) {
        const int r_base = rg * 64 + tile * 16;

        // Half-tile bank-conflict-free transpose into 16 uint32 MMA fragment registers (0 B spills).
        uint32_t a0[4], a1[4], a2[4], a3[4];
        *reinterpret_cast<uint4*>(&u.s_w[warp][ld_r][ld_v * 4])     = pref[0];
        *reinterpret_cast<uint4*>(&u.s_w[warp][4 + ld_r][ld_v * 4]) = pref[1];
        __syncwarp();
#pragma unroll
        for (int ki = 0; ki < 4; ++ki) {
            const int u0 = ki * 8 + tig;
            a0[ki] = u.s_w[warp][g][u0];
            a2[ki] = u.s_w[warp][g][u0 + 4];
        }
        __syncwarp();
        *reinterpret_cast<uint4*>(&u.s_w[warp][ld_r][ld_v * 4])     = pref[2];
        *reinterpret_cast<uint4*>(&u.s_w[warp][4 + ld_r][ld_v * 4]) = pref[3];
        __syncwarp();
#pragma unroll
        for (int ki = 0; ki < 4; ++ki) {
            const int u0 = ki * 8 + tig;
            a1[ki] = u.s_w[warp][g][u0];
            a3[ki] = u.s_w[warp][g][u0 + 4];
        }
        // Wait for all warps to finish reading u.s_w before any warp writes u.p_acc.
        __syncthreads();

        // Software-pipeline next tile's DRAM loads to overlap all token-slice MMAs of this tile.
        if (tile < 3) {
            const int next_base = r_base + 16;
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const uint4* src4 = reinterpret_cast<const uint4*>(
                    w_kc + static_cast<size_t>(next_base + ri * 4 + ld_r) * kD);
                pref[ri] = hc_bf_ldg_v4(src4 + ld_v);
            }
        }

        // Reuse the 16-row weight tile in registers across all 8-token slices (1.0x HBM weight read!).
        for (int t0 = 0; t0 < n_tok; t0 += 8) {
            const int nt = (n_tok - t0 < 8) ? (n_tok - t0) : 8;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int ki = 0; ki < 4; ++ki) {
                const int ko = ki * 16;
                const uint32_t b0 = (g < nt)
                    ? *reinterpret_cast<const uint32_t*>(&xs_bf[t0 + g][k_start + ko + 2 * tig]) : 0u;
                const uint32_t b1 = (g < nt)
                    ? *reinterpret_cast<const uint32_t*>(&xs_bf[t0 + g][k_start + ko + 8 + 2 * tig]) : 0u;
                hc_bf_mma_m16n8k16(acc, a0[ki], a1[ki], a2[ki], a3[ki], b0, b1);
            }
            if (tr0 < nt) { u.p_acc[warp][tr0][g] = acc[0]; u.p_acc[warp][tr0][8 + g] = acc[2]; }
            if (tr1 < nt) { u.p_acc[warp][tr1][g] = acc[1]; u.p_acc[warp][tr1][8 + g] = acc[3]; }
            __syncthreads();

            for (int idx = t; idx < nt * 16; idx += kThreads) {
                const int tk = idx >> 4;
                const int lr = idx & 15;
                float sum = 0.0f;
#pragma unroll
                for (int w = 0; w < kWarps; ++w) sum += u.p_acc[w][tk][lr];
                part[(static_cast<size_t>(t0 + tk) * kBfNkc + kc) * kPR + r_base + lr] = sum;
            }
            if (t0 + 8 < n_tok || tile < 3) __syncthreads();
        }
    }
#else
    (void) p; (void) part; (void) ssg;
#endif
}

// =================================================================================================
// 2. Wide BF16TC Partial Reduce (`n_tok` CTAs, `256` threads, `16 B` SMEM)
//    Exact clone of `gr_part_reduce_bf16_kernel` (`rs`, `lo`, `inject_out`).
// =================================================================================================
__global__ void __launch_bounds__(kThreads, 4)
hc_bf16tc_wide_part_reduce_kernel(HcBf16TcWideParam p, const float* __restrict__ part,
                                  const float* __restrict__ ssg) {
    const int k = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(threadIdx.x);
    __shared__ float rs_s[kHC];
    if (t < kHC) {
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < kBfCps; ++j) {
            ss += ssg[static_cast<size_t>(k) * kBfNkc + static_cast<size_t>(t) * kBfCps + j];
        }
        const float r = rsqrtf(ss / static_cast<float>(kN) + p.eps);
        rs_s[t] = r;
        p.rs[static_cast<size_t>(k) * kHC + t] = r;
    }
    __syncthreads();

    for (int r = t; r < kPR; r += kThreads) {
        if (r >= kLR && !p.has_inj) continue;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < kHC; ++c) {
            float pv = 0.0f;
#pragma unroll
            for (int j = 0; j < kBfCps; ++j) {
                pv += part[(static_cast<size_t>(k) * kBfNkc + static_cast<size_t>(c) * kBfCps + j) * kPR + r];
            }
            sum = fmaf(rs_s[c], pv, sum);
        }
        if (r < kLR) {
            const float x = sum / static_cast<float>(kHC);
            p.lo[static_cast<size_t>(k) * kLR + r] = x / (1.0f + __expf(-x));
        } else {
            p.inject_out[static_cast<size_t>(k) * kHC + (r - kLR)] = sum;
        }
    }
}

// =================================================================================================
// 3. Wide BF16TC Up + Mix + Optional R_out Apply + Multi-Token Q8_1 Tail (`128` CTAs, `25.5 KiB` SMEM)
//    Reads `w_up`, `w_norm`, `lo`, `rs` ONCE across `n_tok in [1, 32]`; 0.0-ULP vs 8-tok slices.
// =================================================================================================
__device__ __forceinline__ void hc_bf16tc_wide_q8_tail(const HcBf16TcWideParam& p, int d0) {
    __shared__ int last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned* c = p.q8_cnt + (d0 >> 5);
        last = (atomicAdd(c, 1u) == 1u) ? 1 : 0;
        if (last) atomicExch(c, 0u);
    }
    __syncthreads();
    if (!last) return;
    __threadfence();

    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int c0   = (d0 >> 5) << 5;
    const int blk  = c0 >> 5;
    for (int tk = warp; tk < p.n_tok; tk += kWarps) {
        const float xi = *reinterpret_cast<const volatile float*>(
            p.mixed + static_cast<size_t>(tk) * kN + c0 + lane);
        float amax = fabsf(xi), sum = xi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float d  = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
        const int8_t q = strata::kernels::q8_1_quant(xi, d, amax);
        GrQ81Block* y  = reinterpret_cast<GrQ81Block*>(p.q8_mixed + static_cast<size_t>(tk) * kQ8RowBytes) + blk;
        y->qs[lane] = q;
        if (lane == 0) y->ds = strata::kernels::q8_1_ds(d, sum);
    }
}

template <bool APPLY, bool WANT_Q8>
__global__ void __launch_bounds__(kThreads, 2)
hc_bf16tc_wide_up_kernel(HcBf16TcWideParam p) {
#if STRATA_HC_BF16_WIDE_SM80
    __shared__ alignas(16) uint16_t lo_bf[kMaxChunkT][kLR];  // 16 KiB
    __shared__ float rsS[kMaxChunkT][kHC];                   // 512 B
    __shared__ alignas(16) union {
        uint32_t s_w[kWarps][8][kBfSwStride];                // 9 KiB
        struct {
            float g_out[8][kHC][kUpmCols];                   // 2 KiB
            float p1[kHC][8][kUpmCols];                      // 2 KiB
        } ep;
    } u;

    const int t     = static_cast<int>(threadIdx.x);
    const int lane  = t & 31;
    const int warp  = t >> 5;
    const int d0    = static_cast<int>(blockIdx.x) * kUpmCols;
    const int n_tok = p.n_tok;

    const int c      = warp & 3;
    const int kh     = warp >> 2;
    const int g      = lane >> 2;
    const int tig    = lane & 3;
    const int tr0    = 2 * tig;
    const int tr1    = tr0 + 1;
    const int ld_r   = lane >> 3;
    const int ld_v   = lane & 7;
    const int r_base = c * kN + d0;
    const int r0     = r_base + g;
    const int r1     = r0 + 8;

    constexpr int kKHalf = kLR / 2;  // 128 BF16 per warp = two 64-BF16 stages
    const int k_warp = kh * kKHalf;

    // Issue stage-0 w_up DRAM loads BEFORE loading lo_bf/rsS so DRAM & L2 overlap.
    uint4 pref[4];
    {
        const uint16_t* w_stg0 = p.w_up + static_cast<size_t>(r_base) * kLR + k_warp;
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const uint4* src4 = reinterpret_cast<const uint4*>(w_stg0 + static_cast<size_t>(ri * 4 + ld_r) * kLR);
            pref[ri] = hc_bf_ldg_v4(src4 + ld_v);
        }
    }

    if (t < n_tok * kHC) {
        const int k = t / kHC, sc = t - k * kHC;
        rsS[k][sc] = p.rs[static_cast<size_t>(k) * kHC + sc];
    }
    for (int i = t; i < n_tok * kLR; i += kThreads) {
        const int k = i / kLR, r = i - k * kLR;
        lo_bf[k][r] = __bfloat16_as_ushort(__float2bfloat16_rn(p.lo[static_cast<size_t>(k) * kLR + r]));
    }

    // Transpose both 64-BF16 stages of w_up into 32 uint32 MMA fragment registers (1.0x HBM weight read!).
    uint32_t a0[8], a1[8], a2[8], a3[8];
    *reinterpret_cast<uint4*>(&u.s_w[warp][ld_r][ld_v * 4])     = pref[0];
    *reinterpret_cast<uint4*>(&u.s_w[warp][4 + ld_r][ld_v * 4]) = pref[1];
    __syncwarp();
#pragma unroll
    for (int ki = 0; ki < 4; ++ki) {
        const int u0 = ki * 8 + tig;
        a0[ki] = u.s_w[warp][g][u0];
        a2[ki] = u.s_w[warp][g][u0 + 4];
    }
    __syncwarp();
    *reinterpret_cast<uint4*>(&u.s_w[warp][ld_r][ld_v * 4])     = pref[2];
    *reinterpret_cast<uint4*>(&u.s_w[warp][4 + ld_r][ld_v * 4]) = pref[3];
    __syncwarp();
#pragma unroll
    for (int ki = 0; ki < 4; ++ki) {
        const int u0 = ki * 8 + tig;
        a1[ki] = u.s_w[warp][g][u0];
        a3[ki] = u.s_w[warp][g][u0 + 4];
    }
    __syncwarp();

    {
        const uint16_t* w_stg1 = p.w_up + static_cast<size_t>(r_base) * kLR + (k_warp + 64);
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const uint4* src4 = reinterpret_cast<const uint4*>(w_stg1 + static_cast<size_t>(ri * 4 + ld_r) * kLR);
            pref[ri] = hc_bf_ldg_v4(src4 + ld_v);
        }
    }
    *reinterpret_cast<uint4*>(&u.s_w[warp][ld_r][ld_v * 4])     = pref[0];
    *reinterpret_cast<uint4*>(&u.s_w[warp][4 + ld_r][ld_v * 4]) = pref[1];
    __syncwarp();
#pragma unroll
    for (int ki = 0; ki < 4; ++ki) {
        const int u0 = ki * 8 + tig;
        a0[4 + ki] = u.s_w[warp][g][u0];
        a2[4 + ki] = u.s_w[warp][g][u0 + 4];
    }
    __syncwarp();
    *reinterpret_cast<uint4*>(&u.s_w[warp][ld_r][ld_v * 4])     = pref[2];
    *reinterpret_cast<uint4*>(&u.s_w[warp][4 + ld_r][ld_v * 4]) = pref[3];
    __syncwarp();
#pragma unroll
    for (int ki = 0; ki < 4; ++ki) {
        const int u0 = ki * 8 + tig;
        a1[4 + ki] = u.s_w[warp][g][u0];
        a3[4 + ki] = u.s_w[warp][g][u0 + 4];
    }

    const float wn0 = (kh == 0) ? __ldg(p.w_norm + r0) : 0.0f;
    const float wn1 = (kh == 0) ? __ldg(p.w_norm + r1) : 0.0f;

    // Ensures lo_bf/rsS are visible AND all warps finished reading u.s_w before writing u.ep.
    __syncthreads();

    for (int t0 = 0; t0 < n_tok; t0 += 8) {
        const int nt = (n_tok - t0 < 8) ? (n_tok - t0) : 8;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int ki = 0; ki < 8; ++ki) {
            const int k = k_warp + ki * 16;
            const uint32_t b0 = (g < nt)
                ? *reinterpret_cast<const uint32_t*>(&lo_bf[t0 + g][k + 2 * tig]) : 0u;
            const uint32_t b1 = (g < nt)
                ? *reinterpret_cast<const uint32_t*>(&lo_bf[t0 + g][k + 8 + 2 * tig]) : 0u;
            hc_bf_mma_m16n8k16(acc, a0[ki], a1[ki], a2[ki], a3[ki], b0, b1);
        }

        if (kh == 1) {
            if (tr0 < nt) { u.ep.p1[c][tr0][g] = acc[0]; u.ep.p1[c][tr0][8 + g] = acc[2]; }
            if (tr1 < nt) { u.ep.p1[c][tr1][g] = acc[1]; u.ep.p1[c][tr1][8 + g] = acc[3]; }
        }
        __syncthreads();

        if (kh == 0) {
            if (tr0 < nt) {
                const int tk = t0 + tr0;
                const float gw = APPLY
                    ? 2.0f * hc_bf_sigmoidf(p.inj_prev[static_cast<size_t>(tk) * kHC + c] / static_cast<float>(kHC))
                    : 0.0f;
                const float rs = rsS[tk][c];
                float rv0 = p.R[static_cast<size_t>(tk) * kD + r0];
                if constexpr (APPLY) {
                    rv0 = fmaf(p.bo_prev[static_cast<size_t>(tk) * kN + d0 + g], gw, rv0);
                    p.R_out[static_cast<size_t>(tk) * kD + r0] = rv0;
                }
                u.ep.g_out[tr0][c][g] = (rv0 * wn0 * rs) * hc_bf_sigmoidf(acc[0] + u.ep.p1[c][tr0][g]);

                float rv1 = p.R[static_cast<size_t>(tk) * kD + r1];
                if constexpr (APPLY) {
                    rv1 = fmaf(p.bo_prev[static_cast<size_t>(tk) * kN + d0 + 8 + g], gw, rv1);
                    p.R_out[static_cast<size_t>(tk) * kD + r1] = rv1;
                }
                u.ep.g_out[tr0][c][8 + g] = (rv1 * wn1 * rs) * hc_bf_sigmoidf(acc[2] + u.ep.p1[c][tr0][8 + g]);
            }
            if (tr1 < nt) {
                const int tk = t0 + tr1;
                const float gw = APPLY
                    ? 2.0f * hc_bf_sigmoidf(p.inj_prev[static_cast<size_t>(tk) * kHC + c] / static_cast<float>(kHC))
                    : 0.0f;
                const float rs = rsS[tk][c];
                float rv0 = p.R[static_cast<size_t>(tk) * kD + r0];
                if constexpr (APPLY) {
                    rv0 = fmaf(p.bo_prev[static_cast<size_t>(tk) * kN + d0 + g], gw, rv0);
                    p.R_out[static_cast<size_t>(tk) * kD + r0] = rv0;
                }
                u.ep.g_out[tr1][c][g] = (rv0 * wn0 * rs) * hc_bf_sigmoidf(acc[1] + u.ep.p1[c][tr1][g]);

                float rv1 = p.R[static_cast<size_t>(tk) * kD + r1];
                if constexpr (APPLY) {
                    rv1 = fmaf(p.bo_prev[static_cast<size_t>(tk) * kN + d0 + 8 + g], gw, rv1);
                    p.R_out[static_cast<size_t>(tk) * kD + r1] = rv1;
                }
                u.ep.g_out[tr1][c][8 + g] = (rv1 * wn1 * rs) * hc_bf_sigmoidf(acc[3] + u.ep.p1[c][tr1][8 + g]);
            }
        }
        __syncthreads();

        for (int i = t; i < nt * kUpmCols; i += kThreads) {
            const int tk_l = i >> 4;
            const int col  = i & 15;
            float sum = 0.0f;
#pragma unroll
            for (int sc = 0; sc < kHC; ++sc) sum += u.ep.g_out[tk_l][sc][col];
            p.mixed[static_cast<size_t>(t0 + tk_l) * kN + d0 + col] = sum / static_cast<float>(kHC);
        }
        if (t0 + 8 < n_tok) __syncthreads();
    }

    if constexpr (WANT_Q8) {
        hc_bf16tc_wide_q8_tail(p, d0);
    }
#else
    (void) p;
#endif
}

bool hc_bf16tc_wide_device_ok() noexcept {
    static std::atomic<int> s_ok[16]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    int st = s_ok[dev].load(std::memory_order_relaxed);
    if (st == 0) {
        int maj = 0;
        const bool ok =
            (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) &&
            (maj >= 8);
        if (!ok) (void) cudaGetLastError();
        st = ok ? 1 : -1;
        s_ok[dev].store(st, std::memory_order_relaxed);
    }
    return st > 0;
}

bool launch_hc_bf16tc_wide_chunk(const HcBf16TcWideParam& p, bool apply, bool want_q8,
                                 float* xn_scratch, cudaStream_t st) noexcept {
    float* part = xn_scratch;
    float* ssg  = xn_scratch + static_cast<size_t>(p.n_tok) * kBfNkc * kPR;
    const dim3 down_grid(static_cast<unsigned>(kBfRg64 + 1), static_cast<unsigned>(kBfNkc));
    if (apply) {
        hc_bf16tc_wide_down_kernel<true><<<down_grid, kThreads, 0, st>>>(p, part, ssg);
    } else {
        hc_bf16tc_wide_down_kernel<false><<<down_grid, kThreads, 0, st>>>(p, part, ssg);
    }
    hc_bf16tc_wide_part_reduce_kernel<<<static_cast<unsigned>(p.n_tok), kThreads, 0, st>>>(p, part, ssg);
    if (apply) {
        if (want_q8) {
            hc_bf16tc_wide_up_kernel<true, true><<<kUpmBlocks, kThreads, 0, st>>>(p);
        } else {
            hc_bf16tc_wide_up_kernel<true, false><<<kUpmBlocks, kThreads, 0, st>>>(p);
        }
    } else {
        if (want_q8) {
            hc_bf16tc_wide_up_kernel<false, true><<<kUpmBlocks, kThreads, 0, st>>>(p);
        } else {
            hc_bf16tc_wide_up_kernel<false, false><<<kUpmBlocks, kThreads, 0, st>>>(p);
        }
    }
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace

bool hc_bf16tc_wide_enabled_agx() noexcept {
    if constexpr (!kGeomOk) return false;
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HC_BF16TC_WIDE");
        if (v != nullptr && v[0] != '\0') return std::atoi(v) != 0;
        return false;
    }();
    return on;
}

bool hc_bf16tc_wide_direct_agx(const strata::kernels::FusedGrArgs* a, int n_tok, float* xn_scratch,
                               void* stream, bool* used_q8) noexcept {
    if constexpr (!kGeomOk) return false;
    if (a == nullptr || xn_scratch == nullptr || n_tok < 1 || n_tok > kMaxWideT) return false;
    if ((reinterpret_cast<uintptr_t>(xn_scratch) & 15u) != 0u) return false;
    if (!hc_bf16tc_wide_device_ok()) return false;

    const auto& a0 = a[0];
    if (a0.R == nullptr || a0.w_norm == nullptr || a0.w_down == nullptr || a0.w_up == nullptr ||
        a0.q8_down != nullptr || a0.q8_up != nullptr || a0.s_down != nullptr || a0.s_up != nullptr ||
        a0.lo == nullptr || a0.rs == nullptr || a0.mixed == nullptr) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(a0.w_down) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(a0.w_up) & 15u) != 0u) {
        return false;
    }

    const bool apply   = a0.apply;
    const bool has_inj = (a0.w_inject != nullptr);
    if (a0.q8_inject != nullptr) return false;
    if (apply && (a0.R_out == nullptr || a0.bo_prev == nullptr || a0.inj_prev == nullptr)) return false;
    if (has_inj && a0.inject_out == nullptr) return false;
    if (apply && has_inj && a0.inj_prev == a0.inject_out) return false;

    // Match fused_gr_read_multi_slice: uniform q8_mixed presence and non-null q8_cnt when quantizing.
    const bool any_q8_ptr = (a0.q8_mixed != nullptr);
    for (int t = 1; t < n_tok; ++t) {
        if ((a[t].q8_mixed != nullptr) != any_q8_ptr) return false;
    }
    const bool want_q8 = any_q8_ptr && (a0.q8_cnt != nullptr);
    if (want_q8 && (reinterpret_cast<uintptr_t>(a0.q8_mixed) & 3u) != 0u) return false;
    // Fail closed if caller expects q32_no_cnt without q8_cnt (upstream gr_up_bf16_tc_native_kernel also needs q8_cnt).
    if (any_q8_ptr && a0.q8_cnt == nullptr) return false;

    for (int t = 0; t < n_tok; ++t) {
        const auto& x = a[t];
        if (x.apply != apply || x.w_norm != a0.w_norm || x.w_down != a0.w_down || x.w_up != a0.w_up ||
            x.w_inject != a0.w_inject || x.q8_down != nullptr || x.q8_up != nullptr ||
            x.q8_inject != nullptr || x.s_down != nullptr || x.s_up != nullptr || x.eps != a0.eps) {
            return false;
        }
        if (want_q8 && x.q8_cnt != nullptr && x.q8_cnt != a0.q8_cnt) return false;
        if (x.R != a0.R + static_cast<size_t>(t) * kD ||
            x.lo != a0.lo + static_cast<size_t>(t) * kLR ||
            x.rs != a0.rs + static_cast<size_t>(t) * kHC ||
            x.mixed != a0.mixed + static_cast<size_t>(t) * kN) {
            return false;
        }
        if (apply && (x.R_out != a0.R_out + static_cast<size_t>(t) * kD ||
                      x.bo_prev != a0.bo_prev + static_cast<size_t>(t) * kN ||
                      x.inj_prev != a0.inj_prev + static_cast<size_t>(t) * kHC)) {
            return false;
        }
        if (has_inj && x.inject_out != a0.inject_out + static_cast<size_t>(t) * kHC) return false;
        if (want_q8 && x.q8_mixed != a0.q8_mixed + static_cast<size_t>(t) * kQ8RowBytes) return false;
    }

    cudaStream_t st = static_cast<cudaStream_t>(stream);
    for (int c0 = 0; c0 < n_tok; c0 += kMaxChunkT) {
        const int ct = (n_tok - c0 < kMaxChunkT) ? (n_tok - c0) : kMaxChunkT;
        HcBf16TcWideParam p{};
        p.R          = a0.R + static_cast<size_t>(c0) * kD;
        p.R_out      = apply ? (a0.R_out + static_cast<size_t>(c0) * kD) : nullptr;
        p.bo_prev    = apply ? (a0.bo_prev + static_cast<size_t>(c0) * kN) : nullptr;
        p.inj_prev   = apply ? (a0.inj_prev + static_cast<size_t>(c0) * kHC) : nullptr;
        p.w_norm     = a0.w_norm;
        p.w_down     = a0.w_down;
        p.w_up       = a0.w_up;
        p.w_inject   = has_inj ? a0.w_inject : nullptr;
        p.lo         = a0.lo + static_cast<size_t>(c0) * kLR;
        p.rs         = a0.rs + static_cast<size_t>(c0) * kHC;
        p.inject_out = has_inj ? (a0.inject_out + static_cast<size_t>(c0) * kHC) : nullptr;
        p.mixed      = a0.mixed + static_cast<size_t>(c0) * kN;
        p.q8_mixed   = want_q8 ? (a0.q8_mixed + static_cast<size_t>(c0) * kQ8RowBytes) : nullptr;
        p.q8_cnt     = want_q8 ? a0.q8_cnt : nullptr;
        p.eps        = a0.eps;
        p.n_tok      = ct;
        p.has_inj    = has_inj ? 1u : 0u;
        if (!launch_hc_bf16tc_wide_chunk(p, apply, want_q8, xn_scratch + static_cast<size_t>(c0) * kD, st)) {
            return false;
        }
    }
    if (used_q8 != nullptr) *used_q8 = want_q8;
    return true;
}

bool try_hc_bf16tc_wide_agx(const strata::kernels::FusedGrArgs* a, int n_tok, float* xn_scratch,
                            void* stream, bool* used_q8) noexcept {
    if (!hc_bf16tc_wide_enabled_agx() || n_tok <= strata::kernels::kFusedGrMaxT || n_tok > kMaxWideT) {
        return false;
    }
    const bool ok = hc_bf16tc_wide_direct_agx(a, n_tok, xn_scratch, stream, used_q8);
    if (ok) {
        static std::atomic<bool> s_logged{false};
        if (!s_logged.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr, "[strata-agx] hc_bf16tc_wide: active (n_tok=%d, q8=%d)\n",
                         n_tok, (used_q8 != nullptr && *used_q8) ? 1 : 0);
        }
    }
    return ok;
}

bool hc_bf16tc_wide_query_occupancy_agx(int* down_blocks_no_apply, int* down_blocks_apply,
                                        int* up_blocks_no_apply, int* up_blocks_apply) noexcept {
    if (!hc_bf16tc_wide_device_ok()) return false;
    int d0 = 0, d1 = 0, u0 = 0, u1 = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&d0, hc_bf16tc_wide_down_kernel<false>, kThreads, 0) != cudaSuccess ||
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&d1, hc_bf16tc_wide_down_kernel<true>, kThreads, 0) != cudaSuccess ||
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&u0, hc_bf16tc_wide_up_kernel<false, true>, kThreads, 0) != cudaSuccess ||
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&u1, hc_bf16tc_wide_up_kernel<true, true>, kThreads, 0) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (down_blocks_no_apply != nullptr) *down_blocks_no_apply = d0;
    if (down_blocks_apply != nullptr) *down_blocks_apply = d1;
    if (up_blocks_no_apply != nullptr) *up_blocks_no_apply = u0;
    if (up_blocks_apply != nullptr) *up_blocks_apply = u1;
    return true;
}

}  // namespace strata::agx::cuda
