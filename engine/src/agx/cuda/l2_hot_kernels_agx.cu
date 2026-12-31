// src/agx/cuda/l2_hot_kernels_agx.cu - Zero-Arena L2::evict_last + 128-SM Saturated 0.0-ULP
// Sidecar Kernels for Shared Expert & Router (`STRATA_L2_EVICT_LAST_HOT=1`, default 0).
//
// Compiled WITHOUT `--use_fast_math` (matching upstream `shared_expert.cu` and `verify_kernels.cu`);
// `bf16_router_aux_tc_l2hot_agx_kernel` uses explicit PTX `add.ftz.f32`/`fma.rn.ftz.f32` to match
// upstream `native_bf16.cu` (`--use_fast_math`) at literal 0.0-ULP (`memcmp == 0`) even on subnormals.
// All static read-only weight loads emit `createpolicy.fractional.L2::evict_last.b64` (`UMOV UR*, 0x14f00000`)
// + `ld.global.nc.L2::cache_hint` (NEVER `.nc` on peer-written RX buffers, NEVER policy hints on `cp.async.cg`).
// Host-guarded `uint32_t` inner-loop byte offsets strip `IMAD.WIDE`. Zero ptxas reg-spills on sm_86 & sm_89.

#include "strata/agx/l2_hot_kernels_agx.hpp"
#include "strata/agx/env.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>

namespace strata::agx::cuda {
namespace {

// =================================================================================================
// sm_80+ PTX L2::evict_last Cache Policy Helpers (Static Read-Only Weights ONLY)
// =================================================================================================

__device__ __forceinline__ uint64_t l2_evict_last_policy() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint64_t pol = 0ull;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ uint32_t l2_ld_nc_evict_last_u32(const void* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t v = 0u;
    asm volatile("ld.global.nc.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(v)
                 : "l"(ptr), "l"(pol));
    return v;
#else
    (void) pol;
    return __ldg(reinterpret_cast<const uint32_t*>(ptr));
#endif
}

__device__ __forceinline__ uint2 l2_ld_nc_evict_last_v2_u32(const void* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint2 v;
    asm volatile("ld.global.nc.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr), "l"(pol));
    return v;
#else
    (void) pol;
    return __ldg(reinterpret_cast<const uint2*>(ptr));
#endif
}

__device__ __forceinline__ uint4 l2_ld_nc_evict_last_v4_u32(const void* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 v;
    asm volatile("ld.global.nc.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr), "l"(pol));
    return v;
#else
    (void) pol;
    return __ldg(reinterpret_cast<const uint4*>(ptr));
#endif
}

// Explicit FTZ FP32 primitives matching native_bf16.cu (--use_fast_math: --ftz=true --fmad=true).
__device__ __forceinline__ float l2h_fadd_ftz(float a, float b) {
#if defined(__CUDA_ARCH__)
    float r;
    asm("add.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
#else
    return a + b;
#endif
}

__device__ __forceinline__ float l2h_warp_sum_ftz(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = l2h_fadd_ftz(v, __shfl_xor_sync(0xffffffffu, v, off, 32));
    }
    return v;
}

int l2h_mmvf_block_size(int64_t n_in) noexcept {
    int best = 32;
    int64_t best_iterations = (n_in + 63) / 64;
    for (int candidate = 64; candidate <= 256; candidate += 32) {
        const int64_t iterations = (n_in + 2 * candidate - 1) / (2 * candidate);
        if (iterations < best_iterations) {
            best_iterations = iterations;
            best = candidate;
        }
    }
    return best;
}

__device__ __forceinline__ uint16_t l2h_f32_to_bf16_rn(float v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint16_t out;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out) : "f"(v));
    return out;
#else
    (void) v;
    return 0;
#endif
}

__device__ __forceinline__ float l2h_f32_from_bf16(uint16_t h) {
    return __uint_as_float(static_cast<uint32_t>(h) << 16);
}

bool l2hot_sm80_ok() noexcept {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    static std::atomic<int> cap[64]{};
    int c = cap[dev].load(std::memory_order_acquire);
    if (c == 0) {
        int maj = 0;
        const bool ok = (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) &&
                        (maj >= 8);
        if (!ok) (void) cudaGetLastError();
        c = ok ? 1 : -1;
        cap[dev].store(c, std::memory_order_release);
    }
    return c > 0;
}

// =================================================================================================
// 1. T-Tiled (NTILES=1, 8 tok/CTA in blockIdx.y) + Fused w_aux CTA BF16 TC Router + Aux GEMV
//    Grid = (n_out/16 + (has_aux ? 1 : 0), ceil(T/8)) -> 34/51/68 CTAs instead of 16 + 1.
//    Matches upstream `bf16_gemv_fp32_mmvf_multi_aux` (TC router + 256T aux) at literal 0-ULP.
// =================================================================================================

__global__ void __launch_bounds__(128, 6) bf16_router_aux_tc_l2hot_agx_kernel(
    const float* __restrict__ x, uint32_t ldx,
    const uint16_t* __restrict__ w, float* __restrict__ y, uint32_t ldy,
    const uint16_t* __restrict__ w_aux, float* __restrict__ y_aux, uint32_t ldy_aux,
    uint32_t n_in, uint32_t n_out, uint32_t T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr uint32_t kTileT = 8u;
    const uint32_t tid  = static_cast<uint32_t>(threadIdx.x);
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t tig  = lane & 3u;

    const uint32_t t_base = static_cast<uint32_t>(blockIdx.y) * kTileT;
    if (t_base >= T) return;
    const uint32_t t_rem = (T - t_base < kTileT) ? (T - t_base) : kTileT;

    const uint32_t r_base = static_cast<uint32_t>(blockIdx.x) * 16u;
    const uint64_t pol = l2_evict_last_policy();

    __shared__ union {
        struct {
            alignas(16) uint16_t s_x[kTileT][64];
            float s_red[4][16][kTileT];
        } tc;
        float aux_partials[kTileT][8];
    } smem;

    // CTA-uniform branch: fused w_aux CTA reproducing bf16_f32_mmvf_multi_kernel<256>'s exact 256-thread
    // ascending-pair reduction order in 2 low-register passes (tA = tid, tB = tid + 128) -> 0-ULP & 0 B ptxas reg-spills.
    if (r_base >= n_out) {
        if (w_aux == nullptr || y_aux == nullptr) return;
        const uint32_t n_pairs = n_in >> 1;
        const uint8_t* const w_aux_b = reinterpret_cast<const uint8_t*>(w_aux);
        const uint8_t* const x_b = reinterpret_cast<const uint8_t*>(x);

#pragma unroll
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            const uint32_t vt = tid + pass * 128u;
            float acc[kTileT];
#pragma unroll
            for (uint32_t k = 0u; k < kTileT; ++k) acc[k] = 0.0f;

            for (uint32_t pair = vt; pair < n_pairs; pair += 256u) {
                const uint32_t wv = l2_ld_nc_evict_last_u32(w_aux_b + (pair << 2), pol);
                const float w0 = l2h_f32_from_bf16(static_cast<uint16_t>(wv));
                const float w1 = l2h_f32_from_bf16(static_cast<uint16_t>(wv >> 16));
#pragma unroll
                for (uint32_t k = 0u; k < kTileT; ++k) {
                    if (k < t_rem) {
                        const uint32_t x_off = ((t_base + k) * ldx + (pair << 1)) << 2;
                        const float2 in = *reinterpret_cast<const float2*>(x_b + x_off);
                        // Exact non-FTZ __fmaf_rn matching native_bf16.cu:263-264 (even under --use_fast_math)
                        acc[k] = __fmaf_rn(w0, in.x, acc[k]);
                        acc[k] = __fmaf_rn(w1, in.y, acc[k]);
                    }
                }
            }
#pragma unroll
            for (uint32_t k = 0u; k < kTileT; ++k) {
                if (k < t_rem) {
                    const float ws = l2h_warp_sum_ftz(acc[k]);
                    if (lane == 0u) smem.aux_partials[k][warp + pass * 4u] = ws;
                }
            }
        }
        __syncthreads();
        if (warp == 0u) {
#pragma unroll
            for (uint32_t k = 0u; k < kTileT; ++k) {
                if (k < t_rem) {
                    const float sum = l2h_warp_sum_ftz(lane < 8u ? smem.aux_partials[k][lane] : 0.0f);
                    if (lane == 0u) y_aux[(t_base + k) * ldy_aux] = sum;
                }
            }
        }
        return;
    }

    // Router TC CTA: 16 output rows x <=8 tokens, exact mma.sync.m16n8k16 + s_red[0..3] sum.
    const uint32_t r0 = r_base + g;
    const uint32_t r1 = r_base + 8u + g;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const uint8_t* const w_b = reinterpret_cast<const uint8_t*>(w);
    const uint8_t* const x_b = reinterpret_cast<const uint8_t*>(x);
    const uint32_t wr0_off = (v0 ? (r0 * n_in) : 0u) << 1;
    const uint32_t wr1_off = (v1 ? (r1 * n_in) : 0u) << 1;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (uint32_t k0 = 0u; k0 < n_in; k0 += 64u) {
        // Cooperatively load X[t_base .. t_base+t_rem-1][k0 .. k0+63] -> BF16 in smem.tc.s_x
        for (uint32_t idx = tid; idx < kTileT * 32u; idx += 128u) {
            const uint32_t t_loc = idx >> 5;
            const uint32_t k_pair = (idx & 31u) << 1;
            if (t_loc < t_rem && (k0 + k_pair) < n_in) {
                const uint32_t x_off = ((t_base + t_loc) * ldx + k0 + k_pair) << 2;
                const float2 xv = *reinterpret_cast<const float2*>(x_b + x_off);
                smem.tc.s_x[t_loc][k_pair]      = l2h_f32_to_bf16_rn(xv.x);
                smem.tc.s_x[t_loc][k_pair + 1u] = l2h_f32_to_bf16_rn(xv.y);
            } else {
                smem.tc.s_x[t_loc][k_pair]      = 0u;
                smem.tc.s_x[t_loc][k_pair + 1u] = 0u;
            }
        }
        __syncthreads();

        const uint32_t ks = k0 + (warp << 4);
        if (ks < n_in) {
            const uint32_t k_off0 = (ks + (tig << 1)) << 1;
            const uint32_t k_off1 = (ks + 8u + (tig << 1)) << 1;
            uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
            if (v0) {
                a0 = l2_ld_nc_evict_last_u32(w_b + wr0_off + k_off0, pol);
                a2 = l2_ld_nc_evict_last_u32(w_b + wr0_off + k_off1, pol);
            }
            if (v1) {
                a1 = l2_ld_nc_evict_last_u32(w_b + wr1_off + k_off0, pol);
                a3 = l2_ld_nc_evict_last_u32(w_b + wr1_off + k_off1, pol);
            }
            const uint32_t xoff = (warp << 4) + (tig << 1);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem.tc.s_x[g][xoff]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem.tc.s_x[g][xoff + 8u]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(acc0), "+f"(acc1), "+f"(acc2), "+f"(acc3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
        __syncthreads();
    }

    const uint32_t t0 = tig << 1;
    smem.tc.s_red[warp][g][t0]           = acc0;
    smem.tc.s_red[warp][g][t0 + 1u]      = acc1;
    smem.tc.s_red[warp][8u + g][t0]      = acc2;
    smem.tc.s_red[warp][8u + g][t0 + 1u] = acc3;
    __syncthreads();

    // 16 * 8 = 128 threads -> 1 thread per output element (zero loop)
    const uint32_t r_loc = tid >> 3;
    const uint32_t t_loc = tid & 7u;
    const uint32_t r_glob = r_base + r_loc;
    if (r_glob < n_out && t_loc < t_rem) {
        float sum = l2h_fadd_ftz(smem.tc.s_red[0][r_loc][t_loc], smem.tc.s_red[1][r_loc][t_loc]);
        sum = l2h_fadd_ftz(sum, smem.tc.s_red[2][r_loc][t_loc]);
        sum = l2h_fadd_ftz(sum, smem.tc.s_red[3][r_loc][t_loc]);
        y[(t_base + t_loc) * ldy + r_glob] = sum;
    }
#else
    (void) x; (void) ldx; (void) w; (void) y; (void) ldy;
    (void) w_aux; (void) y_aux; (void) ldy_aux; (void) n_in; (void) n_out; (void) T;
#endif
}

// =================================================================================================
// 2 & 3. L2::evict_last + uint32_t-offset Shared Expert Q8_0 Swap-AB INT8 TC Kernels
//        - `sh_gu_swiglu_q8_tc_w64_l2hot_agx_kernel`: 32 rows/CTA (128T), L2::evict_last + u32
//        - `sh_down_q8_tc_w64_l2hot_agx_kernel`:      32 rows/CTA (64T, __launch_bounds__(64, 6))
//          -> 128/192/256 CTAs (100% of sm_89 even at T=9..16), half SMEM, 0-ULP.
// =================================================================================================

constexpr int kShBN        = 8;
constexpr int kShQ8B       = 34;
constexpr int kShRowChunkB = 272;
constexpr int kShXStride   = 272;

struct alignas(4) ShQ81BlockL2H {
    half2  ds;
    int8_t qs[32];
};
static_assert(sizeof(ShQ81BlockL2H) == 36, "ShQ81BlockL2H must match ggml block_q8_1");

__device__ __forceinline__ float sh_l2h_half(uint32_t bits) {
    return __half2float(__ushort_as_half(static_cast<uint16_t>(bits)));
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void sh_l2h_mma_m16n8k32(
    int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void sh_l2h_mma_q8_256(
    const uint8_t* w0, const uint8_t* w1,
    const int8_t* s_xq, const float* s_dx,
    int g, int tig, float (&acc)[4]) {
    const int t0 = 2 * tig, t1 = t0 + 1;
    const int8_t* const x_tok = s_xq + g * kShXStride + tig * 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        {
            const int b = 2 * j;
            const uint32_t* p0 = reinterpret_cast<const uint32_t*>(w0 + b * kShQ8B);
            const uint32_t* p1 = reinterpret_cast<const uint32_t*>(w1 + b * kShQ8B);
            const float dw0 = sh_l2h_half(p0[0] & 0xffffu);
            const float dw1 = sh_l2h_half(p1[0] & 0xffffu);
            const uint32_t a0 = __funnelshift_r(p0[tig], p0[tig + 1], 16);
            const uint32_t a2 = __funnelshift_r(p0[4 + tig], p0[5 + tig], 16);
            const uint32_t a1 = __funnelshift_r(p1[tig], p1[tig + 1], 16);
            const uint32_t a3 = __funnelshift_r(p1[4 + tig], p1[5 + tig], 16);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(x_tok + b * 32);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(x_tok + b * 32 + 16);
            int32_t d[4] = {0, 0, 0, 0};
            sh_l2h_mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
            const float dx0 = s_dx[t0 * 8 + b];
            const float dx1 = s_dx[t1 * 8 + b];
            acc[0] = fmaf(dw0 * dx0, static_cast<float>(d[0]), acc[0]);
            acc[1] = fmaf(dw0 * dx1, static_cast<float>(d[1]), acc[1]);
            acc[2] = fmaf(dw1 * dx0, static_cast<float>(d[2]), acc[2]);
            acc[3] = fmaf(dw1 * dx1, static_cast<float>(d[3]), acc[3]);
        }
        {
            const int b = 2 * j + 1;
            const uint32_t* p0 = reinterpret_cast<const uint32_t*>(w0 + b * kShQ8B - 2);
            const uint32_t* p1 = reinterpret_cast<const uint32_t*>(w1 + b * kShQ8B - 2);
            const float dw0 = sh_l2h_half(p0[0] >> 16);
            const float dw1 = sh_l2h_half(p1[0] >> 16);
            const uint32_t a0 = p0[1 + tig];
            const uint32_t a2 = p0[5 + tig];
            const uint32_t a1 = p1[1 + tig];
            const uint32_t a3 = p1[5 + tig];
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(x_tok + b * 32);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(x_tok + b * 32 + 16);
            int32_t d[4] = {0, 0, 0, 0};
            sh_l2h_mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
            const float dx0 = s_dx[t0 * 8 + b];
            const float dx1 = s_dx[t1 * 8 + b];
            acc[0] = fmaf(dw0 * dx0, static_cast<float>(d[0]), acc[0]);
            acc[1] = fmaf(dw0 * dx1, static_cast<float>(d[1]), acc[1]);
            acc[2] = fmaf(dw1 * dx0, static_cast<float>(d[2]), acc[2]);
            acc[3] = fmaf(dw1 * dx1, static_cast<float>(d[3]), acc[3]);
        }
    }
}
#endif

__global__ void __launch_bounds__(128, 4) sh_gu_swiglu_q8_tc_w64_l2hot_agx_kernel(
    const uint8_t* w_gate_,
    const uint8_t* w_up_,
    const ShQ81BlockL2H* x_,
    ShQ81BlockL2H* hq_,
    const float* x_f32_,
    const uint16_t* gate_inp_bf16_,
    float* g_out_,
    uint32_t n_embd,
    uint32_t n_ff,
    uint32_t n_tok) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    strata::kernels::pdl_wait();
    const uint8_t* STRATA_PDL_RESTRICT w_gate = w_gate_;
    const uint8_t* STRATA_PDL_RESTRICT w_up = w_up_;
    const ShQ81BlockL2H* STRATA_PDL_RESTRICT X = x_;
    ShQ81BlockL2H* STRATA_PDL_RESTRICT hq = hq_;
    const float* STRATA_PDL_RESTRICT x_f32 = x_f32_;
    const uint16_t* STRATA_PDL_RESTRICT gate_inp_bf16 = gate_inp_bf16_;
    float* STRATA_PDL_RESTRICT g_out = g_out_;

    __shared__ union {
        alignas(16) uint8_t sw[64 * kShRowChunkB];
        struct {
            float gate[kShBN][32];
            float up[kShBN][32];
        } epi;
    } u;
    __shared__ alignas(16) int8_t s_xq[kShBN * kShXStride];
    __shared__ alignas(16) float s_dx[kShBN * 8];

    const uint32_t tid  = static_cast<uint32_t>(threadIdx.x);
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const int g         = static_cast<int>(lane >> 2);
    const int tig       = static_cast<int>(lane & 3u);

    const uint32_t m_tile  = static_cast<uint32_t>(blockIdx.x);
    const uint32_t m_tiles = n_ff >> 5;
    const uint32_t t_base  = static_cast<uint32_t>(blockIdx.y) * static_cast<uint32_t>(kShBN);
    if (t_base >= n_tok) {
        strata::kernels::pdl_trigger();
        return;
    }
    const uint32_t r_cnt = (n_tok - t_base < static_cast<uint32_t>(kShBN))
                               ? (n_tok - t_base)
                               : static_cast<uint32_t>(kShBN);
    const uint64_t pol = l2_evict_last_policy();

    // Optional fused BF16 scalar gate (L2::evict_last on gate_inp_bf16)
    if (m_tile == m_tiles) {
        const uint32_t tk0 = warp;
        const uint32_t tk1 = warp + 4u;
        float sum0 = 0.0f, sum1 = 0.0f;
        const uint32_t n_vec4 = n_embd >> 2;
        const uint8_t* const w4_b = reinterpret_cast<const uint8_t*>(gate_inp_bf16);
        const float4* const x0 = (tk0 < r_cnt) ? reinterpret_cast<const float4*>(x_f32 + (t_base + tk0) * n_embd) : nullptr;
        const float4* const x1 = (tk1 < r_cnt) ? reinterpret_cast<const float4*>(x_f32 + (t_base + tk1) * n_embd) : nullptr;
        for (uint32_t k4 = lane; k4 < n_vec4; k4 += 32u) {
            const uint2 wb = l2_ld_nc_evict_last_v2_u32(w4_b + (k4 << 3), pol);
            const float w0 = strata::kernels::f32_from_bf16(static_cast<uint16_t>(wb.x & 0xffffu));
            const float w1 = strata::kernels::f32_from_bf16(static_cast<uint16_t>(wb.x >> 16));
            const float w2 = strata::kernels::f32_from_bf16(static_cast<uint16_t>(wb.y & 0xffffu));
            const float w3 = strata::kernels::f32_from_bf16(static_cast<uint16_t>(wb.y >> 16));
            if (x0 != nullptr) {
                const float4 vx = x0[k4];
                sum0 = fmaf(vx.x, w0, sum0);
                sum0 = fmaf(vx.y, w1, sum0);
                sum0 = fmaf(vx.z, w2, sum0);
                sum0 = fmaf(vx.w, w3, sum0);
            }
            if (x1 != nullptr) {
                const float4 vx = x1[k4];
                sum1 = fmaf(vx.x, w0, sum1);
                sum1 = fmaf(vx.y, w1, sum1);
                sum1 = fmaf(vx.z, w2, sum1);
                sum1 = fmaf(vx.w, w3, sum1);
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            sum0 += __shfl_xor_sync(0xffffffffu, sum0, o);
            sum1 += __shfl_xor_sync(0xffffffffu, sum1, o);
        }
        strata::kernels::pdl_trigger();
        if (lane == 0u) {
            if (tk0 < r_cnt) g_out[t_base + tk0] = sum0;
            if (tk1 < r_cnt) g_out[t_base + tk1] = sum1;
        }
        return;
    }

    const uint32_t n_chunks  = n_embd >> 8;
    const uint32_t nb_x      = n_embd >> 5;
    const uint32_t row_bytes = nb_x * static_cast<uint32_t>(kShQ8B);
    const uint32_t m0        = m_tile << 5;
    const uint8_t* const wg_base = w_gate + m0 * row_bytes;
    const uint8_t* const wu_base = w_up + m0 * row_bytes;
    const uint8_t* const w_base  = (warp < 2u) ? wg_base : wu_base;
    const uint32_t r0            = (warp & 1u) << 4;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t kc = 0u; kc < n_chunks; ++kc) {
        if (tid < 64u) {
            const uint32_t tk = tid >> 3;
            const uint32_t b8 = tid & 7u;
            uint32_t* dq = reinterpret_cast<uint32_t*>(s_xq + tk * static_cast<uint32_t>(kShXStride) + (b8 << 5));
            if (tk < r_cnt) {
                const ShQ81BlockL2H* xb = X + (t_base + tk) * nb_x + (kc << 3) + b8;
                s_dx[tid] = __low2float(xb->ds);
                const uint32_t* sq = reinterpret_cast<const uint32_t*>(xb->qs);
#pragma unroll
                for (int q = 0; q < 8; ++q) dq[q] = sq[q];
            } else {
                s_dx[tid] = 0.0f;
                uint4* dq4 = reinterpret_cast<uint4*>(dq);
                dq4[0] = make_uint4(0u, 0u, 0u, 0u);
                dq4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (lane < 17u) {
            const uint32_t k_off = kc * static_cast<uint32_t>(kShRowChunkB) + (lane << 4);
            uint32_t g_off = r0 * row_bytes + k_off;
            uint32_t s_off = (warp << 4) * static_cast<uint32_t>(kShRowChunkB) + (lane << 4);
#pragma unroll 4
            for (uint32_t i = 0u; i < 16u; ++i) {
                *reinterpret_cast<uint4*>(u.sw + s_off) = l2_ld_nc_evict_last_v4_u32(w_base + g_off, pol);
                g_off += row_bytes;
                s_off += static_cast<uint32_t>(kShRowChunkB);
            }
        }
        __syncthreads();

        const uint32_t wr0 = (warp << 4) + static_cast<uint32_t>(g);
        const uint32_t wr1 = wr0 + 8u;
        sh_l2h_mma_q8_256(u.sw + wr0 * static_cast<uint32_t>(kShRowChunkB),
                          u.sw + wr1 * static_cast<uint32_t>(kShRowChunkB),
                          s_xq, s_dx, g, tig, acc);
        __syncthreads();
    }

    strata::kernels::pdl_trigger();

    const bool is_up = (warp >= 2u);
    const uint32_t lr0 = ((warp & 1u) << 4) + static_cast<uint32_t>(g);
    const uint32_t lr1 = lr0 + 8u;
    const uint32_t t0 = static_cast<uint32_t>(2 * tig), t1 = t0 + 1u;
    float (*dst_mat)[32] = is_up ? u.epi.up : u.epi.gate;
    if (t0 < r_cnt) { dst_mat[t0][lr0] = acc[0]; dst_mat[t0][lr1] = acc[2]; }
    if (t1 < r_cnt) { dst_mat[t1][lr0] = acc[1]; dst_mat[t1][lr1] = acc[3]; }
    __syncthreads();

    for (uint32_t t = warp; t < r_cnt; t += 4u) {
        const float gi = u.epi.gate[t][lane];
        const float xi = __fmul_rn(__fdividef(gi, __fadd_rn(1.0f, __expf(-gi))), u.epi.up[t][lane]);
        float amax = fabsf(xi), sum = xi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            sum += __shfl_xor_sync(0xffffffffu, sum, o);
        }
        const float d = strata::kernels::q8_1_finite(__fdividef(amax, 127.0f));
        const int8_t q = strata::kernels::q8_1_quant(xi, d, amax);
        ShQ81BlockL2H* out_b = hq + (t_base + t) * m_tiles + m_tile;
        out_b->qs[lane] = q;
        if (lane == 0u) out_b->ds = strata::kernels::q8_1_ds(d, sum);
    }
#else
    (void) w_gate_; (void) w_up_; (void) x_; (void) hq_;
    (void) x_f32_; (void) gate_inp_bf16_; (void) g_out_;
    (void) n_embd; (void) n_ff; (void) n_tok;
#endif
}

// 128-SM Saturated Stage 2: 32 output rows/CTA (2 warps = 64T, __launch_bounds__(64, 6)),
// 128/192/256 CTAs (100% of sm_89 even at T=9..16), half SMEM (11.1 KiB), L2::evict_last + uint32_t offsets.
__global__ void __launch_bounds__(64, 6) sh_down_q8_tc_w64_l2hot_agx_kernel(
    const uint8_t* w_down_,
    const ShQ81BlockL2H* hq_,
    const float* g_in_,
    float* out_,
    uint32_t n_ff,
    uint32_t n_embd,
    uint32_t n_tok) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    strata::kernels::pdl_wait();
    const uint8_t* STRATA_PDL_RESTRICT w_down = w_down_;
    const ShQ81BlockL2H* STRATA_PDL_RESTRICT hq = hq_;
    const float* STRATA_PDL_RESTRICT g_in = g_in_;
    float* STRATA_PDL_RESTRICT out = out_;

    __shared__ union {
        alignas(16) uint8_t sw[32 * kShRowChunkB];           //  8,704 B
        alignas(16) float sout[kShBN][32];                   //  1,024 B
    } u;
    __shared__ alignas(16) int8_t s_xq[kShBN * kShXStride];  //  2,176 B
    __shared__ alignas(16) float s_dx[kShBN * 8];            //    256 B

    const uint32_t tid  = static_cast<uint32_t>(threadIdx.x);
    const uint32_t warp = tid >> 5;   // 0..1 -> 32 output rows
    const uint32_t lane = tid & 31u;
    const int g         = static_cast<int>(lane >> 2);
    const int tig       = static_cast<int>(lane & 3u);

    const uint32_t m_tile = static_cast<uint32_t>(blockIdx.x);  // 0 .. n_embd/32 - 1
    const uint32_t t_base = static_cast<uint32_t>(blockIdx.y) * static_cast<uint32_t>(kShBN);
    if (t_base >= n_tok) {
        strata::kernels::pdl_trigger();
        return;
    }
    const uint32_t r_cnt = (n_tok - t_base < static_cast<uint32_t>(kShBN))
                               ? (n_tok - t_base)
                               : static_cast<uint32_t>(kShBN);
    const uint64_t pol = l2_evict_last_policy();

    const uint32_t n_chunks  = n_ff >> 8;
    const uint32_t nb_h      = n_ff >> 5;
    const uint32_t row_bytes = nb_h * static_cast<uint32_t>(kShQ8B);
    const uint32_t m0        = m_tile << 5;
    const uint8_t* const wd_base = w_down + m0 * row_bytes;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t kc = 0u; kc < n_chunks; ++kc) {
        // All 64 threads load 64 Q8_1 blocks (8 tokens x 8 blocks) with zero idle threads.
        {
            const uint32_t tk = tid >> 3;
            const uint32_t b8 = tid & 7u;
            uint32_t* dq = reinterpret_cast<uint32_t*>(s_xq + tk * static_cast<uint32_t>(kShXStride) + (b8 << 5));
            if (tk < r_cnt) {
                const ShQ81BlockL2H* hb = hq + (t_base + tk) * nb_h + (kc << 3) + b8;
                s_dx[tid] = __low2float(hb->ds);
                const uint32_t* sq = reinterpret_cast<const uint32_t*>(hb->qs);
#pragma unroll
                for (int q = 0; q < 8; ++q) dq[q] = sq[q];
            } else {
                s_dx[tid] = 0.0f;
                uint4* dq4 = reinterpret_cast<uint4*>(dq);
                dq4[0] = make_uint4(0u, 0u, 0u, 0u);
                dq4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (lane < 17u) {
            const uint32_t r0 = warp << 4;
            const uint32_t k_off = kc * static_cast<uint32_t>(kShRowChunkB) + (lane << 4);
            uint32_t g_off = r0 * row_bytes + k_off;
            uint32_t s_off = r0 * static_cast<uint32_t>(kShRowChunkB) + (lane << 4);
#pragma unroll 4
            for (uint32_t i = 0u; i < 16u; ++i) {
                *reinterpret_cast<uint4*>(u.sw + s_off) = l2_ld_nc_evict_last_v4_u32(wd_base + g_off, pol);
                g_off += row_bytes;
                s_off += static_cast<uint32_t>(kShRowChunkB);
            }
        }
        __syncthreads();

        const uint32_t wr0 = (warp << 4) + static_cast<uint32_t>(g);
        const uint32_t wr1 = wr0 + 8u;
        sh_l2h_mma_q8_256(u.sw + wr0 * static_cast<uint32_t>(kShRowChunkB),
                          u.sw + wr1 * static_cast<uint32_t>(kShRowChunkB),
                          s_xq, s_dx, g, tig, acc);
        __syncthreads();
    }

    strata::kernels::pdl_trigger();

    const uint32_t lr0 = (warp << 4) + static_cast<uint32_t>(g);
    const uint32_t lr1 = lr0 + 8u;
    const uint32_t t0 = static_cast<uint32_t>(2 * tig), t1 = t0 + 1u;
    if (t0 < r_cnt) { u.sout[t0][lr0] = acc[0]; u.sout[t0][lr1] = acc[2]; }
    if (t1 < r_cnt) { u.sout[t1][lr0] = acc[1]; u.sout[t1][lr1] = acc[3]; }
    __syncthreads();

    // 64 threads = 8 rows x 8 float4 stores (32 floats/row) in one coalesced pass.
    const uint32_t r = tid >> 3;
    const uint32_t c = (tid & 7u) << 2;
    if (r < r_cnt) {
        float4 v = *reinterpret_cast<const float4*>(&u.sout[r][c]);
        if (g_in != nullptr) {
            const float gt = __fdividef(1.0f, 1.0f + __expf(-g_in[t_base + r]));
            v.x *= gt;
            v.y *= gt;
            v.z *= gt;
            v.w *= gt;
        }
        *reinterpret_cast<float4*>(out + (t_base + r) * n_embd + m0 + c) = v;
    }
#else
    (void) w_down_; (void) hq_; (void) g_in_; (void) out_; (void) n_ff; (void) n_embd; (void) n_tok;
#endif
}

// =================================================================================================
// 4. L2::evict_last + uint32_t-offset 65-CTA Fused Router GEMV (+ aux) + Top-8 (+ Plan) (T=1,5..8)
// =================================================================================================

__device__ __forceinline__ float rf_l2h_warp_sum(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) v += __shfl_xor_sync(0xffffffffu, v, mask, 32);
    return v;
}

__device__ __forceinline__ float rf_l2h_fast_ftz(float v) {
#if defined(__CUDA_ARCH__)
    float r;
    asm("add.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(v), "f"(0.0f));
    return r;
#else
    return (fabsf(v) < 1.175494351e-38f) ? 0.0f : v;
#endif
}

__device__ __forceinline__ float rf_l2h_fast_sub_ftz(float a, float b) {
#if defined(__CUDA_ARCH__)
    float r;
    asm("sub.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
#else
    return rf_l2h_fast_ftz(a - b);
#endif
}

__device__ __forceinline__ float rf_l2h_fast_div_ftz(float a, float b) {
#if defined(__CUDA_ARCH__)
    float r;
    asm("div.full.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
#else
    return a / b;
#endif
}

template <bool FAST_MATH>
__device__ __forceinline__ int32_t topk_256x8_warp_cg_l2h(const float* STRATA_PDL_RESTRICT logits,
                                                          int32_t* STRATA_PDL_RESTRICT ids,
                                                          float* STRATA_PDL_RESTRICT weights,
                                                          int lane) {
    float values[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float v = __ldcg(logits + lane + i * 32);
        values[i] = __isnanf(v) ? -3.402823466e+38f : (FAST_MATH ? rf_l2h_fast_ftz(v) : v);
    }
    float sel_logit = -3.402823466e+38f;
    float top0_logit = -3.402823466e+38f;
    int32_t sel_eid = -1;
#pragma unroll
    for (int rank = 0; rank < 8; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < 8; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        if (rank == 0) top0_logit = best;
        if ((expert & 31) == lane) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (lane + i * 32 == expert) values[i] = -INFINITY;
            }
        }
        if (rank == lane) { sel_logit = best; sel_eid = expert; }
    }
    const float w_raw = (lane < 8)
        ? (FAST_MATH ? __expf(rf_l2h_fast_sub_ftz(sel_logit, top0_logit)) : expf(sel_logit - top0_logit))
        : 0.0f;
    float selected_sum = w_raw;
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) selected_sum += __shfl_xor_sync(0xffffffffu, selected_sum, mask, 32);
    selected_sum = fmaxf(selected_sum, 6.103515625e-5f);
    if (lane < 8) {
        ids[lane] = sel_eid;
        weights[lane] = FAST_MATH ? rf_l2h_fast_div_ftz(w_raw, selected_sum) : (w_raw / selected_sum);
    }
    return sel_eid;
}

template <int NT, int R, bool PLAN, bool FAST_MATH>
__global__ void __launch_bounds__(256) router_gemv_and_plan_256x8_l2hot_agx_kernel(
    const float* x_, uint32_t ldx,
    const uint16_t* w_, float* y_, uint32_t ldy,
    const uint16_t* w_aux_, float* y_aux_, uint32_t ldy_aux,
    int32_t* ids_, float* weights_,
    const int32_t* res_, const uint8_t* cache_base,
    const unsigned long long* slot_off, long long blob,
    int32_t* pl_, long long capx, volatile uint32_t* plan_err,
    uint32_t* ctr_) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    static_assert(NT == 1 || (NT >= 5 && NT <= 8), "router_gemv_and_plan_256x8_l2hot: NT in {1, 5..8}");
    static_assert(R == 4, "router_gemv_and_plan_256x8_l2hot: R=4 (65 CTAs)");

    const float* STRATA_PDL_RESTRICT x = x_;
    const uint8_t* __restrict__ w_b = reinterpret_cast<const uint8_t*>(w_);
    float* STRATA_PDL_RESTRICT y = y_;
    const uint8_t* __restrict__ w_aux_b = reinterpret_cast<const uint8_t*>(w_aux_);
    float* STRATA_PDL_RESTRICT y_aux = y_aux_;

    struct PlanSmem {
        int32_t s_ids[64];
        int32_t s_first[256];
        uint32_t s_mask[64][2];
        int32_t s_grp_start[64];
        int32_t s_w0_tot;
        int32_t s_err;
    };
    union SharedBuf {
        float partials[R][NT][8];
        PlanSmem plan;
    };
    __shared__ SharedBuf smem;
    __shared__ int is_last;

    const uint32_t t    = static_cast<uint32_t>(threadIdx.x);
    const uint32_t lane = t & 31u;
    const uint32_t warp = t >> 5;
    constexpr uint32_t kRouterCtas = 256u / static_cast<uint32_t>(R);
    const bool is_aux = (static_cast<uint32_t>(blockIdx.x) >= kRouterCtas);
    const uint64_t pol = l2_evict_last_policy();

    // Phase 1: Exact 0-ULP BF16 GEMV with L2::evict_last on static weights + uint32_t offsets
    {
        if (is_aux) {
            uint32_t wv[4];
#pragma unroll
            for (uint32_t qq = 0u; qq < 4u; ++qq) {
                wv[qq] = l2_ld_nc_evict_last_u32(w_aux_b + ((t + qq * 256u) << 2), pol);
            }
            strata::kernels::pdl_wait();
            float acc[NT];
#pragma unroll
            for (int k = 0; k < NT; ++k) acc[k] = 0.0f;
            const uint8_t* const x_b = reinterpret_cast<const uint8_t*>(x);
#pragma unroll
            for (uint32_t qq = 0u; qq < 4u; ++qq) {
                const float w0 = l2h_f32_from_bf16(static_cast<uint16_t>(wv[qq]));
                const float w1 = l2h_f32_from_bf16(static_cast<uint16_t>(wv[qq] >> 16));
                const uint32_t col_b = (t + qq * 256u) << 3;
#pragma unroll
                for (uint32_t k = 0u; k < static_cast<uint32_t>(NT); ++k) {
                    const float2 in = *reinterpret_cast<const float2*>(x_b + ((k * ldx) << 2) + col_b);
                    acc[k] = __fmaf_rn(w0, in.x, acc[k]);
                    acc[k] = __fmaf_rn(w1, in.y, acc[k]);
                }
            }
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                const float s = rf_l2h_warp_sum(acc[k]);
                if (lane == 0u) smem.partials[0][k][warp] = s;
            }
            __syncthreads();
            if (warp == 0u) {
#pragma unroll
                for (int k = 0; k < NT; ++k) {
                    const float s = rf_l2h_warp_sum(lane < 8u ? smem.partials[0][k][lane] : 0.0f);
                    if (lane == 0u) y_aux[static_cast<uint32_t>(k) * ldy_aux] = s;
                }
            }
        } else {
            const uint32_t row0 = static_cast<uint32_t>(blockIdx.x) * static_cast<uint32_t>(R);
            uint32_t wv[R][4];
#pragma unroll
            for (uint32_t r = 0u; r < static_cast<uint32_t>(R); ++r) {
                const uint32_t row_b = (row0 + r) * 4096u;  // 2048 bf16 = 4096 B
#pragma unroll
                for (uint32_t qq = 0u; qq < 4u; ++qq) {
                    wv[r][qq] = l2_ld_nc_evict_last_u32(w_b + row_b + ((t + qq * 256u) << 2), pol);
                }
            }
            strata::kernels::pdl_wait();
            float acc[R][NT];
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int k = 0; k < NT; ++k) acc[r][k] = 0.0f;
            const uint8_t* const x_b = reinterpret_cast<const uint8_t*>(x);
#pragma unroll
            for (uint32_t qq = 0u; qq < 4u; ++qq) {
                const uint32_t col_b = (t + qq * 256u) << 3;
#pragma unroll
                for (uint32_t k = 0u; k < static_cast<uint32_t>(NT); ++k) {
                    const float2 in = *reinterpret_cast<const float2*>(x_b + ((k * ldx) << 2) + col_b);
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const float w0 = l2h_f32_from_bf16(static_cast<uint16_t>(wv[r][qq]));
                        const float w1 = l2h_f32_from_bf16(static_cast<uint16_t>(wv[r][qq] >> 16));
                        acc[r][k] = __fmaf_rn(w0, in.x, acc[r][k]);
                        acc[r][k] = __fmaf_rn(w1, in.y, acc[r][k]);
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
#pragma unroll
                for (int k = 0; k < NT; ++k) {
                    const float s = rf_l2h_warp_sum(acc[r][k]);
                    if (lane == 0u) smem.partials[r][k][warp] = s;
                }
            }
            __syncthreads();
            if (warp < static_cast<uint32_t>(R)) {
#pragma unroll
                for (int k = 0; k < NT; ++k) {
                    const float s = rf_l2h_warp_sum(lane < 8u ? smem.partials[warp][k][lane] : 0.0f);
                    if (lane == 0u) y[static_cast<uint32_t>(k) * ldy + row0 + warp] = s;
                }
            }
        }
    }

    __threadfence();
    __syncthreads();
    if (t == 0u) {
        is_last = (atomicAdd(ctr_, 1u) == (gridDim.x - 1u)) ? 1 : 0;
    }
    __syncthreads();
    if (!is_last) {
        strata::kernels::pdl_trigger();
        return;
    }
    if (t == 0u) atomicExch(ctr_, 0u);
    __threadfence();
    strata::kernels::pdl_trigger();

    int32_t* STRATA_PDL_RESTRICT ids = ids_;
    float* STRATA_PDL_RESTRICT weights = weights_;

    if constexpr (!PLAN) {
        (void) res_; (void) cache_base; (void) slot_off; (void) blob;
        (void) pl_; (void) capx; (void) plan_err;
        if (warp < static_cast<uint32_t>(NT)) {
            topk_256x8_warp_cg_l2h<FAST_MATH>(y + warp * ldy, ids + warp * 8u,
                                              weights + warp * 8u, static_cast<int>(lane));
        }
        return;
    } else {
        const int32_t* STRATA_PDL_RESTRICT res = res_;
        int32_t* STRATA_PDL_RESTRICT pl = pl_;
        int32_t* counts = pl;
        int32_t* start = pl + 4;
        int32_t* dst = start + capx + 1;
        int32_t* tok = dst + capx;
        const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
        unsigned long long* ptr = reinterpret_cast<unsigned long long*>(pl + ptr_off);
        int32_t* start2 = pl + ptr_off + 4 * capx;

        if constexpr (NT == 1) {
            if (warp != 0u) return;
            const int32_t eid = topk_256x8_warp_cg_l2h<FAST_MATH>(y, ids, weights, static_cast<int>(lane));
            const int32_t slot = (lane < 8u && eid >= 0 && eid < 256) ? res[eid] : -1;
            if (__any_sync(0xffffffffu, lane < 8u && slot < 0)) {
                if (lane == 0u) {
                    pl[0] = 0; pl[1] = 0; pl[2] = 0;
                    if (plan_err != nullptr) { *plan_err = 1u; __threadfence_system(); }
                }
                return;
            }
            if (lane < 8u) {
                ptr[lane] = reinterpret_cast<unsigned long long>(
                    cache_base + (slot_off ? static_cast<size_t>(slot_off[slot]) : static_cast<size_t>(slot) * static_cast<size_t>(blob)));
                start[lane] = static_cast<int32_t>(lane);
                dst[lane] = static_cast<int32_t>(lane);
                tok[lane] = 0;
            }
            if (lane == 0u) {
                start[8] = 8;
                start2[0] = 8;
                counts[0] = 8;
                counts[1] = 8;
                counts[2] = 0;
            }
            return;
        } else {
            smem.plan.s_first[t] = 64;
            if (t < 64u) {
                smem.plan.s_mask[t][0] = 0u;
                smem.plan.s_mask[t][1] = 0u;
            }
            if (t == 0u) smem.plan.s_err = 0;

            if (warp < static_cast<uint32_t>(NT)) {
                const int32_t sel_eid = topk_256x8_warp_cg_l2h<FAST_MATH>(
                    y + warp * ldy, ids + warp * 8u, weights + warp * 8u, static_cast<int>(lane));
                if (lane < 8u) smem.plan.s_ids[warp * 8u + lane] = sel_eid;
            }
            __syncthreads();

            constexpr uint32_t n = static_cast<uint32_t>(NT) * 8u;
            int32_t eid = -1;
            int32_t slot = -1;
            if (t < n) {
                eid = smem.plan.s_ids[t];
                slot = (eid >= 0 && eid < 256) ? res[eid] : -1;
                if (slot < 0) atomicExch(&smem.plan.s_err, 1);
                else atomicMin(&smem.plan.s_first[eid], static_cast<int32_t>(t));
            }
            __syncthreads();
            if (smem.plan.s_err != 0) {
                if (t == 0u) {
                    pl[0] = 0; pl[1] = 0; pl[2] = 0;
                    if (plan_err != nullptr) { *plan_err = 1u; __threadfence_system(); }
                }
                return;
            }

            int32_t f = -1;
            if (t < n) {
                f = smem.plan.s_first[eid];
                atomicOr(&smem.plan.s_mask[f][t >> 5], 1u << (t & 31u));
            }
            __syncthreads();

            int my_pack = 0;
            int pref = 0;
            if (t < 64u) {
                const bool is_first = (t < n) && (f == static_cast<int32_t>(t));
                const int cnt = is_first ? (__popc(smem.plan.s_mask[t][0]) + __popc(smem.plan.s_mask[t][1])) : 0;
                my_pack = is_first ? ((cnt << 16) | 1) : 0;
                pref = my_pack;
#pragma unroll
                for (int d = 1; d < 32; d <<= 1) {
                    const int up = __shfl_up_sync(0xffffffffu, pref, d);
                    if (static_cast<int>(lane) >= d) pref += up;
                }
                if (t == 31u) smem.plan.s_w0_tot = pref;
            }
            __syncthreads();

            if (t < 64u) {
                if (warp == 1u) pref += smem.plan.s_w0_tot;
                const int excl = pref - my_pack;
                if (t < n && f == static_cast<int32_t>(t)) {
                    const int grp_idx = excl & 0xffff;
                    const int ent_start = excl >> 16;
                    smem.plan.s_grp_start[t] = ent_start;
                    ptr[grp_idx] = reinterpret_cast<unsigned long long>(
                        cache_base + (slot_off ? static_cast<size_t>(slot_off[slot]) : static_cast<size_t>(slot) * static_cast<size_t>(blob)));
                    start[grp_idx] = ent_start;
                }
                if (t == 63u) {
                    const int n_grp = pref & 0xffff;
                    start[n_grp] = static_cast<int32_t>(n);
                    start2[0] = static_cast<int32_t>(n);
                    counts[0] = n_grp;
                    counts[1] = static_cast<int32_t>(n);
                    counts[2] = 0;
                }
            }
            __syncthreads();

            if (t < n) {
                const uint32_t m0 = smem.plan.s_mask[f][0];
                const uint32_t m1 = smem.plan.s_mask[f][1];
                const int rank_in_grp = (t < 32u) ? __popc(m0 & ((1u << lane) - 1u))
                                                  : (__popc(m0) + __popc(m1 & ((1u << lane) - 1u)));
                const int out_idx = smem.plan.s_grp_start[f] + rank_in_grp;
                dst[out_idx] = static_cast<int32_t>(t);
                tok[out_idx] = static_cast<int32_t>(t >> 3);
            }
        }
    }
#else
    (void) x_; (void) ldx; (void) w_; (void) y_; (void) ldy;
    (void) w_aux_; (void) y_aux_; (void) ldy_aux;
    (void) ids_; (void) weights_; (void) res_; (void) cache_base;
    (void) slot_off; (void) blob; (void) pl_; (void) capx; (void) plan_err; (void) ctr_;
#endif
}

}  // namespace

// =================================================================================================
// Host Dispatch Wrappers (All Gated by STRATA_L2_EVICT_LAST_HOT=1 + Host uint32_t Byte Guards)
// =================================================================================================

bool try_bf16_router_aux_tc_l2hot_agx(
    const float* x, int64_t ldx,
    const uint16_t* w, float* y, int64_t ldy,
    const uint16_t* w_aux, float* y_aux, int64_t ldy_aux,
    int64_t n_in, int64_t n_out, int n_tok, void* stream) noexcept {
    if (!env().l2_evict_last_hot || !l2hot_sm80_ok()) return false;
    if (stream == nullptr || x == nullptr || w == nullptr || y == nullptr) return false;
    if (n_tok < 9 || n_in < 512 || (n_in % 64) != 0 || n_out < 64 || (n_out % 16) != 0) return false;
    if (ldx < n_in || (ldx & 1) != 0 || ldy < n_out) return false;
    if ((reinterpret_cast<uintptr_t>(x) & 7u) != 0u || (reinterpret_cast<uintptr_t>(w) & 3u) != 0u) return false;
    const bool has_aux = (w_aux != nullptr && y_aux != nullptr);
    if (has_aux && ((reinterpret_cast<uintptr_t>(w_aux) & 3u) != 0u || ldy_aux <= 0 ||
                    l2h_mmvf_block_size(n_in) != 256)) {
        return false;
    }

    // Single host-side uint32_t byte-offset overflow guard (< 2 GiB)
    constexpr uint64_t kMaxU32Bytes = (1ull << 31);
    const uint64_t w_bytes = static_cast<uint64_t>(n_out) * static_cast<uint64_t>(n_in) * 2ull;
    const uint64_t x_bytes = static_cast<uint64_t>(n_tok) * static_cast<uint64_t>(ldx) * 4ull;
    const uint64_t y_bytes = static_cast<uint64_t>(n_tok) * static_cast<uint64_t>(ldy) * 4ull;
    const uint64_t ya_bytes = has_aux ? (static_cast<uint64_t>(n_tok) * static_cast<uint64_t>(ldy_aux) * 4ull) : 0ull;
    if (w_bytes >= kMaxU32Bytes || x_bytes >= kMaxU32Bytes || y_bytes >= kMaxU32Bytes || ya_bytes >= kMaxU32Bytes) {
        return false;
    }

    const unsigned gx = static_cast<unsigned>(n_out / 16) + (has_aux ? 1u : 0u);
    const unsigned gy = static_cast<unsigned>((n_tok + 7) / 8);
    bf16_router_aux_tc_l2hot_agx_kernel<<<dim3(gx, gy), dim3(128u), 0, static_cast<cudaStream_t>(stream)>>>(
        x, static_cast<uint32_t>(ldx),
        w, y, static_cast<uint32_t>(ldy),
        has_aux ? w_aux : nullptr, has_aux ? y_aux : nullptr, has_aux ? static_cast<uint32_t>(ldy_aux) : 0u,
        static_cast<uint32_t>(n_in), static_cast<uint32_t>(n_out), static_cast<uint32_t>(n_tok));
    const bool ok = cudaGetLastError() == cudaSuccess;
    if (ok) {
        static std::atomic<bool> s_logged_l2hot{false};
        if (!s_logged_l2hot.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr, "[strata-agx] l2_evict_last_hot: active\n");
        }
    }
    return ok;
}

bool try_sh_w64_tc_l2hot_agx(
    const uint8_t* w_gate, const uint8_t* w_up, const uint8_t* w_down,
    const void* x_q8_1, void* hq_dst,
    const float* x_f32, const uint16_t* gate_inp_bf16, float* g_out, float* out,
    int n_embd, int n_ff, int n_tok, bool do_gate, void* stream) noexcept {
    if (!env().l2_evict_last_hot || !l2hot_sm80_ok()) return false;
    if (stream == nullptr || w_gate == nullptr || w_up == nullptr || w_down == nullptr ||
        x_q8_1 == nullptr || hq_dst == nullptr || out == nullptr) {
        return false;
    }
    if (n_tok <= 0 || n_embd <= 0 || n_ff <= 0 || (n_embd % 256) != 0 || (n_ff % 256) != 0) return false;
    if (do_gate && (x_f32 == nullptr || gate_inp_bf16 == nullptr || g_out == nullptr)) return false;
    if ((reinterpret_cast<uintptr_t>(w_gate) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(w_up) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(w_down) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(out) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(x_q8_1) & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(hq_dst) & 3u) != 0u) {
        return false;
    }
    if (do_gate &&
        ((reinterpret_cast<uintptr_t>(x_f32) & 15u) != 0u ||
         (reinterpret_cast<uintptr_t>(gate_inp_bf16) & 7u) != 0u ||
         (reinterpret_cast<uintptr_t>(g_out) & 3u) != 0u)) {
        return false;
    }

    // Single host-side uint32_t byte-offset guard (< 2 GiB)
    constexpr uint64_t kMaxU32Bytes = (1ull << 31);
    const uint64_t gu_w_bytes = static_cast<uint64_t>(n_ff) * static_cast<uint64_t>(n_embd >> 5) * 34ull;
    const uint64_t dn_w_bytes = static_cast<uint64_t>(n_embd) * static_cast<uint64_t>(n_ff >> 5) * 34ull;
    const uint64_t x_bytes    = static_cast<uint64_t>(n_tok) * static_cast<uint64_t>(n_embd) * 4ull;
    if (gu_w_bytes >= kMaxU32Bytes || dn_w_bytes >= kMaxU32Bytes || x_bytes >= kMaxU32Bytes) return false;

    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const unsigned nt_tiles = static_cast<unsigned>((n_tok + kShBN - 1) / kShBN);
    const dim3 g_gu(static_cast<unsigned>(n_ff >> 5) + (do_gate ? 1u : 0u), nt_tiles);
    const dim3 g_dn(static_cast<unsigned>(n_embd >> 5), nt_tiles);  // 32 rows/CTA -> 128/192/256 CTAs.

    strata::kernels::launch_pdl(
        sh_gu_swiglu_q8_tc_w64_l2hot_agx_kernel, g_gu, dim3(128u), 0, cs,
        w_gate, w_up,
        static_cast<const ShQ81BlockL2H*>(x_q8_1), static_cast<ShQ81BlockL2H*>(hq_dst),
        do_gate ? x_f32 : nullptr, do_gate ? gate_inp_bf16 : nullptr, do_gate ? g_out : nullptr,
        static_cast<uint32_t>(n_embd), static_cast<uint32_t>(n_ff), static_cast<uint32_t>(n_tok));
    if (cudaGetLastError() != cudaSuccess) return false;

    strata::kernels::launch_pdl(
        sh_down_q8_tc_w64_l2hot_agx_kernel, g_dn, dim3(64u), 0, cs,
        w_down, static_cast<const ShQ81BlockL2H*>(hq_dst),
        do_gate ? g_out : nullptr, out,
        static_cast<uint32_t>(n_ff), static_cast<uint32_t>(n_embd), static_cast<uint32_t>(n_tok));
    return cudaGetLastError() == cudaSuccess;
}

bool try_router_gemv_and_plan_256x8_l2hot_agx(
    const float* x, int64_t ldx, const uint16_t* w, float* logits, int64_t ldy,
    const uint16_t* w_aux, float* y_aux, int64_t ldy_aux,
    int32_t* ids, float* weights, int n_tok, bool do_plan, bool fast_math,
    const int32_t* res_layer, const uint8_t* cache_base,
    const unsigned long long* slot_off, long long blob, int32_t* plan,
    long long capx, uint32_t* plan_err, uint32_t* ctr, void* stream) noexcept {
    if (!env().l2_evict_last_hot || !l2hot_sm80_ok()) return false;
    if (!(n_tok == 1 || (n_tok >= 5 && n_tok <= 8))) return false;
    if (!x || !w || !logits || !ids || !weights || !ctr || !stream) return false;
    if (w_aux != nullptr && (y_aux == nullptr || ldy_aux < 0 || (n_tok > 1 && ldy_aux < 1))) return false;
    if (do_plan && (!res_layer || !cache_base || !plan || capx < static_cast<long long>(n_tok) * 8ll)) return false;
    // Kernel hardcodes n_in=2048: allow ldx==0 when n_tok==1 (matching upstream), require ldx>=2048 when n_tok>1.
    if (ldx < 0 || (ldx & 1) != 0 || ldy < 0 || (n_tok > 1 && (ldx < 2048 || ldy < 256))) return false;
    if ((reinterpret_cast<uintptr_t>(x) & 7u) != 0u ||
        (reinterpret_cast<uintptr_t>(w) & 3u) != 0u ||
        (w_aux != nullptr && (reinterpret_cast<uintptr_t>(w_aux) & 3u) != 0u) ||
        (do_plan && (reinterpret_cast<uintptr_t>(plan) & 7u) != 0u)) {
        return false;
    }

    constexpr uint64_t kMaxU32Bytes = (1ull << 31);
    const uint64_t eff_ldx = (ldx > 0) ? static_cast<uint64_t>(ldx) : 2048ull;
    const uint64_t x_bytes = static_cast<uint64_t>(n_tok) * eff_ldx * 4ull;
    const uint64_t y_bytes = static_cast<uint64_t>(n_tok) * static_cast<uint64_t>(ldy > 0 ? ldy : 256) * 4ull;
    const uint64_t ya_bytes = (w_aux != nullptr) ? (static_cast<uint64_t>(n_tok) * static_cast<uint64_t>(ldy_aux) * 4ull) : 0ull;
    if (x_bytes >= kMaxU32Bytes || y_bytes >= kMaxU32Bytes || ya_bytes >= kMaxU32Bytes) return false;

    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const dim3 grid(w_aux != nullptr ? 65u : 64u);
    const dim3 block(256u);
    const uint32_t u_ldx = static_cast<uint32_t>(eff_ldx);
    const uint32_t u_ldy = static_cast<uint32_t>(ldy > 0 ? ldy : 256);
    const uint32_t u_ldya = static_cast<uint32_t>(ldy_aux > 0 ? ldy_aux : 1);

    auto launch_t = [&](auto plan_tag, auto fm_tag) {
        constexpr bool P = decltype(plan_tag)::value;
        constexpr bool FM = decltype(fm_tag)::value;
        switch (n_tok) {
            case 1: strata::kernels::launch_pdl(router_gemv_and_plan_256x8_l2hot_agx_kernel<1, 4, P, FM>, grid, block, 0, st,
                        x, u_ldx, w, logits, u_ldy, w_aux, y_aux, u_ldya, ids, weights,
                        res_layer, cache_base, slot_off, blob, plan, capx, reinterpret_cast<volatile uint32_t*>(plan_err), ctr); break;
            case 5: strata::kernels::launch_pdl(router_gemv_and_plan_256x8_l2hot_agx_kernel<5, 4, P, FM>, grid, block, 0, st,
                        x, u_ldx, w, logits, u_ldy, w_aux, y_aux, u_ldya, ids, weights,
                        res_layer, cache_base, slot_off, blob, plan, capx, reinterpret_cast<volatile uint32_t*>(plan_err), ctr); break;
            case 6: strata::kernels::launch_pdl(router_gemv_and_plan_256x8_l2hot_agx_kernel<6, 4, P, FM>, grid, block, 0, st,
                        x, u_ldx, w, logits, u_ldy, w_aux, y_aux, u_ldya, ids, weights,
                        res_layer, cache_base, slot_off, blob, plan, capx, reinterpret_cast<volatile uint32_t*>(plan_err), ctr); break;
            case 7: strata::kernels::launch_pdl(router_gemv_and_plan_256x8_l2hot_agx_kernel<7, 4, P, FM>, grid, block, 0, st,
                        x, u_ldx, w, logits, u_ldy, w_aux, y_aux, u_ldya, ids, weights,
                        res_layer, cache_base, slot_off, blob, plan, capx, reinterpret_cast<volatile uint32_t*>(plan_err), ctr); break;
            default: strata::kernels::launch_pdl(router_gemv_and_plan_256x8_l2hot_agx_kernel<8, 4, P, FM>, grid, block, 0, st,
                        x, u_ldx, w, logits, u_ldy, w_aux, y_aux, u_ldya, ids, weights,
                        res_layer, cache_base, slot_off, blob, plan, capx, reinterpret_cast<volatile uint32_t*>(plan_err), ctr); break;
        }
    };

    if (do_plan) {
        if (fast_math) launch_t(std::true_type{}, std::true_type{});
        else           launch_t(std::true_type{}, std::false_type{});
    } else {
        launch_t(std::false_type{}, std::true_type{});
    }
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace strata::agx::cuda
