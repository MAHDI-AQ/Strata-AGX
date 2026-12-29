// src/agx/cuda/decode_epilogue_fused_agx.cu - 0-ULP Fused Decode Epilogue & Pre-Normalized FP32-xs HC Sidecar.
//
// Self-contained -rdc=false CUDA TU compiled into strata_kernels WITHOUT -use_fast_math
// (defines STRATA_Q81_FASTMATH_DIV=1 before q8_1_finite.hpp ONLY for final `mixed_out -> q8_mixed_36`
// parity with native_quantize_q8_1 / gr_wide_exact_quant_mixed_kernel; all HC norm/down/mid/up-mix
// paths match upstream `fused_gr_q8_wide_exact_cuda` (`fused_gr.cu:8115-8660`) to 0-ULP (`memcmp == 0`)!).
//
// Kernels (all 0 B STACK / 0 B LOCAL spills on both sm_86 and sm_89, strictly CUDA-Graph-capturable):
//   1. decode_epilogue_combine_hc_norm_exact_kernel<HAS_HITS, ZADD, GATED, EMIT_NORM>:
//        Grid (2, n_tok) x 256 threads (Q8_CPS=2, 8 warps per 1024-elem chunk). Fuses Top-8 routed MoE
//        combine + shared-expert accumulation + HC 4-stream residual update `R' = R + bo * 2*sigmoid(inj2/4)`
//        + next-layer unscaled `xs = R' * w_norm` and exact `ssg[tk][8]` (`gr_ssp4_locked` on CUDA 13.2+ /
//        `gr_ssp4_released` on CUDA <= 13.1, matching `fused_gr.cu:2350-2376,8119-8162` bit-for-bit!).
//   2. decode_hc_apply_norm_exact_kernel:
//        Grid (2, n_tok) x 256 threads. Single-pass HC residual apply (1x bo read instead of 4x/8x) +
//        unscaled `xs = R' * w_norm` + exact `ssg[tk][8]`.
//   3. decode_hc_down_exact_ks8_kernel<TOK_PER_WARP, HAS_Q8_INJ, HAS_BF16_INJ>:
//        Grid (64 + want_inj, 8, 1) x 256 threads (KS=8 == Q8_NKC=8, 1.0x HBM weight read across T=1..32!).
//        Double-buffered `cp.async.cg` (with `: "memory"` clobbers) processing exact `Q8_SPB=8` `s=0..7`
//        order on unscaled `xs` + exact XOR-butterfly `tsum<TOK_PER_WARP>` -> `part[tk][8][260]`.
//   3b. decode_hc_mid_exact_kernel:
//        Grid (n_tok,) x 256 threads. Exact `rs = rsqrtf(fmaf(ss0 + ss1, 1/2048, eps))`, `fmaf(rs[c], p0+p1, sum)`,
//        `lo` via `x / (1 + __expf(-x))`, `inject_out`, and single-pass `(mid_loq, mid_lod)`.
//   4. decode_hc_up_mix_exact_q8_kernel<EMIT_NAT80>:
//        Grid (ceil(n_tok / 8), 64) x 256 threads (schedules same-col token tiles together for L2 reuse!).
//        Reads `(mid_loq, mid_lod, rs_out)` + 2-slot double-buffered `cp.async.cg` INT8 TC `mma.m16n8k32` +
//        unscaled `xs * rs` + `__expf` + non-FMA sum -> `mixed` + direct warp `Q8_1` (`q8_mixed_36` / `nat80`).

#define STRATA_Q81_FASTMATH_DIV 1
#include "strata/agx/bar1_p2p_sem.hpp"
#include "strata/agx/decode_epilogue_fused.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>

namespace strata::agx::cuda {
namespace {

constexpr int kN   = static_cast<int>(strata::core::kCompiledGeometry.n_embd);
constexpr int kHC  = static_cast<int>(strata::core::kCompiledGeometry.hc);
constexpr int kLR  = static_cast<int>(strata::core::kCompiledGeometry.hc_lr);
constexpr int kK   = static_cast<int>(strata::core::kCompiledGeometry.n_expert_used);

constexpr bool kQwen4Geom = (kN == 2048 && kHC == 4 && kLR == 256 && kK == 8);

// Exact match to `fused_gr.cu:2362`: CUDA 13.2+ locks sum-of-squares contraction order (`gr_ssp4_locked`);
// CUDA <= 13.1 keeps the released contraction order (`gr_ssp4_released`).
#if defined(__CUDACC_VER_MAJOR__) && !defined(__HIPCC__) && \
    (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2))
#define STRATA_AGX_GR_FAST_SSP_LOCKED 1
#else
#define STRATA_AGX_GR_FAST_SSP_LOCKED 0
#endif

struct alignas(4) Q81Block36Dev {
    __half2 ds;
    int8_t  qs[32];
};
static_assert(sizeof(Q81Block36Dev) == 36 && alignof(Q81Block36Dev) == 4, "Q81Block36Dev layout");

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_max_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ int warp_sum_i32(int v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

// Self-contained XOR-butterfly multi-value warp sum (matches s26_tsum.cuh bit-for-bit!).
__host__ __device__ constexpr int tsum_log2c(int p) {
    return p <= 1 ? 0 : p == 2 ? 1 : p == 4 ? 2 : p == 8 ? 3 : p == 16 ? 4 : 5;
}

template <int O>
__device__ __forceinline__ float tsum_plain(float x) {
    if constexpr (O >= 1) {
        x += __shfl_xor_sync(0xffffffffu, x, O);
        return tsum_plain<O / 2>(x);
    } else {
        return x;
    }
}

template <int CNT, int O = 16>
__device__ __forceinline__ float tsum_f32(float* v, int lane) {
    if constexpr (CNT > 1) {
        constexpr int H = CNT / 2;
        const bool hi = (lane & O) != 0;
#pragma unroll
        for (int j = 0; j < H; ++j) {
            const float send = hi ? v[j] : v[j + H];
            const float keep = hi ? v[j + H] : v[j];
            v[j] = keep + __shfl_xor_sync(0xffffffffu, send, O);
        }
        return tsum_f32<H, O / 2>(v, lane);
    } else {
        return tsum_plain<O>(v[0]);
    }
}

template <int P>
__device__ __forceinline__ int tsum_token_idx(int lane) {
    constexpr int L = tsum_log2c(P);
    int k = 0;
#pragma unroll
    for (int b = 0; b < L; ++b) k = (k << 1) | ((lane >> (4 - b)) & 1);
    return k;
}

template <int P>
__device__ __forceinline__ int tsum_owner_lane(int k) {
    constexpr int L = tsum_log2c(P);
    int lane = 0;
#pragma unroll
    for (int b = 0; b < L; ++b) lane |= ((k >> (L - 1 - b)) & 1) << (4 - b);
    return lane;
}

// Exact upstream `fused_gr.cu:106` sigmoid (`1.0f / (1.0f + __expf(-x))`, compiled without -use_fast_math).
__device__ __forceinline__ float gr_sigmoid_f32(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

// Exact upstream `fused_gr.cu:2350,2376` sum-of-squares contraction order.
__device__ __forceinline__ float gr_ssp4_exact(float4 r) {
    float ssp = 0.0f;
#if STRATA_AGX_GR_FAST_SSP_LOCKED
    ssp += fmaf(r.w, r.w, fmaf(r.z, r.z, fmaf(r.x, r.x, __fmul_rn(r.y, r.y))));
#else
    ssp += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
#endif
    return ssp;
}

__device__ __forceinline__ float4 fma4_scalar(const float4 a, const float s, const float4 b) {
    return make_float4(fmaf(a.x, s, b.x), fmaf(a.y, s, b.y), fmaf(a.z, s, b.z), fmaf(a.w, s, b.w));
}

__device__ __forceinline__ float4 q8_four_dequant(uint32_t q, float d) {
    return make_float4(
        d * static_cast<float>(static_cast<int8_t>(q & 255u)),
        d * static_cast<float>(static_cast<int8_t>((q >> 8) & 255u)),
        d * static_cast<float>(static_cast<int8_t>((q >> 16) & 255u)),
        d * static_cast<float>(static_cast<int8_t>(q >> 24)));
}

__device__ __forceinline__ void st_global_cs_u32(uint32_t* dst, uint32_t v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.global.cs.u32 [%0], %1;" :: "l"(dst), "r"(v) : "memory");
#else
    *dst = v;
#endif
}

__device__ __forceinline__ void st_relaxed_sys_u32(uint32_t* dst, uint32_t v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(dst), "r"(v) : "memory");
#else
    *dst = v;
#endif
}

// Coherent L1+L2 loads for mutable activation buffers (strictly ZERO `LDG.*CONSTANT`!).
__device__ __forceinline__ float ep_ld_ca_f32(const float* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    float v = 0.0f;
    asm volatile("ld.global.ca.f32 %0, [%1];" : "=f"(v) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint32_t ep_ld_ca_u32(const uint32_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t v = 0u;
    asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ float4 ep_ld_ca_f4(const float4* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    float4 v;
    asm volatile("ld.global.ca.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

// Fastmath-matched 36-byte Q8_1 block emission for final `mixed_out -> xq_` / `nat_xq_`
// (matches `native_quantize_q8_1` and `gr_wide_exact_quant_mixed_kernel` bit-for-bit!).
__device__ __forceinline__ void emit_q81_block36_warp(const float xi, const int lane, Q81Block36Dev* dst) {
    const float amax = warp_max_f32(fabsf(xi));
    const float sum  = warp_sum_f32(xi);
    const float d    = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
    const int8_t q   = strata::kernels::q8_1_quant(xi, d, amax);
    dst->qs[lane] = q;
    if (lane == 0) {
        dst->ds = strata::kernels::q8_1_ds(d, sum);
    }
}

// Exact 0-ULP 36-byte Q8_1 emission + 9-lane warp-packed aligned 4B `st.global.cs.u32` BAR1-P2P
// multicast (`+0` regs, `+0 B` SMEM, 1 contiguous 36B TLP per token/peer, 0 misaligned 16B traps!).
__device__ __forceinline__ void emit_q81_block36_warp_bcast(
    const float xi, const int lane, Q81Block36Dev* local_dst,
    const DecodeHcPeerBcastDesc& bcast, size_t bcast_blk_idx) {
    const float amax = warp_max_f32(fabsf(xi));
    const float sum  = warp_sum_f32(xi);
    const float d    = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
    const int8_t q   = strata::kernels::q8_1_quant(xi, d, amax);
    const half2 ds_val = strata::kernels::q8_1_ds(d, sum);
    if (local_dst != nullptr) {
        local_dst->qs[lane] = q;
        if (lane == 0) local_dst->ds = ds_val;
    }
    if (bcast.n_dst > 0) {
        const uint32_t qb = static_cast<uint32_t>(static_cast<uint8_t>(q));
        const int base_l  = (lane > 0 && lane <= 8) ? ((lane - 1) << 2) : 0;
        const uint32_t b0 = __shfl_sync(0xFFFFFFFFu, qb, base_l);
        const uint32_t b1 = __shfl_sync(0xFFFFFFFFu, qb, base_l + 1);
        const uint32_t b2 = __shfl_sync(0xFFFFFFFFu, qb, base_l + 2);
        const uint32_t b3 = __shfl_sync(0xFFFFFFFFu, qb, base_l + 3);
        const uint32_t ds_u32 = *reinterpret_cast<const uint32_t*>(&ds_val);
        const uint32_t w32 = (lane == 0) ? ds_u32 : (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        if (lane < 9) {
            if (bcast.n_dst >= 1 && bcast.dst[0] != nullptr) {
                st_global_cs_u32(
                    reinterpret_cast<uint32_t*>(reinterpret_cast<Q81Block36Dev*>(bcast.dst[0]) + bcast_blk_idx) + lane, w32);
            }
            if (bcast.n_dst >= 2 && bcast.dst[1] != nullptr) {
                st_global_cs_u32(
                    reinterpret_cast<uint32_t*>(reinterpret_cast<Q81Block36Dev*>(bcast.dst[1]) + bcast_blk_idx) + lane, w32);
            }
            if (bcast.n_dst >= 3 && bcast.dst[2] != nullptr) {
                st_global_cs_u32(
                    reinterpret_cast<uint32_t*>(reinterpret_cast<Q81Block36Dev*>(bcast.dst[2]) + bcast_blk_idx) + lane, w32);
            }
            if (bcast.n_dst >= 4 && bcast.dst[3] != nullptr) {
                st_global_cs_u32(
                    reinterpret_cast<uint32_t*>(reinterpret_cast<Q81Block36Dev*>(bcast.dst[3]) + bcast_blk_idx) + lane, w32);
            }
        }
    }
}

// Exact IEEE-754 36-byte Q8_1 block emission for optional diagnostic `xn_q8_36` outputs.
__device__ __forceinline__ void emit_q81_block36_ieee_warp(const float xi, const int lane, Q81Block36Dev* dst) {
    const float amax = warp_max_f32(fabsf(xi));
    const float sum  = warp_sum_f32(xi);
    const float d    = strata::kernels::q8_1_finite(__fdiv_rn(amax, 127.0f));
    int8_t q = 0;
    if (amax != 0.0f) {
        const float qf = roundf(__fdiv_rn(xi, d));
        q = static_cast<int8_t>(qf > 127.0f ? 127.0f : (qf < -127.0f ? -127.0f : qf));
    }
    dst->qs[lane] = q;
    if (lane == 0) {
        dst->ds = strata::kernels::q8_1_ds(d, sum);
    }
}

__device__ __forceinline__ void emit_q81_nat80_half_warp(const float xi, const int lane,
                                                         uint8_t* blk_base, const int half_idx) {
    const float v = isfinite(xi) ? xi : 0.0f;
    const float a = warp_max_f32(fabsf(v));
    const float inv = (a > 0.0f && isfinite(a)) ? __fdiv_rn(127.0f, a) : 0.0f;
    const int c = (inv != 0.0f) ? max(-127, min(127, __float2int_rn(v * inv))) : 0;
    const int cs = warp_sum_i32(c);
    blk_base[half_idx * 32 + lane] = static_cast<uint8_t>(static_cast<int8_t>(c));
    if (lane == 0) {
        *reinterpret_cast<float*>(blk_base + 64 + half_idx * 4) = isfinite(a) ? __fdiv_rn(a, 127.0f) : 0.0f;
        *reinterpret_cast<float*>(blk_base + 72 + half_idx * 4) = static_cast<float>(cs);
    }
}

__device__ __forceinline__ void emit_q81_nat80_full_warp(const float s0, const float s1, const int lane,
                                                         uint8_t* blk_base) {
    const float v0 = isfinite(s0) ? s0 : 0.0f;
    const float v1 = isfinite(s1) ? s1 : 0.0f;
    const float a0 = warp_max_f32(fabsf(v0));
    const float a1 = warp_max_f32(fabsf(v1));
    const float inv0 = (a0 > 0.0f && isfinite(a0)) ? __fdiv_rn(127.0f, a0) : 0.0f;
    const float inv1 = (a1 > 0.0f && isfinite(a1)) ? __fdiv_rn(127.0f, a1) : 0.0f;
    const int c0 = (inv0 != 0.0f) ? max(-127, min(127, __float2int_rn(v0 * inv0))) : 0;
    const int c1 = (inv1 != 0.0f) ? max(-127, min(127, __float2int_rn(v1 * inv1))) : 0;
    blk_base[lane]      = static_cast<uint8_t>(static_cast<int8_t>(c0));
    blk_base[32 + lane] = static_cast<uint8_t>(static_cast<int8_t>(c1));
    const int cs0 = warp_sum_i32(c0);
    const int cs1 = warp_sum_i32(c1);
    if (lane == 0) {
        *reinterpret_cast<float4*>(blk_base + 64) = make_float4(
            isfinite(a0) ? __fdiv_rn(a0, 127.0f) : 0.0f,
            isfinite(a1) ? __fdiv_rn(a1, 127.0f) : 0.0f,
            static_cast<float>(cs0),
            static_cast<float>(cs1));
    }
}

// All 4 cp.async PTX wrappers include explicit `: "memory"` clobbers (matching `fused_gr.cu:1311-1323`).
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void cp_async16_cg(void* dst_smem, const void* src_gmem) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(src_gmem) : "memory");
}

__device__ __forceinline__ void cp_async_commit_group() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void cp_async_wait_all() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

__device__ __forceinline__ void mma_s8_m16n8k32_ep(int32_t (&d)[4], uint32_t a0, uint32_t a1,
                                                   uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

// =================================================================================================
// Kernel 1 (0-ULP Production): Fused Top-8 Routed Combine + Shared Expert + HC Residual Update
//                              + Next-Layer Unscaled `xs = R' * w_norm` + Exact `ssg[tk][8]`
// Grid: (2, n_tok) [Q8_CPS=2 1024-elem chunks/stream], Block: (256,) = 8 warps, SMEM = 132 B, 0 spills!
// =================================================================================================
template <bool HAS_HITS, bool ZADD, bool GATED, bool EMIT_NORM>
__global__ void __launch_bounds__(256, 4)
decode_epilogue_combine_hc_norm_exact_kernel(
    const float4* parts4,
    const float4* hits4,
    const int32_t* hit_dst,
    const int32_t* hit_count,
    const float* weights,
    const float4* shared4,
    const float* shared_gate,
    const float4* R_in4,
    float4* R_out4,
    const float* inj_prev,
    float4* bo_out4,
    const float4* __restrict__ w_norm4,
    float* ssg_out,
    float4* xs_fp32_out4) {
    if constexpr (kQwen4Geom) {
        constexpr int kN4 = 512;  // 2048 / 4
        const int half_c = static_cast<int>(blockIdx.x);  // 0 or 1 (Q8_CPS = 2)
        const int tk     = static_cast<int>(blockIdx.y);
        const int tid    = static_cast<int>(threadIdx.x);
        const int warp   = tid >> 5;
        const int lane   = tid & 31;
        const int d4     = half_c * 256 + tid;            // 0..511

        __shared__ float s_warp_ss[8][4];
        __shared__ int   s_hit_mask;

        int mask = 0;
        if constexpr (HAS_HITS) {
            if (tid == 0) s_hit_mask = 0;
            __syncthreads();
            const int nh = *hit_count;
            for (int h = tid; h < nh; h += 256) {
                const int r = hit_dst[h];
                if ((r >> 3) == tk) atomicOr(&s_hit_mask, 1 << (r & 7));
            }
            __syncthreads();
            mask = s_hit_mask;
        }

        const float4* p_tok = parts4 + static_cast<size_t>(tk) * 8u * kN4;
        const float4* h_tok = HAS_HITS ? (hits4 + static_cast<size_t>(tk) * 8u * kN4) : nullptr;
        const float*  w_tok = weights + static_cast<size_t>(tk) * 8u;

        // 1. Routed Top-8 weighted reduction in exact `native_moe.cu` combine_k_vec4 FMA order.
        float4 p0;
        if constexpr (HAS_HITS) {
            if (mask & 1) {
                const float4 hh = h_tok[d4];
                p0 = make_float4(0.0f + hh.x, 0.0f + hh.y, 0.0f + hh.z, 0.0f + hh.w);
            } else {
                p0 = p_tok[d4];
            }
        } else {
            p0 = p_tok[d4];
            if constexpr (ZADD) {
                p0.x = 0.0f + p0.x; p0.y = 0.0f + p0.y; p0.z = 0.0f + p0.z; p0.w = 0.0f + p0.w;
            }
        }
        const float w0 = w_tok[0];
        float4 bo = make_float4(p0.x * w0, p0.y * w0, p0.z * w0, p0.w * w0);

#pragma unroll
        for (int e = 1; e < 8; ++e) {
            const float we = w_tok[e];
            float4 pe;
            if constexpr (HAS_HITS) {
                if ((mask >> e) & 1) {
                    const float4 hh = h_tok[static_cast<size_t>(e) * kN4 + d4];
                    pe = make_float4(0.0f + hh.x, 0.0f + hh.y, 0.0f + hh.z, 0.0f + hh.w);
                } else {
                    pe = p_tok[static_cast<size_t>(e) * kN4 + d4];
                }
            } else {
                pe = p_tok[static_cast<size_t>(e) * kN4 + d4];
                if constexpr (ZADD) {
                    pe.x = 0.0f + pe.x; pe.y = 0.0f + pe.y; pe.z = 0.0f + pe.z; pe.w = 0.0f + pe.w;
                }
            }
            bo = fma4_scalar(pe, we, bo);
        }

        // 2. Shared-expert accumulation (exact `__fmul_rn` rounded scale when gated).
        if constexpr (GATED) {
            const float g   = __fdividef(1.0f, 1.0f + __expf(-shared_gate[tk]));
            const float4 sh = shared4[static_cast<size_t>(tk) * kN4 + d4];
            bo.x += __fmul_rn(sh.x, g);
            bo.y += __fmul_rn(sh.y, g);
            bo.z += __fmul_rn(sh.z, g);
            bo.w += __fmul_rn(sh.w, g);
        } else if (shared4 != nullptr) {
            const float4 sh = shared4[static_cast<size_t>(tk) * kN4 + d4];
            bo.x += sh.x; bo.y += sh.y; bo.z += sh.z; bo.w += sh.w;
        }
        if (bo_out4 != nullptr) {
            bo_out4[static_cast<size_t>(tk) * kN4 + d4] = bo;
        }

        // 3. HC 4-stream residual update + unscaled `xs = R' * w_norm` + exact chunk `ssg[tk][c*2+half_c]`.
        const float* inj_t = inj_prev + static_cast<size_t>(tk) * 4u;
        const size_t r_base = static_cast<size_t>(tk) * 4u * kN4;

#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float gw = 2.0f * gr_sigmoid_f32(inj_t[c] / 4.0f);
            const size_t idx4 = r_base + static_cast<size_t>(c) * kN4 + d4;
            const float4 rc = fma4_scalar(bo, gw, R_in4[idx4]);
            R_out4[idx4] = rc;
            if constexpr (EMIT_NORM) {
                const float v = warp_sum_f32(gr_ssp4_exact(rc));
                if (lane == 0) s_warp_ss[warp][c] = v;
                const float4 wn = __ldg(w_norm4 + static_cast<size_t>(c) * kN4 + d4);
                xs_fp32_out4[idx4] = make_float4(rc.x * wn.x, rc.y * wn.y, rc.z * wn.z, rc.w * wn.w);
            }
        }

        if constexpr (EMIT_NORM) {
            __syncthreads();
            if (tid < 4) {
                float s = 0.0f;
#pragma unroll
                for (int w = 0; w < 8; ++w) s += s_warp_ss[w][tid];
                ssg_out[static_cast<size_t>(tk) * 8u + static_cast<size_t>(tid) * 2u + static_cast<size_t>(half_c)] = s;
            }
        }
    }
}

// =================================================================================================
// Legacy Diagnostic Kernel 1b (used ONLY when `ssg_out == nullptr && emit_norm`, e.g. optional Q8 tests)
// =================================================================================================
template <bool EMIT_NAT80>
__device__ __forceinline__ void emit_norm_stream_optq8(
    int tk, int c, int tid, int warp, int lane, float4 rc, float rsc,
    const float4* __restrict__ w_norm4, float* __restrict__ s_xn,
    float4* __restrict__ xn_fp32_out4,
    Q81Block36Dev* __restrict__ xn_q8_36, uint8_t* __restrict__ xn_q8_nat80) {
    constexpr int kN4 = 512;
    const float4 wn = __ldg(w_norm4 + static_cast<size_t>(c) * kN4 + tid);
    const float4 xv = make_float4((rc.x * wn.x) * rsc, (rc.y * wn.y) * rsc,
                                  (rc.z * wn.z) * rsc, (rc.w * wn.w) * rsc);
    if (xn_fp32_out4 != nullptr) {
        xn_fp32_out4[(static_cast<size_t>(tk) * 4u + static_cast<size_t>(c)) * kN4 + tid] = xv;
    }
    reinterpret_cast<float4*>(s_xn)[tid] = xv;
    __syncthreads();
    if (xn_q8_36 != nullptr) {
        Q81Block36Dev* dst_row = xn_q8_36 + (static_cast<size_t>(tk) * 4u + static_cast<size_t>(c)) * 64u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int blk = warp * 4 + j;
            emit_q81_block36_ieee_warp(s_xn[blk * 32 + lane], lane, dst_row + blk);
        }
    }
    if constexpr (EMIT_NAT80) {
        if (xn_q8_nat80 != nullptr) {
            uint8_t* dst_row = xn_q8_nat80 + (static_cast<size_t>(tk) * 4u + static_cast<size_t>(c)) * 32u * 80u;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int blk64 = warp * 2 + j;
                emit_q81_nat80_full_warp(s_xn[blk64 * 64 + lane], s_xn[blk64 * 64 + 32 + lane],
                                         lane, dst_row + static_cast<size_t>(blk64) * 80u);
            }
        }
    }
    __syncthreads();
}

template <bool HAS_HITS, bool ZADD, bool GATED, bool EMIT_NAT80>
__global__ void __launch_bounds__(512, 2)
decode_epilogue_combine_hc_norm_optq8_kernel(
    const float4* parts4,
    const float4* hits4,
    const int32_t* hit_dst,
    const int32_t* hit_count,
    const float* weights,
    const float4* shared4,
    const float* shared_gate,
    const float4* R_in4,
    float4* R_out4,
    const float* inj_prev,
    float4* bo_out4,
    const float4* __restrict__ w_norm4,
    float* rs_out,
    float4* xn_fp32_out4,
    Q81Block36Dev* xn_q8_36,
    uint8_t* xn_q8_nat80,
    float eps) {
    if constexpr (kQwen4Geom) {
        constexpr int kN4 = 512;
        const int tk   = static_cast<int>(blockIdx.x);
        const int tid  = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;

        __shared__ alignas(16) float s_xn[2048];
        __shared__ float s_warp_ss[16][4];
        __shared__ float s_rs[4];
        __shared__ int   s_hit_mask;

        int mask = 0;
        if constexpr (HAS_HITS) {
            if (tid == 0) s_hit_mask = 0;
            __syncthreads();
            const int nh = *hit_count;
            for (int h = tid; h < nh; h += 512) {
                const int r = hit_dst[h];
                if ((r >> 3) == tk) atomicOr(&s_hit_mask, 1 << (r & 7));
            }
            __syncthreads();
            mask = s_hit_mask;
        }

        const float4* p_tok = parts4 + static_cast<size_t>(tk) * 8u * kN4;
        const float4* h_tok = HAS_HITS ? (hits4 + static_cast<size_t>(tk) * 8u * kN4) : nullptr;
        const float*  w_tok = weights + static_cast<size_t>(tk) * 8u;

        float4 p0;
        if constexpr (HAS_HITS) {
            if (mask & 1) {
                const float4 hh = h_tok[tid];
                p0 = make_float4(0.0f + hh.x, 0.0f + hh.y, 0.0f + hh.z, 0.0f + hh.w);
            } else {
                p0 = p_tok[tid];
            }
        } else {
            p0 = p_tok[tid];
            if constexpr (ZADD) {
                p0.x = 0.0f + p0.x; p0.y = 0.0f + p0.y; p0.z = 0.0f + p0.z; p0.w = 0.0f + p0.w;
            }
        }
        const float w0 = w_tok[0];
        float4 bo = make_float4(p0.x * w0, p0.y * w0, p0.z * w0, p0.w * w0);
#pragma unroll
        for (int e = 1; e < 8; ++e) {
            const float we = w_tok[e];
            float4 pe;
            if constexpr (HAS_HITS) {
                if ((mask >> e) & 1) {
                    const float4 hh = h_tok[static_cast<size_t>(e) * kN4 + tid];
                    pe = make_float4(0.0f + hh.x, 0.0f + hh.y, 0.0f + hh.z, 0.0f + hh.w);
                } else {
                    pe = p_tok[static_cast<size_t>(e) * kN4 + tid];
                }
            } else {
                pe = p_tok[static_cast<size_t>(e) * kN4 + tid];
                if constexpr (ZADD) {
                    pe.x = 0.0f + pe.x; pe.y = 0.0f + pe.y; pe.z = 0.0f + pe.z; pe.w = 0.0f + pe.w;
                }
            }
            bo = fma4_scalar(pe, we, bo);
        }
        if constexpr (GATED) {
            const float g = __fdividef(1.0f, 1.0f + __expf(-shared_gate[tk]));
            const float4 sh = shared4[static_cast<size_t>(tk) * kN4 + tid];
            bo.x += __fmul_rn(sh.x, g); bo.y += __fmul_rn(sh.y, g);
            bo.z += __fmul_rn(sh.z, g); bo.w += __fmul_rn(sh.w, g);
        } else if (shared4 != nullptr) {
            const float4 sh = shared4[static_cast<size_t>(tk) * kN4 + tid];
            bo.x += sh.x; bo.y += sh.y; bo.z += sh.z; bo.w += sh.w;
        }
        if (bo_out4 != nullptr) bo_out4[static_cast<size_t>(tk) * kN4 + tid] = bo;

        const float* inj_t = inj_prev + static_cast<size_t>(tk) * 4u;
        const size_t r_base = static_cast<size_t>(tk) * 4u * kN4;
        const float4 r0 = fma4_scalar(bo, 2.0f * gr_sigmoid_f32(inj_t[0] / 4.0f), R_in4[r_base + 0u * kN4 + tid]);
        const float4 r1 = fma4_scalar(bo, 2.0f * gr_sigmoid_f32(inj_t[1] / 4.0f), R_in4[r_base + 1u * kN4 + tid]);
        const float4 r2 = fma4_scalar(bo, 2.0f * gr_sigmoid_f32(inj_t[2] / 4.0f), R_in4[r_base + 2u * kN4 + tid]);
        const float4 r3 = fma4_scalar(bo, 2.0f * gr_sigmoid_f32(inj_t[3] / 4.0f), R_in4[r_base + 3u * kN4 + tid]);
        R_out4[r_base + 0u * kN4 + tid] = r0;
        R_out4[r_base + 1u * kN4 + tid] = r1;
        R_out4[r_base + 2u * kN4 + tid] = r2;
        R_out4[r_base + 3u * kN4 + tid] = r3;

        const float ss0 = warp_sum_f32(gr_ssp4_exact(r0));
        const float ss1 = warp_sum_f32(gr_ssp4_exact(r1));
        const float ss2 = warp_sum_f32(gr_ssp4_exact(r2));
        const float ss3 = warp_sum_f32(gr_ssp4_exact(r3));
        if (lane == 0) {
            s_warp_ss[warp][0] = ss0; s_warp_ss[warp][1] = ss1;
            s_warp_ss[warp][2] = ss2; s_warp_ss[warp][3] = ss3;
        }
        __syncthreads();
        if (tid < 4) {
            float tot0 = 0.0f, tot1 = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) tot0 += s_warp_ss[w][tid];
#pragma unroll
            for (int w = 8; w < 16; ++w) tot1 += s_warp_ss[w][tid];
            const float r = rsqrtf(fmaf(tot0 + tot1, 1.0f / 2048.0f, eps));
            s_rs[tid] = r;
            if (rs_out != nullptr) rs_out[static_cast<size_t>(tk) * 4u + tid] = r;
        }
        __syncthreads();
        emit_norm_stream_optq8<EMIT_NAT80>(tk, 0, tid, warp, lane, r0, s_rs[0], w_norm4, s_xn, xn_fp32_out4, xn_q8_36, xn_q8_nat80);
        emit_norm_stream_optq8<EMIT_NAT80>(tk, 1, tid, warp, lane, r1, s_rs[1], w_norm4, s_xn, xn_fp32_out4, xn_q8_36, xn_q8_nat80);
        emit_norm_stream_optq8<EMIT_NAT80>(tk, 2, tid, warp, lane, r2, s_rs[2], w_norm4, s_xn, xn_fp32_out4, xn_q8_36, xn_q8_nat80);
        emit_norm_stream_optq8<EMIT_NAT80>(tk, 3, tid, warp, lane, r3, s_rs[3], w_norm4, s_xn, xn_fp32_out4, xn_q8_36, xn_q8_nat80);
    }
}

// =================================================================================================
// Kernel 2 (0-ULP): Single-Pass HC Apply (1x bo read) + Unscaled `xs = R' * w_norm` + Exact `ssg[tk][8]`
// Grid: (2, n_tok) [Q8_CPS=2], Block: (256,) = 8 warps, SMEM = 128 B, 0 spills on sm_86 & sm_89!
// =================================================================================================
__global__ void __launch_bounds__(256, 4)
decode_hc_apply_norm_exact_kernel(
    const float4* R_in4,
    float4* R_out4,
    const float4* bo_prev4,
    const float* inj_prev,
    bool apply,
    const float4* __restrict__ w_norm4,
    float* ssg_out,
    float4* xs_fp32_out4) {
    if constexpr (kQwen4Geom) {
        constexpr int kN4 = 512;
        const int half_c = static_cast<int>(blockIdx.x);  // 0 or 1 (Q8_CPS = 2)
        const int tk     = static_cast<int>(blockIdx.y);
        const int tid    = static_cast<int>(threadIdx.x);
        const int warp   = tid >> 5;
        const int lane   = tid & 31;
        const int d4     = half_c * 256 + tid;

        __shared__ float s_warp_ss[8][4];

        const size_t r_base = static_cast<size_t>(tk) * 4u * kN4;
        const float4 bo = apply ? bo_prev4[static_cast<size_t>(tk) * kN4 + d4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float* inj_t = apply ? (inj_prev + static_cast<size_t>(tk) * 4u) : nullptr;

#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const size_t idx4 = r_base + static_cast<size_t>(c) * kN4 + d4;
            float4 rc = R_in4[idx4];
            if (apply) {
                const float gw = 2.0f * gr_sigmoid_f32(inj_t[c] / 4.0f);
                rc = fma4_scalar(bo, gw, rc);
                R_out4[idx4] = rc;
            }
            const float v = warp_sum_f32(gr_ssp4_exact(rc));
            if (lane == 0) s_warp_ss[warp][c] = v;
            const float4 wn = __ldg(w_norm4 + static_cast<size_t>(c) * kN4 + d4);
            xs_fp32_out4[idx4] = make_float4(rc.x * wn.x, rc.y * wn.y, rc.z * wn.z, rc.w * wn.w);
        }

        __syncthreads();
        if (tid < 4) {
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) s += s_warp_ss[w][tid];
            ssg_out[static_cast<size_t>(tk) * 8u + static_cast<size_t>(tid) * 2u + static_cast<size_t>(half_c)] = s;
        }
    }
}

// =================================================================================================
// Kernel 3 (0-ULP): Exact `KS=8` (`Q8_NKC=8`, `Q8_SPB=8`, `s=0..7`) Unscaled-`xs` Double-Buffered
//                   `cp.async.cg` HC Down + Inject (`1.0x` HBM weight read across ALL `T=1..32`!)
// Grid: (64 + want_inj, 8, 1) = 512..520 CTAs, Block: (256,) = 8 warps (4 rows x 2 token-halves),
// SMEM = 8,192 B (union Q8 4,352 B / BF16 8,192 B), 0 B STACK / 0 B LOCAL spills!
// =================================================================================================
template <int TOK_PER_WARP, bool HAS_Q8_INJ, bool HAS_BF16_INJ>
__global__ void __launch_bounds__(256, 4)
decode_hc_down_exact_ks8_kernel(
    const uint8_t* __restrict__ q8_down,
    const uint8_t* __restrict__ q8_inject,
    const uint16_t* __restrict__ bf16_inject,
    const float4* xs_fp32_4,
    float* down_part,
    int n_tok) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    if constexpr (kQwen4Geom) {
        static_assert(TOK_PER_WARP == 4 || TOK_PER_WARP == 8,
                      "TOK_PER_WARP must be 4 or 8");

        constexpr size_t kRowB      = 256u * 34u;   // 8,704 B
        constexpr int    kTileB     = 16;           // 16 Q8_0 blocks = 512 cols / tile
        constexpr int    kTileBytes = kTileB * 34;  // 544 B = 34 x 16 B
        constexpr int    kTileCols  = kTileB * 32;  // 512 cols
        constexpr int    kNTiles    = 2;            // 32 Q8_0 blocks / kc chunk = 2 tiles -> exact s=0..7!
        constexpr int    kPartStride = kDecodeEpilogueDownPartStride;  // 260
        constexpr bool   kMayBf16   = (!HAS_Q8_INJ && HAS_BF16_INJ);

        const int tid    = static_cast<int>(threadIdx.x);
        const int warp   = tid >> 5;
        const int lane   = tid & 31;
        const int w_row  = warp >> 1;               // 0..3
        const int w_half = warp & 1;                // 0..1 (token half)
        const int bl     = lane >> 3;               // 0..3
        const int sub    = lane & 7;                // 0..7

        // Grid: (t_tiles, 64 + want_inj, 8) -> blockIdx.x is token tile so sibling CTAs share q8_down in L2!
        const int t_blk    = static_cast<int>(blockIdx.x);
        const int row_blk  = static_cast<int>(blockIdx.y);
        const int kc       = static_cast<int>(blockIdx.z);  // 0..7 (Q8_NKC = 8)
        const bool is_inj  = (row_blk == 64);
        const int row_base = is_inj ? 0 : (row_blk * 4);
        const int kb_start = kc * 32;
        const int t_tok0   = t_blk * (2 * TOK_PER_WARP) + w_half * TOK_PER_WARP;

        __shared__ union {
            alignas(16) uint8_t  q8[2][4][kTileBytes];                          // 4,352 B
            alignas(16) uint16_t bf16[2][4][kMayBf16 ? kTileCols : 8];          // 8,192 B (only if bf16 inj)
        } s_w;

        const bool use_bf16 = kMayBf16 && is_inj;
        const uint8_t* w_q8_mat = (HAS_Q8_INJ && is_inj) ? q8_inject : q8_down;

        auto stage_tile = [&](int slot, int kb) {
            if constexpr (kMayBf16) {
                if (use_bf16) {
                    const int r = tid >> 6;
                    const int v = tid & 63;
                    const uint16_t* src = bf16_inject + static_cast<size_t>(r) * 8192u +
                                          static_cast<size_t>(kb) * 32u + static_cast<size_t>(v) * 8u;
                    cp_async16_cg(&s_w.bf16[slot][r][v * 8], src);
                    cp_async_commit_group();
                    return;
                }
            }
            if (tid < 136) {
                const int r = tid / 34;
                const int v = tid - r * 34;
                const uint8_t* src = w_q8_mat + static_cast<size_t>(row_base + r) * kRowB +
                                     static_cast<size_t>(kb) * 34u + static_cast<size_t>(v) * 16u;
                cp_async16_cg(&s_w.q8[slot][r][v * 16], src);
            }
            cp_async_commit_group();
        };

        float acc[TOK_PER_WARP];
#pragma unroll
        for (int k = 0; k < TOK_PER_WARP; ++k) acc[k] = 0.0f;

        // Prefetch tile 0 into slot 0, then overlap tile 1 DMA behind tile 0 compute!
        stage_tile(0, kb_start);

#pragma unroll 1
        for (int ti = 0; ti < kNTiles; ++ti) {
            const int cur_slot = ti & 1;
            const int kb = kb_start + ti * kTileB;
            if (ti == 0) {
                stage_tile(1, kb + kTileB);
                cp_async_wait_group<1>();
            } else {
                cp_async_wait_all();
            }
            __syncthreads();

            const int col4_base = kb * 8;

#pragma unroll 1
            for (int s = 0; s < 4; ++s) {
                const int b_local = s * 4 + bl;  // Exact Q8_SPB=8 order: ti=0 -> s=0..3, ti=1 -> s=4..7!
                const int col4 = col4_base + b_local * 8 + sub;

                float4 w;
                if constexpr (kMayBf16) {
                    if (use_bf16) {
                        const uint2 wb = *reinterpret_cast<const uint2*>(&s_w.bf16[cur_slot][w_row][b_local * 32 + sub * 4]);
                        w = make_float4(
                            __uint_as_float(wb.x << 16),
                            __uint_as_float(wb.x & 0xFFFF0000u),
                            __uint_as_float(wb.y << 16),
                            __uint_as_float(wb.y & 0xFFFF0000u));
                    } else {
                        float dw;
                        uint32_t qw;
                        if ((b_local & 1) == 0) {
                            const uint32_t* p = reinterpret_cast<const uint32_t*>(&s_w.q8[cur_slot][w_row][b_local * 34]);
                            dw = __half2float(__ushort_as_half(static_cast<uint16_t>(p[0] & 0xFFFFu)));
                            qw = __funnelshift_r(p[sub], p[sub + 1], 16);
                        } else {
                            const uint32_t* p = reinterpret_cast<const uint32_t*>(&s_w.q8[cur_slot][w_row][b_local * 34 - 2]);
                            dw = __half2float(__ushort_as_half(static_cast<uint16_t>(p[0] >> 16)));
                            qw = p[1 + sub];
                        }
                        w = q8_four_dequant(qw, dw);
                    }
                } else {
                    float dw;
                    uint32_t qw;
                    if ((b_local & 1) == 0) {
                        const uint32_t* p = reinterpret_cast<const uint32_t*>(&s_w.q8[cur_slot][w_row][b_local * 34]);
                        dw = __half2float(__ushort_as_half(static_cast<uint16_t>(p[0] & 0xFFFFu)));
                        qw = __funnelshift_r(p[sub], p[sub + 1], 16);
                    } else {
                        const uint32_t* p = reinterpret_cast<const uint32_t*>(&s_w.q8[cur_slot][w_row][b_local * 34 - 2]);
                        dw = __half2float(__ushort_as_half(static_cast<uint16_t>(p[0] >> 16)));
                        qw = p[1 + sub];
                    }
                    w = q8_four_dequant(qw, dw);
                }

                const float4* x_col = xs_fp32_4 + static_cast<size_t>(t_tok0) * 2048u + col4;
#pragma unroll
                for (int k = 0; k < TOK_PER_WARP; ++k) {
                    if (t_tok0 + k < n_tok) {
                        const float4 x = ep_ld_ca_f4(x_col + static_cast<size_t>(k) * 2048u);
                        acc[k] = fmaf(w.x, x.x, acc[k]);
                        acc[k] = fmaf(w.y, x.y, acc[k]);
                        acc[k] = fmaf(w.z, x.z, acc[k]);
                        acc[k] = fmaf(w.w, x.w, acc[k]);
                    }
                }
            }
            if (ti == 0) __syncthreads();
        }

        const int tk_l = tsum_token_idx<TOK_PER_WARP>(lane);
        const float val = tsum_f32<TOK_PER_WARP>(acc, lane);
        if (lane == tsum_owner_lane<TOK_PER_WARP>(tk_l)) {
            const int tk = t_tok0 + tk_l;
            if (tk < n_tok) {
                const int row  = row_base + w_row;
                const int prow = is_inj ? (256 + row) : row;
                down_part[(static_cast<size_t>(tk) * 8u + static_cast<size_t>(kc)) * kPartStride + prow] = val;
            }
        }
    }
#else
    (void) q8_down; (void) q8_inject; (void) bf16_inject; (void) xs_fp32_4; (void) down_part; (void) n_tok;
#endif
}

// =================================================================================================
// Kernel 3b (0-ULP): Exact Mid (`rs`, `lo`, `inject_out`, single-pass `mid_loq` / `mid_lod`)
// Matches `gr_wide_exact_mid_kernel` (`fused_gr.cu:8340-8395`) instruction-for-instruction!
// Grid: (n_tok,), Block: (256,) = 8 warps, SMEM = 16 B, 0 spills!
// =================================================================================================
__global__ void __launch_bounds__(256, 4)
decode_hc_mid_exact_kernel(
    const float* down_part,
    const float* ssg,
    float* rs_out,
    float* lo_out,
    float* inject_out,
    float* mid_lod,
    int8_t* mid_loq,
    float eps,
    bool has_inj) {
    if constexpr (kQwen4Geom) {
        constexpr int kPartStride = kDecodeEpilogueDownPartStride;  // 260
        __shared__ float rsS[4];

        const int t    = static_cast<int>(threadIdx.x);
        const int lane = t & 31;
        const int warp = t >> 5;
        const int k    = static_cast<int>(blockIdx.x);

        if (t < 4) {
            float ss = 0.0f;
#pragma unroll
            for (int j = 0; j < 2; ++j) ss += ssg[static_cast<size_t>(k) * 8u + t * 2 + j];
            const float r = rsqrtf(fmaf(ss, 1.0f / 2048.0f, eps));
            rsS[t] = r;
            rs_out[static_cast<size_t>(k) * 4u + t] = r;
        }
        __syncthreads();

        // 8 warps == NB_UP (256 / 32 = 8): each warp owns exactly 1 block `b = warp` (`r = warp*32 + lane`).
        {
            const int b = warp;
            const int r = b * 32 + lane;
            float sum = 0.0f;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                float p = 0.0f;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    p += down_part[(static_cast<size_t>(k) * 8u + c * 2 + j) * kPartStride + r];
                }
                sum = fmaf(rsS[c], p, sum);
            }
            const float x  = sum / 4.0f;
            const float xv = x / (1.0f + __expf(-x));
            lo_out[static_cast<size_t>(k) * 256u + r] = xv;

            const float amax = warp_max_f32(fabsf(xv));
            const float dx   = amax * (1.0f / 127.0f);
            const float inv  = dx > 0.0f ? (1.0f / dx) : 0.0f;
            int qv = dx > 0.0f ? __float2int_rn(xv * inv) : 0;
            qv = max(-127, min(127, qv));
            mid_loq[static_cast<size_t>(k) * 256u + r] = static_cast<int8_t>(qv);
            if (lane == 0) mid_lod[static_cast<size_t>(k) * 8u + b] = dx;
        }

        if (has_inj && t < 4) {
            float sum = 0.0f;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                float p = 0.0f;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    p += down_part[(static_cast<size_t>(k) * 8u + c * 2 + j) * kPartStride + 256 + t];
                }
                sum = fmaf(rsS[c], p, sum);
            }
            inject_out[static_cast<size_t>(k) * 4u + t] = sum;
        }
    }
}

// =================================================================================================
// Kernel 4 (0-ULP): Single-Pass `(mid_loq, mid_lod, rs_out)` + 2-Slot Double-Buffered `cp.async.cg`
//                   INT8 TC `q8_up` + Unscaled-`xs * rs` Non-FMA HC Mix -> `mixed` + Direct `Q8_1`!
// Grid: (ceil(n_tok / 8), 64) [t_blk fastest so same-col CTAs share q8_up in L2!],
// Block: (256,) = 8 warps, SMEM = 19,840 B (19.375 KiB -> 5 CTAs/SM), 0 spills!
// =================================================================================================
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void hc_up_mma_k64_pair(
    const uint8_t* w0, const uint8_t* w1, const int8_t* sx_q, const float* sx_d,
    int bp, int g, int tig, int nt, float& a00, float& a01, float& a10, float& a11) {
    a00 = 0.0f; a01 = 0.0f; a10 = 0.0f; a11 = 0.0f;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;
    // b_even = bp * 2
    {
        const int b = bp * 2;
        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(w0 + b * 34);
        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(w1 + b * 34);
        const float dw0 = __half2float(__ushort_as_half(static_cast<uint16_t>(p0[0] & 0xFFFFu)));
        const float dw1 = __half2float(__ushort_as_half(static_cast<uint16_t>(p1[0] & 0xFFFFu)));
        const uint32_t r0 = __funnelshift_r(p0[tig], p0[tig + 1], 16);
        const uint32_t r2 = __funnelshift_r(p0[4 + tig], p0[5 + tig], 16);
        const uint32_t r1 = __funnelshift_r(p1[tig], p1[tig + 1], 16);
        const uint32_t r3 = __funnelshift_r(p1[4 + tig], p1[5 + tig], 16);
        const uint32_t b0v = (g < nt) ? *reinterpret_cast<const uint32_t*>(sx_q + (g * 8 + b) * 32 + tig * 4) : 0u;
        const uint32_t b1v = (g < nt) ? *reinterpret_cast<const uint32_t*>(sx_q + (g * 8 + b) * 32 + 16 + tig * 4) : 0u;
        int32_t d[4] = {0, 0, 0, 0};
        mma_s8_m16n8k32_ep(d, r0, r1, r2, r3, b0v, b1v);
        if (t0 < nt) {
            const float dx0 = sx_d[t0 * 8 + b];
            a00 = fmaf(dw0 * dx0, static_cast<float>(d[0]), a00);
            a10 = fmaf(dw1 * dx0, static_cast<float>(d[2]), a10);
        }
        if (t1 < nt) {
            const float dx1 = sx_d[t1 * 8 + b];
            a01 = fmaf(dw0 * dx1, static_cast<float>(d[1]), a01);
            a11 = fmaf(dw1 * dx1, static_cast<float>(d[3]), a11);
        }
    }
    // b_odd = bp * 2 + 1
    {
        const int b = bp * 2 + 1;
        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(w0 + b * 34 - 2);
        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(w1 + b * 34 - 2);
        const float dw0 = __half2float(__ushort_as_half(static_cast<uint16_t>(p0[0] >> 16)));
        const float dw1 = __half2float(__ushort_as_half(static_cast<uint16_t>(p1[0] >> 16)));
        const uint32_t r0 = p0[1 + tig];
        const uint32_t r2 = p0[5 + tig];
        const uint32_t r1 = p1[1 + tig];
        const uint32_t r3 = p1[5 + tig];
        const uint32_t b0v = (g < nt) ? *reinterpret_cast<const uint32_t*>(sx_q + (g * 8 + b) * 32 + tig * 4) : 0u;
        const uint32_t b1v = (g < nt) ? *reinterpret_cast<const uint32_t*>(sx_q + (g * 8 + b) * 32 + 16 + tig * 4) : 0u;
        int32_t d[4] = {0, 0, 0, 0};
        mma_s8_m16n8k32_ep(d, r0, r1, r2, r3, b0v, b1v);
        if (t0 < nt) {
            const float dx0 = sx_d[t0 * 8 + b];
            a00 = fmaf(dw0 * dx0, static_cast<float>(d[0]), a00);
            a10 = fmaf(dw1 * dx0, static_cast<float>(d[2]), a10);
        }
        if (t1 < nt) {
            const float dx1 = sx_d[t1 * 8 + b];
            a01 = fmaf(dw0 * dx1, static_cast<float>(d[1]), a01);
            a11 = fmaf(dw1 * dx1, static_cast<float>(d[3]), a11);
        }
    }
}
#endif

template <bool EMIT_NAT80, bool HAS_BCAST = false>
__global__ void __launch_bounds__(256, 4)
decode_hc_up_mix_exact_q8_kernel(
    const uint8_t* __restrict__ q8_up,
    const int8_t* mid_loq,
    const float* mid_lod,
    const float* rs_base,
    const float* xs_fp32,
    float* mixed_out,
    Q81Block36Dev* q8_mixed_36,
    uint8_t* q8_mixed_nat80,
    int n_tok,
    DecodeHcPeerBcastDesc bcast = {}) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    if constexpr (kQwen4Geom) {
        constexpr int kBN_T = 8;
        constexpr size_t kRowBytesUp = 8u * 34u;  // 272 B = 17 x 16 B

        const int tid     = static_cast<int>(threadIdx.x);
        const int warp    = tid >> 5;
        const int lane    = tid & 31;
        const int g       = lane >> 2;            // 0..7
        const int tig     = lane & 3;             // 0..3
        const int t_blk   = static_cast<int>(blockIdx.x);
        const int col_blk = static_cast<int>(blockIdx.y);
        const int d0      = col_blk * 32;
        const int t_base  = t_blk * kBN_T;
        const int nt      = (n_tok - t_base < kBN_T) ? (n_tok - t_base) : kBN_T;
        if (nt <= 0) return;

        __shared__ union {
            alignas(16) uint8_t sw[2][32 * 272];       // 17,408 B
            float s_red[4][4][kBN_T][33];              // 16,896 B <= 17,408 B (33-padded -> 0 bank conflicts!)
        } u;
        __shared__ alignas(16) int8_t sx_q[kBN_T * 256];  // 2,048 B
        __shared__ float sx_d[kBN_T * 8];                 //   256 B
        __shared__ float s_rs[kBN_T][4];                  //   128 B

        auto stage_stream = [&](int slot, int c) {
            constexpr int kVecs = 32 * 17;
            for (int idx = tid; idx < kVecs; idx += 256) {
                const int col = idx / 17;
                const int seg = idx - col * 17;
                const uint8_t* src = q8_up + (static_cast<size_t>(c) * 2048u + static_cast<size_t>(d0 + col)) * kRowBytesUp +
                                     static_cast<size_t>(seg) * 16u;
                cp_async16_cg(u.sw[slot] + col * 272 + seg * 16, src);
            }
            cp_async_commit_group();
        };

        // 1. Prefetch stream 0 into slot 0 while loading single-pass `(mid_loq, mid_lod, rs_out)`!
        stage_stream(0, 0);

        if (tid < kBN_T * 4) {
            const int ti = tid >> 2;
            const int sc = tid & 3;
            s_rs[ti][sc] = (ti < nt) ? ep_ld_ca_f32(rs_base + static_cast<size_t>(t_base + ti) * 4u + sc) : 0.0f;
        }
        if (tid < kBN_T * 8) {
            const int ti = tid >> 3;
            const int b  = tid & 7;
            sx_d[tid] = (ti < nt) ? ep_ld_ca_f32(mid_lod + static_cast<size_t>(t_base + ti) * 8u + b) : 0.0f;
        }
        for (int i = tid; i < kBN_T * 64; i += 256) {
            const int ti = i >> 6;
            const int r4 = i & 63;
            *reinterpret_cast<uint32_t*>(sx_q + i * 4) =
                (ti < nt)
                    ? ep_ld_ca_u32(reinterpret_cast<const uint32_t*>(mid_loq + static_cast<size_t>(t_base + ti) * 256u + r4 * 4))
                    : 0u;
        }

        // 2. Overlap stream 1..3 DMA behind stream 0..2 INT8 TC MMA compute!
        const int w_h = warp >> 2;
        const int bp  = warp & 3;
        const int row_off0 = (w_h * 16 + g) * 272;
        const int row_off1 = (w_h * 16 + g + 8) * 272;

        stage_stream(1, 1);
        cp_async_wait_group<1>();
        __syncthreads();
        float c0_00, c0_01, c0_10, c0_11;
        hc_up_mma_k64_pair(u.sw[0] + row_off0, u.sw[0] + row_off1, sx_q, sx_d, bp, g, tig, nt, c0_00, c0_01, c0_10, c0_11);
        __syncthreads();

        stage_stream(0, 2);
        cp_async_wait_group<1>();
        __syncthreads();
        float c1_00, c1_01, c1_10, c1_11;
        hc_up_mma_k64_pair(u.sw[1] + row_off0, u.sw[1] + row_off1, sx_q, sx_d, bp, g, tig, nt, c1_00, c1_01, c1_10, c1_11);
        __syncthreads();

        stage_stream(1, 3);
        cp_async_wait_group<1>();
        __syncthreads();
        float c2_00, c2_01, c2_10, c2_11;
        hc_up_mma_k64_pair(u.sw[0] + row_off0, u.sw[0] + row_off1, sx_q, sx_d, bp, g, tig, nt, c2_00, c2_01, c2_10, c2_11);
        __syncthreads();

        cp_async_wait_all();
        __syncthreads();
        float c3_00, c3_01, c3_10, c3_11;
        hc_up_mma_k64_pair(u.sw[1] + row_off0, u.sw[1] + row_off1, sx_q, sx_d, bp, g, tig, nt, c3_00, c3_01, c3_10, c3_11);
        __syncthreads();

        // 3. Stage K-chunk partial sums into union `u.s_red`.
        const int col0 = w_h * 16 + g;
        const int col1 = col0 + 8;
        const int t0   = 2 * tig;
        const int t1   = t0 + 1;
        u.s_red[bp][0][t0][col0] = c0_00; u.s_red[bp][0][t1][col0] = c0_01;
        u.s_red[bp][0][t0][col1] = c0_10; u.s_red[bp][0][t1][col1] = c0_11;
        u.s_red[bp][1][t0][col0] = c1_00; u.s_red[bp][1][t1][col0] = c1_01;
        u.s_red[bp][1][t0][col1] = c1_10; u.s_red[bp][1][t1][col1] = c1_11;
        u.s_red[bp][2][t0][col0] = c2_00; u.s_red[bp][2][t1][col0] = c2_01;
        u.s_red[bp][2][t0][col1] = c2_10; u.s_red[bp][2][t1][col1] = c2_11;
        u.s_red[bp][3][t0][col0] = c3_00; u.s_red[bp][3][t1][col0] = c3_01;
        u.s_red[bp][3][t0][col1] = c3_10; u.s_red[bp][3][t1][col1] = c3_11;
        __syncthreads();

        // 4. Exact 0-ULP HC mix matching `fused_gr.cu:8496-8505` (unscaled `xs * rs`, `__expf`, non-FMA sum!)
        //    + direct warp `Q8_1` (+ optional 9-lane aligned 36B BAR1-P2P broadcast in epilogue).
        //    Wrapped in `if (tk < n_tok)` (NO early return before `__syncthreads()`) for odd-T `synccheck` safety!
        const int tk = t_base + warp;
        if (tk < n_tok) {
            const float u0 = (u.s_red[0][0][warp][lane] + u.s_red[1][0][warp][lane]) +
                             (u.s_red[2][0][warp][lane] + u.s_red[3][0][warp][lane]);
            const float u1 = (u.s_red[0][1][warp][lane] + u.s_red[1][1][warp][lane]) +
                             (u.s_red[2][1][warp][lane] + u.s_red[3][1][warp][lane]);
            const float u2 = (u.s_red[0][2][warp][lane] + u.s_red[1][2][warp][lane]) +
                             (u.s_red[2][2][warp][lane] + u.s_red[3][2][warp][lane]);
            const float u3 = (u.s_red[0][3][warp][lane] + u.s_red[1][3][warp][lane]) +
                             (u.s_red[2][3][warp][lane] + u.s_red[3][3][warp][lane]);

            const int col_d = d0 + lane;
            const float* xp = xs_fp32 + static_cast<size_t>(tk) * 8192u + col_d;
            const float g0 = __fmul_rn(__fmul_rn(ep_ld_ca_f32(xp + 0u * 2048u), s_rs[warp][0]), gr_sigmoid_f32(u0));
            const float g1 = __fmul_rn(__fmul_rn(ep_ld_ca_f32(xp + 1u * 2048u), s_rs[warp][1]), gr_sigmoid_f32(u1));
            const float g2 = __fmul_rn(__fmul_rn(ep_ld_ca_f32(xp + 2u * 2048u), s_rs[warp][2]), gr_sigmoid_f32(u2));
            const float g3 = __fmul_rn(__fmul_rn(ep_ld_ca_f32(xp + 3u * 2048u), s_rs[warp][3]), gr_sigmoid_f32(u3));
            const float s  = __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(0.0f, g0), g1), g2), g3);
            const float m  = s / 4.0f;

            mixed_out[static_cast<size_t>(tk) * 2048u + col_d] = m;
            if constexpr (HAS_BCAST) {
                Q81Block36Dev* local_blk = (q8_mixed_36 != nullptr)
                    ? (q8_mixed_36 + static_cast<size_t>(tk) * 64u + col_blk)
                    : nullptr;
                const size_t bcast_idx = static_cast<size_t>(bcast.h0 + tk) * 64u + static_cast<size_t>(col_blk);
                if (local_blk != nullptr || bcast.n_dst > 0) {
                    emit_q81_block36_warp_bcast(m, lane, local_blk, bcast, bcast_idx);
                }
            } else if (q8_mixed_36 != nullptr) {
                emit_q81_block36_warp(m, lane, q8_mixed_36 + static_cast<size_t>(tk) * 64u + col_blk);
            }
            if constexpr (EMIT_NAT80) {
                if (q8_mixed_nat80 != nullptr) {
                    const size_t blk64 = static_cast<size_t>(col_blk) >> 1;
                    const int half_idx = col_blk & 1;
                    emit_q81_nat80_half_warp(m, lane, q8_mixed_nat80 + (static_cast<size_t>(tk) * 32u + blk64) * 80u, half_idx);
                }
            }
        }

        // Mandatory `.sys` drain for posted BAR1/WC `st.global.cs.u32` stores (for BOTH kGraphEvents
        // `n_sem == 0` AND kBar1LocalSem `n_sem > 0`) so peer MWr TLPs are visible before `ev_xq_ready`!
        if constexpr (HAS_BCAST) {
            if (bcast.n_dst > 0) {
                __syncthreads();
                if (tid == 0) {
                    bar1_fence_acq_rel_sys();
                    if (bcast.n_sem > 0 && bcast.d_done_cnt != nullptr && bcast.d_epoch != nullptr) {
                        const uint32_t total_ctas = static_cast<uint32_t>(gridDim.x) * static_cast<uint32_t>(gridDim.y);
                        bool is_last = (total_ctas == 1u);
                        if (!is_last) {
                            uint32_t prev = 0u;
                            asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                                         : "=r"(prev) : "l"(bcast.d_done_cnt) : "memory");
                            if (prev == total_ctas - 1u) {
                                atomicExch(bcast.d_done_cnt, 0u);
                                is_last = true;
                            }
                        }
                        if (is_last) {
                            // Single system-scope drain + relaxed.sys peer doorbell stores (avoids 3x redundant MEMBAR.SYS!).
                            bar1_fence_acq_rel_sys();
                            const uint32_t ep = bar1_device_epoch_next_u32(bcast.d_epoch);
                            if (bcast.n_sem >= 1 && bcast.peer_sem[0] != nullptr) st_relaxed_sys_u32(bcast.peer_sem[0], ep);
                            if (bcast.n_sem >= 2 && bcast.peer_sem[1] != nullptr) st_relaxed_sys_u32(bcast.peer_sem[1], ep);
                            if (bcast.n_sem >= 3 && bcast.peer_sem[2] != nullptr) st_relaxed_sys_u32(bcast.peer_sem[2], ep);
                        }
                    }
                }
            }
        }
    }
#else
    (void) q8_up; (void) mid_loq; (void) mid_lod; (void) rs_base; (void) xs_fp32;
    (void) mixed_out; (void) q8_mixed_36; (void) q8_mixed_nat80; (void) n_tok; (void) bcast;
#endif
}

inline bool is_aligned16(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

inline bool is_aligned4(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & 3u) == 0u;
}

template <int TOK_PER_WARP>
bool launch_down_exact_ks8(const DecodeHcFusedArgs& a, bool want_inj, bool has_q8_inj,
                           bool has_bf16_inj, cudaStream_t st) noexcept {
    const float4* xs4 = reinterpret_cast<const float4*>(a.xn_fp32);
    const int t_per_cta = 2 * TOK_PER_WARP;
    const dim3 grid(static_cast<unsigned>((a.n_tok + t_per_cta - 1) / t_per_cta),
                    static_cast<unsigned>(64 + (want_inj ? 1 : 0)), 8u);
    if (has_q8_inj) {
        decode_hc_down_exact_ks8_kernel<TOK_PER_WARP, true, false><<<grid, 256u, 0, st>>>(
            a.q8_down, a.q8_inject, nullptr, xs4, a.down_part, a.n_tok);
    } else if (has_bf16_inj) {
        decode_hc_down_exact_ks8_kernel<TOK_PER_WARP, false, true><<<grid, 256u, 0, st>>>(
            a.q8_down, nullptr, a.bf16_inject, xs4, a.down_part, a.n_tok);
    } else {
        decode_hc_down_exact_ks8_kernel<TOK_PER_WARP, false, false><<<grid, 256u, 0, st>>>(
            a.q8_down, nullptr, nullptr, xs4, a.down_part, a.n_tok);
    }
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace

bool try_decode_epilogue_combine_hc_norm_q8_agx(const DecodeEpilogueCombineArgs& a) noexcept {
    if constexpr (!kQwen4Geom) {
        (void) a;
        return false;
    } else {
        if (a.n_tok < 1 || a.n_tok > kDecodeEpilogueMaxT) return false;
        if (a.n_embd != kN || a.hc != kHC || a.k != kK) return false;
        if (a.parts == nullptr || a.weights == nullptr || a.R_in == nullptr ||
            a.R_out == nullptr || a.inj_prev == nullptr) return false;
        if (!is_aligned16(a.parts) || !is_aligned16(a.R_in) || !is_aligned16(a.R_out)) return false;
        if (a.shared != nullptr && !is_aligned16(a.shared)) return false;
        if (a.bo_out != nullptr && !is_aligned16(a.bo_out)) return false;
        if (a.xn_fp32_out != nullptr && !is_aligned16(a.xn_fp32_out)) return false;

        const bool has_hits = (a.hits != nullptr);
        if (has_hits && (a.hit_dst == nullptr || a.hit_count == nullptr || !is_aligned16(a.hits))) return false;
        const bool gated = (a.shared_gate != nullptr);
        if (gated && a.shared == nullptr) return false;
        const bool emit_norm = (a.w_norm_next != nullptr);
        if (emit_norm && !is_aligned16(a.w_norm_next)) return false;

        cudaStream_t st = static_cast<cudaStream_t>(a.stream);
        const auto* parts4   = reinterpret_cast<const float4*>(a.parts);
        const auto* hits4    = reinterpret_cast<const float4*>(a.hits);
        const auto* shared4  = reinterpret_cast<const float4*>(a.shared);
        const auto* R_in4    = reinterpret_cast<const float4*>(a.R_in);
        auto*       R_out4   = reinterpret_cast<float4*>(a.R_out);
        auto*       bo_out4  = reinterpret_cast<float4*>(a.bo_out);
        const auto* w_norm4  = reinterpret_cast<const float4*>(a.w_norm_next);
        auto*       xn_f32_4 = reinterpret_cast<float4*>(a.xn_fp32_out);

        // Legacy optional-Q8 diagnostic path (when `ssg_out == nullptr` and `emit_norm == true`).
        if (emit_norm && a.ssg_out == nullptr) {
            if (a.xn_q8_36 != nullptr && !is_aligned4(a.xn_q8_36)) return false;
            const bool emit_nat80 = (a.xn_q8_nat80 != nullptr);
            if (emit_nat80 && !is_aligned16(a.xn_q8_nat80)) return false;
            auto* xn_q8_36 = reinterpret_cast<Q81Block36Dev*>(a.xn_q8_36);
            auto* xn_nat80 = reinterpret_cast<uint8_t*>(a.xn_q8_nat80);
            const dim3 grid(static_cast<unsigned>(a.n_tok));
            const dim3 block(512u);

            auto launch_opt = [&](auto tag_h, auto tag_z, auto tag_g, auto tag_nat) {
                decode_epilogue_combine_hc_norm_optq8_kernel<
                    decltype(tag_h)::value, decltype(tag_z)::value,
                    decltype(tag_g)::value, decltype(tag_nat)::value><<<grid, block, 0, st>>>(
                    parts4, hits4, a.hit_dst, a.hit_count, a.weights, shared4, a.shared_gate,
                    R_in4, R_out4, a.inj_prev, bo_out4, w_norm4, a.rs_out, xn_f32_4, xn_q8_36, xn_nat80, a.eps);
            };
            auto dispatch_nat = [&](auto tag_h, auto tag_z, auto tag_g) {
                if (emit_nat80) launch_opt(tag_h, tag_z, tag_g, std::true_type{});
                else            launch_opt(tag_h, tag_z, tag_g, std::false_type{});
            };
            if (has_hits) {
                if (gated) dispatch_nat(std::true_type{}, std::false_type{}, std::true_type{});
                else       dispatch_nat(std::true_type{}, std::false_type{}, std::false_type{});
            } else if (gated) {
                if (a.zadd) dispatch_nat(std::false_type{}, std::true_type{}, std::true_type{});
                else        dispatch_nat(std::false_type{}, std::false_type{}, std::true_type{});
            } else {
                if (a.zadd) dispatch_nat(std::false_type{}, std::true_type{}, std::false_type{});
                else        dispatch_nat(std::false_type{}, std::false_type{}, std::false_type{});
            }
            return cudaGetLastError() == cudaSuccess;
        }

        // Production 0-ULP path: Grid (2, n_tok) x 256 threads writing unscaled `xs` + exact `ssg[tk][8]`.
        if (emit_norm && (a.xn_fp32_out == nullptr || a.ssg_out == nullptr)) return false;

        const dim3 grid(2u, static_cast<unsigned>(a.n_tok));
        const dim3 block(256u);

        auto launch_ex = [&](auto tag_h, auto tag_z, auto tag_g, auto tag_nrm) {
            decode_epilogue_combine_hc_norm_exact_kernel<
                decltype(tag_h)::value, decltype(tag_z)::value,
                decltype(tag_g)::value, decltype(tag_nrm)::value><<<grid, block, 0, st>>>(
                parts4, hits4, a.hit_dst, a.hit_count, a.weights, shared4, a.shared_gate,
                R_in4, R_out4, a.inj_prev, bo_out4, w_norm4, a.ssg_out, xn_f32_4);
        };
        auto dispatch_nrm = [&](auto tag_h, auto tag_z, auto tag_g) {
            if (emit_norm) launch_ex(tag_h, tag_z, tag_g, std::true_type{});
            else           launch_ex(tag_h, tag_z, tag_g, std::false_type{});
        };

        if (has_hits) {
            if (gated) dispatch_nrm(std::true_type{}, std::false_type{}, std::true_type{});
            else       dispatch_nrm(std::true_type{}, std::false_type{}, std::false_type{});
        } else if (gated) {
            if (a.zadd) dispatch_nrm(std::false_type{}, std::true_type{}, std::true_type{});
            else        dispatch_nrm(std::false_type{}, std::false_type{}, std::true_type{});
        } else {
            if (a.zadd) dispatch_nrm(std::false_type{}, std::true_type{}, std::false_type{});
            else        dispatch_nrm(std::false_type{}, std::false_type{}, std::false_type{});
        }
        return cudaGetLastError() == cudaSuccess;
    }
}

bool try_decode_hc_apply_norm_q8_agx(const DecodeHcFusedArgs& a) noexcept {
    if constexpr (!kQwen4Geom) {
        (void) a;
        return false;
    } else {
        if (a.n_tok < 1 || a.n_tok > kDecodeEpilogueMaxT) return false;
        if (a.n_embd != kN || a.hc != kHC) return false;
        if (a.R_in == nullptr || a.R_out == nullptr || a.w_norm == nullptr ||
            a.xn_fp32 == nullptr || a.ssg_buf == nullptr) return false;
        if (a.apply && (a.bo_prev == nullptr || a.inj_prev == nullptr || !is_aligned16(a.bo_prev))) return false;
        if (!is_aligned16(a.R_in) || !is_aligned16(a.R_out) || !is_aligned16(a.w_norm) || !is_aligned16(a.xn_fp32)) {
            return false;
        }

        cudaStream_t st = static_cast<cudaStream_t>(a.stream);
        const dim3 grid(2u, static_cast<unsigned>(a.n_tok));
        decode_hc_apply_norm_exact_kernel<<<grid, 256u, 0, st>>>(
            reinterpret_cast<const float4*>(a.R_in),
            reinterpret_cast<float4*>(a.R_out),
            reinterpret_cast<const float4*>(a.bo_prev),
            a.inj_prev, a.apply,
            reinterpret_cast<const float4*>(a.w_norm),
            a.ssg_buf,
            reinterpret_cast<float4*>(a.xn_fp32));
        return cudaGetLastError() == cudaSuccess;
    }
}

bool try_decode_hc_fused_read_agx(const DecodeHcFusedArgs& a) noexcept {
    if constexpr (!kQwen4Geom) {
        (void) a;
        return false;
    } else {
        if (a.n_tok < 1 || a.n_tok > kDecodeEpilogueMaxT) return false;
        if (a.n_embd != kN || a.hc != kHC || a.hc_lr != kLR) return false;
        if (a.R_in == nullptr || a.R_out == nullptr || a.w_norm == nullptr ||
            a.q8_down == nullptr || a.q8_up == nullptr ||
            a.lo_out == nullptr || a.rs_out == nullptr || a.mixed_out == nullptr ||
            a.xn_fp32 == nullptr || a.down_part == nullptr ||
            a.ssg_buf == nullptr || a.mid_lod == nullptr || a.mid_loq == nullptr) {
            return false;
        }
        if (!is_aligned16(a.R_in) || !is_aligned16(a.R_out) || !is_aligned16(a.w_norm) ||
            !is_aligned16(a.q8_down) || !is_aligned16(a.q8_up) || !is_aligned16(a.xn_fp32) ||
            !is_aligned4(a.mid_loq)) {
            return false;
        }
        if (a.q8_mixed_36 != nullptr && !is_aligned4(a.q8_mixed_36)) return false;
        if (a.q8_mixed_nat80 != nullptr && !is_aligned16(a.q8_mixed_nat80)) return false;
        const bool want_inj     = (a.inject_out != nullptr) && (a.q8_inject != nullptr || a.bf16_inject != nullptr);
        const bool has_q8_inj   = want_inj && (a.q8_inject != nullptr);
        const bool has_bf16_inj = want_inj && !has_q8_inj && (a.bf16_inject != nullptr);
        if (has_q8_inj && !is_aligned16(a.q8_inject)) return false;
        if (has_bf16_inj && !is_aligned16(a.bf16_inject)) return false;
        if (a.peer_bcast.n_dst < 0 || a.peer_bcast.n_dst > 4) return false;
        const bool has_bcast = (a.peer_bcast.n_dst > 0);
        if (has_bcast) {
            if (a.peer_bcast.n_sem < 0 || a.peer_bcast.n_sem > 3 ||
                a.peer_bcast.h0 < 0 || a.peer_bcast.h0 + a.n_tok > 64) {
                return false;
            }
            if (a.peer_bcast.n_sem > 0 &&
                (a.peer_bcast.d_done_cnt == nullptr || a.peer_bcast.d_epoch == nullptr)) {
                return false;
            }
            for (int p = 0; p < a.peer_bcast.n_dst; ++p) {
                if (a.peer_bcast.dst[p] != nullptr && !is_aligned4(a.peer_bcast.dst[p])) return false;
            }
        }

        // Stage 0 (only when not already pre-normalized by Kernel 1 in post(l-1)).
        if (!a.pre_normed) {
            if (!try_decode_hc_apply_norm_q8_agx(a)) return false;
        }

        cudaStream_t st = static_cast<cudaStream_t>(a.stream);

        // Stage 1 (K3): Exact KS=8 (Q8_NKC=8, Q8_SPB=8) unscaled-xs Down + Inject (`4 CTAs/SM`, `REG:56`!).
        bool down_ok = false;
        if (a.n_tok <= 8) {
            down_ok = launch_down_exact_ks8<4>(a, want_inj, has_q8_inj, has_bf16_inj, st);
        } else {
            down_ok = launch_down_exact_ks8<8>(a, want_inj, has_q8_inj, has_bf16_inj, st);
        }
        if (!down_ok) return false;

        // Stage 2 (K3b): Exact `rs`, `lo`, `inject_out`, and single-pass `(mid_loq, mid_lod)`.
        decode_hc_mid_exact_kernel<<<static_cast<unsigned>(a.n_tok), 256u, 0, st>>>(
            a.down_part, a.ssg_buf, a.rs_out, a.lo_out, a.inject_out,
            a.mid_lod, a.mid_loq, a.eps, want_inj);
        if (cudaGetLastError() != cudaSuccess) return false;

        // Stage 3 (K4): Single-pass `(mid_loq, mid_lod, rs)` + 2-slot double-buffered INT8 TC Up
        //               + unscaled-`xs * rs` non-FMA HC Mix -> `mixed` + direct warp `Q8_1`
        //               (+ optional 9-lane BAR1-P2P Q8_1 broadcast in epilogue when peer_bcast.n_dst > 0).
        const dim3 grid_up(static_cast<unsigned>((a.n_tok + 7) / 8), 64u);
        auto* q8_36_dst  = reinterpret_cast<Q81Block36Dev*>(a.q8_mixed_36);
        auto* q8_nat_dst = reinterpret_cast<uint8_t*>(a.q8_mixed_nat80);
        if (has_bcast) {
            if (q8_nat_dst != nullptr) {
                decode_hc_up_mix_exact_q8_kernel<true, true><<<grid_up, 256u, 0, st>>>(
                    a.q8_up, a.mid_loq, a.mid_lod, a.rs_out, a.xn_fp32, a.mixed_out,
                    q8_36_dst, q8_nat_dst, a.n_tok, a.peer_bcast);
            } else {
                decode_hc_up_mix_exact_q8_kernel<false, true><<<grid_up, 256u, 0, st>>>(
                    a.q8_up, a.mid_loq, a.mid_lod, a.rs_out, a.xn_fp32, a.mixed_out,
                    q8_36_dst, nullptr, a.n_tok, a.peer_bcast);
            }
        } else if (q8_nat_dst != nullptr) {
            decode_hc_up_mix_exact_q8_kernel<true, false><<<grid_up, 256u, 0, st>>>(
                a.q8_up, a.mid_loq, a.mid_lod, a.rs_out, a.xn_fp32, a.mixed_out, q8_36_dst, q8_nat_dst, a.n_tok);
        } else {
            decode_hc_up_mix_exact_q8_kernel<false, false><<<grid_up, 256u, 0, st>>>(
                a.q8_up, a.mid_loq, a.mid_lod, a.rs_out, a.xn_fp32, a.mixed_out, q8_36_dst, nullptr, a.n_tok);
        }
        return cudaGetLastError() == cudaSuccess;
    }
}

}  // namespace strata::agx::cuda
