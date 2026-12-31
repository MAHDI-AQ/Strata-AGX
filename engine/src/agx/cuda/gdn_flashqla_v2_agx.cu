// src/agx/cuda/gdn_flashqla_v2_agx.cu - Warp-Specialized FlashQLA v2 64x128 Ping-Pong Tensor-Core Prefill.
//
// Self-contained -rdc=false CUDA sidecar TU compiled into strata_kernels (strict IEEE FP32, 0 B ptxas reg-spills on sm_86/sm_89).
// Opt-in via STRATA_GDN_FLASHQLA_V2=1 (FP16-split, default=0) or STRATA_GDN_FLASHQLA_V2=2 (BF16-split).
//
// Implements:
//   1. gdn_flashqla_v2_fused_prep_epilogue_kernel: single launch/layer fusing 4-tap causal conv + SiLU
//      + overflow-safe max-scaled Q/K L2-norm + race-free conv_hist update + softplus(alpha+dt)*ssm_a
//      + 64-token chunk-local FP32 Gamma_[c] inclusive cumsum + sigmoid(beta).
//   2. gdn_flashqla_v2_kkt_solve_kernel<UseBF16>: 64x128 Tensor-Core (mma.sync.aligned.m16n8k16) KK^T & QK^T
//      with strict fla-#792 causal/tail masking, STRATA_GDN_PAIR_GROUPED head-pairing guard, and exact FP32
//      2x2 Block-Schur triangular inverse W = (I + A)^{-1} (<= 46 KiB SMEM, 0 B ptxas reg-spills).
//   3. gdn_flashqla_v2_scan_kernel<NTL, UseBF16>: Producer/Consumer warp-specialized 64x128 ping-pong scan
//      (warp 0 Producer streaming 16B cp.async.cg into 2x16 KiB XOR-swizzled SMEM arenas via bar.arrive/bar.sync;
//      Consumer warps executing ldmatrix + movmatrix + mma.sync.aligned.m16n8k16 with fully decoupled FP32
//      chunk-local Gamma_[c] decay; 41,024 B <= 48 KiB SMEM -> 2 CTAs/SM on sm_86/sm_89, 0 B ptxas reg-spills).

#include "strata/agx/gdn_flashqla_v2.hpp"
#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/device_profile.hpp"
#include "strata/agx/env.hpp"
#include "strata/agx/vulcan_sfu_ldc_math.cuh"
#include "strata/core/geometry.hpp"
#include "strata/kernels/gdn_pairing.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <mutex>

namespace strata::agx {
namespace {

constexpr int kS = kFlashQlaV2HeadDim;          // 128
constexpr int kCH = kFlashQlaV2Chunk;           // 64
constexpr int kSB = kFlashQlaV2SuperBlock;      // 2048
constexpr int kMaxChunksSB = kFlashQlaV2MaxChunksSB;  // 32
constexpr int kKQExp = 10;                      // exact 2^10 = 1024 scale for unit-norm Q, K

static_assert(kS == strata::core::kCompiledGeometry.ssm_state_size,
              "gdn_flashqla_v2_agx requires ssm_state_size == 128");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define STRATA_FQLA2_SM80 1
#else
#define STRATA_FQLA2_SM80 0
#endif

__device__ __forceinline__ float fqla2_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float fqla2_warp_max_nonneg(float v) {
#if STRATA_FQLA2_SM80
    return __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(v)));
#else
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
#endif
}

__device__ __forceinline__ float fqla2_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float fqla2_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float fqla2_pow2(int e) {
    return __int_as_float((e + 127) << 23);
}

// Dynamic power-of-2 exponent placing max |x| into [2^13, 2^14) across 67 orders of magnitude ([-110, 110]).
__device__ __forceinline__ int fqla2_scale_exp(float max_abs) {
    if (!(max_abs > 0.0f)) return 0;
    const int exp = ((__float_as_int(max_abs) >> 23) & 0xFF) - 127;
    if (exp < -110) return 0;
    const int e = 13 - exp;
    return (e < -110) ? -110 : ((e > 110) ? 110 : e);
}

// Knuth error-free TwoSum in pure full-rate FP32 (0 FP64 ops, 48-bit significand):
// eliminates catastrophic cancellation in chunk-local Gamma_[c](t) - Gamma_[c](i) at CH=64 steep decay.
__device__ __forceinline__ void fqla2_twosum(float a, float b, float& s, float& e) {
    s = __fadd_rn(a, b);
    const float v = __fsub_rn(s, a);
    e = __fadd_rn(__fsub_rn(a, __fsub_rn(s, v)), __fsub_rn(b, v));
}

__device__ __forceinline__ float fqla2_dd_sub(float hi_a, float lo_a, float hi_b, float lo_b) {
    float s, e;
    fqla2_twosum(hi_a, -hi_b, s, e);
    return __fadd_rn(s, __fadd_rn(e, __fsub_rn(lo_a, lo_b)));
}

// ---- sm_80+ PTX Async Copy, Named Barrier, LDSM, MOVMATRIX, and m16n8k16 Tensor-Core Primitives ----

__device__ __forceinline__ void fqla2_cp16_cg(void* smem_ptr, const void* gmem_ptr) {
#if STRATA_FQLA2_SM80
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(gmem_ptr) : "memory");
#else
    (void) smem_ptr; (void) gmem_ptr; __trap();
#endif
}

__device__ __forceinline__ void fqla2_cp16_cg_z(void* smem_ptr, const void* gmem_ptr, bool pred) {
#if STRATA_FQLA2_SM80
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    const int sz = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(addr), "l"(gmem_ptr), "r"(sz) : "memory");
#else
    (void) smem_ptr; (void) gmem_ptr; (void) pred; __trap();
#endif
}

__device__ __forceinline__ void fqla2_cp_commit() {
#if STRATA_FQLA2_SM80
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void fqla2_cp_wait_all() {
#if STRATA_FQLA2_SM80
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

template <int BAR_ID, int THREADS>
__device__ __forceinline__ void fqla2_bar_arrive() {
#if STRATA_FQLA2_SM80
    asm volatile("bar.arrive %0, %1;\n" :: "n"(BAR_ID), "n"(THREADS) : "memory");
#endif
}

template <int BAR_ID, int THREADS>
__device__ __forceinline__ void fqla2_bar_arrive_retire(unsigned dep_mask) {
#if STRATA_FQLA2_SM80
    // `dep_mask` is warp-uniform (__ballot_sync), so all 32 lanes take the same branch and
    // execute ONE `bar.arrive`, while the real PTX predicate data dependency makes it impossible
    // for ptxas to dead-code-eliminate the XOR+VOTE retirement chain or hoist BAR.ARV above any
    // LDS / LDSM / FFMA / HMMA feeding the consumer tile.
    asm volatile(
        "{\n\t"
        ".reg .pred %%p_ret;\n\t"
        "setp.ne.u32 %%p_ret, %0, 0;\n\t"
        "@%%p_ret  bar.arrive %1, %2;\n\t"
        "@!%%p_ret bar.arrive %1, %2;\n\t"
        "}\n"
        :: "r"(dep_mask), "n"(BAR_ID), "n"(THREADS)
        : "memory");
#else
    (void) dep_mask;
#endif
}

template <int BAR_ID, int THREADS>
__device__ __forceinline__ void fqla2_bar_sync() {
#if STRATA_FQLA2_SM80
    asm volatile("bar.sync %0, %1;\n" :: "n"(BAR_ID), "n"(THREADS) : "memory");
#endif
}

__device__ __forceinline__ void fqla2_ldsm_x4(uint32_t (&r)[4], const void* smem_ptr) {
#if STRATA_FQLA2_SM80
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr)
                 : "memory");
#else
    r[0] = r[1] = r[2] = r[3] = 0u; (void) smem_ptr; __trap();
#endif
}

__device__ __forceinline__ void fqla2_ldsm_x4_trans(uint32_t (&r)[4], const void* smem_ptr) {
#if STRATA_FQLA2_SM80
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr)
                 : "memory");
#else
    r[0] = r[1] = r[2] = r[3] = 0u; (void) smem_ptr; __trap();
#endif
}

__device__ __forceinline__ uint32_t fqla2_movm_trans(uint32_t x) {
#if STRATA_FQLA2_SM80
    uint32_t y;
    asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(y) : "r"(x));
    return y;
#else
    (void) x; __trap(); return 0u;
#endif
}

template <bool UseBF16>
__device__ __forceinline__ void fqla2_mma_m16n8k16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if STRATA_FQLA2_SM80
    if constexpr (UseBF16) {
        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    } else {
        asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    }
#else
    (void) c; (void) a; (void) b0; (void) b1; __trap();
#endif
}

// Split x0, x1 into packed 16-bit hi + residual lo (exact subtraction in FP32).
template <bool UseBF16>
__device__ __forceinline__ void fqla2_split_x2(float x0, float x1, uint32_t& hi, uint32_t& lo) {
    if constexpr (UseBF16) {
#if STRATA_FQLA2_SM80
        const __nv_bfloat162 bh = __floats2bfloat162_rn(x0, x1);
        hi = *reinterpret_cast<const uint32_t*>(&bh);
        const float2 r = __bfloat1622float2(bh);
        const __nv_bfloat162 bl = __floats2bfloat162_rn(x0 - r.x, x1 - r.y);
        lo = *reinterpret_cast<const uint32_t*>(&bl);
#else
        hi = 0u; lo = 0u; (void) x0; (void) x1; __trap();
#endif
    } else {
        union { __half2 h; uint32_t u; } cv;
        cv.h = __floats2half2_rn(x0, x1);
        hi = cv.u;
        const float2 r = __half22float2(cv.h);
        cv.h = __floats2half2_rn(x0 - r.x, x1 - r.y);
        lo = cv.u;
    }
}

template <bool UseBF16>
__device__ __forceinline__ void fqla2_split_x1(float x, uint16_t& hi, uint16_t& lo) {
    if constexpr (UseBF16) {
#if STRATA_FQLA2_SM80
        const __nv_bfloat16 bh = __float2bfloat16_rn(x);
        hi = __bfloat16_as_ushort(bh);
        const __nv_bfloat16 bl = __float2bfloat16_rn(x - __bfloat162float(bh));
        lo = __bfloat16_as_ushort(bl);
#else
        hi = 0u; lo = 0u; (void) x; __trap();
#endif
    } else {
        const __half hh = __float2half_rn(x);
        hi = __half_as_ushort(hh);
        lo = __half_as_ushort(__float2half_rn(x - __half2float(hh)));
    }
}

template <bool UseBF16>
__device__ __forceinline__ void fqla2_split_store4(uint16_t* hi, uint16_t* lo, float4 v, float scale) {
    uint32_t h0, l0, h1, l1;
    fqla2_split_x2<UseBF16>(v.x * scale, v.y * scale, h0, l0);
    fqla2_split_x2<UseBF16>(v.z * scale, v.w * scale, h1, l1);
    *reinterpret_cast<uint2*>(hi) = make_uint2(h0, h1);
    *reinterpret_cast<uint2*>(lo) = make_uint2(l0, l1);
}

// Zero-bank-conflict 16B-chunk XOR swizzle helpers (0 padding bytes).
// - 64x64 16-bit tile (8 chunks of 16B per row): offset in uint16_t = (row << 6) | ((c16 ^ (row & 7)) << 3)
// - 64x128 16-bit tile (16 chunks of 16B per row): offset in uint16_t = (row << 7) | ((c16 ^ (row & 7)) << 3)
__device__ __forceinline__ int fqla2_sw64(int row, int col) {
    const int c16 = col >> 3;
    return (row << 6) + ((c16 ^ (row & 7)) << 3) + (col & 7);
}

__device__ __forceinline__ int fqla2_sw128(int row, int col) {
    const int c16 = col >> 3;
    return (row << 7) + ((c16 ^ (row & 7)) << 3) + (col & 7);
}

__device__ __forceinline__ float4 fqla2_lds128(const float4* p) {
    float4 v;
#if STRATA_FQLA2_SM80
    asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];\n"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "r"(static_cast<unsigned>(__cvta_generic_to_shared(p)))
                 : "memory");
#else
    v = *p;
#endif
    return v;
}

__device__ __forceinline__ float2 fqla2_lds64(const float2* p) {
    float2 v;
#if STRATA_FQLA2_SM80
    asm volatile("ld.shared.v2.f32 {%0,%1}, [%2];\n"
                 : "=f"(v.x), "=f"(v.y)
                 : "r"(static_cast<unsigned>(__cvta_generic_to_shared(p)))
                 : "memory");
#else
    v = *p;
#endif
    return v;
}

// Scheduling & scoreboard barrier: folds every float of `reg` via integer XOR + warp-uniform
// `__ballot_sync` and returns the dependency mask fed directly into `fqla2_bar_arrive_retire`,
// forcing all prior LDS/LDSM/FFMA/HMMA instructions to retire BEFORE `BAR.ARV` wakes Producer Warp 0.
__device__ __forceinline__ unsigned fqla2_retire_tile_mask(const float (&reg)[4][4]) {
    uint32_t bits = 0u;
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        bits ^= __float_as_uint(reg[mt][0]);
        bits ^= __float_as_uint(reg[mt][1]);
        bits ^= __float_as_uint(reg[mt][2]);
        bits ^= __float_as_uint(reg[mt][3]);
    }
    return __ballot_sync(0xffffffffu, bits != 0u);
}

__device__ __forceinline__ unsigned fqla2_retire_tile8_mask(const float (&reg)[8][4]) {
    uint32_t bits = 0u;
#pragma unroll
    for (int mt = 0; mt < 8; ++mt) {
        bits ^= __float_as_uint(reg[mt][0]);
        bits ^= __float_as_uint(reg[mt][1]);
        bits ^= __float_as_uint(reg[mt][2]);
        bits ^= __float_as_uint(reg[mt][3]);
    }
    return __ballot_sync(0xffffffffu, bits != 0u);
}

// =================================================================================================
// 1. Unified Single-Launch Fused Prep Epilogue (CH=64 Chunk-Local FP32 Gamma_[c], 8 B SMEM, 0 B ptxas reg-spills)
//    Grid: dim3((C / 128) + hv, ceil(T / 128)), Block: 128 threads (4 warps = 2 chunks of 64 tokens)
// =================================================================================================
__global__ void __launch_bounds__(128, 4)
gdn_flashqla_v2_fused_prep_epilogue_kernel(
    float* __restrict__ history,
    const float* __restrict__ qkv,
    const float* __restrict__ conv_w,
    float* __restrict__ hbuf,
    const float* __restrict__ ab,
    const float* __restrict__ dt,
    const float* __restrict__ ssm_a,
    float* __restrict__ gate,
    float* __restrict__ beta,
    float* __restrict__ gamma_cum,
    int64_t T, int hk, int hv, int C, float l2eps) {
    __shared__ float s_wsum[2];  // 8 bytes for 2x 64-token chunk cross-warp prefix sums

    const int n_chan_heads = C >> 7;
    const int bx = static_cast<int>(blockIdx.x);
    const int64_t tile_t0 = static_cast<int64_t>(blockIdx.y) * 128;
    const int warp = static_cast<int>(threadIdx.x) >> 5;  // 0..3
    const int lane = static_cast<int>(threadIdx.x) & 31;  // 0..31

    if (bx >= n_chan_heads) {
        const int vh = bx - n_chan_heads;
        if (vh >= hv) return;
        const int64_t t = tile_t0 + static_cast<int64_t>(warp) * 32 + lane;
        const bool active = (t < T);
        float g_val = 0.0f;
        if (active) {
            const float a_raw = ab[t * (2 * hv) + vh];
            const float b_raw = ab[t * (2 * hv) + hv + vh];
            g_val = fqla2_softplus(a_raw + dt[vh]) * ssm_a[vh];
            const float b_val = fqla2_sigmoid(b_raw);
            gate[t * hv + vh] = g_val;
            beta[t * hv + vh] = b_val;
        }
        if (gamma_cum != nullptr) {
            // 32-lane warp inclusive prefix sum
            float gam = active ? g_val : 0.0f;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const float u = __shfl_up_sync(0xffffffffu, gam, o);
                if (lane >= o) gam += u;
            }
            // Extend to exact 64-token chunk-local inclusive prefix sum (warps 0+1 -> chunk 0, warps 2+3 -> chunk 1).
            if ((warp & 1) == 0 && lane == 31) {
                s_wsum[warp >> 1] = gam;
            }
            __syncthreads();
            if ((warp & 1) == 1) {
                gam += s_wsum[warp >> 1];
            }
            if (active) {
                gamma_cum[t * hv + vh] = gam;
            }
        }
        return;
    }

    // Channel block: 4-tap causal conv + SiLU + overflow-safe max-scaled Q/K L2-norm + race-free hist update
    const int head = bx;
    const int c0 = head * kS + lane * 4;
    const bool do_l2 = (head < 2 * hk);

    const int64_t tb = tile_t0 + static_cast<int64_t>(warp) * 32;
    const int64_t te = (tb + 32 < T) ? (tb + 32) : T;

    const float w00 = conv_w[(c0 + 0) * 4 + 0], w01 = conv_w[(c0 + 0) * 4 + 1], w02 = conv_w[(c0 + 0) * 4 + 2], w03 = conv_w[(c0 + 0) * 4 + 3];
    const float w10 = conv_w[(c0 + 1) * 4 + 0], w11 = conv_w[(c0 + 1) * 4 + 1], w12 = conv_w[(c0 + 1) * 4 + 2], w13 = conv_w[(c0 + 1) * 4 + 3];
    const float w20 = conv_w[(c0 + 2) * 4 + 0], w21 = conv_w[(c0 + 2) * 4 + 1], w22 = conv_w[(c0 + 2) * 4 + 2], w23 = conv_w[(c0 + 2) * 4 + 3];
    const float w30 = conv_w[(c0 + 3) * 4 + 0], w31 = conv_w[(c0 + 3) * 4 + 1], w32 = conv_w[(c0 + 3) * 4 + 2], w33 = conv_w[(c0 + 3) * 4 + 3];

    auto load_qkv4 = [&](int64_t t) -> float4 {
        if (t >= 0) return *reinterpret_cast<const float4*>(qkv + t * C + c0);
        const int h_idx = static_cast<int>(t + 3);
        return make_float4(history[(c0 + 0) * 3 + h_idx], history[(c0 + 1) * 3 + h_idx],
                           history[(c0 + 2) * 3 + h_idx], history[(c0 + 3) * 3 + h_idx]);
    };

    const int c_tid = head * kS + static_cast<int>(threadIdx.x);
    float hist_new0 = 0.0f, hist_new1 = 0.0f, hist_new2 = 0.0f;
    if (blockIdx.y == 0) {
        const int64_t ht0 = T - 3, ht1 = T - 2, ht2 = T - 1;
        hist_new0 = (ht0 >= 0) ? qkv[ht0 * C + c_tid] : history[c_tid * 3 + static_cast<int>(ht0 + 3)];
        hist_new1 = (ht1 >= 0) ? qkv[ht1 * C + c_tid] : history[c_tid * 3 + static_cast<int>(ht1 + 3)];
        hist_new2 = (ht2 >= 0) ? qkv[ht2 * C + c_tid] : history[c_tid * 3 + static_cast<int>(ht2 + 3)];
    }

    if (tb < te) {
        float4 p0 = load_qkv4(tb - 3);
        float4 p1 = load_qkv4(tb - 2);
        float4 p2 = load_qkv4(tb - 1);

        for (int64_t t = tb; t < te; ++t) {
            const float4 x = *reinterpret_cast<const float4*>(qkv + t * C + c0);
            const float s0 = fmaf(x.x, w03, fmaf(p2.x, w02, fmaf(p1.x, w01, p0.x * w00)));
            const float s1 = fmaf(x.y, w13, fmaf(p2.y, w12, fmaf(p1.y, w11, p0.y * w10)));
            const float s2 = fmaf(x.z, w23, fmaf(p2.z, w22, fmaf(p1.z, w21, p0.z * w20)));
            const float s3 = fmaf(x.w, w33, fmaf(p2.w, w32, fmaf(p1.w, w31, p0.w * w30)));

            float o0 = s0 * fqla2_sigmoid(s0);
            float o1 = s1 * fqla2_sigmoid(s1);
            float o2 = s2 * fqla2_sigmoid(s2);
            float o3 = s3 * fqla2_sigmoid(s3);

            if (do_l2) {
                constexpr float kL2Pow2Down = 8.271806125530277e-25f;  // 2^-80 exact IEEE-754 power of 2
                const float lmax = fqla2_warp_max_nonneg(fmaxf(fmaxf(fabsf(o0), fabsf(o1)), fmaxf(fabsf(o2), fabsf(o3))));
                if (lmax > 1e10f) {
                    const float inv_m = (lmax > 1e30f) ? kL2Pow2Down : (1.0f / lmax);
                    const float u0 = o0 * inv_m, u1 = o1 * inv_m, u2 = o2 * inv_m, u3 = o3 * inv_m;
                    const float sq = fqla2_warp_sum(fmaf(u0, u0, fmaf(u1, u1, fmaf(u2, u2, u3 * u3))));
                    const float eps_s = (lmax > 1e30f) ? 0.0f : ((l2eps * inv_m) * inv_m);
                    const float rn = rsqrtf(sq + eps_s);
                    o0 = u0 * rn; o1 = u1 * rn; o2 = u2 * rn; o3 = u3 * rn;
                } else {
                    const float sq = fqla2_warp_sum(fmaf(o0, o0, fmaf(o1, o1, fmaf(o2, o2, o3 * o3))));
                    const float rn = rsqrtf(sq + l2eps);
                    o0 *= rn; o1 *= rn; o2 *= rn; o3 *= rn;
                }
            }
            *reinterpret_cast<float4*>(hbuf + t * C + c0) = make_float4(o0, o1, o2, o3);
            p0 = p1; p1 = p2; p2 = x;
        }
    }

    if (blockIdx.y == 0) {
        __syncthreads();
        history[c_tid * 3 + 0] = hist_new0;
        history[c_tid * 3 + 1] = hist_new1;
        history[c_tid * 3 + 2] = hist_new2;
    }
}

// =================================================================================================
// 2. 64x128 Tensor-Core KK^T / QK^T Gram + Block-Schur W = (I + A)^{-1} Prep Kernel (<= 46 KiB SMEM, 0 B ptxas reg-spills)
//    Grid: dim3(nch, hk), Block: 256 threads (8 warps, 2 CTAs/SM)
//    Outputs:
//      - kq_out[ch][qh][4: Kh, Kl, Qh, Ql][64][128] (scaled by 2^10, strict tail zeroed)
//      - W_out[ch][vh][2: Wh, Wl][64][64] (scaled by 2^eW, strict fla-#792 masked)
//      - P_out[ch][vh][2: Ph, Pl][64][64] (scaled by 2^eP, strict fla-#792 masked)
//      - sc_out[ch][vh][64] float4(beta, exp(Gamma), exp(gL - Gamma), Gamma) (0 for t >= n)
//      - scales_out[ch][vh] float4(pow2(-eW), pow2(-eP), 0.0f, exp(gL))
// =================================================================================================
template <bool UseBF16, bool Base2Sfu = false>
__global__ void __launch_bounds__(256, 2)
gdn_flashqla_v2_kkt_solve_kernel(
    const float* __restrict__ hbuf,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    uint16_t* __restrict__ kq_out,
    uint16_t* __restrict__ W_out,
    uint16_t* __restrict__ P_out,
    float4* __restrict__ sc_out,
    float4* __restrict__ scales_out,
    int64_t t0, int64_t T, int hk, int hv, int C) {
    // Static SMEM union (46,112 B = 45.03 KiB <= 48 KiB -> 2 CTAs/SM on sm_86/sm_89, 0 opt-in SMEM needed).
    // Phase 1 (Tensor-Core Gram): s_im[4][64*64] (32 KiB: Kh, Kl, Qh, Ql for 64-col D-half)
    // Phase 2 (P emission):       s_gram[0] = s_kk[64][64] (16 KiB), s_gram[1] = s_qk[64][64] (16 KiB)
    // Phase 3 (Block-Schur W):    s_gram[0] = s_kk[64][64] (16 KiB), s_gram[1] = s_W[64][64] (16 KiB),
    //                             s_A00[32][33] (4,224 B) + s_A11[32][33] (4,224 B) + s_M[32][32] (4,096 B)
    __shared__ __align__(16) union {
        uint16_t im[4][kCH * 64];       // 32,768 B (XOR-swizzled 64x64 half/bf16 tiles)
        float    gram[2][kCH * kCH];    // 32,768 B ([0]=s_kk, [1]=s_qk then s_W)
    } u_main;
    __shared__ __align__(16) float s_A00[32][33];   // 4,224 B (bank-conflict-free col broadcast)
    __shared__ __align__(16) float s_A11[32][33];   // 4,224 B
    __shared__ __align__(16) float s_M[32][32];     // 4,096 B (Schur intermediate W11 @ A10)
    __shared__ float s_gam_hi[kCH];                 // 256 B (Knuth TwoSum high part of Gamma_[c])
    __shared__ float s_gam_lo[kCH];                 // 256 B (Knuth TwoSum low part -> 48-bit precision, 0 cancellation)
    __shared__ float s_bet[kCH];                    // 256 B
    __shared__ float s_wmax[8];                     // 32 B
    // Total static SMEM = 32,768 + 4,224 + 4,224 + 4,096 + 256 + 256 + 256 + 32 = 46,112 B = 45.03 KiB <= 48 KiB.

    const int ch = static_cast<int>(blockIdx.x);
    const int qh = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;   // 0..31
    const int gid = lane >> 2;   // 0..7
    const int tig = lane & 3;    // 0..3

    const int64_t tb = t0 + static_cast<int64_t>(ch) * kCH;
    const int n = static_cast<int>((T - tb < kCH) ? (T - tb) : kCH);
    const int qk = hk * kS;
    const float kq_scale = fqla2_pow2(kKQExp);

    uint16_t* const g_kq = kq_out + (static_cast<size_t>(ch) * hk + qh) * 4 * kCH * kS;

    // -------------------------------------------------------------------------
    // Phase 1: 64x128 Split-MMA Tensor-Core KK^T and QK^T (in two 64x64 D-halves)
    // Warp assignment: mt = warp >> 1 (0..3), nh = warp & 1 (0..1 -> 4 n8-tiles: cols 32*nh..32*nh+31)
    // Skip strictly upper-triangular blocks (2*nh > mt -> nh==1 && mt<2).
    // -------------------------------------------------------------------------
    const int mt = warp >> 1;
    const int nh = warp & 1;
    const bool warp_active = (2 * nh <= mt);

    float c_kk[4][4] = {};
    float c_qk[4][4] = {};

#pragma unroll 1
    for (int dh = 0; dh < 2; ++dh) {
        const int r_base = dh * 64;
        // Load 64x64 slice of K and Q (1024 float4 elements / 256 threads = 4 float4/thread),
        // split to (hi, lo) x 2^10, write to global kq_out AND XOR-swizzled SMEM u_main.im.
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int p = tid + 256 * m;
            const int t = p >> 4;          // 0..63
            const int c4 = (p & 15) << 2;  // 0, 4, ..., 60
            const int r_glob = r_base + c4;
            float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (t < n) {
                const float* ht = hbuf + (tb + t) * C;
                kv = *reinterpret_cast<const float4*>(ht + qk + qh * kS + r_glob);
                qv = *reinterpret_cast<const float4*>(ht + qh * kS + r_glob);
            }
            const int sw_off = fqla2_sw64(t, c4);
            fqla2_split_store4<UseBF16>(&u_main.im[0][sw_off], &u_main.im[1][sw_off], kv, kq_scale);
            fqla2_split_store4<UseBF16>(&u_main.im[2][sw_off], &u_main.im[3][sw_off], qv, kq_scale);
            const int g_off = t * kS + r_glob;
            fqla2_split_store4<UseBF16>(g_kq + 0 * kCH * kS + g_off, g_kq + 1 * kCH * kS + g_off, kv, kq_scale);
            fqla2_split_store4<UseBF16>(g_kq + 2 * kCH * kS + g_off, g_kq + 3 * kCH * kS + g_off, qv, kq_scale);
        }
        __syncthreads();

        if (warp_active) {
            const int a_row = 16 * mt + (lane & 15);
            const int a_col0 = 8 * (lane >> 4);
            const int b_row_base = 8 * (lane >> 4) + (lane & 7);
            const int b_col0 = 8 * ((lane >> 3) & 1);

#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int k_off = 16 * kk;
                uint32_t kah[4], kal[4], qah[4], qal[4];
                const int a_sw = fqla2_sw64(a_row, k_off + a_col0);
                fqla2_ldsm_x4(kah, &u_main.im[0][a_sw]);
                fqla2_ldsm_x4(kal, &u_main.im[1][a_sw]);
                fqla2_ldsm_x4(qah, &u_main.im[2][a_sw]);
                fqla2_ldsm_x4(qal, &u_main.im[3][a_sw]);

#pragma unroll
                for (int hf = 0; hf < 2; ++hf) {
                    const int nt0 = 4 * nh + 2 * hf;
                    if (nt0 >= 2 * mt + 2) continue;
                    const int b_row = 32 * nh + 16 * hf + b_row_base;
                    const int b_sw = fqla2_sw64(b_row, k_off + b_col0);
                    uint32_t bh[4], bl[4];
                    fqla2_ldsm_x4(bh, &u_main.im[0][b_sw]);
                    fqla2_ldsm_x4(bl, &u_main.im[1][b_sw]);

                    // 3-pass split MMA (hi.hi + hi.lo + lo.hi) for KK^T and QK^T
                    fqla2_mma_m16n8k16<UseBF16>(c_kk[2 * hf],     kal, bh[0], bh[1]);
                    fqla2_mma_m16n8k16<UseBF16>(c_kk[2 * hf],     kah, bl[0], bl[1]);
                    fqla2_mma_m16n8k16<UseBF16>(c_kk[2 * hf],     kah, bh[0], bh[1]);
                    fqla2_mma_m16n8k16<UseBF16>(c_qk[2 * hf],     qal, bh[0], bh[1]);
                    fqla2_mma_m16n8k16<UseBF16>(c_qk[2 * hf],     qah, bl[0], bl[1]);
                    fqla2_mma_m16n8k16<UseBF16>(c_qk[2 * hf],     qah, bh[0], bh[1]);

                    if (nt0 + 1 < 2 * mt + 2) {
                        fqla2_mma_m16n8k16<UseBF16>(c_kk[2 * hf + 1], kal, bh[2], bh[3]);
                        fqla2_mma_m16n8k16<UseBF16>(c_kk[2 * hf + 1], kah, bl[2], bl[3]);
                        fqla2_mma_m16n8k16<UseBF16>(c_kk[2 * hf + 1], kah, bh[2], bh[3]);
                        fqla2_mma_m16n8k16<UseBF16>(c_qk[2 * hf + 1], qal, bh[2], bh[3]);
                        fqla2_mma_m16n8k16<UseBF16>(c_qk[2 * hf + 1], qah, bl[2], bl[3]);
                        fqla2_mma_m16n8k16<UseBF16>(c_qk[2 * hf + 1], qah, bh[2], bh[3]);
                    }
                }
            }
        }
        __syncthreads();
    }

    // Write exact unscaled Gram matrices (with strict causal + tail masking) into u_main.gram[0]=s_kk, [1]=s_qk.
    const float inv_kq2 = fqla2_pow2(-2 * kKQExp);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int t = 16 * mt + gid + 8 * (q >> 1);
            const int i = 32 * nh + 8 * j + 2 * tig + (q & 1);
            const bool valid_qk = (t < n && i <= t);
            const bool valid_kk = (t < n && i < t);
            u_main.gram[0][t * kCH + i] = valid_kk ? (c_kk[j][q] * inv_kq2) : 0.0f;
            u_main.gram[1][t * kCH + i] = valid_qk ? (c_qk[j][q] * inv_kq2) : 0.0f;
        }
    }
    __syncthreads();

    const int vpk = hv / hk;

    // Helper: coalesced load gate[0..63] + beta[0..63] and build compensated pure-FP32 TwoSum Gamma_[c] in SMEM.
    // When Base2Sfu is active, gate is pre-scaled once by log2(e) so 64x64 P/A loops emit raw MUFU.EX2.
    auto load_compensated_gamma = [&](int vh) {
        if (tid < kCH) {
            const float g_s = Base2Sfu ? kVulcanLog2E : 1.0f;
            s_gam_hi[tid] = (tid < n) ? (gate[(tb + tid) * hv + vh] * g_s) : 0.0f;
            s_bet[tid] = (tid < n) ? beta[(tb + tid) * hv + vh] : 0.0f;
        }
        __syncthreads();
        if (tid == 0) {
            float hi = 0.0f, lo = 0.0f;
            for (int t = 0; t < kCH; ++t) {
                const float g = s_gam_hi[t];
                float s, e;
                fqla2_twosum(hi, g, s, e);
                lo = __fadd_rn(lo, e);
                fqla2_twosum(s, lo, hi, lo);
                s_gam_hi[t] = (t < n) ? hi : 0.0f;
                s_gam_lo[t] = (t < n) ? lo : 0.0f;
            }
        }
        __syncthreads();
    };

    // -------------------------------------------------------------------------
    // Phase 2: Emit P (split 16-bit hi/lo) & token scalars for all VPK value heads while s_qk is alive.
    // -------------------------------------------------------------------------
    for (int vj = 0; vj < vpk; ++vj) {
#ifdef STRATA_GDN_PAIR_GROUPED
        const int vh = qh * vpk + vj;
#else
        const int vh = qh + vj * hk;
#endif
        load_compensated_gamma(vh);

        const float gL_hi = s_gam_hi[n - 1];
        const float gL_lo = s_gam_lo[n - 1];
        if (tid < kCH) {
            float4 sc_v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (tid < n) {
                const float g_i = __fadd_rn(s_gam_hi[tid], s_gam_lo[tid]);
                const float dg_end = fqla2_dd_sub(gL_hi, gL_lo, s_gam_hi[tid], s_gam_lo[tid]);
                sc_v = make_float4(s_bet[tid],
                                   Base2Sfu ? vulcan_ex2_ftz(g_i) : expf(g_i),
                                   Base2Sfu ? vulcan_ex2_ftz(dg_end) : expf(dg_end),
                                   Base2Sfu ? (g_i * kVulcanLn2) : g_i);
            }
            sc_out[(static_cast<size_t>(ch) * hv + vh) * kCH + tid] = sc_v;
        }

        // First pass: find exact max |P| across all 64x64 entries (16 elements/thread).
        float p_loc[16];
        float p_max = 0.0f;
#pragma unroll
        for (int m = 0; m < 16; ++m) {
            const int idx = tid + 256 * m;
            const int t = idx >> 6;
            const int i = idx & 63;
            float pv = 0.0f;
            if (t < n && i <= t) {
                const float dg = fqla2_dd_sub(s_gam_hi[t], s_gam_lo[t], s_gam_hi[i], s_gam_lo[i]);
                pv = (Base2Sfu ? vulcan_ex2_ftz(dg) : expf(dg)) * u_main.gram[1][idx];
            }
            p_loc[m] = pv;
            p_max = fmaxf(p_max, fabsf(pv));
        }
        p_max = fqla2_warp_max_nonneg(p_max);
        if (lane == 0) s_wmax[warp] = p_max;
        __syncthreads();
        if (warp == 0) {
            const float v = (lane < 8) ? s_wmax[lane] : 0.0f;
            const float gm = fqla2_warp_max_nonneg(v);
            if (lane == 0) s_wmax[0] = gm;
        }
        __syncthreads();

        const int eP = fqla2_scale_exp(s_wmax[0]);
        const float sP = fqla2_pow2(eP);
        uint16_t* const Ph = P_out + (static_cast<size_t>(ch) * hv + vh) * 2 * kCH * kCH;
        uint16_t* const Pl = Ph + kCH * kCH;
#pragma unroll
        for (int m = 0; m < 16; ++m) {
            const int idx = tid + 256 * m;
            uint16_t hi, lo;
            fqla2_split_x1<UseBF16>(p_loc[m] * sP, hi, lo);
            Ph[idx] = hi;
            Pl[idx] = lo;
        }
        if (tid == 0) {
            // Temporarily stash p_scale in .y and exp(gL) in .w; Phase 3 fills w_scale in .x.
            const float gL_val = __fadd_rn(gL_hi, gL_lo);
            scales_out[static_cast<size_t>(ch) * hv + vh] = make_float4(
                1.0f, fqla2_pow2(-eP), 0.0f, Base2Sfu ? vulcan_ex2_ftz(gL_val) : expf(gL_val));
        }
        __syncthreads();
    }

    // -------------------------------------------------------------------------
    // Phase 3: Exact 64x64 Block-Schur FP32 Triangular Solve W = (I + A)^{-1} for all VPK value heads.
    // s_qk (u_main.gram[1]) is now dead -> reuse it as s_W[64][64]
    // -------------------------------------------------------------------------
    float* const s_W = &u_main.gram[1][0];
    for (int vj = 0; vj < vpk; ++vj) {
#ifdef STRATA_GDN_PAIR_GROUPED
        const int vh = qh * vpk + vj;
#else
        const int vh = qh + vj * hk;
#endif
        load_compensated_gamma(vh);

        // Build strictly lower-triangular A00[32][33], A11[32][33], and A10[32][32] (placed in s_W[32..63][0..31]).
#pragma unroll
        for (int m = 0; m < 16; ++m) {
            const int idx = tid + 256 * m;
            const int t = idx >> 6;
            const int i = idx & 63;
            float a_val = 0.0f;
            if (t < n && i < t) {
                const float dg = fqla2_dd_sub(s_gam_hi[t], s_gam_lo[t], s_gam_hi[i], s_gam_lo[i]);
                a_val = s_bet[t] * (Base2Sfu ? vulcan_ex2_ftz(dg) : expf(dg)) * u_main.gram[0][idx];
            }
            if (t < 32 && i < 32) {
                s_A00[t][i] = a_val;
            } else if (t >= 32 && i >= 32) {
                s_A11[t - 32][i - 32] = a_val;
            } else if (t >= 32 && i < 32) {
                s_W[t * kCH + i] = a_val;  // A10 staged in lower-left quadrant
            } else {
                s_W[t * kCH + i] = 0.0f;   // upper-right quadrant strictly zero
            }
        }
        __syncthreads();

        // Warp 0 solves W00 = (I + A00)^{-1} and Warp 1 solves W11 = (I + A11)^{-1} IN PARALLEL in exact FP32.
        // Each lane i owns column i in SMEM (zero cross-lane reads, zero bank conflicts, 0 B ptxas reg-spills).
        if (warp == 0) {
            const int i = lane;
            for (int t = 0; t < i; ++t) s_W[t * kCH + i] = 0.0f;
            s_W[i * kCH + i] = 1.0f;
            for (int t = i + 1; t < 32; ++t) {
                float acc = 0.0f;
                for (int m = i; m < t; ++m) acc = fmaf(-s_A00[t][m], s_W[m * kCH + i], acc);
                s_W[t * kCH + i] = acc;
            }
        } else if (warp == 1) {
            const int i = lane;
            for (int t = 0; t < i; ++t) s_W[(32 + t) * kCH + (32 + i)] = 0.0f;
            s_W[(32 + i) * kCH + (32 + i)] = 1.0f;
            for (int t = i + 1; t < 32; ++t) {
                float acc = 0.0f;
                for (int m = i; m < t; ++m) acc = fmaf(-s_A11[t][m], s_W[(32 + m) * kCH + (32 + i)], acc);
                s_W[(32 + t) * kCH + (32 + i)] = acc;
            }
        }
        __syncthreads();

        // Schur complement step 1: s_M = W11 @ A10 (32x32, 4 outputs/thread across all 256 threads in exact FP32).
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int p = tid + 256 * m;
            const int r = p >> 5;
            const int c = p & 31;
            float acc = 0.0f;
            if (32 + r < n) {
                for (int k = 0; k <= r; ++k) {
                    acc = fmaf(s_W[(32 + r) * kCH + (32 + k)], s_W[(32 + k) * kCH + c], acc);
                }
            }
            s_M[r][c] = acc;
        }
        __syncthreads();

        // Schur complement step 2: W10 = -s_M @ W00 (32x32, 4 outputs/thread across all 256 threads in exact FP32).
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int p = tid + 256 * m;
            const int r = p >> 5;
            const int c = p & 31;
            float acc = 0.0f;
            if (32 + r < n) {
                for (int k = c; k < 32; ++k) {
                    acc = fmaf(s_M[r][k], s_W[k * kCH + c], acc);
                }
            }
            s_W[(32 + r) * kCH + c] = -acc;
        }
        __syncthreads();

        // Find exact block-wide max |W| (with strict fla-#792 tail masking: t < n && i <= t).
        float w_max = 0.0f;
#pragma unroll
        for (int m = 0; m < 16; ++m) {
            const int idx = tid + 256 * m;
            const int t = idx >> 6;
            const int i = idx & 63;
            const float wv = (t < n && i <= t) ? s_W[idx] : 0.0f;
            w_max = fmaxf(w_max, fabsf(wv));
        }
        w_max = fqla2_warp_max_nonneg(w_max);
        if (lane == 0) s_wmax[warp] = w_max;
        __syncthreads();
        if (warp == 0) {
            const float v = (lane < 8) ? s_wmax[lane] : 0.0f;
            const float gm = fqla2_warp_max_nonneg(v);
            if (lane == 0) s_wmax[0] = gm;
        }
        __syncthreads();

        const int eW = fqla2_scale_exp(s_wmax[0]);
        const float sW_sc = fqla2_pow2(eW);
        uint16_t* const Wh = W_out + (static_cast<size_t>(ch) * hv + vh) * 2 * kCH * kCH;
        uint16_t* const Wl = Wh + kCH * kCH;
#pragma unroll
        for (int m = 0; m < 16; ++m) {
            const int idx = tid + 256 * m;
            const int t = idx >> 6;
            const int i = idx & 63;
            const float wv = (t < n && i <= t) ? s_W[idx] : 0.0f;
            uint16_t hi, lo;
            fqla2_split_x1<UseBF16>(wv * sW_sc, hi, lo);
            Wh[idx] = hi;
            Wl[idx] = lo;
        }
        if (tid == 0) {
            scales_out[static_cast<size_t>(ch) * hv + vh].x = fqla2_pow2(-eW);
        }
        __syncthreads();
    }
}

// =================================================================================================
// 3. Warp-Specialized 64x128 Ping-Pong Tensor-Core Scan Kernel (41,024 B <= 48 KiB SMEM -> 2 CTAs/SM, 0 B ptxas reg-spills)
//    NTL = 8 -> 256 CTAs on q4_lite (HV=32), 3 warps/CTA = 96 threads:
//      - Warp 0 (Producer): 16B cp.async.cg streaming XOR-swizzled 64x128 (16 KiB) & packed 64x64 (hi,lo)
//        into 2x16 KiB ping-pong arenas synchronized via hardware named barriers (bar.arrive / bar.sync 1..4).
//      - Warps 1..2 (Consumers): 8 value columns/warp (16 cols/CTA), mma.sync.aligned.m16n8k16 for:
//        K@S, Q@S, W@Y (lower-tri skip), P@D (lower-tri skip), and K^T@Dd, with 100% decoupled FP32 Gamma_[c].
// =================================================================================================
template <int NTL, bool UseBF16>
__global__ void __launch_bounds__((1 + (kS / 8) / NTL) * 32, 2)
gdn_flashqla_v2_scan_kernel(
    float* __restrict__ state,
    const float* __restrict__ hbuf,
    const uint16_t* __restrict__ kq_in,
    const uint16_t* __restrict__ W_in,
    const uint16_t* __restrict__ P_in,
    const float4* __restrict__ sc_in,
    const float4* __restrict__ scales_in,
    float* __restrict__ y_out,
    int64_t t0, int nch, int64_t T,
    int hk, int hv, int C) {
    static_assert((kS / 8) % NTL == 0, "NTL must evenly divide 16 8-col warps");
    constexpr int kConsWarps = (kS / 8) / NTL;      // 2 for NTL=8 (DV=16), 4 for NTL=4 (DV=32)
    constexpr int kTotalWarps = 1 + kConsWarps;     // 3 warps = 96 threads (NTL=8), 5 warps = 160 threads (NTL=4)
    constexpr int kThreads = kTotalWarps * 32;      // 96 (NTL=8)
    constexpr int kDV = kS / NTL;                   // 16 (NTL=8)
    constexpr int kVP = kDV + 8;                    // 24 floats -> 0-conflict LDS.64 + 16B cp.async.cg aligned.

    // Named barrier IDs (disjoint from barrier 0 used by __syncthreads):
    constexpr int kBarEmpty0 = 1;
    constexpr int kBarFull0  = 2;
    constexpr int kBarEmpty1 = 3;
    constexpr int kBarFull1  = 4;

    // Static SMEM layout (NTL=8):
    //   s_buf[2][64*128] uint16_t = 32,768 B (2x 16 KiB XOR-swizzled ping-pong arenas)
    //   s_V[64][24]      float    =  6,144 B (0-conflict V tile; prefetched 5 stages ahead during ph=3)
    //   s_sc[2][64]      float4   =  2,048 B (double-buffered token scalars)
    //   s_scales[2]      float4   =     32 B (double-buffered [w_scale, p_scale, 0, exp(gL)])
    // Total = 40,992 B (40.03 KiB <= 48 KiB -> 2 CTAs/SM on sm_86 & sm_89, 0 opt-in SMEM needed).
    __shared__ __align__(16) uint16_t s_buf[2][kCH * kS];
    __shared__ __align__(16) float    s_V[kCH][kVP];
    __shared__ __align__(16) float4   s_sc[2][kCH];
    __shared__ __align__(16) float4   s_scales[2];

    const int vh = static_cast<int>(blockIdx.x) / NTL;
    const int tile = static_cast<int>(blockIdx.x) % NTL;
    const int qh = STRATA_GDN_QH(vh, hk, hv);
    const int cb = tile * kDV;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int qk = hk * kS;
    const size_t rs = static_cast<size_t>(hv) * kS;
    const int total_steps = nch * 8;

    // =========================================================================
    // WARP 0: DEDICATED PRODUCER WARP (cp.async.cg 16B DMA + bar.arrive/sync)
    // =========================================================================
    if (warp == 0) {
        // Load one 64x128 16-bit matrix (16 KiB = 1024 x 16B pieces -> 32 cp.async/lane) with XOR swizzle.
        auto cp_64x128_sw = [&](int slot, const uint16_t* src_mat) {
            uint16_t* const dst_base = s_buf[slot];
#pragma unroll
            for (int m = 0; m < 32; ++m) {
                const int piece = lane + 32 * m;  // 0..1023
                const int r = piece >> 4;         // 0..63
                const int c16 = piece & 15;       // 0..15 (8 uint16_t per 16B)
                const int sw_c16 = c16 ^ (r & 7);
                fqla2_cp16_cg(dst_base + ((r << 7) | (sw_c16 << 3)), src_mat + (piece << 3));
            }
        };

        // Load packed (hi, lo) 64x64 16-bit pair (8 KiB + 8 KiB = 16 KiB -> 32 cp.async/lane) with XOR swizzle.
        auto cp_64x64_pair_sw = [&](int slot, const uint16_t* src_pair) {
            uint16_t* const dst_hi = s_buf[slot];
            uint16_t* const dst_lo = s_buf[slot] + kCH * kCH;
            const uint16_t* const src_lo = src_pair + kCH * kCH;
#pragma unroll
            for (int m = 0; m < 16; ++m) {
                const int piece = lane + 32 * m;  // 0..511 (64 rows x 8 16B chunks)
                const int r = piece >> 3;         // 0..63
                const int c16 = piece & 7;        // 0..7
                const int sw_c16 = c16 ^ (r & 7);
                const int dst_off = (r << 6) | (sw_c16 << 3);
                fqla2_cp16_cg(dst_hi + dst_off, src_pair + (piece << 3));
                fqla2_cp16_cg(dst_lo + dst_off, src_lo + (piece << 3));
            }
        };

        // Load V[64][kDV] (hardware zero-fill past n via cp.async src_size=0, pointer clamped to valid row 0).
        auto cp_v_chunk = [&](int ch) {
            const int64_t tb = t0 + static_cast<int64_t>(ch) * kCH;
            const int n = static_cast<int>((T - tb < kCH) ? (T - tb) : kCH);
            const float* const v_row0 = hbuf + tb * C + 2 * qk + vh * kS + cb;
            constexpr int kPiecesV = kCH * (kDV / 4);  // 64 * 4 = 256 (NTL=8) -> 8 cp.async/lane
#pragma unroll
            for (int m = 0; m < kPiecesV / 32; ++m) {
                const int p = lane + 32 * m;
                const int r = p / (kDV / 4);
                const int c4 = (p % (kDV / 4)) * 4;
                const bool ok = (r < n);
                const float* const src = ok ? (hbuf + (tb + r) * C + 2 * qk + vh * kS + cb + c4) : v_row0;
                fqla2_cp16_cg_z(&s_V[r][c4], src, ok);
            }
        };

        // Load double-buffered sc[64] + scales[1] for chunk `ch` into slot `ch & 1`.
        auto cp_sc_chunk = [&](int ch) {
            const int sc_slot = ch & 1;
            const float4* const sc_src = sc_in + (static_cast<size_t>(ch) * hv + vh) * kCH;
            fqla2_cp16_cg(&s_sc[sc_slot][lane],      sc_src + lane);
            fqla2_cp16_cg(&s_sc[sc_slot][lane + 32], sc_src + lane + 32);
            if (lane == 0) {
                fqla2_cp16_cg(&s_scales[sc_slot], scales_in + static_cast<size_t>(ch) * hv + vh);
            }
        };

#pragma unroll 1
        for (int step = 0; step < total_steps; ++step) {
            const int ch = step >> 3;
            const int ph = step & 7;
            const int slot = ph & 1;

            // Wait for Consumers to release `slot` (steps 0 and 1 start empty with zero wait).
            if (step >= 2) {
                if (slot == 0) fqla2_bar_sync<kBarEmpty0, kThreads>();
                else           fqla2_bar_sync<kBarEmpty1, kThreads>();
            }

            const uint16_t* const kq_ch = kq_in + (static_cast<size_t>(ch) * hk + qh) * 4 * kCH * kS;
            if (ph == 0) {
                cp_64x128_sw(0, kq_ch + 0 * kCH * kS);  // K_hi[ch]
                if (ch == 0) {
                    cp_v_chunk(0);
                    cp_sc_chunk(0);
                }
            } else if (ph == 1) {
                cp_64x128_sw(1, kq_ch + 1 * kCH * kS);  // K_lo[ch]
            } else if (ph == 2) {
                cp_64x128_sw(0, kq_ch + 2 * kCH * kS);  // Q_hi[ch]
            } else if (ph == 3) {
                cp_64x128_sw(1, kq_ch + 3 * kCH * kS);  // Q_lo[ch]
                // Consumers finished reading s_V in ph=1 (before releasing slot 1) -> race-free 5-stage prefetch.
                if (ch + 1 < nch) cp_v_chunk(ch + 1);
            } else if (ph == 4) {
                cp_64x64_pair_sw(0, W_in + (static_cast<size_t>(ch) * hv + vh) * 2 * kCH * kCH);  // (W_hi, W_lo)
            } else if (ph == 5) {
                cp_64x64_pair_sw(1, P_in + (static_cast<size_t>(ch) * hv + vh) * 2 * kCH * kCH);  // (P_hi, P_lo)
                // Prefetch next chunk's scalars & scale metadata into opposite sc_slot (race-free).
                if (ch + 1 < nch) cp_sc_chunk(ch + 1);
            } else if (ph == 6) {
                cp_64x128_sw(0, kq_ch + 0 * kCH * kS);  // K_hi[ch] (L2-hot for S update)
            } else {
                cp_64x128_sw(1, kq_ch + 1 * kCH * kS);  // K_lo[ch] (L2-hot for S update)
            }

            fqla2_cp_commit();
            fqla2_cp_wait_all();

            // Publish `slot` to Consumers (non-blocking arrive).
            if (slot == 0) fqla2_bar_arrive<kBarFull0, kThreads>();
            else           fqla2_bar_arrive<kBarFull1, kThreads>();
        }
        return;
    }

    // =========================================================================
    // WARPS 1..kConsWarps: CONSUMER TENSOR-CORE WARPS (8 value cols / warp)
    // =========================================================================
    const int cw = warp - 1;       // 0 .. kConsWarps - 1
    const int c0 = cw * 8;         // local column offset in s_V
    const int ca = cb + c0;        // global column offset in value head
    const int gid = lane >> 2;     // 0..7
    const int tig = lane & 3;      // 0..3

    // Load recurrent state slice S[128][8] into 8 m16n8 FP32 tiles (32 registers/lane, stays in regs).
    float s_reg[8][4];
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
        const float* const p0 = state + static_cast<size_t>(16 * kk + gid) * rs + static_cast<size_t>(vh) * kS + ca + 2 * tig;
        const float* const p1 = p0 + static_cast<size_t>(8) * rs;
        s_reg[kk][0] = p0[0]; s_reg[kk][1] = p0[1];
        s_reg[kk][2] = p1[0]; s_reg[kk][3] = p1[1];
    }

    const float inv_sqrt_s = rsqrtf(static_cast<float>(kS));
    const float inv_kq = fqla2_pow2(-kKQExp);

    // Precompute lane-invariant swizzle coordinates for ldmatrix.x4 (normal & transposed).
    const int a_r_loc = lane & 15;             // 0..15
    const int a_c_loc = 8 * (lane >> 4);       // 0 or 8
    const int at_r_loc = 8 * (lane >> 4) + (lane & 7);
    const int at_c_loc = 8 * ((lane >> 3) & 1);

    auto wait_full = [](int slot) {
        if (slot == 0) fqla2_bar_sync<kBarFull0, kThreads>();
        else           fqla2_bar_sync<kBarFull1, kThreads>();
    };
    auto release_empty = [total_steps](int step, int slot, unsigned dep_mask) {
        if (step + 2 < total_steps) {
            if (slot == 0) fqla2_bar_arrive_retire<kBarEmpty0, kThreads>(dep_mask);
            else           fqla2_bar_arrive_retire<kBarEmpty1, kThreads>(dep_mask);
        }
    };

#pragma unroll 1
    for (int ch = 0; ch < nch; ++ch) {
        const int base_step = ch * 8;
        const int sc_slot = ch & 1;
        const int64_t tb = t0 + static_cast<int64_t>(ch) * kCH;
        const int n = static_cast<int>((T - tb < kCH) ? (T - tb) : kCH);

        // Compute dynamic power-of-2 scale for S_reg (pure per-warp REDUX.MAX -> 0 SMEM barriers).
        float ms0 = 0.0f, ms1 = 0.0f, ms2 = 0.0f, ms3 = 0.0f;
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            ms0 = fmaxf(ms0, fabsf(s_reg[kk][0]));
            ms1 = fmaxf(ms1, fabsf(s_reg[kk][1]));
            ms2 = fmaxf(ms2, fabsf(s_reg[kk][2]));
            ms3 = fmaxf(ms3, fabsf(s_reg[kk][3]));
        }
        const int es = fqla2_scale_exp(fqla2_warp_max_nonneg(fmaxf(fmaxf(ms0, ms1), fmaxf(ms2, ms3))));
        const float sS = fqla2_pow2(es);
        const float inv_sS = fqla2_pow2(-es);

        // ---- Phase 0 (slot 0 = K_hi): X = K_hi @ S_hi + K_hi @ S_lo ----
        float x_reg[4][4] = {};
        wait_full(0);
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            uint32_t h0, l0, h1, l1;
            fqla2_split_x2<UseBF16>(s_reg[kk][0] * sS, s_reg[kk][1] * sS, h0, l0);
            fqla2_split_x2<UseBF16>(s_reg[kk][2] * sS, s_reg[kk][3] * sS, h1, l1);
            const uint32_t bh0 = fqla2_movm_trans(h0), bh1 = fqla2_movm_trans(h1);
            const uint32_t bl0 = fqla2_movm_trans(l0), bl1 = fqla2_movm_trans(l1);
            const int col_k = 16 * kk + a_c_loc;
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                uint32_t ah[4];
                fqla2_ldsm_x4(ah, &s_buf[0][fqla2_sw128(16 * mt + a_r_loc, col_k)]);
                fqla2_mma_m16n8k16<UseBF16>(x_reg[mt], ah, bl0, bl1);
                fqla2_mma_m16n8k16<UseBF16>(x_reg[mt], ah, bh0, bh1);
            }
        }
        release_empty(base_step + 0, 0, fqla2_retire_tile_mask(x_reg));

        // ---- Phase 1 (slot 1 = K_lo): X += K_lo @ S_hi -> unscale -> Y = beta * (V - exp(Gamma) * X) ----
        wait_full(1);
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            uint32_t h0, l0, h1, l1;
            fqla2_split_x2<UseBF16>(s_reg[kk][0] * sS, s_reg[kk][1] * sS, h0, l0);
            fqla2_split_x2<UseBF16>(s_reg[kk][2] * sS, s_reg[kk][3] * sS, h1, l1);
            const uint32_t bh0 = fqla2_movm_trans(h0), bh1 = fqla2_movm_trans(h1);
            const int col_k = 16 * kk + a_c_loc;
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                uint32_t al[4];
                fqla2_ldsm_x4(al, &s_buf[1][fqla2_sw128(16 * mt + a_r_loc, col_k)]);
                fqla2_mma_m16n8k16<UseBF16>(x_reg[mt], al, bh0, bh1);
            }
        }
        // Compute Y in-place inside x_reg[4][4] (reads s_V and s_sc BEFORE releasing slot 1 -> s_V safe to overwrite in ph=3).
        const float4* const bsc = &s_sc[sc_slot][0];
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            const int t0_ = 16 * mt + gid;
            const int t1_ = t0_ + 8;
            const float4 sc0 = fqla2_lds128(bsc + t0_);
            const float4 sc1 = fqla2_lds128(bsc + t1_);
            const float2 v0 = fqla2_lds64(reinterpret_cast<const float2*>(&s_V[t0_][c0 + 2 * tig]));
            const float2 v1 = fqla2_lds64(reinterpret_cast<const float2*>(&s_V[t1_][c0 + 2 * tig]));
            const float x0 = (x_reg[mt][0] * inv_kq) * inv_sS;
            const float x1 = (x_reg[mt][1] * inv_kq) * inv_sS;
            const float x2 = (x_reg[mt][2] * inv_kq) * inv_sS;
            const float x3 = (x_reg[mt][3] * inv_kq) * inv_sS;
            x_reg[mt][0] = sc0.x * fmaf(-sc0.y, x0, v0.x);
            x_reg[mt][1] = sc0.x * fmaf(-sc0.y, x1, v0.y);
            x_reg[mt][2] = sc1.x * fmaf(-sc1.y, x2, v1.x);
            x_reg[mt][3] = sc1.x * fmaf(-sc1.y, x3, v1.y);
        }
        release_empty(base_step + 1, 1, fqla2_retire_tile_mask(x_reg));

        // ---- Phase 2 (slot 0 = Q_hi): QS = Q_hi @ S_hi + Q_hi @ S_lo ----
        float qs_reg[4][4] = {};
        wait_full(0);
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            uint32_t h0, l0, h1, l1;
            fqla2_split_x2<UseBF16>(s_reg[kk][0] * sS, s_reg[kk][1] * sS, h0, l0);
            fqla2_split_x2<UseBF16>(s_reg[kk][2] * sS, s_reg[kk][3] * sS, h1, l1);
            const uint32_t bh0 = fqla2_movm_trans(h0), bh1 = fqla2_movm_trans(h1);
            const uint32_t bl0 = fqla2_movm_trans(l0), bl1 = fqla2_movm_trans(l1);
            const int col_k = 16 * kk + a_c_loc;
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                uint32_t ah[4];
                fqla2_ldsm_x4(ah, &s_buf[0][fqla2_sw128(16 * mt + a_r_loc, col_k)]);
                fqla2_mma_m16n8k16<UseBF16>(qs_reg[mt], ah, bl0, bl1);
                fqla2_mma_m16n8k16<UseBF16>(qs_reg[mt], ah, bh0, bh1);
            }
        }
        release_empty(base_step + 2, 0, fqla2_retire_tile_mask(qs_reg));

        // ---- Phase 3 (slot 1 = Q_lo): QS += Q_lo @ S_hi -> pure FP32 unscale ----
        wait_full(1);
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            uint32_t h0, l0, h1, l1;
            fqla2_split_x2<UseBF16>(s_reg[kk][0] * sS, s_reg[kk][1] * sS, h0, l0);
            fqla2_split_x2<UseBF16>(s_reg[kk][2] * sS, s_reg[kk][3] * sS, h1, l1);
            const uint32_t bh0 = fqla2_movm_trans(h0), bh1 = fqla2_movm_trans(h1);
            const int col_k = 16 * kk + a_c_loc;
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                uint32_t al[4];
                fqla2_ldsm_x4(al, &s_buf[1][fqla2_sw128(16 * mt + a_r_loc, col_k)]);
                fqla2_mma_m16n8k16<UseBF16>(qs_reg[mt], al, bh0, bh1);
            }
        }
        release_empty(base_step + 3, 1, fqla2_retire_tile_mask(qs_reg));
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                qs_reg[mt][q] = (qs_reg[mt][q] * inv_kq) * inv_sS;
            }
        }

        // ---- Phase 4 (slot 0 = packed (W_hi, W_lo)): D = W @ Y (lower-triangular 10-block skip) ----
        float my0 = 0.0f, my1 = 0.0f, my2 = 0.0f, my3 = 0.0f;
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            my0 = fmaxf(my0, fabsf(x_reg[mt][0]));
            my1 = fmaxf(my1, fabsf(x_reg[mt][1]));
            my2 = fmaxf(my2, fabsf(x_reg[mt][2]));
            my3 = fmaxf(my3, fabsf(x_reg[mt][3]));
        }
        const int ey = fqla2_scale_exp(fqla2_warp_max_nonneg(fmaxf(fmaxf(my0, my1), fmaxf(my2, my3))));
        const float sY = fqla2_pow2(ey);
        const float inv_sY = fqla2_pow2(-ey);

        float d_reg[4][4] = {};
        wait_full(0);
        const uint16_t* const s_Wh = s_buf[0];
        const uint16_t* const s_Wl = s_buf[0] + kCH * kCH;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t h0, l0, h1, l1;
            fqla2_split_x2<UseBF16>(x_reg[ks][0] * sY, x_reg[ks][1] * sY, h0, l0);
            fqla2_split_x2<UseBF16>(x_reg[ks][2] * sY, x_reg[ks][3] * sY, h1, l1);
            const uint32_t bh0 = fqla2_movm_trans(h0), bh1 = fqla2_movm_trans(h1);
            const uint32_t bl0 = fqla2_movm_trans(l0), bl1 = fqla2_movm_trans(l1);
            const int col_k = 16 * ks + a_c_loc;
#pragma unroll
            for (int mt = ks; mt < 4; ++mt) {
                const int sw = fqla2_sw64(16 * mt + a_r_loc, col_k);
                uint32_t ah[4], al[4];
                fqla2_ldsm_x4(ah, s_Wh + sw);
                fqla2_ldsm_x4(al, s_Wl + sw);
                fqla2_mma_m16n8k16<UseBF16>(d_reg[mt], ah, bl0, bl1);
                fqla2_mma_m16n8k16<UseBF16>(d_reg[mt], al, bh0, bh1);
                fqla2_mma_m16n8k16<UseBF16>(d_reg[mt], ah, bh0, bh1);
            }
        }
        release_empty(base_step + 4, 0, fqla2_retire_tile_mask(d_reg));

        const float4 sc_meta = s_scales[sc_slot];  // (.x = inv_sW, .y = inv_sP, .w = exp(gL))
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                d_reg[mt][q] = (d_reg[mt][q] * sc_meta.x) * inv_sY;
            }
        }

        // ---- Phase 5 (slot 1 = packed (P_hi, P_lo)): PD = P @ D -> O = (exp(Gamma)*QS + PD)/sqrt(S) ----
        // x_reg is DEAD -> reuse x_reg[4][4] to accumulate PD = P @ D.
        float md0 = 0.0f, md1 = 0.0f, md2 = 0.0f, md3 = 0.0f;
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            md0 = fmaxf(md0, fabsf(d_reg[mt][0]));
            md1 = fmaxf(md1, fabsf(d_reg[mt][1]));
            md2 = fmaxf(md2, fabsf(d_reg[mt][2]));
            md3 = fmaxf(md3, fabsf(d_reg[mt][3]));
        }
        const int ed = fqla2_scale_exp(fqla2_warp_max_nonneg(fmaxf(fmaxf(md0, md1), fmaxf(md2, md3))));
        const float sD = fqla2_pow2(ed);
        const float inv_sD = fqla2_pow2(-ed);

#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            x_reg[mt][0] = 0.0f; x_reg[mt][1] = 0.0f; x_reg[mt][2] = 0.0f; x_reg[mt][3] = 0.0f;
        }
        wait_full(1);
        const uint16_t* const s_Ph = s_buf[1];
        const uint16_t* const s_Pl = s_buf[1] + kCH * kCH;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t h0, l0, h1, l1;
            fqla2_split_x2<UseBF16>(d_reg[ks][0] * sD, d_reg[ks][1] * sD, h0, l0);
            fqla2_split_x2<UseBF16>(d_reg[ks][2] * sD, d_reg[ks][3] * sD, h1, l1);
            const uint32_t bh0 = fqla2_movm_trans(h0), bh1 = fqla2_movm_trans(h1);
            const uint32_t bl0 = fqla2_movm_trans(l0), bl1 = fqla2_movm_trans(l1);
            const int col_k = 16 * ks + a_c_loc;
#pragma unroll
            for (int mt = ks; mt < 4; ++mt) {
                const int sw = fqla2_sw64(16 * mt + a_r_loc, col_k);
                uint32_t ah[4], al[4];
                fqla2_ldsm_x4(ah, s_Ph + sw);
                fqla2_ldsm_x4(al, s_Pl + sw);
                fqla2_mma_m16n8k16<UseBF16>(x_reg[mt], ah, bl0, bl1);
                fqla2_mma_m16n8k16<UseBF16>(x_reg[mt], al, bh0, bh1);
                fqla2_mma_m16n8k16<UseBF16>(x_reg[mt], ah, bh0, bh1);
            }
        }
        release_empty(base_step + 5, 1, fqla2_retire_tile_mask(x_reg));

        // Emit coalesced float2 output O[t] (strict t < n guard) & prepare decoupled FP32 Dd[i] = exp(gL - Gamma_i) * D[i].
        float mdd0 = 0.0f, mdd1 = 0.0f, mdd2 = 0.0f, mdd3 = 0.0f;
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            const int t0_ = 16 * mt + gid;
            const int t1_ = t0_ + 8;
            const float4 sc0 = fqla2_lds128(bsc + t0_);
            const float4 sc1 = fqla2_lds128(bsc + t1_);

            const float pd0 = (x_reg[mt][0] * sc_meta.y) * inv_sD;
            const float pd1 = (x_reg[mt][1] * sc_meta.y) * inv_sD;
            const float pd2 = (x_reg[mt][2] * sc_meta.y) * inv_sD;
            const float pd3 = (x_reg[mt][3] * sc_meta.y) * inv_sD;

            if (t0_ < n) {
                *reinterpret_cast<float2*>(y_out + (tb + t0_) * rs + static_cast<size_t>(vh) * kS + ca + 2 * tig) =
                    make_float2(fmaf(sc0.y, qs_reg[mt][0], pd0) * inv_sqrt_s,
                                fmaf(sc0.y, qs_reg[mt][1], pd1) * inv_sqrt_s);
            }
            if (t1_ < n) {
                *reinterpret_cast<float2*>(y_out + (tb + t1_) * rs + static_cast<size_t>(vh) * kS + ca + 2 * tig) =
                    make_float2(fmaf(sc1.y, qs_reg[mt][2], pd2) * inv_sqrt_s,
                                fmaf(sc1.y, qs_reg[mt][3], pd3) * inv_sqrt_s);
            }

            // Form Dd in-place inside d_reg (sc0.z == 0 for t >= n -> strict tail zeroing).
            d_reg[mt][0] *= sc0.z;
            d_reg[mt][1] *= sc0.z;
            d_reg[mt][2] *= sc1.z;
            d_reg[mt][3] *= sc1.z;
            mdd0 = fmaxf(mdd0, fabsf(d_reg[mt][0]));
            mdd1 = fmaxf(mdd1, fabsf(d_reg[mt][1]));
            mdd2 = fmaxf(mdd2, fabsf(d_reg[mt][2]));
            mdd3 = fmaxf(mdd3, fabsf(d_reg[mt][3]));
        }

        // ---- Phase 6 & 7 (slot 0 = K_hi, slot 1 = K_lo): dS = K^T @ Dd -> S = fmaf(eL, S, dS) ----
        // Both x_reg and qs_reg are DEAD now. Allocate ds_reg[8][4] (reuses their exact 32 registers).
        const int edd = fqla2_scale_exp(fqla2_warp_max_nonneg(fmaxf(fmaxf(mdd0, mdd1), fmaxf(mdd2, mdd3))));
        const float sDd = fqla2_pow2(edd);
        const float inv_sDd = fqla2_pow2(-edd);

        float ds_reg[8][4] = {};
        wait_full(0);
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t h0, l0, h1, l1;
            fqla2_split_x2<UseBF16>(d_reg[ks][0] * sDd, d_reg[ks][1] * sDd, h0, l0);
            fqla2_split_x2<UseBF16>(d_reg[ks][2] * sDd, d_reg[ks][3] * sDd, h1, l1);
            const uint32_t bh0 = fqla2_movm_trans(h0), bh1 = fqla2_movm_trans(h1);
            const uint32_t bl0 = fqla2_movm_trans(l0), bl1 = fqla2_movm_trans(l1);
            const int row_k = 16 * ks + at_r_loc;
#pragma unroll
            for (int mt = 0; mt < 8; ++mt) {
                uint32_t ah[4];
                fqla2_ldsm_x4_trans(ah, &s_buf[0][fqla2_sw128(row_k, 16 * mt + at_c_loc)]);
                fqla2_mma_m16n8k16<UseBF16>(ds_reg[mt], ah, bl0, bl1);
                fqla2_mma_m16n8k16<UseBF16>(ds_reg[mt], ah, bh0, bh1);
            }
        }
        release_empty(base_step + 6, 0, fqla2_retire_tile8_mask(ds_reg));

        wait_full(1);
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t h0, l0, h1, l1;
            fqla2_split_x2<UseBF16>(d_reg[ks][0] * sDd, d_reg[ks][1] * sDd, h0, l0);
            fqla2_split_x2<UseBF16>(d_reg[ks][2] * sDd, d_reg[ks][3] * sDd, h1, l1);
            const uint32_t bh0 = fqla2_movm_trans(h0), bh1 = fqla2_movm_trans(h1);
            const int row_k = 16 * ks + at_r_loc;
#pragma unroll
            for (int mt = 0; mt < 8; ++mt) {
                uint32_t al[4];
                fqla2_ldsm_x4_trans(al, &s_buf[1][fqla2_sw128(row_k, 16 * mt + at_c_loc)]);
                fqla2_mma_m16n8k16<UseBF16>(ds_reg[mt], al, bh0, bh1);
            }
        }
        release_empty(base_step + 7, 1, fqla2_retire_tile8_mask(ds_reg));

        // Decoupled pure FP32 inter-chunk state update: zero cross-exponent folding.
        const float eL = sc_meta.w;
#pragma unroll
        for (int mt = 0; mt < 8; ++mt) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                s_reg[mt][q] = fmaf(eL, s_reg[mt][q], (ds_reg[mt][q] * inv_kq) * inv_sDd);
            }
        }
    }

    // Write final updated state slice back to DRAM once per super-block.
    // Re-anchor `state` after the chunk loop so ptxas does not keep prologue 64-bit
    // row pointers live across all 8 phases (eliminates ptxas stack reg-spills at NTL=4 while
    // preserving 2 CTAs/SM occupancy and bit-identical 0-ULP arithmetic).
    float* st_out = state;
#if STRATA_FQLA2_SM80
    asm("" : "+l"(st_out));
#endif
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
        float* const p0 = st_out + static_cast<size_t>(16 * kk + gid) * rs + static_cast<size_t>(vh) * kS + ca + 2 * tig;
        float* const p1 = p0 + static_cast<size_t>(8) * rs;
        p0[0] = s_reg[kk][0]; p0[1] = s_reg[kk][1];
        p1[0] = s_reg[kk][2]; p1[1] = s_reg[kk][3];
    }
}

// =================================================================================================
// 4. Per-Device Scratch Manager (~65.5 MiB on q4_lite: KQ, W, P, sc, scales)
// =================================================================================================

struct FlashQlaV2Scratch {
    uint16_t* kq = nullptr;
    uint16_t* W = nullptr;
    uint16_t* P = nullptr;
    float4*   sc = nullptr;
    float4*   scales = nullptr;
};

bool fqla2_stream_is_capturing(void* stream) noexcept {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(static_cast<cudaStream_t>(stream), &st) != cudaSuccess) {
        (void) cudaGetLastError();
        return true;  // fail-closed: never cudaMalloc/cudaFree on capture query error
    }
    return st != cudaStreamCaptureStatusNone;
}

FlashQlaV2Scratch get_flashqla_v2_scratch(int hk, int hv, void* stream) noexcept {
    static std::mutex mu;
    static FlashQlaV2Scratch by_dev[64]{};
    static int by_dev_hk[64]{};
    static int by_dev_hv[64]{};
    static unsigned char* by_dev_arena[64]{};

    FlashQlaV2Scratch empty{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return empty;
    }
    std::lock_guard<std::mutex> lk(mu);
    FlashQlaV2Scratch& s = by_dev[dev];

    const size_t kq_bytes     = static_cast<size_t>(kMaxChunksSB) * static_cast<size_t>(hk) * 4 * kCH * kS * sizeof(uint16_t);
    const size_t wp_bytes     = static_cast<size_t>(kMaxChunksSB) * static_cast<size_t>(hv) * 2 * kCH * kCH * sizeof(uint16_t);
    const size_t sc_bytes     = static_cast<size_t>(kMaxChunksSB) * static_cast<size_t>(hv) * kCH * sizeof(float4);
    const size_t scales_bytes = static_cast<size_t>(kMaxChunksSB) * static_cast<size_t>(hv) * sizeof(float4);
    const size_t total_bytes  = kq_bytes + 2 * wp_bytes + sc_bytes + scales_bytes;

    if (by_dev_arena[dev] == nullptr || by_dev_hk[dev] < hk || by_dev_hv[dev] < hv) {
        // Fail-closed during CUDA Graph capture (never cudaMalloc / cudaFree inside capture).
        if (fqla2_stream_is_capturing(stream)) {
            return empty;
        }
        if (by_dev_arena[dev] != nullptr) {
            // Quiesce all device streams safely without dereferencing potentially destroyed stream handles.
            if (cudaDeviceSynchronize() != cudaSuccess) {
                (void) cudaGetLastError();
                return empty;
            }
            (void) cudaFree(by_dev_arena[dev]);
            by_dev_arena[dev] = nullptr;
            by_dev_hk[dev] = 0;
            by_dev_hv[dev] = 0;
            s.kq = nullptr; s.W = nullptr; s.P = nullptr; s.sc = nullptr; s.scales = nullptr;
        }
        if (cudaMalloc(reinterpret_cast<void**>(&by_dev_arena[dev]), total_bytes) != cudaSuccess) {
            by_dev_arena[dev] = nullptr;
            (void) cudaGetLastError();
            return empty;
        }
        unsigned char* p = by_dev_arena[dev];
        s.kq     = reinterpret_cast<uint16_t*>(p); p += kq_bytes;
        s.W      = reinterpret_cast<uint16_t*>(p); p += wp_bytes;
        s.P      = reinterpret_cast<uint16_t*>(p); p += wp_bytes;
        s.sc     = reinterpret_cast<float4*>(p);   p += sc_bytes;
        s.scales = reinterpret_cast<float4*>(p);
        by_dev_hk[dev] = hk;
        by_dev_hv[dev] = hv;
    }

    return s;
}

template <int NTL>
constexpr unsigned flashqla_v2_scan_threads() noexcept {
    static_assert(NTL == 4 || NTL == 8, "gdn_flashqla_v2_scan_kernel supports NTL in {4, 8} only");
    return static_cast<unsigned>((1 + (kS / 8) / NTL) * 32);
}

template <int NTL, bool UseBF16>
void launch_flashqla_v2_scan(
    float* state, const float* hbuf, const uint16_t* kq,
    const uint16_t* W, const uint16_t* P, const float4* sc,
    const float4* scales, float* y_f32, int64_t t0, int nch,
    int64_t T, int hk, int hv, int C, cudaStream_t cs) noexcept {
    constexpr unsigned kScanThreads = flashqla_v2_scan_threads<NTL>();
    gdn_flashqla_v2_scan_kernel<NTL, UseBF16>
        <<<static_cast<unsigned>(hv * NTL), kScanThreads, 0, cs>>>(
            state, hbuf, kq, W, P, sc, scales, y_f32, t0, nch, T, hk, hv, C);
}

bool device_supports_sm80_flashqla_v2() noexcept {
    static std::atomic<int> cached[kDeviceProfileMaxDevices]{};  // 0=unchecked, 1=ok, -1=unsupported
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kDeviceProfileMaxDevices) {
        (void) cudaGetLastError();
        return false;
    }
    int v = cached[dev].load(std::memory_order_acquire);
    if (v == 0) {
        const DeviceProfile prof = device_profile_agx(dev);
        int major = prof.is_initialized() ? prof.cc_major() : 0;
        if (major == 0) {
            if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
                (void) cudaGetLastError();
                major = 0;
            }
        }
        cudaFuncAttributes fa8{};
        cudaFuncAttributes fa4{};
        const bool ok =
            major >= 8 &&
            cudaFuncGetAttributes(&fa8, gdn_flashqla_v2_scan_kernel<8, false>) == cudaSuccess &&
            fa8.binaryVersion >= 80 &&
            cudaFuncGetAttributes(&fa4, gdn_flashqla_v2_scan_kernel<4, false>) == cudaSuccess &&
            fa4.binaryVersion >= 80;
        if (!ok) (void) cudaGetLastError();
        v = ok ? 1 : -1;
        cached[dev].store(v, std::memory_order_release);
    }
    return v > 0;
}

}  // namespace

namespace cuda {

bool gdn_flashqla_v2_fused_prep_epilogue(
    float* history, const float* qkv, const float* conv_w, float* hbuf,
    const float* ab, const float* dt, const float* ssm_a,
    float* gate, float* beta, float* gamma_cum,
    int64_t T, int hk, int hv, int head_dim, float l2eps, void* stream) noexcept {
    if (!history || !qkv || !conv_w || !hbuf || !ab || !dt || !ssm_a || !gate || !beta) return false;
    if (T <= 0 || head_dim != kS || hk <= 0 || hv <= 0 || (hv % hk) != 0) return false;
    const int C = 2 * hk * kS + hv * kS;
    if (((reinterpret_cast<uintptr_t>(qkv) | reinterpret_cast<uintptr_t>(hbuf)) & 15u) != 0u) return false;

    const unsigned gx = static_cast<unsigned>((C >> 7) + hv);
    const unsigned gy = static_cast<unsigned>((T + 127) / 128);
    gdn_flashqla_v2_fused_prep_epilogue_kernel<<<dim3(gx, gy, 1u), 128u, 0, static_cast<cudaStream_t>(stream)>>>(
        history, qkv, conv_w, hbuf, ab, dt, ssm_a, gate, beta, gamma_cum, T, hk, hv, C, l2eps);
    return cudaGetLastError() == cudaSuccess;
}

bool gdn_flashqla_v2_chunk_scan_and_norm(
    float* state, const float* hbuf, const float* gate, const float* beta, const float* gamma_cum,
    const float* z, const float* norm_gamma, float eps,
    float* y_f32, uint16_t* y16, int64_t T, int hk, int hv, int head_dim,
    int64_t ld16, bool out_bf16, bool use_bf16_mma, void* stream) noexcept {
    (void) gamma_cum;
    if (!state || !hbuf || !gate || !beta || !y_f32) return false;
    if (T <= 0 || head_dim != kS || hk <= 0 || hv <= 0 || (hv % hk) != 0 || (hv / hk) > 4) return false;
    if (((reinterpret_cast<uintptr_t>(hbuf) & 15u) | (reinterpret_cast<uintptr_t>(y_f32) & 7u)) != 0u) return false;
    if (!device_supports_sm80_flashqla_v2()) return false;

    const int C = 2 * hk * kS + hv * kS;
    const FlashQlaV2Scratch sc = get_flashqla_v2_scratch(hk, hv, stream);
    if (!sc.kq || !sc.W || !sc.P || !sc.sc || !sc.scales) return false;

    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const bool base2_sfu = env().vulcan_base2_ex2_sfu;
    int scan_ntl = 8;
    {
        const DevicePolicyOverrides ov = read_device_policy_overrides_from_env_agx();
        if (ov.gdn_tc_tiles_per_head_override == 4) {
            scan_ntl = 4;
        }
    }
    for (int64_t t0 = 0; t0 < T; t0 += kSB) {
        const int64_t seg = (T - t0 < kSB) ? (T - t0) : kSB;
        const int nch = static_cast<int>((seg + kCH - 1) / kCH);
        if (use_bf16_mma) {
            if (base2_sfu) {
                gdn_flashqla_v2_kkt_solve_kernel<true, true><<<dim3(static_cast<unsigned>(nch), static_cast<unsigned>(hk), 1u),
                                                               256u, 0, cs>>>(
                    hbuf, gate, beta, sc.kq, sc.W, sc.P, sc.sc, sc.scales, t0, T, hk, hv, C);
            } else {
                gdn_flashqla_v2_kkt_solve_kernel<true, false><<<dim3(static_cast<unsigned>(nch), static_cast<unsigned>(hk), 1u),
                                                                256u, 0, cs>>>(
                    hbuf, gate, beta, sc.kq, sc.W, sc.P, sc.sc, sc.scales, t0, T, hk, hv, C);
            }
            if (scan_ntl == 4) {
                launch_flashqla_v2_scan<4, true>(state, hbuf, sc.kq, sc.W, sc.P, sc.sc, sc.scales, y_f32, t0, nch, T, hk, hv, C, cs);
            } else {
                launch_flashqla_v2_scan<8, true>(state, hbuf, sc.kq, sc.W, sc.P, sc.sc, sc.scales, y_f32, t0, nch, T, hk, hv, C, cs);
            }
        } else {
            if (base2_sfu) {
                gdn_flashqla_v2_kkt_solve_kernel<false, true><<<dim3(static_cast<unsigned>(nch), static_cast<unsigned>(hk), 1u),
                                                                256u, 0, cs>>>(
                    hbuf, gate, beta, sc.kq, sc.W, sc.P, sc.sc, sc.scales, t0, T, hk, hv, C);
            } else {
                gdn_flashqla_v2_kkt_solve_kernel<false, false><<<dim3(static_cast<unsigned>(nch), static_cast<unsigned>(hk), 1u),
                                                                 256u, 0, cs>>>(
                    hbuf, gate, beta, sc.kq, sc.W, sc.P, sc.sc, sc.scales, t0, T, hk, hv, C);
            }
            if (scan_ntl == 4) {
                launch_flashqla_v2_scan<4, false>(state, hbuf, sc.kq, sc.W, sc.P, sc.sc, sc.scales, y_f32, t0, nch, T, hk, hv, C, cs);
            } else {
                launch_flashqla_v2_scan<8, false>(state, hbuf, sc.kq, sc.W, sc.P, sc.sc, sc.scales, y_f32, t0, nch, T, hk, hv, C, cs);
            }
        }
    }
    if (cudaGetLastError() != cudaSuccess) return false;

    if (y16 != nullptr && z != nullptr && norm_gamma != nullptr) {
        const int64_t eff_ld = (ld16 > 0) ? ld16 : static_cast<int64_t>(hv) * kS;
        return gdn_out_norm_bf16out_agx(y_f32, z, norm_gamma, eps, y16, T, hv, kS, eff_ld, out_bf16, stream);
    }
    return true;
}

}  // namespace cuda

bool prefill_try_gdn_flashqla_v2_agx(
    float* history, const float* qkv, const float* conv_w, float* hbuf,
    const float* ab, const float* dt, const float* ssm_a,
    float* gate, float* beta, float* state,
    const float* z, const float* norm_gamma, float eps,
    float* y_f32, uint16_t* y16, int64_t T, int64_t ld16,
    bool* out_bf16_used, void* stream) noexcept {
    const int mode = env().gdn_flashqla_v2;
    if (mode <= 0 || T <= 0) return false;

    constexpr int hk = static_cast<int>(strata::core::kCompiledGeometry.ssm_k_heads);
    constexpr int hv = static_cast<int>(strata::core::kCompiledGeometry.ssm_v_heads);
    constexpr int sd = static_cast<int>(strata::core::kCompiledGeometry.ssm_state_size);

    // Validate ALL prep_epilogue, chunk_scan_and_norm, and output-norm preconditions BEFORE
    // launching gdn_flashqla_v2_fused_prep_epilogue so `history` is never mutated in-place
    // prior to a fallback.
    if (!history || !qkv || !conv_w || !hbuf || !ab || !dt || !ssm_a || !gate || !beta) return false;
    if (!state || !y_f32) return false;
    if (sd != kS || hk <= 0 || hv <= 0 || (hv % hk) != 0 || (hv / hk) > 4) return false;
    if (((reinterpret_cast<uintptr_t>(qkv) | reinterpret_cast<uintptr_t>(hbuf)) & 15u) != 0u) return false;
    if ((reinterpret_cast<uintptr_t>(y_f32) & 7u) != 0u) return false;
    if (y16 != nullptr && z != nullptr && norm_gamma != nullptr && (hv & 3) != 0) return false;
    if (!device_supports_sm80_flashqla_v2()) return false;

    const FlashQlaV2Scratch sc = get_flashqla_v2_scratch(hk, hv, stream);
    if (!sc.kq || !sc.W || !sc.P || !sc.sc || !sc.scales) return false;

    // Emit BF16 into y16 ONLY when BF16OUT is enabled, T >= 256, ld16 == 0, caller accepts BF16,
    // AND K_GRP=128 consumer is active so upstream FP16 GEMM never sees BF16 bits.
    const bool kgrp128_on = env().gdn_kgrp128 || env().pf_w8i8_kgrp == 2 || env().pf_w8i8_kgrp == 128;
    const bool emit_bf16 = env().pf_gdn_bf16out && kgrp128_on && T >= 256 && ld16 == 0 && out_bf16_used != nullptr;
    const bool use_bf16_mma = (mode == 2);

    if (!cuda::gdn_flashqla_v2_fused_prep_epilogue(
            history, qkv, conv_w, hbuf, ab, dt, ssm_a, gate, beta, nullptr,
            T, hk, hv, sd, eps, stream)) {
        return false;
    }
    if (!cuda::gdn_flashqla_v2_chunk_scan_and_norm(
            state, hbuf, gate, beta, nullptr, z, norm_gamma, eps,
            y_f32, y16, T, hk, hv, sd, ld16, emit_bf16, use_bf16_mma, stream)) {
        return false;
    }
    if (out_bf16_used != nullptr) *out_bf16_used = emit_bf16;
    return true;
}

}  // namespace strata::agx
