// src/agx/cuda/marlin_moe_runtime_agx.cu - Live Ragged MoE Prefill & Decode Kernels for
// Marlin Pre-Swizzled Tensor-Core Weights (`STRATA_MARLIN_REPACK=1`, default OFF) on sm_86 & sm_89.
//
// Self-contained -rdc=false CUDA sidecar TU compiled into `strata_kernels` WITHOUT `-use_fast_math`
// (strict IEEE-754 / exact FP32 contraction order, 0 B ptxas reg-spills on sm_86 & sm_89,
// 0 global atomics, 0 extra persistent VRAM, 100% CUDA-Graph safe):
//   1. Prefill Ragged MoE GU + Fused SwiGLU -> Canonical 80 B Q8_1 `ha[]` (`BM=64` 4-CTA/SM &
//      `BM=128` 2-CTA/SM, direct-to-register uint4 L2::evict_first, 0 weight SMEM, 6.4x less epilogue DRAM).
//   2. Prefill Ragged MoE Down -> FP32 or FP16 (`DM16`) `dm[]` (`BM=64` 4-CTA/SM & `BM=128` 2-CTA/SM).
//   3. Decode `M=1` Split-K Coalesced uint4 L2::evict_first GEMV on native `36 B block_q8_1`
//      (direct mode for `T=1` / `cap_entries <= 8` with 0 bucket launch; cold-bucket mode for `T >= 2`).
//   4. Decode `Swap-AB` (`BN_T=8`, tiled over ALL `cnt >= 2` including `M=9..32+`) on native
//      `36 B block_q8_1` (fused Gate+Up+SwiGLU -> `36 B block_q8_1 hq[]` & Down coalesced float4 scatter).

#include "strata/agx/cuda/moe_prefill_types.hpp"
#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/env.hpp"
#include "strata/agx/env_prefill.hpp"
#include "strata/agx/marlin_repack_agx.hpp"
#include "strata/agx/marlin_runtime_agx.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <type_traits>

namespace strata::agx::cuda {
namespace {

constexpr int kEmbd = static_cast<int>(strata::core::kCompiledGeometry.n_embd);  // 2048
constexpr int kFF   = static_cast<int>(strata::core::kCompiledGeometry.n_ff);    // 512
constexpr int kBatchCap = 512;
constexpr int kActBlockBytes = 80;       // canonical 80 B/64-elem Q8_1 prefill activation block
constexpr int kMagicI = 0x4B400000;      // IEEE-754 bits of 12582912.0f
constexpr float kMagicF = 12582912.0f;
constexpr int kSwapAbBN = 8;

struct alignas(4) MarlinDecQ81Block {
    __half2 ds;       // low = d = amax / 127, high = s = fp16(sum(x)) (NOT d*sum(q) — Q4_K computes sum(q) directly)
    int8_t  qs[32];
};
static_assert(sizeof(MarlinDecQ81Block) == 36, "MarlinDecQ81Block must match llama.cpp block_q8_1 (36 B)");

struct MarlinBlobBatch {
    int e0 = 0;
    int e1 = 0;
    const uint8_t* blob[kBatchCap] = {};
};

struct alignas(16) MarlinWorkMeta {
    const uint8_t* blob;
    int fb;
    int row0;
    int nrows;
    int _pad;
};
static_assert(offsetof(MarlinWorkMeta, blob) == 0, "MarlinWorkMeta::blob offset");
static_assert(offsetof(MarlinWorkMeta, row0) == 12, "MarlinWorkMeta::row0 offset");
static_assert(offsetof(MarlinWorkMeta, nrows) == 16, "MarlinWorkMeta::nrows offset");

template <int WT>
struct MarlinRtTileOf;
template <> struct MarlinRtTileOf<kMarlinTypeQ4K>   { using type = MarlinTileQ4K; };
template <> struct MarlinRtTileOf<kMarlinTypeIQ4XS> { using type = MarlinTileIQ4XS; };

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

__device__ __forceinline__ int rt_fresh_tid() {
    int t;
    asm volatile("mov.u32 %0, %%tid.x;\n" : "=r"(t));
    return t;
}

__device__ __forceinline__ int rt_fresh_ctaid_x() {
    int x;
    asm volatile("mov.u32 %0, %%ctaid.x;\n" : "=r"(x));
    return x;
}

__device__ __forceinline__ int32_t rt_lds_s32(uint32_t sm_addr) {
    int32_t v;
    asm volatile("ld.shared.s32 %0, [%1];\n" : "=r"(v) : "r"(sm_addr) : "memory");
    return v;
}

__device__ __forceinline__ uint64_t rt_lds_u64(uint32_t sm_addr) {
    uint64_t v;
    asm volatile("ld.shared.u64 %0, [%1];\n" : "=l"(v) : "r"(sm_addr) : "memory");
    return v;
}

__device__ __forceinline__ float rt_dotf(int d) {
    return __int_as_float(d) - kMagicF;
}

__device__ __forceinline__ float rt_half_at(uint32_t bits) {
    return __half2float(__ushort_as_half(static_cast<uint16_t>(bits)));
}

__device__ __forceinline__ uint64_t rt_l2_ef_policy() {
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
    return pol;
}

__device__ __forceinline__ uint4 rt_ld_ef_u128(const void* p, uint64_t pol) {
    uint4 v;
    asm volatile("ld.global.nc.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ uint2 rt_ld_ef_u64(const void* p, uint64_t pol) {
    uint2 v;
    asm volatile("ld.global.nc.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;\n"
                 : "=r"(v.x), "=r"(v.y) : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ uint32_t rt_ld_ef_u32(const void* p, uint64_t pol) {
    uint32_t v;
    asm volatile("ld.global.nc.L2::cache_hint.u32 %0, [%1], %2;\n"
                 : "=r"(v) : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ uint32_t rt_lop3_and(uint32_t a, uint32_t mask) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, 0, 0xC0;\n" : "=r"(d) : "r"(a), "r"(mask));
    return d;
}

__device__ __forceinline__ uint32_t rt_lop3_and_or(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;\n" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ uint32_t rt_smem_swizzle_off(int row, int chunk16) {
    const int sw = chunk16 ^ ((row >> 1) & 3);
    return static_cast<uint32_t>((row << 6) | (sw << 4));
}

__device__ __forceinline__ void rt_cp16(uint32_t sm_addr, const void* src_glob, unsigned sz) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(sm_addr), "l"(src_glob), "r"(sz) : "memory");
}

__device__ __forceinline__ void rt_cp8(uint32_t sm_addr, const void* src_glob, unsigned sz) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
                 :: "r"(sm_addr), "l"(src_glob), "r"(sz) : "memory");
}

__device__ __forceinline__ void rt_cp16_ca(uint32_t sm_addr, const void* src_glob, unsigned sz) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(sm_addr), "l"(src_glob), "r"(sz) : "memory");
}

__device__ __forceinline__ void rt_cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void rt_cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void rt_ldsm4(uint32_t (&r)[4], uint32_t sm_addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(sm_addr) : "memory");
}

__device__ __forceinline__ uint32_t rt_lds_u32(uint32_t sm_addr) {
    uint32_t v;
    asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(sm_addr) : "memory");
    return v;
}

__device__ __forceinline__ float rt_lds_f1(uint32_t sm_addr) {
    float v;
    asm volatile("ld.shared.f32 %0, [%1];\n" : "=f"(v) : "r"(sm_addr) : "memory");
    return v;
}

__device__ __forceinline__ float2 rt_lds_f2(uint32_t sm_addr) {
    float2 v;
    asm volatile("ld.shared.v2.f32 {%0,%1}, [%2];\n"
                 : "=f"(v.x), "=f"(v.y) : "r"(sm_addr) : "memory");
    return v;
}

__device__ __forceinline__ float2 rt_lds_f2_off32(uint32_t sm_addr) {
    float2 v;
    asm volatile("ld.shared.v2.f32 {%0,%1}, [%2+32];\n"
                 : "=f"(v.x), "=f"(v.y) : "r"(sm_addr) : "memory");
    return v;
}

__device__ __forceinline__ float4 rt_lds_f4(uint32_t sm_addr) {
    float4 v;
    asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];\n"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(sm_addr) : "memory");
    return v;
}

__device__ __forceinline__ float4 rt_lds_f4_off64(uint32_t sm_addr) {
    float4 v;
    asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4+64];\n"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(sm_addr) : "memory");
    return v;
}

__device__ __forceinline__ int rt_dp4a_u8_s8(uint32_t a_u8, uint32_t b_s8, int c) {
    int d;
    asm("dp4a.u32.s32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a_u8), "r"(b_s8), "r"(c));
    return d;
}

__device__ __forceinline__ void rt_mma32_s8_u8(int (&d)[4], const uint32_t (&a)[4],
                                               uint32_t b0, uint32_t b1) {
    d[0] = kMagicI;
    d[1] = kMagicI;
    d[2] = kMagicI;
    d[3] = kMagicI;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void rt_mma32_u8_s8(int (&d)[4], const uint32_t (&a)[4],
                                               uint32_t b0, uint32_t b1) {
    d[0] = kMagicI;
    d[1] = kMagicI;
    d[2] = kMagicI;
    d[3] = kMagicI;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void rt_mma32_s8_s8(int (&d)[4], const uint32_t (&a)[4],
                                               uint32_t b0, uint32_t b1) {
    d[0] = kMagicI;
    d[1] = kMagicI;
    d[2] = kMagicI;
    d[3] = kMagicI;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void rt_iq4xs_unpack_b(uint32_t w, uint32_t& b0, uint32_t& b1) {
    constexpr uint32_t kKv0 = 0xBFAD9881u;  // {-127, -104, -83, -65}
    constexpr uint32_t kKv1 = 0xF6EADDCFu;  // { -49,  -35, -22, -10}
    constexpr uint32_t kKv2 = 0x26190D01u;  // {  +1,  +13, +25, +38}
    constexpr uint32_t kKv3 = 0x71594535u;  // { +53,  +69, +89,+113}
    const uint32_t idx01 = rt_lop3_and(w, 0x77777777u);
    const uint32_t sel01 = rt_lop3_and_or(w >> 1, 0x44444444u, 0x32103210u);
    const uint32_t lv0 = __byte_perm(kKv0, kKv1, idx01);
    const uint32_t hv0 = __byte_perm(kKv2, kKv3, idx01);
    b0 = __byte_perm(lv0, hv0, sel01);
    const uint32_t idx1 = idx01 >> 16;
    const uint32_t sel1 = sel01 >> 16;
    const uint32_t lv1 = __byte_perm(kKv0, kKv1, idx1);
    const uint32_t hv1 = __byte_perm(kKv2, kKv3, idx1);
    b1 = __byte_perm(lv1, hv1, sel1);
}

__device__ __forceinline__ float rt_silu_mul(float g, float u) {
    const float h = __fmul_rn(__fdiv_rn(g, 1.0f + __expf(-g)), u);
    return isfinite(h) ? h : 0.0f;
}

__device__ __forceinline__ void rt_store_q8_1_36(float xi, MarlinDecQ81Block* dst, long long idx) {
    float amax = fabsf(xi);
    float sum = xi;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    }
    const float d = isfinite(amax) ? strata::kernels::q8_1_finite(amax / 127.0f) : 0.0f;
    const int8_t q = isfinite(xi) ? strata::kernels::q8_1_quant(xi, d, isfinite(amax) ? amax : 0.0f) : static_cast<int8_t>(0);
    const long long ib = idx >> 5;
    const int lane = static_cast<int>(idx & 31);
    dst[ib].qs[lane] = q;
    if (lane == 0) {
        const float sum_fin = isfinite(sum) ? sum : 0.0f;
        dst[ib].ds = strata::kernels::q8_1_ds(d, sum_fin);
    }
}

// Prefix-scan of per-expert row tile counts for up to 512 experts (supports NT=128 & NT=256).
template <int NT, int BM>
__device__ __forceinline__ void rt_build_pair_ps(uint8_t* smem, uint32_t off_ps,
                                                 const MarlinBlobBatch& b,
                                                 const int32_t* __restrict__ off) {
    constexpr int CHUNKS = 512 / NT;      // 4 for NT=128, 2 for NT=256
    constexpr int NWARPS = NT / 32;       // 4 for NT=128, 8 for NT=256 -> CHUNKS*NWARPS == 16 always
    constexpr int BM_SHIFT = (BM == 128) ? 7 : 6;
    const int tid0 = rt_fresh_tid();
    const int lane0 = tid0 & 31;
    const int warp0 = tid0 >> 5;
    const int n_exp = b.e1 - b.e0;
    int32_t* const pair_ps = reinterpret_cast<int32_t*>(smem + off_ps);
    int32_t* const scan_tmp = reinterpret_cast<int32_t*>(smem);
#pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        const int idx = c * NT + tid0;
        const int32_t cnt = (idx < n_exp) ? (off[b.e0 + idx + 1] - off[b.e0 + idx]) : 0;
        const int32_t v = (cnt > 0) ? ((cnt + (BM - 1)) >> BM_SHIFT) : 0;
        int32_t inc = v;
#pragma unroll
        for (int s = 1; s < 32; s <<= 1) {
            const int32_t up = __shfl_up_sync(0xFFFFFFFFu, inc, s);
            if (lane0 >= s) inc += up;
        }
        if (lane0 == 31) scan_tmp[c * NWARPS + warp0] = inc;
        if (idx < n_exp) scan_tmp[16 + idx] = inc - v;
    }
    __syncthreads();
    if (tid0 < 16) {
        const int32_t wv = scan_tmp[tid0];
        int32_t winc = wv;
#pragma unroll
        for (int s = 1; s < 16; s <<= 1) {
            const int32_t up = __shfl_up_sync(0x0000FFFFu, winc, s);
            if (tid0 >= s) winc += up;
        }
        scan_tmp[tid0] = winc - wv;
        if (tid0 == 15) pair_ps[n_exp] = winc;
    }
    __syncthreads();
#pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        const int idx = c * NT + tid0;
        if (idx < n_exp) pair_ps[idx] = scan_tmp[c * NWARPS + warp0] + scan_tmp[16 + idx];
    }
    __syncthreads();
}

#endif  // __CUDA_ARCH__ >= 800

// =================================================================================================
// 1. Ragged MoE Prefill GU + Fused SwiGLU -> Canonical 80 B Q8_1 `ha[]` (`BM=64` & `BM=128`)
// =================================================================================================

template <int WT, int BM>
__host__ __device__ constexpr size_t marlin_prefill_gu_smem_bytes() {
    constexpr int NT = BM * 4;  // 256 (BM=64, 2 CTAs/SM) or 512 (BM=128, 1 CTA/SM) -> 512 threads/SM, 32 acc regs/thread
    constexpr int NWARPS = NT / 32;
    constexpr int AST = 3;
    constexpr int ACT_STAGE = BM * 64;
    constexpr int META_STAGE = BM * ((WT == kMarlinTypeQ4K) ? 16 : 8);
    constexpr size_t SC_B = static_cast<size_t>(NWARPS) * 16u * ((WT == kMarlinTypeQ4K) ? 16u : 8u);
    constexpr size_t SR_B = static_cast<size_t>(BM) * sizeof(int32_t);
    constexpr size_t EP_B = 2u * static_cast<size_t>(BM >> 1) * 68u * sizeof(float);
    constexpr size_t WM_RAW = static_cast<size_t>(AST * ACT_STAGE + AST * META_STAGE) + SC_B + SR_B;
    constexpr size_t OFF_WM = (WM_RAW > EP_B) ? WM_RAW : EP_B;
    constexpr size_t PS_B = (((kBatchCap + 1u) * sizeof(int32_t)) + 15u) & ~size_t(15u);
    return OFF_WM + sizeof(MarlinWorkMeta) + PS_B;
}

template <int WT, int BM>
__global__ void __launch_bounds__((BM == 64 ? 256 : 512), (BM == 64 ? 2 : 1))
marlin_moe_prefill_gu_swiglu_kernel(const MarlinBlobBatch b,
                                    size_t marlin_up_off,
                                    const int32_t* __restrict__ off,
                                    const uint8_t* __restrict__ xa_u8,
                                    const int32_t* __restrict__ src,
                                    uint8_t* __restrict__ ha_u8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(WT == kMarlinTypeQ4K || WT == kMarlinTypeIQ4XS, "Marlin prefill GU supports Q4_K & IQ4_XS");
    static_assert(BM == 64 || BM == 128, "Marlin prefill GU supports BM in {64, 128}");
    using TileT = typename MarlinRtTileOf<WT>::type;
    constexpr int NT = BM * 4;
    constexpr int NWARPS = NT / 32;
    constexpr int MI_TILES = 2;
    constexpr int AST = 3;
    constexpr int ACT_STAGE = BM * 64;
    constexpr int META_ROW_B = (WT == kMarlinTypeQ4K) ? 16 : 8;
    constexpr int META_STAGE = BM * META_ROW_B;
    constexpr uint32_t OFF_AM = static_cast<uint32_t>(AST * ACT_STAGE);
    constexpr uint32_t OFF_SC = OFF_AM + static_cast<uint32_t>(AST * META_STAGE);
    constexpr uint32_t SC_B = static_cast<uint32_t>(NWARPS * 16 * ((WT == kMarlinTypeQ4K) ? 16 : 8));
    constexpr uint32_t OFF_SR = OFF_SC + SC_B;
    constexpr int EP_ROWS = BM >> 1;
    constexpr uint32_t EP_HALF_B = static_cast<uint32_t>(EP_ROWS) * 68u * sizeof(float);
    constexpr uint32_t OFF_WM_RAW = OFF_SR + static_cast<uint32_t>(BM * 4);
    constexpr uint32_t OFF_WM = (OFF_WM_RAW > 2u * EP_HALF_B) ? OFF_WM_RAW : (2u * EP_HALF_B);
    constexpr uint32_t OFF_PS = OFF_WM + static_cast<uint32_t>(sizeof(MarlinWorkMeta));
    constexpr int NS = kEmbd >> 6;          // 32
    constexpr int K_TILES = kEmbd >> 8;     // 8
    constexpr size_t X_ROW_B = static_cast<size_t>(NS) * static_cast<size_t>(kActBlockBytes);
    constexpr size_t H_ROW_B = static_cast<size_t>(kFF >> 6) * static_cast<size_t>(kActBlockBytes);
    static_assert(static_cast<size_t>(2u * EP_HALF_B) <= static_cast<size_t>(OFF_WM),
                  "GU ep_g/ep_u scratch must not overlap wm_meta");

    extern __shared__ __align__(16) uint8_t smem[];
    rt_build_pair_ps<NT, BM>(smem, OFF_PS, b, off);

    const int n_exp = b.e1 - b.e0;
    const int total_pairs = reinterpret_cast<const int32_t*>(smem + OFF_PS)[n_exp];
    if (static_cast<int>(blockIdx.y) >= total_pairs) return;

    int ns = NS;
    asm volatile("" : "+r"(ns));

    for (int pair_idx = static_cast<int>(blockIdx.y); pair_idx < total_pairs; pair_idx += static_cast<int>(gridDim.y)) {
        if (pair_idx != static_cast<int>(blockIdx.y)) __syncthreads();
        {
            const int tid0 = rt_fresh_tid();
            const int32_t* const pair_ps = reinterpret_cast<const int32_t*>(smem + OFF_PS);
            int32_t* const s_sr = reinterpret_cast<int32_t*>(smem + OFF_SR);
            MarlinWorkMeta* const wm_meta = reinterpret_cast<MarlinWorkMeta*>(smem + OFF_WM);
            if (tid0 == 0) {
                int lo = 0, hi = n_exp;
                while (lo + 1 < hi) {
                    const int mid = (lo + hi) >> 1;
                    if (pair_ps[mid] <= pair_idx) lo = mid;
                    else hi = mid;
                }
                const int e = b.e0 + lo;
                const int row0 = off[e] + (pair_idx - pair_ps[lo]) * BM;
                const int nrows = min(BM, off[e + 1] - row0);
                wm_meta->blob = b.blob[lo];
                wm_meta->fb = static_cast<int>(blockIdx.x);
                wm_meta->row0 = row0;
                wm_meta->nrows = nrows;
            }
            __syncthreads();
            const int nr = wm_meta->nrows;
            if (tid0 < BM) {
                s_sr[tid0] = (tid0 < nr) ? __ldg(src + wm_meta->row0 + tid0) : -1;
            }
            __syncthreads();
        }

        auto load_act_slot = [&](int s, int slot) {
            const int t_la = rt_fresh_tid();
            const int dr = t_la >> 2;      // 0..BM-1 (1 row per 4 threads)
            const int dq = t_la & 3;
            const uint32_t sm_b = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
            const uint32_t q_base = sm_b + static_cast<uint32_t>(slot * ACT_STAGE);
            const uint32_t m_base = sm_b + OFF_AM + static_cast<uint32_t>(slot * META_STAGE);
            const int sr0 = rt_lds_s32(sm_b + OFF_SR + static_cast<uint32_t>(dr * 4));
            const bool ok0 = sr0 >= 0;
            const uint8_t* blk0 = ok0
                ? (xa_u8 + static_cast<size_t>(sr0) * X_ROW_B + static_cast<size_t>(s) * kActBlockBytes)
                : xa_u8;
            rt_cp16(q_base + rt_smem_swizzle_off(dr, dq), blk0 + dq * 16, ok0 ? 16u : 0u);
            if (dq == 0) {
                if constexpr (WT == kMarlinTypeQ4K) {
                    rt_cp16_ca(m_base + static_cast<uint32_t>(dr * 16), blk0 + 64, ok0 ? 16u : 0u);
                } else {
                    rt_cp8(m_base + static_cast<uint32_t>(dr * 8), blk0 + 64, ok0 ? 8u : 0u);
                }
            }
        };

#pragma unroll
        for (int p = 0; p < AST - 1; ++p) {
            if (p < ns) load_act_slot(p, p);
            rt_cp_commit();
        }

        // np_idx == 0 -> Gate tile (fb*4 + wn); np_idx == 1 -> Up tile (fb*4 + wn)
        auto get_tile_ptr = [&](int np_idx, int sb_idx) -> const TileT* {
            const int wn_l = (rt_fresh_tid() >> 5) & 3;
            const uint32_t sm_b = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
            const uint8_t* const blob_p = reinterpret_cast<const uint8_t*>(rt_lds_u64(sm_b + OFF_WM));
            const uint8_t* const base = (np_idx == 0) ? blob_p : (blob_p + marlin_up_off);
            const size_t nt_l = static_cast<size_t>(rt_fresh_ctaid_x() * 4 + wn_l);
            return reinterpret_cast<const TileT*>(base) + nt_l * static_cast<size_t>(K_TILES) + sb_idx;
        };

        // Prime Gate stage-0 weight tile into registers before entering K-loop (hides DRAM latency).
        uint4 w0_cur = rt_ld_ef_u128(get_tile_ptr(0, 0)->qs[0][rt_fresh_tid() & 31], rt_l2_ef_policy());

        float acc[MI_TILES][4][4];
#pragma unroll
        for (int mi = 0; mi < MI_TILES; ++mi)
#pragma unroll
            for (int ni = 0; ni < 4; ++ni)
#pragma unroll
                for (int q = 0; q < 4; ++q) acc[mi][ni][q] = 0.0f;

        int cur_slot = 0;

#pragma unroll 1
        for (int s = 0; s < ns; ++s) {
            rt_cp_wait<AST - 2>();
            __syncthreads();

            const int load_s = s + (AST - 1);
            if (load_s < ns) {
                const int load_slot = (cur_slot == 0) ? 2 : (cur_slot - 1);
                load_act_slot(load_s, load_slot);
            }
            rt_cp_commit();

            auto stage_scales = [&](int np_idx) {
                const int t_s = rt_fresh_tid();
                const int lane_s = t_s & 31;
                if ((lane_s >> 2) == 0) {
                    const int warp_s = t_s >> 5;
                    const int tt_s = lane_s & 3;
                    const int sb_s = s >> 2;
                    const int j64_s = s & 3;
                    const TileT* const tp = get_tile_ptr(np_idx, sb_s);
                    const uint64_t ef_pol_s = rt_l2_ef_policy();
                    if constexpr (WT == kMarlinTypeQ4K) {
                        float4* const sc_w = reinterpret_cast<float4*>(smem + OFF_SC) + warp_s * 16 + tt_s;
                        {
                            const uint2 dm0 = rt_ld_ef_u64(tp->dm_pairs[tt_s], ef_pol_s);
                            const uint2 sm0 = rt_ld_ef_u64(tp->sm_pairs[j64_s][tt_s], ef_pol_s);
                            const float d0a = rt_half_at(dm0.x);
                            const float m0a = -rt_half_at(dm0.x >> 16);
                            const float d0b = rt_half_at(dm0.y);
                            const float m0b = -rt_half_at(dm0.y >> 16);
                            sc_w[0] = make_float4(d0a * static_cast<float>(sm0.x & 0xFFu),
                                                  d0b * static_cast<float>(sm0.y & 0xFFu),
                                                  m0a * static_cast<float>((sm0.x >> 8) & 0xFFu),
                                                  m0b * static_cast<float>((sm0.y >> 8) & 0xFFu));
                            sc_w[8] = make_float4((d0a * 0.0625f) * static_cast<float>((sm0.x >> 16) & 0xFFu),
                                                  (d0b * 0.0625f) * static_cast<float>((sm0.y >> 16) & 0xFFu),
                                                  m0a * static_cast<float>((sm0.x >> 24) & 0xFFu),
                                                  m0b * static_cast<float>((sm0.y >> 24) & 0xFFu));
                        }
                        {
                            const uint2 dm1 = rt_ld_ef_u64(tp->dm_pairs[4 + tt_s], ef_pol_s);
                            const uint2 sm1 = rt_ld_ef_u64(tp->sm_pairs[j64_s][4 + tt_s], ef_pol_s);
                            const float d1a = rt_half_at(dm1.x);
                            const float m1a = -rt_half_at(dm1.x >> 16);
                            const float d1b = rt_half_at(dm1.y);
                            const float m1b = -rt_half_at(dm1.y >> 16);
                            sc_w[4]  = make_float4(d1a * static_cast<float>(sm1.x & 0xFFu),
                                                   d1b * static_cast<float>(sm1.y & 0xFFu),
                                                   m1a * static_cast<float>((sm1.x >> 8) & 0xFFu),
                                                   m1b * static_cast<float>((sm1.y >> 8) & 0xFFu));
                            sc_w[12] = make_float4((d1a * 0.0625f) * static_cast<float>((sm1.x >> 16) & 0xFFu),
                                                   (d1b * 0.0625f) * static_cast<float>((sm1.y >> 16) & 0xFFu),
                                                   m1a * static_cast<float>((sm1.x >> 24) & 0xFFu),
                                                   m1b * static_cast<float>((sm1.y >> 24) & 0xFFu));
                        }
                    } else {
                        float2* const sc_w = reinterpret_cast<float2*>(smem + OFF_SC) + warp_s * 16 + tt_s;
                        {
                            const uint32_t dp0 = rt_ld_ef_u32(&tp->d_pairs[tt_s], ef_pol_s);
                            const uint32_t ls0 = rt_ld_ef_u32(&tp->ls_pairs[j64_s][tt_s], ef_pol_s);
                            const float d0a = rt_half_at(dp0);
                            const float d0b = rt_half_at(dp0 >> 16);
                            sc_w[0] = make_float2(d0a * static_cast<float>(static_cast<int8_t>(ls0 & 0xFFu)),
                                                  d0b * static_cast<float>(static_cast<int8_t>((ls0 >> 8) & 0xFFu)));
                            sc_w[8] = make_float2(d0a * static_cast<float>(static_cast<int8_t>((ls0 >> 16) & 0xFFu)),
                                                  d0b * static_cast<float>(static_cast<int8_t>((ls0 >> 24) & 0xFFu)));
                        }
                        {
                            const uint32_t dp1 = rt_ld_ef_u32(&tp->d_pairs[4 + tt_s], ef_pol_s);
                            const uint32_t ls1 = rt_ld_ef_u32(&tp->ls_pairs[j64_s][4 + tt_s], ef_pol_s);
                            const float d1a = rt_half_at(dp1);
                            const float d1b = rt_half_at(dp1 >> 16);
                            sc_w[4]  = make_float2(d1a * static_cast<float>(static_cast<int8_t>(ls1 & 0xFFu)),
                                                   d1b * static_cast<float>(static_cast<int8_t>((ls1 >> 8) & 0xFFu)));
                            sc_w[12] = make_float2(d1a * static_cast<float>(static_cast<int8_t>((ls1 >> 16) & 0xFFu)),
                                                   d1b * static_cast<float>(static_cast<int8_t>((ls1 >> 24) & 0xFFu)));
                        }
                    }
                }
                __syncwarp();
            };

            auto run_np_half = [&](auto np_tag, auto h_tag, const uint4& w_vec) {
                constexpr int NP = decltype(np_tag)::value;
                constexpr int H = decltype(h_tag)::value;

                if constexpr (WT == kMarlinTypeQ4K) {
                    constexpr uint32_t kNibMask = (H == 0) ? 0x0F0F0F0Fu : 0xF0F0F0F0u;
#pragma unroll
                    for (int mi = 0; mi < MI_TILES; ++mi) {
                        const uint32_t sm_base_m = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
                        const uint32_t stage_a = sm_base_m + static_cast<uint32_t>(cur_slot * ACT_STAGE);
                        const int t_i = rt_fresh_tid();
                        const int l_i = t_i & 31;
                        const int w_i = t_i >> 5;
                        const int warp_m0 = (w_i >> 2) * 32;
                        uint32_t a[4];
                        rt_ldsm4(a, stage_a + rt_smem_swizzle_off(warp_m0 + mi * 16 + (l_i & 15), (H << 1) | ((l_i >> 4) & 1)));
                        const uint32_t mr0 = sm_base_m + OFF_AM + static_cast<uint32_t>(cur_slot * META_STAGE) +
                                             static_cast<uint32_t>((warp_m0 + mi * 16 + (l_i >> 2)) * 16);
                        const float dx0 = rt_lds_f1(mr0 + static_cast<uint32_t>(H * 4));
                        const float xs0 = rt_lds_f1(mr0 + static_cast<uint32_t>(8 + H * 4));
                        const float dx1 = rt_lds_f1(mr0 + static_cast<uint32_t>(128 + H * 4));
                        const float xs1 = rt_lds_f1(mr0 + static_cast<uint32_t>(136 + H * 4));
                        const uint32_t sc_addr0 = sm_base_m + OFF_SC +
                                                  static_cast<uint32_t>((w_i * 16 + H * 8 + (l_i & 3)) * 16);
                        int d0[4], d1[4];
                        rt_mma32_s8_u8(d0, a, rt_lop3_and(w_vec.x, kNibMask), rt_lop3_and(w_vec.y, kNibMask));
                        rt_mma32_s8_u8(d1, a, rt_lop3_and(w_vec.z, kNibMask), rt_lop3_and(w_vec.w, kNibMask));
                        const float4 sc0 = rt_lds_f4(sc_addr0);
                        const float4 sc1 = rt_lds_f4_off64(sc_addr0);
                        acc[mi][2 * NP + 0][0] = fmaf(dx0, fmaf(sc0.x, rt_dotf(d0[0]), sc0.z * xs0), acc[mi][2 * NP + 0][0]);
                        acc[mi][2 * NP + 0][1] = fmaf(dx0, fmaf(sc0.y, rt_dotf(d0[1]), sc0.w * xs0), acc[mi][2 * NP + 0][1]);
                        acc[mi][2 * NP + 0][2] = fmaf(dx1, fmaf(sc0.x, rt_dotf(d0[2]), sc0.z * xs1), acc[mi][2 * NP + 0][2]);
                        acc[mi][2 * NP + 0][3] = fmaf(dx1, fmaf(sc0.y, rt_dotf(d0[3]), sc0.w * xs1), acc[mi][2 * NP + 0][3]);
                        acc[mi][2 * NP + 1][0] = fmaf(dx0, fmaf(sc1.x, rt_dotf(d1[0]), sc1.z * xs0), acc[mi][2 * NP + 1][0]);
                        acc[mi][2 * NP + 1][1] = fmaf(dx0, fmaf(sc1.y, rt_dotf(d1[1]), sc1.w * xs0), acc[mi][2 * NP + 1][1]);
                        acc[mi][2 * NP + 1][2] = fmaf(dx1, fmaf(sc1.x, rt_dotf(d1[2]), sc1.z * xs1), acc[mi][2 * NP + 1][2]);
                        acc[mi][2 * NP + 1][3] = fmaf(dx1, fmaf(sc1.y, rt_dotf(d1[3]), sc1.w * xs1), acc[mi][2 * NP + 1][3]);
                    }
                } else {
                    uint32_t b00, b01, b10, b11;
                    rt_iq4xs_unpack_b(H == 0 ? w_vec.x : w_vec.z, b00, b01);
                    rt_iq4xs_unpack_b(H == 0 ? w_vec.y : w_vec.w, b10, b11);
#pragma unroll
                    for (int mi = 0; mi < MI_TILES; ++mi) {
                        const uint32_t sm_base_m = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
                        const uint32_t stage_a = sm_base_m + static_cast<uint32_t>(cur_slot * ACT_STAGE);
                        const int t_i = rt_fresh_tid();
                        const int l_i = t_i & 31;
                        const int w_i = t_i >> 5;
                        const int warp_m0 = (w_i >> 2) * 32;
                        uint32_t a[4];
                        rt_ldsm4(a, stage_a + rt_smem_swizzle_off(warp_m0 + mi * 16 + (l_i & 15), (H << 1) | ((l_i >> 4) & 1)));
                        const uint32_t mr0 = sm_base_m + OFF_AM + static_cast<uint32_t>(cur_slot * META_STAGE) +
                                             static_cast<uint32_t>((warp_m0 + mi * 16 + (l_i >> 2)) * 8 + H * 4);
                        const float dx0 = rt_lds_f1(mr0);
                        const float dx1 = rt_lds_f1(mr0 + 64u);
                        const uint32_t sc_addr0 = sm_base_m + OFF_SC +
                                                  static_cast<uint32_t>((w_i * 16 + H * 8 + (l_i & 3)) * 8);
                        int d0[4], d1[4];
                        rt_mma32_s8_s8(d0, a, b00, b01);
                        rt_mma32_s8_s8(d1, a, b10, b11);
                        const float2 sc0 = rt_lds_f2(sc_addr0);
                        const float2 sc1 = rt_lds_f2_off32(sc_addr0);
                        acc[mi][2 * NP + 0][0] = fmaf(sc0.x * dx0, rt_dotf(d0[0]), acc[mi][2 * NP + 0][0]);
                        acc[mi][2 * NP + 0][1] = fmaf(sc0.y * dx0, rt_dotf(d0[1]), acc[mi][2 * NP + 0][1]);
                        acc[mi][2 * NP + 0][2] = fmaf(sc0.x * dx1, rt_dotf(d0[2]), acc[mi][2 * NP + 0][2]);
                        acc[mi][2 * NP + 0][3] = fmaf(sc0.y * dx1, rt_dotf(d0[3]), acc[mi][2 * NP + 0][3]);
                        acc[mi][2 * NP + 1][0] = fmaf(sc1.x * dx0, rt_dotf(d1[0]), acc[mi][2 * NP + 1][0]);
                        acc[mi][2 * NP + 1][1] = fmaf(sc1.y * dx0, rt_dotf(d1[1]), acc[mi][2 * NP + 1][1]);
                        acc[mi][2 * NP + 1][2] = fmaf(sc1.x * dx1, rt_dotf(d1[2]), acc[mi][2 * NP + 1][2]);
                        acc[mi][2 * NP + 1][3] = fmaf(sc1.y * dx1, rt_dotf(d1[3]), acc[mi][2 * NP + 1][3]);
                    }
                }
            };

            uint4 w1_cur;
            {
                stage_scales(0);
                // Prefetch Up weight w1 BEFORE Gate MMAs so 100% of w1 DRAM latency hides behind Gate TCs.
                w1_cur = rt_ld_ef_u128(get_tile_ptr(1, s >> 2)->qs[s & 3][rt_fresh_tid() & 31], rt_l2_ef_policy());
                run_np_half(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{}, w0_cur);
                __syncwarp();
                run_np_half(std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{}, w0_cur);
                __syncwarp();
            }
            {
                stage_scales(1);
                // Prefetch next-step Gate weight w0_nxt BEFORE Up MMAs.
                uint4 w0_nxt{};
                if (s + 1 < ns) {
                    const int sn = s + 1;
                    w0_nxt = rt_ld_ef_u128(get_tile_ptr(0, sn >> 2)->qs[sn & 3][rt_fresh_tid() & 31], rt_l2_ef_policy());
                }
                run_np_half(std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{}, w1_cur);
                __syncwarp();
                run_np_half(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{}, w1_cur);
                __syncwarp();
                w0_cur = w0_nxt;
            }
            if (++cur_slot == AST) cur_slot = 0;
        }

        rt_cp_wait<0>();
        __syncthreads();

        // Fused SwiGLU -> canonical 80 B/64-elem Q8_1 `ha[]` in 2 passes reusing dead activation SMEM.
        const int ep_tid = rt_fresh_tid();
        const int ep_warp = ep_tid >> 5;
        const int ep_lane = ep_tid & 31;
        const int ep_wn = ep_warp & 3;
        const int ep_wm = ep_warp >> 2;
        const int ep_g_lane = ep_lane >> 2;
        const int ep_t = ep_lane & 3;
        const uint32_t sm_ep = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
        const int ep_row0 = rt_lds_s32(sm_ep + OFF_WM + 12u);
        const int ep_nrows = rt_lds_s32(sm_ep + OFF_WM + 16u);
        const int ep_fb = rt_fresh_ctaid_x();
        float (*ep_g)[68] = reinterpret_cast<float (*)[68]>(smem);
        float (*ep_u)[68] = reinterpret_cast<float (*)[68]>(smem + EP_HALF_B);

#pragma unroll
        for (int mi = 0; mi < MI_TILES; ++mi) {
            if (mi > 0) __syncthreads();
            const int r_base_w = ep_wm * 32 + mi * 16;
            const int sm_r0 = ep_wm * 16 + ep_g_lane;
            const int sm_r1 = sm_r0 + 8;
            const bool ok_r0 = (r_base_w + ep_g_lane) < ep_nrows;
            const bool ok_r1 = (r_base_w + ep_g_lane + 8) < ep_nrows;
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int col = ep_wn * 16 + ni * 8 + 2 * ep_t;
                if (ok_r0) {
                    *reinterpret_cast<float2*>(&ep_g[sm_r0][col]) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
                    *reinterpret_cast<float2*>(&ep_u[sm_r0][col]) = make_float2(acc[mi][2 + ni][0], acc[mi][2 + ni][1]);
                }
                if (ok_r1) {
                    *reinterpret_cast<float2*>(&ep_g[sm_r1][col]) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
                    *reinterpret_cast<float2*>(&ep_u[sm_r1][col]) = make_float2(acc[mi][2 + ni][2], acc[mi][2 + ni][3]);
                }
            }
            __syncthreads();
            for (int r = ep_warp; r < EP_ROWS; r += NWARPS) {
                const int tile_row = (r >> 4) * 32 + mi * 16 + (r & 15);
                if (tile_row >= ep_nrows) continue;
                const float v0 = rt_silu_mul(ep_g[r][ep_lane], ep_u[r][ep_lane]);
                const float v1 = rt_silu_mul(ep_g[r][32 + ep_lane], ep_u[r][32 + ep_lane]);
                float a0 = fabsf(v0), a1 = fabsf(v1);
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    a0 = fmaxf(a0, __shfl_xor_sync(0xFFFFFFFFu, a0, o));
                    a1 = fmaxf(a1, __shfl_xor_sync(0xFFFFFFFFu, a1, o));
                }
                const float inv0 = (a0 > 0.0f && isfinite(a0)) ? __fdiv_rn(127.0f, a0) : 0.0f;
                const float inv1 = (a1 > 0.0f && isfinite(a1)) ? __fdiv_rn(127.0f, a1) : 0.0f;
                const int q0 = (inv0 != 0.0f) ? max(-127, min(127, __float2int_rn(v0 * inv0))) : 0;
                const int q1 = (inv1 != 0.0f) ? max(-127, min(127, __float2int_rn(v1 * inv1))) : 0;
                uint8_t* hblk = ha_u8 + static_cast<size_t>(ep_row0 + tile_row) * H_ROW_B +
                                static_cast<size_t>(ep_fb) * kActBlockBytes;
                hblk[ep_lane] = static_cast<uint8_t>(static_cast<int8_t>(q0));
                hblk[32 + ep_lane] = static_cast<uint8_t>(static_cast<int8_t>(q1));
                int s0 = q0, s1 = q1;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, o);
                    s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, o);
                }
                if (ep_lane == 0) {
                    *reinterpret_cast<float4*>(hblk + 64) = make_float4(
                        isfinite(a0) ? __fdiv_rn(a0, 127.0f) : 0.0f,
                        isfinite(a1) ? __fdiv_rn(a1, 127.0f) : 0.0f,
                        static_cast<float>(s0),
                        static_cast<float>(s1));
                }
            }
        }
    }
#else
    (void) b; (void) marlin_up_off; (void) off; (void) xa_u8; (void) src; (void) ha_u8;
#endif
}

// =================================================================================================
// 2. Ragged MoE Prefill Down -> FP32 or FP16 (`DM16`) `dm[]` (`BM=64` & `BM=128`)
// =================================================================================================

template <int WT, int BM>
__host__ __device__ constexpr size_t marlin_prefill_down_smem_bytes() {
    constexpr int NT = BM * 4;
    constexpr int NWARPS = NT / 32;
    constexpr int AST = 3;
    constexpr int ACT_STAGE = BM * 64;
    constexpr int META_STAGE = BM * ((WT == kMarlinTypeQ4K) ? 16 : 8);
    constexpr size_t SC_B = static_cast<size_t>(NWARPS) * 16u * ((WT == kMarlinTypeQ4K) ? 16u : 8u);
    constexpr size_t PS_B = (((kBatchCap + 1u) * sizeof(int32_t)) + 15u) & ~size_t(15u);
    return static_cast<size_t>(AST * ACT_STAGE + AST * META_STAGE) + SC_B + sizeof(MarlinWorkMeta) + PS_B;
}

template <int WT, int BM, bool DM16>
__global__ void __launch_bounds__((BM == 64 ? 256 : 512), (BM == 64 ? 2 : 1))
marlin_moe_prefill_down_kernel(const MarlinBlobBatch b,
                               size_t marlin_down_off,
                               const int32_t* __restrict__ off,
                               const uint8_t* __restrict__ ha_u8,
                               float* __restrict__ dm) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(WT == kMarlinTypeQ4K || WT == kMarlinTypeIQ4XS, "Marlin prefill Down supports Q4_K & IQ4_XS");
    static_assert(BM == 64 || BM == 128, "Marlin prefill Down supports BM in {64, 128}");
    using TileT = typename MarlinRtTileOf<WT>::type;
    constexpr int NT = BM * 4;
    constexpr int NWARPS = NT / 32;
    constexpr int MI_TILES = 2;
    constexpr int AST = 3;
    constexpr int ACT_STAGE = BM * 64;
    constexpr int META_ROW_B = (WT == kMarlinTypeQ4K) ? 16 : 8;
    constexpr int META_STAGE = BM * META_ROW_B;
    constexpr uint32_t OFF_AM = static_cast<uint32_t>(AST * ACT_STAGE);
    constexpr uint32_t OFF_SC = OFF_AM + static_cast<uint32_t>(AST * META_STAGE);
    constexpr uint32_t SC_B = static_cast<uint32_t>(NWARPS * 16 * ((WT == kMarlinTypeQ4K) ? 16 : 8));
    constexpr uint32_t OFF_WM = OFF_SC + SC_B;
    constexpr uint32_t OFF_PS = OFF_WM + static_cast<uint32_t>(sizeof(MarlinWorkMeta));
    constexpr int NS = kFF >> 6;           // 8
    constexpr int K_TILES = kFF >> 8;      // 2
    constexpr size_t H_ROW_B = static_cast<size_t>(NS) * static_cast<size_t>(kActBlockBytes);

    extern __shared__ __align__(16) uint8_t smem[];
    rt_build_pair_ps<NT, BM>(smem, OFF_PS, b, off);

    const int n_exp = b.e1 - b.e0;
    const int total_pairs = reinterpret_cast<const int32_t*>(smem + OFF_PS)[n_exp];
    if (static_cast<int>(blockIdx.y) >= total_pairs) return;

    int ns = NS;
    asm volatile("" : "+r"(ns));

    for (int pair_idx = static_cast<int>(blockIdx.y); pair_idx < total_pairs; pair_idx += static_cast<int>(gridDim.y)) {
        if (pair_idx != static_cast<int>(blockIdx.y)) __syncthreads();
        if (rt_fresh_tid() == 0) {
            const int32_t* const pair_ps = reinterpret_cast<const int32_t*>(smem + OFF_PS);
            MarlinWorkMeta* const wm_meta = reinterpret_cast<MarlinWorkMeta*>(smem + OFF_WM);
            int lo = 0, hi = n_exp;
            while (lo + 1 < hi) {
                const int mid = (lo + hi) >> 1;
                if (pair_ps[mid] <= pair_idx) lo = mid;
                else hi = mid;
            }
            const int e = b.e0 + lo;
            const int row0 = off[e] + (pair_idx - pair_ps[lo]) * BM;
            const int nrows = min(BM, off[e + 1] - row0);
            wm_meta->blob = b.blob[lo];
            wm_meta->fb = static_cast<int>(blockIdx.x);
            wm_meta->row0 = row0;
            wm_meta->nrows = nrows;
        }
        __syncthreads();

        auto load_act_slot = [&](int s, int slot) {
            const int t_la = rt_fresh_tid();
            const int dr = t_la >> 2;      // 0..BM-1 (1 row per 4 threads)
            const int dq = t_la & 3;
            const uint32_t sm_b = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
            const int row0_la = rt_lds_s32(sm_b + OFF_WM + 12u);
            const int nrows_la = rt_lds_s32(sm_b + OFF_WM + 16u);
            const uint32_t q_base = sm_b + static_cast<uint32_t>(slot * ACT_STAGE);
            const uint32_t m_base = sm_b + OFF_AM + static_cast<uint32_t>(slot * META_STAGE);
            const bool ok0 = dr < nrows_la;
            const uint8_t* blk0 = ok0
                ? (ha_u8 + static_cast<size_t>(row0_la + dr) * H_ROW_B + static_cast<size_t>(s) * kActBlockBytes)
                : ha_u8;
            rt_cp16(q_base + rt_smem_swizzle_off(dr, dq), blk0 + dq * 16, ok0 ? 16u : 0u);
            if (dq == 0) {
                if constexpr (WT == kMarlinTypeQ4K) {
                    rt_cp16_ca(m_base + static_cast<uint32_t>(dr * 16), blk0 + 64, ok0 ? 16u : 0u);
                } else {
                    rt_cp8(m_base + static_cast<uint32_t>(dr * 8), blk0 + 64, ok0 ? 8u : 0u);
                }
            }
        };

#pragma unroll
        for (int p = 0; p < AST - 1; ++p) {
            if (p < ns) load_act_slot(p, p);
            rt_cp_commit();
        }

        auto get_tile_ptr = [&](int np_idx, int sb_idx) -> const TileT* {
            const int wn_l = (rt_fresh_tid() >> 5) & 3;
            const uint32_t sm_b = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
            const uint8_t* const blob_p = reinterpret_cast<const uint8_t*>(rt_lds_u64(sm_b + OFF_WM));
            const TileT* const base = reinterpret_cast<const TileT*>(blob_p + marlin_down_off);
            const size_t nt_l = static_cast<size_t>(rt_fresh_ctaid_x() * 8 + wn_l * 2 + np_idx);
            return base + nt_l * static_cast<size_t>(K_TILES) + sb_idx;
        };

        uint4 w0_cur = rt_ld_ef_u128(get_tile_ptr(0, 0)->qs[0][rt_fresh_tid() & 31], rt_l2_ef_policy());

        float acc[MI_TILES][4][4];
#pragma unroll
        for (int mi = 0; mi < MI_TILES; ++mi)
#pragma unroll
            for (int ni = 0; ni < 4; ++ni)
#pragma unroll
                for (int q = 0; q < 4; ++q) acc[mi][ni][q] = 0.0f;

        int cur_slot = 0;

#pragma unroll 1
        for (int s = 0; s < ns; ++s) {
            rt_cp_wait<AST - 2>();
            __syncthreads();

            const int load_s = s + (AST - 1);
            if (load_s < ns) {
                const int load_slot = (cur_slot == 0) ? 2 : (cur_slot - 1);
                load_act_slot(load_s, load_slot);
            }
            rt_cp_commit();

            auto stage_scales = [&](int np_idx) {
                const int t_s = rt_fresh_tid();
                const int lane_s = t_s & 31;
                if ((lane_s >> 2) == 0) {
                    const int warp_s = t_s >> 5;
                    const int tt_s = lane_s & 3;
                    const int sb_s = s >> 2;
                    const int j64_s = s & 3;
                    const TileT* const tp = get_tile_ptr(np_idx, sb_s);
                    const uint64_t ef_pol_s = rt_l2_ef_policy();
                    if constexpr (WT == kMarlinTypeQ4K) {
                        float4* const sc_w = reinterpret_cast<float4*>(smem + OFF_SC) + warp_s * 16 + tt_s;
                        {
                            const uint2 dm0 = rt_ld_ef_u64(tp->dm_pairs[tt_s], ef_pol_s);
                            const uint2 sm0 = rt_ld_ef_u64(tp->sm_pairs[j64_s][tt_s], ef_pol_s);
                            const float d0a = rt_half_at(dm0.x);
                            const float m0a = -rt_half_at(dm0.x >> 16);
                            const float d0b = rt_half_at(dm0.y);
                            const float m0b = -rt_half_at(dm0.y >> 16);
                            sc_w[0] = make_float4(d0a * static_cast<float>(sm0.x & 0xFFu),
                                                  d0b * static_cast<float>(sm0.y & 0xFFu),
                                                  m0a * static_cast<float>((sm0.x >> 8) & 0xFFu),
                                                  m0b * static_cast<float>((sm0.y >> 8) & 0xFFu));
                            sc_w[8] = make_float4((d0a * 0.0625f) * static_cast<float>((sm0.x >> 16) & 0xFFu),
                                                  (d0b * 0.0625f) * static_cast<float>((sm0.y >> 16) & 0xFFu),
                                                  m0a * static_cast<float>((sm0.x >> 24) & 0xFFu),
                                                  m0b * static_cast<float>((sm0.y >> 24) & 0xFFu));
                        }
                        {
                            const uint2 dm1 = rt_ld_ef_u64(tp->dm_pairs[4 + tt_s], ef_pol_s);
                            const uint2 sm1 = rt_ld_ef_u64(tp->sm_pairs[j64_s][4 + tt_s], ef_pol_s);
                            const float d1a = rt_half_at(dm1.x);
                            const float m1a = -rt_half_at(dm1.x >> 16);
                            const float d1b = rt_half_at(dm1.y);
                            const float m1b = -rt_half_at(dm1.y >> 16);
                            sc_w[4]  = make_float4(d1a * static_cast<float>(sm1.x & 0xFFu),
                                                   d1b * static_cast<float>(sm1.y & 0xFFu),
                                                   m1a * static_cast<float>((sm1.x >> 8) & 0xFFu),
                                                   m1b * static_cast<float>((sm1.y >> 8) & 0xFFu));
                            sc_w[12] = make_float4((d1a * 0.0625f) * static_cast<float>((sm1.x >> 16) & 0xFFu),
                                                   (d1b * 0.0625f) * static_cast<float>((sm1.y >> 16) & 0xFFu),
                                                   m1a * static_cast<float>((sm1.x >> 24) & 0xFFu),
                                                   m1b * static_cast<float>((sm1.y >> 24) & 0xFFu));
                        }
                    } else {
                        float2* const sc_w = reinterpret_cast<float2*>(smem + OFF_SC) + warp_s * 16 + tt_s;
                        {
                            const uint32_t dp0 = rt_ld_ef_u32(&tp->d_pairs[tt_s], ef_pol_s);
                            const uint32_t ls0 = rt_ld_ef_u32(&tp->ls_pairs[j64_s][tt_s], ef_pol_s);
                            const float d0a = rt_half_at(dp0);
                            const float d0b = rt_half_at(dp0 >> 16);
                            sc_w[0] = make_float2(d0a * static_cast<float>(static_cast<int8_t>(ls0 & 0xFFu)),
                                                  d0b * static_cast<float>(static_cast<int8_t>((ls0 >> 8) & 0xFFu)));
                            sc_w[8] = make_float2(d0a * static_cast<float>(static_cast<int8_t>((ls0 >> 16) & 0xFFu)),
                                                  d0b * static_cast<float>(static_cast<int8_t>((ls0 >> 24) & 0xFFu)));
                        }
                        {
                            const uint32_t dp1 = rt_ld_ef_u32(&tp->d_pairs[4 + tt_s], ef_pol_s);
                            const uint32_t ls1 = rt_ld_ef_u32(&tp->ls_pairs[j64_s][4 + tt_s], ef_pol_s);
                            const float d1a = rt_half_at(dp1);
                            const float d1b = rt_half_at(dp1 >> 16);
                            sc_w[4]  = make_float2(d1a * static_cast<float>(static_cast<int8_t>(ls1 & 0xFFu)),
                                                   d1b * static_cast<float>(static_cast<int8_t>((ls1 >> 8) & 0xFFu)));
                            sc_w[12] = make_float2(d1a * static_cast<float>(static_cast<int8_t>((ls1 >> 16) & 0xFFu)),
                                                   d1b * static_cast<float>(static_cast<int8_t>((ls1 >> 24) & 0xFFu)));
                        }
                    }
                }
                __syncwarp();
            };

            auto run_np_half = [&](auto np_tag, auto h_tag, const uint4& w_vec) {
                constexpr int NP = decltype(np_tag)::value;
                constexpr int H = decltype(h_tag)::value;

                if constexpr (WT == kMarlinTypeQ4K) {
                    constexpr uint32_t kNibMask = (H == 0) ? 0x0F0F0F0Fu : 0xF0F0F0F0u;
#pragma unroll
                    for (int mi = 0; mi < MI_TILES; ++mi) {
                        const uint32_t sm_base_m = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
                        const uint32_t stage_a = sm_base_m + static_cast<uint32_t>(cur_slot * ACT_STAGE);
                        const int t_i = rt_fresh_tid();
                        const int l_i = t_i & 31;
                        const int w_i = t_i >> 5;
                        const int warp_m0 = (w_i >> 2) * 32;
                        uint32_t a[4];
                        rt_ldsm4(a, stage_a + rt_smem_swizzle_off(warp_m0 + mi * 16 + (l_i & 15), (H << 1) | ((l_i >> 4) & 1)));
                        const uint32_t mr0 = sm_base_m + OFF_AM + static_cast<uint32_t>(cur_slot * META_STAGE) +
                                             static_cast<uint32_t>((warp_m0 + mi * 16 + (l_i >> 2)) * 16);
                        const float dx0 = rt_lds_f1(mr0 + static_cast<uint32_t>(H * 4));
                        const float xs0 = rt_lds_f1(mr0 + static_cast<uint32_t>(8 + H * 4));
                        const float dx1 = rt_lds_f1(mr0 + static_cast<uint32_t>(128 + H * 4));
                        const float xs1 = rt_lds_f1(mr0 + static_cast<uint32_t>(136 + H * 4));
                        const uint32_t sc_addr0 = sm_base_m + OFF_SC +
                                                  static_cast<uint32_t>((w_i * 16 + H * 8 + (l_i & 3)) * 16);
                        int d0[4], d1[4];
                        rt_mma32_s8_u8(d0, a, rt_lop3_and(w_vec.x, kNibMask), rt_lop3_and(w_vec.y, kNibMask));
                        rt_mma32_s8_u8(d1, a, rt_lop3_and(w_vec.z, kNibMask), rt_lop3_and(w_vec.w, kNibMask));
                        const float4 sc0 = rt_lds_f4(sc_addr0);
                        const float4 sc1 = rt_lds_f4_off64(sc_addr0);
                        acc[mi][2 * NP + 0][0] = fmaf(dx0, fmaf(sc0.x, rt_dotf(d0[0]), sc0.z * xs0), acc[mi][2 * NP + 0][0]);
                        acc[mi][2 * NP + 0][1] = fmaf(dx0, fmaf(sc0.y, rt_dotf(d0[1]), sc0.w * xs0), acc[mi][2 * NP + 0][1]);
                        acc[mi][2 * NP + 0][2] = fmaf(dx1, fmaf(sc0.x, rt_dotf(d0[2]), sc0.z * xs1), acc[mi][2 * NP + 0][2]);
                        acc[mi][2 * NP + 0][3] = fmaf(dx1, fmaf(sc0.y, rt_dotf(d0[3]), sc0.w * xs1), acc[mi][2 * NP + 0][3]);
                        acc[mi][2 * NP + 1][0] = fmaf(dx0, fmaf(sc1.x, rt_dotf(d1[0]), sc1.z * xs0), acc[mi][2 * NP + 1][0]);
                        acc[mi][2 * NP + 1][1] = fmaf(dx0, fmaf(sc1.y, rt_dotf(d1[1]), sc1.w * xs0), acc[mi][2 * NP + 1][1]);
                        acc[mi][2 * NP + 1][2] = fmaf(dx1, fmaf(sc1.x, rt_dotf(d1[2]), sc1.z * xs1), acc[mi][2 * NP + 1][2]);
                        acc[mi][2 * NP + 1][3] = fmaf(dx1, fmaf(sc1.y, rt_dotf(d1[3]), sc1.w * xs1), acc[mi][2 * NP + 1][3]);
                    }
                } else {
                    uint32_t b00, b01, b10, b11;
                    rt_iq4xs_unpack_b(H == 0 ? w_vec.x : w_vec.z, b00, b01);
                    rt_iq4xs_unpack_b(H == 0 ? w_vec.y : w_vec.w, b10, b11);
#pragma unroll
                    for (int mi = 0; mi < MI_TILES; ++mi) {
                        const uint32_t sm_base_m = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
                        const uint32_t stage_a = sm_base_m + static_cast<uint32_t>(cur_slot * ACT_STAGE);
                        const int t_i = rt_fresh_tid();
                        const int l_i = t_i & 31;
                        const int w_i = t_i >> 5;
                        const int warp_m0 = (w_i >> 2) * 32;
                        uint32_t a[4];
                        rt_ldsm4(a, stage_a + rt_smem_swizzle_off(warp_m0 + mi * 16 + (l_i & 15), (H << 1) | ((l_i >> 4) & 1)));
                        const uint32_t mr0 = sm_base_m + OFF_AM + static_cast<uint32_t>(cur_slot * META_STAGE) +
                                             static_cast<uint32_t>((warp_m0 + mi * 16 + (l_i >> 2)) * 8 + H * 4);
                        const float dx0 = rt_lds_f1(mr0);
                        const float dx1 = rt_lds_f1(mr0 + 64u);
                        const uint32_t sc_addr0 = sm_base_m + OFF_SC +
                                                  static_cast<uint32_t>((w_i * 16 + H * 8 + (l_i & 3)) * 8);
                        int d0[4], d1[4];
                        rt_mma32_s8_s8(d0, a, b00, b01);
                        rt_mma32_s8_s8(d1, a, b10, b11);
                        const float2 sc0 = rt_lds_f2(sc_addr0);
                        const float2 sc1 = rt_lds_f2_off32(sc_addr0);
                        acc[mi][2 * NP + 0][0] = fmaf(sc0.x * dx0, rt_dotf(d0[0]), acc[mi][2 * NP + 0][0]);
                        acc[mi][2 * NP + 0][1] = fmaf(sc0.y * dx0, rt_dotf(d0[1]), acc[mi][2 * NP + 0][1]);
                        acc[mi][2 * NP + 0][2] = fmaf(sc0.x * dx1, rt_dotf(d0[2]), acc[mi][2 * NP + 0][2]);
                        acc[mi][2 * NP + 0][3] = fmaf(sc0.y * dx1, rt_dotf(d0[3]), acc[mi][2 * NP + 0][3]);
                        acc[mi][2 * NP + 1][0] = fmaf(sc1.x * dx0, rt_dotf(d1[0]), acc[mi][2 * NP + 1][0]);
                        acc[mi][2 * NP + 1][1] = fmaf(sc1.y * dx0, rt_dotf(d1[1]), acc[mi][2 * NP + 1][1]);
                        acc[mi][2 * NP + 1][2] = fmaf(sc1.x * dx1, rt_dotf(d1[2]), acc[mi][2 * NP + 1][2]);
                        acc[mi][2 * NP + 1][3] = fmaf(sc1.y * dx1, rt_dotf(d1[3]), acc[mi][2 * NP + 1][3]);
                    }
                }
            };

            uint4 w1_cur;
            {
                stage_scales(0);
                w1_cur = rt_ld_ef_u128(get_tile_ptr(1, s >> 2)->qs[s & 3][rt_fresh_tid() & 31], rt_l2_ef_policy());
                run_np_half(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{}, w0_cur);
                __syncwarp();
                run_np_half(std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{}, w0_cur);
                __syncwarp();
            }
            {
                stage_scales(1);
                uint4 w0_nxt{};
                if (s + 1 < ns) {
                    const int sn = s + 1;
                    w0_nxt = rt_ld_ef_u128(get_tile_ptr(0, sn >> 2)->qs[sn & 3][rt_fresh_tid() & 31], rt_l2_ef_policy());
                }
                run_np_half(std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{}, w1_cur);
                __syncwarp();
                run_np_half(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{}, w1_cur);
                __syncwarp();
                w0_cur = w0_nxt;
            }
            if (++cur_slot == AST) cur_slot = 0;
        }

        rt_cp_wait<0>();

        // Direct coalesced STG.64 (FP32) or STG.32 (__half2 DM16) epilogue (0 epilogue SMEM).
        const int ep_tid = rt_fresh_tid();
        const int ep_warp = ep_tid >> 5;
        const int ep_lane = ep_tid & 31;
        const int ep_wn = ep_warp & 3;
        const int ep_m0 = (ep_warp >> 2) * 32;
        const int ep_g = ep_lane >> 2;
        const int ep_t = ep_lane & 3;
        const uint32_t sm_ep = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
        const int ep_row0 = rt_lds_s32(sm_ep + OFF_WM + 12u);
        const int ep_nrows = rt_lds_s32(sm_ep + OFF_WM + 16u);
        const int ep_col0 = rt_fresh_ctaid_x() * 128 + ep_wn * 32 + 2 * ep_t;

        auto sat_h = [](float x) -> __half {
            const float c = isfinite(x) ? fminf(fmaxf(x, -65504.0f), 65504.0f) : 0.0f;
            return __float2half_rn(c);
        };

#pragma unroll
        for (int mi = 0; mi < MI_TILES; ++mi) {
            const int lr0 = ep_m0 + mi * 16 + ep_g;
            const int lr1 = lr0 + 8;
            if constexpr (!DM16) {
                if (lr0 < ep_nrows) {
                    float* const p0 = dm + static_cast<size_t>(ep_row0 + lr0) * kEmbd + ep_col0;
#pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        *reinterpret_cast<float2*>(p0 + ni * 8) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
                    }
                }
                if (lr1 < ep_nrows) {
                    float* const p1 = dm + static_cast<size_t>(ep_row0 + lr1) * kEmbd + ep_col0;
#pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        *reinterpret_cast<float2*>(p1 + ni * 8) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
                    }
                }
            } else {
                uint16_t* const dm16 = reinterpret_cast<uint16_t*>(dm);
                if (lr0 < ep_nrows) {
                    uint16_t* const p0 = dm16 + static_cast<size_t>(ep_row0 + lr0) * kEmbd + ep_col0;
#pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        const __half2 h = __halves2half2(sat_h(acc[mi][ni][0]), sat_h(acc[mi][ni][1]));
                        *reinterpret_cast<uint32_t*>(p0 + ni * 8) = *reinterpret_cast<const uint32_t*>(&h);
                    }
                }
                if (lr1 < ep_nrows) {
                    uint16_t* const p1 = dm16 + static_cast<size_t>(ep_row0 + lr1) * kEmbd + ep_col0;
#pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        const __half2 h = __halves2half2(sat_h(acc[mi][ni][2]), sat_h(acc[mi][ni][3]));
                        *reinterpret_cast<uint32_t*>(p1 + ni * 8) = *reinterpret_cast<const uint32_t*>(&h);
                    }
                }
            }
        }
    }
#else
    (void) b; (void) marlin_down_off; (void) off; (void) ha_u8; (void) dm;
#endif
}

// =================================================================================================
// 3. Decode Bucket Builder + `M=1` Split-K GEMV (`36 B block_q8_1`, 0 weight SMEM, 0 B ptxas reg-spills)
// =================================================================================================

__global__ void __launch_bounds__(512)
marlin_dec_build_buckets_kernel(const int32_t* __restrict__ grp_start,
                                const int32_t* __restrict__ n_groups,
                                int32_t* __restrict__ total_ntiles,
                                uint32_t* __restrict__ tile_desc,
                                int32_t* __restrict__ total_ncold,
                                int32_t* __restrict__ cold_grp_idx,
                                int32_t* __restrict__ overflow_flag,
                                int cap_groups, int max_tiles, int swapab_min_cnt) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;  // 0..15

    int ng = n_groups[0];
    const bool ng_ovf = (ng < 0 || ng > cap_groups || ng > 1024);
    if (ng < 0) ng = 0;
    if (ng > cap_groups) ng = cap_groups;
    if (ng > 1024) ng = 1024;
    if (swapab_min_cnt < 2) swapab_min_cnt = 2;

    const int g0 = tid;
    const int g1 = tid + 512;

    int s0 = 0, c0 = 0, nt0 = 0, nc0 = 0;
    if (g0 < ng) {
        s0 = grp_start[g0];
        c0 = grp_start[g0 + 1] - s0;
        if (c0 >= swapab_min_cnt) nt0 = (c0 + kSwapAbBN - 1) / kSwapAbBN;
        else if (c0 >= 1) nc0 = 1;
    }
    int s1 = 0, c1 = 0, nt1 = 0, nc1 = 0;
    if (g1 < ng) {
        s1 = grp_start[g1];
        c1 = grp_start[g1 + 1] - s1;
        if (c1 >= swapab_min_cnt) nt1 = (c1 + kSwapAbBN - 1) / kSwapAbBN;
        else if (c1 >= 1) nc1 = 1;
    }

    int pt0 = nt0, pt1 = nt1, pc0 = nc0, pc1 = nc1;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int u_t0 = __shfl_up_sync(0xFFFFFFFFu, pt0, off);
        const int u_t1 = __shfl_up_sync(0xFFFFFFFFu, pt1, off);
        const int u_c0 = __shfl_up_sync(0xFFFFFFFFu, pc0, off);
        const int u_c1 = __shfl_up_sync(0xFFFFFFFFu, pc1, off);
        if (lane >= off) { pt0 += u_t0; pt1 += u_t1; pc0 += u_c0; pc1 += u_c1; }
    }

    __shared__ int32_t s_wt[32];
    __shared__ int32_t s_wc[32];
    if (lane == 31) {
        s_wt[warp] = pt0;
        s_wt[warp + 16] = pt1;
        s_wc[warp] = pc0;
        s_wc[warp + 16] = pc1;
    }
    __syncthreads();

    if (warp == 0) {
        int vt = s_wt[lane];
        int vc = s_wc[lane];
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int ut = __shfl_up_sync(0xFFFFFFFFu, vt, off);
            const int uc = __shfl_up_sync(0xFFFFFFFFu, vc, off);
            if (lane >= off) { vt += ut; vc += uc; }
        }
        s_wt[lane] = vt;
        s_wc[lane] = vc;
    }
    __syncthreads();

    const int tot_t = s_wt[31];
    const int tot_c = s_wc[31];
    const bool ovf = ng_ovf || (tot_t > max_tiles);
    if (tid == 0) {
        if (overflow_flag != nullptr) overflow_flag[0] = ovf ? 1 : 0;
        total_ntiles[0] = ovf ? 0 : tot_t;
        total_ncold[0] = ovf ? 0 : tot_c;
    }
    if (ovf) return;

    const int base_t0 = (warp > 0 ? s_wt[warp - 1] : 0) + (pt0 - nt0);
    const int base_t1 = s_wt[warp + 15] + (pt1 - nt1);
    const int base_c0 = (warp > 0 ? s_wc[warp - 1] : 0) + (pc0 - nc0);
    const int base_c1 = s_wc[warp + 15] + (pc1 - nc1);

    if (nt0 > 0) {
        for (int t = 0; t < nt0; ++t) {
            const int r_start = s0 + t * kSwapAbBN;
            const int r_cnt = min(kSwapAbBN, c0 - t * kSwapAbBN);
            tile_desc[base_t0 + t] = static_cast<uint32_t>(r_cnt & 0x1F) |
                                     (static_cast<uint32_t>(r_start & 0xFFF) << 5) |
                                     (static_cast<uint32_t>(g0 & 0xFFF) << 17);
        }
    } else if (nc0 > 0) {
        cold_grp_idx[base_c0] = g0;
    }

    if (nt1 > 0) {
        for (int t = 0; t < nt1; ++t) {
            const int r_start = s1 + t * kSwapAbBN;
            const int r_cnt = min(kSwapAbBN, c1 - t * kSwapAbBN);
            tile_desc[base_t1 + t] = static_cast<uint32_t>(r_cnt & 0x1F) |
                                     (static_cast<uint32_t>(r_start & 0xFFF) << 5) |
                                     (static_cast<uint32_t>(g1 & 0xFFF) << 17);
        }
    } else if (nc1 > 0) {
        cold_grp_idx[base_c1] = g1;
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

// Accumulate 1 Marlin super-tile (16 neurons: g and g+8) for 1 K=64 step against two 36 B block_q8_1 blocks.
// Q4_K strictly matches upstream vec_dot_q4_K_q8_1_impl_vmmq: `d8 * (sc * dot - mn * sum(q_i8))`
// (NEVER uses fp16 ds.y = sum(x), which breaks FP32 cancellation).
// Preloads scales right before dp4a so scale LDGs overlap 100% with dp4a + warp reductions.
template <int WT>
__device__ __forceinline__ void rt_m1_accum_tile_q8_36(
    const typename MarlinRtTileOf<WT>::type* tp, int j64,
    uint4 w_vec, uint32_t x0_lo, uint32_t x0_hi, uint32_t x1_lo, uint32_t x1_hi,
    float d8_0, float d8_1, float sq0, float sq1, int g, int t, uint64_t ef_pol,
    float& acc0, float& acc1) {
    const int p_g = g >> 1;
    const int sub_g = g & 1;
    uint32_t s_a0 = 0u, s_a1 = 0u, s_b0 = 0u, s_b1 = 0u;
    if (t == 0) {
        if constexpr (WT == kMarlinTypeQ4K) {
            s_a0 = rt_ld_ef_u32(&tp->dm_pairs[p_g][sub_g], ef_pol);
            s_a1 = rt_ld_ef_u32(&tp->dm_pairs[4 + p_g][sub_g], ef_pol);
            s_b0 = rt_ld_ef_u32(&tp->sm_pairs[j64][p_g][sub_g], ef_pol);
            s_b1 = rt_ld_ef_u32(&tp->sm_pairs[j64][4 + p_g][sub_g], ef_pol);
        } else {
            s_a0 = rt_ld_ef_u32(&tp->d_pairs[p_g], ef_pol);
            s_a1 = rt_ld_ef_u32(&tp->d_pairs[4 + p_g], ef_pol);
            s_b0 = rt_ld_ef_u32(&tp->ls_pairs[j64][p_g], ef_pol);
            s_b1 = rt_ld_ef_u32(&tp->ls_pairs[j64][4 + p_g], ef_pol);
        }
    }

    int d0_h0, d1_h0, d0_h1, d1_h1;
    if constexpr (WT == kMarlinTypeQ4K) {
        d0_h0 = rt_dp4a_u8_s8(rt_lop3_and(w_vec.x, 0x0F0F0F0Fu), x0_lo, 0);
        d0_h0 = rt_dp4a_u8_s8(rt_lop3_and(w_vec.y, 0x0F0F0F0Fu), x0_hi, d0_h0);
        d1_h0 = rt_dp4a_u8_s8(rt_lop3_and(w_vec.z, 0x0F0F0F0Fu), x0_lo, 0);
        d1_h0 = rt_dp4a_u8_s8(rt_lop3_and(w_vec.w, 0x0F0F0F0Fu), x0_hi, d1_h0);

        d0_h1 = rt_dp4a_u8_s8(rt_lop3_and(w_vec.x, 0xF0F0F0F0u), x1_lo, 0);
        d0_h1 = rt_dp4a_u8_s8(rt_lop3_and(w_vec.y, 0xF0F0F0F0u), x1_hi, d0_h1);
        d1_h1 = rt_dp4a_u8_s8(rt_lop3_and(w_vec.z, 0xF0F0F0F0u), x1_lo, 0);
        d1_h1 = rt_dp4a_u8_s8(rt_lop3_and(w_vec.w, 0xF0F0F0F0u), x1_hi, d1_h1);
    } else {
        (void) sq0; (void) sq1;
        uint32_t q0, q1;
        rt_iq4xs_unpack_b(w_vec.x, q0, q1);
        d0_h0 = __dp4a(static_cast<int>(q0), static_cast<int>(x0_lo), 0);
        d0_h0 = __dp4a(static_cast<int>(q1), static_cast<int>(x0_hi), d0_h0);
        rt_iq4xs_unpack_b(w_vec.y, q0, q1);
        d1_h0 = __dp4a(static_cast<int>(q0), static_cast<int>(x0_lo), 0);
        d1_h0 = __dp4a(static_cast<int>(q1), static_cast<int>(x0_hi), d1_h0);
        rt_iq4xs_unpack_b(w_vec.z, q0, q1);
        d0_h1 = __dp4a(static_cast<int>(q0), static_cast<int>(x1_lo), 0);
        d0_h1 = __dp4a(static_cast<int>(q1), static_cast<int>(x1_hi), d0_h1);
        rt_iq4xs_unpack_b(w_vec.w, q0, q1);
        d1_h1 = __dp4a(static_cast<int>(q0), static_cast<int>(x1_lo), 0);
        d1_h1 = __dp4a(static_cast<int>(q1), static_cast<int>(x1_hi), d1_h1);
    }

    d0_h0 += __shfl_xor_sync(0xFFFFFFFFu, d0_h0, 1);
    d0_h0 += __shfl_xor_sync(0xFFFFFFFFu, d0_h0, 2);
    d1_h0 += __shfl_xor_sync(0xFFFFFFFFu, d1_h0, 1);
    d1_h0 += __shfl_xor_sync(0xFFFFFFFFu, d1_h0, 2);
    d0_h1 += __shfl_xor_sync(0xFFFFFFFFu, d0_h1, 1);
    d0_h1 += __shfl_xor_sync(0xFFFFFFFFu, d0_h1, 2);
    d1_h1 += __shfl_xor_sync(0xFFFFFFFFu, d1_h1, 1);
    d1_h1 += __shfl_xor_sync(0xFFFFFFFFu, d1_h1, 2);

    if (t == 0) {
        if constexpr (WT == kMarlinTypeQ4K) {
            const float d0_f = rt_half_at(s_a0), m0_f = rt_half_at(s_a0 >> 16);
            const float d1_f = rt_half_at(s_a1), m1_f = rt_half_at(s_a1 >> 16);
            const float sc00 = d0_f * static_cast<float>(s_b0 & 0xFFu);
            const float mn00 = m0_f * static_cast<float>((s_b0 >> 8) & 0xFFu);
            const float sc01 = (d0_f * 0.0625f) * static_cast<float>((s_b0 >> 16) & 0xFFu);
            const float mn01 = m0_f * static_cast<float>((s_b0 >> 24) & 0xFFu);
            const float sc10 = d1_f * static_cast<float>(s_b1 & 0xFFu);
            const float mn10 = m1_f * static_cast<float>((s_b1 >> 8) & 0xFFu);
            const float sc11 = (d1_f * 0.0625f) * static_cast<float>((s_b1 >> 16) & 0xFFu);
            const float mn11 = m1_f * static_cast<float>((s_b1 >> 24) & 0xFFu);
            acc0 = fmaf(d8_0, fmaf(sc00, static_cast<float>(d0_h0), -(mn00 * sq0)), acc0);
            acc0 = fmaf(d8_1, fmaf(sc01, static_cast<float>(d0_h1), -(mn01 * sq1)), acc0);
            acc1 = fmaf(d8_0, fmaf(sc10, static_cast<float>(d1_h0), -(mn10 * sq0)), acc1);
            acc1 = fmaf(d8_1, fmaf(sc11, static_cast<float>(d1_h1), -(mn11 * sq1)), acc1);
        } else {
            const float d0_f = rt_half_at(s_a0 >> (sub_g * 16));
            const float d1_f = rt_half_at(s_a1 >> (sub_g * 16));
            const int sh0 = sub_g * 8;
            const int sh1 = (2 + sub_g) * 8;
            acc0 = fmaf((d0_f * static_cast<float>(static_cast<int8_t>((s_b0 >> sh0) & 0xFFu))) * d8_0,
                        static_cast<float>(d0_h0), acc0);
            acc0 = fmaf((d0_f * static_cast<float>(static_cast<int8_t>((s_b0 >> sh1) & 0xFFu))) * d8_1,
                        static_cast<float>(d0_h1), acc0);
            acc1 = fmaf((d1_f * static_cast<float>(static_cast<int8_t>((s_b1 >> sh0) & 0xFFu))) * d8_0,
                        static_cast<float>(d1_h0), acc1);
            acc1 = fmaf((d1_f * static_cast<float>(static_cast<int8_t>((s_b1 >> sh1) & 0xFFu))) * d8_1,
                        static_cast<float>(d1_h1), acc1);
        }
    }
}

__device__ __forceinline__ uint64_t rt_l2_normal_policy() {
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;\n" : "=l"(pol));
    return pol;
}

#endif  // __CUDA_ARCH__ >= 800 (MarlinWarpXStage visible to host-pass kernel signatures)

template <int MAX_R>
struct alignas(16) MarlinWarpXStage {
    uint32_t x0_lo[MAX_R][4];
    uint32_t x0_hi[MAX_R][4];
    uint32_t x1_lo[MAX_R][4];
    uint32_t x1_hi[MAX_R][4];
    float    d8_0[MAX_R];
    float    d8_1[MAX_R];
    float    sq0[MAX_R];
    float    sq1[MAX_R];
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

// Parallel warp-group staging of R <= 8 tokens' Q8_1 slice into per-warp private SMEM (0 __syncthreads()).
// Group g (0..R-1) of 4 lanes t (0..3) loads token g in parallel; all 32 lanes run uniform mask 0xFFFFFFFFu shuffles.
template <int WT, int R, int MAX_R>
__device__ __forceinline__ void rt_stage_warp_x_r(
    MarlinWarpXStage<MAX_R>& sx,
    const MarlinDecQ81Block* __restrict__ my_x_row,
    int s, int g, int t) {
    __syncwarp();
    uint32_t x0_lo = 0u, x0_hi = 0u, x1_lo = 0u, x1_hi = 0u;
    if (g < R) {
        const MarlinDecQ81Block* const xb0 = my_x_row + 2 * s;
        const MarlinDecQ81Block* const xb1 = xb0 + 1;
        x0_lo = *reinterpret_cast<const uint32_t*>(xb0->qs + 4 * t);
        x0_hi = *reinterpret_cast<const uint32_t*>(xb0->qs + 16 + 4 * t);
        x1_lo = *reinterpret_cast<const uint32_t*>(xb1->qs + 4 * t);
        x1_hi = *reinterpret_cast<const uint32_t*>(xb1->qs + 16 + 4 * t);
        sx.x0_lo[g][t] = x0_lo;
        sx.x0_hi[g][t] = x0_hi;
        sx.x1_lo[g][t] = x1_lo;
        sx.x1_hi[g][t] = x1_hi;
        if (t == 0) {
            sx.d8_0[g] = __low2float(xb0->ds);
            sx.d8_1[g] = __low2float(xb1->ds);
        }
    }
    if constexpr (WT == kMarlinTypeQ4K) {
        int q0 = __dp4a(0x01010101, static_cast<int>(x0_lo), __dp4a(0x01010101, static_cast<int>(x0_hi), 0));
        int q1 = __dp4a(0x01010101, static_cast<int>(x1_lo), __dp4a(0x01010101, static_cast<int>(x1_hi), 0));
        q0 += __shfl_xor_sync(0xFFFFFFFFu, q0, 1);
        q0 += __shfl_xor_sync(0xFFFFFFFFu, q0, 2);
        q1 += __shfl_xor_sync(0xFFFFFFFFu, q1, 1);
        q1 += __shfl_xor_sync(0xFFFFFFFFu, q1, 2);
        if (g < R && t == 0) {
            sx.sq0[g] = static_cast<float>(q0);
            sx.sq1[g] = static_cast<float>(q1);
        }
    }
    __syncwarp();
}

// Weight-Once multi-row (R in {2, 4, 8}) accumulator for 1 Marlin super-tile (16 neurons: g and g+8).
// Loads weight uint4 & scales ONCE, unpacks IQ4_XS LUT / Q4_K masks ONCE, and executes exact 0-ULP
// bit-identical fmaf order per token vs rt_m1_accum_tile_q8_36.
template <int WT, int R, int MAX_R>
__device__ __forceinline__ void rt_m1_accum_tile_q8_36_multi(
    const typename MarlinRtTileOf<WT>::type* tp, int j64,
    uint4 w_vec, const MarlinWarpXStage<MAX_R>& sx,
    int g, int t, uint64_t ef_pol,
    float (&acc0)[R], float (&acc1)[R]) {
    const int p_g = g >> 1;
    const int sub_g = g & 1;
    uint32_t s_a0 = 0u, s_a1 = 0u, s_b0 = 0u, s_b1 = 0u;
    if (t == 0) {
        if constexpr (WT == kMarlinTypeQ4K) {
            s_a0 = rt_ld_ef_u32(&tp->dm_pairs[p_g][sub_g], ef_pol);
            s_a1 = rt_ld_ef_u32(&tp->dm_pairs[4 + p_g][sub_g], ef_pol);
            s_b0 = rt_ld_ef_u32(&tp->sm_pairs[j64][p_g][sub_g], ef_pol);
            s_b1 = rt_ld_ef_u32(&tp->sm_pairs[j64][4 + p_g][sub_g], ef_pol);
        } else {
            s_a0 = rt_ld_ef_u32(&tp->d_pairs[p_g], ef_pol);
            s_a1 = rt_ld_ef_u32(&tp->d_pairs[4 + p_g], ef_pol);
            s_b0 = rt_ld_ef_u32(&tp->ls_pairs[j64][p_g], ef_pol);
            s_b1 = rt_ld_ef_u32(&tp->ls_pairs[j64][4 + p_g], ef_pol);
        }
    }

    float sc00 = 0.0f, sc01 = 0.0f, sc10 = 0.0f, sc11 = 0.0f;
    float mn00 = 0.0f, mn01 = 0.0f, mn10 = 0.0f, mn11 = 0.0f;
    if (t == 0) {
        if constexpr (WT == kMarlinTypeQ4K) {
            const float d0_f = rt_half_at(s_a0), m0_f = rt_half_at(s_a0 >> 16);
            const float d1_f = rt_half_at(s_a1), m1_f = rt_half_at(s_a1 >> 16);
            sc00 = d0_f * static_cast<float>(s_b0 & 0xFFu);
            mn00 = m0_f * static_cast<float>((s_b0 >> 8) & 0xFFu);
            sc01 = (d0_f * 0.0625f) * static_cast<float>((s_b0 >> 16) & 0xFFu);
            mn01 = m0_f * static_cast<float>((s_b0 >> 24) & 0xFFu);
            sc10 = d1_f * static_cast<float>(s_b1 & 0xFFu);
            mn10 = m1_f * static_cast<float>((s_b1 >> 8) & 0xFFu);
            sc11 = (d1_f * 0.0625f) * static_cast<float>((s_b1 >> 16) & 0xFFu);
            mn11 = m1_f * static_cast<float>((s_b1 >> 24) & 0xFFu);
        } else {
            const float d0_f = rt_half_at(s_a0 >> (sub_g * 16));
            const float d1_f = rt_half_at(s_a1 >> (sub_g * 16));
            const int sh0 = sub_g * 8;
            const int sh1 = (2 + sub_g) * 8;
            sc00 = d0_f * static_cast<float>(static_cast<int8_t>((s_b0 >> sh0) & 0xFFu));
            sc01 = d0_f * static_cast<float>(static_cast<int8_t>((s_b0 >> sh1) & 0xFFu));
            sc10 = d1_f * static_cast<float>(static_cast<int8_t>((s_b1 >> sh0) & 0xFFu));
            sc11 = d1_f * static_cast<float>(static_cast<int8_t>((s_b1 >> sh1) & 0xFFu));
        }
    }

    if constexpr (WT == kMarlinTypeQ4K) {
        const uint32_t wx0 = rt_lop3_and(w_vec.x, 0x0F0F0F0Fu);
        const uint32_t wy0 = rt_lop3_and(w_vec.y, 0x0F0F0F0Fu);
        const uint32_t wz0 = rt_lop3_and(w_vec.z, 0x0F0F0F0Fu);
        const uint32_t ww0 = rt_lop3_and(w_vec.w, 0x0F0F0F0Fu);
#pragma unroll
        for (int ri = 0; ri < R; ++ri) {
            const uint32_t x0_lo = sx.x0_lo[ri][t];
            const uint32_t x0_hi = sx.x0_hi[ri][t];
            int d0 = rt_dp4a_u8_s8(wx0, x0_lo, 0);
            d0 = rt_dp4a_u8_s8(wy0, x0_hi, d0);
            int d1 = rt_dp4a_u8_s8(wz0, x0_lo, 0);
            d1 = rt_dp4a_u8_s8(ww0, x0_hi, d1);
            d0 += __shfl_xor_sync(0xFFFFFFFFu, d0, 1);
            d0 += __shfl_xor_sync(0xFFFFFFFFu, d0, 2);
            d1 += __shfl_xor_sync(0xFFFFFFFFu, d1, 1);
            d1 += __shfl_xor_sync(0xFFFFFFFFu, d1, 2);
            if (t == 0) {
                const float d8 = sx.d8_0[ri];
                const float sq = sx.sq0[ri];
                acc0[ri] = fmaf(d8, fmaf(sc00, static_cast<float>(d0), -(mn00 * sq)), acc0[ri]);
                acc1[ri] = fmaf(d8, fmaf(sc10, static_cast<float>(d1), -(mn10 * sq)), acc1[ri]);
            }
        }
        const uint32_t wx1 = rt_lop3_and(w_vec.x, 0xF0F0F0F0u);
        const uint32_t wy1 = rt_lop3_and(w_vec.y, 0xF0F0F0F0u);
        const uint32_t wz1 = rt_lop3_and(w_vec.z, 0xF0F0F0F0u);
        const uint32_t ww1 = rt_lop3_and(w_vec.w, 0xF0F0F0F0u);
#pragma unroll
        for (int ri = 0; ri < R; ++ri) {
            const uint32_t x1_lo = sx.x1_lo[ri][t];
            const uint32_t x1_hi = sx.x1_hi[ri][t];
            int d0 = rt_dp4a_u8_s8(wx1, x1_lo, 0);
            d0 = rt_dp4a_u8_s8(wy1, x1_hi, d0);
            int d1 = rt_dp4a_u8_s8(wz1, x1_lo, 0);
            d1 = rt_dp4a_u8_s8(ww1, x1_hi, d1);
            d0 += __shfl_xor_sync(0xFFFFFFFFu, d0, 1);
            d0 += __shfl_xor_sync(0xFFFFFFFFu, d0, 2);
            d1 += __shfl_xor_sync(0xFFFFFFFFu, d1, 1);
            d1 += __shfl_xor_sync(0xFFFFFFFFu, d1, 2);
            if (t == 0) {
                const float d8 = sx.d8_1[ri];
                const float sq = sx.sq1[ri];
                acc0[ri] = fmaf(d8, fmaf(sc01, static_cast<float>(d0), -(mn01 * sq)), acc0[ri]);
                acc1[ri] = fmaf(d8, fmaf(sc11, static_cast<float>(d1), -(mn11 * sq)), acc1[ri]);
            }
        }
    } else {
        (void) mn00; (void) mn01; (void) mn10; (void) mn11;
        uint32_t q0, q1;
        rt_iq4xs_unpack_b(w_vec.x, q0, q1);
#pragma unroll
        for (int ri = 0; ri < R; ++ri) {
            int d = __dp4a(static_cast<int>(q0), static_cast<int>(sx.x0_lo[ri][t]), 0);
            d = __dp4a(static_cast<int>(q1), static_cast<int>(sx.x0_hi[ri][t]), d);
            d += __shfl_xor_sync(0xFFFFFFFFu, d, 1);
            d += __shfl_xor_sync(0xFFFFFFFFu, d, 2);
            if (t == 0) acc0[ri] = fmaf(sc00 * sx.d8_0[ri], static_cast<float>(d), acc0[ri]);
        }
        rt_iq4xs_unpack_b(w_vec.y, q0, q1);
#pragma unroll
        for (int ri = 0; ri < R; ++ri) {
            int d = __dp4a(static_cast<int>(q0), static_cast<int>(sx.x0_lo[ri][t]), 0);
            d = __dp4a(static_cast<int>(q1), static_cast<int>(sx.x0_hi[ri][t]), d);
            d += __shfl_xor_sync(0xFFFFFFFFu, d, 1);
            d += __shfl_xor_sync(0xFFFFFFFFu, d, 2);
            if (t == 0) acc1[ri] = fmaf(sc10 * sx.d8_0[ri], static_cast<float>(d), acc1[ri]);
        }
        rt_iq4xs_unpack_b(w_vec.z, q0, q1);
#pragma unroll
        for (int ri = 0; ri < R; ++ri) {
            int d = __dp4a(static_cast<int>(q0), static_cast<int>(sx.x1_lo[ri][t]), 0);
            d = __dp4a(static_cast<int>(q1), static_cast<int>(sx.x1_hi[ri][t]), d);
            d += __shfl_xor_sync(0xFFFFFFFFu, d, 1);
            d += __shfl_xor_sync(0xFFFFFFFFu, d, 2);
            if (t == 0) acc0[ri] = fmaf(sc01 * sx.d8_1[ri], static_cast<float>(d), acc0[ri]);
        }
        rt_iq4xs_unpack_b(w_vec.w, q0, q1);
#pragma unroll
        for (int ri = 0; ri < R; ++ri) {
            int d = __dp4a(static_cast<int>(q0), static_cast<int>(sx.x1_lo[ri][t]), 0);
            d = __dp4a(static_cast<int>(q1), static_cast<int>(sx.x1_hi[ri][t]), d);
            d += __shfl_xor_sync(0xFFFFFFFFu, d, 1);
            d += __shfl_xor_sync(0xFFFFFFFFu, d, 2);
            if (t == 0) acc1[ri] = fmaf(sc11 * sx.d8_1[ri], static_cast<float>(d), acc1[ri]);
        }
    }
}

#endif  // __CUDA_ARCH__ >= 800

// Weight-Once (R=1,2,4) Fused GU + SwiGLU -> 36 B block_q8_1 `hq[]` (N=32 Gate + N=32 Up per CTA, 0 K-loop barriers).
template <int WT, int KWARPS>
__device__ __forceinline__ void marlin_moe_dec_gu_wonce_body(
    const unsigned long long* __restrict__ grp_ptr,
    const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ ent_tok,
    const int32_t* __restrict__ count_ptr,
    const int32_t* __restrict__ cold_grp_idx,
    int cap_groups,
    const MarlinDecQ81Block* __restrict__ X,
    size_t marlin_up_off,
    int n_embd, int n_ff,
    MarlinDecQ81Block* __restrict__ hq,
    MarlinWarpXStage<4> (&s_x)[KWARPS],
    float (&s_red_g)[4][KWARPS][32],
    float (&s_red_u)[4][KWARPS][32]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using TileT = typename MarlinRtTileOf<WT>::type;

    int nitems = count_ptr[0];
    if (nitems < 0) nitems = 0;
    if (nitems > cap_groups) nitems = cap_groups;
    if (static_cast<int>(blockIdx.y) >= nitems) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int m_tile = static_cast<int>(blockIdx.x);
    const int nt0 = m_tile * 2;
    const int ns = n_embd >> 6;
    const int k_tiles = n_embd >> 8;
    const int nb_x = n_embd >> 5;
    const int m_tiles = n_ff >> 5;
    const uint64_t ef_base = rt_l2_ef_policy();
    const uint64_t norm_pol = rt_l2_normal_policy();

    for (int ci = static_cast<int>(blockIdx.y); ci < nitems; ci += static_cast<int>(gridDim.y)) {
        const int grp = (cold_grp_idx != nullptr) ? cold_grp_idx[ci] : ci;
        const int r_start = grp_start[grp];
        const int r_end = grp_start[grp + 1];
        if (r_start >= r_end) continue;
        const uint8_t* const blob = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(grp_ptr[grp]));
        const TileT* const tg0 = reinterpret_cast<const TileT*>(blob) + static_cast<size_t>(nt0) * k_tiles;
        const TileT* const tu0 = reinterpret_cast<const TileT*>(blob + marlin_up_off) + static_cast<size_t>(nt0) * k_tiles;
        const TileT* const tg1 = tg0 + k_tiles;
        const TileT* const tu1 = tu0 + k_tiles;
        const uint64_t ef_pol = ((r_end - r_start) > 4) ? norm_pol : ef_base;

        for (int r0 = r_start; r0 < r_end; r0 += 4) {
            const int rc = min(4, r_end - r0);
            if (rc == 1) {
                const int tok = ent_tok[r0];
                const MarlinDecQ81Block* const x_row = X + static_cast<size_t>(tok) * static_cast<size_t>(nb_x);
                float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
                float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
#pragma unroll 1
                for (int s = warp; s < ns; s += KWARPS) {
                    const int sb = s >> 2;
                    const int j64 = s & 3;
                    const MarlinDecQ81Block* const xb0 = x_row + 2 * s;
                    const MarlinDecQ81Block* const xb1 = xb0 + 1;
                    const uint32_t x0_lo = *reinterpret_cast<const uint32_t*>(xb0->qs + 4 * t);
                    const uint32_t x0_hi = *reinterpret_cast<const uint32_t*>(xb0->qs + 16 + 4 * t);
                    const uint32_t x1_lo = *reinterpret_cast<const uint32_t*>(xb1->qs + 4 * t);
                    const uint32_t x1_hi = *reinterpret_cast<const uint32_t*>(xb1->qs + 16 + 4 * t);
                    const float d8_0 = __low2float(xb0->ds);
                    const float d8_1 = __low2float(xb1->ds);
                    float sq0 = 0.0f, sq1 = 0.0f;
                    if constexpr (WT == kMarlinTypeQ4K) {
                        int q0 = __dp4a(0x01010101, static_cast<int>(x0_lo), __dp4a(0x01010101, static_cast<int>(x0_hi), 0));
                        int q1 = __dp4a(0x01010101, static_cast<int>(x1_lo), __dp4a(0x01010101, static_cast<int>(x1_hi), 0));
                        q0 += __shfl_xor_sync(0xFFFFFFFFu, q0, 1);
                        q0 += __shfl_xor_sync(0xFFFFFFFFu, q0, 2);
                        q1 += __shfl_xor_sync(0xFFFFFFFFu, q1, 1);
                        q1 += __shfl_xor_sync(0xFFFFFFFFu, q1, 2);
                        sq0 = static_cast<float>(q0);
                        sq1 = static_cast<float>(q1);
                    }
                    const uint4 wg0 = rt_ld_ef_u128(tg0[sb].qs[j64][lane], ef_pol);
                    const uint4 wu0 = rt_ld_ef_u128(tu0[sb].qs[j64][lane], ef_pol);
                    rt_m1_accum_tile_q8_36<WT>(tg0 + sb, j64, wg0, x0_lo, x0_hi, x1_lo, x1_hi, d8_0, d8_1, sq0, sq1, g, t, ef_pol, g0, g1);
                    rt_m1_accum_tile_q8_36<WT>(tu0 + sb, j64, wu0, x0_lo, x0_hi, x1_lo, x1_hi, d8_0, d8_1, sq0, sq1, g, t, ef_pol, u0, u1);
                    const uint4 wg1 = rt_ld_ef_u128(tg1[sb].qs[j64][lane], ef_pol);
                    const uint4 wu1 = rt_ld_ef_u128(tu1[sb].qs[j64][lane], ef_pol);
                    rt_m1_accum_tile_q8_36<WT>(tg1 + sb, j64, wg1, x0_lo, x0_hi, x1_lo, x1_hi, d8_0, d8_1, sq0, sq1, g, t, ef_pol, g2, g3);
                    rt_m1_accum_tile_q8_36<WT>(tu1 + sb, j64, wu1, x0_lo, x0_hi, x1_lo, x1_hi, d8_0, d8_1, sq0, sq1, g, t, ef_pol, u2, u3);
                }
                if (t == 0) {
                    s_red_g[0][warp][g]      = g0;
                    s_red_g[0][warp][g + 8]  = g1;
                    s_red_g[0][warp][g + 16] = g2;
                    s_red_g[0][warp][g + 24] = g3;
                    s_red_u[0][warp][g]      = u0;
                    s_red_u[0][warp][g + 8]  = u1;
                    s_red_u[0][warp][g + 16] = u2;
                    s_red_u[0][warp][g + 24] = u3;
                }
                __syncthreads();
                if (tid < 32) {
                    float gg, uu;
                    if constexpr (KWARPS == 4) {
                        gg = (s_red_g[0][0][tid] + s_red_g[0][1][tid]) + (s_red_g[0][2][tid] + s_red_g[0][3][tid]);
                        uu = (s_red_u[0][0][tid] + s_red_u[0][1][tid]) + (s_red_u[0][2][tid] + s_red_u[0][3][tid]);
                    } else {
                        gg = ((s_red_g[0][0][tid] + s_red_g[0][1][tid]) + (s_red_g[0][2][tid] + s_red_g[0][3][tid])) +
                             ((s_red_g[0][4][tid] + s_red_g[0][5][tid]) + (s_red_g[0][6][tid] + s_red_g[0][7][tid]));
                        uu = ((s_red_u[0][0][tid] + s_red_u[0][1][tid]) + (s_red_u[0][2][tid] + s_red_u[0][3][tid])) +
                             ((s_red_u[0][4][tid] + s_red_u[0][5][tid]) + (s_red_u[0][6][tid] + s_red_u[0][7][tid]));
                    }
                    const float hv = rt_silu_mul(gg, uu);
                    const long long q_idx = (static_cast<long long>(r0) * static_cast<long long>(m_tiles) +
                                             static_cast<long long>(m_tile)) * 32LL + static_cast<long long>(tid);
                    rt_store_q8_1_36(hv, hq, q_idx);
                }
                __syncthreads();
            } else if (rc == 2) {
                const MarlinDecQ81Block* const my_x =
                    (g < 2) ? (X + static_cast<size_t>(ent_tok[r0 + g]) * static_cast<size_t>(nb_x)) : nullptr;
                float g0[2] = {0.0f, 0.0f}, g1[2] = {0.0f, 0.0f}, g2[2] = {0.0f, 0.0f}, g3[2] = {0.0f, 0.0f};
                float u0[2] = {0.0f, 0.0f}, u1[2] = {0.0f, 0.0f}, u2[2] = {0.0f, 0.0f}, u3[2] = {0.0f, 0.0f};
#pragma unroll 1
                for (int s = warp; s < ns; s += KWARPS) {
                    const int sb = s >> 2;
                    const int j64 = s & 3;
                    rt_stage_warp_x_r<WT, 2, 4>(s_x[warp], my_x, s, g, t);
                    rt_m1_accum_tile_q8_36_multi<WT, 2, 4>(tg0 + sb, j64, rt_ld_ef_u128(tg0[sb].qs[j64][lane], ef_pol), s_x[warp], g, t, ef_pol, g0, g1);
                    rt_m1_accum_tile_q8_36_multi<WT, 2, 4>(tu0 + sb, j64, rt_ld_ef_u128(tu0[sb].qs[j64][lane], ef_pol), s_x[warp], g, t, ef_pol, u0, u1);
                    rt_m1_accum_tile_q8_36_multi<WT, 2, 4>(tg1 + sb, j64, rt_ld_ef_u128(tg1[sb].qs[j64][lane], ef_pol), s_x[warp], g, t, ef_pol, g2, g3);
                    rt_m1_accum_tile_q8_36_multi<WT, 2, 4>(tu1 + sb, j64, rt_ld_ef_u128(tu1[sb].qs[j64][lane], ef_pol), s_x[warp], g, t, ef_pol, u2, u3);
                }
                if (t == 0) {
#pragma unroll
                    for (int ri = 0; ri < 2; ++ri) {
                        s_red_g[ri][warp][g]      = g0[ri];
                        s_red_g[ri][warp][g + 8]  = g1[ri];
                        s_red_g[ri][warp][g + 16] = g2[ri];
                        s_red_g[ri][warp][g + 24] = g3[ri];
                        s_red_u[ri][warp][g]      = u0[ri];
                        s_red_u[ri][warp][g + 8]  = u1[ri];
                        s_red_u[ri][warp][g + 16] = u2[ri];
                        s_red_u[ri][warp][g + 24] = u3[ri];
                    }
                }
                __syncthreads();
                if (warp < 2) {
                    const int ri = warp;
                    float gg, uu;
                    if constexpr (KWARPS == 4) {
                        gg = (s_red_g[ri][0][lane] + s_red_g[ri][1][lane]) + (s_red_g[ri][2][lane] + s_red_g[ri][3][lane]);
                        uu = (s_red_u[ri][0][lane] + s_red_u[ri][1][lane]) + (s_red_u[ri][2][lane] + s_red_u[ri][3][lane]);
                    } else {
                        gg = ((s_red_g[ri][0][lane] + s_red_g[ri][1][lane]) + (s_red_g[ri][2][lane] + s_red_g[ri][3][lane])) +
                             ((s_red_g[ri][4][lane] + s_red_g[ri][5][lane]) + (s_red_g[ri][6][lane] + s_red_g[ri][7][lane]));
                        uu = ((s_red_u[ri][0][lane] + s_red_u[ri][1][lane]) + (s_red_u[ri][2][lane] + s_red_u[ri][3][lane])) +
                             ((s_red_u[ri][4][lane] + s_red_u[ri][5][lane]) + (s_red_u[ri][6][lane] + s_red_u[ri][7][lane]));
                    }
                    const float hv = rt_silu_mul(gg, uu);
                    const long long q_idx = (static_cast<long long>(r0 + ri) * static_cast<long long>(m_tiles) +
                                             static_cast<long long>(m_tile)) * 32LL + static_cast<long long>(lane);
                    rt_store_q8_1_36(hv, hq, q_idx);
                }
                __syncthreads();
            } else {
                // rc == 3 or rc == 4: Weight-Once R=4 (4x fewer DRAM weight reads, masked epilogue write for rc==3).
                const MarlinDecQ81Block* const my_x =
                    (g < 4) ? (X + static_cast<size_t>(ent_tok[r0 + (g < rc ? g : (rc - 1))]) * static_cast<size_t>(nb_x)) : nullptr;
                float g0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, g1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float g2[4] = {0.0f, 0.0f, 0.0f, 0.0f}, g3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float u0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, u1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float u2[4] = {0.0f, 0.0f, 0.0f, 0.0f}, u3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
                for (int s = warp; s < ns; s += KWARPS) {
                    const int sb = s >> 2;
                    const int j64 = s & 3;
                    rt_stage_warp_x_r<WT, 4, 4>(s_x[warp], my_x, s, g, t);
                    rt_m1_accum_tile_q8_36_multi<WT, 4, 4>(tg0 + sb, j64, rt_ld_ef_u128(tg0[sb].qs[j64][lane], ef_pol), s_x[warp], g, t, ef_pol, g0, g1);
                    rt_m1_accum_tile_q8_36_multi<WT, 4, 4>(tu0 + sb, j64, rt_ld_ef_u128(tu0[sb].qs[j64][lane], ef_pol), s_x[warp], g, t, ef_pol, u0, u1);
                    rt_m1_accum_tile_q8_36_multi<WT, 4, 4>(tg1 + sb, j64, rt_ld_ef_u128(tg1[sb].qs[j64][lane], ef_pol), s_x[warp], g, t, ef_pol, g2, g3);
                    rt_m1_accum_tile_q8_36_multi<WT, 4, 4>(tu1 + sb, j64, rt_ld_ef_u128(tu1[sb].qs[j64][lane], ef_pol), s_x[warp], g, t, ef_pol, u2, u3);
                }
                if (t == 0) {
#pragma unroll
                    for (int ri = 0; ri < 4; ++ri) {
                        s_red_g[ri][warp][g]      = g0[ri];
                        s_red_g[ri][warp][g + 8]  = g1[ri];
                        s_red_g[ri][warp][g + 16] = g2[ri];
                        s_red_g[ri][warp][g + 24] = g3[ri];
                        s_red_u[ri][warp][g]      = u0[ri];
                        s_red_u[ri][warp][g + 8]  = u1[ri];
                        s_red_u[ri][warp][g + 16] = u2[ri];
                        s_red_u[ri][warp][g + 24] = u3[ri];
                    }
                }
                __syncthreads();
                if (warp < rc) {
                    const int ri = warp;
                    float gg, uu;
                    if constexpr (KWARPS == 4) {
                        gg = (s_red_g[ri][0][lane] + s_red_g[ri][1][lane]) + (s_red_g[ri][2][lane] + s_red_g[ri][3][lane]);
                        uu = (s_red_u[ri][0][lane] + s_red_u[ri][1][lane]) + (s_red_u[ri][2][lane] + s_red_u[ri][3][lane]);
                    } else {
                        gg = ((s_red_g[ri][0][lane] + s_red_g[ri][1][lane]) + (s_red_g[ri][2][lane] + s_red_g[ri][3][lane])) +
                             ((s_red_g[ri][4][lane] + s_red_g[ri][5][lane]) + (s_red_g[ri][6][lane] + s_red_g[ri][7][lane]));
                        uu = ((s_red_u[ri][0][lane] + s_red_u[ri][1][lane]) + (s_red_u[ri][2][lane] + s_red_u[ri][3][lane])) +
                             ((s_red_u[ri][4][lane] + s_red_u[ri][5][lane]) + (s_red_u[ri][6][lane] + s_red_u[ri][7][lane]));
                    }
                    const float hv = rt_silu_mul(gg, uu);
                    const long long q_idx = (static_cast<long long>(r0 + ri) * static_cast<long long>(m_tiles) +
                                             static_cast<long long>(m_tile)) * 32LL + static_cast<long long>(lane);
                    rt_store_q8_1_36(hv, hq, q_idx);
                }
                __syncthreads();
            }
        }
    }
#else
    (void) grp_ptr; (void) grp_start; (void) ent_tok; (void) count_ptr; (void) cold_grp_idx;
    (void) cap_groups; (void) X; (void) marlin_up_off; (void) n_embd; (void) n_ff; (void) hq;
    (void) s_x; (void) s_red_g; (void) s_red_u;
#endif
}

// Weight-Once (R=1,2,4) Fused GU + SwiGLU -> 36 B block_q8_1 `hq[]` (N=32 Gate + N=32 Up per CTA, 128 threads).
template <int WT>
__global__ void __launch_bounds__(128, 6)
marlin_moe_dec_m1_gu_swiglu_kernel(const unsigned long long* __restrict__ grp_ptr,
                                   const int32_t* __restrict__ grp_start,
                                   const int32_t* __restrict__ ent_tok,
                                   const int32_t* __restrict__ count_ptr,
                                   const int32_t* __restrict__ cold_grp_idx,
                                   int cap_groups,
                                   const MarlinDecQ81Block* __restrict__ X,
                                   size_t marlin_up_off,
                                   int n_embd, int n_ff,
                                   MarlinDecQ81Block* __restrict__ hq) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(WT == kMarlinTypeQ4K || WT == kMarlinTypeIQ4XS, "M=1 Marlin GU supports Q4_K & IQ4_XS");
    __shared__ MarlinWarpXStage<4> s_x[4];
    __shared__ float s_red_g[4][4][32];
    __shared__ float s_red_u[4][4][32];
    marlin_moe_dec_gu_wonce_body<WT, 4>(
        grp_ptr, grp_start, ent_tok, count_ptr, cold_grp_idx, cap_groups,
        X, marlin_up_off, n_embd, n_ff, hq, s_x, s_red_g, s_red_u);
#else
    (void) grp_ptr; (void) grp_start; (void) ent_tok; (void) count_ptr; (void) cold_grp_idx;
    (void) cap_groups; (void) X; (void) marlin_up_off; (void) n_embd; (void) n_ff; (void) hq;
#endif
}

// 8-warp (256-thread, 2x K-parallelism) Weight-Once (R=1,2,4) Fused GU + SwiGLU (STRATA_MARLIN_M1_SPLITK2=1).
template <int WT>
__global__ void __launch_bounds__(256, 3)
marlin_moe_dec_m1_gu_splitk2_kernel(const unsigned long long* __restrict__ grp_ptr,
                                    const int32_t* __restrict__ grp_start,
                                    const int32_t* __restrict__ ent_tok,
                                    const int32_t* __restrict__ count_ptr,
                                    const int32_t* __restrict__ cold_grp_idx,
                                    int cap_groups,
                                    const MarlinDecQ81Block* __restrict__ X,
                                    size_t marlin_up_off,
                                    int n_embd, int n_ff,
                                    MarlinDecQ81Block* __restrict__ hq) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(WT == kMarlinTypeQ4K || WT == kMarlinTypeIQ4XS, "M=1 split-K Marlin GU supports Q4_K & IQ4_XS");
    __shared__ MarlinWarpXStage<4> s_x[8];
    __shared__ float s_red_g[4][8][32];
    __shared__ float s_red_u[4][8][32];
    marlin_moe_dec_gu_wonce_body<WT, 8>(
        grp_ptr, grp_start, ent_tok, count_ptr, cold_grp_idx, cap_groups,
        X, marlin_up_off, n_embd, n_ff, hq, s_x, s_red_g, s_red_u);
#else
    (void) grp_ptr; (void) grp_start; (void) ent_tok; (void) count_ptr; (void) cold_grp_idx;
    (void) cap_groups; (void) X; (void) marlin_up_off; (void) n_embd; (void) n_ff; (void) hq;
#endif
}

// Weight-Once (R=1,2,4,8) Down GEMV on 36 B block_q8_1 `hq[]` -> coalesced float4 scatter to `out[]`.
// Covers ALL cnt=1..8 in a single DRAM pass over weights with 0 K-loop __syncthreads() and 0-ULP parity.
template <int WT>
__global__ void __launch_bounds__(128, 8)
marlin_moe_dec_m1_down_kernel(const unsigned long long* __restrict__ grp_ptr,
                              const int32_t* __restrict__ grp_start,
                              const int32_t* __restrict__ ent_dst,
                              const int32_t* __restrict__ count_ptr,
                              const int32_t* __restrict__ cold_grp_idx,
                              int cap_groups,
                              const MarlinDecQ81Block* __restrict__ hq,
                              size_t marlin_down_off,
                              int n_embd, int n_ff,
                              float* __restrict__ out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(WT == kMarlinTypeQ4K || WT == kMarlinTypeIQ4XS, "M=1 Marlin Down supports Q4_K & IQ4_XS");
    using TileT = typename MarlinRtTileOf<WT>::type;

    int nitems = count_ptr[0];
    if (nitems < 0) nitems = 0;
    if (nitems > cap_groups) nitems = cap_groups;
    if (static_cast<int>(blockIdx.y) >= nitems) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int nt = static_cast<int>(blockIdx.x);
    const int ns = n_ff >> 6;
    const int k_tiles = n_ff >> 8;
    const int nb_h = n_ff >> 5;
    const uint64_t ef_base = rt_l2_ef_policy();
    const uint64_t norm_pol = rt_l2_normal_policy();

    __shared__ MarlinWarpXStage<8> s_x[4];
    __shared__ alignas(16) float s_red[8][4][16];

    for (int ci = static_cast<int>(blockIdx.y); ci < nitems; ci += static_cast<int>(gridDim.y)) {
        const int grp = (cold_grp_idx != nullptr) ? cold_grp_idx[ci] : ci;
        const int r_start = grp_start[grp];
        const int r_end = grp_start[grp + 1];
        if (r_start >= r_end) continue;
        const uint8_t* const blob = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(grp_ptr[grp]));
        const TileT* const td = reinterpret_cast<const TileT*>(blob + marlin_down_off) + static_cast<size_t>(nt) * k_tiles;
        const uint64_t ef_pol = ((r_end - r_start) > 8) ? norm_pol : ef_base;

        for (int r0 = r_start; r0 < r_end; r0 += 8) {
            const int rc = min(8, r_end - r0);
            if (rc == 1) {
                const MarlinDecQ81Block* const h_row = hq + static_cast<size_t>(r0) * static_cast<size_t>(nb_h);
                float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll 1
                for (int s = warp; s < ns; s += 4) {
                    const int sb = s >> 2;
                    const int j64 = s & 3;
                    const uint4 wd = rt_ld_ef_u128(td[sb].qs[j64][lane], ef_pol);
                    const MarlinDecQ81Block* const hb0 = h_row + 2 * s;
                    const MarlinDecQ81Block* const hb1 = hb0 + 1;
                    const uint32_t x0_lo = *reinterpret_cast<const uint32_t*>(hb0->qs + 4 * t);
                    const uint32_t x0_hi = *reinterpret_cast<const uint32_t*>(hb0->qs + 16 + 4 * t);
                    const uint32_t x1_lo = *reinterpret_cast<const uint32_t*>(hb1->qs + 4 * t);
                    const uint32_t x1_hi = *reinterpret_cast<const uint32_t*>(hb1->qs + 16 + 4 * t);
                    const float d8_0 = __low2float(hb0->ds);
                    const float d8_1 = __low2float(hb1->ds);
                    float sq0 = 0.0f, sq1 = 0.0f;
                    if constexpr (WT == kMarlinTypeQ4K) {
                        int q0 = __dp4a(0x01010101, static_cast<int>(x0_lo), __dp4a(0x01010101, static_cast<int>(x0_hi), 0));
                        int q1 = __dp4a(0x01010101, static_cast<int>(x1_lo), __dp4a(0x01010101, static_cast<int>(x1_hi), 0));
                        q0 += __shfl_xor_sync(0xFFFFFFFFu, q0, 1);
                        q0 += __shfl_xor_sync(0xFFFFFFFFu, q0, 2);
                        q1 += __shfl_xor_sync(0xFFFFFFFFu, q1, 1);
                        q1 += __shfl_xor_sync(0xFFFFFFFFu, q1, 2);
                        sq0 = static_cast<float>(q0);
                        sq1 = static_cast<float>(q1);
                    }
                    rt_m1_accum_tile_q8_36<WT>(td + sb, j64, wd, x0_lo, x0_hi, x1_lo, x1_hi, d8_0, d8_1, sq0, sq1, g, t, ef_pol, acc0, acc1);
                }
                if (t == 0) {
                    s_red[0][warp][g]     = acc0;
                    s_red[0][warp][g + 8] = acc1;
                }
                __syncthreads();
                if (tid < 16) {
                    s_red[0][0][tid] = (s_red[0][0][tid] + s_red[0][1][tid]) + (s_red[0][2][tid] + s_red[0][3][tid]);
                }
                __syncthreads();
                if (tid < 4) {
                    const int dst_row = ent_dst[r0];
                    if (dst_row >= 0) {
                        const int c = tid * 4;
                        *reinterpret_cast<float4*>(out + static_cast<size_t>(dst_row) * static_cast<size_t>(n_embd) +
                                                   nt * 16 + c) = *reinterpret_cast<const float4*>(&s_red[0][0][c]);
                    }
                }
                __syncthreads();
            } else if (rc == 2) {
                const MarlinDecQ81Block* const my_h =
                    (g < 2) ? (hq + static_cast<size_t>(r0 + g) * static_cast<size_t>(nb_h)) : nullptr;
                float acc0[2] = {0.0f, 0.0f}, acc1[2] = {0.0f, 0.0f};
#pragma unroll 1
                for (int s = warp; s < ns; s += 4) {
                    const int sb = s >> 2;
                    const int j64 = s & 3;
                    rt_stage_warp_x_r<WT, 2, 8>(s_x[warp], my_h, s, g, t);
                    rt_m1_accum_tile_q8_36_multi<WT, 2, 8>(td + sb, j64, rt_ld_ef_u128(td[sb].qs[j64][lane], ef_pol), s_x[warp], g, t, ef_pol, acc0, acc1);
                }
                if (t == 0) {
#pragma unroll
                    for (int ri = 0; ri < 2; ++ri) {
                        s_red[ri][warp][g]     = acc0[ri];
                        s_red[ri][warp][g + 8] = acc1[ri];
                    }
                }
                __syncthreads();
                if (tid < 32) {
                    const int ri = tid >> 4;
                    const int c = tid & 15;
                    s_red[ri][0][c] = (s_red[ri][0][c] + s_red[ri][1][c]) + (s_red[ri][2][c] + s_red[ri][3][c]);
                }
                __syncthreads();
                if (tid < 8) {
                    const int ri = tid >> 2;
                    const int c = (tid & 3) * 4;
                    const int dst_row = ent_dst[r0 + ri];
                    if (dst_row >= 0) {
                        *reinterpret_cast<float4*>(out + static_cast<size_t>(dst_row) * static_cast<size_t>(n_embd) +
                                                   nt * 16 + c) = *reinterpret_cast<const float4*>(&s_red[ri][0][c]);
                    }
                }
                __syncthreads();
            } else if (rc <= 4) {
                const MarlinDecQ81Block* const my_h =
                    (g < 4) ? (hq + static_cast<size_t>(r0 + (g < rc ? g : (rc - 1))) * static_cast<size_t>(nb_h)) : nullptr;
                float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
                for (int s = warp; s < ns; s += 4) {
                    const int sb = s >> 2;
                    const int j64 = s & 3;
                    rt_stage_warp_x_r<WT, 4, 8>(s_x[warp], my_h, s, g, t);
                    rt_m1_accum_tile_q8_36_multi<WT, 4, 8>(td + sb, j64, rt_ld_ef_u128(td[sb].qs[j64][lane], ef_pol), s_x[warp], g, t, ef_pol, acc0, acc1);
                }
                if (t == 0) {
#pragma unroll
                    for (int ri = 0; ri < 4; ++ri) {
                        s_red[ri][warp][g]     = acc0[ri];
                        s_red[ri][warp][g + 8] = acc1[ri];
                    }
                }
                __syncthreads();
                if (tid < rc * 16) {
                    const int ri = tid >> 4;
                    const int c = tid & 15;
                    s_red[ri][0][c] = (s_red[ri][0][c] + s_red[ri][1][c]) + (s_red[ri][2][c] + s_red[ri][3][c]);
                }
                __syncthreads();
                if (tid < rc * 4) {
                    const int ri = tid >> 2;
                    const int c = (tid & 3) * 4;
                    const int dst_row = ent_dst[r0 + ri];
                    if (dst_row >= 0) {
                        *reinterpret_cast<float4*>(out + static_cast<size_t>(dst_row) * static_cast<size_t>(n_embd) +
                                                   nt * 16 + c) = *reinterpret_cast<const float4*>(&s_red[ri][0][c]);
                    }
                }
                __syncthreads();
            } else {
                const MarlinDecQ81Block* const my_h =
                    hq + static_cast<size_t>(r0 + (g < rc ? g : (rc - 1))) * static_cast<size_t>(nb_h);
                float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                float acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
                for (int s = warp; s < ns; s += 4) {
                    const int sb = s >> 2;
                    const int j64 = s & 3;
                    rt_stage_warp_x_r<WT, 8, 8>(s_x[warp], my_h, s, g, t);
                    rt_m1_accum_tile_q8_36_multi<WT, 8, 8>(td + sb, j64, rt_ld_ef_u128(td[sb].qs[j64][lane], ef_pol), s_x[warp], g, t, ef_pol, acc0, acc1);
                }
                if (t == 0) {
#pragma unroll
                    for (int ri = 0; ri < 8; ++ri) {
                        s_red[ri][warp][g]     = acc0[ri];
                        s_red[ri][warp][g + 8] = acc1[ri];
                    }
                }
                __syncthreads();
                if (tid < rc * 16) {
                    const int ri = tid >> 4;
                    const int c = tid & 15;
                    s_red[ri][0][c] = (s_red[ri][0][c] + s_red[ri][1][c]) + (s_red[ri][2][c] + s_red[ri][3][c]);
                }
                __syncthreads();
                if (tid < rc * 4) {
                    const int ri = tid >> 2;
                    const int c = (tid & 3) * 4;
                    const int dst_row = ent_dst[r0 + ri];
                    if (dst_row >= 0) {
                        *reinterpret_cast<float4*>(out + static_cast<size_t>(dst_row) * static_cast<size_t>(n_embd) +
                                                   nt * 16 + c) = *reinterpret_cast<const float4*>(&s_red[ri][0][c]);
                    }
                }
                __syncthreads();
            }
        }
    }
#else
    (void) grp_ptr; (void) grp_start; (void) ent_dst; (void) count_ptr; (void) cold_grp_idx;
    (void) cap_groups; (void) hq; (void) marlin_down_off; (void) n_embd; (void) n_ff; (void) out;
#endif
}

// =================================================================================================
// 4. Decode Swap-AB (`BN_T=8`, tiled over ALL `cnt >= swapab_min_cnt`) on `36 B block_q8_1`
// =================================================================================================

template <int WT>
__global__ void __launch_bounds__(128, 6)
marlin_moe_dec_swapab_gu_swiglu_kernel(const unsigned long long* __restrict__ grp_ptr,
                                       const int32_t* __restrict__ ent_tok,
                                       const int32_t* __restrict__ total_ntiles,
                                       const uint32_t* __restrict__ tile_desc,
                                       const MarlinDecQ81Block* __restrict__ X,
                                       size_t marlin_up_off,
                                       int n_embd, int n_ff,
                                       MarlinDecQ81Block* __restrict__ hq) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(WT == kMarlinTypeQ4K || WT == kMarlinTypeIQ4XS, "Swap-AB GU supports Q4_K & IQ4_XS");
    using TileT = typename MarlinRtTileOf<WT>::type;

    const int ntot = total_ntiles[0];
    if (static_cast<int>(blockIdx.y) >= ntot) return;

    __shared__ union {
        struct {
            alignas(16) uint8_t aq[2][kSwapAbBN * 64];     // 1,024 B (2-stage swizzled Q8_1 qs)
            alignas(16) float   d8[2][kSwapAbBN][2];       //   128 B (2-stage FP32 d8 per token x 2 halves)
            alignas(16) float   sq[2][kSwapAbBN][2];       //   128 B (2-stage exact FP32 sum(q_i8) for Q4_K)
        } pipe;
        alignas(16) float s_out[kSwapAbBN][68];            // 2,176 B (cols 0..31 = Gate, 32..63 = Up)
    } u;
    __shared__ int32_t s_tok[kSwapAbBN];

    const uint32_t aq_base = static_cast<uint32_t>(__cvta_generic_to_shared(u.pipe.aq));
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;         // 0..1 = Gate [0..31], 2..3 = Up [0..31]
    const int lane = tid & 31;
    const int g = lane >> 2;           // 0..7
    const int t = lane & 3;            // 0..3
    const int p_g = g >> 1;
    const int sub_g = g & 1;
    const int m_tile = static_cast<int>(blockIdx.x);
    const int ns = n_embd >> 6;
    const int k_tiles = n_embd >> 8;
    const int nb_x = n_embd >> 5;
    const int m_tiles = n_ff >> 5;
    const uint64_t ef_pol = rt_l2_ef_policy();

    for (int ti = static_cast<int>(blockIdx.y); ti < ntot; ti += static_cast<int>(gridDim.y)) {
        const uint32_t desc = tile_desc[ti];
        const int r_cnt = static_cast<int>(desc & 0x1Fu);
        const int r_start = static_cast<int>((desc >> 5) & 0xFFFu);
        const int grp = static_cast<int>((desc >> 17) & 0xFFFu);

        if (tid < kSwapAbBN) {
            s_tok[tid] = (tid < r_cnt) ? ent_tok[r_start + tid] : -1;
        }
        __syncthreads();

        const uint8_t* const blob = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(grp_ptr[grp]));
        const int nt = m_tile * 2 + (warp & 1);
        const TileT* const tile_base =
            reinterpret_cast<const TileT*>((warp < 2) ? blob : (blob + marlin_up_off)) +
            static_cast<size_t>(nt) * static_cast<size_t>(k_tiles);

        auto load_q8_stage = [&](int s, int slot) {
            const int dr = tid >> 4;        // 0..7
            const int sub = tid & 15;       // 0..15 -> 16 x uint32_t = 64 int8
            const int c16 = sub >> 2;       // 0..3
            const int w4 = sub & 3;         // 0..3
            const int h_blk = sub >> 3;     // 0..1
            const int w_in = sub & 7;       // 0..7 (8 adjacent lanes cover all 32 int8s of block (dr, h_blk))
            uint32_t* const dst_w = reinterpret_cast<uint32_t*>(
                u.pipe.aq[slot] + rt_smem_swizzle_off(dr, c16) + static_cast<uint32_t>(4 * w4));
            const int tok = s_tok[dr];
            uint32_t wv = 0u;
            float d8_val = 0.0f;
            if (tok >= 0) {
                const MarlinDecQ81Block* const xb = X + static_cast<size_t>(tok) * static_cast<size_t>(nb_x) + 2 * s + h_blk;
                wv = *reinterpret_cast<const uint32_t*>(xb->qs + 4 * w_in);
                if (w_in == 0) d8_val = __low2float(xb->ds);
            }
            *dst_w = wv;
            if constexpr (WT == kMarlinTypeQ4K) {
                int qsum = __dp4a(0x01010101, static_cast<int>(wv), 0);
                qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 1);
                qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 2);
                qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 4);
                if (w_in == 0) {
                    u.pipe.d8[slot][dr][h_blk] = d8_val;
                    u.pipe.sq[slot][dr][h_blk] = static_cast<float>(qsum);
                }
            } else {
                if (w_in == 0) u.pipe.d8[slot][dr][h_blk] = d8_val;
            }
        };

        load_q8_stage(0, 0);
        uint4 w_cur = rt_ld_ef_u128(tile_base[0].qs[0][lane], ef_pol);
        __syncthreads();

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        int cur_slot = 0;

#pragma unroll 1
        for (int s = 0; s < ns; ++s) {
            uint4 w_nxt{};
            if (s + 1 < ns) {
                const int sn = s + 1;
                load_q8_stage(sn, cur_slot ^ 1);
                w_nxt = rt_ld_ef_u128(tile_base[sn >> 2].qs[sn & 3][lane], ef_pol);
            }

            const int sb = s >> 2;
            const int j64 = s & 3;
            const TileT* const tp = tile_base + sb;
            const uint32_t stage_a = aq_base + static_cast<uint32_t>(cur_slot * (kSwapAbBN * 64));

            if constexpr (WT == kMarlinTypeQ4K) {
                const uint32_t dm0 = rt_ld_ef_u32(&tp->dm_pairs[p_g][sub_g], ef_pol);
                const uint32_t dm1 = rt_ld_ef_u32(&tp->dm_pairs[4 + p_g][sub_g], ef_pol);
                const uint32_t sm0 = rt_ld_ef_u32(&tp->sm_pairs[j64][p_g][sub_g], ef_pol);
                const uint32_t sm1 = rt_ld_ef_u32(&tp->sm_pairs[j64][4 + p_g][sub_g], ef_pol);
                const float d0_f = rt_half_at(dm0), m0_f = rt_half_at(dm0 >> 16);
                const float d1_f = rt_half_at(dm1), m1_f = rt_half_at(dm1 >> 16);

                auto run_h = [&](auto h_tag) {
                    constexpr int H = decltype(h_tag)::value;
                    constexpr uint32_t kMask = (H == 0) ? 0x0F0F0F0Fu : 0xF0F0F0F0u;
                    constexpr float kHs = (H == 0) ? 1.0f : 0.0625f;
                    constexpr int kScS = (H == 0) ? 0 : 16;
                    constexpr int kMnS = (H == 0) ? 8 : 24;
                    const uint32_t a[4] = {
                        rt_lop3_and(w_cur.x, kMask),
                        rt_lop3_and(w_cur.z, kMask),
                        rt_lop3_and(w_cur.y, kMask),
                        rt_lop3_and(w_cur.w, kMask),
                    };
                    const uint32_t b0 = rt_lds_u32(stage_a + rt_smem_swizzle_off(g, 2 * H + 0) + static_cast<uint32_t>(4 * t));
                    const uint32_t b1 = rt_lds_u32(stage_a + rt_smem_swizzle_off(g, 2 * H + 1) + static_cast<uint32_t>(4 * t));
                    int d[4];
                    rt_mma32_u8_s8(d, a, b0, b1);
                    const float d8_0 = u.pipe.d8[cur_slot][2 * t + 0][H];
                    const float d8_1 = u.pipe.d8[cur_slot][2 * t + 1][H];
                    const float sq_0 = u.pipe.sq[cur_slot][2 * t + 0][H];
                    const float sq_1 = u.pipe.sq[cur_slot][2 * t + 1][H];
                    const float s0 = (d0_f * kHs) * static_cast<float>((sm0 >> kScS) & 0xFFu);
                    const float s1 = (d1_f * kHs) * static_cast<float>((sm1 >> kScS) & 0xFFu);
                    const float mn0 = m0_f * static_cast<float>((sm0 >> kMnS) & 0xFFu);
                    const float mn1 = m1_f * static_cast<float>((sm1 >> kMnS) & 0xFFu);
                    acc[0] = fmaf(d8_0, fmaf(s0, rt_dotf(d[0]), -(mn0 * sq_0)), acc[0]);
                    acc[1] = fmaf(d8_1, fmaf(s0, rt_dotf(d[1]), -(mn0 * sq_1)), acc[1]);
                    acc[2] = fmaf(d8_0, fmaf(s1, rt_dotf(d[2]), -(mn1 * sq_0)), acc[2]);
                    acc[3] = fmaf(d8_1, fmaf(s1, rt_dotf(d[3]), -(mn1 * sq_1)), acc[3]);
                };
                run_h(std::integral_constant<int, 0>{});
                run_h(std::integral_constant<int, 1>{});
            } else {
                const uint32_t dp0 = rt_ld_ef_u32(&tp->d_pairs[p_g], ef_pol);
                const uint32_t dp1 = rt_ld_ef_u32(&tp->d_pairs[4 + p_g], ef_pol);
                const uint32_t ls0 = rt_ld_ef_u32(&tp->ls_pairs[j64][p_g], ef_pol);
                const uint32_t ls1 = rt_ld_ef_u32(&tp->ls_pairs[j64][4 + p_g], ef_pol);
                const float d0_f = rt_half_at(dp0 >> (sub_g * 16));
                const float d1_f = rt_half_at(dp1 >> (sub_g * 16));

                auto run_h = [&](auto h_tag) {
                    constexpr int H = decltype(h_tag)::value;
                    uint32_t a[4];
                    rt_iq4xs_unpack_b(H == 0 ? w_cur.x : w_cur.z, a[0], a[2]);
                    rt_iq4xs_unpack_b(H == 0 ? w_cur.y : w_cur.w, a[1], a[3]);
                    const uint32_t b0 = rt_lds_u32(stage_a + rt_smem_swizzle_off(g, 2 * H + 0) + static_cast<uint32_t>(4 * t));
                    const uint32_t b1 = rt_lds_u32(stage_a + rt_smem_swizzle_off(g, 2 * H + 1) + static_cast<uint32_t>(4 * t));
                    int d[4];
                    rt_mma32_s8_s8(d, a, b0, b1);
                    const float dx0 = u.pipe.d8[cur_slot][2 * t + 0][H];
                    const float dx1 = u.pipe.d8[cur_slot][2 * t + 1][H];
                    const int sh = (H * 2 + sub_g) * 8;
                    const float s0 = d0_f * static_cast<float>(static_cast<int8_t>((ls0 >> sh) & 0xFFu));
                    const float s1 = d1_f * static_cast<float>(static_cast<int8_t>((ls1 >> sh) & 0xFFu));
                    acc[0] = fmaf(s0 * dx0, rt_dotf(d[0]), acc[0]);
                    acc[1] = fmaf(s0 * dx1, rt_dotf(d[1]), acc[1]);
                    acc[2] = fmaf(s1 * dx0, rt_dotf(d[2]), acc[2]);
                    acc[3] = fmaf(s1 * dx1, rt_dotf(d[3]), acc[3]);
                };
                run_h(std::integral_constant<int, 0>{});
                run_h(std::integral_constant<int, 1>{});
            }

            w_cur = w_nxt;
            cur_slot ^= 1;
            __syncthreads();
        }

        // Write Gate (cols 0..31) & Up (cols 32..63) into u.s_out[r][0..63], then fused SwiGLU -> 36 B block_q8_1.
        const int t0 = 2 * t;
        const int t1 = t0 + 1;
        const int wn0 = warp * 16;
        if (t0 < r_cnt) {
            u.s_out[t0][wn0 + g]     = acc[0];
            u.s_out[t0][wn0 + 8 + g] = acc[2];
        }
        if (t1 < r_cnt) {
            u.s_out[t1][wn0 + g]     = acc[1];
            u.s_out[t1][wn0 + 8 + g] = acc[3];
        }
        __syncthreads();

        for (int r = warp; r < r_cnt; r += 4) {
            const float gg = u.s_out[r][lane];
            const float uu = u.s_out[r][32 + lane];
            const float hv = rt_silu_mul(gg, uu);
            const long long q_idx = (static_cast<long long>(r_start + r) * static_cast<long long>(m_tiles) +
                                     static_cast<long long>(m_tile)) * 32LL + static_cast<long long>(lane);
            rt_store_q8_1_36(hv, hq, q_idx);
        }
        __syncthreads();
    }
#else
    (void) grp_ptr; (void) ent_tok; (void) total_ntiles; (void) tile_desc;
    (void) X; (void) marlin_up_off; (void) n_embd; (void) n_ff; (void) hq;
#endif
}

template <int WT>
__global__ void __launch_bounds__(128, 6)
marlin_moe_dec_swapab_down_kernel(const unsigned long long* __restrict__ grp_ptr,
                                  const int32_t* __restrict__ ent_dst,
                                  const int32_t* __restrict__ total_ntiles,
                                  const uint32_t* __restrict__ tile_desc,
                                  const MarlinDecQ81Block* __restrict__ hq,
                                  size_t marlin_down_off,
                                  int n_embd, int n_ff,
                                  float* __restrict__ out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(WT == kMarlinTypeQ4K || WT == kMarlinTypeIQ4XS, "Swap-AB Down supports Q4_K & IQ4_XS");
    using TileT = typename MarlinRtTileOf<WT>::type;

    const int ntot = total_ntiles[0];
    if (static_cast<int>(blockIdx.y) >= ntot) return;

    __shared__ union {
        struct {
            alignas(16) uint8_t aq[2][kSwapAbBN * 64];     // 1,024 B
            alignas(16) float   d8[2][kSwapAbBN][2];       //   128 B
            alignas(16) float   sq[2][kSwapAbBN][2];       //   128 B
        } pipe;
        alignas(16) float s_out[kSwapAbBN][68];            // 2,176 B
    } u;

    const uint32_t aq_base = static_cast<uint32_t>(__cvta_generic_to_shared(u.pipe.aq));
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;         // 0..3 -> 64 output cols/CTA
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int p_g = g >> 1;
    const int sub_g = g & 1;
    const int n0 = static_cast<int>(blockIdx.x) * 64;
    const int ns = n_ff >> 6;
    const int k_tiles = n_ff >> 8;
    const int nb_h = n_ff >> 5;
    const uint64_t ef_pol = rt_l2_ef_policy();

    for (int ti = static_cast<int>(blockIdx.y); ti < ntot; ti += static_cast<int>(gridDim.y)) {
        const uint32_t desc = tile_desc[ti];
        const int r_cnt = static_cast<int>(desc & 0x1Fu);
        const int r_start = static_cast<int>((desc >> 5) & 0xFFFu);
        const int grp = static_cast<int>((desc >> 17) & 0xFFFu);

        const uint8_t* const blob = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(grp_ptr[grp]));
        const int nt = (n0 >> 4) + warp;
        const TileT* const tile_base =
            reinterpret_cast<const TileT*>(blob + marlin_down_off) + static_cast<size_t>(nt) * static_cast<size_t>(k_tiles);

        auto load_h_stage = [&](int s, int slot) {
            const int dr = tid >> 4;        // 0..7
            const int sub = tid & 15;       // 0..15
            const int c16 = sub >> 2;
            const int w4 = sub & 3;
            const int h_blk = sub >> 3;
            const int w_in = sub & 7;
            uint32_t* const dst_w = reinterpret_cast<uint32_t*>(
                u.pipe.aq[slot] + rt_smem_swizzle_off(dr, c16) + static_cast<uint32_t>(4 * w4));
            uint32_t wv = 0u;
            float d8_val = 0.0f;
            if (dr < r_cnt) {
                const MarlinDecQ81Block* const hb = hq + static_cast<size_t>(r_start + dr) * static_cast<size_t>(nb_h) + 2 * s + h_blk;
                wv = *reinterpret_cast<const uint32_t*>(hb->qs + 4 * w_in);
                if (w_in == 0) d8_val = __low2float(hb->ds);
            }
            *dst_w = wv;
            if constexpr (WT == kMarlinTypeQ4K) {
                int qsum = __dp4a(0x01010101, static_cast<int>(wv), 0);
                qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 1);
                qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 2);
                qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 4);
                if (w_in == 0) {
                    u.pipe.d8[slot][dr][h_blk] = d8_val;
                    u.pipe.sq[slot][dr][h_blk] = static_cast<float>(qsum);
                }
            } else {
                if (w_in == 0) u.pipe.d8[slot][dr][h_blk] = d8_val;
            }
        };

        load_h_stage(0, 0);
        uint4 w_cur = rt_ld_ef_u128(tile_base[0].qs[0][lane], ef_pol);
        __syncthreads();

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        int cur_slot = 0;

#pragma unroll 1
        for (int s = 0; s < ns; ++s) {
            uint4 w_nxt{};
            if (s + 1 < ns) {
                const int sn = s + 1;
                load_h_stage(sn, cur_slot ^ 1);
                w_nxt = rt_ld_ef_u128(tile_base[sn >> 2].qs[sn & 3][lane], ef_pol);
            }

            const int sb = s >> 2;
            const int j64 = s & 3;
            const TileT* const tp = tile_base + sb;
            const uint32_t stage_a = aq_base + static_cast<uint32_t>(cur_slot * (kSwapAbBN * 64));

            if constexpr (WT == kMarlinTypeQ4K) {
                const uint32_t dm0 = rt_ld_ef_u32(&tp->dm_pairs[p_g][sub_g], ef_pol);
                const uint32_t dm1 = rt_ld_ef_u32(&tp->dm_pairs[4 + p_g][sub_g], ef_pol);
                const uint32_t sm0 = rt_ld_ef_u32(&tp->sm_pairs[j64][p_g][sub_g], ef_pol);
                const uint32_t sm1 = rt_ld_ef_u32(&tp->sm_pairs[j64][4 + p_g][sub_g], ef_pol);
                const float d0_f = rt_half_at(dm0), m0_f = rt_half_at(dm0 >> 16);
                const float d1_f = rt_half_at(dm1), m1_f = rt_half_at(dm1 >> 16);

                auto run_h = [&](auto h_tag) {
                    constexpr int H = decltype(h_tag)::value;
                    constexpr uint32_t kMask = (H == 0) ? 0x0F0F0F0Fu : 0xF0F0F0F0u;
                    constexpr float kHs = (H == 0) ? 1.0f : 0.0625f;
                    constexpr int kScS = (H == 0) ? 0 : 16;
                    constexpr int kMnS = (H == 0) ? 8 : 24;
                    const uint32_t a[4] = {
                        rt_lop3_and(w_cur.x, kMask),
                        rt_lop3_and(w_cur.z, kMask),
                        rt_lop3_and(w_cur.y, kMask),
                        rt_lop3_and(w_cur.w, kMask),
                    };
                    const uint32_t b0 = rt_lds_u32(stage_a + rt_smem_swizzle_off(g, 2 * H + 0) + static_cast<uint32_t>(4 * t));
                    const uint32_t b1 = rt_lds_u32(stage_a + rt_smem_swizzle_off(g, 2 * H + 1) + static_cast<uint32_t>(4 * t));
                    int d[4];
                    rt_mma32_u8_s8(d, a, b0, b1);
                    const float d8_0 = u.pipe.d8[cur_slot][2 * t + 0][H];
                    const float d8_1 = u.pipe.d8[cur_slot][2 * t + 1][H];
                    const float sq_0 = u.pipe.sq[cur_slot][2 * t + 0][H];
                    const float sq_1 = u.pipe.sq[cur_slot][2 * t + 1][H];
                    const float s0 = (d0_f * kHs) * static_cast<float>((sm0 >> kScS) & 0xFFu);
                    const float s1 = (d1_f * kHs) * static_cast<float>((sm1 >> kScS) & 0xFFu);
                    const float mn0 = m0_f * static_cast<float>((sm0 >> kMnS) & 0xFFu);
                    const float mn1 = m1_f * static_cast<float>((sm1 >> kMnS) & 0xFFu);
                    acc[0] = fmaf(d8_0, fmaf(s0, rt_dotf(d[0]), -(mn0 * sq_0)), acc[0]);
                    acc[1] = fmaf(d8_1, fmaf(s0, rt_dotf(d[1]), -(mn0 * sq_1)), acc[1]);
                    acc[2] = fmaf(d8_0, fmaf(s1, rt_dotf(d[2]), -(mn1 * sq_0)), acc[2]);
                    acc[3] = fmaf(d8_1, fmaf(s1, rt_dotf(d[3]), -(mn1 * sq_1)), acc[3]);
                };
                run_h(std::integral_constant<int, 0>{});
                run_h(std::integral_constant<int, 1>{});
            } else {
                const uint32_t dp0 = rt_ld_ef_u32(&tp->d_pairs[p_g], ef_pol);
                const uint32_t dp1 = rt_ld_ef_u32(&tp->d_pairs[4 + p_g], ef_pol);
                const uint32_t ls0 = rt_ld_ef_u32(&tp->ls_pairs[j64][p_g], ef_pol);
                const uint32_t ls1 = rt_ld_ef_u32(&tp->ls_pairs[j64][4 + p_g], ef_pol);
                const float d0_f = rt_half_at(dp0 >> (sub_g * 16));
                const float d1_f = rt_half_at(dp1 >> (sub_g * 16));

                auto run_h = [&](auto h_tag) {
                    constexpr int H = decltype(h_tag)::value;
                    uint32_t a[4];
                    rt_iq4xs_unpack_b(H == 0 ? w_cur.x : w_cur.z, a[0], a[2]);
                    rt_iq4xs_unpack_b(H == 0 ? w_cur.y : w_cur.w, a[1], a[3]);
                    const uint32_t b0 = rt_lds_u32(stage_a + rt_smem_swizzle_off(g, 2 * H + 0) + static_cast<uint32_t>(4 * t));
                    const uint32_t b1 = rt_lds_u32(stage_a + rt_smem_swizzle_off(g, 2 * H + 1) + static_cast<uint32_t>(4 * t));
                    int d[4];
                    rt_mma32_s8_s8(d, a, b0, b1);
                    const float dx0 = u.pipe.d8[cur_slot][2 * t + 0][H];
                    const float dx1 = u.pipe.d8[cur_slot][2 * t + 1][H];
                    const int sh = (H * 2 + sub_g) * 8;
                    const float s0 = d0_f * static_cast<float>(static_cast<int8_t>((ls0 >> sh) & 0xFFu));
                    const float s1 = d1_f * static_cast<float>(static_cast<int8_t>((ls1 >> sh) & 0xFFu));
                    acc[0] = fmaf(s0 * dx0, rt_dotf(d[0]), acc[0]);
                    acc[1] = fmaf(s0 * dx1, rt_dotf(d[1]), acc[1]);
                    acc[2] = fmaf(s1 * dx0, rt_dotf(d[2]), acc[2]);
                    acc[3] = fmaf(s1 * dx1, rt_dotf(d[3]), acc[3]);
                };
                run_h(std::integral_constant<int, 0>{});
                run_h(std::integral_constant<int, 1>{});
            }

            w_cur = w_nxt;
            cur_slot ^= 1;
            __syncthreads();
        }

        const int t0 = 2 * t;
        const int t1 = t0 + 1;
        const int wn0 = warp * 16;
        if (t0 < r_cnt) {
            u.s_out[t0][wn0 + g]     = acc[0];
            u.s_out[t0][wn0 + 8 + g] = acc[2];
        }
        if (t1 < r_cnt) {
            u.s_out[t1][wn0 + g]     = acc[1];
            u.s_out[t1][wn0 + 8 + g] = acc[3];
        }
        __syncthreads();

        const int r = tid >> 4;        // 0..7
        const int c = (tid & 15) << 2; // 0..60
        if (r < r_cnt) {
            const int dst_row = ent_dst[r_start + r];
            if (dst_row >= 0) {
                *reinterpret_cast<float4*>(out + static_cast<size_t>(dst_row) * static_cast<size_t>(n_embd) + n0 + c) =
                    *reinterpret_cast<const float4*>(&u.s_out[r][c]);
            }
        }
        __syncthreads();
    }
#else
    (void) grp_ptr; (void) ent_dst; (void) total_ntiles; (void) tile_desc;
    (void) hq; (void) marlin_down_off; (void) n_embd; (void) n_ff; (void) out;
#endif
}

// =================================================================================================
// Per-Device SMEM Carveout / Occupancy Cache & Host Dispatch Entry Points
// =================================================================================================

struct MarlinRtDevState {
    bool probed = false;
    bool sm80_ok = false;
    int sms = 0;
    int occ_bm64 = 0;
    int occ_bm128 = 0;
};

std::mutex g_marlin_rt_mu;
MarlinRtDevState g_marlin_rt_dev[64];

const MarlinRtDevState& get_marlin_rt_dev_state(cudaStream_t s = nullptr) noexcept {
    static const MarlinRtDevState kEmpty{};
    static std::atomic<bool> g_marlin_rt_probed[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return kEmpty;
    }
    MarlinRtDevState& d = g_marlin_rt_dev[dev];
    if (g_marlin_rt_probed[dev].load(std::memory_order_acquire)) return d;
    std::lock_guard<std::mutex> lk(g_marlin_rt_mu);
    if (g_marlin_rt_probed[dev].load(std::memory_order_relaxed)) return d;

    // Never call cudaFuncSetAttribute during active CUDA Graph capture (fail closed without caching).
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) {
        (void) cudaGetLastError();
        return kEmpty;
    }

    int maj = 0, sms = 0;
    cudaFuncAttributes fa{};
    const bool ok =
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
        maj >= 8 && sms > 0 &&
        cudaFuncGetAttributes(&fa, marlin_moe_prefill_gu_swiglu_kernel<kMarlinTypeQ4K, 64>) == cudaSuccess &&
        fa.binaryVersion >= 80 && fa.ptxVersion >= 80;

    if (ok) {
        auto set_smem = [](const void* fn) {
            (void) cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                        cudaSharedmemCarveoutMaxShared);
        };
        set_smem(reinterpret_cast<const void*>(marlin_moe_prefill_gu_swiglu_kernel<kMarlinTypeQ4K, 64>));
        set_smem(reinterpret_cast<const void*>(marlin_moe_prefill_gu_swiglu_kernel<kMarlinTypeIQ4XS, 64>));
        set_smem(reinterpret_cast<const void*>(marlin_moe_prefill_gu_swiglu_kernel<kMarlinTypeQ4K, 128>));
        set_smem(reinterpret_cast<const void*>(marlin_moe_prefill_gu_swiglu_kernel<kMarlinTypeIQ4XS, 128>));
        set_smem(reinterpret_cast<const void*>(marlin_moe_prefill_down_kernel<kMarlinTypeQ4K, 64, false>));
        set_smem(reinterpret_cast<const void*>(marlin_moe_prefill_down_kernel<kMarlinTypeQ4K, 64, true>));
        set_smem(reinterpret_cast<const void*>(marlin_moe_prefill_down_kernel<kMarlinTypeIQ4XS, 64, false>));
        set_smem(reinterpret_cast<const void*>(marlin_moe_prefill_down_kernel<kMarlinTypeIQ4XS, 64, true>));
        set_smem(reinterpret_cast<const void*>(marlin_moe_prefill_down_kernel<kMarlinTypeQ4K, 128, false>));
        set_smem(reinterpret_cast<const void*>(marlin_moe_prefill_down_kernel<kMarlinTypeQ4K, 128, true>));
        set_smem(reinterpret_cast<const void*>(marlin_moe_prefill_down_kernel<kMarlinTypeIQ4XS, 128, false>));
        set_smem(reinterpret_cast<const void*>(marlin_moe_prefill_down_kernel<kMarlinTypeIQ4XS, 128, true>));

        int o64 = 0, o128 = 0;
        (void) cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &o64, marlin_moe_prefill_gu_swiglu_kernel<kMarlinTypeQ4K, 64>, 256,
            marlin_prefill_gu_smem_bytes<kMarlinTypeQ4K, 64>());
        (void) cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &o128, marlin_moe_prefill_gu_swiglu_kernel<kMarlinTypeQ4K, 128>, 512,
            marlin_prefill_gu_smem_bytes<kMarlinTypeQ4K, 128>());
        (void) cudaGetLastError();

        d.sm80_ok = true;
        d.sms = sms;
        d.occ_bm64 = (o64 > 0) ? o64 : 2;
        d.occ_bm128 = (o128 > 0) ? o128 : 2;
    } else {
        (void) cudaGetLastError();
    }
    d.probed = true;
    g_marlin_rt_probed[dev].store(true, std::memory_order_release);
    return d;
}

inline bool marlin_rt_pair_ok(int gu_type, int d_type) noexcept {
    return (gu_type == kMarlinTypeQ4K || gu_type == kMarlinTypeIQ4XS) &&
           (d_type == kMarlinTypeQ4K || d_type == kMarlinTypeIQ4XS);
}

}  // namespace

bool try_moe_prefill_marlin_native_agx(const AgxMoeNativeArgs& args, bool force_enable) noexcept {
    if (!force_enable && (!env().marlin_repack || !marlin_any_on_agx())) return false;
    if (args.e1 <= args.e0 || args.blobs == nullptr) return false;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }

    const int n_exp = args.e1 - args.e0;
    bool sealed_marlin = false;
    int l0 = -1;
    auto fail_closed = [&](const char* why) -> bool {
        if (sealed_marlin) {
            std::fprintf(stderr,
                         "strata: STRATA_MARLIN_REPACK: sealed Marlin prefill layer %d on CUDA%d cannot run (%s) - aborting\n",
                         l0, dev, why);
            std::fflush(stderr);
            std::abort();
        }
        return false;
    };

    if (!force_enable) {
        l0 = marlin_lookup_ptr_layer_agx(dev, args.blobs[0]);
        if (l0 < 0) {
            // Raw GGUF layer (e.g. Q2_K / Q3_K): verify zero Marlin pointers leaked into this batch.
            for (int i = 1; i < n_exp; ++i) {
                const int li = marlin_lookup_ptr_layer_agx(dev, args.blobs[i]);
                if (li >= 0) {
                    std::fprintf(stderr,
                                 "strata: STRATA_MARLIN_REPACK: mixed raw/Marlin prefill batch on CUDA%d "
                                 "(idx %d is sealed Marlin layer %d) - aborting\n",
                                 dev, i, li);
                    std::fflush(stderr);
                    std::abort();
                }
            }
            return false;
        }
        sealed_marlin = true;
        // Marlin layer detected: fail-closed on any mismatch or error so raw-GGUF kernels NEVER read Marlin slots.
        for (int i = 1; i < n_exp; ++i) {
            const int li = marlin_lookup_ptr_layer_agx(dev, args.blobs[i]);
            if (li != l0) {
                std::fprintf(stderr,
                             "strata: STRATA_MARLIN_REPACK: non-Marlin or cross-layer blob at idx %d "
                             "(got %d, expected layer %d) on CUDA%d - aborting\n",
                             i, li, l0, dev);
                std::fflush(stderr);
                std::abort();
            }
        }
        const MarlinLayerSpec& sp = marlin_layer_spec_agx(l0);
        if (!sp.on || sp.gu_type != args.gu_type || sp.d_type != args.d_type || args.down_rot) {
            std::fprintf(stderr,
                         "strata: STRATA_MARLIN_REPACK: sealed Marlin layer %d contract mismatch "
                         "(gu=%d/%d d=%d/%d rot=%d) - aborting\n",
                         l0, args.gu_type, sp.gu_type, args.d_type, sp.d_type, args.down_rot ? 1 : 0);
            std::fflush(stderr);
            std::abort();
        }
    } else {
        if (args.down_rot || !marlin_rt_pair_ok(args.gu_type, args.d_type)) return false;
    }

    if (args.n_rows == 0) return sealed_marlin;
    if (args.n_rows < 0) return fail_closed("negative n_rows");
    if (n_exp > kBatchCap) return fail_closed("batch n_exp exceeds kBatchCap (512)");
    if (args.off == nullptr || args.xa == nullptr || args.src == nullptr ||
        args.ha == nullptr || args.dm == nullptr) {
        return fail_closed("null prefill tensor argument");
    }

    const MarlinRtDevState& d = get_marlin_rt_dev_state(static_cast<cudaStream_t>(args.stream));
    if (!d.sm80_ok) return fail_closed("sm_80+ Marlin kernels unavailable");

    const size_t marlin_up_off = marlin_v2_payload_bytes(args.gu_type, kFF, kEmbd);
    const size_t marlin_down_off = 2u * marlin_up_off;
    if (marlin_up_off == 0u) return fail_closed("invalid marlin_v2_payload_bytes");

    const int64_t dm16_min_rows = prefill_env().pf_dm16_min_t *
                                  static_cast<int64_t>(strata::core::kCompiledGeometry.n_expert_used);
    const bool use_dm16 = args.dm16_want && (args.n_rows >= dm16_min_rows);

    MarlinBlobBatch b{};
    b.e0 = args.e0;
    b.e1 = args.e1;
    for (int i = 0; i < n_exp; ++i) b.blob[i] = args.blobs[i];

    const cudaStream_t s = static_cast<cudaStream_t>(args.stream);
    const int64_t n_exp_total = std::max<int64_t>(args.n_expert, static_cast<int64_t>(n_exp));
    const bool use_bm64 = (args.n_rows <= 72ll * n_exp_total);

    if (use_bm64) {
        const int64_t pair_tiles = std::min<int64_t>(args.n_rows, (args.n_rows + 63) / 64 + n_exp);
        if (pair_tiles <= 0) return fail_closed("BM64 pair_tiles non-positive");
        const int64_t gx_gu = kFF / 64;
        const int64_t gx_dn = kEmbd / 128;
        const int64_t sm_slots = static_cast<int64_t>(std::max(1, d.sms)) * static_cast<int64_t>(std::max(1, d.occ_bm64));
        const unsigned gy_gu = static_cast<unsigned>(std::min<int64_t>(pair_tiles, std::min<int64_t>(std::max<int64_t>(1, sm_slots / gx_gu), 65535)));
        const unsigned gy_dn = static_cast<unsigned>(std::min<int64_t>(pair_tiles, std::min<int64_t>(std::max<int64_t>(1, sm_slots / gx_dn), 65535)));
        const dim3 g_gu(static_cast<unsigned>(gx_gu), gy_gu);
        const dim3 g_dn(static_cast<unsigned>(gx_dn), gy_dn);

        if (args.gu_type == kMarlinTypeQ4K) {
            marlin_moe_prefill_gu_swiglu_kernel<kMarlinTypeQ4K, 64>
                <<<g_gu, 256u, marlin_prefill_gu_smem_bytes<kMarlinTypeQ4K, 64>(), s>>>(
                    b, marlin_up_off, args.off, static_cast<const uint8_t*>(args.xa),
                    args.src, static_cast<uint8_t*>(args.ha));
        } else {
            marlin_moe_prefill_gu_swiglu_kernel<kMarlinTypeIQ4XS, 64>
                <<<g_gu, 256u, marlin_prefill_gu_smem_bytes<kMarlinTypeIQ4XS, 64>(), s>>>(
                    b, marlin_up_off, args.off, static_cast<const uint8_t*>(args.xa),
                    args.src, static_cast<uint8_t*>(args.ha));
        }

        if (args.d_type == kMarlinTypeQ4K) {
            if (use_dm16) {
                marlin_moe_prefill_down_kernel<kMarlinTypeQ4K, 64, true>
                    <<<g_dn, 256u, marlin_prefill_down_smem_bytes<kMarlinTypeQ4K, 64>(), s>>>(
                        b, marlin_down_off, args.off, static_cast<const uint8_t*>(args.ha), args.dm);
            } else {
                marlin_moe_prefill_down_kernel<kMarlinTypeQ4K, 64, false>
                    <<<g_dn, 256u, marlin_prefill_down_smem_bytes<kMarlinTypeQ4K, 64>(), s>>>(
                        b, marlin_down_off, args.off, static_cast<const uint8_t*>(args.ha), args.dm);
            }
        } else {
            if (use_dm16) {
                marlin_moe_prefill_down_kernel<kMarlinTypeIQ4XS, 64, true>
                    <<<g_dn, 256u, marlin_prefill_down_smem_bytes<kMarlinTypeIQ4XS, 64>(), s>>>(
                        b, marlin_down_off, args.off, static_cast<const uint8_t*>(args.ha), args.dm);
            } else {
                marlin_moe_prefill_down_kernel<kMarlinTypeIQ4XS, 64, false>
                    <<<g_dn, 256u, marlin_prefill_down_smem_bytes<kMarlinTypeIQ4XS, 64>(), s>>>(
                        b, marlin_down_off, args.off, static_cast<const uint8_t*>(args.ha), args.dm);
            }
        }
    } else {
        const int64_t pair_tiles = std::min<int64_t>(args.n_rows, (args.n_rows + 127) / 128 + n_exp);
        if (pair_tiles <= 0) return fail_closed("BM128 pair_tiles non-positive");
        const int64_t gx_gu = kFF / 64;
        const int64_t gx_dn = kEmbd / 128;
        const int64_t sm_slots = static_cast<int64_t>(std::max(1, d.sms)) * static_cast<int64_t>(std::max(1, d.occ_bm128));
        const unsigned gy_gu = static_cast<unsigned>(std::min<int64_t>(pair_tiles, std::min<int64_t>(std::max<int64_t>(1, sm_slots / gx_gu), 65535)));
        const unsigned gy_dn = static_cast<unsigned>(std::min<int64_t>(pair_tiles, std::min<int64_t>(std::max<int64_t>(1, sm_slots / gx_dn), 65535)));
        const dim3 g_gu(static_cast<unsigned>(gx_gu), gy_gu);
        const dim3 g_dn(static_cast<unsigned>(gx_dn), gy_dn);

        if (args.gu_type == kMarlinTypeQ4K) {
            marlin_moe_prefill_gu_swiglu_kernel<kMarlinTypeQ4K, 128>
                <<<g_gu, 512u, marlin_prefill_gu_smem_bytes<kMarlinTypeQ4K, 128>(), s>>>(
                    b, marlin_up_off, args.off, static_cast<const uint8_t*>(args.xa),
                    args.src, static_cast<uint8_t*>(args.ha));
        } else {
            marlin_moe_prefill_gu_swiglu_kernel<kMarlinTypeIQ4XS, 128>
                <<<g_gu, 512u, marlin_prefill_gu_smem_bytes<kMarlinTypeIQ4XS, 128>(), s>>>(
                    b, marlin_up_off, args.off, static_cast<const uint8_t*>(args.xa),
                    args.src, static_cast<uint8_t*>(args.ha));
        }

        if (args.d_type == kMarlinTypeQ4K) {
            if (use_dm16) {
                marlin_moe_prefill_down_kernel<kMarlinTypeQ4K, 128, true>
                    <<<g_dn, 512u, marlin_prefill_down_smem_bytes<kMarlinTypeQ4K, 128>(), s>>>(
                        b, marlin_down_off, args.off, static_cast<const uint8_t*>(args.ha), args.dm);
            } else {
                marlin_moe_prefill_down_kernel<kMarlinTypeQ4K, 128, false>
                    <<<g_dn, 512u, marlin_prefill_down_smem_bytes<kMarlinTypeQ4K, 128>(), s>>>(
                        b, marlin_down_off, args.off, static_cast<const uint8_t*>(args.ha), args.dm);
            }
        } else {
            if (use_dm16) {
                marlin_moe_prefill_down_kernel<kMarlinTypeIQ4XS, 128, true>
                    <<<g_dn, 512u, marlin_prefill_down_smem_bytes<kMarlinTypeIQ4XS, 128>(), s>>>(
                        b, marlin_down_off, args.off, static_cast<const uint8_t*>(args.ha), args.dm);
            } else {
                marlin_moe_prefill_down_kernel<kMarlinTypeIQ4XS, 128, false>
                    <<<g_dn, 512u, marlin_prefill_down_smem_bytes<kMarlinTypeIQ4XS, 128>(), s>>>(
                        b, marlin_down_off, args.off, static_cast<const uint8_t*>(args.ha), args.dm);
            }
        }
    }

    if (args.dm16_used != nullptr) *args.dm16_used = use_dm16;
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return fail_closed(cudaGetErrorString(err));
    return true;
}

bool try_moe_decode_marlin_agx(const MoeDecodeShortMmaArgs& a, bool force_enable) noexcept {
    if (!force_enable && (!env().marlin_repack || !marlin_any_on_agx())) return false;
    if (!marlin_rt_pair_ok(a.gu_type, a.d_type)) return false;
    if (a.n_embd <= 0 || a.n_ff <= 0 || (a.n_embd % 256) != 0 || (a.n_ff % 256) != 0) return false;
    if (a.cap_groups <= 0 || a.cap_entries <= 0 || a.cap_entries > 4096) return false;
    if (!a.grp_ptr || !a.grp_start || !a.n_groups || !a.ent_dst || !a.ent_tok || !a.x_q8_1 || !a.scratch || !a.out) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(a.out) & 15u) != 0u) return false;
    if (!get_marlin_rt_dev_state(static_cast<cudaStream_t>(a.stream)).sm80_ok) return false;

    const size_t marlin_up_off = marlin_v2_payload_bytes(a.gu_type, a.n_ff, a.n_embd);
    const size_t marlin_down_off = 2u * marlin_up_off;
    if (marlin_up_off == 0u || marlin_v2_payload_bytes(a.d_type, a.n_embd, a.n_ff) == 0u) return false;

    const int eff_cap_groups = static_cast<int>(std::min<int64_t>(a.cap_groups, 1024));
    const size_t f = static_cast<size_t>(a.cap_entries) * static_cast<size_t>(a.n_ff) * sizeof(float);
    const size_t fa = (f + 255u) & ~size_t(255u);
    auto* const scratch_u8 = static_cast<uint8_t*>(a.scratch);
    auto* const hq = reinterpret_cast<MarlinDecQ81Block*>(scratch_u8 + 3u * fa);
    const auto* const X = static_cast<const MarlinDecQ81Block*>(a.x_q8_1);
    const cudaStream_t s = static_cast<cudaStream_t>(a.stream);

    const auto& km = moe_kqp_marlin_env();
    // Direct M=1 path for low-T / --spec 4 (default cap_entries <= 48): 2 launches, 0 bucketizer cascade.
    if (a.cap_entries <= km.marlin_direct_max_entries) {
        const unsigned gy = static_cast<unsigned>(eff_cap_groups < 128 ? eff_cap_groups : 128);
        const dim3 grid_gu(static_cast<unsigned>(a.n_ff >> 5), gy);
        const dim3 grid_dn(static_cast<unsigned>(a.n_embd >> 4), gy);
        const bool use_splitk2 = km.marlin_m1_splitk2 && (a.n_embd >= 512);
        if (use_splitk2) {
            static std::atomic<bool> logged_sk2{false};
            if (!logged_sk2.exchange(true, std::memory_order_relaxed)) {
                int dev = 0;
                (void) cudaGetDevice(&dev);
                std::fprintf(stderr,
                             "[strata-agx] marlin_m1_splitk2: active (dev=%d, gu=%d, 256-thr 8-warp K-parallel)\n",
                             dev, a.gu_type);
            }
            if (a.gu_type == kMarlinTypeQ4K) {
                marlin_moe_dec_m1_gu_splitk2_kernel<kMarlinTypeQ4K><<<grid_gu, 256u, 0, s>>>(
                    a.grp_ptr, a.grp_start, a.ent_tok, a.n_groups, nullptr, eff_cap_groups,
                    X, marlin_up_off, static_cast<int>(a.n_embd), static_cast<int>(a.n_ff), hq);
            } else {
                marlin_moe_dec_m1_gu_splitk2_kernel<kMarlinTypeIQ4XS><<<grid_gu, 256u, 0, s>>>(
                    a.grp_ptr, a.grp_start, a.ent_tok, a.n_groups, nullptr, eff_cap_groups,
                    X, marlin_up_off, static_cast<int>(a.n_embd), static_cast<int>(a.n_ff), hq);
            }
        } else if (a.gu_type == kMarlinTypeQ4K) {
            marlin_moe_dec_m1_gu_swiglu_kernel<kMarlinTypeQ4K><<<grid_gu, 128u, 0, s>>>(
                a.grp_ptr, a.grp_start, a.ent_tok, a.n_groups, nullptr, eff_cap_groups,
                X, marlin_up_off, static_cast<int>(a.n_embd), static_cast<int>(a.n_ff), hq);
        } else {
            marlin_moe_dec_m1_gu_swiglu_kernel<kMarlinTypeIQ4XS><<<grid_gu, 128u, 0, s>>>(
                a.grp_ptr, a.grp_start, a.ent_tok, a.n_groups, nullptr, eff_cap_groups,
                X, marlin_up_off, static_cast<int>(a.n_embd), static_cast<int>(a.n_ff), hq);
        }
        if (a.d_type == kMarlinTypeQ4K) {
            marlin_moe_dec_m1_down_kernel<kMarlinTypeQ4K><<<grid_dn, 128u, 0, s>>>(
                a.grp_ptr, a.grp_start, a.ent_dst, a.n_groups, nullptr, eff_cap_groups,
                hq, marlin_down_off, static_cast<int>(a.n_embd), static_cast<int>(a.n_ff), a.out);
        } else {
            marlin_moe_dec_m1_down_kernel<kMarlinTypeIQ4XS><<<grid_dn, 128u, 0, s>>>(
                a.grp_ptr, a.grp_start, a.ent_dst, a.n_groups, nullptr, eff_cap_groups,
                hq, marlin_down_off, static_cast<int>(a.n_embd), static_cast<int>(a.n_ff), a.out);
        }
        return cudaGetLastError() == cudaSuccess;
    }

    // Batched decode (cap_entries > direct threshold): 1-CTA bucketizer + Swap-AB (cnt >= min_cnt) + M=1 cold.
    const int max_tiles = static_cast<int>(a.cap_entries);
    const size_t desc_bytes = (static_cast<size_t>(max_tiles) * sizeof(uint32_t) + 15u) & ~size_t(15u);
    const size_t cold_bytes = static_cast<size_t>(eff_cap_groups) * sizeof(int32_t);
    if (16u + desc_bytes + cold_bytes > 3u * fa) return false;

    auto* const total_ntiles = reinterpret_cast<int32_t*>(scratch_u8);
    auto* const total_ncold = total_ntiles + 1;
    auto* const overflow_flag = total_ntiles + 2;
    auto* const tile_desc = reinterpret_cast<uint32_t*>(scratch_u8 + 16u);
    auto* const cold_grp_idx = reinterpret_cast<int32_t*>(scratch_u8 + 16u + desc_bytes);

    marlin_dec_build_buckets_kernel<<<1u, 512u, 0, s>>>(
        a.grp_start, a.n_groups, total_ntiles, tile_desc, total_ncold, cold_grp_idx, overflow_flag,
        eff_cap_groups, max_tiles, km.marlin_swapab_min_cnt);

    const unsigned hot_gy = static_cast<unsigned>(max_tiles < 128 ? max_tiles : 128);
    const dim3 grid_hgu(static_cast<unsigned>(a.n_ff >> 5), hot_gy);
    const dim3 grid_hdn(static_cast<unsigned>(a.n_embd >> 6), hot_gy);

    if (a.gu_type == kMarlinTypeQ4K) {
        marlin_moe_dec_swapab_gu_swiglu_kernel<kMarlinTypeQ4K><<<grid_hgu, 128u, 0, s>>>(
            a.grp_ptr, a.ent_tok, total_ntiles, tile_desc, X,
            marlin_up_off, static_cast<int>(a.n_embd), static_cast<int>(a.n_ff), hq);
    } else {
        marlin_moe_dec_swapab_gu_swiglu_kernel<kMarlinTypeIQ4XS><<<grid_hgu, 128u, 0, s>>>(
            a.grp_ptr, a.ent_tok, total_ntiles, tile_desc, X,
            marlin_up_off, static_cast<int>(a.n_embd), static_cast<int>(a.n_ff), hq);
    }

    if (a.d_type == kMarlinTypeQ4K) {
        marlin_moe_dec_swapab_down_kernel<kMarlinTypeQ4K><<<grid_hdn, 128u, 0, s>>>(
            a.grp_ptr, a.ent_dst, total_ntiles, tile_desc, hq,
            marlin_down_off, static_cast<int>(a.n_embd), static_cast<int>(a.n_ff), a.out);
    } else {
        marlin_moe_dec_swapab_down_kernel<kMarlinTypeIQ4XS><<<grid_hdn, 128u, 0, s>>>(
            a.grp_ptr, a.ent_dst, total_ntiles, tile_desc, hq,
            marlin_down_off, static_cast<int>(a.n_embd), static_cast<int>(a.n_ff), a.out);
    }

    const unsigned cold_gy = static_cast<unsigned>(eff_cap_groups < 128 ? eff_cap_groups : 128);
    const dim3 grid_cgu(static_cast<unsigned>(a.n_ff >> 5), cold_gy);
    const dim3 grid_cdn(static_cast<unsigned>(a.n_embd >> 4), cold_gy);
    const bool cold_use_splitk2 = km.marlin_m1_splitk2 && (a.n_embd >= 512);

    if (cold_use_splitk2) {
        if (a.gu_type == kMarlinTypeQ4K) {
            marlin_moe_dec_m1_gu_splitk2_kernel<kMarlinTypeQ4K><<<grid_cgu, 256u, 0, s>>>(
                a.grp_ptr, a.grp_start, a.ent_tok, total_ncold, cold_grp_idx, eff_cap_groups,
                X, marlin_up_off, static_cast<int>(a.n_embd), static_cast<int>(a.n_ff), hq);
        } else {
            marlin_moe_dec_m1_gu_splitk2_kernel<kMarlinTypeIQ4XS><<<grid_cgu, 256u, 0, s>>>(
                a.grp_ptr, a.grp_start, a.ent_tok, total_ncold, cold_grp_idx, eff_cap_groups,
                X, marlin_up_off, static_cast<int>(a.n_embd), static_cast<int>(a.n_ff), hq);
        }
    } else if (a.gu_type == kMarlinTypeQ4K) {
        marlin_moe_dec_m1_gu_swiglu_kernel<kMarlinTypeQ4K><<<grid_cgu, 128u, 0, s>>>(
            a.grp_ptr, a.grp_start, a.ent_tok, total_ncold, cold_grp_idx, eff_cap_groups,
            X, marlin_up_off, static_cast<int>(a.n_embd), static_cast<int>(a.n_ff), hq);
    } else {
        marlin_moe_dec_m1_gu_swiglu_kernel<kMarlinTypeIQ4XS><<<grid_cgu, 128u, 0, s>>>(
            a.grp_ptr, a.grp_start, a.ent_tok, total_ncold, cold_grp_idx, eff_cap_groups,
            X, marlin_up_off, static_cast<int>(a.n_embd), static_cast<int>(a.n_ff), hq);
    }

    if (a.d_type == kMarlinTypeQ4K) {
        marlin_moe_dec_m1_down_kernel<kMarlinTypeQ4K><<<grid_cdn, 128u, 0, s>>>(
            a.grp_ptr, a.grp_start, a.ent_dst, total_ncold, cold_grp_idx, eff_cap_groups,
            hq, marlin_down_off, static_cast<int>(a.n_embd), static_cast<int>(a.n_ff), a.out);
    } else {
        marlin_moe_dec_m1_down_kernel<kMarlinTypeIQ4XS><<<grid_cdn, 128u, 0, s>>>(
            a.grp_ptr, a.grp_start, a.ent_dst, total_ncold, cold_grp_idx, eff_cap_groups,
            hq, marlin_down_off, static_cast<int>(a.n_embd), static_cast<int>(a.n_ff), a.out);
    }

    return cudaGetLastError() == cudaSuccess;
}

}  // namespace strata::agx::cuda
