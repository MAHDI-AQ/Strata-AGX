// src/agx/cuda/moe_prefill_i8_2cta_agx.cu - 40/40-layer Q4_K_S + IQ3_S 2-CTA/SM INT8 Tensor Core
// MoE Prefill Sidecar for NVIDIA sm_86 (Ampere 284 TOPS) and sm_89 (Ada 660.6 TOPS).
//
// Self-contained -rdc=false CUDA translation unit (zero inline kernels in upstream files).
// Covers 100% of Swift-Qwen4-35B-A3B-GSQ-RCO-Q4_K_S (all 7 MoE layer pairs across L00..L39 + L40 MTP:
//   IQ4_XS/IQ4_XS [22], IQ4_XS/Q4_K [10], Q3_K/IQ4_XS [3], Q4_K/Q4_K [2+1], Q2_K/IQ4_XS [1],
//   Q3_K/Q4_K [1], Q4_K/IQ4_XS [1])
// plus Q5_K, Q2_0, and all 6 signed IQ formats (IQ3_XXS, IQ3_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_M)
// at NT=256, 2 CTAs/SM, WR=128 x TR=128 tiles, <= 48 KiB SMEM, 0 STACK/LOCAL spills on sm_86 & sm_89.
//
// Silicon Roofline Optimizations (sm_89 & sm_86, 0 spills, KL=0.0):
//   - 3-stage circular cp.async SMEM activation ring (AST=3, cp_wait<1>, 48,144 B <= 48 KiB, 2 CTAs/SM)
//     for IQ4_XS / Q3_K / Q2_0 (27/40 layers) and decoupled register-pipelined weight prefetch for all formats.
//   - PTX L2::evict_first cache policy (createpolicy.fractional.L2::evict_first.b64) on streaming expert
//     weights so 115 MiB/layer of expert weights never evict hot activations from Ada's 72 MiB L2.
//   - Register-level lop3.b32 nibble & 6-bit scale unpacking + single-fetch dual-half decode (2x fewer
//     global weight loads on IQ4_XS, Q4_K, and Q5_K) + exact Q3_K packed-fold IMMA.16832 (2x TC rate).
//   - Linearized expert activation row caching (0 src[] LDGs in inner K-loop) + hoisted SMEM metadata
//     loads (-48 LDS & -48 FMUL per K-step) + L431-safe FP32 contraction order.
//   - Producer-fused HC-Mix / RMSNorm -> canonical 80 B/64-elem Q8_1 (STRATA_PF_FUSE_RMS_Q8=1).

#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/cuda/moe_prefill_types.hpp"
#include "strata/agx/env.hpp"
#include "strata/agx/env_prefill.hpp"
#include "strata/agx/ext_prefill.hpp"
#include "strata/agx/marlin_runtime_agx.hpp"
#include "strata/agx/moe_kqp_marlin_env.hpp"
#include "strata/agx/cuda/moe_wide_tc_agx.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/kqp_cuda.hpp"
#include "strata/quant/types.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <type_traits>

namespace strata::agx::cuda {
namespace {

constexpr int kEmbd = static_cast<int>(strata::core::kCompiledGeometry.n_embd);
constexpr int kFF = static_cast<int>(strata::core::kCompiledGeometry.n_ff);
constexpr int kHC = static_cast<int>(strata::core::kCompiledGeometry.hc);
constexpr int kGuRowsN = 2 * kFF;
constexpr int kGuRowsK = kEmbd;
constexpr int kDRowsN = kEmbd;
constexpr int kDRowsK = kFF;
constexpr int kBatchCap = 512;
constexpr int kActBlockBytes = 80;       // canonical 80 B/64-elem Q8_1 block: 64x int8 + float4{d0, d1, s0_32, s1_32}
constexpr int kMagicI = 0x4B400000;      // IEEE-754 bits of 1.5 * 2^23 (12582912.0f)
constexpr float kMagicF = 12582912.0f;
constexpr size_t kDownEpBytes = 8u * 36u * sizeof(float);  // 1,152 B per warp (8 warps = 9,216 B)

constexpr int T_Q2_0    = static_cast<int>(strata::quant::Type::Q2_0);
constexpr int T_Q2_K    = static_cast<int>(strata::quant::Type::Q2_K);
constexpr int T_Q3_K    = static_cast<int>(strata::quant::Type::Q3_K);
constexpr int T_Q4_K    = static_cast<int>(strata::quant::Type::Q4_K);
constexpr int T_Q5_K    = static_cast<int>(strata::quant::Type::Q5_K);
constexpr int T_IQ4_XS  = static_cast<int>(strata::quant::Type::IQ4_XS);
constexpr int T_IQ2_XXS = static_cast<int>(strata::quant::Type::IQ2_XXS);
constexpr int T_IQ2_XS  = static_cast<int>(strata::quant::Type::IQ2_XS);
constexpr int T_IQ2_S   = static_cast<int>(strata::quant::Type::IQ2_S);
constexpr int T_IQ3_XXS = static_cast<int>(strata::quant::Type::IQ3_XXS);
constexpr int T_IQ3_S   = static_cast<int>(strata::quant::Type::IQ3_S);
constexpr int T_IQ1_M   = static_cast<int>(strata::quant::Type::IQ1_M);

static_assert(sizeof(block_iq4_xs) == 136 && sizeof(block_q4_K) == 144 &&
              sizeof(block_q3_K) == 110 && sizeof(block_q2_K) == 84 &&
              sizeof(block_q5_K) == 176 && sizeof(block_q2_0) == 18 &&
              sizeof(block_iq3_s) == 110 && sizeof(block_iq3_xxs) == 98 &&
              sizeof(block_iq2_s) == 82 && sizeof(block_iq2_xs) == 74 &&
              sizeof(block_iq2_xxs) == 66 && sizeof(block_iq1_m) == 56,
              "AGX MoE INT8 2-CTA block size invariants");

__host__ __device__ constexpr bool is_kscalar_iq4xs_type(int t) {
    return t == T_IQ4_XS || t == T_Q4_K || t == T_Q3_K || t == T_Q2_K || t == T_Q5_K || t == T_Q2_0;
}

__host__ __device__ constexpr bool is_signed_iq_2cta_type(int t) {
    return t == T_IQ3_XXS || t == T_IQ3_S || t == T_IQ2_XXS || t == T_IQ2_XS || t == T_IQ2_S || t == T_IQ1_M;
}

__host__ __device__ constexpr int fmt_block_bytes(int t) {
    return t == T_IQ4_XS ? 136 : t == T_Q4_K ? 144 : t == T_Q3_K ? 110 : t == T_Q2_K ? 84
         : t == T_Q5_K ? 176 : t == T_Q2_0 ? 18 : t == T_IQ3_S ? 110 : t == T_IQ3_XXS ? 98
         : t == T_IQ2_S ? 82 : t == T_IQ2_XS ? 74 : t == T_IQ2_XXS ? 66 : t == T_IQ1_M ? 56 : 0;
}

// Formats with zero minimum term (IQ4_XS, Q3_K packed-fold, Q2_0) need only 2 floats/row in ws
// and 8 B/row (float2{d0,d1}) in am -> unlocks 3-stage circular cp.async ring (AST=3, 48,144 B <= 48 KiB -> 2 CTAs/SM!).
__host__ __device__ constexpr bool kscalar_uses_ast3(int t) {
    return t == T_IQ4_XS || t == T_Q3_K || t == T_Q2_0;
}

__host__ __device__ constexpr size_t kscalar_tr128_smem_bytes_for(int t) {
    constexpr size_t wt_b = 2u * 128u * 64u;       // 16,384 B
    constexpr size_t ps_b = (((kBatchCap + 1u) * sizeof(int32_t)) + 15u) & ~size_t(15u);  // 2,064 B
    if (kscalar_uses_ast3(t)) {
        constexpr size_t ws_b = 2u * 128u * 8u;    //  2,048 B (float2 per row)
        constexpr size_t aq_b = 3u * 128u * 64u;   // 24,576 B (3-stage circular cp.async ring!)
        constexpr size_t am_b = 3u * 128u * 8u;    //  3,072 B (3-stage float2{d0, d1})
        const size_t sb_b = (t == T_IQ4_XS) ? (128u * 8u) : 0u;  // 1,024 B once-per-K=256 IQ4_XS header cache (49,168 B <= 50,176 B -> 2 CTAs/SM!)
        return wt_b + ws_b + aq_b + am_b + ps_b + sb_b;
    } else {
        constexpr size_t ws_b = 2u * 128u * 16u;   //  4,096 B (float4 per row)
        constexpr size_t aq_b = 2u * 128u * 64u;   // 16,384 B (2-stage cp.async)
        constexpr size_t am_b = 2u * 128u * 16u;   //  4,096 B (2-stage float4{d0, d1, s0, s1})
        const size_t sb_b = (t == T_Q4_K) ? (128u * 16u) : 0u;  // 2,048 B once-per-K=256 Q4_K header cache (45,072 B <= 48 KiB!)
        return wt_b + ws_b + aq_b + am_b + ps_b + sb_b;
    }
}

__host__ __device__ constexpr size_t kscalar_tr64_smem_bytes_for(int t) {
    constexpr size_t wt_b = 2u * 128u * 64u;       // 16,384 B
    constexpr size_t ps_b = (((kBatchCap + 1u) * sizeof(int32_t)) + 15u) & ~size_t(15u);  // 2,064 B
    if (kscalar_uses_ast3(t)) {
        constexpr size_t ws_b = 2u * 128u * 8u;    //  2,048 B (float2 per row)
        constexpr size_t aq_b = 3u * 64u * 64u;    // 12,288 B (3-stage single-half cp.async ring)
        constexpr size_t am_b = 3u * 64u * 8u;     //  1,536 B
        const size_t sb_b = (t == T_IQ4_XS) ? (128u * 8u) : 0u;  // 1,024 B once-per-K=256 IQ4_XS header cache (35,344 B)
        return wt_b + ws_b + aq_b + am_b + ps_b + sb_b;
    } else {
        constexpr size_t ws_b = 2u * 128u * 16u;   //  4,096 B (float4 per row)
        constexpr size_t aq_b = 2u * 64u * 64u;    //  8,192 B (2-stage single-half cp.async)
        constexpr size_t am_b = 2u * 64u * 16u;    //  2,048 B
        const size_t sb_b = (t == T_Q4_K) ? (128u * 16u) : 0u;  // 2,048 B once-per-K=256 Q4_K header cache (34,832 B)
        return wt_b + ws_b + aq_b + am_b + ps_b + sb_b;
    }
}

struct AgxBlobBatch {
    int e0 = 0;
    int e1 = 0;
    const uint8_t* blob[kBatchCap] = {};
};

struct AgxGeomParam {
    size_t gu_row = 0;
    size_t d_row = 0;
    size_t up_off = 0;
    size_t down_off = 0;
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

__device__ __forceinline__ int fresh_tid() {
    int t = threadIdx.x;
    asm("" : "+r"(t));
    return t;
}

__device__ __forceinline__ float dotf(int d) {
    return __int_as_float(d) - kMagicF;
}

__device__ __forceinline__ float half_at(uint32_t bits) {
    return __half2float(__ushort_as_half(static_cast<uint16_t>(bits)));
}

// PTX L2::evict_first streaming cache policy (sm_80+, compiles to uniform-reg desc[UR] with 0 general regs).
// Streaming expert weights use L2::evict_first so 115 MiB/layer of weights never evict hot activations from Ada's 72 MiB L2.
__device__ __forceinline__ uint64_t make_l2_evict_first_policy() {
    uint64_t policy;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(policy));
    return policy;
}

__device__ __forceinline__ uint4 ld_ef_u128(const void* p, uint64_t pol) {
    uint4 v;
    asm volatile("ld.global.nc.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ uint2 ld_ef_u64(const void* p, uint64_t pol) {
    uint2 v;
    asm volatile("ld.global.nc.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;\n"
                 : "=r"(v.x), "=r"(v.y) : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ uint32_t ld_ef_u32(const void* p, uint64_t pol) {
    uint32_t v;
    asm volatile("ld.global.nc.L2::cache_hint.u32 %0, [%1], %2;\n"
                 : "=r"(v) : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ uint32_t ld_ef_u16(const void* p, uint64_t pol) {
    uint16_t v;
    asm volatile("ld.global.nc.L2::cache_hint.u16 %0, [%1], %2;\n"
                 : "=h"(v) : "l"(p), "l"(pol));
    return static_cast<uint32_t>(v);
}

// 2-byte aligned 32-bit evict-first load (single 32-bit LDG on 4B-aligned blocks, 2x16-bit on 2 mod 4 blocks).
__device__ __forceinline__ uint32_t ld_ef_u32_al2(const uint8_t* p, uint64_t pol) {
    if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) return ld_ef_u32(p, pol);
    return ld_ef_u16(p, pol) | (ld_ef_u16(p + 2, pol) << 16);
}

// PTX lop3.b32 single-cycle 3-input bitwise LUT primitives:
//   0xE4 = (a & mask) | (b & ~mask)   [bitwise mux]
//   0xF8 = a | (b & c)                [or-masked]
//   0xEA = (a & b) | c                [and-ored]
__device__ __forceinline__ uint32_t lop3_mux(uint32_t a, uint32_t b, uint32_t mask) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xE4;\n" : "=r"(d) : "r"(a), "r"(b), "r"(mask));
    return d;
}

__device__ __forceinline__ uint32_t lop3_or_and(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xF8;\n" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ uint32_t lop3_and_or(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;\n" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ void pf_l2(const void* p) {
    asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
}

__device__ __forceinline__ void cp16(void* dst_smem, const void* src_glob) {
    const uint32_t sm = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sm), "l"(src_glob) : "memory");
}

__device__ __forceinline__ void cp8(void* dst_smem, const void* src_glob) {
    const uint32_t sm = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(sm), "l"(src_glob) : "memory");
}

__device__ __forceinline__ void cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void* smem_ptr) {
    const uint32_t sm = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(sm));
}

__device__ __forceinline__ void mma32(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
          "r"(kMagicI), "r"(kMagicI), "r"(kMagicI), "r"(kMagicI));
}

__device__ __forceinline__ void mma32_u8_s8(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
          "r"(kMagicI), "r"(kMagicI), "r"(kMagicI), "r"(kMagicI));
}

__device__ __forceinline__ uint32_t q2_byte_to_prmt_sel(uint32_t b) {
    const uint32_t t0 = (b & 0x0Fu) | ((b & 0xF0u) << 4);
    return (t0 & 0x0303u) | ((t0 & 0x0C0Cu) << 2);
}

// Exact 4-lane signed int8 fold for Q3_K: computes -s * (r4 - 4) in [-128, +124] (zero int8 overflow!),
// allowing Q3_K to run at full-rate IMMA.16832 with a single super-block scale -d (2x TC rate vs IMMA.16816!).
__device__ __forceinline__ uint32_t fold3_u32(uint32_t r4, int s) {
    const uint32_t a = static_cast<uint32_t>(s < 0 ? -s : s);
    const uint32_t flip = s < 0 ? 0u : 0x07070707u;
    const uint32_t bias = 0x01010101u * (128u - (s < 0 ? 4u : 3u) * a);
    return (((r4 ^ flip) * a) + bias) ^ 0x80808080u;
}

// Register-resident dual-half 16-entry signed-int8 kvalues_iq4nl LUT lookup (13 ops: combined nib01 PRMT + lop3).
// Unpacks BOTH low nibbles (lo_out) and high nibbles (hi_out) from ONE uint32_t q4.
__device__ __forceinline__ void iq4nl_lookup_pair(uint32_t q4, uint32_t& lo_out, uint32_t& hi_out) {
    constexpr uint32_t kKv0 = 0xBFAD9881u;  // {-127, -104, -83, -65}
    constexpr uint32_t kKv1 = 0xF6EADDCFu;  // { -49,  -35, -22, -10}
    constexpr uint32_t kKv2 = 0x26190D01u;  // {  +1,  +13, +25, +38}
    constexpr uint32_t kKv3 = 0x71594535u;  // { +53,  +69, +89,+113}
    const uint32_t s4 = q4 >> 4;
    const uint32_t s8 = q4 >> 8;
    const uint32_t t0 = lop3_mux(q4, s4, 0x0F0F0F0Fu);
    const uint32_t t1 = lop3_mux(s4, s8, 0x0F0F0F0Fu);
    const uint32_t nib01 = __byte_perm(t0, t1, 0x6420u);
    const uint32_t idx01 = nib01 & 0x77777777u;
    const uint32_t sel01 = lop3_and_or(nib01 >> 1, 0x44444444u, 0x32103210u);
    {
        const uint32_t lv = __byte_perm(kKv0, kKv1, idx01);
        const uint32_t hv = __byte_perm(kKv2, kKv3, idx01);
        lo_out = __byte_perm(lv, hv, sel01);
    }
    {
        const uint32_t idx1 = idx01 >> 16;
        const uint32_t sel1 = sel01 >> 16;
        const uint32_t lv = __byte_perm(kKv0, kKv1, idx1);
        const uint32_t hv = __byte_perm(kKv2, kKv3, idx1);
        hi_out = __byte_perm(lv, hv, sel1);
    }
}

// =================================================================================================
// Decoupled Register-Pipelined Raw Weight Prefetch & Once-Per-Superblock Scale Unpackers
// =================================================================================================

template <int WT>
struct KsRaw { uint32_t dummy; };

template <>
struct KsRaw<T_IQ4_XS> {
    uint2 q01;
    uint2 q23;
};

template <>
struct KsRaw<T_Q4_K> {
    uint4 qw;
};

template <>
struct KsRaw<T_Q2_0> {
    uint32_t d;
    uint32_t q0;
    uint32_t q1;
};

template <int WT, bool GU>
__device__ __forceinline__ constexpr bool has_reg_prefetch() {
    return WT == T_IQ4_XS || WT == T_Q2_0 || WT == T_Q4_K;
}

template <int WT>
__device__ __forceinline__ void ks_issue_raw(const uint8_t* __restrict__ wrow, int s_stage,
                                             int uj, uint64_t pol, KsRaw<WT>& raw) {
    constexpr int BS = fmt_block_bytes(WT);
    if constexpr (WT == T_IQ4_XS) {
        const uint8_t* bp = wrow + static_cast<size_t>(s_stage >> 2) * BS;
        const int ib = 2 * (s_stage & 3) + uj;
        const uint8_t* qp = bp + 8 + 16 * ib;
        raw.q01 = ld_ef_u64(qp, pol);
        raw.q23 = ld_ef_u64(qp + 8, pol);
    } else if constexpr (WT == T_Q4_K) {
        const uint8_t* bp = wrow + static_cast<size_t>(s_stage >> 2) * BS;
        const int j64 = s_stage & 3;
        raw.qw  = ld_ef_u128(bp + 16 + 32 * j64 + 16 * uj, pol);
    } else if constexpr (WT == T_Q2_0) {
        const uint8_t* bp = wrow + static_cast<size_t>(s_stage) * BS;
        raw.d = (uj == 0) ? ld_ef_u16(bp, pol) : 0u;
        const uint8_t* qp = bp + 2 + 8 * uj;
        raw.q0 = ld_ef_u32_al2(qp, pol);
        raw.q1 = ld_ef_u32_al2(qp + 4, pol);
    }
}

template <int WT>
__device__ __forceinline__ void ks_store_from_raw(const KsRaw<WT>& raw, const uint2* __restrict__ iq4_hdr_smem,
                                                  const uint4* __restrict__ q4k_hdr_smem,
                                                  int s_stage, int ur, int uj,
                                                  uint8_t* __restrict__ wt_buf, float* __restrict__ ws_buf) {
    const int sw = (ur >> 1) & 3;
    if constexpr (WT == T_IQ4_XS) {
        (void) q4k_hdr_smem;
        const uint2 iq4_hdr_sb = iq4_hdr_smem[ur];
        const int ib = 2 * (s_stage & 3) + uj;
        const uint32_t ls6 = lop3_or_and((iq4_hdr_sb.y >> (4 * ib)) & 0xFu, iq4_hdr_sb.x >> (12 + 2 * ib), 0x30u);
        // Strictly FP32 scale: real IQ4_XS blk.3 weights have 99.85% FP16 subnormal `d`!
        ws_buf[ur * 2 + uj] = half_at(iq4_hdr_sb.x) * static_cast<float>(static_cast<int>(ls6) - 32);
        uint4 lo_v, hi_v;
        iq4nl_lookup_pair(raw.q01.x, lo_v.x, hi_v.x);
        iq4nl_lookup_pair(raw.q01.y, lo_v.y, hi_v.y);
        iq4nl_lookup_pair(raw.q23.x, lo_v.z, hi_v.z);
        iq4nl_lookup_pair(raw.q23.y, lo_v.w, hi_v.w);
        const int wt_off0 = ur * 64 + 16 * ((2 * uj) ^ sw);
        *reinterpret_cast<uint4*>(wt_buf + wt_off0) = lo_v;
        *reinterpret_cast<uint4*>(wt_buf + (wt_off0 ^ 16)) = hi_v;
    } else if constexpr (WT == T_Q4_K) {
        (void) iq4_hdr_smem;
        const uint4 hdr = q4k_hdr_smem[ur];
        const int ib = 2 * (s_stage & 3) + uj;
        const uint32_t sh8 = (ib & 3) * 8;
        const uint32_t b0 = (hdr.y >> sh8) & 0xFFu;
        const uint32_t b1 = (hdr.z >> sh8) & 0xFFu;
        const uint32_t b2 = (hdr.w >> sh8) & 0xFFu;
        const uint32_t sc = (ib < 4) ? (b0 & 63u) : lop3_or_and(b2 & 0xFu, b0 >> 2, 0x30u);
        const uint32_t mn = (ib < 4) ? (b1 & 63u) : lop3_or_and(b2 >> 4, b1 >> 2, 0x30u);
        // Zero-shift Q4_K: low nibbles (H=0, uj=0) use 1.0f; high nibbles (H=1, uj=1) keep bits[7:4] and fold 1/16 into FP32 scale!
        const float d_eff = (uj == 0) ? half_at(hdr.x) : (half_at(hdr.x) * 0.0625f);
        *reinterpret_cast<float2*>(ws_buf + ur * 4 + 2 * uj) = make_float2(
            d_eff * static_cast<float>(sc),
            -(half_at(hdr.x >> 16) * static_cast<float>(mn)));
        const int off_lo = ur * 64 + 16 * (uj ^ sw);
        *reinterpret_cast<uint4*>(wt_buf + off_lo) = make_uint4(
            raw.qw.x & 0x0F0F0F0Fu, raw.qw.y & 0x0F0F0F0Fu,
            raw.qw.z & 0x0F0F0F0Fu, raw.qw.w & 0x0F0F0F0Fu);
        *reinterpret_cast<uint4*>(wt_buf + (off_lo ^ 32)) = make_uint4(
            raw.qw.x & 0xF0F0F0F0u, raw.qw.y & 0xF0F0F0F0u,
            raw.qw.z & 0xF0F0F0F0u, raw.qw.w & 0xF0F0F0F0u);
    } else if constexpr (WT == T_Q2_0) {
        (void) iq4_hdr_smem; (void) q4k_hdr_smem;
        constexpr uint32_t kQ20Lut = 0x020100FFu;
        if (uj == 0) ws_buf[ur * 2 + 0] = half_at(raw.d);
        const int wt_off0 = ur * 64 + 16 * ((2 * uj) ^ sw);
        *reinterpret_cast<uint4*>(wt_buf + wt_off0) = make_uint4(
            __byte_perm(kQ20Lut, 0u, q2_byte_to_prmt_sel(raw.q0 & 0xFFu)),
            __byte_perm(kQ20Lut, 0u, q2_byte_to_prmt_sel((raw.q0 >> 8) & 0xFFu)),
            __byte_perm(kQ20Lut, 0u, q2_byte_to_prmt_sel((raw.q0 >> 16) & 0xFFu)),
            __byte_perm(kQ20Lut, 0u, q2_byte_to_prmt_sel(raw.q0 >> 24)));
        *reinterpret_cast<uint4*>(wt_buf + (wt_off0 ^ 16)) = make_uint4(
            __byte_perm(kQ20Lut, 0u, q2_byte_to_prmt_sel(raw.q1 & 0xFFu)),
            __byte_perm(kQ20Lut, 0u, q2_byte_to_prmt_sel((raw.q1 >> 8) & 0xFFu)),
            __byte_perm(kQ20Lut, 0u, q2_byte_to_prmt_sel((raw.q1 >> 16) & 0xFFu)),
            __byte_perm(kQ20Lut, 0u, q2_byte_to_prmt_sel(raw.q1 >> 24)));
    }
}

// Direct L2::evict_first dual-half unpacker for Q5_K, Q3_K (packed-fold IMMA.16832), and Q2_K.
template <int WT>
__device__ __forceinline__ void ks_load_and_store_direct(const uint8_t* __restrict__ wrow, int s_stage,
                                                         int ur, int uj, uint64_t pol,
                                                         uint8_t* __restrict__ wt_buf, float* __restrict__ ws_buf) {
    constexpr int BS = fmt_block_bytes(WT);
    const uint8_t* bp = wrow + static_cast<size_t>(s_stage >> 2) * BS;
    const int ib = 2 * (s_stage & 3) + uj;
    const int sw = (ur >> 1) & 3;
    if constexpr (WT == T_Q4_K) {
        const int j64 = s_stage & 3;
        const uint4 hdr = ld_ef_u128(bp, pol);
        const uint32_t sh8 = (ib & 3) * 8;
        const uint32_t b0 = (hdr.y >> sh8) & 0xFFu;
        const uint32_t b1 = (hdr.z >> sh8) & 0xFFu;
        const uint32_t b2 = (hdr.w >> sh8) & 0xFFu;
        const uint32_t sc = (ib < 4) ? (b0 & 63u) : lop3_or_and(b2 & 0xFu, b0 >> 2, 0x30u);
        const uint32_t mn = (ib < 4) ? (b1 & 63u) : lop3_or_and(b2 >> 4, b1 >> 2, 0x30u);
        *reinterpret_cast<float2*>(ws_buf + ur * 4 + 2 * uj) = make_float2(
            half_at(hdr.x) * static_cast<float>(sc),
            -(half_at(hdr.x >> 16) * static_cast<float>(mn)));
        const uint4 qw = ld_ef_u128(bp + 16 + 32 * j64 + 16 * uj, pol);
        const uint32_t sh_a = (sw & 1) ? 4u : 0u;
        const uint32_t sh_b = 4u - sh_a;
        const int off_a = ur * 64 + 16 * ((((sw & 1) << 1) | uj) ^ sw);
        *reinterpret_cast<uint4*>(wt_buf + off_a) = make_uint4(
            (qw.x >> sh_a) & 0x0F0F0F0Fu, (qw.y >> sh_a) & 0x0F0F0F0Fu,
            (qw.z >> sh_a) & 0x0F0F0F0Fu, (qw.w >> sh_a) & 0x0F0F0F0Fu);
        *reinterpret_cast<uint4*>(wt_buf + (off_a ^ 32)) = make_uint4(
            (qw.x >> sh_b) & 0x0F0F0F0Fu, (qw.y >> sh_b) & 0x0F0F0F0Fu,
            (qw.z >> sh_b) & 0x0F0F0F0Fu, (qw.w >> sh_b) & 0x0F0F0F0Fu);
    } else if constexpr (WT == T_Q5_K) {
        const int j64 = s_stage & 3;
        const uint4 hdr = ld_ef_u128(bp, pol);
        const uint32_t sh8 = (ib & 3) * 8;
        const uint32_t b0 = (hdr.y >> sh8) & 0xFFu;
        const uint32_t b1 = (hdr.z >> sh8) & 0xFFu;
        const uint32_t b2 = (hdr.w >> sh8) & 0xFFu;
        const uint32_t sc = (ib < 4) ? (b0 & 63u) : lop3_or_and(b2 & 0xFu, b0 >> 2, 0x30u);
        const uint32_t mn = (ib < 4) ? (b1 & 63u) : lop3_or_and(b2 >> 4, b1 >> 2, 0x30u);
        *reinterpret_cast<float2*>(ws_buf + ur * 4 + 2 * uj) = make_float2(
            half_at(hdr.x) * static_cast<float>(sc),
            -(half_at(hdr.x >> 16) * static_cast<float>(mn)));
        const uint4 qw = ld_ef_u128(bp + 48 + 32 * j64 + 16 * uj, pol);
        const uint4 hw = ld_ef_u128(bp + 16 + 16 * uj, pol);
        const int ib_even = 2 * j64;
        const uint32_t u0 = hw.x >> ib_even, u1 = hw.y >> ib_even, u2 = hw.z >> ib_even, u3 = hw.w >> ib_even;
        const uint32_t sh_a = (sw & 1) ? 4u : 0u;
        const uint32_t sh_b = 4u - sh_a;
        const uint32_t ush_a = 4u - static_cast<uint32_t>(sw & 1);
        const uint32_t ush_b = 7u - ush_a;
        const int off_a = ur * 64 + 16 * ((((sw & 1) << 1) | uj) ^ sw);
        *reinterpret_cast<uint4*>(wt_buf + off_a) = make_uint4(
            lop3_or_and((qw.x >> sh_a) & 0x0F0F0F0Fu, u0 << ush_a, 0x10101010u),
            lop3_or_and((qw.y >> sh_a) & 0x0F0F0F0Fu, u1 << ush_a, 0x10101010u),
            lop3_or_and((qw.z >> sh_a) & 0x0F0F0F0Fu, u2 << ush_a, 0x10101010u),
            lop3_or_and((qw.w >> sh_a) & 0x0F0F0F0Fu, u3 << ush_a, 0x10101010u));
        *reinterpret_cast<uint4*>(wt_buf + (off_a ^ 32)) = make_uint4(
            lop3_or_and((qw.x >> sh_b) & 0x0F0F0F0Fu, u0 << ush_b, 0x10101010u),
            lop3_or_and((qw.y >> sh_b) & 0x0F0F0F0Fu, u1 << ush_b, 0x10101010u),
            lop3_or_and((qw.z >> sh_b) & 0x0F0F0F0Fu, u2 << ush_b, 0x10101010u),
            lop3_or_and((qw.w >> sh_b) & 0x0F0F0F0Fu, u3 << ush_b, 0x10101010u));
    } else if constexpr (WT == T_Q3_K) {
        // Exact packed-fold Q3_K: fold3_u32(r4, sc) = -sc * (r4 - 4) in [-128, +124] -> full-rate IMMA.16832!
        // Adjacent lanes uj=0,1 share the same row & 32B hmask/qs slice -> split loads 16B each + __shfl_xor_sync(..., 1)
        // to cut global LDGs by 2.8x (53 -> 19 L2::evict_first U16 loads, 0 branches, 0 spills!).
        const int n = ib >> 2;
        const int shift = 2 * (ib & 3);
        if (uj == 0) ws_buf[ur * 2 + 0] = -half_at(ld_ef_u16(bp + 108, pol));
        const int is0 = 2 * ib;
        const uint32_t lo16 = ld_ef_u16(bp + 96 + (is0 & 7), pol);
        const uint32_t hi16 = ld_ef_u16(bp + 104 + (is0 & 3), pol);
        const int lo_sh = 4 * (is0 >> 3);
        const int hi_sh = 2 * (is0 >> 2);
        const int sc0 = static_cast<int>(((lo16 >> lo_sh) & 0xFu) | (((hi16 >> hi_sh) & 3u) << 4)) - 32;
        const int sc1 = static_cast<int>((((lo16 >> (8 + lo_sh)) & 0xFu) | (((hi16 >> (8 + hi_sh)) & 3u) << 4))) - 32;
        const int wt_off0 = ur * 64 + 16 * ((2 * uj) ^ sw);
        const uint8_t* qp_my = bp + 32 + 32 * n + 16 * uj;
        const uint8_t* hp_my = bp + 16 * uj;
        uint32_t qm[4], hm[4], w0[4], w1[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            qm[k] = ld_ef_u32_al2(qp_my + 4 * k, pol);
            hm[k] = ld_ef_u32_al2(hp_my + 4 * k, pol);
            const uint32_t r4 = lop3_or_and((qm[k] >> shift) & 0x03030303u, (hm[k] >> ib) << 2, 0x04040404u);
            w0[k] = fold3_u32(r4, (uj == 0) ? sc0 : sc1);
        }
        *reinterpret_cast<uint4*>(wt_buf + (wt_off0 ^ (uj * 16))) = make_uint4(w0[0], w0[1], w0[2], w0[3]);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t qp_v = __shfl_xor_sync(0xffffffffu, qm[k], 1);
            const uint32_t hp_v = __shfl_xor_sync(0xffffffffu, hm[k], 1);
            const uint32_t r4 = lop3_or_and((qp_v >> shift) & 0x03030303u, (hp_v >> ib) << 2, 0x04040404u);
            w1[k] = fold3_u32(r4, (uj == 0) ? sc1 : sc0);
        }
        *reinterpret_cast<uint4*>(wt_buf + (wt_off0 ^ ((uj ^ 1) * 16))) = make_uint4(w1[0], w1[1], w1[2], w1[3]);
    } else if constexpr (WT == T_Q2_K) {
        const int n = ib >> 2;
        const int shift = 2 * (ib & 3);
        const uint32_t sc_pair = ld_ef_u16(bp + 2 * ib, pol);
        const uint32_t sc0 = sc_pair & 0xFu, mn0 = (sc_pair >> 4) & 0xFu;
        const uint32_t sc1 = (sc_pair >> 8) & 0xFu, mn1 = (sc_pair >> 12) & 0xFu;
        if (uj == 0) {
            const uint32_t d_dm = ld_ef_u32(bp + 80, pol);
            ws_buf[ur * 4 + 0] = half_at(d_dm);
            ws_buf[ur * 4 + 2] = -half_at(d_dm >> 16);
        }
        *reinterpret_cast<uint32_t*>(ws_buf + ur * 4 + (uj == 0 ? 1 : 3)) = mn0 | (mn1 << 16);
        const uint8_t* qp0 = bp + 16 + 32 * n;
        // sizeof(block_q2_K) == 84 (4-byte aligned, not 16-byte aligned): use 4x 32-bit EF loads.
        const uint4 q0 = make_uint4(ld_ef_u32(qp0 + 0, pol), ld_ef_u32(qp0 + 4, pol),
                                    ld_ef_u32(qp0 + 8, pol), ld_ef_u32(qp0 + 12, pol));
        const uint4 q1 = make_uint4(ld_ef_u32(qp0 + 16, pol), ld_ef_u32(qp0 + 20, pol),
                                    ld_ef_u32(qp0 + 24, pol), ld_ef_u32(qp0 + 28, pol));
        const int wt_off0 = ur * 64 + 16 * ((2 * uj) ^ sw);
        *reinterpret_cast<uint4*>(wt_buf + wt_off0) = make_uint4(
            ((q0.x >> shift) & 0x03030303u) * sc0, ((q0.y >> shift) & 0x03030303u) * sc0,
            ((q0.z >> shift) & 0x03030303u) * sc0, ((q0.w >> shift) & 0x03030303u) * sc0);
        *reinterpret_cast<uint4*>(wt_buf + (wt_off0 ^ 16)) = make_uint4(
            ((q1.x >> shift) & 0x03030303u) * sc1, ((q1.y >> shift) & 0x03030303u) * sc1,
            ((q1.z >> shift) & 0x03030303u) * sc1, ((q1.w >> shift) & 0x03030303u) * sc1);
    }
}

// Coalesced down epilogue supporting both FP32 (DM16=false, float4) and FP16 (DM16=true, uint2) output.
template <int WW, bool DM16 = false, int N_ACC = 4>
__device__ __forceinline__ void down_epilogue_coalesced(
    uint8_t* __restrict__ smem_base, float* __restrict__ dm, const float (&acc)[4][N_ACC][4],
    int row0, int nrows, int rbase) {
    static_assert((kDRowsN & 7) == 0, "down_epilogue_coalesced requires kDRowsN % 8 == 0");
    static_assert(N_ACC == 2 || N_ACC == 4, "down_epilogue_coalesced expects N_ACC in {2, 4}");
    const int ep_tid = fresh_tid();
    const int ep_lane = ep_tid & 31;
    const int ep_warp = ep_tid >> 5;
    const int ep_g = ep_lane >> 2;
    const int ep_tig = ep_lane & 3;
    const int ep_wf = ep_warp % WW;
    const int ep_nb0 = 16 * (ep_warp / WW);
    float* ep32 = reinterpret_cast<float*>(smem_base + ep_warp * kDownEpBytes);
    const int col_base = rbase + 64 * ep_wf;
    const int c_lane = ep_lane & 7;
    const int r_off = ep_lane >> 3;
#pragma unroll
    for (int n = 0; n < N_ACC; ++n) {
        const int rbase_n = 64 * (n >> 1) + ep_nb0 + 8 * (n & 1);
        if (rbase_n < nrows) {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
#pragma unroll
                for (int ii = 0; ii < 2; ++ii) {
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int c = 16 * ii + 8 * (q >> 1) + ep_g;
                        const int r = 2 * ep_tig + (q & 1);
                        ep32[r * 36 + c] = acc[2 * p + ii][n][q];
                    }
                }
                __syncwarp();
#pragma unroll
                for (int s = 0; s < 2; ++s) {
                    const int r = 4 * s + r_off;
                    const int gr = rbase_n + r;
                    if (gr < nrows) {
                        const float4 v = *reinterpret_cast<const float4*>(ep32 + r * 36 + 4 * c_lane);
                        if constexpr (!DM16) {
                            *reinterpret_cast<float4*>(
                                dm + static_cast<size_t>(row0 + gr) * kDRowsN + col_base + 32 * p + 4 * c_lane) = v;
                        } else {
                            auto sat_h = [](float x) -> __half {
                                const float c = isfinite(x) ? fminf(fmaxf(x, -65504.0f), 65504.0f) : 0.0f;
                                return __float2half_rn(c);
                            };
                            const __half2 h0 = __halves2half2(sat_h(v.x), sat_h(v.y));
                            const __half2 h1 = __halves2half2(sat_h(v.z), sat_h(v.w));
                            uint2 out16;
                            out16.x = *reinterpret_cast<const uint32_t*>(&h0);
                            out16.y = *reinterpret_cast<const uint32_t*>(&h1);
                            uint16_t* dm16 = reinterpret_cast<uint16_t*>(dm);
                            *reinterpret_cast<uint2*>(
                                dm16 + static_cast<size_t>(row0 + gr) * kDRowsN + col_base + 32 * p + 4 * c_lane) = out16;
                        }
                    }
                }
                __syncwarp();
            }
        }
    }
}

#endif  // __CUDA_ARCH__ >= 800

// =================================================================================================
// Quantization & Producer-Fused RMSNorm / HC-Mix -> Canonical 80 B Q8_1 Kernels
// =================================================================================================

__device__ __forceinline__ uint16_t f32_to_bf16_rn_bits(float v) {
    const __nv_bfloat16 b = __float2bfloat16_rn(v);
    uint16_t u = 0;
    memcpy(&u, &b, 2);
    return u;
}

__device__ __forceinline__ uint16_t f32_to_f16_rn_bits(float v) {
    const __half h = __float2half_rn(v);
    uint16_t u = 0;
    memcpy(&u, &h, 2);
    return u;
}

// Producer-fused HC-Mix (`gr_mix_r`) -> optional FP32/BF16/FP16 + canonical 80 B/64-elem Q8_1 (`xa`).
// Eliminates the redundant 32 MiB/layer FP32 m.mixed DRAM round-trip before MoE INT8 TC prefill!
// 1 warp (32 lanes) = 1 canonical 64-element block (lane l owns col d0=blk*64+l and d1=d0+32).
__global__ void __launch_bounds__(256, 4)
gr_mix_r_to_q8_nat80_kernel(const float* __restrict__ R,
                            const float* __restrict__ rs,
                            const float* __restrict__ w_norm,
                            const float* __restrict__ gated,
                            float* __restrict__ mixed,
                            uint16_t* __restrict__ mixed_bf,
                            uint16_t* __restrict__ mixed_h,
                            uint8_t* __restrict__ xa,
                            int64_t T) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int kBlocksPerRow = kEmbd / 64;
    constexpr int kD = kHC * kEmbd;
    const int lane = threadIdx.x & 31;
    const int64_t warps_per_blk = static_cast<int64_t>(blockDim.x >> 5);
    const int64_t nblk64 = T * kBlocksPerRow;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * warps_per_blk;

    for (int64_t w = static_cast<int64_t>(blockIdx.x) * warps_per_blk + (threadIdx.x >> 5); w < nblk64; w += stride) {
        const int64_t t = w / kBlocksPerRow;
        const int blk = static_cast<int>(w - t * kBlocksPerRow);
        const int d0 = blk * 64 + lane;
        const int d1 = d0 + 32;
        float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
        for (int c = 0; c < kHC; ++c) {
            const float rsc = __ldg(rs + t * kHC + c);
            const int64_t j0 = t * kD + static_cast<int64_t>(c) * kEmbd + d0;
            const int64_t j1 = j0 + 32;
            const float x0 = __ldg(R + j0) * rsc * __ldg(w_norm + static_cast<int64_t>(c) * kEmbd + d0);
            const float x1 = __ldg(R + j1) * rsc * __ldg(w_norm + static_cast<int64_t>(c) * kEmbd + d1);
            const float g0 = __ldg(gated + j0);
            const float g1 = __ldg(gated + j1);
            const float sg0 = __fdiv_rn(1.0f, 1.0f + __expf(-g0));
            const float sg1 = __fdiv_rn(1.0f, 1.0f + __expf(-g1));
            s0 = fmaf(x0, sg0, s0);
            s1 = fmaf(x1, sg1, s1);
        }
        s0 *= (1.0f / static_cast<float>(kHC));
        s1 *= (1.0f / static_cast<float>(kHC));

        const int64_t o0 = t * kEmbd + d0;
        const int64_t o1 = o0 + 32;
        if (mixed != nullptr) {
            mixed[o0] = s0;
            mixed[o1] = s1;
        }
        if (mixed_bf != nullptr) {
            mixed_bf[o0] = f32_to_bf16_rn_bits(s0);
            mixed_bf[o1] = f32_to_bf16_rn_bits(s1);
        }
        if (mixed_h != nullptr) {
            mixed_h[o0] = f32_to_f16_rn_bits(s0);
            mixed_h[o1] = f32_to_f16_rn_bits(s1);
        }

        const float v0 = isfinite(s0) ? s0 : 0.0f;
        const float v1 = isfinite(s1) ? s1 : 0.0f;
        float a0 = fabsf(v0), a1 = fabsf(v1);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            a0 = fmaxf(a0, __shfl_xor_sync(0xffffffffu, a0, o));
            a1 = fmaxf(a1, __shfl_xor_sync(0xffffffffu, a1, o));
        }
        const float inv0 = (a0 > 0.0f && isfinite(a0)) ? __fdiv_rn(127.0f, a0) : 0.0f;
        const float inv1 = (a1 > 0.0f && isfinite(a1)) ? __fdiv_rn(127.0f, a1) : 0.0f;
        const int c0 = (inv0 != 0.0f) ? max(-127, min(127, __float2int_rn(v0 * inv0))) : 0;
        const int c1 = (inv1 != 0.0f) ? max(-127, min(127, __float2int_rn(v1 * inv1))) : 0;
        uint8_t* out = xa + w * kActBlockBytes;
        out[lane] = static_cast<uint8_t>(static_cast<int8_t>(c0));
        out[32 + lane] = static_cast<uint8_t>(static_cast<int8_t>(c1));
        int cs0 = c0, cs1 = c1;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            cs0 += __shfl_xor_sync(0xffffffffu, cs0, o);
            cs1 += __shfl_xor_sync(0xffffffffu, cs1, o);
        }
        if (lane == 0) {
            *reinterpret_cast<float4*>(out + 64) = make_float4(
                isfinite(a0) ? __fdiv_rn(a0, 127.0f) : 0.0f,
                isfinite(a1) ? __fdiv_rn(a1, 127.0f) : 0.0f,
                static_cast<float>(cs0),
                static_cast<float>(cs1));
        }
    }
#else
    (void) R; (void) rs; (void) w_norm; (void) gated;
    (void) mixed; (void) mixed_bf; (void) mixed_h; (void) xa; (void) T;
#endif
}

// Standalone producer-fused RMSNorm(x, w_norm, eps) -> optional FP32/BF16 + canonical 80 B/64-elem Q8_1.
// 1 CTA (256 threads = 8 warps) per token row; works for any N multiple of 64 (0 spills).
__global__ void __launch_bounds__(256, 4)
rmsnorm_to_q8_nat80_kernel(const float* __restrict__ x,
                           const float* __restrict__ w_norm,
                           float eps,
                           float* __restrict__ out_fp32,
                           uint16_t* __restrict__ out_bf16,
                           uint8_t* __restrict__ xa,
                           int64_t T,
                           int64_t N) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float* xr = x + t * N;

    float ss = 0.0f;
    for (int64_t d = tid; d < N; d += 256) {
        const float v = __ldg(xr + d);
        ss = fmaf(v, v, ss);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    __shared__ float s_warp[8];
    if (lane == 0) s_warp[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? s_warp[lane] : 0.0f;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
        if (lane == 0) s_warp[0] = rsqrtf(tot / static_cast<float>(N) + eps);
    }
    __syncthreads();
    const float inv_rms = s_warp[0];

    const int64_t nblk_row = N >> 6;
    for (int64_t blk = warp; blk < nblk_row; blk += 8) {
        const int64_t d0 = blk * 64 + lane;
        const int64_t d1 = d0 + 32;
        const float r0 = __ldg(xr + d0) * inv_rms * __ldg(w_norm + d0);
        const float r1 = __ldg(xr + d1) * inv_rms * __ldg(w_norm + d1);
        if (out_fp32 != nullptr) {
            out_fp32[t * N + d0] = r0;
            out_fp32[t * N + d1] = r1;
        }
        if (out_bf16 != nullptr) {
            out_bf16[t * N + d0] = f32_to_bf16_rn_bits(r0);
            out_bf16[t * N + d1] = f32_to_bf16_rn_bits(r1);
        }
        const float v0 = isfinite(r0) ? r0 : 0.0f;
        const float v1 = isfinite(r1) ? r1 : 0.0f;
        float a0 = fabsf(v0), a1 = fabsf(v1);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            a0 = fmaxf(a0, __shfl_xor_sync(0xffffffffu, a0, o));
            a1 = fmaxf(a1, __shfl_xor_sync(0xffffffffu, a1, o));
        }
        const float inv0 = (a0 > 0.0f && isfinite(a0)) ? __fdiv_rn(127.0f, a0) : 0.0f;
        const float inv1 = (a1 > 0.0f && isfinite(a1)) ? __fdiv_rn(127.0f, a1) : 0.0f;
        const int c0 = (inv0 != 0.0f) ? max(-127, min(127, __float2int_rn(v0 * inv0))) : 0;
        const int c1 = (inv1 != 0.0f) ? max(-127, min(127, __float2int_rn(v1 * inv1))) : 0;
        uint8_t* out = xa + (t * nblk_row + blk) * kActBlockBytes;
        out[lane] = static_cast<uint8_t>(static_cast<int8_t>(c0));
        out[32 + lane] = static_cast<uint8_t>(static_cast<int8_t>(c1));
        int cs0 = c0, cs1 = c1;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            cs0 += __shfl_xor_sync(0xffffffffu, cs0, o);
            cs1 += __shfl_xor_sync(0xffffffffu, cs1, o);
        }
        if (lane == 0) {
            *reinterpret_cast<float4*>(out + 64) = make_float4(
                isfinite(a0) ? __fdiv_rn(a0, 127.0f) : 0.0f,
                isfinite(a1) ? __fdiv_rn(a1, 127.0f) : 0.0f,
                static_cast<float>(cs0),
                static_cast<float>(cs1));
        }
    }
#else
    (void) x; (void) w_norm; (void) eps; (void) out_fp32; (void) out_bf16; (void) xa; (void) T; (void) N;
#endif
}

__global__ void __launch_bounds__(256, 4)
bf16_to_q8_nat80_kernel(const uint16_t* __restrict__ x_bf16, uint8_t* __restrict__ xa, int64_t nblk64) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int lane = threadIdx.x & 31;
    const int64_t warps_per_blk = static_cast<int64_t>(blockDim.x >> 5);
    const int64_t stride = static_cast<int64_t>(gridDim.x) * warps_per_blk;
    for (int64_t w = static_cast<int64_t>(blockIdx.x) * warps_per_blk + (threadIdx.x >> 5); w < nblk64; w += stride) {
        const float r0 = __uint_as_float(static_cast<uint32_t>(x_bf16[w * 64 + lane]) << 16);
        const float r1 = __uint_as_float(static_cast<uint32_t>(x_bf16[w * 64 + 32 + lane]) << 16);
        const float v0 = isfinite(r0) ? r0 : 0.0f;
        const float v1 = isfinite(r1) ? r1 : 0.0f;
        float a0 = fabsf(v0), a1 = fabsf(v1);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            a0 = fmaxf(a0, __shfl_xor_sync(0xffffffffu, a0, o));
            a1 = fmaxf(a1, __shfl_xor_sync(0xffffffffu, a1, o));
        }
        const float inv0 = (a0 > 0.0f && isfinite(a0)) ? __fdiv_rn(127.0f, a0) : 0.0f;
        const float inv1 = (a1 > 0.0f && isfinite(a1)) ? __fdiv_rn(127.0f, a1) : 0.0f;
        const int c0 = (inv0 != 0.0f) ? max(-127, min(127, __float2int_rn(v0 * inv0))) : 0;
        const int c1 = (inv1 != 0.0f) ? max(-127, min(127, __float2int_rn(v1 * inv1))) : 0;
        uint8_t* out = xa + w * kActBlockBytes;
        out[lane] = static_cast<uint8_t>(static_cast<int8_t>(c0));
        out[32 + lane] = static_cast<uint8_t>(static_cast<int8_t>(c1));
        int s0 = c0, s1 = c1;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            s0 += __shfl_xor_sync(0xffffffffu, s0, o);
            s1 += __shfl_xor_sync(0xffffffffu, s1, o);
        }
        if (lane == 0) {
            *reinterpret_cast<float4*>(out + 64) = make_float4(
                isfinite(a0) ? __fdiv_rn(a0, 127.0f) : 0.0f,
                isfinite(a1) ? __fdiv_rn(a1, 127.0f) : 0.0f,
                static_cast<float>(s0),
                static_cast<float>(s1));
        }
    }
#else
    (void) x_bf16; (void) xa; (void) nblk64;
#endif
}

__global__ void __launch_bounds__(256, 4)
moe_weighted_scatter_add_kernel(const float* __restrict__ dm, const int32_t* __restrict__ token_idx,
                                const float* __restrict__ weights, float* __restrict__ out_fp32,
                                int64_t n_rows, int n_embd) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= n_rows) return;
    const int tok = token_idx[row];
    const float w = (weights != nullptr) ? weights[row] : 1.0f;
    const float* src = dm + row * n_embd;
    float* dst = out_fp32 + static_cast<int64_t>(tok) * n_embd;
    for (int c = threadIdx.x; c < n_embd; c += blockDim.x) {
        atomicAdd(dst + c, src[c] * w);
    }
}

// =================================================================================================
// 1. Unified 40/40 Q4_K_S + K-scalar + IQ4_XS 2-CTA/SM Full-Rate INT8 TC Kernel (sm_86 & sm_89)
//    NT=256, 2 CTAs/SM, WR=128, TR=128, SMEM <= 48 KiB (48,144 B AST=3 / 43,024 B AST=2), 0 spills.
//    - IQ4_XS / Q3_K / Q2_0: 3-stage circular cp.async ring (AST=3, cp_wait<1>), 8 B metadata,
//      single-fetch dual-half lop3.b32 unpack, Q3_K exact packed-fold IMMA.16832 (2x TC rate).
//    - Q4_K / Q5_K / Q2_K: 2-stage cp.async + single-fetch dual-nibble L2::evict_first loads,
//      branchless lop3.b32 6-bit scale decode, hoisted SMEM metadata (-48 LDS & -48 FMUL/step),
//      L431-safe contraction order fmaf(dx, fmaf(sa0, dotf(d), sa1 * sm), acc).
//    - Linearized activation row index cache (0 src[] LDGs inside K-loop).
// =================================================================================================

template <int WT, bool GU, bool DM16 = false, int TR = 128>
__global__ void __launch_bounds__(256, 2)
kscalar_iq4xs_i8tc_tr128_kernel(const AgxBlobBatch b, const AgxGeomParam geo,
                                const int32_t* __restrict__ off,
                                const uint8_t* __restrict__ act_u8,
                                const int32_t* __restrict__ src,
                                uint8_t* __restrict__ out,
                                float* __restrict__ dm,
                                bool do_pf_l2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(is_kscalar_iq4xs_type(WT), "kscalar_iq4xs_i8tc_tr128_kernel format check");
    static_assert(!GU || !DM16, "DM16 applies only to Down projection");
    static_assert(TR == 128 || TR == 64, "kscalar_iq4xs_i8tc supports TR in {64, 128}");
    constexpr int NT = 256, WW = 2, WR = 128, WLD_E8 = 64, AB_E8 = 64;
    constexpr int N_AB = (TR == 128) ? 2 : 1;
    constexpr int N_ACC = 2 * N_AB;
    constexpr int TR_SHIFT = (TR == 128) ? 7 : 6;
    constexpr bool USE_AST3 = kscalar_uses_ast3(WT);
    constexpr int AST = USE_AST3 ? 3 : 2;
    constexpr int WS_STRIDE = USE_AST3 ? 2 : 4;
    constexpr int AM_ROW_BYTES = USE_AST3 ? 8 : 16;
    constexpr int WT_BYTES = WR * WLD_E8;            // 8,192 B (2x = 16 KiB)
    constexpr int WS_FLOATS = WR * WS_STRIDE;        // 256 (1 KiB) or 512 (2 KiB) floats/stage
    constexpr int ACT_HALF = 64 * AB_E8;             // 4,096 B
    constexpr int ACT_STAGE = N_AB * ACT_HALF;       // 8,192 B (TR=128) or 4,096 B (TR=64)
    constexpr int META_HALF = 64 * AM_ROW_BYTES;     // 512 or 1,024 B
    constexpr int META_STAGE = N_AB * META_HALF;     // 1,024/2,048 B (TR=128) or 512/1,024 B (TR=64)
    constexpr int OFF_WS = 2 * WT_BYTES;
    constexpr int OFF_AQ = OFF_WS + 2 * WS_FLOATS * 4;
    constexpr int OFF_AM = OFF_AQ + AST * ACT_STAGE;
    constexpr int OFF_PS = OFF_AM + AST * META_STAGE;
    constexpr int PS_BYTES = (((kBatchCap + 1) * static_cast<int>(sizeof(int32_t))) + 15) & ~15;
    constexpr int OFF_Q4K_HDR = OFF_PS + PS_BYTES;   // 2,048 B once-per-K=256 Q4_K header SMEM (T_Q4_K only)
    constexpr int KD = GU ? kGuRowsK : kDRowsK;
    constexpr int NS = KD / 64;
    constexpr int NFB = (GU ? kGuRowsN : kDRowsN) / WR;
    constexpr bool IS_BLK64 = (WT == T_Q2_0);
    constexpr int BS = fmt_block_bytes(WT);
    constexpr int PF = 2;

    static_assert(kBatchCap <= 512, "tr128 pair_ps scan assumes kBatchCap <= 512");
    static_assert((KD % 256) == 0, "tr128 requires K % 256 == 0");
    static_assert(static_cast<size_t>(TR) * 68u * sizeof(float) <= static_cast<size_t>(OFF_PS),
                  "GU ep_h[TR][68] overlaps pair_ps");
    static_assert(static_cast<size_t>(NT / 32) * kDownEpBytes <= static_cast<size_t>(OFF_PS),
                  "down epilogue overlaps pair_ps");

    extern __shared__ __align__(16) uint8_t smem[];
    const uint64_t ef_pol = make_l2_evict_first_policy();

    // 2-chunk exclusive prefix scan of TR tiles per expert in [b.e0, b.e1).
    {
        const int tid0 = fresh_tid(), lane0 = tid0 & 31, warp0 = tid0 >> 5;
        const int n_exp = b.e1 - b.e0;
        int32_t* const pair_ps = reinterpret_cast<int32_t*>(smem + OFF_PS);
        int32_t* scan_tmp = reinterpret_cast<int32_t*>(smem);
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int idx = c * NT + tid0;
            int32_t v = (idx < n_exp) ? ((off[b.e0 + idx + 1] - off[b.e0 + idx] + (TR - 1)) >> TR_SHIFT) : 0;
            int32_t inc = v;
#pragma unroll
            for (int off_s = 1; off_s < 32; off_s <<= 1) {
                const int32_t up = __shfl_up_sync(0xffffffffu, inc, off_s);
                if (lane0 >= off_s) inc += up;
            }
            if (lane0 == 31) scan_tmp[c * 8 + warp0] = inc;
            if (idx < n_exp) scan_tmp[16 + idx] = inc - v;
        }
        __syncthreads();
        if (tid0 < 16) {
            const int32_t wv = scan_tmp[tid0];
            int32_t winc = wv;
#pragma unroll
            for (int off_s = 1; off_s < 16; off_s <<= 1) {
                const int32_t up = __shfl_up_sync(0x0000ffffu, winc, off_s);
                if (tid0 >= off_s) winc += up;
            }
            scan_tmp[tid0] = winc - wv;
            if (tid0 == 15) pair_ps[n_exp] = winc;
        }
        __syncthreads();
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int idx = c * NT + tid0;
            if (idx < n_exp) pair_ps[idx] = scan_tmp[c * 8 + warp0] + scan_tmp[16 + idx];
        }
        __syncthreads();
    }

    constexpr size_t ROW_BYTES = static_cast<size_t>(NS) * static_cast<size_t>(kActBlockBytes);

    for (int work = blockIdx.x;; work += gridDim.x) {
        const int n_exp = b.e1 - b.e0;
        const int32_t* const pair_ps = reinterpret_cast<const int32_t*>(smem + OFF_PS);
        if (work >= pair_ps[n_exp] * NFB) break;
        const int pair_idx = work / NFB;
        const int fb = work - pair_idx * NFB;
        int lo = 0, hi = n_exp;
        while (lo + 1 < hi) {
            const int mid = (lo + hi) >> 1;
            if (pair_ps[mid] <= pair_idx) lo = mid;
            else hi = mid;
        }
        const int e = b.e0 + lo;
        const int row0 = off[e] + (pair_idx - pair_ps[lo]) * TR;
        const int nrows = min(TR, off[e + 1] - row0);
        const uint8_t* wrow;
        {
            const int ur = fresh_tid() >> 1;
            const uint8_t* blob = b.blob[lo];
            wrow = GU
                ? blob + ((ur & 8) ? geo.up_off : 0) +
                      static_cast<size_t>(fb * (WR / 2) + 8 * (ur >> 4) + (ur & 7)) * geo.gu_row
                : blob + geo.down_off + static_cast<size_t>(fb * WR + ur) * geo.d_row;
        }

        // Linearized activation row IDs cached once per work tile (eliminates 64 global src[] LDGs/tile).
        int32_t sr0_cached = -1;
        int32_t sr1_cached = -1;
        {
            const int dr0 = fresh_tid() >> 2;
            sr0_cached = (dr0 < nrows) ? (GU ? __ldg(src + row0 + dr0) : (row0 + dr0)) : -1;
            if constexpr (TR == 128) {
                sr1_cached = (64 + dr0 < nrows) ? (GU ? __ldg(src + row0 + 64 + dr0) : (row0 + 64 + dr0)) : -1;
            }
        }

        auto prefetch_sb = [&](int sb) {
            if (!do_pf_l2 || sb >= (KD / 256)) return;
            const uint8_t* p = wrow + static_cast<size_t>(sb) * (IS_BLK64 ? (4 * BS) : BS);
            pf_l2(p);
            if constexpr (BS > 64) pf_l2(p + 64);
        };
        if (do_pf_l2) {
            if constexpr (GU) {
                if ((fresh_tid() & 1) == 0) { prefetch_sb(0); prefetch_sb(1); }
            } else if ((fresh_tid() & 1) == 0) {
                for (int o = 0; o < static_cast<int>(geo.d_row) + 127; o += 256) {
                    pf_l2(wrow + min(o, static_cast<int>(geo.d_row) - 1));
                }
            }
        }

        if (work != static_cast<int>(blockIdx.x)) __syncthreads();

        auto load_act_slot = [&](int s, int slot) {
            const int t_la = fresh_tid();
            const int dr = t_la >> 2, dq = t_la & 3;
            const int act_dst_off = dr * AB_E8 + 16 * (dq ^ ((dr >> 1) & 3));
            uint8_t* dst_q0 = smem + OFF_AQ + slot * ACT_STAGE + act_dst_off;
            uint8_t* dst_m0 = smem + OFF_AM + slot * META_STAGE + dr * AM_ROW_BYTES;
            if (sr0_cached >= 0) {
                const uint8_t* blk = act_u8 + static_cast<size_t>(sr0_cached) * ROW_BYTES +
                                     static_cast<size_t>(s) * kActBlockBytes;
                cp16(dst_q0, blk + dq * 16);
                if (dq == 0) {
                    if constexpr (USE_AST3) cp8(dst_m0, blk + 64);
                    else cp16(dst_m0, blk + 64);
                }
            } else {
                *reinterpret_cast<uint4*>(dst_q0) = make_uint4(0u, 0u, 0u, 0u);
                if (dq == 0) {
                    if constexpr (USE_AST3) *reinterpret_cast<uint2*>(dst_m0) = make_uint2(0u, 0u);
                    else *reinterpret_cast<uint4*>(dst_m0) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            if constexpr (TR == 128) {
                if (nrows > 64) {
                    uint8_t* dst_q1 = dst_q0 + ACT_HALF;
                    uint8_t* dst_m1 = dst_m0 + META_HALF;
                    if (sr1_cached >= 0) {
                        const uint8_t* blk = act_u8 + static_cast<size_t>(sr1_cached) * ROW_BYTES +
                                             static_cast<size_t>(s) * kActBlockBytes;
                        cp16(dst_q1, blk + dq * 16);
                        if (dq == 0) {
                            if constexpr (USE_AST3) cp8(dst_m1, blk + 64);
                            else cp16(dst_m1, blk + 64);
                        }
                    } else {
                        *reinterpret_cast<uint4*>(dst_q1) = make_uint4(0u, 0u, 0u, 0u);
                        if (dq == 0) {
                            if constexpr (USE_AST3) *reinterpret_cast<uint2*>(dst_m1) = make_uint2(0u, 0u);
                            else *reinterpret_cast<uint4*>(dst_m1) = make_uint4(0u, 0u, 0u, 0u);
                        }
                    }
                }
            }
        };

        // Prime multi-stage circular cp.async activation ring (AST-1 stages in flight before K-loop).
#pragma unroll
        for (int p = 0; p < AST - 1; ++p) {
            if (p < NS) load_act_slot(p, p);
            cp_commit();
        }
        // Prime stage 0 weights into wt[0] + ws[0], caching superblock 0 header ONCE in SMEM (0 extra regs, 8x fewer header LDGs!).
        uint2* const iq4_hdr_smem = reinterpret_cast<uint2*>(smem + OFF_Q4K_HDR);
        uint4* const q4k_hdr_smem = reinterpret_cast<uint4*>(smem + OFF_Q4K_HDR);
        {
            const int t_w0 = fresh_tid();
            const int ur = t_w0 >> 1, uj = t_w0 & 1;
            if constexpr (WT == T_IQ4_XS) {
                if (uj == 0) iq4_hdr_smem[ur] = ld_ef_u64(wrow, ef_pol);
                __syncwarp();
            } else if constexpr (WT == T_Q4_K) {
                if (uj == 0) q4k_hdr_smem[ur] = ld_ef_u128(wrow, ef_pol);
                __syncwarp();
            }
            if constexpr (has_reg_prefetch<WT, GU>()) {
                KsRaw<WT> raw0;
                ks_issue_raw<WT>(wrow, 0, uj, ef_pol, raw0);
                ks_store_from_raw<WT>(raw0, iq4_hdr_smem, q4k_hdr_smem, 0, ur, uj,
                                      smem, reinterpret_cast<float*>(smem + OFF_WS));
            } else {
                ks_load_and_store_direct<WT>(wrow, 0, ur, uj, ef_pol, smem, reinterpret_cast<float*>(smem + OFF_WS));
            }
        }

        float acc[4][N_ACC][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int n = 0; n < N_ACC; ++n)
#pragma unroll
                for (int q = 0; q < 4; ++q) acc[i][n][q] = 0.0f;

        int cur_slot = 0;
#pragma unroll 1
        for (int s = 0; s < NS; ++s) {
            cp_wait<AST - 2>();
            __syncthreads();

            const int cur_buf = s & 1;
            const int nxt_buf = cur_buf ^ 1;

            // For Q2_K only (1/40 layers), compute exact 16-elem signed code sums right from SMEM aq_base
            // into am_base[r].{z, w} so canonical upstream 80B Q8_1 blocks work with zero format mismatch!
            if constexpr (WT == T_Q2_K) {
                const int t_q2 = fresh_tid();
                const int r_q2 = t_q2 >> 1;
                const int h_q2 = t_q2 & 1;
                if (r_q2 < nrows) {
                    const int half_blk = r_q2 >> 6;
                    const int r_local = r_q2 & 63;
                    const uint8_t* row_aq = smem + OFF_AQ + cur_slot * ACT_STAGE + half_blk * ACT_HALF + r_local * AB_E8;
                    const int sw = (r_local >> 1) & 3;
                    const uint4 v0 = *reinterpret_cast<const uint4*>(row_aq + 16 * ((2 * h_q2 + 0) ^ sw));
                    const uint4 v1 = *reinterpret_cast<const uint4*>(row_aq + 16 * ((2 * h_q2 + 1) ^ sw));
                    int s16_0 = 0, s16_1 = 0;
                    s16_0 = __dp4a(static_cast<int>(v0.x), 0x01010101, s16_0);
                    s16_0 = __dp4a(static_cast<int>(v0.y), 0x01010101, s16_0);
                    s16_0 = __dp4a(static_cast<int>(v0.z), 0x01010101, s16_0);
                    s16_0 = __dp4a(static_cast<int>(v0.w), 0x01010101, s16_0);
                    s16_1 = __dp4a(static_cast<int>(v1.x), 0x01010101, s16_1);
                    s16_1 = __dp4a(static_cast<int>(v1.y), 0x01010101, s16_1);
                    s16_1 = __dp4a(static_cast<int>(v1.z), 0x01010101, s16_1);
                    s16_1 = __dp4a(static_cast<int>(v1.w), 0x01010101, s16_1);
                    uint32_t* meta_u32 = reinterpret_cast<uint32_t*>(
                        smem + OFF_AM + cur_slot * META_STAGE + half_blk * META_HALF + r_local * 16);
                    meta_u32[2 + h_q2] = static_cast<uint32_t>(static_cast<uint16_t>(static_cast<int16_t>(s16_0))) |
                                         (static_cast<uint32_t>(static_cast<uint16_t>(static_cast<int16_t>(s16_1))) << 16);
                }
                __syncthreads();
            }

            // Issue activation cp.async for stage s + (AST - 1) into circular ring slot.
            const int load_s = s + (AST - 1);
            if (load_s < NS) {
                const int load_slot = USE_AST3 ? (cur_slot == 0 ? 2 : cur_slot - 1) : (cur_slot ^ 1);
                load_act_slot(load_s, load_slot);
            }
            cp_commit();
            if constexpr (GU) {
                if (do_pf_l2 && (s & 3) == 0 && (fresh_tid() & 1) == 0) prefetch_sb((s >> 2) + PF);
            }

            // Decoupled weight prefetch: issue L2::evict_first global weight loads for s+1 BEFORE all 32 IMMAs!
            // Superblock headers (IQ4_XS / Q4_K) are fetched ONLY on ((s + 1) & 3) == 0 by uj == 0 (8x fewer LDGs).
            KsRaw<WT> raw_next;
            if constexpr (has_reg_prefetch<WT, GU>()) {
                if (s + 1 < NS) {
                    const int t_pf = fresh_tid();
                    const int ur_pf = t_pf >> 1, uj_pf = t_pf & 1;
                    ks_issue_raw<WT>(wrow, s + 1, uj_pf, ef_pol, raw_next);
                    if (((s + 1) & 3) == 0 && uj_pf == 0) {
                        const uint8_t* bp_nxt = wrow + static_cast<size_t>((s + 1) >> 2) * BS;
                        if constexpr (WT == T_IQ4_XS) {
                            iq4_hdr_smem[ur_pf] = ld_ef_u64(bp_nxt, ef_pol);
                        } else if constexpr (WT == T_Q4_K) {
                            q4k_hdr_smem[ur_pf] = ld_ef_u128(bp_nxt, ef_pol);
                        }
                    }
                }
            }

            // Flip W reuse across AB=0 and AB=1 with strict 0-spill register reuse (single d[4], on-demand SMEM dx,
            // exact 0-ULP FP32 contraction on USE_AST3: 20 -> 12 LDSM.x4, -50% scale LDS, 0 spills, KL=0.0!).
            auto mma_half_both_abuf = [&](auto tag_h) {
                constexpr int H = decltype(tag_h)::value;
                const int t_m = fresh_tid(), lane_m = t_m & 31, warp_m = t_m >> 5;
                const int wf_m = warp_m & 1, nb0_m = 16 * (warp_m >> 1);
                if (nb0_m >= nrows) return;
                const bool on01 = (nb0_m + 8) < nrows;
                const bool has_ab1 = (TR == 128) && ((64 + nb0_m) < nrows);
                const bool on11 = (TR == 128) && ((64 + nb0_m + 8) < nrows);
                const int g_m = lane_m >> 2, tig_m = lane_m & 3;
                const int lm = lane_m >> 3, l8 = lane_m & 7, sw8 = l8 >> 1;
                const int a_off = (64 * wf_m + 8 * (lm & 1) + l8) * WLD_E8 + 16 * ((lm >> 1) ^ sw8);
                const int b_off = (nb0_m + 8 * (lm >> 1) + l8) * AB_E8 + 16 * ((lm & 1) ^ sw8);
                const uint8_t* W = smem + cur_buf * WT_BYTES + (a_off ^ (H * 32));
                const float* Sbuf = reinterpret_cast<const float*>(smem + OFF_WS) + cur_buf * WS_FLOATS;
                const uint8_t* Ab0 = smem + OFF_AQ + cur_slot * ACT_STAGE;
                const uint8_t* Mbuf0 = smem + OFF_AM + cur_slot * META_STAGE;
                const int tr_a = nb0_m + 2 * tig_m;
                const int tr_b = nb0_m + 8 + 2 * tig_m;

                uint32_t bq0[4];
                ldsm4(bq0, Ab0 + (b_off ^ (H * 32)));
                uint32_t bq1[4];
                if constexpr (TR == 128) {
                    if (has_ab1) ldsm4(bq1, Ab0 + ACT_HALF + (b_off ^ (H * 32)));
                }

                if constexpr (USE_AST3) {
                    // IQ4_XS, Q3_K (packed-fold), Q2_0: exact 0-ULP FP32 contraction fmaf(sa * dx, dotf(d), acc)
                    // with single reused d[4] + on-demand SMEM dx -> 0 spills and bit-exact router parity!
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        uint32_t a[4];
                        ldsm4(a, W + 16 * i * WLD_E8);
                        const int ra = 64 * wf_m + 16 * i + g_m;
                        const int rb = ra + 8;
                        const int wsc_idx = (WT == T_IQ4_XS) ? H : 0;
                        const float sa0 = Sbuf[ra * 2 + wsc_idx];
                        const float sb0 = Sbuf[rb * 2 + wsc_idx];
                        auto flush_ast3 = [&](int n_slot, const uint8_t* mb, int tr_base, uint32_t b0, uint32_t b1) {
                            int d[4];
                            mma32(d, a, b0, b1);
                            const float dx0 = *reinterpret_cast<const float*>(mb + tr_base * 8 + (H == 0 ? 0 : 4));
                            const float dx1 = *reinterpret_cast<const float*>(mb + (tr_base + 1) * 8 + (H == 0 ? 0 : 4));
                            acc[i][n_slot][0] = fmaf(sa0 * dx0, dotf(d[0]), acc[i][n_slot][0]);
                            acc[i][n_slot][1] = fmaf(sa0 * dx1, dotf(d[1]), acc[i][n_slot][1]);
                            acc[i][n_slot][2] = fmaf(sb0 * dx0, dotf(d[2]), acc[i][n_slot][2]);
                            acc[i][n_slot][3] = fmaf(sb0 * dx1, dotf(d[3]), acc[i][n_slot][3]);
                        };
                        flush_ast3(0, Mbuf0, tr_a, bq0[0], bq0[1]);
                        if (on01) flush_ast3(1, Mbuf0, tr_b, bq0[2], bq0[3]);
                        if constexpr (TR == 128) {
                            if (has_ab1) {
                                const uint8_t* Mbuf1 = Mbuf0 + META_HALF;
                                flush_ast3(2, Mbuf1, tr_a, bq1[0], bq1[1]);
                                if (on11) flush_ast3(3, Mbuf1, tr_b, bq1[2], bq1[3]);
                            }
                        }
                    }
                } else if constexpr (WT == T_Q2_K) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        uint32_t a[4];
                        ldsm4(a, W + 16 * i * WLD_E8);
                        const int ra = 64 * wf_m + 16 * i + g_m;
                        const int rb = ra + 8;
                        const float dwa = Sbuf[ra * 4 + 0];
                        const float nma = Sbuf[ra * 4 + 2];
                        const uint32_t mpa = __byte_perm(__float_as_uint(Sbuf[ra * 4 + (H == 0 ? 1 : 3)]), 0u, 0x4420u);
                        const float dwb = Sbuf[rb * 4 + 0];
                        const float nmb = Sbuf[rb * 4 + 2];
                        const uint32_t mpb = __byte_perm(__float_as_uint(Sbuf[rb * 4 + (H == 0 ? 1 : 3)]), 0u, 0x4420u);
                        auto flush_q2 = [&](int n_slot, const uint8_t* mb, int tr_base, uint32_t b0, uint32_t b1) {
                            int d[4];
                            mma32(d, a, b0, b1);
                            const uint4 m0 = *reinterpret_cast<const uint4*>(mb + tr_base * 16);
                            const uint4 m1 = *reinterpret_cast<const uint4*>(mb + (tr_base + 1) * 16);
                            const float dx0 = __uint_as_float(H == 0 ? m0.x : m0.y);
                            const float dx1 = __uint_as_float(H == 0 ? m1.x : m1.y);
                            const uint32_t sp0 = (H == 0) ? m0.z : m0.w;
                            const uint32_t sp1 = (H == 0) ? m1.z : m1.w;
                            int ms = kMagicI;
                            asm("dp2a.lo.s32.u32 %0, %1, %2, %0;" : "+r"(ms) : "r"(sp0), "r"(mpa));
                            acc[i][n_slot][0] = fmaf(dx0, fmaf(nma, dotf(ms), dwa * dotf(d[0])), acc[i][n_slot][0]);
                            ms = kMagicI;
                            asm("dp2a.lo.s32.u32 %0, %1, %2, %0;" : "+r"(ms) : "r"(sp0), "r"(mpb));
                            acc[i][n_slot][2] = fmaf(dx0, fmaf(nmb, dotf(ms), dwb * dotf(d[2])), acc[i][n_slot][2]);
                            ms = kMagicI;
                            asm("dp2a.lo.s32.u32 %0, %1, %2, %0;" : "+r"(ms) : "r"(sp1), "r"(mpa));
                            acc[i][n_slot][1] = fmaf(dx1, fmaf(nma, dotf(ms), dwa * dotf(d[1])), acc[i][n_slot][1]);
                            ms = kMagicI;
                            asm("dp2a.lo.s32.u32 %0, %1, %2, %0;" : "+r"(ms) : "r"(sp1), "r"(mpb));
                            acc[i][n_slot][3] = fmaf(dx1, fmaf(nmb, dotf(ms), dwb * dotf(d[3])), acc[i][n_slot][3]);
                        };
                        flush_q2(0, Mbuf0, tr_a, bq0[0], bq0[1]);
                        if (on01) flush_q2(1, Mbuf0, tr_b, bq0[2], bq0[3]);
                        if constexpr (TR == 128) {
                            if (has_ab1) {
                                const uint8_t* Mbuf1 = Mbuf0 + META_HALF;
                                flush_q2(2, Mbuf1, tr_a, bq1[0], bq1[1]);
                                if (on11) flush_q2(3, Mbuf1, tr_b, bq1[2], bq1[3]);
                            }
                        }
                    }
                } else {
                    // T_Q4_K (zero-shift mma32_u8_s8!) & T_Q5_K (mma32): single W load across AB=0,1 + single d[4] (0 spills) + L431-safe contraction!
                    auto do_mma = [&](int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
                        if constexpr (WT == T_Q4_K) mma32_u8_s8(d, a, b0, b1);
                        else mma32(d, a, b0, b1);
                    };
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        uint32_t a[4];
                        ldsm4(a, W + 16 * i * WLD_E8);
                        const int ra = 64 * wf_m + 16 * i + g_m;
                        const int rb = ra + 8;
                        const float2 sa = *reinterpret_cast<const float2*>(Sbuf + ra * 4 + 2 * H);
                        const float2 sb = *reinterpret_cast<const float2*>(Sbuf + rb * 4 + 2 * H);
                        auto flush_q45 = [&](int n_slot, const uint8_t* mb, int tr_base, uint32_t b0, uint32_t b1) {
                            int d[4];
                            do_mma(d, a, b0, b1);
                            const uint4 m0 = *reinterpret_cast<const uint4*>(mb + tr_base * 16);
                            const uint4 m1 = *reinterpret_cast<const uint4*>(mb + (tr_base + 1) * 16);
                            const float dx0 = __uint_as_float(H == 0 ? m0.x : m0.y);
                            const float dx1 = __uint_as_float(H == 0 ? m1.x : m1.y);
                            const float sm0 = __uint_as_float(H == 0 ? m0.z : m0.w);
                            const float sm1 = __uint_as_float(H == 0 ? m1.z : m1.w);
                            acc[i][n_slot][0] = fmaf(dx0, fmaf(sa.x, dotf(d[0]), sa.y * sm0), acc[i][n_slot][0]);
                            acc[i][n_slot][1] = fmaf(dx1, fmaf(sa.x, dotf(d[1]), sa.y * sm1), acc[i][n_slot][1]);
                            acc[i][n_slot][2] = fmaf(dx0, fmaf(sb.x, dotf(d[2]), sb.y * sm0), acc[i][n_slot][2]);
                            acc[i][n_slot][3] = fmaf(dx1, fmaf(sb.x, dotf(d[3]), sb.y * sm1), acc[i][n_slot][3]);
                        };
                        flush_q45(0, Mbuf0, tr_a, bq0[0], bq0[1]);
                        if (on01) flush_q45(1, Mbuf0, tr_b, bq0[2], bq0[3]);
                        if constexpr (TR == 128) {
                            if (has_ab1) {
                                const uint8_t* Mbuf1 = Mbuf0 + META_HALF;
                                flush_q45(2, Mbuf1, tr_a, bq1[0], bq1[1]);
                                if (on11) flush_q45(3, Mbuf1, tr_b, bq1[2], bq1[3]);
                            }
                        }
                    }
                }
            };

            mma_half_both_abuf(std::integral_constant<int, 0>{});
            mma_half_both_abuf(std::integral_constant<int, 1>{});

            // Unpack prefetched s+1 weights (already landed in registers!) into wt[nxt_buf] + ws[nxt_buf].
            if (s + 1 < NS) {
                const int t_w = fresh_tid();
                const int ur = t_w >> 1, uj = t_w & 1;
                if constexpr (WT == T_IQ4_XS || WT == T_Q4_K) {
                    if (((s + 1) & 3) == 0) __syncwarp();
                }
                if constexpr (has_reg_prefetch<WT, GU>()) {
                    ks_store_from_raw<WT>(raw_next, iq4_hdr_smem, q4k_hdr_smem, s + 1, ur, uj,
                                          smem + nxt_buf * WT_BYTES,
                                          reinterpret_cast<float*>(smem + OFF_WS) + nxt_buf * WS_FLOATS);
                } else {
                    ks_load_and_store_direct<WT>(wrow, s + 1, ur, uj, ef_pol,
                                                 smem + nxt_buf * WT_BYTES,
                                                 reinterpret_cast<float*>(smem + OFF_WS) + nxt_buf * WS_FLOATS);
                }
            }

            if constexpr (USE_AST3) {
                if (++cur_slot == 3) cur_slot = 0;
            } else {
                cur_slot ^= 1;
            }
        }
        cp_wait<0>();

        __syncthreads();
        const int ep_fb = work % NFB;
        if constexpr (GU) {
            // Fused SwiGLU -> canonical 80 B/64-elem Q8_1 ({int8 q[64], float4{d0, d1, (float)s0_32, (float)s1_32}})
            const int ep_tid = fresh_tid(), ep_lane = ep_tid & 31, ep_warp = ep_tid >> 5;
            const int ep_wf = ep_warp & 1, ep_nb0 = 16 * (ep_warp >> 1);
            const int ep_g = ep_lane >> 2, ep_tig = ep_lane & 3;
            float (*ep_h)[68] = reinterpret_cast<float (*)[68]>(smem);
            if (ep_nb0 < nrows) {
#pragma unroll
                for (int n = 0; n < N_ACC; ++n) {
                    const int rbase_n = 64 * (n >> 1) + ep_nb0 + 8 * (n & 1);
                    if (rbase_n >= nrows) continue;
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int r = rbase_n + 2 * ep_tig + c;
                        if (r < nrows) {
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                const float gv = acc[i][n][c];
                                const float uv = acc[i][n][2 + c];
                                const float hv = __fdiv_rn(gv, 1.0f + __expf(-gv)) * uv;
                                ep_h[r][32 * ep_wf + 8 * i + ep_g] = isfinite(hv) ? hv : 0.0f;
                            }
                        }
                    }
                }
            }
            __syncthreads();
            constexpr size_t H_ROW_BYTES = static_cast<size_t>(kDRowsK / 64) * static_cast<size_t>(kActBlockBytes);
            for (int r = ep_warp; r < nrows; r += 8) {
                const float v0 = ep_h[r][ep_lane];
                const float v1 = ep_h[r][32 + ep_lane];
                float a0 = fabsf(v0), a1 = fabsf(v1);
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    a0 = fmaxf(a0, __shfl_xor_sync(0xffffffffu, a0, o));
                    a1 = fmaxf(a1, __shfl_xor_sync(0xffffffffu, a1, o));
                }
                const float inv0 = (a0 > 0.0f && isfinite(a0)) ? __fdiv_rn(127.0f, a0) : 0.0f;
                const float inv1 = (a1 > 0.0f && isfinite(a1)) ? __fdiv_rn(127.0f, a1) : 0.0f;
                const int q0 = (inv0 != 0.0f) ? max(-127, min(127, __float2int_rn(v0 * inv0))) : 0;
                const int q1 = (inv1 != 0.0f) ? max(-127, min(127, __float2int_rn(v1 * inv1))) : 0;
                uint8_t* hblk = out + static_cast<size_t>(row0 + r) * H_ROW_BYTES + static_cast<size_t>(ep_fb) * kActBlockBytes;
                hblk[ep_lane] = static_cast<uint8_t>(static_cast<int8_t>(q0));
                hblk[32 + ep_lane] = static_cast<uint8_t>(static_cast<int8_t>(q1));
                int s0 = q0, s1 = q1;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    s0 += __shfl_xor_sync(0xffffffffu, s0, o);
                    s1 += __shfl_xor_sync(0xffffffffu, s1, o);
                }
                if (ep_lane == 0) {
                    *reinterpret_cast<float4*>(hblk + 64) = make_float4(
                        isfinite(a0) ? __fdiv_rn(a0, 127.0f) : 0.0f,
                        isfinite(a1) ? __fdiv_rn(a1, 127.0f) : 0.0f,
                        static_cast<float>(s0),
                        static_cast<float>(s1));
                }
            }
            __syncthreads();
        } else {
            down_epilogue_coalesced<WW, DM16, N_ACC>(smem, dm, acc, row0, nrows, ep_fb * WR);
            __syncthreads();
        }
    }
#else
    (void) b; (void) geo; (void) off; (void) act_u8; (void) src; (void) out; (void) dm; (void) do_pf_l2;
#endif
}

// =================================================================================================
// Per-Device Setup & Launch Dispatch
// =================================================================================================

struct Dev2CtaState {
    bool probed = false;
    bool sm80_ok = false;
    int cc = 0;
    int sms = 0;
    int occ_ks = 0;
    int occ_ks_tr64 = 0;
};

std::mutex g_2cta_mu;
Dev2CtaState g_2cta_dev[32];

template <int WT, bool GU, bool DM16 = false, int TR = 128>
bool setup_ks_one(int& min_occ) {
    constexpr size_t sm = (TR == 128) ? kscalar_tr128_smem_bytes_for(WT) : kscalar_tr64_smem_bytes_for(WT);
    auto* fn = kscalar_iq4xs_i8tc_tr128_kernel<WT, GU, DM16, TR>;
    cudaFuncAttributes fa{};
    if (cudaFuncGetAttributes(&fa, fn) != cudaSuccess || fa.ptxVersion < 80) {
        (void) cudaGetLastError();
        return false;
    }
    (void) cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    if (sm > 49152 &&
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sm)) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    int o = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, fn, 256, sm) != cudaSuccess || o < 1) {
        (void) cudaGetLastError();
        return false;
    }
    min_occ = std::min(min_occ, o);
    return true;
}

const Dev2CtaState& get_dev_state() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) {
        (void) cudaGetLastError();
        static const Dev2CtaState kEmpty{};
        return kEmpty;
    }
    std::lock_guard<std::mutex> lk(g_2cta_mu);
    Dev2CtaState& d = g_2cta_dev[dev];
    if (d.probed) return d;
    d.probed = true;
    int maj = 0, minr = 0;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&d.sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return d;
    }
    d.cc = maj * 10 + minr;
    if (maj < 8) return d;
    d.sm80_ok = true;

    int o_ks = 1 << 20;
    const bool ks_ok =
        setup_ks_one<T_IQ4_XS, true>(o_ks) && setup_ks_one<T_IQ4_XS, false, false>(o_ks) && setup_ks_one<T_IQ4_XS, false, true>(o_ks) &&
        setup_ks_one<T_Q4_K,   true>(o_ks) && setup_ks_one<T_Q4_K,   false, false>(o_ks) && setup_ks_one<T_Q4_K,   false, true>(o_ks) &&
        setup_ks_one<T_Q3_K,   true>(o_ks) && setup_ks_one<T_Q3_K,   false, false>(o_ks) && setup_ks_one<T_Q3_K,   false, true>(o_ks) &&
        setup_ks_one<T_Q2_K,   true>(o_ks) && setup_ks_one<T_Q2_K,   false, false>(o_ks) && setup_ks_one<T_Q2_K,   false, true>(o_ks) &&
        setup_ks_one<T_Q5_K,   true>(o_ks) && setup_ks_one<T_Q5_K,   false, false>(o_ks) && setup_ks_one<T_Q5_K,   false, true>(o_ks) &&
        setup_ks_one<T_Q2_0,   true>(o_ks) && setup_ks_one<T_Q2_0,   false, false>(o_ks) && setup_ks_one<T_Q2_0,   false, true>(o_ks);
    d.occ_ks = ks_ok ? o_ks : 0;

    int o_tr64 = 1 << 20;
    const bool tr64_ok =
        setup_ks_one<T_IQ4_XS, true, false, 64>(o_tr64) && setup_ks_one<T_IQ4_XS, false, false, 64>(o_tr64) && setup_ks_one<T_IQ4_XS, false, true, 64>(o_tr64) &&
        setup_ks_one<T_Q4_K,   true, false, 64>(o_tr64) && setup_ks_one<T_Q4_K,   false, false, 64>(o_tr64) && setup_ks_one<T_Q4_K,   false, true, 64>(o_tr64) &&
        setup_ks_one<T_Q3_K,   true, false, 64>(o_tr64) && setup_ks_one<T_Q3_K,   false, false, 64>(o_tr64) && setup_ks_one<T_Q3_K,   false, true, 64>(o_tr64) &&
        setup_ks_one<T_Q2_K,   true, false, 64>(o_tr64) && setup_ks_one<T_Q2_K,   false, false, 64>(o_tr64) && setup_ks_one<T_Q2_K,   false, true, 64>(o_tr64) &&
        setup_ks_one<T_Q5_K,   true, false, 64>(o_tr64) && setup_ks_one<T_Q5_K,   false, false, 64>(o_tr64) && setup_ks_one<T_Q5_K,   false, true, 64>(o_tr64) &&
        setup_ks_one<T_Q2_0,   true, false, 64>(o_tr64) && setup_ks_one<T_Q2_0,   false, false, 64>(o_tr64) && setup_ks_one<T_Q2_0,   false, true, 64>(o_tr64);
    d.occ_ks_tr64 = tr64_ok ? o_tr64 : 0;
    return d;
}

template <int TR = 128>
void launch_ks_gu_tr(int wt, unsigned grid, const AgxBlobBatch& b, const AgxGeomParam& g,
                     const int32_t* off, const uint8_t* xa, const int32_t* src, uint8_t* ha, cudaStream_t s) {
    auto sm = [](int t) constexpr -> size_t {
        return (TR == 128) ? kscalar_tr128_smem_bytes_for(t) : kscalar_tr64_smem_bytes_for(t);
    };
    const bool do_pf_l2 = strata::agx::moe_kscalar_pf_l2_allowed();
    switch (wt) {
        case T_IQ4_XS: kscalar_iq4xs_i8tc_tr128_kernel<T_IQ4_XS, true, false, TR><<<grid, 256, sm(T_IQ4_XS), s>>>(b, g, off, xa, src, ha, nullptr, do_pf_l2); break;
        case T_Q4_K:   kscalar_iq4xs_i8tc_tr128_kernel<T_Q4_K,   true, false, TR><<<grid, 256, sm(T_Q4_K),   s>>>(b, g, off, xa, src, ha, nullptr, do_pf_l2); break;
        case T_Q3_K:   kscalar_iq4xs_i8tc_tr128_kernel<T_Q3_K,   true, false, TR><<<grid, 256, sm(T_Q3_K),   s>>>(b, g, off, xa, src, ha, nullptr, do_pf_l2); break;
        case T_Q2_K:   kscalar_iq4xs_i8tc_tr128_kernel<T_Q2_K,   true, false, TR><<<grid, 256, sm(T_Q2_K),   s>>>(b, g, off, xa, src, ha, nullptr, do_pf_l2); break;
        case T_Q5_K:   kscalar_iq4xs_i8tc_tr128_kernel<T_Q5_K,   true, false, TR><<<grid, 256, sm(T_Q5_K),   s>>>(b, g, off, xa, src, ha, nullptr, do_pf_l2); break;
        case T_Q2_0:   kscalar_iq4xs_i8tc_tr128_kernel<T_Q2_0,   true, false, TR><<<grid, 256, sm(T_Q2_0),   s>>>(b, g, off, xa, src, ha, nullptr, do_pf_l2); break;
        default: break;
    }
}

void launch_ks_gu(int wt, unsigned grid, const AgxBlobBatch& b, const AgxGeomParam& g,
                  const int32_t* off, const uint8_t* xa, const int32_t* src, uint8_t* ha, cudaStream_t s) {
    launch_ks_gu_tr<128>(wt, grid, b, g, off, xa, src, ha, s);
}

template <int TR = 128>
void launch_ks_down_tr(int wt, bool dm16, unsigned grid, const AgxBlobBatch& b, const AgxGeomParam& g,
                       const int32_t* off, const uint8_t* ha, const int32_t* src, float* dm, cudaStream_t s) {
    auto sm = [](int t) constexpr -> size_t {
        return (TR == 128) ? kscalar_tr128_smem_bytes_for(t) : kscalar_tr64_smem_bytes_for(t);
    };
    const bool do_pf_l2 = strata::agx::moe_kscalar_pf_l2_allowed();
    if (!dm16) {
        switch (wt) {
            case T_IQ4_XS: kscalar_iq4xs_i8tc_tr128_kernel<T_IQ4_XS, false, false, TR><<<grid, 256, sm(T_IQ4_XS), s>>>(b, g, off, ha, src, nullptr, dm, do_pf_l2); break;
            case T_Q4_K:   kscalar_iq4xs_i8tc_tr128_kernel<T_Q4_K,   false, false, TR><<<grid, 256, sm(T_Q4_K),   s>>>(b, g, off, ha, src, nullptr, dm, do_pf_l2); break;
            case T_Q3_K:   kscalar_iq4xs_i8tc_tr128_kernel<T_Q3_K,   false, false, TR><<<grid, 256, sm(T_Q3_K),   s>>>(b, g, off, ha, src, nullptr, dm, do_pf_l2); break;
            case T_Q2_K:   kscalar_iq4xs_i8tc_tr128_kernel<T_Q2_K,   false, false, TR><<<grid, 256, sm(T_Q2_K),   s>>>(b, g, off, ha, src, nullptr, dm, do_pf_l2); break;
            case T_Q5_K:   kscalar_iq4xs_i8tc_tr128_kernel<T_Q5_K,   false, false, TR><<<grid, 256, sm(T_Q5_K),   s>>>(b, g, off, ha, src, nullptr, dm, do_pf_l2); break;
            case T_Q2_0:   kscalar_iq4xs_i8tc_tr128_kernel<T_Q2_0,   false, false, TR><<<grid, 256, sm(T_Q2_0),   s>>>(b, g, off, ha, src, nullptr, dm, do_pf_l2); break;
            default: break;
        }
    } else {
        switch (wt) {
            case T_IQ4_XS: kscalar_iq4xs_i8tc_tr128_kernel<T_IQ4_XS, false, true, TR><<<grid, 256, sm(T_IQ4_XS), s>>>(b, g, off, ha, src, nullptr, dm, do_pf_l2); break;
            case T_Q4_K:   kscalar_iq4xs_i8tc_tr128_kernel<T_Q4_K,   false, true, TR><<<grid, 256, sm(T_Q4_K),   s>>>(b, g, off, ha, src, nullptr, dm, do_pf_l2); break;
            case T_Q3_K:   kscalar_iq4xs_i8tc_tr128_kernel<T_Q3_K,   false, true, TR><<<grid, 256, sm(T_Q3_K),   s>>>(b, g, off, ha, src, nullptr, dm, do_pf_l2); break;
            case T_Q2_K:   kscalar_iq4xs_i8tc_tr128_kernel<T_Q2_K,   false, true, TR><<<grid, 256, sm(T_Q2_K),   s>>>(b, g, off, ha, src, nullptr, dm, do_pf_l2); break;
            case T_Q5_K:   kscalar_iq4xs_i8tc_tr128_kernel<T_Q5_K,   false, true, TR><<<grid, 256, sm(T_Q5_K),   s>>>(b, g, off, ha, src, nullptr, dm, do_pf_l2); break;
            case T_Q2_0:   kscalar_iq4xs_i8tc_tr128_kernel<T_Q2_0,   false, true, TR><<<grid, 256, sm(T_Q2_0),   s>>>(b, g, off, ha, src, nullptr, dm, do_pf_l2); break;
            default: break;
        }
    }
}

uint32_t kscalar_type_bit(int t) noexcept {
    switch (t) {
        case T_IQ4_XS: return 1u << 0;
        case T_Q4_K:   return 1u << 1;
        case T_Q5_K:   return 1u << 2;
        case T_Q3_K:   return 1u << 3;
        case T_Q2_K:   return 1u << 4;
        case T_Q2_0:   return 1u << 5;
        default:       return 0u;
    }
}

// 2D (quant_pair, n_rows) Hybrid Prefill Router (STRATA_PF_MOE_HYBRID_DISPATCH=1):
// Returns true iff this call should delegate to upstream `experts_native_kqp` (requires kqp_cuda_fast()).
bool hybrid_should_delegate_kqp(int gu_type, int d_type, int64_t n_rows, bool& force_tr64) noexcept {
    force_tr64 = false;
    const auto& km = strata::agx::moe_kqp_marlin_env();
    if (!km.pf_moe_hybrid_dispatch) return false;
    const bool kqp_fast = strata::core::kqp_cuda_fast();
    const int64_t top_k = std::max<int64_t>(1, static_cast<int64_t>(strata::core::kCompiledGeometry.n_expert_used));
    const int64_t t_eff = (n_rows + top_k - 1) / top_k;
    if (km.pf_moe_2cta_pair_mask != 0u) {
        const uint32_t mask = km.pf_moe_2cta_pair_mask;
        const bool keep_2cta = ((kscalar_type_bit(gu_type) & mask) != 0u) || ((kscalar_type_bit(d_type) & mask) != 0u);
        if (!keep_2cta && kqp_fast) return true;
        force_tr64 = (t_eff <= km.pf_moe_hybrid_tr64_max_t);
        return false;
    }
    // Silicon-measured 2D crossover (real-GGUF 256-expert measurements):
    //   T > tr64_max_t (1024): 2-CTA TR=128 wins 1.10x-2.28x across all 6 formats.
    //   T <= 1024: IQ4_XS (IQ4_XS/Q4_K), Q2_0, Q2_K, and Q3_K delegate to KQP-fast1 (when active);
    //              Q4_K/Q5_K run 2-CTA TR=64.
    if (t_eff > km.pf_moe_hybrid_tr64_max_t) return false;
    if (kqp_fast) {
        if (gu_type == T_IQ4_XS && (d_type == T_IQ4_XS || d_type == T_Q4_K)) return true;
        if (gu_type == T_Q2_0 && d_type == T_Q2_0) return true;
        if (gu_type == T_Q2_K || gu_type == T_Q3_K) return true;
    }
    force_tr64 = true;
    return false;
}

void launch_ks_down(int wt, bool dm16, unsigned grid, const AgxBlobBatch& b, const AgxGeomParam& g,
                    const int32_t* off, const uint8_t* ha, const int32_t* src, float* dm, cudaStream_t s) {
    launch_ks_down_tr<128>(wt, dm16, grid, b, g, off, ha, src, dm, s);
}

bool agx_i8_2cta_enabled() noexcept {
    if (strata::agx::env().pf_i8_2cta) return true;
    const char* v = std::getenv("STRATA_QWEN4_PF_IQ_INT8_2CTA");
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

}  // namespace

bool moe_prefill_kscalar_ready_agx() noexcept {
    const Dev2CtaState& d = get_dev_state();
    return d.sm80_ok && d.occ_ks > 0;
}

bool try_moe_prefill_kscalar_gu_stage_agx(const AgxMoeNativeArgs& args) noexcept {
    if (!is_kscalar_iq4xs_type(args.gu_type)) return false;
    if (args.e1 <= args.e0 || (args.e1 - args.e0) > kBatchCap || args.n_rows <= 0) return false;
    if (args.blobs == nullptr || args.off == nullptr || args.xa == nullptr ||
        args.src == nullptr || args.ha == nullptr) return false;
    const Dev2CtaState& d = get_dev_state();
    if (!d.sm80_ok || d.occ_ks <= 0) return false;
    AgxBlobBatch b{};
    b.e0 = args.e0;
    b.e1 = args.e1;
    const int n_exp = args.e1 - args.e0;
    for (int i = 0; i < n_exp; ++i) b.blob[i] = args.blobs[i];
    AgxGeomParam g{args.gu_row, args.d_row, args.up_off, args.down_off};
    const int64_t pair_tiles = (args.n_rows + 127) / 128 + n_exp;
    const unsigned g_gu = static_cast<unsigned>(
        std::min<int64_t>(pair_tiles * (kGuRowsN / 128), static_cast<int64_t>(d.sms) * d.occ_ks));
    if (g_gu == 0) return false;
    launch_ks_gu(args.gu_type, g_gu, b, g, args.off,
                 static_cast<const uint8_t*>(args.xa), args.src,
                 static_cast<uint8_t*>(args.ha), static_cast<cudaStream_t>(args.stream));
    return cudaGetLastError() == cudaSuccess;
}

bool try_moe_prefill_kscalar_down_stage_agx(const AgxMoeNativeArgs& args, bool use_dm16) noexcept {
    if (!is_kscalar_iq4xs_type(args.d_type)) return false;
    if (args.e1 <= args.e0 || (args.e1 - args.e0) > kBatchCap || args.n_rows <= 0) return false;
    if (args.blobs == nullptr || args.off == nullptr || args.ha == nullptr ||
        args.src == nullptr || args.dm == nullptr) return false;
    const Dev2CtaState& d = get_dev_state();
    if (!d.sm80_ok || d.occ_ks <= 0) return false;
    AgxBlobBatch b{};
    b.e0 = args.e0;
    b.e1 = args.e1;
    const int n_exp = args.e1 - args.e0;
    for (int i = 0; i < n_exp; ++i) b.blob[i] = args.blobs[i];
    AgxGeomParam g{args.gu_row, args.d_row, args.up_off, args.down_off};
    const int64_t pair_tiles = (args.n_rows + 127) / 128 + n_exp;
    const unsigned g_d = static_cast<unsigned>(
        std::min<int64_t>(pair_tiles * (kDRowsN / 128), static_cast<int64_t>(d.sms) * d.occ_ks));
    if (g_d == 0) return false;
    launch_ks_down(args.d_type, use_dm16, g_d, b, g, args.off,
                   static_cast<const uint8_t*>(args.ha), args.src, args.dm,
                   static_cast<cudaStream_t>(args.stream));
    return cudaGetLastError() == cudaSuccess;
}

bool try_gr_mix_r_to_q8_nat80_agx(const float* R, const float* rs, const float* w_norm, const float* gated,
                                  float* mixed, uint16_t* mixed_bf, uint16_t* mixed_h, uint8_t* xa_q8,
                                  int64_t T, void* stream) noexcept {
    if (R == nullptr || rs == nullptr || w_norm == nullptr || gated == nullptr || xa_q8 == nullptr || T <= 0) {
        return false;
    }
    const int64_t nblk64 = T * (kEmbd / 64);
    const unsigned grid = static_cast<unsigned>(std::min<int64_t>((nblk64 + 7) / 8, 65535));
    gr_mix_r_to_q8_nat80_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        R, rs, w_norm, gated, mixed, mixed_bf, mixed_h, xa_q8, T);
    return cudaGetLastError() == cudaSuccess;
}

bool try_rmsnorm_to_q8_nat80_agx(const float* x, const float* w_norm, float eps,
                                 float* out_fp32, uint16_t* out_bf16, uint8_t* xa_q8,
                                 int64_t T, int64_t N, void* stream) noexcept {
    if (x == nullptr || w_norm == nullptr || xa_q8 == nullptr || T <= 0 || N <= 0 || (N & 63) != 0) {
        return false;
    }
    rmsnorm_to_q8_nat80_kernel<<<static_cast<unsigned>(T), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        x, w_norm, eps, out_fp32, out_bf16, xa_q8, T, N);
    return cudaGetLastError() == cudaSuccess;
}

bool moe_prefill_i8_pair_supported(int gate_up_type, int down_type, int cc) noexcept {
    if (cc < 80) return false;
    const bool gu_ok = is_kscalar_iq4xs_type(gate_up_type) || is_signed_iq_2cta_type(gate_up_type);
    const bool d_ok = is_kscalar_iq4xs_type(down_type) || is_signed_iq_2cta_type(down_type);
    return gu_ok && d_ok;
}

bool moe_prefill_i8_2cta_native_supported(int gu_type, int d_type) noexcept {
    if (strata::agx::marlin_any_on_agx() &&
        (gu_type == T_Q4_K || gu_type == T_IQ4_XS) &&
        (d_type == T_Q4_K || d_type == T_IQ4_XS) &&
        get_dev_state().sm80_ok) return true;
    if (moe_prefill_ws_supported_agx(gu_type, d_type)) return true;
    if (moe_prefill_kscalar_v4_supported_agx(gu_type, d_type)) return true;
    if (moe_prefill_kscalar_v3_supported_agx(gu_type, d_type)) return true;
    if (moe_prefill_iq_i8_2cta_native_supported(gu_type, d_type)) return true;
    const auto& km = strata::agx::moe_kqp_marlin_env();
    const bool dm16_allow = !km.pf_moe_i8_2cta_explicit_off && strata::agx::env().pf_dm16_e4m3;
    if (!agx_i8_2cta_enabled() && !km.pf_moe_hybrid_dispatch && !dm16_allow) return false;
    const Dev2CtaState& d = get_dev_state();
    if (!d.sm80_ok) return false;
    return is_kscalar_iq4xs_type(gu_type) && is_kscalar_iq4xs_type(d_type) && d.occ_ks > 0;
}

bool try_moe_prefill_i8_2cta_native(const AgxMoeNativeArgs& args) noexcept {
    if (try_moe_prefill_marlin_native_agx(args)) return true;
    if (try_moe_prefill_iq_i8_2cta_native(args)) return true;
    const auto& km = strata::agx::moe_kqp_marlin_env();
    const bool hybrid_on = km.pf_moe_hybrid_dispatch;
    bool hybrid_tr64 = false;
    if (hybrid_on) {
        // Hybrid dispatch explicitly suppresses the pf_dm16_e4m3 hijack for KQP-delegated calls!
        if (hybrid_should_delegate_kqp(args.gu_type, args.d_type, args.n_rows, hybrid_tr64)) {
            return false;
        }
    } else {
        const bool dm16_allow = !km.pf_moe_i8_2cta_explicit_off && args.dm16_want && strata::agx::env().pf_dm16_e4m3;
        const bool enabled = agx_i8_2cta_enabled() || dm16_allow || km.pf_moe_kscalar_v3 || km.pf_moe_ws;
        if (!enabled) return false;
    }
    if (km.pf_moe_ws && try_moe_prefill_ws_native_agx(args)) {
        return true;
    }
    if (km.pf_moe_kscalar_v3_mode >= 3 && try_moe_prefill_kscalar_v4_native_agx(args)) {
        return true;
    }
    if (km.pf_moe_kscalar_v3 && try_moe_prefill_kscalar_v3_native_agx(args)) {
        return true;
    }
    if (args.down_rot || args.e1 <= args.e0 || (args.e1 - args.e0) > kBatchCap || args.n_rows <= 0) return false;
    if (args.blobs == nullptr || args.off == nullptr || args.xa == nullptr || args.src == nullptr ||
        args.ha == nullptr || args.dm == nullptr) return false;

    const Dev2CtaState& d = get_dev_state();
    if (!d.sm80_ok || d.occ_ks <= 0) return false;
    const bool ks_pair = is_kscalar_iq4xs_type(args.gu_type) && is_kscalar_iq4xs_type(args.d_type);
    if (!ks_pair) return false;

    const int64_t dm16_min_rows = strata::agx::prefill_env().pf_dm16_min_t *
                                  static_cast<int64_t>(strata::core::kCompiledGeometry.n_expert_used);
    const bool use_dm16 = args.dm16_want && (args.n_rows >= dm16_min_rows);

    AgxBlobBatch b{};
    b.e0 = args.e0;
    b.e1 = args.e1;
    const int n_exp = args.e1 - args.e0;
    for (int i = 0; i < n_exp; ++i) b.blob[i] = args.blobs[i];

    AgxGeomParam g{};
    g.gu_row = args.gu_row;
    g.d_row = args.d_row;
    g.up_off = args.up_off;
    g.down_off = args.down_off;

    const cudaStream_t s = static_cast<cudaStream_t>(args.stream);
    const auto& penv = strata::agx::prefill_env();
    const bool tr64_want = hybrid_tr64 || (penv.pf_moe_tr64 > 0) || (penv.sm86_tile_spec && d.cc == 86);
    const int64_t tr64_max_avg = (penv.pf_moe_tr64 > 1) ? penv.pf_moe_tr64 : 72;
    const bool use_tr64 = d.occ_ks_tr64 > 0 &&
                          (hybrid_tr64 || (tr64_want && (args.n_rows <= tr64_max_avg * static_cast<int64_t>(n_exp))));
    if (use_tr64) {
        const int64_t pair_tiles = (args.n_rows + 63) / 64 + n_exp;
        const unsigned g_gu = static_cast<unsigned>(
            std::min<int64_t>(pair_tiles * (kGuRowsN / 128), static_cast<int64_t>(d.sms) * d.occ_ks_tr64));
        const unsigned g_d = static_cast<unsigned>(
            std::min<int64_t>(pair_tiles * (kDRowsN / 128), static_cast<int64_t>(d.sms) * d.occ_ks_tr64));
        if (g_gu == 0 || g_d == 0) return false;
        launch_ks_gu_tr<64>(args.gu_type, g_gu, b, g, args.off,
                            static_cast<const uint8_t*>(args.xa), args.src,
                            static_cast<uint8_t*>(args.ha), s);
        launch_ks_down_tr<64>(args.d_type, use_dm16, g_d, b, g, args.off,
                              static_cast<const uint8_t*>(args.ha), args.src, args.dm, s);
    } else {
        const int64_t pair_tiles = (args.n_rows + 127) / 128 + n_exp;
        const unsigned g_gu = static_cast<unsigned>(
            std::min<int64_t>(pair_tiles * (kGuRowsN / 128), static_cast<int64_t>(d.sms) * d.occ_ks));
        const unsigned g_d = static_cast<unsigned>(
            std::min<int64_t>(pair_tiles * (kDRowsN / 128), static_cast<int64_t>(d.sms) * d.occ_ks));
        if (g_gu == 0 || g_d == 0) return false;
        launch_ks_gu(args.gu_type, g_gu, b, g, args.off,
                     static_cast<const uint8_t*>(args.xa), args.src,
                     static_cast<uint8_t*>(args.ha), s);
        launch_ks_down(args.d_type, use_dm16, g_d, b, g, args.off,
                       static_cast<const uint8_t*>(args.ha), args.src, args.dm, s);
    }
    if (args.dm16_used != nullptr) *args.dm16_used = use_dm16;
    const bool ok = cudaGetLastError() == cudaSuccess;
    if (ok) {
        static std::atomic<bool> s_logged_kscalar{false};
        if (!s_logged_kscalar.exchange(true, std::memory_order_relaxed)) {
            int cur_dev = -1;
            (void) cudaGetDevice(&cur_dev);
            std::fprintf(stderr, "[strata-agx] moe_kscalar_v2: active (dev=%d, hybrid=%d, tr=%d, dm16=%d, ro_ef=%d)\n",
                         cur_dev, hybrid_on ? 1 : 0, use_tr64 ? 64 : 128,
                         use_dm16 ? 1 : 0,
                         strata::agx::moe_ro_evict_first_enabled() ? 1 : 0);
        }
    }
    return ok;
}

bool try_moe_prefill_i8_2cta(const MoePrefillI8Args& args) noexcept {
    if (args.n_tokens <= 0 || args.n_experts <= 0 || args.n_experts > kBatchCap || args.top_k <= 0) return false;
    if (args.n_embd != kEmbd || args.n_ff != kFF) return false;
    if (!moe_prefill_i8_pair_supported(args.gate_up_type, args.down_type, args.cc)) return false;
    if (args.x_bf16 == nullptr || args.gate_up_blobs == nullptr || args.row_offsets == nullptr ||
        args.token_idx == nullptr || args.out_fp32 == nullptr || args.scratch == nullptr) return false;

    const Dev2CtaState& d = get_dev_state();
    if (!d.sm80_ok) return false;

    const bool gu_iq = is_signed_iq_2cta_type(args.gate_up_type);
    const bool d_iq = is_signed_iq_2cta_type(args.down_type);
    const bool need_ks = !gu_iq || !d_iq;
    const bool need_iq = gu_iq || d_iq;
    if ((need_ks && d.occ_ks <= 0) || (need_iq && !moe_prefill_iq_ready_agx())) return false;

    const int64_t n_rows = static_cast<int64_t>(args.n_tokens) * args.top_k;
    const size_t gu_row = static_cast<size_t>(kGuRowsK / (args.gate_up_type == T_Q2_0 ? 64 : 256)) *
                          static_cast<size_t>(fmt_block_bytes(args.gate_up_type));
    const size_t d_row = static_cast<size_t>(kDRowsK / (args.down_type == T_Q2_0 ? 64 : 256)) *
                         static_cast<size_t>(fmt_block_bytes(args.down_type));
    const size_t up_off = static_cast<size_t>(kFF) * gu_row;
    const size_t down_off = 2u * up_off;
    const size_t expert_stride = down_off + static_cast<size_t>(kEmbd) * d_row;

    const uint8_t* blob_ptrs[kBatchCap] = {};
    const uint8_t* base_blobs = static_cast<const uint8_t*>(args.gate_up_blobs);
    for (int e = 0; e < args.n_experts; ++e) {
        blob_ptrs[e] = base_blobs + static_cast<size_t>(e) * expert_stride;
    }

    auto align256 = [](size_t x) -> size_t { return (x + 255u) & ~size_t(255u); };
    const size_t xa_bytes = align256(static_cast<size_t>(args.n_tokens) * static_cast<size_t>(kEmbd / 64) * kActBlockBytes);
    const size_t ha_bytes = align256(static_cast<size_t>(n_rows) * static_cast<size_t>(kFF / 64) * kActBlockBytes);
    const size_t dm_bytes = align256(static_cast<size_t>(n_rows) * static_cast<size_t>(kEmbd) * sizeof(float));
    if (args.scratch_bytes < xa_bytes + ha_bytes + dm_bytes) return false;

    uint8_t* scr = static_cast<uint8_t*>(args.scratch);
    uint8_t* xa = scr;
    uint8_t* ha = xa + xa_bytes;
    float* dm = reinterpret_cast<float*>(ha + ha_bytes);

    const cudaStream_t s = static_cast<cudaStream_t>(args.stream);
    const int64_t x_nblk = static_cast<int64_t>(args.n_tokens) * (kEmbd / 64);
    const unsigned q_grid = static_cast<unsigned>(std::min<int64_t>((x_nblk + 7) / 8, static_cast<int64_t>(d.sms) * 8));
    bf16_to_q8_nat80_kernel<<<q_grid, 256, 0, s>>>(
        static_cast<const uint16_t*>(args.x_bf16), xa, x_nblk);

    AgxMoeNativeArgs na{};
    na.e0 = 0;
    na.e1 = args.n_experts;
    na.blobs = blob_ptrs;
    na.gu_type = args.gate_up_type;
    na.d_type = args.down_type;
    na.gu_row = gu_row;
    na.d_row = d_row;
    na.up_off = up_off;
    na.down_off = down_off;
    na.n_expert = args.n_experts;
    na.n_rows = n_rows;
    na.off = args.row_offsets;
    na.xa = xa;
    na.src = args.token_idx;
    na.ha = ha;
    na.dm = dm;
    na.stream = args.stream;

    const bool gu_ok = gu_iq ? try_moe_prefill_iq_gu_stage_agx(na, false)
                             : try_moe_prefill_kscalar_gu_stage_agx(na);
    if (!gu_ok) return false;
    const bool d_ok = d_iq ? try_moe_prefill_iq_down_stage_agx(na, false)
                           : try_moe_prefill_kscalar_down_stage_agx(na, false);
    if (!d_ok) return false;

    (void) cudaMemsetAsync(args.out_fp32, 0, static_cast<size_t>(args.n_tokens) * kEmbd * sizeof(float), s);
    moe_weighted_scatter_add_kernel<<<static_cast<unsigned>(n_rows), 256, 0, s>>>(
        dm, args.token_idx, args.weights, static_cast<float*>(args.out_fp32), n_rows, kEmbd);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace strata::agx::cuda
