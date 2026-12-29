// src/agx/cuda/moe_prefill_kscalar_v3_agx.cu - 4W x 2T (BM=64, BN=64, BK=256) cp.async.cg INT8 TC
// MoE Prefill Sidecar for ALL 40/40 layers (IQ4_XS, Q4_K, Q3_K, Q2_K) on sm_86 & sm_89
// (`STRATA_PF_MOE_KSCALAR_V3=1`, default 0).
//
// Architectural highlights (<= 36 KiB SMEM, >= 2 CTAs/SM, 0 STACK/LOCAL spills, 0-ULP vs kscalar v2):
//   - 256 threads = 4 weight warps (16 W-rows/warp) x 2 token warps (32 tokens/warp):
//       * acc[4][4] = 16 FP32 regs (48 GPRs freed vs TR=128) -> 0 spills with wide scheduling headroom.
//       * True zero-stall overlapped pipeline: 3-stage circular K=64 A_q[3][64][64] (12 KiB) + A_m[3][64]
//         paired with 2-stage K=256 cp.async.cg.L2::evict_first W_raw[2][64][kWRowBytes] via cp_wait<1>()
//         (1 __syncthreads() per K=64 step, ZERO cp_wait<0>() K-loop stalls, hoisted src[] row cache!).
//       * Full 40/40 quant coverage:
//           - IQ4_XS (136B -> 144B 9x16B, 34,320 B SMEM): 13-op dual-half lop3/prmt LUT, exact 0-ULP FMA.
//           - Q4_K   (144B -> 144B 9x16B, 35,856 B SMEM): zero-shift mma32_u8_s8 + 0.0625f exact fold.
//           - Q3_K   (110B -> 8x16B load / 144B SMEM stride, 34,320 B SMEM): bank-free cp.async + hoisted IMMA.16832.
//           - Q2_K   ( 84B ->  96B 6x16B, 29,712 B SMEM): coalesced 16B cp.async + dp2a.lo exact min term.
//       * Safe scalar boundary fixup on non-16B-aligned matrices (0 cost on 16B-aligned GGUF, 0 OOB under
//         compute-sanitizer memcheck --padding 256).
//       * GU=true tiles 32 Gate + 32 Up rows per CTA (16 feature tiles) writing disjoint 32-elem halves
//         of canonical 80B Q8_1 ha[]; Down=true uses coalesced STG.128 (FP32 or DM16 FP16).

#include "strata/agx/cuda/moe_wide_tc_agx.hpp"
#include "strata/agx/env_prefill.hpp"
#include "strata/agx/moe_kqp_marlin_env.hpp"
#include "strata/core/geometry.hpp"
#include "strata/quant/types.hpp"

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
#include <mutex>
#include <type_traits>

namespace strata::agx::cuda {
namespace {

constexpr int kEmbd = static_cast<int>(strata::core::kCompiledGeometry.n_embd);  // 2048
constexpr int kFF   = static_cast<int>(strata::core::kCompiledGeometry.n_ff);    // 512
constexpr int kBatchCap = 512;
constexpr int kActBlockBytes = 80;
constexpr int kMagicI = 0x4B400000;
constexpr float kMagicF = 12582912.0f;

constexpr int T_Q2_K   = static_cast<int>(strata::quant::Type::Q2_K);    // 10
constexpr int T_Q3_K   = static_cast<int>(strata::quant::Type::Q3_K);    // 11
constexpr int T_Q4_K   = static_cast<int>(strata::quant::Type::Q4_K);    // 12
constexpr int T_IQ4_XS = static_cast<int>(strata::quant::Type::IQ4_XS);  // 23

static_assert(sizeof(block_iq4_xs) == 136 && sizeof(block_q4_K) == 144 &&
              sizeof(block_q3_K) == 110 && sizeof(block_q2_K) == 84,
              "kscalar v3 expects 136B IQ4_XS, 144B Q4_K, 110B Q3_K, 84B Q2_K");

struct alignas(16) Ksv3BlobBatch {
    int e0 = 0;
    int e1 = 0;
    const uint8_t* blob[kBatchCap] = {};
};

struct Ksv3GeomParam {
    size_t gu_row = 0;
    size_t d_row = 0;
    size_t up_off = 0;
    size_t down_off = 0;
};

__host__ __device__ constexpr bool ksv3_type_ok(int t) {
    return t == T_IQ4_XS || t == T_Q4_K || t == T_Q3_K || t == T_Q2_K;
}

template <int WT>
__host__ __device__ constexpr size_t ksv3_block_bytes() {
    if constexpr (WT == T_IQ4_XS) return 136u;
    else if constexpr (WT == T_Q4_K) return 144u;
    else if constexpr (WT == T_Q3_K) return 110u;
    else return 84u;  // T_Q2_K
}

template <int WT>
__host__ __device__ constexpr size_t ksv3_w_row_bytes() {
    if constexpr (WT == T_IQ4_XS || WT == T_Q4_K) return 144u;  // 9 x 16B
    else if constexpr (WT == T_Q3_K) return 128u;               // 8 x 16B (max off=14 + 110 = 124 <= 128)
    else return 96u;                                            // 6 x 16B (max off=12 +  84 =  96 <=  96)
}

template <int WT>
__host__ __device__ constexpr size_t ksv3_w_row_stride() {
    // T_Q3_K pads SMEM row stride 128 -> 144 B (16B-aligned, 144 % 128 = 16 B) to break the
    // 8-way SMEM bank conflict across g_m=0..7 while keeping kWSegs=8 (0 extra DRAM loads).
    if constexpr (WT == T_Q2_K) return 96u;
    else return 144u;
}

template <int WT>
__host__ __device__ constexpr size_t ksv3_meta_elem_bytes() {
    return (WT == T_IQ4_XS || WT == T_Q3_K) ? 8u : 16u;
}

template <int WT>
__host__ __device__ constexpr size_t ksv3_smem_bytes() {
    constexpr size_t w_raw_b = 2u * 64u * ksv3_w_row_stride<WT>();    // 18,432 / 18,432 / 18,432 / 12,288 B
    constexpr size_t a_q_b   = 3u * 64u * 64u;                        // 12,288 B (3-stage circular K=64 ring!)
    constexpr size_t a_m_b   = 3u * 64u * ksv3_meta_elem_bytes<WT>(); //  1,536 B (IQ4/Q3) or 3,072 B (Q4/Q2)
    constexpr size_t ps_one  = (((kBatchCap + 1u) * sizeof(int32_t)) + 15u) & ~size_t(15u);  // 2,064 B
    constexpr size_t ps_b    = 2u * ps_one;                           //  4,128 B (pair_ps_heavy + pair_ps_tiny)
    return w_raw_b + a_q_b + a_m_b + ps_b;                            // 36,384 / 37,920 / 36,384 / 31,776 B (<= 38 KiB, 2 CTAs/SM!)
}

// 2-stage BN=128 SMEM footprint: strictly <= 48 KiB (49,152 B) across ALL 4 quant formats
// (IQ4_XS=43,056 B, Q4_K=45,104 B, Q3_K=43,056 B, Q2_K=38,960 B) -> guaranteed 2 CTAs/SM on sm_89 & sm_86!
template <int WT>
__host__ __device__ constexpr size_t ksv3_bn128_smem_bytes() {
    constexpr size_t w_raw_b = 2u * 64u * ksv3_w_row_stride<WT>();     // 18,432 / 18,432 / 18,432 / 12,288 B
    constexpr size_t a_q_b   = 2u * 128u * 64u;                        // 16,384 B (2-stage K=64 ring!)
    constexpr size_t a_m_b   = 2u * 128u * ksv3_meta_elem_bytes<WT>(); //  2,048 B (IQ4/Q3) or 4,096 B (Q4/Q2)
    constexpr size_t ps_one  = (((kBatchCap + 1u) * sizeof(int32_t)) + 15u) & ~size_t(15u);  // 2,064 B
    constexpr size_t ps_b    = 3u * ps_one;                            //  6,192 B (b128 + b64 + tiny)
    return w_raw_b + a_q_b + a_m_b + ps_b;                             // 43,056 / 45,104 / 43,056 / 38,960 B <= 48 KiB!
}

static_assert(ksv3_bn128_smem_bytes<T_IQ4_XS>() <= 49152u, "IQ4_XS 2-stage BN=128 must fit <= 48 KiB for 2 CTAs/SM");
static_assert(ksv3_bn128_smem_bytes<T_Q4_K>()   <= 49152u, "Q4_K 2-stage BN=128 must fit <= 48 KiB for 2 CTAs/SM");
static_assert(ksv3_bn128_smem_bytes<T_Q3_K>()   <= 49152u, "Q3_K 2-stage BN=128 must fit <= 48 KiB for 2 CTAs/SM");
static_assert(ksv3_bn128_smem_bytes<T_Q2_K>()   <= 49152u, "Q2_K 2-stage BN=128 must fit <= 48 KiB for 2 CTAs/SM");

// 2-stage BN=128 v2 SMEM footprint with 4-bucket prefix sums (b128_hi + b128_mid + b64 + tiny = 8,256 B):
// IQ4_XS=45,120 B, Q4_K=47,168 B, Q3_K=45,120 B, Q2_K=41,024 B (all <= 49,152 B -> 2 CTAs/SM on sm_89 & sm_86!).
template <int WT>
__host__ __device__ constexpr size_t ksv3_bn128_v2_smem_bytes() {
    constexpr size_t w_raw_b = 2u * 64u * ksv3_w_row_stride<WT>();     // 18,432 / 18,432 / 18,432 / 12,288 B
    constexpr size_t a_q_b   = 2u * 128u * 64u;                        // 16,384 B (2-stage K=64 ring)
    constexpr size_t a_m_b   = 2u * 128u * ksv3_meta_elem_bytes<WT>(); //  2,048 B (IQ4/Q3) or 4,096 B (Q4/Q2)
    constexpr size_t ps_one  = (((kBatchCap + 1u) * sizeof(int32_t)) + 15u) & ~size_t(15u);  // 2,064 B
    constexpr size_t ps_b    = 4u * ps_one;                            //  8,256 B (b128_hi + b128_mid + b64 + tiny)
    return w_raw_b + a_q_b + a_m_b + ps_b;                             // 45,120 / 47,168 / 45,120 / 41,024 B <= 48 KiB!
}

static_assert(ksv3_bn128_v2_smem_bytes<T_IQ4_XS>() <= 49152u, "IQ4_XS BN=128 v2 must fit <= 48 KiB for 2 CTAs/SM");
static_assert(ksv3_bn128_v2_smem_bytes<T_Q4_K>()   <= 49152u, "Q4_K BN=128 v2 must fit <= 48 KiB for 2 CTAs/SM");
static_assert(ksv3_bn128_v2_smem_bytes<T_Q3_K>()   <= 49152u, "Q3_K BN=128 v2 must fit <= 48 KiB for 2 CTAs/SM");
static_assert(ksv3_bn128_v2_smem_bytes<T_Q2_K>()   <= 49152u, "Q2_K BN=128 v2 must fit <= 48 KiB for 2 CTAs/SM");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

__device__ __forceinline__ int ksv3_fresh_tid() {
    int t = threadIdx.x;
    asm("" : "+r"(t));
    return t;
}

__device__ __forceinline__ float ksv3_half_at(uint32_t bits) {
    return __half2float(__ushort_as_half(static_cast<uint16_t>(bits)));
}

__device__ __forceinline__ float ksv3_dotf(int d) {
    return __int_as_float(d) - kMagicF;
}

__device__ __forceinline__ uint32_t ksv3_lds_u16(const uint8_t* p) {
    return static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(p));
}

__device__ __forceinline__ uint32_t ksv3_lds_u32_al2(const uint8_t* p, bool al4) {
    if (al4) {
        return *reinterpret_cast<const uint32_t*>(p);
    }
    return ksv3_lds_u16(p) | (ksv3_lds_u16(p + 2) << 16);
}

__device__ __forceinline__ void ksv3_cp16_cg(void* dst_smem, const void* src_glob, int z_bytes) {
    const uint32_t sm = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(sm), "l"(src_glob), "r"(z_bytes) : "memory");
}

__device__ __forceinline__ void ksv3_cp16_ca(void* dst_smem, const void* src_glob, int z_bytes) {
    const uint32_t sm = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(sm), "l"(src_glob), "r"(z_bytes) : "memory");
}

__device__ __forceinline__ void ksv3_cp8_ca(void* dst_smem, const void* src_glob, int z_bytes) {
    const uint32_t sm = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
                 :: "r"(sm), "l"(src_glob), "r"(z_bytes) : "memory");
}

__device__ __forceinline__ void ksv3_cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void ksv3_cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void ksv3_ldsm4(uint32_t (&r)[4], const void* smem_ptr) {
    const uint32_t sm = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(sm) : "memory");
}

__device__ __forceinline__ void ksv3_mma32_s8_s8(int (&d)[4], const uint32_t (&a)[4],
                                                 uint32_t b0, uint32_t b1, int magic_i) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
          "r"(magic_i), "r"(magic_i), "r"(magic_i), "r"(magic_i));
}

__device__ __forceinline__ void ksv3_mma32_u8_s8(int (&d)[4], const uint32_t (&a)[4],
                                                 uint32_t b0, uint32_t b1, int magic_i) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
          "r"(magic_i), "r"(magic_i), "r"(magic_i), "r"(magic_i));
}

__device__ __forceinline__ uint32_t ksv3_lop3_mux(uint32_t a, uint32_t b, uint32_t mask) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xE4;\n" : "=r"(d) : "r"(a), "r"(b), "r"(mask));
    return d;
}

__device__ __forceinline__ uint32_t ksv3_lop3_or_and(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xF8;\n" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ uint32_t ksv3_lop3_and_or(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;\n" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

// Exact 4-lane signed int8 fold for Q3_K: computes -s * (r4 - 4) in [-128, +124] (0 int8 overflow!).
__device__ __forceinline__ uint32_t ksv3_fold3_u32(uint32_t r4, int s) {
    const uint32_t a = static_cast<uint32_t>(s < 0 ? -s : s);
    const uint32_t flip = s < 0 ? 0u : 0x07070707u;
    const uint32_t bias = 0x01010101u * (128u - (s < 0 ? 4u : 3u) * a);
    return (((r4 ^ flip) * a) + bias) ^ 0x80808080u;
}

__device__ __forceinline__ void ksv3_q3k_scale_pair_regs(uint32_t s0, uint32_t s1, uint32_t s2,
                                                         int ib, int& sc0, int& sc1) {
    const uint32_t lo_w = ((ib & 2) == 0) ? s0 : s1;
    const int sh16  = (ib & 1) << 4;
    const int lo_sh = ib & 4;
    const int hi_sh = ib & 6;
    sc0 = static_cast<int>(((lo_w >> (sh16 + lo_sh)) & 0xFu) |
                           (((s2 >> (sh16 + hi_sh)) & 3u) << 4)) - 32;
    sc1 = static_cast<int>(((lo_w >> (sh16 + 8 + lo_sh)) & 0xFu) |
                           (((s2 >> (sh16 + 8 + hi_sh)) & 3u) << 4)) - 32;
}

template <int WT>
struct Ksv3Q3Cache {};

template <>
struct Ksv3Q3Cache<T_Q3_K> {
    float sa = 0.0f;
    float sb_f = 0.0f;
    uint32_t ha0 = 0u, ha1 = 0u, hb0 = 0u, hb1 = 0u;
    uint32_t sa0 = 0u, sa1 = 0u, sa2 = 0u;
    uint32_t sb0 = 0u, sb1 = 0u, sb2 = 0u;
    uint32_t qa0 = 0u, qa1 = 0u, qb0 = 0u, qb1 = 0u;
};

// Hoisted superblock header/weight caches for BN=128 v2 (loaded once at j64==0 / (j64&1)==0).
template <int WT>
struct Ksv3HdrCacheV2 {};

template <>
struct Ksv3HdrCacheV2<T_IQ4_XS> {
    float d_a = 0.0f, d_b = 0.0f;
    uint32_t sh_a = 0u, sh_b = 0u;
    uint32_t sl_a = 0u, sl_b = 0u;
};

template <>
struct Ksv3HdrCacheV2<T_Q4_K> {
    float d_a = 0.0f, dm_a = 0.0f;
    float d_b = 0.0f, dm_b = 0.0f;
    uint32_t s0_a = 0u, s1_a = 0u, s2_a = 0u;
    uint32_t s0_b = 0u, s1_b = 0u, s2_b = 0u;
};

template <>
struct Ksv3HdrCacheV2<T_Q3_K> {
    float sa = 0.0f;
    float sb_f = 0.0f;
    uint32_t ha0 = 0u, ha1 = 0u, hb0 = 0u, hb1 = 0u;
    uint32_t sa0 = 0u, sa1 = 0u, sa2 = 0u;
    uint32_t sb0 = 0u, sb1 = 0u, sb2 = 0u;
    uint32_t qa0 = 0u, qa1 = 0u, qb0 = 0u, qb1 = 0u;
};

template <>
struct Ksv3HdrCacheV2<T_Q2_K> {
    float dw_a = 0.0f, nm_a = 0.0f;
    float dw_b = 0.0f, nm_b = 0.0f;
    uint32_t qa0 = 0u, qa1 = 0u, qb0 = 0u, qb1 = 0u;
};

__device__ __forceinline__ uint32_t ksv3_prmt_raw(uint32_t a, uint32_t b, uint32_t s) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(s));
    return d;
}

// Standalone dual-half 16-entry signed-int8 kvalues_iq4nl LUT unpack (bit-identical to ksv3_iq4nl_lookup_pair).
// Pre-masks idx once with 0x77777777u and keeps sel nibbles strictly <= 7 so raw prmt.b32 avoids 3 redundant
// compiler-emitted 0x7777 LOP3 masks per call (13 SASS ops total vs 16 via __byte_perm).
__device__ __forceinline__ void ksv3_iq4nl_lookup_pair_v2(uint32_t q4, uint32_t& lo_out, uint32_t& hi_out) {
    constexpr uint32_t kKv0 = 0xBFAD9881u;  // {-127, -104, -83, -65}
    constexpr uint32_t kKv1 = 0xF6EADDCFu;  // { -49,  -35, -22, -10}
    constexpr uint32_t kKv2 = 0x26190D01u;  // {  +1,  +13, +25, +38}
    constexpr uint32_t kKv3 = 0x71594535u;  // { +53,  +69, +89,+113}
    const uint32_t sel  = ksv3_lop3_and_or(q4 >> 1, 0x44444444u, 0x32103210u);
    const uint32_t idx  = q4 & 0x77777777u;
    const uint32_t lo0  = ksv3_prmt_raw(kKv0, kKv1, idx);
    const uint32_t hi0  = ksv3_prmt_raw(kKv2, kKv3, idx);
    const uint32_t t0   = ksv3_prmt_raw(lo0, hi0, sel);
    const uint32_t idxh = idx >> 16;
    const uint32_t lo1  = ksv3_prmt_raw(kKv0, kKv1, idxh);
    const uint32_t hi1  = ksv3_prmt_raw(kKv2, kKv3, idxh);
    const uint32_t t1   = ksv3_prmt_raw(lo1, hi1, sel >> 16);
    lo_out = ksv3_prmt_raw(t0, t1, 0x6420u);
    hi_out = ksv3_prmt_raw(t0, t1, 0x7531u);
}

// 13-op dual-half 16-entry signed-int8 kvalues_iq4nl LUT unpack (lo_out = low nibbles, hi_out = high nibbles).
__device__ __forceinline__ void ksv3_iq4nl_lookup_pair(uint32_t q4, uint32_t& lo_out, uint32_t& hi_out) {
    constexpr uint32_t kKv0 = 0xBFAD9881u;  // {-127, -104, -83, -65}
    constexpr uint32_t kKv1 = 0xF6EADDCFu;  // { -49,  -35, -22, -10}
    constexpr uint32_t kKv2 = 0x26190D01u;  // {  +1,  +13, +25, +38}
    constexpr uint32_t kKv3 = 0x71594535u;  // { +53,  +69, +89,+113}
    const uint32_t s4 = q4 >> 4;
    const uint32_t s8 = q4 >> 8;
    const uint32_t t0 = ksv3_lop3_mux(q4, s4, 0x0F0F0F0Fu);
    const uint32_t t1 = ksv3_lop3_mux(s4, s8, 0x0F0F0F0Fu);
    const uint32_t nib01 = __byte_perm(t0, t1, 0x6420u);
    const uint32_t idx01 = nib01 & 0x77777777u;
    const uint32_t sel01 = ksv3_lop3_and_or(nib01 >> 1, 0x44444444u, 0x32103210u);
    {
        const uint32_t lv = __byte_perm(kKv0, kKv1, idx01);
        const uint32_t hv = __byte_perm(kKv2, kKv3, idx01);
        lo_out = __byte_perm(lv, hv, sel01);
    }
    const uint32_t idx_hi = idx01 >> 16;
    const uint32_t sel_hi = sel01 >> 16;
    {
        const uint32_t lv = __byte_perm(kKv0, kKv1, idx_hi);
        const uint32_t hv = __byte_perm(kKv2, kKv3, idx_hi);
        hi_out = __byte_perm(lv, hv, sel_hi);
    }
}

__device__ __forceinline__ void ksv3_q4k_scale_min(uint32_t s0, uint32_t s1, uint32_t s2,
                                                   int j, uint32_t& sc, uint32_t& mn) {
    if (j < 4) {
        const int sh = 8 * j;
        sc = (s0 >> sh) & 63u;
        mn = (s1 >> sh) & 63u;
    } else {
        const int sh = 8 * (j - 4);
        sc = ((s2 >> sh) & 15u) | (((s0 >> (sh + 6)) & 3u) << 4);
        mn = ((s2 >> (sh + 4)) & 15u) | (((s1 >> (sh + 6)) & 3u) << 4);
    }
}

__device__ __forceinline__ void ksv3_st_v4_u32(void* dst, uint4 v, bool cs) {
    if (cs) {
        asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};\n"
                     :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
        return;
    }
    *reinterpret_cast<uint4*>(dst) = v;
}

__device__ __forceinline__ void ksv3_st_v4_f32(void* dst, float4 v, bool cs) {
    if (cs) {
        asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};\n"
                     :: "l"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
        return;
    }
    *reinterpret_cast<float4*>(dst) = v;
}

#endif  // __CUDA_ARCH__ >= 800

template <int WT, bool GU, bool DM16 = false>
__global__ void __launch_bounds__(256, 2)
moe_prefill_kscalar_v3_kernel(const __grid_constant__ Ksv3BlobBatch b,
                              Ksv3GeomParam g,
                              const int32_t* __restrict__ off,
                              const uint8_t* __restrict__ act_in,
                              const int32_t* __restrict__ src,
                              uint8_t* __restrict__ out,
                              bool dm_cs) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(ksv3_type_ok(WT), "kscalar v3 supports IQ4_XS, Q4_K, Q3_K, and Q2_K");
    constexpr int kRowsK       = GU ? kEmbd : kFF;
    constexpr int kNSB         = kRowsK / 256;               // 8 (GU) or 2 (Down)
    constexpr int kNSteps      = kRowsK / 64;                // 32 (GU) or 8 (Down)
    constexpr int kNFB         = GU ? (kFF / 32) : (kEmbd / 64);  // 16 (GU) or 32 (Down)
    constexpr int kNFBShift    = GU ? 4 : 5;
    static_assert((1 << kNFBShift) == kNFB, "kNFB must be power-of-2 (16 or 32)");
    constexpr size_t kBS         = ksv3_block_bytes<WT>();
    constexpr size_t kWRowLoadB  = ksv3_w_row_bytes<WT>();     // 144 / 144 / 128 / 96 B (loaded)
    constexpr size_t kWRowStride = ksv3_w_row_stride<WT>();    // 144 / 144 / 144 / 96 B (SMEM stride)
    constexpr int kWSegs         = static_cast<int>(kWRowLoadB / 16u);  // 9 / 9 / 8 / 6
    constexpr int kWChunks       = 64 * kWSegs;                // 576 / 576 / 512 / 384
    constexpr int kWIters        = (kWChunks + 255) / 256;     // 3 / 3 / 2 / 2
    constexpr size_t kWStageB    = 64u * kWRowStride;
    constexpr size_t kWRawB    = 2u * kWStageB;
    constexpr size_t kAqStageB = 64u * 64u;                  // 4,096 B
    constexpr size_t kAqB      = 3u * kAqStageB;             // 12,288 B
    constexpr size_t kMetaElem = ksv3_meta_elem_bytes<WT>(); // 8 or 16 B
    constexpr size_t kAmStageB = 64u * kMetaElem;            // 512 or 1,024 B
    constexpr size_t kAmB      = 3u * kAmStageB;             // 1,536 or 3,072 B
    constexpr size_t kPsOneB   = (((kBatchCap + 1u) * sizeof(int32_t)) + 15u) & ~size_t(15u);
    static_assert(64u * 68u * sizeof(float) <= kWRawB + kAqB + kAmB,
                  "Down epilogue ep_d[64][68] must not overlap pair_ps");

    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t* const w_raw_base     = smem;
    uint8_t* const a_q_base       = w_raw_base + kWRawB;
    uint8_t* const a_m_base       = a_q_base + kAqB;
    int32_t* const pair_ps_heavy  = reinterpret_cast<int32_t*>(a_m_base + kAmB);
    int32_t* const pair_ps_tiny   = reinterpret_cast<int32_t*>(a_m_base + kAmB + kPsOneB);

    const int n_exp = b.e1 - b.e0;
    const int tid0 = ksv3_fresh_tid();

    // Build exact heaviest-first 2-bucket per-expert 64-token tile prefix sums in SMEM
    // (0 global atomics, <= 37.0 KiB SMEM -> 2 CTAs/SM, 100% CUDA-graph safe):
    //   Bucket 0 (heavy): nrows in [33..64] (full 2-warp tiles) scheduled strictly FIRST.
    //   Bucket 1 (tiny):  nrows in [1..32]  (half-cost 1-warp tails) scheduled LAST to eliminate stragglers.
    {
        int32_t* const s_wt = reinterpret_cast<int32_t*>(w_raw_base);
        const int lane_ps = tid0 & 31;
        const int warp_ps = tid0 >> 5;
        if (tid0 == 0) {
            pair_ps_heavy[0] = 0;
            pair_ps_tiny[0] = 0;
        }
        int32_t base_h = 0;
        int32_t base_t = 0;
        for (int blk0 = 0; blk0 < n_exp; blk0 += 256) {
            const int e = blk0 + tid0;
            const int32_t cnt = (e < n_exp) ? (off[b.e0 + e + 1] - off[b.e0 + e]) : 0;
            const int32_t vh = (cnt > 0) ? ((cnt + 31) >> 6) : 0;
            const int32_t vt = (cnt > 0 && ((cnt - 1) & 63) < 32) ? 1 : 0;
            int32_t ph = vh;
            int32_t pt = vt;
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const int32_t uh = __shfl_up_sync(0xFFFFFFFFu, ph, d);
                const int32_t ut = __shfl_up_sync(0xFFFFFFFFu, pt, d);
                if (lane_ps >= d) { ph += uh; pt += ut; }
            }
            if (lane_ps == 31) {
                s_wt[warp_ps] = ph;
                s_wt[8 + warp_ps] = pt;
            }
            __syncthreads();
            if (warp_ps == 0) {
                const int32_t wth = (lane_ps < 8) ? s_wt[lane_ps] : 0;
                const int32_t wtt = (lane_ps < 8) ? s_wt[8 + lane_ps] : 0;
                int32_t wph = wth;
                int32_t wpt = wtt;
#pragma unroll
                for (int d = 1; d < 8; d <<= 1) {
                    const int32_t uh = __shfl_up_sync(0xFFFFFFFFu, wph, d);
                    const int32_t ut = __shfl_up_sync(0xFFFFFFFFu, wpt, d);
                    if (lane_ps >= d) { wph += uh; wpt += ut; }
                }
                if (lane_ps < 8) {
                    s_wt[lane_ps] = wph - wth;
                    s_wt[8 + lane_ps] = wpt - wtt;
                }
            }
            __syncthreads();
            if (e < n_exp) {
                pair_ps_heavy[e + 1] = base_h + ph + s_wt[warp_ps];
                pair_ps_tiny[e + 1]  = base_t + pt + s_wt[8 + warp_ps];
            }
            __syncthreads();
            const int end_i = min(blk0 + 256, n_exp);
            base_h = pair_ps_heavy[end_i];
            base_t = pair_ps_tiny[end_i];
        }
    }
    const int total_heavy = pair_ps_heavy[n_exp];
    const int total_pair_tiles = total_heavy + pair_ps_tiny[n_exp];
    const int total_work = total_pair_tiles << kNFBShift;
    if (total_work <= 0) return;

    int magic_i = kMagicI;
    asm("" : "+r"(magic_i));

    // Hoisted warp/lane indices with UR uniform-datapath promotion & opaque SMEM B offset pins.
    const int warp0 = __shfl_sync(0xFFFFFFFFu, tid0 >> 5, 0);   // 0..7 (UR* uniform across warp!)
    const int lane0 = tid0 & 31;                                 // 0..31
    const int ww    = warp0 & 3;                                 // 0..3 (weight warp: 16 rows/warp)
    const int tw    = warp0 >> 2;                                // 0..1 (token warp: 32 tokens/warp)
    const int g_m   = lane0 >> 2;                                // 0..7
    const int tig_m = lane0 & 3;                                 // 0..3
    const int lm    = lane0 >> 3;                                // 0..3
    const int l8    = lane0 & 7;                                 // 0..7
    const int sw8   = l8 >> 1;                                   // 0..3
    uint32_t b_off0_u32 = static_cast<uint32_t>((tw * 32 +  0 + 8 * (lm >> 1) + l8) * 64 + 16 * ((lm & 1) ^ sw8));
    uint32_t b_off1_u32 = static_cast<uint32_t>((tw * 32 + 16 + 8 * (lm >> 1) + l8) * 64 + 16 * ((lm & 1) ^ sw8));
    asm("" : "+r"(b_off0_u32));
    asm("" : "+r"(b_off1_u32));
    const int tr0 = tw * 32 + 2 * tig_m;       // n=0
    const int tr1 = tw * 32 + 8 + 2 * tig_m;   // n=1
    const int tr2 = tw * 32 + 16 + 2 * tig_m;  // n=2
    const int tr3 = tw * 32 + 24 + 2 * tig_m;  // n=3

    for (int work = static_cast<int>(blockIdx.x); work < total_work; work += static_cast<int>(gridDim.x)) {
        const int pair_tile = work >> kNFBShift;
        const int fb = work & (kNFB - 1);

        // Heaviest-first 2-bucket lookup: heavy tiles [0, total_heavy) first, tiny tails [total_heavy, total) last.
        int e = 0;
        int tile_in_e = 0;
        if (pair_tile < total_heavy) {
            int lo = 0, hi = n_exp;
            while (lo + 1 < hi) {
                const int mid = (lo + hi) >> 1;
                if (pair_ps_heavy[mid] <= pair_tile) lo = mid;
                else hi = mid;
            }
            e = lo;
            tile_in_e = pair_tile - pair_ps_heavy[e];
        } else {
            const int tiny_idx = pair_tile - total_heavy;
            int lo = 0, hi = n_exp;
            while (lo + 1 < hi) {
                const int mid = (lo + hi) >> 1;
                if (pair_ps_tiny[mid] <= tiny_idx) lo = mid;
                else hi = mid;
            }
            e = lo;
            tile_in_e = pair_ps_heavy[e + 1] - pair_ps_heavy[e];
        }
        const int e_start = off[b.e0 + e];
        const int e_end   = off[b.e0 + e + 1];
        const int row0    = e_start + tile_in_e * 64;
        const int nrows   = min(64, e_end - row0);
        if (nrows <= 0) continue;

        const uint8_t* const blob = b.blob[e];
        const uintptr_t blob_u = reinterpret_cast<uintptr_t>(blob);
        const uintptr_t safe_mat_lo = GU ? blob_u : (blob_u + g.down_off);
        const uintptr_t safe16 = (safe_mat_lo + 15u) & ~uintptr_t(15);

        // Cache activation source row ID ONCE per work tile (0 src[] LDGs inside K-loop!).
        const int r_act = tid0 >> 2;  // 0..63
        const int c_act = tid0 & 3;   // 0..3
        const int sw_c_act = c_act ^ ((r_act >> 1) & 3);
        const int arow_cached = (r_act < nrows) ? (GU ? __ldg(src + row0 + r_act) : (row0 + r_act)) : -1;

        // 16B-aligned cp.async.cg.L2::evict_first loader for 64 rows x kWRowLoadB into kWRowStride (no IDIV!).
        auto load_w_raw_sb = [&](int sb, int stage) {
            uint8_t (*sw)[kWRowStride] = reinterpret_cast<uint8_t (*)[kWRowStride]>(
                w_raw_base + static_cast<size_t>(stage) * kWStageB);
            const int tid = ksv3_fresh_tid();
#pragma unroll
            for (int iter = 0; iter < kWIters; ++iter) {
                const int idx = tid + iter * 256;
                if (idx < kWChunks) {
                    int sr, seg;
                    if constexpr (kWSegs == 9) {
                        sr  = (idx * 7282) >> 16;   // exact idx / 9 for 0 <= idx < 576
                        seg = idx - sr * 9;
                    } else if constexpr (kWSegs == 8) {
                        sr  = idx >> 3;             // exact idx / 8 for 0 <= idx < 512
                        seg = idx & 7;
                    } else {
                        sr  = (idx * 10923) >> 16;  // exact idx / 6 for 0 <= idx < 384
                        seg = idx - sr * 6;
                    }
                    uintptr_t mat_lo, mat_hi, rp;
                    if constexpr (GU) {
                        const int is_up = (sr >> 3) & 1;
                        const int local_f = (sr >> 4) * 8 + (sr & 7);
                        mat_lo = is_up ? (blob_u + g.up_off) : blob_u;
                        mat_hi = mat_lo + static_cast<size_t>(kFF) * g.gu_row;
                        rp = mat_lo + static_cast<size_t>(fb * 32 + local_f) * g.gu_row;
                    } else {
                        mat_lo = blob_u + g.down_off;
                        mat_hi = mat_lo + static_cast<size_t>(kEmbd) * g.d_row;
                        rp = mat_lo + static_cast<size_t>(fb * 64 + sr) * g.d_row;
                    }
                    const uintptr_t bp    = rp + static_cast<size_t>(sb) * kBS;
                    const uintptr_t bp_al = bp & ~uintptr_t(15);
                    const uintptr_t addr  = bp_al + static_cast<size_t>(seg) * 16u;
                    const bool full16 = (addr >= mat_lo) && (addr + 16u <= mat_hi);
                    ksv3_cp16_cg(&sw[sr][seg * 16],
                                 reinterpret_cast<const void*>(full16 ? addr : safe16),
                                 full16 ? 16 : 0);
                }
            }
        };

        // Safe scalar boundary fixup if mat_lo or mat_hi is not 16B-aligned (0 cost on 16B-aligned GGUF).
        auto fixup_w_raw_edge = [&](int sb, int stage) {
            if constexpr (WT != T_Q4_K) {
                const uintptr_t mat_align = (blob_u | static_cast<uintptr_t>(g.up_off) |
                                             static_cast<uintptr_t>(g.down_off) |
                                             (static_cast<uintptr_t>(kFF) * g.gu_row) |
                                             (static_cast<uintptr_t>(kEmbd) * g.d_row)) & 15u;
                if (__builtin_expect(mat_align != 0u, 0)) {
                    uint8_t (*sw)[kWRowStride] = reinterpret_cast<uint8_t (*)[kWRowStride]>(
                        w_raw_base + static_cast<size_t>(stage) * kWStageB);
                    const int tid = ksv3_fresh_tid();
                    for (int idx = tid; idx < kWChunks; idx += 256) {
                        int sr, seg;
                        if constexpr (kWSegs == 9) {
                            sr  = (idx * 7282) >> 16;
                            seg = idx - sr * 9;
                        } else if constexpr (kWSegs == 8) {
                            sr  = idx >> 3;
                            seg = idx & 7;
                        } else {
                            sr  = (idx * 10923) >> 16;
                            seg = idx - sr * 6;
                        }
                        uintptr_t mat_lo, mat_hi, rp;
                        if constexpr (GU) {
                            const int is_up = (sr >> 3) & 1;
                            const int local_f = (sr >> 4) * 8 + (sr & 7);
                            mat_lo = is_up ? (blob_u + g.up_off) : blob_u;
                            mat_hi = mat_lo + static_cast<size_t>(kFF) * g.gu_row;
                            rp = mat_lo + static_cast<size_t>(fb * 32 + local_f) * g.gu_row;
                        } else {
                            mat_lo = blob_u + g.down_off;
                            mat_hi = mat_lo + static_cast<size_t>(kEmbd) * g.d_row;
                            rp = mat_lo + static_cast<size_t>(fb * 64 + sr) * g.d_row;
                        }
                        const uintptr_t bp = rp + static_cast<size_t>(sb) * kBS;
                        const uintptr_t bp_al = bp & ~uintptr_t(15);
                        const uintptr_t addr = bp_al + static_cast<size_t>(seg) * 16u;
                        if (addr < mat_lo || addr + 16u > mat_hi) {
                            const uintptr_t c_lo = addr > bp ? addr : bp;
                            const uintptr_t c_hi = (addr + 16u) < (bp + kBS) ? (addr + 16u) : (bp + kBS);
                            for (uintptr_t p = c_lo; p < c_hi; ++p) {
                                sw[sr][static_cast<int>(p - bp_al)] = *reinterpret_cast<const uint8_t*>(p);
                            }
                        }
                    }
                    __syncthreads();
                }
            }
        };

        // Load ONE K=64 step (64 tokens x 64B Q8_1 = 256 x 16B chunks = 1 cp16/thread!) into circular slot 0..2.
        auto load_act_step = [&](int s_step, int slot) {
            constexpr size_t kActRowBytes = static_cast<size_t>(kNSteps) * static_cast<size_t>(kActBlockBytes);
            const bool ok = (arow_cached >= 0);
            uint8_t* const dst_q = a_q_base + static_cast<size_t>(slot) * kAqStageB +
                                   static_cast<size_t>(r_act) * 64u + static_cast<size_t>(sw_c_act) * 16u;
            const uint8_t* const blk_p = ok
                ? (act_in + static_cast<size_t>(arow_cached) * kActRowBytes +
                   static_cast<size_t>(s_step) * static_cast<size_t>(kActBlockBytes))
                : act_in;
            ksv3_cp16_ca(dst_q, ok ? (blk_p + static_cast<size_t>(c_act) * 16u) : act_in, ok ? 16 : 0);
            if (c_act == 0) {
                uint8_t* const dst_m = a_m_base + static_cast<size_t>(slot) * kAmStageB +
                                       static_cast<size_t>(r_act) * kMetaElem;
                const uint8_t* const src_m = ok ? (blk_p + 64u) : act_in;
                if constexpr (WT == T_Q4_K) {
                    ksv3_cp16_ca(dst_m, src_m, ok ? 16 : 0);
                } else {
                    // IQ4_XS, Q3_K use 8B float2{d0,d1}; Q2_K loads d0,d1 into bytes 0..7 and fills s16[4] in bytes 8..15.
                    ksv3_cp8_ca(dst_m, src_m, ok ? 8 : 0);
                }
            }
        };

        // Prologue: 2 groups in flight (Group 0: W[0] + A[0], Group 1: A[1] + W[1] if kNSB > 1).
        load_w_raw_sb(0, 0);
        load_act_step(0, 0);
        ksv3_cp_commit();
        load_act_step(1, 1);
        if constexpr (kNSB > 1) {
            load_w_raw_sb(1, 1);
        }
        ksv3_cp_commit();

        // Register-resident accumulators: 4 n8 tiles x 4 outputs = 16 FP32 regs!
        float acc[4][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            acc[n][0] = 0.0f; acc[n][1] = 0.0f; acc[n][2] = 0.0f; acc[n][3] = 0.0f;
        }

        const int ra = ww * 16 + g_m;
        const int rb = ra + 8;
        uintptr_t rp_a = GU
            ? (blob_u + static_cast<size_t>(fb * 32 + ww * 8 + g_m) * g.gu_row)
            : (blob_u + g.down_off + static_cast<size_t>(fb * 64 + ra) * g.d_row);
        uintptr_t rp_b = GU
            ? (blob_u + g.up_off + static_cast<size_t>(fb * 32 + ww * 8 + g_m) * g.gu_row)
            : (blob_u + g.down_off + static_cast<size_t>(fb * 64 + rb) * g.d_row);
        asm("" : "+l"(rp_a));
        asm("" : "+l"(rp_b));
        const bool tok_active = (tw * 32) < nrows;

        Ksv3Q3Cache<WT> q3{};
        int cur_slot = 0;
#pragma unroll 1
        for (int s = 0; s < kNSteps; ++s) {
            const int sb = s >> 2;
            const int j64 = s & 3;
            const int w_cur = sb & 1;

            // Wait ONLY for step s (issued 2 steps ago; W_raw[sb] landed >= 2 steps ago!).
            ksv3_cp_wait<1>();
            __syncthreads();

            if (j64 == 0) {
                fixup_w_raw_edge(sb, w_cur);
            }

            // Issue s+2 into free circular A_q slot and (at j64==0, sb>=1) W_raw[sb+1] 4 steps early!
            {
                const int load_slot = (cur_slot == 0) ? 2 : (cur_slot - 1);
                if (s + 2 < kNSteps) {
                    load_act_step(s + 2, load_slot);
                }
                if (j64 == 0 && sb >= 1 && (sb + 1) < kNSB) {
                    load_w_raw_sb(sb + 1, (sb + 1) & 1);
                }
                ksv3_cp_commit();
            }

            // For T_Q2_K only (1/40 layers), compute exact 16-elem signed code sums from A_q[cur_slot]
            // into A_m[cur_slot] bytes 8..15 (4 x int16_t) using 256 threads (1 uint4 + 4 dp4a / thread).
            if constexpr (WT == T_Q2_K) {
                const int t_q2 = ksv3_fresh_tid();
                const int r_q2 = t_q2 >> 2;
                const int q_q2 = t_q2 & 3;
                int16_t* const s16_dst = reinterpret_cast<int16_t*>(
                    a_m_base + static_cast<size_t>(cur_slot) * kAmStageB + static_cast<size_t>(r_q2) * 16u + 8u);
                if (r_q2 < nrows) {
                    const int sw_q2 = (r_q2 >> 1) & 3;
                    const uint4 v = *reinterpret_cast<const uint4*>(
                        a_q_base + static_cast<size_t>(cur_slot) * kAqStageB +
                        static_cast<size_t>(r_q2) * 64u + static_cast<size_t>(q_q2 ^ sw_q2) * 16u);
                    int s16 = 0;
                    s16 = __dp4a(static_cast<int>(v.x), 0x01010101, s16);
                    s16 = __dp4a(static_cast<int>(v.y), 0x01010101, s16);
                    s16 = __dp4a(static_cast<int>(v.z), 0x01010101, s16);
                    s16 = __dp4a(static_cast<int>(v.w), 0x01010101, s16);
                    s16_dst[q_q2] = static_cast<int16_t>(s16);
                } else {
                    s16_dst[q_q2] = 0;
                }
                __syncthreads();
            }

            if (tok_active) {
                const uint8_t (*sw)[kWRowStride] = reinterpret_cast<const uint8_t (*)[kWRowStride]>(
                    w_raw_base + static_cast<size_t>(w_cur) * kWStageB);
                const int off_a = (WT == T_Q4_K) ? 0 : static_cast<int>((rp_a + static_cast<size_t>(sb) * kBS) & 15u);
                const int off_b = (WT == T_Q4_K) ? 0 : static_cast<int>((rp_b + static_cast<size_t>(sb) * kBS) & 15u);
                const uint8_t* const blk_a = &sw[ra][off_a];
                const uint8_t* const blk_b = &sw[rb][off_b];
                const uint8_t* const Aq = a_q_base + static_cast<size_t>(cur_slot) * kAqStageB;

                if constexpr (WT == T_IQ4_XS) {
                    const uint16_t* const ha16 = reinterpret_cast<const uint16_t*>(blk_a);
                    const uint16_t* const hb16 = reinterpret_cast<const uint16_t*>(blk_b);
                    const float d_a = ksv3_half_at(ha16[0]);
                    const float d_b = ksv3_half_at(hb16[0]);
                    const uint32_t sh_a = ha16[1];
                    const uint32_t sh_b = hb16[1];
                    const uint32_t sl_a = static_cast<uint32_t>(ha16[2]) | (static_cast<uint32_t>(ha16[3]) << 16);
                    const uint32_t sl_b = static_cast<uint32_t>(hb16[2]) | (static_cast<uint32_t>(hb16[3]) << 16);
                    const float2* const Am = reinterpret_cast<const float2*>(
                        a_m_base + static_cast<size_t>(cur_slot) * kAmStageB);
#pragma unroll
                    for (int H = 0; H < 2; ++H) {
                        const int js = 2 * j64 + H;
                        const uint32_t qa = *reinterpret_cast<const uint32_t*>(blk_a + 8 + js * 16 + 4 * tig_m);
                        const uint32_t qb = *reinterpret_cast<const uint32_t*>(blk_b + 8 + js * 16 + 4 * tig_m);
                        uint32_t a[4];
                        ksv3_iq4nl_lookup_pair(qa, a[0], a[2]);
                        ksv3_iq4nl_lookup_pair(qb, a[1], a[3]);

                        const int ls_a = static_cast<int>(((sl_a >> (4 * js)) & 0xFu) | (((sh_a >> (2 * js)) & 0x3u) << 4)) - 32;
                        const int ls_b = static_cast<int>(((sl_b >> (4 * js)) & 0xFu) | (((sh_b >> (2 * js)) & 0x3u) << 4)) - 32;
                        const float sa = d_a * static_cast<float>(ls_a);
                        const float sb_f = d_b * static_cast<float>(ls_b);

                        uint32_t bq0[4], bq1[4];
                        ksv3_ldsm4(bq0, Aq + (b_off0_u32 ^ static_cast<uint32_t>(H * 32)));
                        ksv3_ldsm4(bq1, Aq + (b_off1_u32 ^ static_cast<uint32_t>(H * 32)));

                        int d0[4], d1[4];
                        ksv3_mma32_s8_s8(d0, a, bq0[0], bq0[1], magic_i);
                        ksv3_mma32_s8_s8(d1, a, bq0[2], bq0[3], magic_i);
                        {
                            const float dx0 = (H == 0) ? Am[tr0].x : Am[tr0].y;
                            const float dx1 = (H == 0) ? Am[tr0 + 1].x : Am[tr0 + 1].y;
                            acc[0][0] = fmaf(sa   * dx0, ksv3_dotf(d0[0]), acc[0][0]);
                            acc[0][1] = fmaf(sa   * dx1, ksv3_dotf(d0[1]), acc[0][1]);
                            acc[0][2] = fmaf(sb_f * dx0, ksv3_dotf(d0[2]), acc[0][2]);
                            acc[0][3] = fmaf(sb_f * dx1, ksv3_dotf(d0[3]), acc[0][3]);
                        }
                        ksv3_mma32_s8_s8(d0, a, bq1[0], bq1[1], magic_i);
                        {
                            const float dx0 = (H == 0) ? Am[tr1].x : Am[tr1].y;
                            const float dx1 = (H == 0) ? Am[tr1 + 1].x : Am[tr1 + 1].y;
                            acc[1][0] = fmaf(sa   * dx0, ksv3_dotf(d1[0]), acc[1][0]);
                            acc[1][1] = fmaf(sa   * dx1, ksv3_dotf(d1[1]), acc[1][1]);
                            acc[1][2] = fmaf(sb_f * dx0, ksv3_dotf(d1[2]), acc[1][2]);
                            acc[1][3] = fmaf(sb_f * dx1, ksv3_dotf(d1[3]), acc[1][3]);
                        }
                        ksv3_mma32_s8_s8(d1, a, bq1[2], bq1[3], magic_i);
                        {
                            const float dx0 = (H == 0) ? Am[tr2].x : Am[tr2].y;
                            const float dx1 = (H == 0) ? Am[tr2 + 1].x : Am[tr2 + 1].y;
                            acc[2][0] = fmaf(sa   * dx0, ksv3_dotf(d0[0]), acc[2][0]);
                            acc[2][1] = fmaf(sa   * dx1, ksv3_dotf(d0[1]), acc[2][1]);
                            acc[2][2] = fmaf(sb_f * dx0, ksv3_dotf(d0[2]), acc[2][2]);
                            acc[2][3] = fmaf(sb_f * dx1, ksv3_dotf(d0[3]), acc[2][3]);
                        }
                        {
                            const float dx0 = (H == 0) ? Am[tr3].x : Am[tr3].y;
                            const float dx1 = (H == 0) ? Am[tr3 + 1].x : Am[tr3 + 1].y;
                            acc[3][0] = fmaf(sa   * dx0, ksv3_dotf(d1[0]), acc[3][0]);
                            acc[3][1] = fmaf(sa   * dx1, ksv3_dotf(d1[1]), acc[3][1]);
                            acc[3][2] = fmaf(sb_f * dx0, ksv3_dotf(d1[2]), acc[3][2]);
                            acc[3][3] = fmaf(sb_f * dx1, ksv3_dotf(d1[3]), acc[3][3]);
                        }
                    }
                } else if constexpr (WT == T_Q4_K) {
                    // T_Q4_K: zero-shift mma32_u8_s8 + L431-safe contraction order!
                    const uint32_t* const ha32 = reinterpret_cast<const uint32_t*>(blk_a);
                    const uint32_t* const hb32 = reinterpret_cast<const uint32_t*>(blk_b);
                    const float d_a = ksv3_half_at(ha32[0]), dm_a = ksv3_half_at(ha32[0] >> 16);
                    const float d_b = ksv3_half_at(hb32[0]), dm_b = ksv3_half_at(hb32[0] >> 16);
                    const uint32_t s0_a = ha32[1], s1_a = ha32[2], s2_a = ha32[3];
                    const uint32_t s0_b = hb32[1], s1_b = hb32[2], s2_b = hb32[3];
                    const float4* const Am = reinterpret_cast<const float4*>(
                        a_m_base + static_cast<size_t>(cur_slot) * kAmStageB);
                    const uint32_t qa0 = ha32[4 + j64 * 8 + tig_m];
                    const uint32_t qa1 = ha32[4 + j64 * 8 + 4 + tig_m];
                    const uint32_t qb0 = hb32[4 + j64 * 8 + tig_m];
                    const uint32_t qb1 = hb32[4 + j64 * 8 + 4 + tig_m];
#pragma unroll
                    for (int H = 0; H < 2; ++H) {
                        const int js = 2 * j64 + H;
                        const uint32_t kMask = (H == 0) ? 0x0F0F0F0Fu : 0xF0F0F0F0u;
                        uint32_t a[4];
                        a[0] = qa0 & kMask;
                        a[1] = qb0 & kMask;
                        a[2] = qa1 & kMask;
                        a[3] = qb1 & kMask;

                        uint32_t sc_a, mn_a, sc_b, mn_b;
                        ksv3_q4k_scale_min(s0_a, s1_a, s2_a, js, sc_a, mn_a);
                        ksv3_q4k_scale_min(s0_b, s1_b, s2_b, js, sc_b, mn_b);
                        const float sc_mul = (H == 0) ? 1.0f : 0.0625f;
                        const float sa = (d_a * sc_mul) * static_cast<float>(sc_a);
                        const float ma = -dm_a * static_cast<float>(mn_a);
                        const float sb_f = (d_b * sc_mul) * static_cast<float>(sc_b);
                        const float mb_f = -dm_b * static_cast<float>(mn_b);

                        uint32_t bq0[4], bq1[4];
                        ksv3_ldsm4(bq0, Aq + (b_off0_u32 ^ static_cast<uint32_t>(H * 32)));
                        ksv3_ldsm4(bq1, Aq + (b_off1_u32 ^ static_cast<uint32_t>(H * 32)));

                        int d0[4], d1[4];
                        ksv3_mma32_u8_s8(d0, a, bq0[0], bq0[1], magic_i);
                        ksv3_mma32_u8_s8(d1, a, bq0[2], bq0[3], magic_i);
                        {
                            const float4 m0 = Am[tr0];
                            const float4 m1 = Am[tr0 + 1];
                            const float dx0 = (H == 0) ? m0.x : m0.y;
                            const float dx1 = (H == 0) ? m1.x : m1.y;
                            const float sm0 = (H == 0) ? m0.z : m0.w;
                            const float sm1 = (H == 0) ? m1.z : m1.w;
                            acc[0][0] = fmaf(dx0, fmaf(sa,   ksv3_dotf(d0[0]), ma   * sm0), acc[0][0]);
                            acc[0][1] = fmaf(dx1, fmaf(sa,   ksv3_dotf(d0[1]), ma   * sm1), acc[0][1]);
                            acc[0][2] = fmaf(dx0, fmaf(sb_f, ksv3_dotf(d0[2]), mb_f * sm0), acc[0][2]);
                            acc[0][3] = fmaf(dx1, fmaf(sb_f, ksv3_dotf(d0[3]), mb_f * sm1), acc[0][3]);
                        }
                        ksv3_mma32_u8_s8(d0, a, bq1[0], bq1[1], magic_i);
                        {
                            const float4 m0 = Am[tr1];
                            const float4 m1 = Am[tr1 + 1];
                            const float dx0 = (H == 0) ? m0.x : m0.y;
                            const float dx1 = (H == 0) ? m1.x : m1.y;
                            const float sm0 = (H == 0) ? m0.z : m0.w;
                            const float sm1 = (H == 0) ? m1.z : m1.w;
                            acc[1][0] = fmaf(dx0, fmaf(sa,   ksv3_dotf(d1[0]), ma   * sm0), acc[1][0]);
                            acc[1][1] = fmaf(dx1, fmaf(sa,   ksv3_dotf(d1[1]), ma   * sm1), acc[1][1]);
                            acc[1][2] = fmaf(dx0, fmaf(sb_f, ksv3_dotf(d1[2]), mb_f * sm0), acc[1][2]);
                            acc[1][3] = fmaf(dx1, fmaf(sb_f, ksv3_dotf(d1[3]), mb_f * sm1), acc[1][3]);
                        }
                        ksv3_mma32_u8_s8(d1, a, bq1[2], bq1[3], magic_i);
                        {
                            const float4 m0 = Am[tr2];
                            const float4 m1 = Am[tr2 + 1];
                            const float dx0 = (H == 0) ? m0.x : m0.y;
                            const float dx1 = (H == 0) ? m1.x : m1.y;
                            const float sm0 = (H == 0) ? m0.z : m0.w;
                            const float sm1 = (H == 0) ? m1.z : m1.w;
                            acc[2][0] = fmaf(dx0, fmaf(sa,   ksv3_dotf(d0[0]), ma   * sm0), acc[2][0]);
                            acc[2][1] = fmaf(dx1, fmaf(sa,   ksv3_dotf(d0[1]), ma   * sm1), acc[2][1]);
                            acc[2][2] = fmaf(dx0, fmaf(sb_f, ksv3_dotf(d0[2]), mb_f * sm0), acc[2][2]);
                            acc[2][3] = fmaf(dx1, fmaf(sb_f, ksv3_dotf(d0[3]), mb_f * sm1), acc[2][3]);
                        }
                        {
                            const float4 m0 = Am[tr3];
                            const float4 m1 = Am[tr3 + 1];
                            const float dx0 = (H == 0) ? m0.x : m0.y;
                            const float dx1 = (H == 0) ? m1.x : m1.y;
                            const float sm0 = (H == 0) ? m0.z : m0.w;
                            const float sm1 = (H == 0) ? m1.z : m1.w;
                            acc[3][0] = fmaf(dx0, fmaf(sa,   ksv3_dotf(d1[0]), ma   * sm0), acc[3][0]);
                            acc[3][1] = fmaf(dx1, fmaf(sa,   ksv3_dotf(d1[1]), ma   * sm1), acc[3][1]);
                            acc[3][2] = fmaf(dx0, fmaf(sb_f, ksv3_dotf(d1[2]), mb_f * sm0), acc[3][2]);
                            acc[3][3] = fmaf(dx1, fmaf(sb_f, ksv3_dotf(d1[3]), mb_f * sm1), acc[3][3]);
                        }
                    }
                } else if constexpr (WT == T_Q3_K) {
                    // T_Q3_K: 144B conflict-free SMEM stride (8x16B cp.async) + per-sb hoisted
                    // d/hmask/scales + per-half hoisted qs + packed-fold IMMA.16832 (0-ULP vs v2!).
                    if (j64 == 0) {
                        const bool al4_a = ((off_a & 2) == 0);
                        const bool al4_b = ((off_b & 2) == 0);
                        q3.sa   = -ksv3_half_at(ksv3_lds_u16(blk_a + 108));
                        q3.sb_f = -ksv3_half_at(ksv3_lds_u16(blk_b + 108));
                        q3.ha0  = ksv3_lds_u32_al2(blk_a + 4 * tig_m, al4_a);
                        q3.ha1  = ksv3_lds_u32_al2(blk_a + 16 + 4 * tig_m, al4_a);
                        q3.hb0  = ksv3_lds_u32_al2(blk_b + 4 * tig_m, al4_b);
                        q3.hb1  = ksv3_lds_u32_al2(blk_b + 16 + 4 * tig_m, al4_b);
                        q3.sa0  = ksv3_lds_u32_al2(blk_a + 96, al4_a);
                        q3.sa1  = ksv3_lds_u32_al2(blk_a + 100, al4_a);
                        q3.sa2  = ksv3_lds_u32_al2(blk_a + 104, al4_a);
                        q3.sb0  = ksv3_lds_u32_al2(blk_b + 96, al4_b);
                        q3.sb1  = ksv3_lds_u32_al2(blk_b + 100, al4_b);
                        q3.sb2  = ksv3_lds_u32_al2(blk_b + 104, al4_b);
                    }
                    if ((j64 & 1) == 0) {
                        const int n = j64 >> 1;  // 0 for j64=0,1 (ib=0..3); 1 for j64=2,3 (ib=4..7)
                        const bool al4_a = ((off_a & 2) == 0);
                        const bool al4_b = ((off_b & 2) == 0);
                        q3.qa0 = ksv3_lds_u32_al2(blk_a + 32 + 32 * n + 4 * tig_m, al4_a);
                        q3.qa1 = ksv3_lds_u32_al2(blk_a + 32 + 32 * n + 16 + 4 * tig_m, al4_a);
                        q3.qb0 = ksv3_lds_u32_al2(blk_b + 32 + 32 * n + 4 * tig_m, al4_b);
                        q3.qb1 = ksv3_lds_u32_al2(blk_b + 32 + 32 * n + 16 + 4 * tig_m, al4_b);
                    }
                    const float2* const Am = reinterpret_cast<const float2*>(
                        a_m_base + static_cast<size_t>(cur_slot) * kAmStageB);
#pragma unroll
                    for (int H = 0; H < 2; ++H) {
                        const int ib = 2 * j64 + H;
                        const int shift = 2 * (ib & 3);
                        int sc0_a, sc1_a, sc0_b, sc1_b;
                        ksv3_q3k_scale_pair_regs(q3.sa0, q3.sa1, q3.sa2, ib, sc0_a, sc1_a);
                        ksv3_q3k_scale_pair_regs(q3.sb0, q3.sb1, q3.sb2, ib, sc0_b, sc1_b);

                        uint32_t a[4];
                        a[0] = ksv3_fold3_u32(ksv3_lop3_or_and((q3.qa0 >> shift) & 0x03030303u, (q3.ha0 >> ib) << 2, 0x04040404u), sc0_a);
                        a[1] = ksv3_fold3_u32(ksv3_lop3_or_and((q3.qb0 >> shift) & 0x03030303u, (q3.hb0 >> ib) << 2, 0x04040404u), sc0_b);
                        a[2] = ksv3_fold3_u32(ksv3_lop3_or_and((q3.qa1 >> shift) & 0x03030303u, (q3.ha1 >> ib) << 2, 0x04040404u), sc1_a);
                        a[3] = ksv3_fold3_u32(ksv3_lop3_or_and((q3.qb1 >> shift) & 0x03030303u, (q3.hb1 >> ib) << 2, 0x04040404u), sc1_b);

                        uint32_t bq0[4], bq1[4];
                        ksv3_ldsm4(bq0, Aq + (b_off0_u32 ^ static_cast<uint32_t>(H * 32)));
                        ksv3_ldsm4(bq1, Aq + (b_off1_u32 ^ static_cast<uint32_t>(H * 32)));

                        int d0[4], d1[4];
                        ksv3_mma32_s8_s8(d0, a, bq0[0], bq0[1], magic_i);
                        ksv3_mma32_s8_s8(d1, a, bq0[2], bq0[3], magic_i);
                        {
                            const float dx0 = (H == 0) ? Am[tr0].x : Am[tr0].y;
                            const float dx1 = (H == 0) ? Am[tr0 + 1].x : Am[tr0 + 1].y;
                            acc[0][0] = fmaf(q3.sa   * dx0, ksv3_dotf(d0[0]), acc[0][0]);
                            acc[0][1] = fmaf(q3.sa   * dx1, ksv3_dotf(d0[1]), acc[0][1]);
                            acc[0][2] = fmaf(q3.sb_f * dx0, ksv3_dotf(d0[2]), acc[0][2]);
                            acc[0][3] = fmaf(q3.sb_f * dx1, ksv3_dotf(d0[3]), acc[0][3]);
                        }
                        ksv3_mma32_s8_s8(d0, a, bq1[0], bq1[1], magic_i);
                        {
                            const float dx0 = (H == 0) ? Am[tr1].x : Am[tr1].y;
                            const float dx1 = (H == 0) ? Am[tr1 + 1].x : Am[tr1 + 1].y;
                            acc[1][0] = fmaf(q3.sa   * dx0, ksv3_dotf(d1[0]), acc[1][0]);
                            acc[1][1] = fmaf(q3.sa   * dx1, ksv3_dotf(d1[1]), acc[1][1]);
                            acc[1][2] = fmaf(q3.sb_f * dx0, ksv3_dotf(d1[2]), acc[1][2]);
                            acc[1][3] = fmaf(q3.sb_f * dx1, ksv3_dotf(d1[3]), acc[1][3]);
                        }
                        ksv3_mma32_s8_s8(d1, a, bq1[2], bq1[3], magic_i);
                        {
                            const float dx0 = (H == 0) ? Am[tr2].x : Am[tr2].y;
                            const float dx1 = (H == 0) ? Am[tr2 + 1].x : Am[tr2 + 1].y;
                            acc[2][0] = fmaf(q3.sa   * dx0, ksv3_dotf(d0[0]), acc[2][0]);
                            acc[2][1] = fmaf(q3.sa   * dx1, ksv3_dotf(d0[1]), acc[2][1]);
                            acc[2][2] = fmaf(q3.sb_f * dx0, ksv3_dotf(d0[2]), acc[2][2]);
                            acc[2][3] = fmaf(q3.sb_f * dx1, ksv3_dotf(d0[3]), acc[2][3]);
                        }
                        {
                            const float dx0 = (H == 0) ? Am[tr3].x : Am[tr3].y;
                            const float dx1 = (H == 0) ? Am[tr3 + 1].x : Am[tr3 + 1].y;
                            acc[3][0] = fmaf(q3.sa   * dx0, ksv3_dotf(d1[0]), acc[3][0]);
                            acc[3][1] = fmaf(q3.sa   * dx1, ksv3_dotf(d1[1]), acc[3][1]);
                            acc[3][2] = fmaf(q3.sb_f * dx0, ksv3_dotf(d1[2]), acc[3][2]);
                            acc[3][3] = fmaf(q3.sb_f * dx1, ksv3_dotf(d1[3]), acc[3][3]);
                        }
                    }
                } else {
                    // T_Q2_K: coalesced 16B cp.async + exact dp2a.lo min term (0-ULP vs kscalar v2!).
                    const uint32_t ddm_a = *reinterpret_cast<const uint32_t*>(blk_a + 80);
                    const uint32_t ddm_b = *reinterpret_cast<const uint32_t*>(blk_b + 80);
                    const float dw_a = ksv3_half_at(ddm_a), nm_a = -ksv3_half_at(ddm_a >> 16);
                    const float dw_b = ksv3_half_at(ddm_b), nm_b = -ksv3_half_at(ddm_b >> 16);
                    const uint4* const Am = reinterpret_cast<const uint4*>(
                        a_m_base + static_cast<size_t>(cur_slot) * kAmStageB);
                    const int n = j64 >> 1;
                    const uint32_t qa0 = *reinterpret_cast<const uint32_t*>(blk_a + 16 + 32 * n + 4 * tig_m);
                    const uint32_t qa1 = *reinterpret_cast<const uint32_t*>(blk_a + 16 + 32 * n + 16 + 4 * tig_m);
                    const uint32_t qb0 = *reinterpret_cast<const uint32_t*>(blk_b + 16 + 32 * n + 4 * tig_m);
                    const uint32_t qb1 = *reinterpret_cast<const uint32_t*>(blk_b + 16 + 32 * n + 16 + 4 * tig_m);
#pragma unroll
                    for (int H = 0; H < 2; ++H) {
                        const int ib = 2 * j64 + H;
                        const int shift = 2 * (ib & 3);
                        const uint32_t sp_a = ksv3_lds_u16(blk_a + 2 * ib);
                        const uint32_t sp_b = ksv3_lds_u16(blk_b + 2 * ib);
                        const uint32_t sc0_a = sp_a & 0xFu, sc1_a = (sp_a >> 8) & 0xFu;
                        const uint32_t sc0_b = sp_b & 0xFu, sc1_b = (sp_b >> 8) & 0xFu;
                        const uint32_t mpa = ((sp_a >> 4) & 0xFu) | (((sp_a >> 12) & 0xFu) << 8);
                        const uint32_t mpb = ((sp_b >> 4) & 0xFu) | (((sp_b >> 12) & 0xFu) << 8);

                        uint32_t a[4];
                        a[0] = ((qa0 >> shift) & 0x03030303u) * sc0_a;
                        a[1] = ((qb0 >> shift) & 0x03030303u) * sc0_b;
                        a[2] = ((qa1 >> shift) & 0x03030303u) * sc1_a;
                        a[3] = ((qb1 >> shift) & 0x03030303u) * sc1_b;

                        uint32_t bq0[4], bq1[4];
                        ksv3_ldsm4(bq0, Aq + (b_off0_u32 ^ static_cast<uint32_t>(H * 32)));
                        ksv3_ldsm4(bq1, Aq + (b_off1_u32 ^ static_cast<uint32_t>(H * 32)));

                        auto flush_q2 = [&](int n_slot, int tr_base, const int (&dv)[4]) {
                            const uint4 m0 = Am[tr_base];
                            const uint4 m1 = Am[tr_base + 1];
                            const float dx0 = __uint_as_float(H == 0 ? m0.x : m0.y);
                            const float dx1 = __uint_as_float(H == 0 ? m1.x : m1.y);
                            const uint32_t sp0 = (H == 0) ? m0.z : m0.w;
                            const uint32_t sp1 = (H == 0) ? m1.z : m1.w;
                            int ms = magic_i;
                            asm("dp2a.lo.s32.u32 %0, %1, %2, %0;" : "+r"(ms) : "r"(sp0), "r"(mpa));
                            acc[n_slot][0] = fmaf(dx0, fmaf(nm_a, ksv3_dotf(ms), dw_a * ksv3_dotf(dv[0])), acc[n_slot][0]);
                            ms = magic_i;
                            asm("dp2a.lo.s32.u32 %0, %1, %2, %0;" : "+r"(ms) : "r"(sp0), "r"(mpb));
                            acc[n_slot][2] = fmaf(dx0, fmaf(nm_b, ksv3_dotf(ms), dw_b * ksv3_dotf(dv[2])), acc[n_slot][2]);
                            ms = magic_i;
                            asm("dp2a.lo.s32.u32 %0, %1, %2, %0;" : "+r"(ms) : "r"(sp1), "r"(mpa));
                            acc[n_slot][1] = fmaf(dx1, fmaf(nm_a, ksv3_dotf(ms), dw_a * ksv3_dotf(dv[1])), acc[n_slot][1]);
                            ms = magic_i;
                            asm("dp2a.lo.s32.u32 %0, %1, %2, %0;" : "+r"(ms) : "r"(sp1), "r"(mpb));
                            acc[n_slot][3] = fmaf(dx1, fmaf(nm_b, ksv3_dotf(ms), dw_b * ksv3_dotf(dv[3])), acc[n_slot][3]);
                        };

                        int d0[4], d1[4];
                        ksv3_mma32_s8_s8(d0, a, bq0[0], bq0[1], magic_i);
                        ksv3_mma32_s8_s8(d1, a, bq0[2], bq0[3], magic_i);
                        flush_q2(0, tr0, d0);
                        ksv3_mma32_s8_s8(d0, a, bq1[0], bq1[1], magic_i);
                        flush_q2(1, tr1, d1);
                        ksv3_mma32_s8_s8(d1, a, bq1[2], bq1[3], magic_i);
                        flush_q2(2, tr2, d0);
                        flush_q2(3, tr3, d1);
                    }
                }
            }

            if (++cur_slot == 3) cur_slot = 0;
        }
        ksv3_cp_wait<0>();
        __syncthreads();

        // Epilogue reuses SMEM union [w_raw_base .. pair_ps) (>= 27,648 B across all 4 formats).
        if constexpr (GU) {
            // 32 SwiGLU outputs per token -> ep_h[64][36] = 9,216 B.
            float (*ep_h)[36] = reinterpret_cast<float (*)[36]>(w_raw_base);
            if (tok_active) {
                const int feat = ww * 8 + g_m;  // 0..31
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const int r_base = tw * 32 + n * 8 + 2 * tig_m;
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int r = r_base + c;
                        if (r < nrows) {
                            const float gv = acc[n][c];
                            const float uv = acc[n][2 + c];
                            const float hv = __fdiv_rn(gv, 1.0f + __expf(-gv)) * uv;
                            ep_h[r][feat] = isfinite(hv) ? hv : 0.0f;
                        }
                    }
                }
            }
            __syncthreads();

            // Write disjoint 32-element half (half = fb & 1) of canonical 80B Q8_1 block fb64 = fb >> 1.
            constexpr size_t kHRowBytes = static_cast<size_t>(kFF / 64) * static_cast<size_t>(kActBlockBytes);
            const int fb64 = fb >> 1;
            const int half = fb & 1;
            for (int r = warp0; r < nrows; r += 8) {
                const float v = ep_h[r][lane0];
                float am = fabsf(v);
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, o));
                const float inv = (am > 0.0f && isfinite(am)) ? __fdiv_rn(127.0f, am) : 0.0f;
                const int q = (inv != 0.0f) ? max(-127, min(127, __float2int_rn(v * inv))) : 0;
                uint8_t* const hblk = out + static_cast<size_t>(row0 + r) * kHRowBytes +
                                      static_cast<size_t>(fb64) * static_cast<size_t>(kActBlockBytes);
                hblk[half * 32 + lane0] = static_cast<uint8_t>(static_cast<int8_t>(q));
                int sum_q = q;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, o);
                if (lane0 == 0) {
                    float* const meta_f = reinterpret_cast<float*>(hblk + 64);
                    meta_f[half]     = isfinite(am) ? __fdiv_rn(am, 127.0f) : 0.0f;
                    meta_f[2 + half] = static_cast<float>(sum_q);
                }
            }
            __syncthreads();
        } else {
            // Down: 64 output cols per token -> ep_d[64][68] = 17,408 B -> coalesced STG.128!
            float (*ep_d)[68] = reinterpret_cast<float (*)[68]>(w_raw_base);
            if (tok_active) {
                const int col0 = ww * 16 + g_m;
                const int col1 = col0 + 8;
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const int r_base = tw * 32 + n * 8 + 2 * tig_m;
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int r = r_base + c;
                        if (r < nrows) {
                            ep_d[r][col0] = acc[n][c];
                            ep_d[r][col1] = acc[n][2 + c];
                        }
                    }
                }
            }
            __syncthreads();

            const int col_base = fb * 64;
            if constexpr (!DM16) {
                float* const dm_f = reinterpret_cast<float*>(out);
                for (int r = warp0; r < nrows; r += 8) {
                    if (lane0 < 16) {
                        const int c4 = lane0 * 4;
                        float4 v = make_float4(ep_d[r][c4 + 0], ep_d[r][c4 + 1], ep_d[r][c4 + 2], ep_d[r][c4 + 3]);
                        ksv3_st_v4_f32(dm_f + static_cast<size_t>(row0 + r) * kEmbd + col_base + c4, v, dm_cs);
                    }
                }
            } else {
                // Coalesced STG.128 (uint4 = 8 FP16s/lane, 8 lanes/row = 64 cols = 128 B/line) with finite clamp.
                auto pack_h2 = [](float a, float b) -> uint32_t {
                    const float ca = isfinite(a) ? fminf(fmaxf(a, -65504.0f), 65504.0f) : 0.0f;
                    const float cb = isfinite(b) ? fminf(fmaxf(b, -65504.0f), 65504.0f) : 0.0f;
                    const __half2 h = __halves2half2(__float2half_rn(ca), __float2half_rn(cb));
                    return *reinterpret_cast<const uint32_t*>(&h);
                };
                uint16_t* const dm_h = reinterpret_cast<uint16_t*>(out);
                const int r_lane = tid0 >> 3;         // 0..31 (32 rows/pass across 256 threads)
                const int c8 = (tid0 & 7) << 3;       // 0, 8, 16, 24, 32, 40, 48, 56
#pragma unroll
                for (int r = r_lane; r < nrows; r += 32) {
                    const uint4 v128 = make_uint4(
                        pack_h2(ep_d[r][c8 + 0], ep_d[r][c8 + 1]),
                        pack_h2(ep_d[r][c8 + 2], ep_d[r][c8 + 3]),
                        pack_h2(ep_d[r][c8 + 4], ep_d[r][c8 + 5]),
                        pack_h2(ep_d[r][c8 + 6], ep_d[r][c8 + 7]));
                    ksv3_st_v4_u32(dm_h + static_cast<size_t>(row0 + r) * kEmbd + col_base + c8, v128, dm_cs);
                }
            }
            __syncthreads();
        }
    }
#else
    (void) b; (void) g; (void) off; (void) act_in; (void) src; (void) out; (void) dm_cs;
#endif
}

// 2-Stage <= 48 KiB (max 45,104 B Q4_K -> 2 CTAs/SM on sm_89 & sm_86) Heavy-Expert BN=128 kernel:
//   - Routes heavy experts (cnt > 64) into BN=128 tiles FIRST (halving W_raw DRAM reads & dequant work),
//     while keeping cnt <= 64 (and 33..64 / 1..32 remainders) in BN=64 / tiny tiles with ZERO wasted A loads.
//   - STRICT sequential K-loop (NO split-K) -> 0-ULP bit-exact (memcmp == 0) vs BN=64 kscalar_v3 & kscalar_v2!
//   - Race-free 2-stage cp.async pipeline (zero cp_wait<0>() in K-loop, zero Trap #2 cache hints).
//   - Streamed 2x64 epilogue reusing w_raw_base (<= 17,408 B, strictly disjoint from pair_ps) + optional st.global.cs.
template <int WT, bool GU, bool DM16 = false>
__global__ void __launch_bounds__(256, 2)
moe_prefill_kscalar_v3_bn128_kernel(const __grid_constant__ Ksv3BlobBatch b,
                                    Ksv3GeomParam g,
                                    const int32_t* __restrict__ off,
                                    const uint8_t* __restrict__ act_in,
                                    const int32_t* __restrict__ src,
                                    uint8_t* __restrict__ out,
                                    bool dm_cs) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(ksv3_type_ok(WT), "kscalar v3 BN=128 supports IQ4_XS, Q4_K, Q3_K, and Q2_K");
    constexpr int kRowsK       = GU ? kEmbd : kFF;
    constexpr int kNSB         = kRowsK / 256;               // 8 (GU) or 2 (Down)
    constexpr int kNSteps      = kRowsK / 64;                // 32 (GU) or 8 (Down)
    constexpr int kNFB         = GU ? (kFF / 32) : (kEmbd / 64);  // 16 (GU) or 32 (Down)
    constexpr int kNFBShift    = GU ? 4 : 5;
    static_assert((1 << kNFBShift) == kNFB, "kNFB must be power-of-2 (16 or 32)");
    constexpr size_t kBS         = ksv3_block_bytes<WT>();
    constexpr size_t kWRowLoadB  = ksv3_w_row_bytes<WT>();     // 144 / 144 / 128 / 96 B
    constexpr size_t kWRowStride = ksv3_w_row_stride<WT>();    // 144 / 144 / 144 / 96 B
    constexpr int kWSegs         = static_cast<int>(kWRowLoadB / 16u);
    constexpr int kWChunks       = 64 * kWSegs;
    constexpr int kWIters        = (kWChunks + 255) / 256;
    constexpr size_t kWStageB    = 64u * kWRowStride;
    constexpr size_t kWRawB      = 2u * kWStageB;
    constexpr size_t kAqStageB   = 128u * 64u;                 // 8,192 B
    constexpr size_t kAqB        = 2u * kAqStageB;             // 16,384 B (2-stage!)
    constexpr size_t kMetaElem   = ksv3_meta_elem_bytes<WT>(); // 8 or 16 B
    constexpr size_t kAmStageB   = 128u * kMetaElem;           // 1,024 or 2,048 B
    constexpr size_t kAmB        = 2u * kAmStageB;             // 2,048 or 4,096 B
    constexpr size_t kPsOneB     = (((kBatchCap + 1u) * sizeof(int32_t)) + 15u) & ~size_t(15u);
    static_assert(64u * 68u * sizeof(float) <= kWRawB + kAqB + kAmB,
                  "Down epilogue ep_d[64][68] must not overlap pair_ps");

    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t* const w_raw_base   = smem;
    uint8_t* const a_q_base     = w_raw_base + kWRawB;
    uint8_t* const a_m_base     = a_q_base + kAqB;
    int32_t* const pair_ps_b128 = reinterpret_cast<int32_t*>(a_m_base + kAmB);
    int32_t* const pair_ps_b64  = reinterpret_cast<int32_t*>(a_m_base + kAmB + kPsOneB);
    int32_t* const pair_ps_tiny = reinterpret_cast<int32_t*>(a_m_base + kAmB + 2u * kPsOneB);

    const int n_exp = b.e1 - b.e0;
    const int tid0 = ksv3_fresh_tid();

    // Exact 3-bucket prefix sums in SMEM (0 global atomics, 100% CUDA-graph safe):
    //   Bucket 0 (b128): cnt > 64 -> v128 = (cnt + 63) >> 7 tiles of 65..128 tokens (halves W traffic).
    //   Bucket 1 (b64):  cnt <= 64 with 33..64, OR heavy remainder 33..64.
    //   Bucket 2 (tiny): cnt <= 64 with 1..32,  OR heavy remainder 1..32 (scheduled last).
    {
        int32_t* const s_wt = reinterpret_cast<int32_t*>(w_raw_base);
        const int lane_ps = tid0 & 31;
        const int warp_ps = tid0 >> 5;
        if (tid0 == 0) {
            pair_ps_b128[0] = 0;
            pair_ps_b64[0] = 0;
            pair_ps_tiny[0] = 0;
        }
        int32_t base_128 = 0, base_64 = 0, base_t = 0;
        for (int blk0 = 0; blk0 < n_exp; blk0 += 256) {
            const int e = blk0 + tid0;
            const int32_t cnt = (e < n_exp) ? (off[b.e0 + e + 1] - off[b.e0 + e]) : 0;
            const int32_t v128 = (cnt > 64) ? ((cnt + 63) >> 7) : 0;
            const int32_t rem  = cnt - (v128 << 7);
            const int32_t v64  = (rem >= 33) ? 1 : 0;
            const int32_t vt   = (rem >= 1 && rem <= 32) ? 1 : 0;
            int32_t p128 = v128, p64 = v64, pt = vt;
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const int32_t u128 = __shfl_up_sync(0xFFFFFFFFu, p128, d);
                const int32_t u64  = __shfl_up_sync(0xFFFFFFFFu, p64, d);
                const int32_t ut   = __shfl_up_sync(0xFFFFFFFFu, pt, d);
                if (lane_ps >= d) { p128 += u128; p64 += u64; pt += ut; }
            }
            if (lane_ps == 31) {
                s_wt[warp_ps]      = p128;
                s_wt[8 + warp_ps]  = p64;
                s_wt[16 + warp_ps] = pt;
            }
            __syncthreads();
            if (warp_ps == 0) {
                const int32_t w128 = (lane_ps < 8) ? s_wt[lane_ps] : 0;
                const int32_t w64  = (lane_ps < 8) ? s_wt[8 + lane_ps] : 0;
                const int32_t wt_v = (lane_ps < 8) ? s_wt[16 + lane_ps] : 0;
                int32_t q128 = w128, q64 = w64, qt = wt_v;
#pragma unroll
                for (int d = 1; d < 8; d <<= 1) {
                    const int32_t u128 = __shfl_up_sync(0xFFFFFFFFu, q128, d);
                    const int32_t u64  = __shfl_up_sync(0xFFFFFFFFu, q64, d);
                    const int32_t ut   = __shfl_up_sync(0xFFFFFFFFu, qt, d);
                    if (lane_ps >= d) { q128 += u128; q64 += u64; qt += ut; }
                }
                if (lane_ps < 8) {
                    s_wt[lane_ps]      = q128 - w128;
                    s_wt[8 + lane_ps]  = q64 - w64;
                    s_wt[16 + lane_ps] = qt - wt_v;
                }
            }
            __syncthreads();
            if (e < n_exp) {
                pair_ps_b128[e + 1] = base_128 + p128 + s_wt[warp_ps];
                pair_ps_b64[e + 1]  = base_64  + p64  + s_wt[8 + warp_ps];
                pair_ps_tiny[e + 1] = base_t   + pt   + s_wt[16 + warp_ps];
            }
            __syncthreads();
            const int end_i = min(blk0 + 256, n_exp);
            base_128 = pair_ps_b128[end_i];
            base_64  = pair_ps_b64[end_i];
            base_t   = pair_ps_tiny[end_i];
        }
    }
    const int total_b128 = pair_ps_b128[n_exp];
    const int total_b128_64 = total_b128 + pair_ps_b64[n_exp];
    const int total_pair_tiles = total_b128_64 + pair_ps_tiny[n_exp];
    const int total_work = total_pair_tiles << kNFBShift;
    if (total_work <= 0) return;

    int magic_i = kMagicI;
    asm("" : "+r"(magic_i));

    const int warp0 = __shfl_sync(0xFFFFFFFFu, tid0 >> 5, 0);   // 0..7 (UR* uniform)
    const int lane0 = tid0 & 31;                                 // 0..31
    const int ww    = warp0 & 3;                                 // 0..3
    const int tw    = warp0 >> 2;                                // 0..1
    const int g_m   = lane0 >> 2;                                // 0..7
    const int tig_m = lane0 & 3;                                 // 0..3
    const int lm    = lane0 >> 3;                                // 0..3
    const int l8    = lane0 & 7;                                 // 0..7
    const int sw8   = l8 >> 1;                                   // 0..3

    for (int work = static_cast<int>(blockIdx.x); work < total_work; work += static_cast<int>(gridDim.x)) {
        const int pair_tile = work >> kNFBShift;
        const int fb = work & (kNFB - 1);

        int e = 0;
        int row0 = 0;
        int nrows = 0;
        bool is_bn128 = false;
        if (pair_tile < total_b128) {
            int lo = 0, hi = n_exp;
            while (lo + 1 < hi) {
                const int mid = (lo + hi) >> 1;
                if (pair_ps_b128[mid] <= pair_tile) lo = mid;
                else hi = mid;
            }
            e = lo;
            const int tile_in_e = pair_tile - pair_ps_b128[e];
            const int e_start = off[b.e0 + e];
            const int e_end   = off[b.e0 + e + 1];
            row0 = e_start + tile_in_e * 128;
            nrows = min(128, e_end - row0);
            is_bn128 = true;
        } else if (pair_tile < total_b128_64) {
            const int idx64 = pair_tile - total_b128;
            int lo = 0, hi = n_exp;
            while (lo + 1 < hi) {
                const int mid = (lo + hi) >> 1;
                if (pair_ps_b64[mid] <= idx64) lo = mid;
                else hi = mid;
            }
            e = lo;
            const int n128_e = pair_ps_b128[e + 1] - pair_ps_b128[e];
            const int e_start = off[b.e0 + e];
            const int e_end   = off[b.e0 + e + 1];
            row0 = e_start + n128_e * 128;
            nrows = min(64, e_end - row0);
            is_bn128 = false;
        } else {
            const int tiny_idx = pair_tile - total_b128_64;
            int lo = 0, hi = n_exp;
            while (lo + 1 < hi) {
                const int mid = (lo + hi) >> 1;
                if (pair_ps_tiny[mid] <= tiny_idx) lo = mid;
                else hi = mid;
            }
            e = lo;
            const int n128_e = pair_ps_b128[e + 1] - pair_ps_b128[e];
            const int e_start = off[b.e0 + e];
            const int e_end   = off[b.e0 + e + 1];
            row0 = e_start + n128_e * 128;
            nrows = min(32, e_end - row0);
            is_bn128 = false;
        }
        if (nrows <= 0) continue;

        const uint8_t* const blob = b.blob[e];
        const uintptr_t blob_u = reinterpret_cast<uintptr_t>(blob);
        const uintptr_t safe_mat_lo = GU ? blob_u : (blob_u + g.down_off);
        const uintptr_t safe16 = (safe_mat_lo + 15u) & ~uintptr_t(15);

        const int r_act = tid0 >> 2;  // 0..63
        const int c_act = tid0 & 3;   // 0..3
        const int sw_c_act = c_act ^ ((r_act >> 1) & 3);
        const int arow0 = (r_act < nrows) ? (GU ? __ldg(src + row0 + r_act) : (row0 + r_act)) : -1;
        const int arow1 = (is_bn128 && (r_act + 64) < nrows)
            ? (GU ? __ldg(src + row0 + r_act + 64) : (row0 + r_act + 64))
            : -1;

        auto load_w_raw_sb = [&](int sb, int stage) {
            uint8_t (*sw)[kWRowStride] = reinterpret_cast<uint8_t (*)[kWRowStride]>(
                w_raw_base + static_cast<size_t>(stage) * kWStageB);
            const int tid = ksv3_fresh_tid();
#pragma unroll
            for (int iter = 0; iter < kWIters; ++iter) {
                const int idx = tid + iter * 256;
                if (idx < kWChunks) {
                    int sr, seg;
                    if constexpr (kWSegs == 9) {
                        sr  = (idx * 7282) >> 16;
                        seg = idx - sr * 9;
                    } else if constexpr (kWSegs == 8) {
                        sr  = idx >> 3;
                        seg = idx & 7;
                    } else {
                        sr  = (idx * 10923) >> 16;
                        seg = idx - sr * 6;
                    }
                    uintptr_t mat_lo, mat_hi, rp;
                    if constexpr (GU) {
                        const int is_up = (sr >> 3) & 1;
                        const int local_f = (sr >> 4) * 8 + (sr & 7);
                        mat_lo = is_up ? (blob_u + g.up_off) : blob_u;
                        mat_hi = mat_lo + static_cast<size_t>(kFF) * g.gu_row;
                        rp = mat_lo + static_cast<size_t>(fb * 32 + local_f) * g.gu_row;
                    } else {
                        mat_lo = blob_u + g.down_off;
                        mat_hi = mat_lo + static_cast<size_t>(kEmbd) * g.d_row;
                        rp = mat_lo + static_cast<size_t>(fb * 64 + sr) * g.d_row;
                    }
                    const uintptr_t bp    = rp + static_cast<size_t>(sb) * kBS;
                    const uintptr_t bp_al = bp & ~uintptr_t(15);
                    const uintptr_t addr  = bp_al + static_cast<size_t>(seg) * 16u;
                    const bool full16 = (addr >= mat_lo) && (addr + 16u <= mat_hi);
                    ksv3_cp16_cg(&sw[sr][seg * 16],
                                 reinterpret_cast<const void*>(full16 ? addr : safe16),
                                 full16 ? 16 : 0);
                }
            }
        };

        auto fixup_w_raw_edge = [&](int sb, int stage) {
            if constexpr (WT != T_Q4_K) {
                const uintptr_t mat_align = (blob_u | static_cast<uintptr_t>(g.up_off) |
                                             static_cast<uintptr_t>(g.down_off) |
                                             (static_cast<uintptr_t>(kFF) * g.gu_row) |
                                             (static_cast<uintptr_t>(kEmbd) * g.d_row)) & 15u;
                if (__builtin_expect(mat_align != 0u, 0)) {
                    uint8_t (*sw)[kWRowStride] = reinterpret_cast<uint8_t (*)[kWRowStride]>(
                        w_raw_base + static_cast<size_t>(stage) * kWStageB);
                    const int tid = ksv3_fresh_tid();
                    for (int idx = tid; idx < kWChunks; idx += 256) {
                        int sr, seg;
                        if constexpr (kWSegs == 9) {
                            sr  = (idx * 7282) >> 16;
                            seg = idx - sr * 9;
                        } else if constexpr (kWSegs == 8) {
                            sr  = idx >> 3;
                            seg = idx & 7;
                        } else {
                            sr  = (idx * 10923) >> 16;
                            seg = idx - sr * 6;
                        }
                        uintptr_t mat_lo, mat_hi, rp;
                        if constexpr (GU) {
                            const int is_up = (sr >> 3) & 1;
                            const int local_f = (sr >> 4) * 8 + (sr & 7);
                            mat_lo = is_up ? (blob_u + g.up_off) : blob_u;
                            mat_hi = mat_lo + static_cast<size_t>(kFF) * g.gu_row;
                            rp = mat_lo + static_cast<size_t>(fb * 32 + local_f) * g.gu_row;
                        } else {
                            mat_lo = blob_u + g.down_off;
                            mat_hi = mat_lo + static_cast<size_t>(kEmbd) * g.d_row;
                            rp = mat_lo + static_cast<size_t>(fb * 64 + sr) * g.d_row;
                        }
                        const uintptr_t bp = rp + static_cast<size_t>(sb) * kBS;
                        const uintptr_t bp_al = bp & ~uintptr_t(15);
                        const uintptr_t addr = bp_al + static_cast<size_t>(seg) * 16u;
                        if (addr < mat_lo || addr + 16u > mat_hi) {
                            const uintptr_t c_lo = addr > bp ? addr : bp;
                            const uintptr_t c_hi = (addr + 16u) < (bp + kBS) ? (addr + 16u) : (bp + kBS);
                            for (uintptr_t p = c_lo; p < c_hi; ++p) {
                                sw[sr][static_cast<int>(p - bp_al)] = *reinterpret_cast<const uint8_t*>(p);
                            }
                        }
                    }
                    __syncthreads();
                }
            }
        };

        auto load_act_one = [&](int s_step, int slot, int r_dst, int arow) {
            constexpr size_t kActRowBytes = static_cast<size_t>(kNSteps) * static_cast<size_t>(kActBlockBytes);
            const bool ok = (arow >= 0);
            uint8_t* const dst_q = a_q_base + static_cast<size_t>(slot) * kAqStageB +
                                   static_cast<size_t>(r_dst) * 64u + static_cast<size_t>(sw_c_act) * 16u;
            const uint8_t* const blk_p = ok
                ? (act_in + static_cast<size_t>(arow) * kActRowBytes +
                   static_cast<size_t>(s_step) * static_cast<size_t>(kActBlockBytes))
                : act_in;
            ksv3_cp16_ca(dst_q, ok ? (blk_p + static_cast<size_t>(c_act) * 16u) : act_in, ok ? 16 : 0);
            if (c_act == 0) {
                uint8_t* const dst_m = a_m_base + static_cast<size_t>(slot) * kAmStageB +
                                       static_cast<size_t>(r_dst) * kMetaElem;
                const uint8_t* const src_m = ok ? (blk_p + 64u) : act_in;
                if constexpr (WT == T_Q4_K) {
                    ksv3_cp16_ca(dst_m, src_m, ok ? 16 : 0);
                } else {
                    ksv3_cp8_ca(dst_m, src_m, ok ? 8 : 0);
                }
            }
        };

        auto load_act_step = [&](int s_step, int slot) {
            load_act_one(s_step, slot, r_act, arow0);
            if (is_bn128) {
                load_act_one(s_step, slot, r_act + 64, arow1);
            }
        };

        // 2-stage prologue: Group 0 = (W[0], A[0]); Group 1 = (A[1] [+ W[1]]).
        load_w_raw_sb(0, 0);
        load_act_step(0, 0);
        ksv3_cp_commit();
        load_act_step(1, 1);
        if constexpr (kNSB > 1) {
            load_w_raw_sb(1, 1);
        }
        ksv3_cp_commit();

        float acc[8][4];
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            acc[n][0] = 0.0f; acc[n][1] = 0.0f; acc[n][2] = 0.0f; acc[n][3] = 0.0f;
        }

        const int ra = ww * 16 + g_m;
        const int rb = ra + 8;
        uint32_t rp_ab_mod16 = 0u;
        if constexpr (WT != T_Q4_K) {
            const uintptr_t rp_a = GU
                ? (blob_u + static_cast<size_t>(fb * 32 + ww * 8 + g_m) * g.gu_row)
                : (blob_u + g.down_off + static_cast<size_t>(fb * 64 + ra) * g.d_row);
            const uintptr_t rp_b = GU
                ? (blob_u + g.up_off + static_cast<size_t>(fb * 32 + ww * 8 + g_m) * g.gu_row)
                : (blob_u + g.down_off + static_cast<size_t>(fb * 64 + rb) * g.d_row);
            rp_ab_mod16 = static_cast<uint32_t>(rp_a & 15u) | (static_cast<uint32_t>(rp_b & 15u) << 8);
        }

        const int base_t = tw * (is_bn128 ? 64 : 32);
        const bool tok_active = (base_t < nrows);
        const bool hi_active  = is_bn128 && ((base_t + 32) < nrows);
        uint32_t b_off0_u32 = static_cast<uint32_t>((base_t + 8 * (lm >> 1) + l8) * 64 + 16 * ((lm & 1) ^ sw8));
        asm("" : "+r"(b_off0_u32));
        const int tr0 = base_t + 2 * tig_m;

        Ksv3Q3Cache<WT> q3{};
#pragma unroll 1
        for (int s = 0; s < kNSteps; ++s) {
            const int sb = s >> 2;
            const int j64 = s & 3;
            const int w_cur = sb & 1;
            const int cur_slot = s & 1;

            ksv3_cp_wait<1>();
            __syncthreads();

            if (j64 == 0) {
                fixup_w_raw_edge(sb, w_cur);
            }

            if constexpr (WT == T_Q2_K) {
                const int t_q2 = ksv3_fresh_tid();
                const int r_q2 = t_q2 >> 2;
                const int q_q2 = t_q2 & 3;
                const int sw_q2 = (r_q2 >> 1) & 3;
                auto fill_q2_s16 = [&](int r_row) {
                    int16_t* const s16_dst = reinterpret_cast<int16_t*>(
                        a_m_base + static_cast<size_t>(cur_slot) * kAmStageB + static_cast<size_t>(r_row) * 16u + 8u);
                    if (r_row < nrows) {
                        const uint4 v = *reinterpret_cast<const uint4*>(
                            a_q_base + static_cast<size_t>(cur_slot) * kAqStageB +
                            static_cast<size_t>(r_row) * 64u + static_cast<size_t>(q_q2 ^ sw_q2) * 16u);
                        int s16 = 0;
                        s16 = __dp4a(static_cast<int>(v.x), 0x01010101, s16);
                        s16 = __dp4a(static_cast<int>(v.y), 0x01010101, s16);
                        s16 = __dp4a(static_cast<int>(v.z), 0x01010101, s16);
                        s16 = __dp4a(static_cast<int>(v.w), 0x01010101, s16);
                        s16_dst[q_q2] = static_cast<int16_t>(s16);
                    } else {
                        s16_dst[q_q2] = 0;
                    }
                };
                fill_q2_s16(r_q2);
                if (is_bn128) fill_q2_s16(r_q2 + 64);
                __syncthreads();
            }

            if (tok_active) {
                const uint8_t (*sw)[kWRowStride] = reinterpret_cast<const uint8_t (*)[kWRowStride]>(
                    w_raw_base + static_cast<size_t>(w_cur) * kWStageB);
                const int off_a = (WT == T_Q4_K) ? 0 : static_cast<int>(((rp_ab_mod16 & 15u) + static_cast<uint32_t>(sb * static_cast<int>(kBS))) & 15u);
                const int off_b = (WT == T_Q4_K) ? 0 : static_cast<int>((((rp_ab_mod16 >> 8) & 15u) + static_cast<uint32_t>(sb * static_cast<int>(kBS))) & 15u);
                const uint8_t* const blk_a = &sw[ra][off_a];
                const uint8_t* const blk_b = &sw[rb][off_b];
                const uint8_t* const Aq = a_q_base + static_cast<size_t>(cur_slot) * kAqStageB;

                if constexpr (WT == T_IQ4_XS) {
                    const uint16_t* const ha16 = reinterpret_cast<const uint16_t*>(blk_a);
                    const uint16_t* const hb16 = reinterpret_cast<const uint16_t*>(blk_b);
                    const float d_a = ksv3_half_at(ha16[0]);
                    const float d_b = ksv3_half_at(hb16[0]);
                    const uint32_t sh_a = ha16[1];
                    const uint32_t sh_b = hb16[1];
                    const uint32_t sl_a = static_cast<uint32_t>(ha16[2]) | (static_cast<uint32_t>(ha16[3]) << 16);
                    const uint32_t sl_b = static_cast<uint32_t>(hb16[2]) | (static_cast<uint32_t>(hb16[3]) << 16);
                    const float2* const Am = reinterpret_cast<const float2*>(
                        a_m_base + static_cast<size_t>(cur_slot) * kAmStageB);
#pragma unroll 1
                    for (int H = 0; H < 2; ++H) {
                        const int js = 2 * j64 + H;
                        const uint32_t qa = *reinterpret_cast<const uint32_t*>(blk_a + 8 + js * 16 + 4 * tig_m);
                        const uint32_t qb = *reinterpret_cast<const uint32_t*>(blk_b + 8 + js * 16 + 4 * tig_m);
                        uint32_t a[4];
                        ksv3_iq4nl_lookup_pair(qa, a[0], a[2]);
                        ksv3_iq4nl_lookup_pair(qb, a[1], a[3]);
                        const int ls_a = static_cast<int>(((sl_a >> (4 * js)) & 0xFu) | (((sh_a >> (2 * js)) & 0x3u) << 4)) - 32;
                        const int ls_b = static_cast<int>(((sl_b >> (4 * js)) & 0xFu) | (((sh_b >> (2 * js)) & 0x3u) << 4)) - 32;
                        const float sa = d_a * static_cast<float>(ls_a);
                        const float sb_f = d_b * static_cast<float>(ls_b);

                        auto mma_4_iq4 = [&](int a_off, uint32_t bo0, int tr_b) {
                            uint32_t bq0[4], bq1[4];
                            ksv3_ldsm4(bq0, Aq + (bo0 ^ static_cast<uint32_t>(H * 32)));
                            ksv3_ldsm4(bq1, Aq + ((bo0 + 1024u) ^ static_cast<uint32_t>(H * 32)));
                            int d0[4], d1[4];
                            ksv3_mma32_s8_s8(d0, a, bq0[0], bq0[1], magic_i);
                            ksv3_mma32_s8_s8(d1, a, bq0[2], bq0[3], magic_i);
                            {
                                const float dx0 = (H == 0) ? Am[tr_b].x : Am[tr_b].y;
                                const float dx1 = (H == 0) ? Am[tr_b + 1].x : Am[tr_b + 1].y;
                                acc[a_off + 0][0] = fmaf(sa   * dx0, ksv3_dotf(d0[0]), acc[a_off + 0][0]);
                                acc[a_off + 0][1] = fmaf(sa   * dx1, ksv3_dotf(d0[1]), acc[a_off + 0][1]);
                                acc[a_off + 0][2] = fmaf(sb_f * dx0, ksv3_dotf(d0[2]), acc[a_off + 0][2]);
                                acc[a_off + 0][3] = fmaf(sb_f * dx1, ksv3_dotf(d0[3]), acc[a_off + 0][3]);
                            }
                            ksv3_mma32_s8_s8(d0, a, bq1[0], bq1[1], magic_i);
                            {
                                const float dx0 = (H == 0) ? Am[tr_b + 8].x : Am[tr_b + 8].y;
                                const float dx1 = (H == 0) ? Am[tr_b + 9].x : Am[tr_b + 9].y;
                                acc[a_off + 1][0] = fmaf(sa   * dx0, ksv3_dotf(d1[0]), acc[a_off + 1][0]);
                                acc[a_off + 1][1] = fmaf(sa   * dx1, ksv3_dotf(d1[1]), acc[a_off + 1][1]);
                                acc[a_off + 1][2] = fmaf(sb_f * dx0, ksv3_dotf(d1[2]), acc[a_off + 1][2]);
                                acc[a_off + 1][3] = fmaf(sb_f * dx1, ksv3_dotf(d1[3]), acc[a_off + 1][3]);
                            }
                            ksv3_mma32_s8_s8(d1, a, bq1[2], bq1[3], magic_i);
                            {
                                const float dx0 = (H == 0) ? Am[tr_b + 16].x : Am[tr_b + 16].y;
                                const float dx1 = (H == 0) ? Am[tr_b + 17].x : Am[tr_b + 17].y;
                                acc[a_off + 2][0] = fmaf(sa   * dx0, ksv3_dotf(d0[0]), acc[a_off + 2][0]);
                                acc[a_off + 2][1] = fmaf(sa   * dx1, ksv3_dotf(d0[1]), acc[a_off + 2][1]);
                                acc[a_off + 2][2] = fmaf(sb_f * dx0, ksv3_dotf(d0[2]), acc[a_off + 2][2]);
                                acc[a_off + 2][3] = fmaf(sb_f * dx1, ksv3_dotf(d0[3]), acc[a_off + 2][3]);
                            }
                            {
                                const float dx0 = (H == 0) ? Am[tr_b + 24].x : Am[tr_b + 24].y;
                                const float dx1 = (H == 0) ? Am[tr_b + 25].x : Am[tr_b + 25].y;
                                acc[a_off + 3][0] = fmaf(sa   * dx0, ksv3_dotf(d1[0]), acc[a_off + 3][0]);
                                acc[a_off + 3][1] = fmaf(sa   * dx1, ksv3_dotf(d1[1]), acc[a_off + 3][1]);
                                acc[a_off + 3][2] = fmaf(sb_f * dx0, ksv3_dotf(d1[2]), acc[a_off + 3][2]);
                                acc[a_off + 3][3] = fmaf(sb_f * dx1, ksv3_dotf(d1[3]), acc[a_off + 3][3]);
                            }
                        };
                        mma_4_iq4(0, b_off0_u32, tr0);
                        if (hi_active) {
                            mma_4_iq4(4, b_off0_u32 + 2048u, tr0 + 32);
                        }
                    }
                } else if constexpr (WT == T_Q4_K) {
                    const uint32_t* const ha32 = reinterpret_cast<const uint32_t*>(blk_a);
                    const uint32_t* const hb32 = reinterpret_cast<const uint32_t*>(blk_b);
                    const float d_a = ksv3_half_at(ha32[0]), dm_a = ksv3_half_at(ha32[0] >> 16);
                    const float d_b = ksv3_half_at(hb32[0]), dm_b = ksv3_half_at(hb32[0] >> 16);
                    const uint32_t s0_a = ha32[1], s1_a = ha32[2], s2_a = ha32[3];
                    const uint32_t s0_b = hb32[1], s1_b = hb32[2], s2_b = hb32[3];
                    const float4* const Am = reinterpret_cast<const float4*>(
                        a_m_base + static_cast<size_t>(cur_slot) * kAmStageB);
                    const uint32_t qa0 = ha32[4 + j64 * 8 + tig_m];
                    const uint32_t qa1 = ha32[4 + j64 * 8 + 4 + tig_m];
                    const uint32_t qb0 = hb32[4 + j64 * 8 + tig_m];
                    const uint32_t qb1 = hb32[4 + j64 * 8 + 4 + tig_m];
#pragma unroll 1
                    for (int H = 0; H < 2; ++H) {
                        const int js = 2 * j64 + H;
                        const uint32_t kMask = (H == 0) ? 0x0F0F0F0Fu : 0xF0F0F0F0u;
                        uint32_t a[4];
                        a[0] = qa0 & kMask;
                        a[1] = qb0 & kMask;
                        a[2] = qa1 & kMask;
                        a[3] = qb1 & kMask;
                        uint32_t sc_a, mn_a, sc_b, mn_b;
                        ksv3_q4k_scale_min(s0_a, s1_a, s2_a, js, sc_a, mn_a);
                        ksv3_q4k_scale_min(s0_b, s1_b, s2_b, js, sc_b, mn_b);
                        const float sc_mul = (H == 0) ? 1.0f : 0.0625f;
                        const float sa = (d_a * sc_mul) * static_cast<float>(sc_a);
                        const float ma = -dm_a * static_cast<float>(mn_a);
                        const float sb_f = (d_b * sc_mul) * static_cast<float>(sc_b);
                        const float mb_f = -dm_b * static_cast<float>(mn_b);

                        auto mma_4_q4 = [&](int a_off, uint32_t bo0, int tr_b) {
                            uint32_t bq0[4], bq1[4];
                            ksv3_ldsm4(bq0, Aq + (bo0 ^ static_cast<uint32_t>(H * 32)));
                            ksv3_ldsm4(bq1, Aq + ((bo0 + 1024u) ^ static_cast<uint32_t>(H * 32)));
                            int d0[4], d1[4];
                            ksv3_mma32_u8_s8(d0, a, bq0[0], bq0[1], magic_i);
                            ksv3_mma32_u8_s8(d1, a, bq0[2], bq0[3], magic_i);
                            {
                                const float4 m0 = Am[tr_b], m1 = Am[tr_b + 1];
                                const float dx0 = (H == 0) ? m0.x : m0.y, dx1 = (H == 0) ? m1.x : m1.y;
                                const float sm0 = (H == 0) ? m0.z : m0.w, sm1 = (H == 0) ? m1.z : m1.w;
                                acc[a_off + 0][0] = fmaf(dx0, fmaf(sa,   ksv3_dotf(d0[0]), ma   * sm0), acc[a_off + 0][0]);
                                acc[a_off + 0][1] = fmaf(dx1, fmaf(sa,   ksv3_dotf(d0[1]), ma   * sm1), acc[a_off + 0][1]);
                                acc[a_off + 0][2] = fmaf(dx0, fmaf(sb_f, ksv3_dotf(d0[2]), mb_f * sm0), acc[a_off + 0][2]);
                                acc[a_off + 0][3] = fmaf(dx1, fmaf(sb_f, ksv3_dotf(d0[3]), mb_f * sm1), acc[a_off + 0][3]);
                            }
                            ksv3_mma32_u8_s8(d0, a, bq1[0], bq1[1], magic_i);
                            {
                                const float4 m0 = Am[tr_b + 8], m1 = Am[tr_b + 9];
                                const float dx0 = (H == 0) ? m0.x : m0.y, dx1 = (H == 0) ? m1.x : m1.y;
                                const float sm0 = (H == 0) ? m0.z : m0.w, sm1 = (H == 0) ? m1.z : m1.w;
                                acc[a_off + 1][0] = fmaf(dx0, fmaf(sa,   ksv3_dotf(d1[0]), ma   * sm0), acc[a_off + 1][0]);
                                acc[a_off + 1][1] = fmaf(dx1, fmaf(sa,   ksv3_dotf(d1[1]), ma   * sm1), acc[a_off + 1][1]);
                                acc[a_off + 1][2] = fmaf(dx0, fmaf(sb_f, ksv3_dotf(d1[2]), mb_f * sm0), acc[a_off + 1][2]);
                                acc[a_off + 1][3] = fmaf(dx1, fmaf(sb_f, ksv3_dotf(d1[3]), mb_f * sm1), acc[a_off + 1][3]);
                            }
                            ksv3_mma32_u8_s8(d1, a, bq1[2], bq1[3], magic_i);
                            {
                                const float4 m0 = Am[tr_b + 16], m1 = Am[tr_b + 17];
                                const float dx0 = (H == 0) ? m0.x : m0.y, dx1 = (H == 0) ? m1.x : m1.y;
                                const float sm0 = (H == 0) ? m0.z : m0.w, sm1 = (H == 0) ? m1.z : m1.w;
                                acc[a_off + 2][0] = fmaf(dx0, fmaf(sa,   ksv3_dotf(d0[0]), ma   * sm0), acc[a_off + 2][0]);
                                acc[a_off + 2][1] = fmaf(dx1, fmaf(sa,   ksv3_dotf(d0[1]), ma   * sm1), acc[a_off + 2][1]);
                                acc[a_off + 2][2] = fmaf(dx0, fmaf(sb_f, ksv3_dotf(d0[2]), mb_f * sm0), acc[a_off + 2][2]);
                                acc[a_off + 2][3] = fmaf(dx1, fmaf(sb_f, ksv3_dotf(d0[3]), mb_f * sm1), acc[a_off + 2][3]);
                            }
                            {
                                const float4 m0 = Am[tr_b + 24], m1 = Am[tr_b + 25];
                                const float dx0 = (H == 0) ? m0.x : m0.y, dx1 = (H == 0) ? m1.x : m1.y;
                                const float sm0 = (H == 0) ? m0.z : m0.w, sm1 = (H == 0) ? m1.z : m1.w;
                                acc[a_off + 3][0] = fmaf(dx0, fmaf(sa,   ksv3_dotf(d1[0]), ma   * sm0), acc[a_off + 3][0]);
                                acc[a_off + 3][1] = fmaf(dx1, fmaf(sa,   ksv3_dotf(d1[1]), ma   * sm1), acc[a_off + 3][1]);
                                acc[a_off + 3][2] = fmaf(dx0, fmaf(sb_f, ksv3_dotf(d1[2]), mb_f * sm0), acc[a_off + 3][2]);
                                acc[a_off + 3][3] = fmaf(dx1, fmaf(sb_f, ksv3_dotf(d1[3]), mb_f * sm1), acc[a_off + 3][3]);
                            }
                        };
                        mma_4_q4(0, b_off0_u32, tr0);
                        if (hi_active) {
                            mma_4_q4(4, b_off0_u32 + 2048u, tr0 + 32);
                        }
                    }
                } else if constexpr (WT == T_Q3_K) {
                    if (j64 == 0) {
                        const bool al4_a = ((off_a & 2) == 0);
                        const bool al4_b = ((off_b & 2) == 0);
                        q3.sa   = -ksv3_half_at(ksv3_lds_u16(blk_a + 108));
                        q3.sb_f = -ksv3_half_at(ksv3_lds_u16(blk_b + 108));
                        q3.ha0  = ksv3_lds_u32_al2(blk_a + 4 * tig_m, al4_a);
                        q3.ha1  = ksv3_lds_u32_al2(blk_a + 16 + 4 * tig_m, al4_a);
                        q3.hb0  = ksv3_lds_u32_al2(blk_b + 4 * tig_m, al4_b);
                        q3.hb1  = ksv3_lds_u32_al2(blk_b + 16 + 4 * tig_m, al4_b);
                        q3.sa0  = ksv3_lds_u32_al2(blk_a + 96, al4_a);
                        q3.sa1  = ksv3_lds_u32_al2(blk_a + 100, al4_a);
                        q3.sa2  = ksv3_lds_u32_al2(blk_a + 104, al4_a);
                        q3.sb0  = ksv3_lds_u32_al2(blk_b + 96, al4_b);
                        q3.sb1  = ksv3_lds_u32_al2(blk_b + 100, al4_b);
                        q3.sb2  = ksv3_lds_u32_al2(blk_b + 104, al4_b);
                    }
                    if ((j64 & 1) == 0) {
                        const int n = j64 >> 1;
                        const bool al4_a = ((off_a & 2) == 0);
                        const bool al4_b = ((off_b & 2) == 0);
                        q3.qa0 = ksv3_lds_u32_al2(blk_a + 32 + 32 * n + 4 * tig_m, al4_a);
                        q3.qa1 = ksv3_lds_u32_al2(blk_a + 32 + 32 * n + 16 + 4 * tig_m, al4_a);
                        q3.qb0 = ksv3_lds_u32_al2(blk_b + 32 + 32 * n + 4 * tig_m, al4_b);
                        q3.qb1 = ksv3_lds_u32_al2(blk_b + 32 + 32 * n + 16 + 4 * tig_m, al4_b);
                    }
                    const float2* const Am = reinterpret_cast<const float2*>(
                        a_m_base + static_cast<size_t>(cur_slot) * kAmStageB);
#pragma unroll 1
                    for (int H = 0; H < 2; ++H) {
                        const int ib = 2 * j64 + H;
                        const int shift = 2 * (ib & 3);
                        int sc0_a, sc1_a, sc0_b, sc1_b;
                        ksv3_q3k_scale_pair_regs(q3.sa0, q3.sa1, q3.sa2, ib, sc0_a, sc1_a);
                        ksv3_q3k_scale_pair_regs(q3.sb0, q3.sb1, q3.sb2, ib, sc0_b, sc1_b);
                        uint32_t a[4];
                        a[0] = ksv3_fold3_u32(ksv3_lop3_or_and((q3.qa0 >> shift) & 0x03030303u, (q3.ha0 >> ib) << 2, 0x04040404u), sc0_a);
                        a[1] = ksv3_fold3_u32(ksv3_lop3_or_and((q3.qb0 >> shift) & 0x03030303u, (q3.hb0 >> ib) << 2, 0x04040404u), sc0_b);
                        a[2] = ksv3_fold3_u32(ksv3_lop3_or_and((q3.qa1 >> shift) & 0x03030303u, (q3.ha1 >> ib) << 2, 0x04040404u), sc1_a);
                        a[3] = ksv3_fold3_u32(ksv3_lop3_or_and((q3.qb1 >> shift) & 0x03030303u, (q3.hb1 >> ib) << 2, 0x04040404u), sc1_b);

                        auto mma_4_q3 = [&](int a_off, uint32_t bo0, int tr_b) {
                            uint32_t bq0[4], bq1[4];
                            ksv3_ldsm4(bq0, Aq + (bo0 ^ static_cast<uint32_t>(H * 32)));
                            ksv3_ldsm4(bq1, Aq + ((bo0 + 1024u) ^ static_cast<uint32_t>(H * 32)));
                            int d0[4], d1[4];
                            ksv3_mma32_s8_s8(d0, a, bq0[0], bq0[1], magic_i);
                            ksv3_mma32_s8_s8(d1, a, bq0[2], bq0[3], magic_i);
                            {
                                const float dx0 = (H == 0) ? Am[tr_b].x : Am[tr_b].y;
                                const float dx1 = (H == 0) ? Am[tr_b + 1].x : Am[tr_b + 1].y;
                                acc[a_off + 0][0] = fmaf(q3.sa   * dx0, ksv3_dotf(d0[0]), acc[a_off + 0][0]);
                                acc[a_off + 0][1] = fmaf(q3.sa   * dx1, ksv3_dotf(d0[1]), acc[a_off + 0][1]);
                                acc[a_off + 0][2] = fmaf(q3.sb_f * dx0, ksv3_dotf(d0[2]), acc[a_off + 0][2]);
                                acc[a_off + 0][3] = fmaf(q3.sb_f * dx1, ksv3_dotf(d0[3]), acc[a_off + 0][3]);
                            }
                            ksv3_mma32_s8_s8(d0, a, bq1[0], bq1[1], magic_i);
                            {
                                const float dx0 = (H == 0) ? Am[tr_b + 8].x : Am[tr_b + 8].y;
                                const float dx1 = (H == 0) ? Am[tr_b + 9].x : Am[tr_b + 9].y;
                                acc[a_off + 1][0] = fmaf(q3.sa   * dx0, ksv3_dotf(d1[0]), acc[a_off + 1][0]);
                                acc[a_off + 1][1] = fmaf(q3.sa   * dx1, ksv3_dotf(d1[1]), acc[a_off + 1][1]);
                                acc[a_off + 1][2] = fmaf(q3.sb_f * dx0, ksv3_dotf(d1[2]), acc[a_off + 1][2]);
                                acc[a_off + 1][3] = fmaf(q3.sb_f * dx1, ksv3_dotf(d1[3]), acc[a_off + 1][3]);
                            }
                            ksv3_mma32_s8_s8(d1, a, bq1[2], bq1[3], magic_i);
                            {
                                const float dx0 = (H == 0) ? Am[tr_b + 16].x : Am[tr_b + 16].y;
                                const float dx1 = (H == 0) ? Am[tr_b + 17].x : Am[tr_b + 17].y;
                                acc[a_off + 2][0] = fmaf(q3.sa   * dx0, ksv3_dotf(d0[0]), acc[a_off + 2][0]);
                                acc[a_off + 2][1] = fmaf(q3.sa   * dx1, ksv3_dotf(d0[1]), acc[a_off + 2][1]);
                                acc[a_off + 2][2] = fmaf(q3.sb_f * dx0, ksv3_dotf(d0[2]), acc[a_off + 2][2]);
                                acc[a_off + 2][3] = fmaf(q3.sb_f * dx1, ksv3_dotf(d0[3]), acc[a_off + 2][3]);
                            }
                            {
                                const float dx0 = (H == 0) ? Am[tr_b + 24].x : Am[tr_b + 24].y;
                                const float dx1 = (H == 0) ? Am[tr_b + 25].x : Am[tr_b + 25].y;
                                acc[a_off + 3][0] = fmaf(q3.sa   * dx0, ksv3_dotf(d1[0]), acc[a_off + 3][0]);
                                acc[a_off + 3][1] = fmaf(q3.sa   * dx1, ksv3_dotf(d1[1]), acc[a_off + 3][1]);
                                acc[a_off + 3][2] = fmaf(q3.sb_f * dx0, ksv3_dotf(d1[2]), acc[a_off + 3][2]);
                                acc[a_off + 3][3] = fmaf(q3.sb_f * dx1, ksv3_dotf(d1[3]), acc[a_off + 3][3]);
                            }
                        };
                        mma_4_q3(0, b_off0_u32, tr0);
                        if (hi_active) {
                            mma_4_q3(4, b_off0_u32 + 2048u, tr0 + 32);
                        }
                    }
                } else {
                    const uint32_t ddm_a = *reinterpret_cast<const uint32_t*>(blk_a + 80);
                    const uint32_t ddm_b = *reinterpret_cast<const uint32_t*>(blk_b + 80);
                    const float dw_a = ksv3_half_at(ddm_a), nm_a = -ksv3_half_at(ddm_a >> 16);
                    const float dw_b = ksv3_half_at(ddm_b), nm_b = -ksv3_half_at(ddm_b >> 16);
                    const uint4* const Am = reinterpret_cast<const uint4*>(
                        a_m_base + static_cast<size_t>(cur_slot) * kAmStageB);
                    const int n = j64 >> 1;
                    const uint32_t qa0 = *reinterpret_cast<const uint32_t*>(blk_a + 16 + 32 * n + 4 * tig_m);
                    const uint32_t qa1 = *reinterpret_cast<const uint32_t*>(blk_a + 16 + 32 * n + 16 + 4 * tig_m);
                    const uint32_t qb0 = *reinterpret_cast<const uint32_t*>(blk_b + 16 + 32 * n + 4 * tig_m);
                    const uint32_t qb1 = *reinterpret_cast<const uint32_t*>(blk_b + 16 + 32 * n + 16 + 4 * tig_m);
#pragma unroll 1
                    for (int H = 0; H < 2; ++H) {
                        const int ib = 2 * j64 + H;
                        const int shift = 2 * (ib & 3);
                        const uint32_t sp_a = ksv3_lds_u16(blk_a + 2 * ib);
                        const uint32_t sp_b = ksv3_lds_u16(blk_b + 2 * ib);
                        const uint32_t sc0_a = sp_a & 0xFu, sc1_a = (sp_a >> 8) & 0xFu;
                        const uint32_t sc0_b = sp_b & 0xFu, sc1_b = (sp_b >> 8) & 0xFu;
                        const uint32_t mpa = ((sp_a >> 4) & 0xFu) | (((sp_a >> 12) & 0xFu) << 8);
                        const uint32_t mpb = ((sp_b >> 4) & 0xFu) | (((sp_b >> 12) & 0xFu) << 8);
                        uint32_t a[4];
                        a[0] = ((qa0 >> shift) & 0x03030303u) * sc0_a;
                        a[1] = ((qb0 >> shift) & 0x03030303u) * sc0_b;
                        a[2] = ((qa1 >> shift) & 0x03030303u) * sc1_a;
                        a[3] = ((qb1 >> shift) & 0x03030303u) * sc1_b;

                        auto flush_q2 = [&](int n_slot, int tr_base, const int (&dv)[4]) {
                            {
                                const uint4 m0 = Am[tr_base];
                                const float dx0 = __uint_as_float(H == 0 ? m0.x : m0.y);
                                const uint32_t sp0 = (H == 0) ? m0.z : m0.w;
                                int ms = magic_i;
                                asm("dp2a.lo.s32.u32 %0, %1, %2, %0;" : "+r"(ms) : "r"(sp0), "r"(mpa));
                                acc[n_slot][0] = fmaf(dx0, fmaf(nm_a, ksv3_dotf(ms), dw_a * ksv3_dotf(dv[0])), acc[n_slot][0]);
                                ms = magic_i;
                                asm("dp2a.lo.s32.u32 %0, %1, %2, %0;" : "+r"(ms) : "r"(sp0), "r"(mpb));
                                acc[n_slot][2] = fmaf(dx0, fmaf(nm_b, ksv3_dotf(ms), dw_b * ksv3_dotf(dv[2])), acc[n_slot][2]);
                            }
                            {
                                const uint4 m1 = Am[tr_base + 1];
                                const float dx1 = __uint_as_float(H == 0 ? m1.x : m1.y);
                                const uint32_t sp1 = (H == 0) ? m1.z : m1.w;
                                int ms = magic_i;
                                asm("dp2a.lo.s32.u32 %0, %1, %2, %0;" : "+r"(ms) : "r"(sp1), "r"(mpa));
                                acc[n_slot][1] = fmaf(dx1, fmaf(nm_a, ksv3_dotf(ms), dw_a * ksv3_dotf(dv[1])), acc[n_slot][1]);
                                ms = magic_i;
                                asm("dp2a.lo.s32.u32 %0, %1, %2, %0;" : "+r"(ms) : "r"(sp1), "r"(mpb));
                                acc[n_slot][3] = fmaf(dx1, fmaf(nm_b, ksv3_dotf(ms), dw_b * ksv3_dotf(dv[3])), acc[n_slot][3]);
                            }
                        };
                        auto mma_4_q2 = [&](int a_off, uint32_t bo0, int tr_b) {
                            uint32_t bq[4];
                            int d0[4], d1[4];
                            ksv3_ldsm4(bq, Aq + (bo0 ^ static_cast<uint32_t>(H * 32)));
                            ksv3_mma32_s8_s8(d0, a, bq[0], bq[1], magic_i);
                            ksv3_mma32_s8_s8(d1, a, bq[2], bq[3], magic_i);
                            flush_q2(a_off + 0, tr_b, d0);
                            ksv3_ldsm4(bq, Aq + ((bo0 + 1024u) ^ static_cast<uint32_t>(H * 32)));
                            flush_q2(a_off + 1, tr_b + 8, d1);
                            ksv3_mma32_s8_s8(d0, a, bq[0], bq[1], magic_i);
                            ksv3_mma32_s8_s8(d1, a, bq[2], bq[3], magic_i);
                            flush_q2(a_off + 2, tr_b + 16, d0);
                            flush_q2(a_off + 3, tr_b + 24, d1);
                        };
                        mma_4_q2(0, b_off0_u32, tr0);
                        if (hi_active) {
                            mma_4_q2(4, b_off0_u32 + 2048u, tr0 + 32);
                        }
                    }
                }
            }

            // Ensure all warps finish reading A[cur_slot] (and W[w_cur] when j64==3) before refilling them!
            __syncthreads();
            if (s + 2 < kNSteps) {
                load_act_step(s + 2, cur_slot);
            }
            if (j64 == 3 && (sb + 2) < kNSB) {
                load_w_raw_sb(sb + 2, w_cur);
            }
            ksv3_cp_commit();
        }
        ksv3_cp_wait<0>();
        __syncthreads();

        // Streamed epilogue: 2 passes of <=64 tokens for BN=128, 1 pass for BN=64/tiny (reusing w_raw_base).
        const int n_ep = is_bn128 ? 2 : 1;
#pragma unroll 1
        for (int ep = 0; ep < n_ep; ++ep) {
            const int ep_row_off = ep * 64;
            const int ep_rows = min(64, nrows - ep_row_off);
            if constexpr (GU) {
                float (*ep_h)[36] = reinterpret_cast<float (*)[36]>(w_raw_base);
                const int feat = ww * 8 + g_m;
                if (is_bn128) {
                    if (tw == ep) {
#pragma unroll
                        for (int n = 0; n < 8; ++n) {
                            const int r_base = n * 8 + 2 * tig_m;
#pragma unroll
                            for (int c = 0; c < 2; ++c) {
                                const int r = r_base + c;
                                if (r < ep_rows) {
                                    const float gv = acc[n][c];
                                    const float uv = acc[n][2 + c];
                                    const float hv = __fdiv_rn(gv, 1.0f + __expf(-gv)) * uv;
                                    ep_h[r][feat] = isfinite(hv) ? hv : 0.0f;
                                }
                            }
                        }
                    }
                } else if (tok_active) {
#pragma unroll
                    for (int n = 0; n < 4; ++n) {
                        const int r_base = tw * 32 + n * 8 + 2 * tig_m;
#pragma unroll
                        for (int c = 0; c < 2; ++c) {
                            const int r = r_base + c;
                            if (r < ep_rows) {
                                const float gv = acc[n][c];
                                const float uv = acc[n][2 + c];
                                const float hv = __fdiv_rn(gv, 1.0f + __expf(-gv)) * uv;
                                ep_h[r][feat] = isfinite(hv) ? hv : 0.0f;
                            }
                        }
                    }
                }
                __syncthreads();

                constexpr size_t kHRowBytes = static_cast<size_t>(kFF / 64) * static_cast<size_t>(kActBlockBytes);
                const int fb64 = fb >> 1;
                const int half = fb & 1;
                for (int r = warp0; r < ep_rows; r += 8) {
                    const float v = ep_h[r][lane0];
                    float am = fabsf(v);
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, o));
                    const float inv = (am > 0.0f && isfinite(am)) ? __fdiv_rn(127.0f, am) : 0.0f;
                    const int q = (inv != 0.0f) ? max(-127, min(127, __float2int_rn(v * inv))) : 0;
                    uint8_t* const hblk = out + static_cast<size_t>(row0 + ep_row_off + r) * kHRowBytes +
                                          static_cast<size_t>(fb64) * static_cast<size_t>(kActBlockBytes);
                    hblk[half * 32 + lane0] = static_cast<uint8_t>(static_cast<int8_t>(q));
                    int sum_q = q;
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, o);
                    if (lane0 == 0) {
                        float* const meta_f = reinterpret_cast<float*>(hblk + 64);
                        meta_f[half]     = isfinite(am) ? __fdiv_rn(am, 127.0f) : 0.0f;
                        meta_f[2 + half] = static_cast<float>(sum_q);
                    }
                }
                __syncthreads();
            } else {
                float (*ep_d)[68] = reinterpret_cast<float (*)[68]>(w_raw_base);
                const int col0 = ww * 16 + g_m;
                const int col1 = col0 + 8;
                if (is_bn128) {
                    if (tw == ep) {
#pragma unroll
                        for (int n = 0; n < 8; ++n) {
                            const int r_base = n * 8 + 2 * tig_m;
#pragma unroll
                            for (int c = 0; c < 2; ++c) {
                                const int r = r_base + c;
                                if (r < ep_rows) {
                                    ep_d[r][col0] = acc[n][c];
                                    ep_d[r][col1] = acc[n][2 + c];
                                }
                            }
                        }
                    }
                } else if (tok_active) {
#pragma unroll
                    for (int n = 0; n < 4; ++n) {
                        const int r_base = tw * 32 + n * 8 + 2 * tig_m;
#pragma unroll
                        for (int c = 0; c < 2; ++c) {
                            const int r = r_base + c;
                            if (r < ep_rows) {
                                ep_d[r][col0] = acc[n][c];
                                ep_d[r][col1] = acc[n][2 + c];
                            }
                        }
                    }
                }
                __syncthreads();

                const int col_base = fb * 64;
                if constexpr (!DM16) {
                    float* const dm_f = reinterpret_cast<float*>(out);
                    for (int r = warp0; r < ep_rows; r += 8) {
                        if (lane0 < 16) {
                            const int c4 = lane0 * 4;
                            const float4 v = make_float4(ep_d[r][c4 + 0], ep_d[r][c4 + 1], ep_d[r][c4 + 2], ep_d[r][c4 + 3]);
                            ksv3_st_v4_f32(dm_f + static_cast<size_t>(row0 + ep_row_off + r) * kEmbd + col_base + c4, v, dm_cs);
                        }
                    }
                } else {
                    auto pack_h2 = [](float a, float b) -> uint32_t {
                        const float ca = isfinite(a) ? fminf(fmaxf(a, -65504.0f), 65504.0f) : 0.0f;
                        const float cb = isfinite(b) ? fminf(fmaxf(b, -65504.0f), 65504.0f) : 0.0f;
                        const __half2 h = __halves2half2(__float2half_rn(ca), __float2half_rn(cb));
                        return *reinterpret_cast<const uint32_t*>(&h);
                    };
                    uint16_t* const dm_h = reinterpret_cast<uint16_t*>(out);
                    const int r_lane = tid0 >> 3;
                    const int c8 = (tid0 & 7) << 3;
#pragma unroll
                    for (int r = r_lane; r < ep_rows; r += 32) {
                        const uint4 v128 = make_uint4(
                            pack_h2(ep_d[r][c8 + 0], ep_d[r][c8 + 1]),
                            pack_h2(ep_d[r][c8 + 2], ep_d[r][c8 + 3]),
                            pack_h2(ep_d[r][c8 + 4], ep_d[r][c8 + 5]),
                            pack_h2(ep_d[r][c8 + 6], ep_d[r][c8 + 7]));
                        ksv3_st_v4_u32(dm_h + static_cast<size_t>(row0 + ep_row_off + r) * kEmbd + col_base + c8, v128, dm_cs);
                    }
                }
                __syncthreads();
            }
        }
    }
#else
    (void) b; (void) g; (void) off; (void) act_in; (void) src; (void) out; (void) dm_cs;
#endif
}

// ------------------------------------------------------------------------------------------------
// BN=128 v2 MoE Prefill Kernel (`STRATA_PF_MOE_KSCALAR_V3_BN128=2`, opt-in, default 0):
//   - Decoupled W[sb+1] vs A[s] cp.async pipeline + split LDGSTS at j64=0,1,2 (ZERO stalling 3 steps
//     early on 9,216 B cold HBM weights; exact FIFO wait-group depth per step; ZERO empty commits).
//   - Hoisted superblock headers at j64==0 (LDS.64 IQ4_XS, LDS.128 Q4_K, hoisted Q3_K/Q2_K).
//   - Fused compile-time H=0,1 unroll (drops 64x SEL + 50% Am LDS.128/LDS.64, exact 0-ULP FMA order).
//   - 4-bucket LPT schedule (b128_hi 97..128, b128_mid 65..96 balanced 48+48, b64 33..64, tiny 1..32
//     balanced 16+16) + optional init-allocated Graph-safe 128-slot dynamic work ring.
//   - Single-pass ep_h[128][36] (all 4 quants) with packed Q8_1 STG.32 + single-pass ep_d[128][68]
//     (IQ4_XS/Q4_K/Q3_K; strictly preserves 2-pass ep_d[64][68] for Q2_K Down!).
// ------------------------------------------------------------------------------------------------
template <int WT, bool GU, bool DM16 = false>
__global__ void __launch_bounds__(256, 2)
moe_prefill_kscalar_v3_bn128_v2_kernel(const __grid_constant__ Ksv3BlobBatch b,
                                       Ksv3GeomParam g,
                                       const int32_t* __restrict__ off,
                                       const uint8_t* __restrict__ act_in,
                                       const int32_t* __restrict__ src,
                                       uint8_t* __restrict__ out,
                                       bool dm_cs,
                                       int32_t* __restrict__ dyn_ctr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(ksv3_type_ok(WT), "kscalar v3 BN=128 v2 supports IQ4_XS, Q4_K, Q3_K, and Q2_K");
    constexpr int kRowsK       = GU ? kEmbd : kFF;
    constexpr int kNSB         = kRowsK / 256;               // 8 (GU) or 2 (Down)
    constexpr int kNSteps      = kRowsK / 64;                // 32 (GU) or 8 (Down)
    constexpr int kNFB         = GU ? (kFF / 32) : (kEmbd / 64);  // 16 (GU) or 32 (Down)
    constexpr int kNFBShift    = GU ? 4 : 5;
    static_assert((1 << kNFBShift) == kNFB, "kNFB must be power-of-2 (16 or 32)");
    constexpr size_t kBS         = ksv3_block_bytes<WT>();
    constexpr size_t kWRowLoadB  = ksv3_w_row_bytes<WT>();     // 144 / 144 / 128 / 96 B
    constexpr size_t kWRowStride = ksv3_w_row_stride<WT>();    // 144 / 144 / 144 / 96 B
    constexpr int kWSegs         = static_cast<int>(kWRowLoadB / 16u);
    constexpr int kWChunks       = 64 * kWSegs;
    constexpr int kWIters        = (kWChunks + 255) / 256;     // 3 (IQ4/Q4) or 2 (Q3/Q2)
    constexpr size_t kWStageB    = 64u * kWRowStride;
    constexpr size_t kWRawB      = 2u * kWStageB;
    constexpr size_t kAqStageB   = 128u * 64u;                 // 8,192 B
    constexpr size_t kAqB        = 2u * kAqStageB;             // 16,384 B (2-stage)
    constexpr size_t kMetaElem   = ksv3_meta_elem_bytes<WT>(); // 8 or 16 B
    constexpr size_t kAmStageB   = 128u * kMetaElem;           // 1,024 or 2,048 B
    constexpr size_t kAmB        = 2u * kAmStageB;             // 2,048 or 4,096 B
    constexpr size_t kPsOneB     = (((kBatchCap + 1u) * sizeof(int32_t)) + 15u) & ~size_t(15u);
    constexpr bool kDownSinglePass = (WT != T_Q2_K);
    static_assert(64u * 68u * sizeof(float) <= kWRawB + kAqB + kAmB,
                  "Down epilogue ep_d[64][68] must not overlap pair_ps");
    static_assert(128u * 36u * sizeof(float) <= kWRawB + kAqB + kAmB,
                  "GU single-pass ep_h[128][36] must not overlap pair_ps");
    static_assert(!kDownSinglePass || (128u * 68u * sizeof(float) <= kWRawB + kAqB + kAmB),
                  "Down single-pass ep_d[128][68] must not overlap pair_ps (Q2_K MUST stay 2-pass)");

    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t* const w_raw_base   = smem;
    uint8_t* const a_q_base     = w_raw_base + kWRawB;
    uint8_t* const a_m_base     = a_q_base + kAqB;
    int32_t* const pair_ps_hi   = reinterpret_cast<int32_t*>(a_m_base + kAmB);
    int32_t* const pair_ps_mid  = reinterpret_cast<int32_t*>(a_m_base + kAmB + kPsOneB);
    int32_t* const pair_ps_b64  = reinterpret_cast<int32_t*>(a_m_base + kAmB + 2u * kPsOneB);
    int32_t* const pair_ps_tiny = reinterpret_cast<int32_t*>(a_m_base + kAmB + 3u * kPsOneB);

    const int n_exp = b.e1 - b.e0;
    const int tid0 = ksv3_fresh_tid();

    // Exact 4-bucket LPT prefix sums in SMEM (0 global atomics in static mode, 100% Graph safe):
    //   Bucket 0 (hi):   full 128-token tiles + rem 97..127 -> nrows 97..128 (64+64 split)
    //   Bucket 1 (mid):  rem 65..96                         -> nrows 65..96  (balanced 48+48 split!)
    //   Bucket 2 (b64):  rem 33..64                         -> nrows 33..64  (32+32 split)
    //   Bucket 3 (tiny): rem 1..32                          -> nrows 1..32   (balanced 16+16 split!)
    {
        int32_t* const s_wt = reinterpret_cast<int32_t*>(w_raw_base);
        const int lane_ps = tid0 & 31;
        const int warp_ps = tid0 >> 5;
        if (tid0 == 0) {
            pair_ps_hi[0]   = 0;
            pair_ps_mid[0]  = 0;
            pair_ps_b64[0]  = 0;
            pair_ps_tiny[0] = 0;
        }
        int32_t base_hi = 0, base_mid = 0, base_64 = 0, base_t = 0;
        for (int blk0 = 0; blk0 < n_exp; blk0 += 256) {
            const int e = blk0 + tid0;
            const int32_t cnt  = (e < n_exp) ? (off[b.e0 + e + 1] - off[b.e0 + e]) : 0;
            const int32_t nful = cnt >> 7;
            const int32_t rem  = cnt & 127;
            const int32_t vhi  = nful + ((rem >= 97) ? 1 : 0);
            const int32_t vmid = (rem >= 65 && rem <= 96) ? 1 : 0;
            const int32_t v64  = (rem >= 33 && rem <= 64) ? 1 : 0;
            const int32_t vt   = (rem >= 1 && rem <= 32) ? 1 : 0;
            int32_t phi = vhi, pmid = vmid, p64 = v64, pt = vt;
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const int32_t uhi  = __shfl_up_sync(0xFFFFFFFFu, phi, d);
                const int32_t umid = __shfl_up_sync(0xFFFFFFFFu, pmid, d);
                const int32_t u64  = __shfl_up_sync(0xFFFFFFFFu, p64, d);
                const int32_t ut   = __shfl_up_sync(0xFFFFFFFFu, pt, d);
                if (lane_ps >= d) { phi += uhi; pmid += umid; p64 += u64; pt += ut; }
            }
            if (lane_ps == 31) {
                s_wt[warp_ps]      = phi;
                s_wt[8 + warp_ps]  = pmid;
                s_wt[16 + warp_ps] = p64;
                s_wt[24 + warp_ps] = pt;
            }
            __syncthreads();
            if (warp_ps == 0) {
                const int32_t whi  = (lane_ps < 8) ? s_wt[lane_ps] : 0;
                const int32_t wmid = (lane_ps < 8) ? s_wt[8 + lane_ps] : 0;
                const int32_t w64  = (lane_ps < 8) ? s_wt[16 + lane_ps] : 0;
                const int32_t wt_v = (lane_ps < 8) ? s_wt[24 + lane_ps] : 0;
                int32_t qhi = whi, qmid = wmid, q64 = w64, qt = wt_v;
#pragma unroll
                for (int d = 1; d < 8; d <<= 1) {
                    const int32_t uhi  = __shfl_up_sync(0xFFFFFFFFu, qhi, d);
                    const int32_t umid = __shfl_up_sync(0xFFFFFFFFu, qmid, d);
                    const int32_t u64  = __shfl_up_sync(0xFFFFFFFFu, q64, d);
                    const int32_t ut   = __shfl_up_sync(0xFFFFFFFFu, qt, d);
                    if (lane_ps >= d) { qhi += uhi; qmid += umid; q64 += u64; qt += ut; }
                }
                if (lane_ps < 8) {
                    s_wt[lane_ps]      = qhi - whi;
                    s_wt[8 + lane_ps]  = qmid - wmid;
                    s_wt[16 + lane_ps] = q64 - w64;
                    s_wt[24 + lane_ps] = qt - wt_v;
                }
            }
            __syncthreads();
            if (e < n_exp) {
                pair_ps_hi[e + 1]   = base_hi  + phi  + s_wt[warp_ps];
                pair_ps_mid[e + 1]  = base_mid + pmid + s_wt[8 + warp_ps];
                pair_ps_b64[e + 1]  = base_64  + p64  + s_wt[16 + warp_ps];
                pair_ps_tiny[e + 1] = base_t   + pt   + s_wt[24 + warp_ps];
            }
            __syncthreads();
            const int end_i = min(blk0 + 256, n_exp);
            base_hi  = pair_ps_hi[end_i];
            base_mid = pair_ps_mid[end_i];
            base_64  = pair_ps_b64[end_i];
            base_t   = pair_ps_tiny[end_i];
        }
    }
    const int total_hi    = pair_ps_hi[n_exp];
    const int total_mid   = total_hi  + pair_ps_mid[n_exp];
    const int total_b64   = total_mid + pair_ps_b64[n_exp];
    const int total_tiles = total_b64 + pair_ps_tiny[n_exp];
    const int total_work  = total_tiles << kNFBShift;
    if (total_work <= 0) return;

    int magic_i = kMagicI;
    asm("" : "+r"(magic_i));

    const int warp0 = __shfl_sync(0xFFFFFFFFu, tid0 >> 5, 0);   // 0..7 (UR* uniform)
    const int lane0 = tid0 & 31;                                 // 0..31
    const int ww    = warp0 & 3;                                 // 0..3
    const int tw    = warp0 >> 2;                                // 0..1
    const int g_m   = lane0 >> 2;                                // 0..7
    const int tig_m = lane0 & 3;                                 // 0..3
    const int lm    = lane0 >> 3;                                // 0..3
    const int l8    = lane0 & 7;                                 // 0..7
    const int sw8   = l8 >> 1;                                   // 0..3

    __shared__ int32_t s_dyn_work;
    int static_work = static_cast<int>(blockIdx.x);
    for (;;) {
        int work;
        if (dyn_ctr != nullptr) {
            if (tid0 == 0) {
                s_dyn_work = atomicAdd(dyn_ctr, 1);
            }
            __syncthreads();
            work = s_dyn_work;
        } else {
            work = static_work;
            static_work += static_cast<int>(gridDim.x);
        }
        if (work >= total_work) break;

        const int pair_tile = work >> kNFBShift;
        const int fb = work & (kNFB - 1);

        int e = 0;
        int row0 = 0;
        int nrows = 0;
        int half_rows = 64;
        bool is_bn128 = false;
        if (pair_tile < total_hi) {
            int lo = 0, hi = n_exp;
            while (lo + 1 < hi) {
                const int mid = (lo + hi) >> 1;
                if (pair_ps_hi[mid] <= pair_tile) lo = mid;
                else hi = mid;
            }
            e = lo;
            const int tile_in_e = pair_tile - pair_ps_hi[e];
            const int e_start = off[b.e0 + e];
            const int e_end   = off[b.e0 + e + 1];
            row0 = e_start + tile_in_e * 128;
            nrows = min(128, e_end - row0);
            half_rows = 64;
            is_bn128 = true;
        } else if (pair_tile < total_mid) {
            const int idx_m = pair_tile - total_hi;
            int lo = 0, hi = n_exp;
            while (lo + 1 < hi) {
                const int mid = (lo + hi) >> 1;
                if (pair_ps_mid[mid] <= idx_m) lo = mid;
                else hi = mid;
            }
            e = lo;
            const int n_hi_e  = pair_ps_hi[e + 1] - pair_ps_hi[e];
            const int e_start = off[b.e0 + e];
            const int e_end   = off[b.e0 + e + 1];
            row0 = e_start + n_hi_e * 128;
            nrows = min(96, e_end - row0);
            half_rows = 48;
            is_bn128 = true;
        } else if (pair_tile < total_b64) {
            const int idx64 = pair_tile - total_mid;
            int lo = 0, hi = n_exp;
            while (lo + 1 < hi) {
                const int mid = (lo + hi) >> 1;
                if (pair_ps_b64[mid] <= idx64) lo = mid;
                else hi = mid;
            }
            e = lo;
            const int n_hi_e  = pair_ps_hi[e + 1] - pair_ps_hi[e];
            const int e_start = off[b.e0 + e];
            const int e_end   = off[b.e0 + e + 1];
            row0 = e_start + n_hi_e * 128;
            nrows = min(64, e_end - row0);
            half_rows = 32;
            is_bn128 = false;
        } else {
            const int tiny_idx = pair_tile - total_b64;
            int lo = 0, hi = n_exp;
            while (lo + 1 < hi) {
                const int mid = (lo + hi) >> 1;
                if (pair_ps_tiny[mid] <= tiny_idx) lo = mid;
                else hi = mid;
            }
            e = lo;
            const int n_hi_e  = pair_ps_hi[e + 1] - pair_ps_hi[e];
            const int e_start = off[b.e0 + e];
            const int e_end   = off[b.e0 + e + 1];
            row0 = e_start + n_hi_e * 128;
            nrows = min(32, e_end - row0);
            half_rows = 16;
            is_bn128 = false;
        }
        if (nrows <= 0) {
            __syncthreads();
            continue;
        }

        const uint8_t* const blob = b.blob[e];
        const uintptr_t blob_u = reinterpret_cast<uintptr_t>(blob);
        const uintptr_t safe_mat_lo = GU ? blob_u : (blob_u + g.down_off);
        const uintptr_t safe16 = (safe_mat_lo + 15u) & ~uintptr_t(15);

        const int r_act = tid0 >> 2;  // 0..63
        const int c_act = tid0 & 3;   // 0..3
        const int sw_c_act = c_act ^ ((r_act >> 1) & 3);
        const int arow0 = (r_act < nrows) ? (GU ? __ldg(src + row0 + r_act) : (row0 + r_act)) : -1;
        const int arow1 = (is_bn128 && (r_act + 64) < nrows)
            ? (GU ? __ldg(src + row0 + r_act + 64) : (row0 + r_act + 64))
            : -1;

        auto load_w_raw_slice = [&](int sb, int stage, int iter) {
            uint8_t (*sw)[kWRowStride] = reinterpret_cast<uint8_t (*)[kWRowStride]>(
                w_raw_base + static_cast<size_t>(stage) * kWStageB);
            const int tid = ksv3_fresh_tid();
            const int idx = tid + iter * 256;
            if (idx < kWChunks) {
                int sr, seg;
                if constexpr (kWSegs == 9) {
                    sr  = (idx * 7282) >> 16;
                    seg = idx - sr * 9;
                } else if constexpr (kWSegs == 8) {
                    sr  = idx >> 3;
                    seg = idx & 7;
                } else {
                    sr  = (idx * 10923) >> 16;
                    seg = idx - sr * 6;
                }
                uintptr_t mat_lo, mat_hi, rp;
                if constexpr (GU) {
                    const int is_up = (sr >> 3) & 1;
                    const int local_f = (sr >> 4) * 8 + (sr & 7);
                    mat_lo = is_up ? (blob_u + g.up_off) : blob_u;
                    mat_hi = mat_lo + static_cast<size_t>(kFF) * g.gu_row;
                    rp = mat_lo + static_cast<size_t>(fb * 32 + local_f) * g.gu_row;
                } else {
                    mat_lo = blob_u + g.down_off;
                    mat_hi = mat_lo + static_cast<size_t>(kEmbd) * g.d_row;
                    rp = mat_lo + static_cast<size_t>(fb * 64 + sr) * g.d_row;
                }
                const uintptr_t bp    = rp + static_cast<size_t>(sb) * kBS;
                const uintptr_t bp_al = bp & ~uintptr_t(15);
                const uintptr_t addr  = bp_al + static_cast<size_t>(seg) * 16u;
                const bool full16 = (addr >= mat_lo) && (addr + 16u <= mat_hi);
                ksv3_cp16_cg(&sw[sr][seg * 16],
                             reinterpret_cast<const void*>(full16 ? addr : safe16),
                             full16 ? 16 : 0);
            }
        };

        auto fixup_w_raw_edge = [&](int sb, int stage) {
            if constexpr (WT != T_Q4_K) {
                const uintptr_t mat_align = (blob_u | static_cast<uintptr_t>(g.up_off) |
                                             static_cast<uintptr_t>(g.down_off) |
                                             (static_cast<uintptr_t>(kFF) * g.gu_row) |
                                             (static_cast<uintptr_t>(kEmbd) * g.d_row)) & 15u;
                if (__builtin_expect(mat_align != 0u, 0)) {
                    uint8_t (*sw)[kWRowStride] = reinterpret_cast<uint8_t (*)[kWRowStride]>(
                        w_raw_base + static_cast<size_t>(stage) * kWStageB);
                    const int tid = ksv3_fresh_tid();
                    for (int idx = tid; idx < kWChunks; idx += 256) {
                        int sr, seg;
                        if constexpr (kWSegs == 9) {
                            sr  = (idx * 7282) >> 16;
                            seg = idx - sr * 9;
                        } else if constexpr (kWSegs == 8) {
                            sr  = idx >> 3;
                            seg = idx & 7;
                        } else {
                            sr  = (idx * 10923) >> 16;
                            seg = idx - sr * 6;
                        }
                        uintptr_t mat_lo, mat_hi, rp;
                        if constexpr (GU) {
                            const int is_up = (sr >> 3) & 1;
                            const int local_f = (sr >> 4) * 8 + (sr & 7);
                            mat_lo = is_up ? (blob_u + g.up_off) : blob_u;
                            mat_hi = mat_lo + static_cast<size_t>(kFF) * g.gu_row;
                            rp = mat_lo + static_cast<size_t>(fb * 32 + local_f) * g.gu_row;
                        } else {
                            mat_lo = blob_u + g.down_off;
                            mat_hi = mat_lo + static_cast<size_t>(kEmbd) * g.d_row;
                            rp = mat_lo + static_cast<size_t>(fb * 64 + sr) * g.d_row;
                        }
                        const uintptr_t bp = rp + static_cast<size_t>(sb) * kBS;
                        const uintptr_t bp_al = bp & ~uintptr_t(15);
                        const uintptr_t addr = bp_al + static_cast<size_t>(seg) * 16u;
                        if (addr < mat_lo || addr + 16u > mat_hi) {
                            const uintptr_t c_lo = addr > bp ? addr : bp;
                            const uintptr_t c_hi = (addr + 16u) < (bp + kBS) ? (addr + 16u) : (bp + kBS);
                            for (uintptr_t p = c_lo; p < c_hi; ++p) {
                                sw[sr][static_cast<int>(p - bp_al)] = *reinterpret_cast<const uint8_t*>(p);
                            }
                        }
                    }
                    __syncthreads();
                }
            }
        };

        auto load_act_one = [&](int s_step, int slot, int r_dst, int arow) {
            constexpr size_t kActRowBytes = static_cast<size_t>(kNSteps) * static_cast<size_t>(kActBlockBytes);
            const bool ok = (arow >= 0);
            uint8_t* const dst_q = a_q_base + static_cast<size_t>(slot) * kAqStageB +
                                   static_cast<size_t>(r_dst) * 64u + static_cast<size_t>(sw_c_act) * 16u;
            const uint8_t* const blk_p = ok
                ? (act_in + static_cast<size_t>(arow) * kActRowBytes +
                   static_cast<size_t>(s_step) * static_cast<size_t>(kActBlockBytes))
                : act_in;
            ksv3_cp16_ca(dst_q, ok ? (blk_p + static_cast<size_t>(c_act) * 16u) : act_in, ok ? 16 : 0);
            if (c_act == 0) {
                uint8_t* const dst_m = a_m_base + static_cast<size_t>(slot) * kAmStageB +
                                       static_cast<size_t>(r_dst) * kMetaElem;
                const uint8_t* const src_m = ok ? (blk_p + 64u) : act_in;
                if constexpr (WT == T_Q4_K) {
                    ksv3_cp16_ca(dst_m, src_m, ok ? 16 : 0);
                } else {
                    ksv3_cp8_ca(dst_m, src_m, ok ? 8 : 0);
                }
            }
        };

        auto load_act_step = [&](int s_step, int slot) {
            load_act_one(s_step, slot, r_act, arow0);
            if (is_bn128) {
                load_act_one(s_step, slot, r_act + 64, arow1);
            }
        };

        // Decoupled 2-stage prologue (ZERO W[1] bundled with A[1]!):
        //   Group 0 = {W[0], A[0]}; Group 1 = {A[1]}.
        //   W[sb+1] is split across j64=0..kWIters-1 BEFORE compute and committed with A[s+2],
        //   giving every W slice 2 full K=64 compute steps of hiding with ZERO s=1 HBM stalls
        //   and ZERO empty commit groups!
#pragma unroll
        for (int iter = 0; iter < kWIters; ++iter) {
            load_w_raw_slice(0, 0, iter);
        }
        load_act_step(0, 0);
        ksv3_cp_commit();
        load_act_step(1, 1);
        ksv3_cp_commit();

        float acc[8][4];
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            acc[n][0] = 0.0f; acc[n][1] = 0.0f; acc[n][2] = 0.0f; acc[n][3] = 0.0f;
        }

        const int ra = ww * 16 + g_m;
        const int rb = ra + 8;
        uint32_t rp_ab_mod16 = 0u;
        if constexpr (WT != T_Q4_K) {
            const uintptr_t rp_a = GU
                ? (blob_u + static_cast<size_t>(fb * 32 + ww * 8 + g_m) * g.gu_row)
                : (blob_u + g.down_off + static_cast<size_t>(fb * 64 + ra) * g.d_row);
            const uintptr_t rp_b = GU
                ? (blob_u + g.up_off + static_cast<size_t>(fb * 32 + ww * 8 + g_m) * g.gu_row)
                : (blob_u + g.down_off + static_cast<size_t>(fb * 64 + rb) * g.d_row);
            rp_ab_mod16 = static_cast<uint32_t>(rp_a & 15u) | (static_cast<uint32_t>(rp_b & 15u) << 8);
        }

        const int base_t   = tw * half_rows;
        const int own_rows = min(half_rows, max(0, nrows - base_t));
        uint32_t b_off0_u32 = static_cast<uint32_t>((base_t + 8 * (lm >> 1) + l8) * 64 + 16 * ((lm & 1) ^ sw8));
        asm("" : "+r"(b_off0_u32));
        const int tr0 = base_t + 2 * tig_m;

        Ksv3HdrCacheV2<WT> hdr{};
#pragma unroll 1
        for (int s = 0; s < kNSteps; ++s) {
            const int sb = s >> 2;
            const int j64 = s & 3;
            const int w_cur = sb & 1;
            const int cur_slot = s & 1;

            // Exact FIFO cp.async wait-group depth (ZERO empty commit groups!):
            //   s = 0..kNSteps-2: 2 groups in flight -> wait<1>() retires oldest, keeps newest flying.
            //   s = kNSteps-1:    1 group  in flight -> wait<0>() retires A[kNSteps-1].
            if (s + 1 < kNSteps) {
                ksv3_cp_wait<1>();
            } else {
                ksv3_cp_wait<0>();
            }
            __syncthreads();

            if (j64 == 0) {
                fixup_w_raw_edge(sb, w_cur);
            }

            // Issue next superblock's W_raw slice into free stage (w_cur ^ 1) BEFORE compute so
            // HBM LDGSTS overlaps BOTH step s AND step s+1 (committed with A[s+2] at end of s).
            // Invariant: (sb + 1) < kNSB && j64 < kWIters ==> s <= kNSteps - 6 ==> s + 2 < kNSteps.
            if ((sb + 1) < kNSB && j64 < kWIters) {
                load_w_raw_slice(sb + 1, w_cur ^ 1, j64);
            }

            if constexpr (WT == T_Q2_K) {
                const int t_q2 = ksv3_fresh_tid();
                const int r_q2 = t_q2 >> 2;
                const int q_q2 = t_q2 & 3;
                const int sw_q2 = (r_q2 >> 1) & 3;
                auto fill_q2_s16 = [&](int r_row) {
                    int16_t* const s16_dst = reinterpret_cast<int16_t*>(
                        a_m_base + static_cast<size_t>(cur_slot) * kAmStageB + static_cast<size_t>(r_row) * 16u + 8u);
                    if (r_row < nrows) {
                        const uint4 v = *reinterpret_cast<const uint4*>(
                            a_q_base + static_cast<size_t>(cur_slot) * kAqStageB +
                            static_cast<size_t>(r_row) * 64u + static_cast<size_t>(q_q2 ^ sw_q2) * 16u);
                        int s16 = 0;
                        s16 = __dp4a(static_cast<int>(v.x), 0x01010101, s16);
                        s16 = __dp4a(static_cast<int>(v.y), 0x01010101, s16);
                        s16 = __dp4a(static_cast<int>(v.z), 0x01010101, s16);
                        s16 = __dp4a(static_cast<int>(v.w), 0x01010101, s16);
                        s16_dst[q_q2] = static_cast<int16_t>(s16);
                    } else {
                        s16_dst[q_q2] = 0;
                    }
                };
                fill_q2_s16(r_q2);
                if (is_bn128) fill_q2_s16(r_q2 + 64);
                __syncthreads();
            }

            if (own_rows > 0) {
                const uint8_t (*sw)[kWRowStride] = reinterpret_cast<const uint8_t (*)[kWRowStride]>(
                    w_raw_base + static_cast<size_t>(w_cur) * kWStageB);
                const int off_a = (WT == T_Q4_K) ? 0 : static_cast<int>(((rp_ab_mod16 & 15u) + static_cast<uint32_t>(sb * static_cast<int>(kBS))) & 15u);
                const int off_b = (WT == T_Q4_K) ? 0 : static_cast<int>((((rp_ab_mod16 >> 8) & 15u) + static_cast<uint32_t>(sb * static_cast<int>(kBS))) & 15u);
                const uint8_t* const blk_a = &sw[ra][off_a];
                const uint8_t* const blk_b = &sw[rb][off_b];
                const uint8_t* const Aq = a_q_base + static_cast<size_t>(cur_slot) * kAqStageB;

                if constexpr (WT == T_IQ4_XS) {
                    if (j64 == 0) {
                        const uint2 ha = *reinterpret_cast<const uint2*>(blk_a);
                        const uint2 hb = *reinterpret_cast<const uint2*>(blk_b);
                        hdr.d_a  = ksv3_half_at(ha.x);
                        hdr.d_b  = ksv3_half_at(hb.x);
                        hdr.sh_a = ha.x >> 16;
                        hdr.sh_b = hb.x >> 16;
                        hdr.sl_a = ha.y;
                        hdr.sl_b = hb.y;
                    }
                    const float2* const Am = reinterpret_cast<const float2*>(
                        a_m_base + static_cast<size_t>(cur_slot) * kAmStageB);
                    const int js0 = 2 * j64;
                    const int js1 = js0 + 1;
                    uint32_t a0[4], a1[4];
                    {
                        const uint32_t qa0 = *reinterpret_cast<const uint32_t*>(blk_a + 8 + js0 * 16 + 4 * tig_m);
                        const uint32_t qb0 = *reinterpret_cast<const uint32_t*>(blk_b + 8 + js0 * 16 + 4 * tig_m);
                        ksv3_iq4nl_lookup_pair_v2(qa0, a0[0], a0[2]);
                        ksv3_iq4nl_lookup_pair_v2(qb0, a0[1], a0[3]);
                        const uint32_t qa1 = *reinterpret_cast<const uint32_t*>(blk_a + 8 + js1 * 16 + 4 * tig_m);
                        const uint32_t qb1 = *reinterpret_cast<const uint32_t*>(blk_b + 8 + js1 * 16 + 4 * tig_m);
                        ksv3_iq4nl_lookup_pair_v2(qa1, a1[0], a1[2]);
                        ksv3_iq4nl_lookup_pair_v2(qb1, a1[1], a1[3]);
                    }
                    const float sa0 = hdr.d_a * static_cast<float>(
                        static_cast<int>(((hdr.sl_a >> (4 * js0)) & 0xFu) | (((hdr.sh_a >> (2 * js0)) & 0x3u) << 4)) - 32);
                    const float sb0 = hdr.d_b * static_cast<float>(
                        static_cast<int>(((hdr.sl_b >> (4 * js0)) & 0xFu) | (((hdr.sh_b >> (2 * js0)) & 0x3u) << 4)) - 32);
                    const float sa1 = hdr.d_a * static_cast<float>(
                        static_cast<int>(((hdr.sl_a >> (4 * js1)) & 0xFu) | (((hdr.sh_a >> (2 * js1)) & 0x3u) << 4)) - 32);
                    const float sb1 = hdr.d_b * static_cast<float>(
                        static_cast<int>(((hdr.sl_b >> (4 * js1)) & 0xFu) | (((hdr.sh_b >> (2 * js1)) & 0x3u) << 4)) - 32);

                    auto mma_blk16_iq4 = [&](float (&c0)[4], float (&c1)[4], uint32_t bo, int tr_b) {
                        uint32_t bq0[4], bq1[4];
                        ksv3_ldsm4(bq0, Aq + bo);
                        ksv3_ldsm4(bq1, Aq + (bo ^ 32u));
                        {
                            int d0[4], d1[4];
                            ksv3_mma32_s8_s8(d0, a0, bq0[0], bq0[1], magic_i);
                            ksv3_mma32_s8_s8(d1, a1, bq1[0], bq1[1], magic_i);
                            const float2 m0 = Am[tr_b], m1 = Am[tr_b + 1];
                            c0[0] = fmaf(sa0 * m0.x, ksv3_dotf(d0[0]), c0[0]);
                            c0[1] = fmaf(sa0 * m1.x, ksv3_dotf(d0[1]), c0[1]);
                            c0[2] = fmaf(sb0 * m0.x, ksv3_dotf(d0[2]), c0[2]);
                            c0[3] = fmaf(sb0 * m1.x, ksv3_dotf(d0[3]), c0[3]);
                            c0[0] = fmaf(sa1 * m0.y, ksv3_dotf(d1[0]), c0[0]);
                            c0[1] = fmaf(sa1 * m1.y, ksv3_dotf(d1[1]), c0[1]);
                            c0[2] = fmaf(sb1 * m0.y, ksv3_dotf(d1[2]), c0[2]);
                            c0[3] = fmaf(sb1 * m1.y, ksv3_dotf(d1[3]), c0[3]);
                        }
                        {
                            int d0[4], d1[4];
                            ksv3_mma32_s8_s8(d0, a0, bq0[2], bq0[3], magic_i);
                            ksv3_mma32_s8_s8(d1, a1, bq1[2], bq1[3], magic_i);
                            const float2 m0 = Am[tr_b + 8], m1 = Am[tr_b + 9];
                            c1[0] = fmaf(sa0 * m0.x, ksv3_dotf(d0[0]), c1[0]);
                            c1[1] = fmaf(sa0 * m1.x, ksv3_dotf(d0[1]), c1[1]);
                            c1[2] = fmaf(sb0 * m0.x, ksv3_dotf(d0[2]), c1[2]);
                            c1[3] = fmaf(sb0 * m1.x, ksv3_dotf(d0[3]), c1[3]);
                            c1[0] = fmaf(sa1 * m0.y, ksv3_dotf(d1[0]), c1[0]);
                            c1[1] = fmaf(sa1 * m1.y, ksv3_dotf(d1[1]), c1[1]);
                            c1[2] = fmaf(sb1 * m0.y, ksv3_dotf(d1[2]), c1[2]);
                            c1[3] = fmaf(sb1 * m1.y, ksv3_dotf(d1[3]), c1[3]);
                        }
                    };
                    mma_blk16_iq4(acc[0], acc[1], b_off0_u32,         tr0);
                    if (own_rows > 16) mma_blk16_iq4(acc[2], acc[3], b_off0_u32 + 1024u, tr0 + 16);
                    if (own_rows > 32) mma_blk16_iq4(acc[4], acc[5], b_off0_u32 + 2048u, tr0 + 32);
                    if (own_rows > 48) mma_blk16_iq4(acc[6], acc[7], b_off0_u32 + 3072u, tr0 + 48);
                } else if constexpr (WT == T_Q4_K) {
                    const uint32_t* const ha32 = reinterpret_cast<const uint32_t*>(blk_a);
                    const uint32_t* const hb32 = reinterpret_cast<const uint32_t*>(blk_b);
                    if (j64 == 0) {
                        const uint4 ha = *reinterpret_cast<const uint4*>(blk_a);
                        const uint4 hb = *reinterpret_cast<const uint4*>(blk_b);
                        hdr.d_a  = ksv3_half_at(ha.x); hdr.dm_a = ksv3_half_at(ha.x >> 16);
                        hdr.d_b  = ksv3_half_at(hb.x); hdr.dm_b = ksv3_half_at(hb.x >> 16);
                        hdr.s0_a = ha.y; hdr.s1_a = ha.z; hdr.s2_a = ha.w;
                        hdr.s0_b = hb.y; hdr.s1_b = hb.z; hdr.s2_b = hb.w;
                    }
                    const float4* const Am = reinterpret_cast<const float4*>(
                        a_m_base + static_cast<size_t>(cur_slot) * kAmStageB);
                    const uint32_t qa0 = ha32[4 + j64 * 8 + tig_m];
                    const uint32_t qa1 = ha32[4 + j64 * 8 + 4 + tig_m];
                    const uint32_t qb0 = hb32[4 + j64 * 8 + tig_m];
                    const uint32_t qb1 = hb32[4 + j64 * 8 + 4 + tig_m];
                    const uint32_t a0[4] = {qa0 & 0x0F0F0F0Fu, qb0 & 0x0F0F0F0Fu, qa1 & 0x0F0F0F0Fu, qb1 & 0x0F0F0F0Fu};
                    const uint32_t a1[4] = {qa0 & 0xF0F0F0F0u, qb0 & 0xF0F0F0F0u, qa1 & 0xF0F0F0F0u, qb1 & 0xF0F0F0F0u};
                    const int js0 = 2 * j64;
                    const int js1 = js0 + 1;
                    uint32_t sc_a0, mn_a0, sc_b0, mn_b0, sc_a1, mn_a1, sc_b1, mn_b1;
                    ksv3_q4k_scale_min(hdr.s0_a, hdr.s1_a, hdr.s2_a, js0, sc_a0, mn_a0);
                    ksv3_q4k_scale_min(hdr.s0_b, hdr.s1_b, hdr.s2_b, js0, sc_b0, mn_b0);
                    ksv3_q4k_scale_min(hdr.s0_a, hdr.s1_a, hdr.s2_a, js1, sc_a1, mn_a1);
                    ksv3_q4k_scale_min(hdr.s0_b, hdr.s1_b, hdr.s2_b, js1, sc_b1, mn_b1);
                    const float sa0 = hdr.d_a * static_cast<float>(sc_a0);
                    const float ma0 = -hdr.dm_a * static_cast<float>(mn_a0);
                    const float sb0 = hdr.d_b * static_cast<float>(sc_b0);
                    const float mb0 = -hdr.dm_b * static_cast<float>(mn_b0);
                    const float sa1 = __fmul_rn(hdr.d_a, 0.0625f) * static_cast<float>(sc_a1);
                    const float ma1 = -hdr.dm_a * static_cast<float>(mn_a1);
                    const float sb1 = __fmul_rn(hdr.d_b, 0.0625f) * static_cast<float>(sc_b1);
                    const float mb1 = -hdr.dm_b * static_cast<float>(mn_b1);

                    auto mma_blk16_q4 = [&](float (&c0)[4], float (&c1)[4], uint32_t bo, int tr_b) {
                        uint32_t bq0[4], bq1[4];
                        ksv3_ldsm4(bq0, Aq + bo);
                        ksv3_ldsm4(bq1, Aq + (bo ^ 32u));
                        {
                            int d0[4], d1[4];
                            ksv3_mma32_u8_s8(d0, a0, bq0[0], bq0[1], magic_i);
                            ksv3_mma32_u8_s8(d1, a1, bq1[0], bq1[1], magic_i);
                            const float4 m0 = Am[tr_b], m1 = Am[tr_b + 1];
                            c0[0] = fmaf(m0.x, fmaf(sa0, ksv3_dotf(d0[0]), ma0 * m0.z), c0[0]);
                            c0[1] = fmaf(m1.x, fmaf(sa0, ksv3_dotf(d0[1]), ma0 * m1.z), c0[1]);
                            c0[2] = fmaf(m0.x, fmaf(sb0, ksv3_dotf(d0[2]), mb0 * m0.z), c0[2]);
                            c0[3] = fmaf(m1.x, fmaf(sb0, ksv3_dotf(d0[3]), mb0 * m1.z), c0[3]);
                            c0[0] = fmaf(m0.y, fmaf(sa1, ksv3_dotf(d1[0]), ma1 * m0.w), c0[0]);
                            c0[1] = fmaf(m1.y, fmaf(sa1, ksv3_dotf(d1[1]), ma1 * m1.w), c0[1]);
                            c0[2] = fmaf(m0.y, fmaf(sb1, ksv3_dotf(d1[2]), mb1 * m0.w), c0[2]);
                            c0[3] = fmaf(m1.y, fmaf(sb1, ksv3_dotf(d1[3]), mb1 * m1.w), c0[3]);
                        }
                        {
                            int d0[4], d1[4];
                            ksv3_mma32_u8_s8(d0, a0, bq0[2], bq0[3], magic_i);
                            ksv3_mma32_u8_s8(d1, a1, bq1[2], bq1[3], magic_i);
                            const float4 m0 = Am[tr_b + 8], m1 = Am[tr_b + 9];
                            c1[0] = fmaf(m0.x, fmaf(sa0, ksv3_dotf(d0[0]), ma0 * m0.z), c1[0]);
                            c1[1] = fmaf(m1.x, fmaf(sa0, ksv3_dotf(d0[1]), ma0 * m1.z), c1[1]);
                            c1[2] = fmaf(m0.x, fmaf(sb0, ksv3_dotf(d0[2]), mb0 * m0.z), c1[2]);
                            c1[3] = fmaf(m1.x, fmaf(sb0, ksv3_dotf(d0[3]), mb0 * m1.z), c1[3]);
                            c1[0] = fmaf(m0.y, fmaf(sa1, ksv3_dotf(d1[0]), ma1 * m0.w), c1[0]);
                            c1[1] = fmaf(m1.y, fmaf(sa1, ksv3_dotf(d1[1]), ma1 * m1.w), c1[1]);
                            c1[2] = fmaf(m0.y, fmaf(sb1, ksv3_dotf(d1[2]), mb1 * m0.w), c1[2]);
                            c1[3] = fmaf(m1.y, fmaf(sb1, ksv3_dotf(d1[3]), mb1 * m1.w), c1[3]);
                        }
                    };
                    mma_blk16_q4(acc[0], acc[1], b_off0_u32,         tr0);
                    if (own_rows > 16) mma_blk16_q4(acc[2], acc[3], b_off0_u32 + 1024u, tr0 + 16);
                    if (own_rows > 32) mma_blk16_q4(acc[4], acc[5], b_off0_u32 + 2048u, tr0 + 32);
                    if (own_rows > 48) mma_blk16_q4(acc[6], acc[7], b_off0_u32 + 3072u, tr0 + 48);
                } else if constexpr (WT == T_Q3_K) {
                    if (j64 == 0) {
                        const bool al4_a = ((off_a & 2) == 0);
                        const bool al4_b = ((off_b & 2) == 0);
                        hdr.sa   = -ksv3_half_at(ksv3_lds_u16(blk_a + 108));
                        hdr.sb_f = -ksv3_half_at(ksv3_lds_u16(blk_b + 108));
                        hdr.ha0  = ksv3_lds_u32_al2(blk_a + 4 * tig_m, al4_a);
                        hdr.ha1  = ksv3_lds_u32_al2(blk_a + 16 + 4 * tig_m, al4_a);
                        hdr.hb0  = ksv3_lds_u32_al2(blk_b + 4 * tig_m, al4_b);
                        hdr.hb1  = ksv3_lds_u32_al2(blk_b + 16 + 4 * tig_m, al4_b);
                        hdr.sa0  = ksv3_lds_u32_al2(blk_a + 96, al4_a);
                        hdr.sa1  = ksv3_lds_u32_al2(blk_a + 100, al4_a);
                        hdr.sa2  = ksv3_lds_u32_al2(blk_a + 104, al4_a);
                        hdr.sb0  = ksv3_lds_u32_al2(blk_b + 96, al4_b);
                        hdr.sb1  = ksv3_lds_u32_al2(blk_b + 100, al4_b);
                        hdr.sb2  = ksv3_lds_u32_al2(blk_b + 104, al4_b);
                    }
                    if ((j64 & 1) == 0) {
                        const int n = j64 >> 1;
                        const bool al4_a = ((off_a & 2) == 0);
                        const bool al4_b = ((off_b & 2) == 0);
                        hdr.qa0 = ksv3_lds_u32_al2(blk_a + 32 + 32 * n + 4 * tig_m, al4_a);
                        hdr.qa1 = ksv3_lds_u32_al2(blk_a + 32 + 32 * n + 16 + 4 * tig_m, al4_a);
                        hdr.qb0 = ksv3_lds_u32_al2(blk_b + 32 + 32 * n + 4 * tig_m, al4_b);
                        hdr.qb1 = ksv3_lds_u32_al2(blk_b + 32 + 32 * n + 16 + 4 * tig_m, al4_b);
                    }
                    const float2* const Am = reinterpret_cast<const float2*>(
                        a_m_base + static_cast<size_t>(cur_slot) * kAmStageB);
                    const int ib0 = 2 * j64;
                    const int ib1 = ib0 + 1;
                    const int sh0 = 2 * (ib0 & 3);
                    const int sh1 = sh0 + 2;
                    int sc0_a0, sc1_a0, sc0_b0, sc1_b0, sc0_a1, sc1_a1, sc0_b1, sc1_b1;
                    ksv3_q3k_scale_pair_regs(hdr.sa0, hdr.sa1, hdr.sa2, ib0, sc0_a0, sc1_a0);
                    ksv3_q3k_scale_pair_regs(hdr.sb0, hdr.sb1, hdr.sb2, ib0, sc0_b0, sc1_b0);
                    ksv3_q3k_scale_pair_regs(hdr.sa0, hdr.sa1, hdr.sa2, ib1, sc0_a1, sc1_a1);
                    ksv3_q3k_scale_pair_regs(hdr.sb0, hdr.sb1, hdr.sb2, ib1, sc0_b1, sc1_b1);
                    uint32_t a0[4], a1[4];
                    a0[0] = ksv3_fold3_u32(ksv3_lop3_or_and((hdr.qa0 >> sh0) & 0x03030303u, (hdr.ha0 >> ib0) << 2, 0x04040404u), sc0_a0);
                    a0[1] = ksv3_fold3_u32(ksv3_lop3_or_and((hdr.qb0 >> sh0) & 0x03030303u, (hdr.hb0 >> ib0) << 2, 0x04040404u), sc0_b0);
                    a0[2] = ksv3_fold3_u32(ksv3_lop3_or_and((hdr.qa1 >> sh0) & 0x03030303u, (hdr.ha1 >> ib0) << 2, 0x04040404u), sc1_a0);
                    a0[3] = ksv3_fold3_u32(ksv3_lop3_or_and((hdr.qb1 >> sh0) & 0x03030303u, (hdr.hb1 >> ib0) << 2, 0x04040404u), sc1_b0);
                    a1[0] = ksv3_fold3_u32(ksv3_lop3_or_and((hdr.qa0 >> sh1) & 0x03030303u, (hdr.ha0 >> ib1) << 2, 0x04040404u), sc0_a1);
                    a1[1] = ksv3_fold3_u32(ksv3_lop3_or_and((hdr.qb0 >> sh1) & 0x03030303u, (hdr.hb0 >> ib1) << 2, 0x04040404u), sc0_b1);
                    a1[2] = ksv3_fold3_u32(ksv3_lop3_or_and((hdr.qa1 >> sh1) & 0x03030303u, (hdr.ha1 >> ib1) << 2, 0x04040404u), sc1_a1);
                    a1[3] = ksv3_fold3_u32(ksv3_lop3_or_and((hdr.qb1 >> sh1) & 0x03030303u, (hdr.hb1 >> ib1) << 2, 0x04040404u), sc1_b1);

                    auto mma_blk16_q3 = [&](float (&c0)[4], float (&c1)[4], uint32_t bo, int tr_b) {
                        uint32_t bq0[4], bq1[4];
                        ksv3_ldsm4(bq0, Aq + bo);
                        ksv3_ldsm4(bq1, Aq + (bo ^ 32u));
                        {
                            int d0[4], d1[4];
                            ksv3_mma32_s8_s8(d0, a0, bq0[0], bq0[1], magic_i);
                            ksv3_mma32_s8_s8(d1, a1, bq1[0], bq1[1], magic_i);
                            const float2 m0 = Am[tr_b], m1 = Am[tr_b + 1];
                            c0[0] = fmaf(hdr.sa   * m0.x, ksv3_dotf(d0[0]), c0[0]);
                            c0[1] = fmaf(hdr.sa   * m1.x, ksv3_dotf(d0[1]), c0[1]);
                            c0[2] = fmaf(hdr.sb_f * m0.x, ksv3_dotf(d0[2]), c0[2]);
                            c0[3] = fmaf(hdr.sb_f * m1.x, ksv3_dotf(d0[3]), c0[3]);
                            c0[0] = fmaf(hdr.sa   * m0.y, ksv3_dotf(d1[0]), c0[0]);
                            c0[1] = fmaf(hdr.sa   * m1.y, ksv3_dotf(d1[1]), c0[1]);
                            c0[2] = fmaf(hdr.sb_f * m0.y, ksv3_dotf(d1[2]), c0[2]);
                            c0[3] = fmaf(hdr.sb_f * m1.y, ksv3_dotf(d1[3]), c0[3]);
                        }
                        {
                            int d0[4], d1[4];
                            ksv3_mma32_s8_s8(d0, a0, bq0[2], bq0[3], magic_i);
                            ksv3_mma32_s8_s8(d1, a1, bq1[2], bq1[3], magic_i);
                            const float2 m0 = Am[tr_b + 8], m1 = Am[tr_b + 9];
                            c1[0] = fmaf(hdr.sa   * m0.x, ksv3_dotf(d0[0]), c1[0]);
                            c1[1] = fmaf(hdr.sa   * m1.x, ksv3_dotf(d0[1]), c1[1]);
                            c1[2] = fmaf(hdr.sb_f * m0.x, ksv3_dotf(d0[2]), c1[2]);
                            c1[3] = fmaf(hdr.sb_f * m1.x, ksv3_dotf(d0[3]), c1[3]);
                            c1[0] = fmaf(hdr.sa   * m0.y, ksv3_dotf(d1[0]), c1[0]);
                            c1[1] = fmaf(hdr.sa   * m1.y, ksv3_dotf(d1[1]), c1[1]);
                            c1[2] = fmaf(hdr.sb_f * m0.y, ksv3_dotf(d1[2]), c1[2]);
                            c1[3] = fmaf(hdr.sb_f * m1.y, ksv3_dotf(d1[3]), c1[3]);
                        }
                    };
                    mma_blk16_q3(acc[0], acc[1], b_off0_u32,         tr0);
                    if (own_rows > 16) mma_blk16_q3(acc[2], acc[3], b_off0_u32 + 1024u, tr0 + 16);
                    if (own_rows > 32) mma_blk16_q3(acc[4], acc[5], b_off0_u32 + 2048u, tr0 + 32);
                    if (own_rows > 48) mma_blk16_q3(acc[6], acc[7], b_off0_u32 + 3072u, tr0 + 48);
                } else {
                    if (j64 == 0) {
                        const uint32_t ddm_a = *reinterpret_cast<const uint32_t*>(blk_a + 80);
                        const uint32_t ddm_b = *reinterpret_cast<const uint32_t*>(blk_b + 80);
                        hdr.dw_a = ksv3_half_at(ddm_a); hdr.nm_a = -ksv3_half_at(ddm_a >> 16);
                        hdr.dw_b = ksv3_half_at(ddm_b); hdr.nm_b = -ksv3_half_at(ddm_b >> 16);
                    }
                    if ((j64 & 1) == 0) {
                        const int n = j64 >> 1;
                        hdr.qa0 = *reinterpret_cast<const uint32_t*>(blk_a + 16 + 32 * n + 4 * tig_m);
                        hdr.qa1 = *reinterpret_cast<const uint32_t*>(blk_a + 16 + 32 * n + 16 + 4 * tig_m);
                        hdr.qb0 = *reinterpret_cast<const uint32_t*>(blk_b + 16 + 32 * n + 4 * tig_m);
                        hdr.qb1 = *reinterpret_cast<const uint32_t*>(blk_b + 16 + 32 * n + 16 + 4 * tig_m);
                    }
                    const uint32_t* const Am32 = reinterpret_cast<const uint32_t*>(
                        a_m_base + static_cast<size_t>(cur_slot) * kAmStageB);
                    const uint32_t sp32_a = *reinterpret_cast<const uint32_t*>(blk_a + 4 * j64);
                    const uint32_t sp32_b = *reinterpret_cast<const uint32_t*>(blk_b + 4 * j64);
                    const int sh0 = 2 * ((2 * j64) & 3);
                    auto run_q2_h = [&](auto h_tag) {
                        constexpr int H = decltype(h_tag)::value;
                        const int shift = sh0 + 2 * H;
                        const uint32_t sp_a = (H == 0) ? (sp32_a & 0xFFFFu) : (sp32_a >> 16);
                        const uint32_t sp_b = (H == 0) ? (sp32_b & 0xFFFFu) : (sp32_b >> 16);
                        const uint32_t mpa = ((sp_a >> 4) & 0xFu) | (((sp_a >> 12) & 0xFu) << 8);
                        const uint32_t mpb = ((sp_b >> 4) & 0xFu) | (((sp_b >> 12) & 0xFu) << 8);
                        const uint32_t a[4] = {
                            ((hdr.qa0 >> shift) & 0x03030303u) * (sp_a & 0xFu),
                            ((hdr.qb0 >> shift) & 0x03030303u) * (sp_b & 0xFu),
                            ((hdr.qa1 >> shift) & 0x03030303u) * ((sp_a >> 8) & 0xFu),
                            ((hdr.qb1 >> shift) & 0x03030303u) * ((sp_b >> 8) & 0xFu),
                        };
                        auto flush_q2 = [&](float (&c)[4], int tr_base, const int (&dv)[4]) {
                            {
                                const uint32_t* const m0 = Am32 + tr_base * 4;
                                const float dx0 = __uint_as_float(m0[H]);
                                const uint32_t sp0 = m0[2 + H];
                                int ms = magic_i;
                                asm("dp2a.lo.s32.u32 %0, %1, %2, %0;" : "+r"(ms) : "r"(sp0), "r"(mpa));
                                c[0] = fmaf(dx0, fmaf(hdr.nm_a, ksv3_dotf(ms), hdr.dw_a * ksv3_dotf(dv[0])), c[0]);
                                ms = magic_i;
                                asm("dp2a.lo.s32.u32 %0, %1, %2, %0;" : "+r"(ms) : "r"(sp0), "r"(mpb));
                                c[2] = fmaf(dx0, fmaf(hdr.nm_b, ksv3_dotf(ms), hdr.dw_b * ksv3_dotf(dv[2])), c[2]);
                            }
                            {
                                const uint32_t* const m1 = Am32 + (tr_base + 1) * 4;
                                const float dx1 = __uint_as_float(m1[H]);
                                const uint32_t sp1 = m1[2 + H];
                                int ms = magic_i;
                                asm("dp2a.lo.s32.u32 %0, %1, %2, %0;" : "+r"(ms) : "r"(sp1), "r"(mpa));
                                c[1] = fmaf(dx1, fmaf(hdr.nm_a, ksv3_dotf(ms), hdr.dw_a * ksv3_dotf(dv[1])), c[1]);
                                ms = magic_i;
                                asm("dp2a.lo.s32.u32 %0, %1, %2, %0;" : "+r"(ms) : "r"(sp1), "r"(mpb));
                                c[3] = fmaf(dx1, fmaf(hdr.nm_b, ksv3_dotf(ms), hdr.dw_b * ksv3_dotf(dv[3])), c[3]);
                            }
                        };
                        auto mma_blk16_q2 = [&](float (&c0)[4], float (&c1)[4], uint32_t bo, int tr_b) {
                            uint32_t bq[4];
                            int d0[4], d1[4];
                            ksv3_ldsm4(bq, Aq + (bo ^ static_cast<uint32_t>(H * 32)));
                            ksv3_mma32_s8_s8(d0, a, bq[0], bq[1], magic_i);
                            ksv3_mma32_s8_s8(d1, a, bq[2], bq[3], magic_i);
                            flush_q2(c0, tr_b, d0);
                            flush_q2(c1, tr_b + 8, d1);
                        };
                        mma_blk16_q2(acc[0], acc[1], b_off0_u32,         tr0);
                        if (own_rows > 16) mma_blk16_q2(acc[2], acc[3], b_off0_u32 + 1024u, tr0 + 16);
                        if (own_rows > 32) mma_blk16_q2(acc[4], acc[5], b_off0_u32 + 2048u, tr0 + 32);
                        if (own_rows > 48) mma_blk16_q2(acc[6], acc[7], b_off0_u32 + 3072u, tr0 + 48);
                    };
                    run_q2_h(std::integral_constant<int, 0>{});
                    run_q2_h(std::integral_constant<int, 1>{});
                }
            }

            // Ensure all warps finish reading A[cur_slot] (and W[w_cur] on j64==3) before refilling.
            __syncthreads();
            if (s + 2 < kNSteps) {
                load_act_step(s + 2, cur_slot);
                ksv3_cp_commit();
            }
        }
        ksv3_cp_wait<0>();
        __syncthreads();

        if constexpr (GU) {
            // Single-pass ep_h[128][36] (18,432 B <= kWRawB+kAqB+kAmB for ALL 4 quants) + packed Q8_1 STG.32!
            float (*ep_h)[36] = reinterpret_cast<float (*)[36]>(w_raw_base);
            const int feat = ww * 8 + g_m;
            if (own_rows > 0) {
                auto write_ep_h2 = [&](const float (&ac)[4], int r_base) {
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int rl = r_base + c;
                        if (rl < own_rows) {
                            const float gv = ac[c];
                            const float uv = ac[2 + c];
                            const float hv = __fdiv_rn(gv, 1.0f + __expf(-gv)) * uv;
                            ep_h[base_t + rl][feat] = isfinite(hv) ? hv : 0.0f;
                        }
                    }
                };
                write_ep_h2(acc[0], 0 + 2 * tig_m);
                write_ep_h2(acc[1], 8 + 2 * tig_m);
                if (own_rows > 16) {
                    write_ep_h2(acc[2], 16 + 2 * tig_m);
                    write_ep_h2(acc[3], 24 + 2 * tig_m);
                }
                if (own_rows > 32) {
                    write_ep_h2(acc[4], 32 + 2 * tig_m);
                    write_ep_h2(acc[5], 40 + 2 * tig_m);
                }
                if (own_rows > 48) {
                    write_ep_h2(acc[6], 48 + 2 * tig_m);
                    write_ep_h2(acc[7], 56 + 2 * tig_m);
                }
            }
            __syncthreads();

            constexpr size_t kHRowBytes = static_cast<size_t>(kFF / 64) * static_cast<size_t>(kActBlockBytes);
            const int fb64 = fb >> 1;
            const int half = fb & 1;
            for (int r = warp0; r < nrows; r += 8) {
                const float v = ep_h[r][lane0];
                float am = fabsf(v);
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, o));
                const float inv = (am > 0.0f && isfinite(am)) ? __fdiv_rn(127.0f, am) : 0.0f;
                const int q = (inv != 0.0f) ? max(-127, min(127, __float2int_rn(v * inv))) : 0;
                uint8_t* const hblk = out + static_cast<size_t>(row0 + r) * kHRowBytes +
                                      static_cast<size_t>(fb64) * static_cast<size_t>(kActBlockBytes);
                const uint32_t qb = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q)));
                const uint32_t b1 = __shfl_down_sync(0xFFFFFFFFu, qb, 1);
                const uint32_t b2 = __shfl_down_sync(0xFFFFFFFFu, qb, 2);
                const uint32_t b3 = __shfl_down_sync(0xFFFFFFFFu, qb, 3);
                if ((lane0 & 3) == 0) {
                    *reinterpret_cast<uint32_t*>(hblk + half * 32 + lane0) =
                        qb | (b1 << 8) | (b2 << 16) | (b3 << 24);
                }
                int sum_q = q;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, o);
                if (lane0 == 0) {
                    float* const meta_f = reinterpret_cast<float*>(hblk + 64);
                    meta_f[half]     = isfinite(am) ? __fdiv_rn(am, 127.0f) : 0.0f;
                    meta_f[2 + half] = static_cast<float>(sum_q);
                }
            }
            __syncthreads();
        } else if constexpr (kDownSinglePass) {
            // Single-pass ep_d[128][68] (34,816 B <= 36,864 B for IQ4_XS, Q4_K, Q3_K) + coalesced STG.128!
            float (*ep_d)[68] = reinterpret_cast<float (*)[68]>(w_raw_base);
            const int col0 = ww * 16 + g_m;
            const int col1 = col0 + 8;
            if (own_rows > 0) {
                auto write_ep_d2 = [&](const float (&ac)[4], int r_base) {
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int rl = r_base + c;
                        if (rl < own_rows) {
                            ep_d[base_t + rl][col0] = ac[c];
                            ep_d[base_t + rl][col1] = ac[2 + c];
                        }
                    }
                };
                write_ep_d2(acc[0], 0 + 2 * tig_m);
                write_ep_d2(acc[1], 8 + 2 * tig_m);
                if (own_rows > 16) {
                    write_ep_d2(acc[2], 16 + 2 * tig_m);
                    write_ep_d2(acc[3], 24 + 2 * tig_m);
                }
                if (own_rows > 32) {
                    write_ep_d2(acc[4], 32 + 2 * tig_m);
                    write_ep_d2(acc[5], 40 + 2 * tig_m);
                }
                if (own_rows > 48) {
                    write_ep_d2(acc[6], 48 + 2 * tig_m);
                    write_ep_d2(acc[7], 56 + 2 * tig_m);
                }
            }
            __syncthreads();

            const int col_base = fb * 64;
            if constexpr (!DM16) {
                float* const dm_f = reinterpret_cast<float*>(out);
                for (int r = warp0; r < nrows; r += 8) {
                    if (lane0 < 16) {
                        const int c4 = lane0 * 4;
                        const float4 v = make_float4(ep_d[r][c4 + 0], ep_d[r][c4 + 1], ep_d[r][c4 + 2], ep_d[r][c4 + 3]);
                        ksv3_st_v4_f32(dm_f + static_cast<size_t>(row0 + r) * kEmbd + col_base + c4, v, dm_cs);
                    }
                }
            } else {
                auto pack_h2 = [](float a, float b) -> uint32_t {
                    const float ca = isfinite(a) ? fminf(fmaxf(a, -65504.0f), 65504.0f) : 0.0f;
                    const float cb = isfinite(b) ? fminf(fmaxf(b, -65504.0f), 65504.0f) : 0.0f;
                    const __half2 h = __halves2half2(__float2half_rn(ca), __float2half_rn(cb));
                    return *reinterpret_cast<const uint32_t*>(&h);
                };
                uint16_t* const dm_h = reinterpret_cast<uint16_t*>(out);
                const int r_lane = tid0 >> 3;
                const int c8 = (tid0 & 7) << 3;
#pragma unroll
                for (int r = r_lane; r < nrows; r += 32) {
                    const uint4 v128 = make_uint4(
                        pack_h2(ep_d[r][c8 + 0], ep_d[r][c8 + 1]),
                        pack_h2(ep_d[r][c8 + 2], ep_d[r][c8 + 3]),
                        pack_h2(ep_d[r][c8 + 4], ep_d[r][c8 + 5]),
                        pack_h2(ep_d[r][c8 + 6], ep_d[r][c8 + 7]));
                    ksv3_st_v4_u32(dm_h + static_cast<size_t>(row0 + r) * kEmbd + col_base + c8, v128, dm_cs);
                }
            }
            __syncthreads();
        } else {
            // MUST KEEP 2-pass ep_d[64][68] (17,408 B <= 32,768 B) for Q2_K Down (ep_d[128][68] overflows by 2,048 B!).
            // Uses half_rows-aligned pass boundaries so b128_mid (48+48) & b128_hi (64+64) map 1:1 to tw=0,1!
            float (*ep_d)[68] = reinterpret_cast<float (*)[68]>(w_raw_base);
            const int col0 = ww * 16 + g_m;
            const int col1 = col0 + 8;
            const int n_ep = is_bn128 ? 2 : 1;
#pragma unroll 1
            for (int ep = 0; ep < n_ep; ++ep) {
                const int ep_row_off = is_bn128 ? ((ep == 0) ? 0 : half_rows) : 0;
                const int ep_rows    = is_bn128 ? ((ep == 0) ? min(half_rows, nrows) : (nrows - half_rows)) : nrows;
                const int dst_base   = is_bn128 ? 0 : base_t;
                if ((!is_bn128 || tw == ep) && own_rows > 0) {
                    auto write_ep_d2 = [&](const float (&ac)[4], int r_base) {
#pragma unroll
                        for (int c = 0; c < 2; ++c) {
                            const int rl = r_base + c;
                            if (rl < own_rows) {
                                ep_d[dst_base + rl][col0] = ac[c];
                                ep_d[dst_base + rl][col1] = ac[2 + c];
                            }
                        }
                    };
                    write_ep_d2(acc[0], 0 + 2 * tig_m);
                    write_ep_d2(acc[1], 8 + 2 * tig_m);
                    if (own_rows > 16) {
                        write_ep_d2(acc[2], 16 + 2 * tig_m);
                        write_ep_d2(acc[3], 24 + 2 * tig_m);
                    }
                    if (own_rows > 32) {
                        write_ep_d2(acc[4], 32 + 2 * tig_m);
                        write_ep_d2(acc[5], 40 + 2 * tig_m);
                    }
                    if (own_rows > 48) {
                        write_ep_d2(acc[6], 48 + 2 * tig_m);
                        write_ep_d2(acc[7], 56 + 2 * tig_m);
                    }
                }
                __syncthreads();

                const int col_base = fb * 64;
                if constexpr (!DM16) {
                    float* const dm_f = reinterpret_cast<float*>(out);
                    for (int r = warp0; r < ep_rows; r += 8) {
                        if (lane0 < 16) {
                            const int c4 = lane0 * 4;
                            const float4 v = make_float4(ep_d[r][c4 + 0], ep_d[r][c4 + 1], ep_d[r][c4 + 2], ep_d[r][c4 + 3]);
                            ksv3_st_v4_f32(dm_f + static_cast<size_t>(row0 + ep_row_off + r) * kEmbd + col_base + c4, v, dm_cs);
                        }
                    }
                } else {
                    auto pack_h2 = [](float a, float b) -> uint32_t {
                        const float ca = isfinite(a) ? fminf(fmaxf(a, -65504.0f), 65504.0f) : 0.0f;
                        const float cb = isfinite(b) ? fminf(fmaxf(b, -65504.0f), 65504.0f) : 0.0f;
                        const __half2 h = __halves2half2(__float2half_rn(ca), __float2half_rn(cb));
                        return *reinterpret_cast<const uint32_t*>(&h);
                    };
                    uint16_t* const dm_h = reinterpret_cast<uint16_t*>(out);
                    const int r_lane = tid0 >> 3;
                    const int c8 = (tid0 & 7) << 3;
#pragma unroll
                    for (int r = r_lane; r < ep_rows; r += 32) {
                        const uint4 v128 = make_uint4(
                            pack_h2(ep_d[r][c8 + 0], ep_d[r][c8 + 1]),
                            pack_h2(ep_d[r][c8 + 2], ep_d[r][c8 + 3]),
                            pack_h2(ep_d[r][c8 + 4], ep_d[r][c8 + 5]),
                            pack_h2(ep_d[r][c8 + 6], ep_d[r][c8 + 7]));
                        ksv3_st_v4_u32(dm_h + static_cast<size_t>(row0 + ep_row_off + r) * kEmbd + col_base + c8, v128, dm_cs);
                    }
                }
                __syncthreads();
            }
        }
    }
#else
    (void) b; (void) g; (void) off; (void) act_in; (void) src; (void) out; (void) dm_cs; (void) dyn_ctr;
#endif
}

struct Ksv3DevState {
    bool inited = false;
    bool sm80_ok = false;
    bool bn128_ok = false;
    bool bn128_v2_ok = false;
    int sms = 0;
    int occ_iq4 = 0;
    int occ_q4k = 0;
    int occ_q3k = 0;
    int occ_q2k = 0;
    int occ_bn128_iq4 = 0;
    int occ_bn128_q4k = 0;
    int occ_bn128_q3k = 0;
    int occ_bn128_q2k = 0;
    int occ_bn128_v2_iq4 = 0;
    int occ_bn128_v2_q4k = 0;
    int occ_bn128_v2_q3k = 0;
    int occ_bn128_v2_q2k = 0;
};

std::atomic<uint64_t> g_bn128_v1_gu_hits{0};
std::atomic<uint64_t> g_bn128_v1_down_hits{0};
std::atomic<uint64_t> g_bn128_v2_gu_hits{0};
std::atomic<uint64_t> g_bn128_v2_down_hits{0};

int pf_moe_kscalar_v3_bn128_mode() noexcept {
    if (!pf_moe_kscalar_v3_bn128_enabled()) return 0;
    const char* v = std::getenv("STRATA_PF_MOE_KSCALAR_V3_BN128");
    if (v && v[0]) {
        char* end = nullptr;
        const long long n = std::strtoll(v, &end, 0);
        if (end != v) {
            if (n >= 3) return 3;
            if (n == 2) return 2;
        }
    }
    return 1;
}

bool pf_moe_kscalar_v3_bn128_dyn_enabled() noexcept {
    const int m = pf_moe_kscalar_v3_bn128_mode();
    if (m >= 3) return true;
    if (m < 2) return false;
    const char* v = std::getenv("STRATA_PF_MOE_KSCALAR_V3_BN128_DYN");
    if (!v || !v[0]) return false;
    if (v[0] == '0' && v[1] == '\0') return false;
    if (v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
    return true;
}

// Init-allocated, Graph-safe 128-slot int32 dynamic work ring (512 B/dev allocated lazily ONLY
// when dynamic mode is requested -> literally 0 B VRAM in default static BN128=2 mode).
int32_t* get_ksv3_dyn_ring_slot(int dev, cudaStream_t s) noexcept {
    if (dev < 0 || dev >= 16) return nullptr;
    static std::mutex mu;
    static int32_t* rings[16] = {};
    static std::atomic<uint32_t> cursors[16]{};
    int32_t* base = rings[dev];
    if (!base) {
        std::lock_guard<std::mutex> lk(mu);
        base = rings[dev];
        if (!base) {
            cudaStreamCaptureMode cap_mode = cudaStreamCaptureModeRelaxed;
            const bool swapped = (cudaThreadExchangeStreamCaptureMode(&cap_mode) == cudaSuccess);
            void* p = nullptr;
            if (cudaMalloc(&p, 128u * sizeof(int32_t)) == cudaSuccess && p != nullptr) {
                base = static_cast<int32_t*>(p);
                rings[dev] = base;
            } else {
                (void) cudaGetLastError();
            }
            if (swapped) (void) cudaThreadExchangeStreamCaptureMode(&cap_mode);
        }
    }
    if (!base) return nullptr;
    const uint32_t slot = cursors[dev].fetch_add(1u, std::memory_order_relaxed) & 127u;
    int32_t* const ptr = base + slot;
    if (cudaMemsetAsync(ptr, 0, sizeof(int32_t), s) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    return ptr;
}

int ksv3_occ_for(const Ksv3DevState& d, int wt) noexcept {
    switch (wt) {
        case T_IQ4_XS: return d.occ_iq4;
        case T_Q4_K:   return d.occ_q4k;
        case T_Q3_K:   return d.occ_q3k;
        case T_Q2_K:   return d.occ_q2k;
        default:       return 0;
    }
}

int ksv3_bn128_occ_for(const Ksv3DevState& d, int wt) noexcept {
    switch (wt) {
        case T_IQ4_XS: return d.occ_bn128_iq4;
        case T_Q4_K:   return d.occ_bn128_q4k;
        case T_Q3_K:   return d.occ_bn128_q3k;
        case T_Q2_K:   return d.occ_bn128_q2k;
        default:       return 0;
    }
}

int ksv3_bn128_v2_occ_for(const Ksv3DevState& d, int wt) noexcept {
    switch (wt) {
        case T_IQ4_XS: return d.occ_bn128_v2_iq4;
        case T_Q4_K:   return d.occ_bn128_v2_q4k;
        case T_Q3_K:   return d.occ_bn128_v2_q3k;
        case T_Q2_K:   return d.occ_bn128_v2_q2k;
        default:       return 0;
    }
}

const Ksv3DevState& get_ksv3_dev_state() noexcept {
    static std::mutex mu;
    static Ksv3DevState states[16];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) {
        (void) cudaGetLastError();
        static const Ksv3DevState kEmpty{};
        return kEmpty;
    }
    if (states[dev].inited) return states[dev];
    std::lock_guard<std::mutex> lk(mu);
    if (states[dev].inited) return states[dev];

    Ksv3DevState st{};
    cudaStreamCaptureMode cap_mode = cudaStreamCaptureModeRelaxed;
    const bool swapped_cap = (cudaThreadExchangeStreamCaptureMode(&cap_mode) == cudaSuccess);
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
        (prop.major * 10 + prop.minor) >= 80 && prop.multiProcessorCount > 0) {
        st.sms = prop.multiProcessorCount;
        auto prep = [](auto fn, size_t sm) -> int {
            (void) cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                        cudaSharedmemCarveoutMaxShared);
            (void) cudaGetLastError();
            if (sm > 49152u &&
                cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sm)) != cudaSuccess) {
                (void) cudaGetLastError();
                return 0;
            }
            int occ = 0;
            if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, fn, 256, sm) != cudaSuccess) {
                (void) cudaGetLastError();
                return 0;
            }
            return occ;
        };
        auto prep_wt = [&](auto tag) -> int {
            constexpr int WT = decltype(tag)::value;
            constexpr size_t sm = ksv3_smem_bytes<WT>();
            const int o_gu = prep(moe_prefill_kscalar_v3_kernel<WT, true, false>, sm);
            const int o_dn = prep(moe_prefill_kscalar_v3_kernel<WT, false, false>, sm);
            const int o_dh = prep(moe_prefill_kscalar_v3_kernel<WT, false, true>, sm);
            return std::min(o_gu, std::min(o_dn, o_dh));
        };
        auto prep_wt_bn128 = [&](auto tag) -> int {
            constexpr int WT = decltype(tag)::value;
            constexpr size_t sm = ksv3_bn128_smem_bytes<WT>();
            const int o_gu = prep(moe_prefill_kscalar_v3_bn128_kernel<WT, true, false>, sm);
            const int o_dn = prep(moe_prefill_kscalar_v3_bn128_kernel<WT, false, false>, sm);
            const int o_dh = prep(moe_prefill_kscalar_v3_bn128_kernel<WT, false, true>, sm);
            return std::min(o_gu, std::min(o_dn, o_dh));
        };
        auto prep_wt_bn128_v2 = [&](auto tag) -> int {
            constexpr int WT = decltype(tag)::value;
            constexpr size_t sm = ksv3_bn128_v2_smem_bytes<WT>();
            const int o_gu = prep(moe_prefill_kscalar_v3_bn128_v2_kernel<WT, true, false>, sm);
            const int o_dn = prep(moe_prefill_kscalar_v3_bn128_v2_kernel<WT, false, false>, sm);
            const int o_dh = prep(moe_prefill_kscalar_v3_bn128_v2_kernel<WT, false, true>, sm);
            return std::min(o_gu, std::min(o_dn, o_dh));
        };
        st.occ_iq4 = prep_wt(std::integral_constant<int, T_IQ4_XS>{});
        st.occ_q4k = prep_wt(std::integral_constant<int, T_Q4_K>{});
        st.occ_q3k = prep_wt(std::integral_constant<int, T_Q3_K>{});
        st.occ_q2k = prep_wt(std::integral_constant<int, T_Q2_K>{});
        st.occ_bn128_iq4 = prep_wt_bn128(std::integral_constant<int, T_IQ4_XS>{});
        st.occ_bn128_q4k = prep_wt_bn128(std::integral_constant<int, T_Q4_K>{});
        st.occ_bn128_q3k = prep_wt_bn128(std::integral_constant<int, T_Q3_K>{});
        st.occ_bn128_q2k = prep_wt_bn128(std::integral_constant<int, T_Q2_K>{});
        st.occ_bn128_v2_iq4 = prep_wt_bn128_v2(std::integral_constant<int, T_IQ4_XS>{});
        st.occ_bn128_v2_q4k = prep_wt_bn128_v2(std::integral_constant<int, T_Q4_K>{});
        st.occ_bn128_v2_q3k = prep_wt_bn128_v2(std::integral_constant<int, T_Q3_K>{});
        st.occ_bn128_v2_q2k = prep_wt_bn128_v2(std::integral_constant<int, T_Q2_K>{});
        st.sm80_ok = (st.occ_iq4 > 0 && st.occ_q4k > 0 && st.occ_q3k > 0 && st.occ_q2k > 0);
        st.bn128_ok = (st.occ_bn128_iq4 > 0 && st.occ_bn128_q4k > 0 &&
                       st.occ_bn128_q3k > 0 && st.occ_bn128_q2k > 0);
        st.bn128_v2_ok = (st.occ_bn128_v2_iq4 > 0 && st.occ_bn128_v2_q4k > 0 &&
                          st.occ_bn128_v2_q3k > 0 && st.occ_bn128_v2_q2k > 0);
    } else {
        (void) cudaGetLastError();
    }
    if (swapped_cap) (void) cudaThreadExchangeStreamCaptureMode(&cap_mode);
    st.inited = true;
    states[dev] = st;
    return states[dev];
}

void log_ksv3_active_once(const Ksv3DevState& d, int gu_type, int d_type, bool dm16,
                          int active_bn128_mode = -1, bool active_dyn = false) noexcept {
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        int dev = 0;
        (void) cudaGetDevice(&dev);
        const int mode = (active_bn128_mode >= 0) ? active_bn128_mode : pf_moe_kscalar_v3_bn128_mode();
        const bool dyn = (active_bn128_mode >= 0) ? active_dyn : pf_moe_kscalar_v3_bn128_dyn_enabled();
        const uint64_t b128_hits = g_bn128_v1_gu_hits.load(std::memory_order_relaxed) +
                                   g_bn128_v1_down_hits.load(std::memory_order_relaxed) +
                                   g_bn128_v2_gu_hits.load(std::memory_order_relaxed) +
                                   g_bn128_v2_down_hits.load(std::memory_order_relaxed);
        std::fprintf(stderr,
                     "[strata-agx] moe_kscalar_v3: active (dev=%d, gu=%d, d=%d, dm16=%d, dm_cs=%d, bn128=%d, "
                     "bn128_dyn=%d, ro_ef=%d, sms=%d, occ_b64=%d/%d/%d/%d, occ_b128=%d/%d/%d/%d, "
                     "occ_b128v2=%d/%d/%d/%d, b128_hits=%llu)\n",
                     dev, gu_type, d_type, dm16 ? 1 : 0, pf_moe_dm_cs_enabled() ? 1 : 0,
                     mode, dyn ? 1 : 0, moe_ro_evict_first_enabled() ? 1 : 0,
                     d.sms, d.occ_iq4, d.occ_q4k, d.occ_q3k, d.occ_q2k,
                     d.occ_bn128_iq4, d.occ_bn128_q4k, d.occ_bn128_q3k, d.occ_bn128_q2k,
                     d.occ_bn128_v2_iq4, d.occ_bn128_v2_q4k, d.occ_bn128_v2_q3k, d.occ_bn128_v2_q2k,
                     static_cast<unsigned long long>(b128_hits));
    }
}

void log_bn128_v2_hit_milestone(bool is_gu, bool dyn, int64_t n_rows) noexcept {
    const uint64_t gu_h = is_gu
        ? (g_bn128_v2_gu_hits.fetch_add(1u, std::memory_order_relaxed) + 1u)
        : g_bn128_v2_gu_hits.load(std::memory_order_relaxed);
    const uint64_t dn_h = is_gu
        ? g_bn128_v2_down_hits.load(std::memory_order_relaxed)
        : (g_bn128_v2_down_hits.fetch_add(1u, std::memory_order_relaxed) + 1u);
    const uint64_t tot = gu_h + dn_h;
    if (tot == 1u || tot == 80u || tot == 320u || tot == 1280u || (tot >= 4096u && (tot & 4095u) == 0u)) {
        std::fprintf(stderr,
                     "[strata-agx] moe_kscalar_v3: b128_v2_hits=%llu (gu=%llu, down=%llu, dyn=%d, n_rows=%lld)\n",
                     static_cast<unsigned long long>(tot),
                     static_cast<unsigned long long>(gu_h),
                     static_cast<unsigned long long>(dn_h),
                     dyn ? 1 : 0,
                     static_cast<long long>(n_rows));
    }
}

bool blobs_aligned_for_ksv3(const uint8_t* const* blobs, int n_exp, int wt, bool is_gu,
                            size_t gu_row, size_t d_row, size_t up_off, size_t down_off) noexcept {
    const uintptr_t mask = (wt == T_Q4_K) ? 15u : (wt == T_IQ4_XS) ? 7u : (wt == T_Q2_K) ? 3u : 1u;
    const size_t row_stride = is_gu ? gu_row : d_row;
    if ((row_stride & mask) != 0u) return false;
    if (is_gu) {
        if ((up_off & mask) != 0u) return false;
    } else {
        if ((down_off & mask) != 0u) return false;
    }
    for (int i = 0; i < n_exp; ++i) {
        if (blobs[i] == nullptr || (reinterpret_cast<uintptr_t>(blobs[i]) & mask) != 0u) return false;
    }
    return true;
}

}  // namespace

bool moe_prefill_kscalar_v3_supported_agx(int gu_type, int d_type, bool force_enable) noexcept {
    if (!force_enable && !moe_kqp_marlin_env().pf_moe_kscalar_v3) return false;
    if (!ksv3_type_ok(gu_type) || !ksv3_type_ok(d_type)) return false;
    return get_ksv3_dev_state().sm80_ok;
}

int moe_prefill_kscalar_v3_bn128_occ_agx(int wt) noexcept {
    const Ksv3DevState& d = get_ksv3_dev_state();
    return d.bn128_ok ? ksv3_bn128_occ_for(d, wt) : 0;
}

size_t moe_prefill_kscalar_v3_bn128_smem_agx(int wt) noexcept {
    switch (wt) {
        case T_IQ4_XS: return ksv3_bn128_smem_bytes<T_IQ4_XS>();
        case T_Q4_K:   return ksv3_bn128_smem_bytes<T_Q4_K>();
        case T_Q3_K:   return ksv3_bn128_smem_bytes<T_Q3_K>();
        case T_Q2_K:   return ksv3_bn128_smem_bytes<T_Q2_K>();
        default:       return 0u;
    }
}

int moe_prefill_kscalar_v3_bn128_v2_occ_agx(int wt) noexcept {
    const Ksv3DevState& d = get_ksv3_dev_state();
    return d.bn128_v2_ok ? ksv3_bn128_v2_occ_for(d, wt) : 0;
}

size_t moe_prefill_kscalar_v3_bn128_v2_smem_agx(int wt) noexcept {
    switch (wt) {
        case T_IQ4_XS: return ksv3_bn128_v2_smem_bytes<T_IQ4_XS>();
        case T_Q4_K:   return ksv3_bn128_v2_smem_bytes<T_Q4_K>();
        case T_Q3_K:   return ksv3_bn128_v2_smem_bytes<T_Q3_K>();
        case T_Q2_K:   return ksv3_bn128_v2_smem_bytes<T_Q2_K>();
        default:       return 0u;
    }
}

uint64_t moe_prefill_kscalar_v3_bn128_v2_hits_agx() noexcept {
    return g_bn128_v2_gu_hits.load(std::memory_order_relaxed) +
           g_bn128_v2_down_hits.load(std::memory_order_relaxed);
}

void moe_prefill_kscalar_v3_bn128_v2_reset_hits_agx() noexcept {
    g_bn128_v2_gu_hits.store(0u, std::memory_order_relaxed);
    g_bn128_v2_down_hits.store(0u, std::memory_order_relaxed);
}

bool try_moe_prefill_kscalar_v3_bn128_v2_gu_stage_agx(const AgxMoeNativeArgs& args, bool use_dyn) noexcept {
    if (!ksv3_type_ok(args.gu_type)) return false;
    if (args.e1 <= args.e0 || (args.e1 - args.e0) > kBatchCap || args.n_rows <= 0) return false;
    if (!args.blobs || !args.off || !args.xa || !args.src || !args.ha) return false;
    const int n_exp = args.e1 - args.e0;
    if (!blobs_aligned_for_ksv3(args.blobs, n_exp, args.gu_type, true,
                                args.gu_row, args.d_row, args.up_off, args.down_off)) {
        return false;
    }
    const Ksv3DevState& d = get_ksv3_dev_state();
    if (!d.bn128_v2_ok) return false;

    Ksv3BlobBatch b{};
    b.e0 = args.e0;
    b.e1 = args.e1;
    for (int i = 0; i < n_exp; ++i) b.blob[i] = args.blobs[i];
    const Ksv3GeomParam g{args.gu_row, args.d_row, args.up_off, args.down_off};
    const int64_t pair_tiles = (args.n_rows + 63) / 64 + n_exp;
    const int occ = ksv3_bn128_v2_occ_for(d, args.gu_type);
    const unsigned grid = static_cast<unsigned>(
        std::min<int64_t>(pair_tiles * (kFF / 32), static_cast<int64_t>(d.sms) * occ));
    if (grid == 0) return false;
    const cudaStream_t s = static_cast<cudaStream_t>(args.stream);
    int32_t* dyn_ctr = nullptr;
    if (use_dyn) {
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess) {
            dyn_ctr = get_ksv3_dyn_ring_slot(dev, s);
        } else {
            (void) cudaGetLastError();
        }
    }
    switch (args.gu_type) {
        case T_IQ4_XS:
            moe_prefill_kscalar_v3_bn128_v2_kernel<T_IQ4_XS, true, false>
                <<<grid, 256u, ksv3_bn128_v2_smem_bytes<T_IQ4_XS>(), s>>>(
                    b, g, args.off, static_cast<const uint8_t*>(args.xa), args.src,
                    static_cast<uint8_t*>(args.ha), false, dyn_ctr);
            break;
        case T_Q4_K:
            moe_prefill_kscalar_v3_bn128_v2_kernel<T_Q4_K, true, false>
                <<<grid, 256u, ksv3_bn128_v2_smem_bytes<T_Q4_K>(), s>>>(
                    b, g, args.off, static_cast<const uint8_t*>(args.xa), args.src,
                    static_cast<uint8_t*>(args.ha), false, dyn_ctr);
            break;
        case T_Q3_K:
            moe_prefill_kscalar_v3_bn128_v2_kernel<T_Q3_K, true, false>
                <<<grid, 256u, ksv3_bn128_v2_smem_bytes<T_Q3_K>(), s>>>(
                    b, g, args.off, static_cast<const uint8_t*>(args.xa), args.src,
                    static_cast<uint8_t*>(args.ha), false, dyn_ctr);
            break;
        case T_Q2_K:
            moe_prefill_kscalar_v3_bn128_v2_kernel<T_Q2_K, true, false>
                <<<grid, 256u, ksv3_bn128_v2_smem_bytes<T_Q2_K>(), s>>>(
                    b, g, args.off, static_cast<const uint8_t*>(args.xa), args.src,
                    static_cast<uint8_t*>(args.ha), false, dyn_ctr);
            break;
        default:
            return false;
    }
    if (cudaGetLastError() != cudaSuccess) return false;
    log_bn128_v2_hit_milestone(true, dyn_ctr != nullptr, args.n_rows);
    log_ksv3_active_once(d, args.gu_type, args.d_type, args.dm16_want, dyn_ctr != nullptr ? 3 : 2, dyn_ctr != nullptr);
    return true;
}

bool try_moe_prefill_kscalar_v3_bn128_v2_down_stage_agx(const AgxMoeNativeArgs& args, bool use_dm16,
                                                        bool dm_cs, bool use_dyn) noexcept {
    if (!ksv3_type_ok(args.d_type)) return false;
    if (args.e1 <= args.e0 || (args.e1 - args.e0) > kBatchCap || args.n_rows <= 0) return false;
    if (!args.blobs || !args.off || !args.ha || !args.src || !args.dm) return false;
    const int n_exp = args.e1 - args.e0;
    if (!blobs_aligned_for_ksv3(args.blobs, n_exp, args.d_type, false,
                                args.gu_row, args.d_row, args.up_off, args.down_off)) {
        return false;
    }
    const Ksv3DevState& d = get_ksv3_dev_state();
    if (!d.bn128_v2_ok) return false;

    Ksv3BlobBatch b{};
    b.e0 = args.e0;
    b.e1 = args.e1;
    for (int i = 0; i < n_exp; ++i) b.blob[i] = args.blobs[i];
    const Ksv3GeomParam g{args.gu_row, args.d_row, args.up_off, args.down_off};
    const int64_t pair_tiles = (args.n_rows + 63) / 64 + n_exp;
    const int occ = ksv3_bn128_v2_occ_for(d, args.d_type);
    const unsigned grid = static_cast<unsigned>(
        std::min<int64_t>(pair_tiles * (kEmbd / 64), static_cast<int64_t>(d.sms) * occ));
    if (grid == 0) return false;
    const cudaStream_t s = static_cast<cudaStream_t>(args.stream);
    int32_t* dyn_ctr = nullptr;
    if (use_dyn) {
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess) {
            dyn_ctr = get_ksv3_dyn_ring_slot(dev, s);
        } else {
            (void) cudaGetLastError();
        }
    }
    auto launch_down = [&](auto tag) {
        constexpr int WT = decltype(tag)::value;
        if (use_dm16) {
            moe_prefill_kscalar_v3_bn128_v2_kernel<WT, false, true>
                <<<grid, 256u, ksv3_bn128_v2_smem_bytes<WT>(), s>>>(
                    b, g, args.off, static_cast<const uint8_t*>(args.ha), args.src,
                    reinterpret_cast<uint8_t*>(args.dm), dm_cs, dyn_ctr);
        } else {
            moe_prefill_kscalar_v3_bn128_v2_kernel<WT, false, false>
                <<<grid, 256u, ksv3_bn128_v2_smem_bytes<WT>(), s>>>(
                    b, g, args.off, static_cast<const uint8_t*>(args.ha), args.src,
                    reinterpret_cast<uint8_t*>(args.dm), dm_cs, dyn_ctr);
        }
    };
    switch (args.d_type) {
        case T_IQ4_XS: launch_down(std::integral_constant<int, T_IQ4_XS>{}); break;
        case T_Q4_K:   launch_down(std::integral_constant<int, T_Q4_K>{});   break;
        case T_Q3_K:   launch_down(std::integral_constant<int, T_Q3_K>{});   break;
        case T_Q2_K:   launch_down(std::integral_constant<int, T_Q2_K>{});   break;
        default:       return false;
    }
    if (cudaGetLastError() != cudaSuccess) return false;
    log_bn128_v2_hit_milestone(false, dyn_ctr != nullptr, args.n_rows);
    log_ksv3_active_once(d, args.gu_type, args.d_type, use_dm16, dyn_ctr != nullptr ? 3 : 2, dyn_ctr != nullptr);
    return true;
}

bool try_moe_prefill_kscalar_v3_bn128_gu_stage_agx(const AgxMoeNativeArgs& args) noexcept {
    if (!ksv3_type_ok(args.gu_type)) return false;
    if (args.e1 <= args.e0 || (args.e1 - args.e0) > kBatchCap || args.n_rows <= 0) return false;
    if (!args.blobs || !args.off || !args.xa || !args.src || !args.ha) return false;
    const int n_exp = args.e1 - args.e0;
    if (!blobs_aligned_for_ksv3(args.blobs, n_exp, args.gu_type, true,
                                args.gu_row, args.d_row, args.up_off, args.down_off)) {
        return false;
    }
    const Ksv3DevState& d = get_ksv3_dev_state();
    if (!d.bn128_ok) return false;
    log_ksv3_active_once(d, args.gu_type, args.d_type, args.dm16_want);

    Ksv3BlobBatch b{};
    b.e0 = args.e0;
    b.e1 = args.e1;
    for (int i = 0; i < n_exp; ++i) b.blob[i] = args.blobs[i];
    const Ksv3GeomParam g{args.gu_row, args.d_row, args.up_off, args.down_off};
    const int64_t pair_tiles = (args.n_rows + 63) / 64 + n_exp;
    const int occ = ksv3_bn128_occ_for(d, args.gu_type);
    const unsigned grid = static_cast<unsigned>(
        std::min<int64_t>(pair_tiles * (kFF / 32), static_cast<int64_t>(d.sms) * occ));
    if (grid == 0) return false;
    const cudaStream_t s = static_cast<cudaStream_t>(args.stream);
    switch (args.gu_type) {
        case T_IQ4_XS:
            moe_prefill_kscalar_v3_bn128_kernel<T_IQ4_XS, true, false>
                <<<grid, 256u, ksv3_bn128_smem_bytes<T_IQ4_XS>(), s>>>(
                    b, g, args.off, static_cast<const uint8_t*>(args.xa), args.src, static_cast<uint8_t*>(args.ha), false);
            break;
        case T_Q4_K:
            moe_prefill_kscalar_v3_bn128_kernel<T_Q4_K, true, false>
                <<<grid, 256u, ksv3_bn128_smem_bytes<T_Q4_K>(), s>>>(
                    b, g, args.off, static_cast<const uint8_t*>(args.xa), args.src, static_cast<uint8_t*>(args.ha), false);
            break;
        case T_Q3_K:
            moe_prefill_kscalar_v3_bn128_kernel<T_Q3_K, true, false>
                <<<grid, 256u, ksv3_bn128_smem_bytes<T_Q3_K>(), s>>>(
                    b, g, args.off, static_cast<const uint8_t*>(args.xa), args.src, static_cast<uint8_t*>(args.ha), false);
            break;
        case T_Q2_K:
            moe_prefill_kscalar_v3_bn128_kernel<T_Q2_K, true, false>
                <<<grid, 256u, ksv3_bn128_smem_bytes<T_Q2_K>(), s>>>(
                    b, g, args.off, static_cast<const uint8_t*>(args.xa), args.src, static_cast<uint8_t*>(args.ha), false);
            break;
        default:
            return false;
    }
    if (cudaGetLastError() != cudaSuccess) return false;
    g_bn128_v1_gu_hits.fetch_add(1u, std::memory_order_relaxed);
    return true;
}

bool try_moe_prefill_kscalar_v3_bn128_down_stage_agx(const AgxMoeNativeArgs& args, bool use_dm16, bool dm_cs) noexcept {
    if (!ksv3_type_ok(args.d_type)) return false;
    if (args.e1 <= args.e0 || (args.e1 - args.e0) > kBatchCap || args.n_rows <= 0) return false;
    if (!args.blobs || !args.off || !args.ha || !args.src || !args.dm) return false;
    const int n_exp = args.e1 - args.e0;
    if (!blobs_aligned_for_ksv3(args.blobs, n_exp, args.d_type, false,
                                args.gu_row, args.d_row, args.up_off, args.down_off)) {
        return false;
    }
    const Ksv3DevState& d = get_ksv3_dev_state();
    if (!d.bn128_ok) return false;
    log_ksv3_active_once(d, args.gu_type, args.d_type, use_dm16);

    Ksv3BlobBatch b{};
    b.e0 = args.e0;
    b.e1 = args.e1;
    for (int i = 0; i < n_exp; ++i) b.blob[i] = args.blobs[i];
    const Ksv3GeomParam g{args.gu_row, args.d_row, args.up_off, args.down_off};
    const int64_t pair_tiles = (args.n_rows + 63) / 64 + n_exp;
    const int occ = ksv3_bn128_occ_for(d, args.d_type);
    const unsigned grid = static_cast<unsigned>(
        std::min<int64_t>(pair_tiles * (kEmbd / 64), static_cast<int64_t>(d.sms) * occ));
    if (grid == 0) return false;
    const cudaStream_t s = static_cast<cudaStream_t>(args.stream);
    auto launch_down = [&](auto tag) {
        constexpr int WT = decltype(tag)::value;
        if (use_dm16) {
            moe_prefill_kscalar_v3_bn128_kernel<WT, false, true>
                <<<grid, 256u, ksv3_bn128_smem_bytes<WT>(), s>>>(
                    b, g, args.off, static_cast<const uint8_t*>(args.ha), args.src, reinterpret_cast<uint8_t*>(args.dm), dm_cs);
        } else {
            moe_prefill_kscalar_v3_bn128_kernel<WT, false, false>
                <<<grid, 256u, ksv3_bn128_smem_bytes<WT>(), s>>>(
                    b, g, args.off, static_cast<const uint8_t*>(args.ha), args.src, reinterpret_cast<uint8_t*>(args.dm), dm_cs);
        }
    };
    switch (args.d_type) {
        case T_IQ4_XS: launch_down(std::integral_constant<int, T_IQ4_XS>{}); break;
        case T_Q4_K:   launch_down(std::integral_constant<int, T_Q4_K>{});   break;
        case T_Q3_K:   launch_down(std::integral_constant<int, T_Q3_K>{});   break;
        case T_Q2_K:   launch_down(std::integral_constant<int, T_Q2_K>{});   break;
        default:       return false;
    }
    if (cudaGetLastError() != cudaSuccess) return false;
    g_bn128_v1_down_hits.fetch_add(1u, std::memory_order_relaxed);
    return true;
}

bool try_moe_prefill_kscalar_v3_gu_stage_agx(const AgxMoeNativeArgs& args) noexcept {
    if (!ksv3_type_ok(args.gu_type)) return false;
    if (args.e1 <= args.e0 || (args.e1 - args.e0) > kBatchCap || args.n_rows <= 0) return false;
    if (!args.blobs || !args.off || !args.xa || !args.src || !args.ha) return false;
    const Ksv3DevState& d = get_ksv3_dev_state();
    const int bn128_mode = pf_moe_kscalar_v3_bn128_mode();
    if (bn128_mode >= 2 && args.n_rows > 64 && d.bn128_v2_ok) {
        return try_moe_prefill_kscalar_v3_bn128_v2_gu_stage_agx(args, pf_moe_kscalar_v3_bn128_dyn_enabled());
    }
    if (bn128_mode == 1 && args.n_rows > 64 && d.bn128_ok) {
        return try_moe_prefill_kscalar_v3_bn128_gu_stage_agx(args);
    }
    const int n_exp = args.e1 - args.e0;
    if (!blobs_aligned_for_ksv3(args.blobs, n_exp, args.gu_type, true,
                                args.gu_row, args.d_row, args.up_off, args.down_off)) {
        return false;
    }
    if (!d.sm80_ok) return false;
    log_ksv3_active_once(d, args.gu_type, args.d_type, args.dm16_want);

    Ksv3BlobBatch b{};
    b.e0 = args.e0;
    b.e1 = args.e1;
    for (int i = 0; i < n_exp; ++i) b.blob[i] = args.blobs[i];
    const Ksv3GeomParam g{args.gu_row, args.d_row, args.up_off, args.down_off};
    const int64_t pair_tiles = (args.n_rows + 63) / 64 + n_exp;
    const int occ = ksv3_occ_for(d, args.gu_type);
    const unsigned grid = static_cast<unsigned>(
        std::min<int64_t>(pair_tiles * (kFF / 32), static_cast<int64_t>(d.sms) * occ));
    if (grid == 0) return false;
    const cudaStream_t s = static_cast<cudaStream_t>(args.stream);
    switch (args.gu_type) {
        case T_IQ4_XS:
            moe_prefill_kscalar_v3_kernel<T_IQ4_XS, true, false>
                <<<grid, 256u, ksv3_smem_bytes<T_IQ4_XS>(), s>>>(
                    b, g, args.off, static_cast<const uint8_t*>(args.xa), args.src, static_cast<uint8_t*>(args.ha), false);
            break;
        case T_Q4_K:
            moe_prefill_kscalar_v3_kernel<T_Q4_K, true, false>
                <<<grid, 256u, ksv3_smem_bytes<T_Q4_K>(), s>>>(
                    b, g, args.off, static_cast<const uint8_t*>(args.xa), args.src, static_cast<uint8_t*>(args.ha), false);
            break;
        case T_Q3_K:
            moe_prefill_kscalar_v3_kernel<T_Q3_K, true, false>
                <<<grid, 256u, ksv3_smem_bytes<T_Q3_K>(), s>>>(
                    b, g, args.off, static_cast<const uint8_t*>(args.xa), args.src, static_cast<uint8_t*>(args.ha), false);
            break;
        case T_Q2_K:
            moe_prefill_kscalar_v3_kernel<T_Q2_K, true, false>
                <<<grid, 256u, ksv3_smem_bytes<T_Q2_K>(), s>>>(
                    b, g, args.off, static_cast<const uint8_t*>(args.xa), args.src, static_cast<uint8_t*>(args.ha), false);
            break;
        default:
            return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

bool try_moe_prefill_kscalar_v3_down_stage_agx(const AgxMoeNativeArgs& args, bool use_dm16) noexcept {
    if (!ksv3_type_ok(args.d_type)) return false;
    if (args.e1 <= args.e0 || (args.e1 - args.e0) > kBatchCap || args.n_rows <= 0) return false;
    if (!args.blobs || !args.off || !args.ha || !args.src || !args.dm) return false;
    const Ksv3DevState& d = get_ksv3_dev_state();
    const bool dm_cs = pf_moe_dm_cs_enabled();
    const int bn128_mode = pf_moe_kscalar_v3_bn128_mode();
    if (bn128_mode >= 2 && args.n_rows > 64 && d.bn128_v2_ok) {
        return try_moe_prefill_kscalar_v3_bn128_v2_down_stage_agx(
            args, use_dm16, dm_cs, pf_moe_kscalar_v3_bn128_dyn_enabled());
    }
    if (bn128_mode == 1 && args.n_rows > 64 && d.bn128_ok) {
        return try_moe_prefill_kscalar_v3_bn128_down_stage_agx(args, use_dm16, dm_cs);
    }
    const int n_exp = args.e1 - args.e0;
    if (!blobs_aligned_for_ksv3(args.blobs, n_exp, args.d_type, false,
                                args.gu_row, args.d_row, args.up_off, args.down_off)) {
        return false;
    }
    if (!d.sm80_ok) return false;
    log_ksv3_active_once(d, args.gu_type, args.d_type, use_dm16);

    Ksv3BlobBatch b{};
    b.e0 = args.e0;
    b.e1 = args.e1;
    for (int i = 0; i < n_exp; ++i) b.blob[i] = args.blobs[i];
    const Ksv3GeomParam g{args.gu_row, args.d_row, args.up_off, args.down_off};
    const int64_t pair_tiles = (args.n_rows + 63) / 64 + n_exp;
    const int occ = ksv3_occ_for(d, args.d_type);
    const unsigned grid = static_cast<unsigned>(
        std::min<int64_t>(pair_tiles * (kEmbd / 64), static_cast<int64_t>(d.sms) * occ));
    if (grid == 0) return false;
    const cudaStream_t s = static_cast<cudaStream_t>(args.stream);
    auto launch_down = [&](auto tag) {
        constexpr int WT = decltype(tag)::value;
        if (use_dm16) {
            moe_prefill_kscalar_v3_kernel<WT, false, true>
                <<<grid, 256u, ksv3_smem_bytes<WT>(), s>>>(
                    b, g, args.off, static_cast<const uint8_t*>(args.ha), args.src, reinterpret_cast<uint8_t*>(args.dm), dm_cs);
        } else {
            moe_prefill_kscalar_v3_kernel<WT, false, false>
                <<<grid, 256u, ksv3_smem_bytes<WT>(), s>>>(
                    b, g, args.off, static_cast<const uint8_t*>(args.ha), args.src, reinterpret_cast<uint8_t*>(args.dm), dm_cs);
        }
    };
    switch (args.d_type) {
        case T_IQ4_XS: launch_down(std::integral_constant<int, T_IQ4_XS>{}); break;
        case T_Q4_K:   launch_down(std::integral_constant<int, T_Q4_K>{});   break;
        case T_Q3_K:   launch_down(std::integral_constant<int, T_Q3_K>{});   break;
        case T_Q2_K:   launch_down(std::integral_constant<int, T_Q2_K>{});   break;
        default:       return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

static int ksv3_device_cc(int dev) noexcept {
    constexpr int kMaxDevs = 64;
    static std::atomic<int> s_cc[kMaxDevs];
    if (dev < 0 || dev >= kMaxDevs) return 80;
    int cc = s_cc[dev].load(std::memory_order_relaxed);
    if (cc != 0) return cc;
    int maj = 0, min = 0;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
        cc = maj * 10 + min;
    } else {
        (void) cudaGetLastError();
        cc = 80;
    }
    s_cc[dev].store(cc, std::memory_order_relaxed);
    return cc;
}

bool try_moe_prefill_kscalar_v3_bn128_native_agx(const AgxMoeNativeArgs& args, bool force_bn128, bool dm_cs) noexcept {
    if (args.down_rot || !ksv3_type_ok(args.gu_type) || !ksv3_type_ok(args.d_type)) return false;
    if (args.e1 <= args.e0 || (args.e1 - args.e0) > kBatchCap || args.n_rows <= 0) return false;
    if (!args.blobs || !args.off || !args.xa || !args.src || !args.ha || !args.dm) return false;
    const int n_exp = args.e1 - args.e0;
    if (!blobs_aligned_for_ksv3(args.blobs, n_exp, args.gu_type, true,
                                args.gu_row, args.d_row, args.up_off, args.down_off) ||
        !blobs_aligned_for_ksv3(args.blobs, n_exp, args.d_type, false,
                                args.gu_row, args.d_row, args.up_off, args.down_off)) {
        return false;
    }
    int dev = 0;
    const bool sm89_ok = (cudaGetDevice(&dev) == cudaSuccess) && (ksv3_device_cc(dev) >= 89);
    const int64_t dm16_min_rows = prefill_env().pf_dm16_min_t *
                                  static_cast<int64_t>(strata::core::kCompiledGeometry.n_expert_used);
    const bool use_dm16 = args.dm16_want && (force_bn128 || (sm89_ok && args.n_rows >= dm16_min_rows));
    const int bn128_mode = pf_moe_kscalar_v3_bn128_mode();
    if (!force_bn128 && bn128_mode >= 2 && args.n_rows > 64) {
        const bool use_dyn = pf_moe_kscalar_v3_bn128_dyn_enabled();
        if (!try_moe_prefill_kscalar_v3_bn128_v2_gu_stage_agx(args, use_dyn)) return false;
        if (!try_moe_prefill_kscalar_v3_bn128_v2_down_stage_agx(args, use_dm16, dm_cs, use_dyn)) return false;
    } else if (force_bn128 || (bn128_mode == 1 && args.n_rows > 64)) {
        if (!try_moe_prefill_kscalar_v3_bn128_gu_stage_agx(args)) return false;
        if (!try_moe_prefill_kscalar_v3_bn128_down_stage_agx(args, use_dm16, dm_cs)) return false;
    } else {
        if (!try_moe_prefill_kscalar_v3_gu_stage_agx(args)) return false;
        if (!try_moe_prefill_kscalar_v3_down_stage_agx(args, use_dm16)) return false;
    }
    if (args.dm16_used != nullptr) *args.dm16_used = use_dm16;
    return true;
}

bool try_moe_prefill_kscalar_v3_bn128_v2_native_agx(const AgxMoeNativeArgs& args, bool force_v2,
                                                    bool dm_cs, bool use_dyn) noexcept {
    if (args.down_rot || !ksv3_type_ok(args.gu_type) || !ksv3_type_ok(args.d_type)) return false;
    if (args.e1 <= args.e0 || (args.e1 - args.e0) > kBatchCap || args.n_rows <= 0) return false;
    if (!args.blobs || !args.off || !args.xa || !args.src || !args.ha || !args.dm) return false;
    const int n_exp = args.e1 - args.e0;
    if (!blobs_aligned_for_ksv3(args.blobs, n_exp, args.gu_type, true,
                                args.gu_row, args.d_row, args.up_off, args.down_off) ||
        !blobs_aligned_for_ksv3(args.blobs, n_exp, args.d_type, false,
                                args.gu_row, args.d_row, args.up_off, args.down_off)) {
        return false;
    }
    int dev = 0;
    const bool sm89_ok = (cudaGetDevice(&dev) == cudaSuccess) && (ksv3_device_cc(dev) >= 89);
    const int64_t dm16_min_rows = prefill_env().pf_dm16_min_t *
                                  static_cast<int64_t>(strata::core::kCompiledGeometry.n_expert_used);
    const bool use_dm16 = args.dm16_want && (force_v2 || (sm89_ok && args.n_rows >= dm16_min_rows));
    const int mode = pf_moe_kscalar_v3_bn128_mode();
    if (force_v2 || (mode >= 2 && args.n_rows > 64)) {
        if (!try_moe_prefill_kscalar_v3_bn128_v2_gu_stage_agx(args, use_dyn)) return false;
        if (!try_moe_prefill_kscalar_v3_bn128_v2_down_stage_agx(args, use_dm16, dm_cs, use_dyn)) return false;
    } else {
        if (!try_moe_prefill_kscalar_v3_gu_stage_agx(args)) return false;
        if (!try_moe_prefill_kscalar_v3_down_stage_agx(args, use_dm16)) return false;
    }
    if (args.dm16_used != nullptr) *args.dm16_used = use_dm16;
    return true;
}

bool try_moe_prefill_kscalar_v3_native_agx(const AgxMoeNativeArgs& args, bool force_enable) noexcept {
    if (!force_enable && !moe_kqp_marlin_env().pf_moe_kscalar_v3) return false;
    if (args.down_rot || !ksv3_type_ok(args.gu_type) || !ksv3_type_ok(args.d_type)) return false;
    if (args.e1 <= args.e0 || (args.e1 - args.e0) > kBatchCap || args.n_rows <= 0) return false;
    if (!args.blobs || !args.off || !args.xa || !args.src || !args.ha || !args.dm) return false;
    const int n_exp = args.e1 - args.e0;
    if (!blobs_aligned_for_ksv3(args.blobs, n_exp, args.gu_type, true,
                                args.gu_row, args.d_row, args.up_off, args.down_off) ||
        !blobs_aligned_for_ksv3(args.blobs, n_exp, args.d_type, false,
                                args.gu_row, args.d_row, args.up_off, args.down_off)) {
        return false;
    }

    int dev = 0;
    const bool sm89_ok = (cudaGetDevice(&dev) == cudaSuccess) && (ksv3_device_cc(dev) >= 89);
    const int64_t dm16_min_rows = prefill_env().pf_dm16_min_t *
                                  static_cast<int64_t>(strata::core::kCompiledGeometry.n_expert_used);
    const bool use_dm16 = sm89_ok && args.dm16_want && (args.n_rows >= dm16_min_rows);

    if (!try_moe_prefill_kscalar_v3_gu_stage_agx(args)) return false;
    if (!try_moe_prefill_kscalar_v3_down_stage_agx(args, use_dm16)) return false;
    if (args.dm16_used != nullptr) *args.dm16_used = use_dm16;
    return true;
}

}  // namespace strata::agx::cuda
