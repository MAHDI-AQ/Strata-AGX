// src/agx/cuda/moe_prefill_iq_i8_2cta_agx.cu - Signed-IQ 2-CTA/SM INT8 Tensor Core MoE Prefill Sidecar
// for NVIDIA sm_86 (Ampere) and sm_89 (Ada).
//
// Dedicated self-contained -rdc=false CUDA translation unit covering all 6 signed-IQ block formats:
//   - Per-32 full-rate IMMA.16832 + 3-stage circular cp.async ring (AST=3, cp_wait<1>):
//       IQ3_S (21), IQ3_XXS (18), IQ2_XXS (16)
//   - Per-16 exact IMMA.16816 + 2-stage cp.async ring (AST=2, cp_wait<0>):
//       IQ2_XS (17), IQ2_S (22), IQ1_M (29)
//
// Key Silicon & Precision Properties (sm_86 & sm_89, 0 STACK/LOCAL spills, <= 48 KiB SMEM):
//   - Canonical 80 B/64-elem Q8_1 activations (64x int8 + float4{d0, d1, s0, s1}): zero extra
//     requantization launch, zero extra scratch, exact per-32 activation precision, and 100%
//     interchangeable stage composition with K-scalar / IQ4_XS layers (40/40 layers + MTP).
//   - PRMT-compressed SMEM codebooks (512..4,096 B) unpacked in 1 single-cycle __byte_perm()
//     per 4 weights (including SMEM-resident 2-bit packed iq1s_grid_gpu for IQ1_M!).
//   - Branchless carry-free signed8_nz negation (zero emulated __vcmpne4 sequences) since every
//     entry in all 5 IQ2/IQ3 codebooks is strictly non-zero (1..62).
//   - Decoupled register-pipelined weight prefetch with PTX L2::evict_first cache hints so
//     streaming expert weights never evict hot activations from L2.
//   - Linearized activation row cache (zero src[] global LDGs inside the K-loop) + hoisted SMEM
//     float2 activation scales.
//   - Full support for both gate+up and down projections across all 6 formats, DM16 FP16 down
//     output (precision-gated via STRATA_PF_DM16_MIN_T), and FWHT-128 Hadamard down_rot.
//   - Strictly opt-in via STRATA_PF_MOE_IQ_I8_2CTA=1 (default 0).

#include "strata/agx/cuda/moe_prefill_types.hpp"
#include "strata/agx/env_prefill.hpp"
#include "strata/core/geometry.hpp"
#include "strata/quant/types.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <type_traits>

namespace strata::agx::cuda {
namespace {

constexpr int kEmbd = static_cast<int>(strata::core::kCompiledGeometry.n_embd);
constexpr int kFF = static_cast<int>(strata::core::kCompiledGeometry.n_ff);
constexpr int kGuRowsN = 2 * kFF;
constexpr int kGuRowsK = kEmbd;
constexpr int kDRowsN = kEmbd;
constexpr int kDRowsK = kFF;
constexpr int kBatchCap = 512;
constexpr int kActBlockBytes = 80;
constexpr int kMagicI = 0x4B400000;
constexpr float kMagicF = 12582912.0f;
constexpr size_t kDownEpBytes = 8u * 36u * sizeof(float);  // 1,152 B/warp (8 warps = 9,216 B)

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

static_assert(sizeof(block_iq3_s) == 110 && sizeof(block_iq3_xxs) == 98 &&
              sizeof(block_iq2_s) == 82 && sizeof(block_iq2_xs) == 74 &&
              sizeof(block_iq2_xxs) == 66 && sizeof(block_iq1_m) == 56,
              "Signed-IQ 2-CTA block size invariants");
static_assert((kGuRowsK % 256) == 0 && (kDRowsK % 256) == 0 && (kDRowsK % 128) == 0,
              "Signed-IQ 2-CTA requires K multiple of 256 (q4_lite: 2048 / 512)");
static_assert(kFF <= kEmbd, "FWHT down_rot FP32 H staging requires n_ff <= n_embd");

__host__ __device__ constexpr bool is_signed_iq_type(int t) {
    return t == T_IQ3_S || t == T_IQ3_XXS || t == T_IQ2_XXS ||
           t == T_IQ2_XS || t == T_IQ2_S || t == T_IQ1_M;
}

__host__ __device__ constexpr bool is_kscalar_compat_type(int t) {
    return t == T_IQ4_XS || t == T_Q4_K || t == T_Q3_K || t == T_Q2_K || t == T_Q5_K || t == T_Q2_0;
}

__host__ __device__ constexpr int iq_block_bytes(int t) {
    return t == T_IQ3_S ? 110 : t == T_IQ3_XXS ? 98 : t == T_IQ2_S ? 82
         : t == T_IQ2_XS ? 74 : t == T_IQ2_XXS ? 66 : t == T_IQ1_M ? 56 : 0;
}

__host__ __device__ constexpr bool iq_is_per16(int t) {
    return t == T_IQ2_XS || t == T_IQ2_S || t == T_IQ1_M;
}

// Per-32 full-rate IMMA.16832 formats (IQ3_S, IQ3_XXS, IQ2_XXS) fit 3-stage circular cp.async (AST=3)
// strictly within 48.00 KiB (49,152 B) thanks to PRMT-packed SMEM codebooks & register total_pairs!
__host__ __device__ constexpr int iq_ast_stages(int t) {
    return iq_is_per16(t) ? 2 : 3;
}

// PRMT-compressed SMEM codebook bytes:
//   IQ3_XXS: 256 x u16 (512 B)  | IQ3_S:  512 x u16 (1,024 B) | IQ2_XXS:  256 x u32 (1,024 B)
//   IQ2_XS:  512 x u32 (2,048 B)| IQ2_S: 1024 x u32 (4,096 B) | IQ1_M:   2048 x u16 (4,096 B)
__host__ __device__ constexpr size_t iq_packed_grid_bytes(int t) {
    return t == T_IQ3_XXS ? 512u : t == T_IQ3_S ? 1024u : t == T_IQ2_XXS ? 1024u
         : t == T_IQ2_XS ? 2048u : t == T_IQ2_S ? 4096u : t == T_IQ1_M ? 4096u : 0u;
}

__host__ __device__ constexpr size_t iq_tr128_smem_bytes(int t) {
    constexpr size_t wt_b = 2u * 128u * 64u;                                       // 16,384 B
    const size_t fsc_b = 2u * 128u * (iq_is_per16(t) ? 4u : 2u) * sizeof(float);   // 2,048 or 4,096 B
    const size_t ast = static_cast<size_t>(iq_ast_stages(t));
    const size_t aq_b = ast * 128u * 64u;                                          // 24,576 (AST=3) or 16,384 (AST=2)
    const size_t am_b = ast * 128u * 8u;                                           //  3,072 (AST=3) or  2,048 (AST=2)
    const size_t grid_b = iq_packed_grid_bytes(t);                                 //    512 .. 4,096 B
    constexpr size_t ps_b = static_cast<size_t>(kBatchCap) * sizeof(int32_t);      //  2,048 B
    // Per-16 formats (AST=2) have 4-6 KiB SMEM headroom below 48 KiB: stash sr[128] (512 B) + tile_meta[4] (16 B)
    // in SMEM so GU keeps 0 STACK/LOCAL spills at 2 CTAs/SM without holding src row IDs/tile scalars in GPRs.
    const size_t extra_b = iq_is_per16(t) ? (128u * sizeof(int32_t) + 16u) : 0u;   //    0 or 528 B
    return wt_b + fsc_b + aq_b + am_b + grid_b + ps_b + extra_b;
}

static_assert(iq_tr128_smem_bytes(T_IQ3_XXS) == 48640u && iq_tr128_smem_bytes(T_IQ3_XXS) <= 49152u, "IQ3_XXS <= 48 KiB");
static_assert(iq_tr128_smem_bytes(T_IQ3_S)   == 49152u && iq_tr128_smem_bytes(T_IQ3_S)   <= 49152u, "IQ3_S <= 48 KiB");
static_assert(iq_tr128_smem_bytes(T_IQ2_XXS) == 49152u && iq_tr128_smem_bytes(T_IQ2_XXS) <= 49152u, "IQ2_XXS <= 48 KiB");
static_assert(iq_tr128_smem_bytes(T_IQ2_XS)  == 43536u && iq_tr128_smem_bytes(T_IQ2_XS)  <= 49152u, "IQ2_XS <= 48 KiB");
static_assert(iq_tr128_smem_bytes(T_IQ2_S)   == 45584u && iq_tr128_smem_bytes(T_IQ2_S)   <= 49152u, "IQ2_S <= 48 KiB");
static_assert(iq_tr128_smem_bytes(T_IQ1_M)   == 45584u && iq_tr128_smem_bytes(T_IQ1_M)   <= 49152u, "IQ1_M <= 48 KiB");

struct IqBlobBatch {
    int e0 = 0;
    int e1 = 0;
    const uint8_t* blob[kBatchCap] = {};
};

struct IqGeomParam {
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

__device__ __forceinline__ uint64_t make_l2_evict_first_policy() {
    uint64_t policy;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(policy));
    return policy;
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

__device__ __forceinline__ uint32_t ld_ef_u8(const void* p, uint64_t pol) {
    uint16_t v;
    asm volatile("ld.global.nc.L2::cache_hint.u8 %0, [%1], %2;\n"
                 : "=h"(v) : "l"(p), "l"(pol));
    return static_cast<uint32_t>(v) & 0xFFu;
}

// 2-byte-aligned 32-bit evict-first load (1x LDG.E.EF on 4B-aligned blocks, 2x LDG.E.U16.EF on 2 mod 4 blocks).
__device__ __forceinline__ uint32_t ld_ef_u32_al2(const uint8_t* p, uint64_t pol) {
    if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) return ld_ef_u32(p, pol);
    return ld_ef_u16(p, pol) | (ld_ef_u16(p + 2, pol) << 16);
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
    d[0] = kMagicI;
    d[1] = kMagicI;
    d[2] = kMagicI;
    d[3] = kMagicI;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma16(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    d[0] = kMagicI;
    d[1] = kMagicI;
    d[2] = kMagicI;
    d[3] = kMagicI;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0));
}

// Carry-free branchless two's-complement negation for non-zero codebook bytes (all IQ2/IQ3 grids are in [1..62]).
// Eliminates emulated __vcmpne4 / __vsub4 SWAR sequences on sm_86 and sm_89.
__device__ __forceinline__ void signed8_nz(uint32_t gx, uint32_t gy, uint32_t sb, uint32_t& qx, uint32_t& qy) {
    const uint32_t c0 = ((sb & 0x0Fu) * 0x00204081u) & 0x01010101u;
    const uint32_t c1 = (((sb >> 4) & 0x0Fu) * 0x00204081u) & 0x01010101u;
    const uint32_t m0 = c0 * 0xFFu;
    const uint32_t m1 = c1 * 0xFFu;
    qx = (gx ^ m0) + c0;
    qy = (gy ^ m1) + c1;
}

__device__ __forceinline__ void signed8_nz_parity(uint32_t gx, uint32_t gy, uint32_t sg7, uint32_t& qx, uint32_t& qy) {
    uint32_t b = sg7 & 0x7Fu;
    b |= static_cast<uint32_t>(__popc(b) & 1) << 7;
    signed8_nz(gx, gy, b, qx, qy);
}

__device__ __forceinline__ uint32_t iq2bit_byte_to_prmt_sel(uint32_t b) {
    const uint32_t t0 = (b & 0x0Fu) | ((b & 0xF0u) << 4);
    return (t0 & 0x0303u) | ((t0 & 0x0C0Cu) << 2);
}

// =================================================================================================
// One-time CTA Initialization of PRMT-Compressed SMEM Codebooks (512 .. 4,096 B)
// =================================================================================================

template <int WT>
__device__ __forceinline__ void iq_init_packed_grid(uint8_t* __restrict__ sgrid, int tid0) {
    if constexpr (WT == T_IQ3_S) {
        // 512 entries, bytes in {1,3,5,7,9,11,13,15} -> k = (b >> 1) & 7 in 0..7 packed as 16-bit PRMT selector.
        uint16_t* dst = reinterpret_cast<uint16_t*>(sgrid);
        for (int i = tid0; i < 512; i += 256) {
            const uint32_t v = iq3s_grid[i];
            const uint32_t sel = ((v >> 1) & 0x7u)
                               | (((v >> 9) & 0x7u) << 4)
                               | (((v >> 17) & 0x7u) << 8)
                               | (((v >> 25) & 0x7u) << 12);
            dst[i] = static_cast<uint16_t>(sel);
        }
    } else if constexpr (WT == T_IQ3_XXS) {
        // 256 entries, bytes in {4,12,20,28,36,44,52,62} -> k = (b >> 3) & 7 in 0..7 packed as 16-bit PRMT selector.
        uint16_t* dst = reinterpret_cast<uint16_t*>(sgrid);
        for (int i = tid0; i < 256; i += 256) {
            const uint32_t v = iq3xxs_grid[i];
            const uint32_t sel = ((v >> 3) & 0x7u)
                               | (((v >> 11) & 0x7u) << 4)
                               | (((v >> 19) & 0x7u) << 8)
                               | (((v >> 27) & 0x7u) << 12);
            dst[i] = static_cast<uint16_t>(sel);
        }
    } else if constexpr (WT == T_IQ2_XXS || WT == T_IQ2_XS || WT == T_IQ2_S) {
        // 256 / 512 / 1024 entries, bytes in {8,25,43} -> k = (b >> 4) & 3 in 0..2 packed as dual 16-bit PRMT selectors.
        constexpr int N = (WT == T_IQ2_XXS) ? 256 : (WT == T_IQ2_XS ? 512 : 1024);
        const uint2* src = reinterpret_cast<const uint2*>(
            WT == T_IQ2_XXS ? iq2xxs_grid : (WT == T_IQ2_XS ? iq2xs_grid : iq2s_grid));
        uint32_t* dst = reinterpret_cast<uint32_t*>(sgrid);
        for (int i = tid0; i < N; i += 256) {
            const uint2 v = src[i];
            const uint32_t sel0 = ((v.x >> 4) & 3u)
                                | (((v.x >> 12) & 3u) << 4)
                                | (((v.x >> 20) & 3u) << 8)
                                | (((v.x >> 28) & 3u) << 12);
            const uint32_t sel1 = ((v.y >> 4) & 3u)
                                | (((v.y >> 12) & 3u) << 4)
                                | (((v.y >> 20) & 3u) << 8)
                                | (((v.y >> 28) & 3u) << 12);
            dst[i] = sel0 | (sel1 << 16);
        }
    } else if constexpr (WT == T_IQ1_M) {
        // 2048 entries of iq1s_grid_gpu (8 nibbles in {0,1,2}): pack elems 0..3 into lo byte, 4..7 into hi byte (2b/elem).
        uint16_t* dst = reinterpret_cast<uint16_t*>(sgrid);
        for (int i = tid0; i < 2048; i += 256) {
            const uint32_t g = iq1s_grid_gpu[i];
            const uint32_t b0 = (g & 3u) | (((g >> 8) & 3u) << 2)
                              | (((g >> 16) & 3u) << 4) | (((g >> 24) & 3u) << 6);
            const uint32_t b1 = ((g >> 4) & 3u) | (((g >> 12) & 3u) << 2)
                              | (((g >> 20) & 3u) << 4) | (((g >> 28) & 3u) << 6);
            dst[i] = static_cast<uint16_t>(b0 | (b1 << 8));
        }
    }
}

// =================================================================================================
// Decoupled Register-Pipelined Raw Weight Prefetch (100% L2::evict_first) & PRMT Unpackers
// =================================================================================================

template <int WT>
struct IqRaw { uint32_t a, b, c, d; };

template <int WT>
__device__ __forceinline__ void iq_issue_raw(const uint8_t* __restrict__ wrow, int s_stage,
                                             int uj, uint64_t pol, IqRaw<WT>& raw) {
    constexpr int BS = iq_block_bytes(WT);
    const uint8_t* bp = wrow + static_cast<size_t>(s_stage >> 2) * BS;
    const int ib = 2 * (s_stage & 3) + uj;
    if constexpr (WT == T_IQ3_S) {
        raw.a = ld_ef_u32_al2(bp + 2 + 8 * ib, pol);
        raw.b = ld_ef_u32_al2(bp + 6 + 8 * ib, pol);
        raw.c = ld_ef_u32_al2(bp + 74 + 4 * ib, pol);
        const uint32_t d16 = ld_ef_u16(bp, pol);
        const uint32_t qh8 = ld_ef_u8(bp + 66 + ib, pol);
        const uint32_t sc4 = (ld_ef_u8(bp + 106 + (ib >> 1), pol) >> (4 * uj)) & 0xFu;
        raw.d = d16 | (qh8 << 16) | (sc4 << 24);
    } else if constexpr (WT == T_IQ3_XXS) {
        raw.a = ld_ef_u32_al2(bp + 2 + 8 * ib, pol);
        raw.b = ld_ef_u32_al2(bp + 6 + 8 * ib, pol);
        raw.c = ld_ef_u32_al2(bp + 66 + 4 * ib, pol);
        raw.d = ld_ef_u16(bp, pol);
    } else if constexpr (WT == T_IQ2_XXS) {
        raw.a = ld_ef_u32_al2(bp + 2 + 8 * ib, pol);
        raw.b = ld_ef_u32_al2(bp + 6 + 8 * ib, pol);
        raw.c = ld_ef_u16(bp, pol);
        raw.d = 0u;
    } else if constexpr (WT == T_IQ2_XS) {
        raw.a = ld_ef_u32_al2(bp + 2 + 8 * ib, pol);
        raw.b = ld_ef_u32_al2(bp + 6 + 8 * ib, pol);
        raw.c = ld_ef_u16(bp, pol) | (ld_ef_u8(bp + 66 + ib, pol) << 16);
        raw.d = 0u;
    } else if constexpr (WT == T_IQ2_S) {
        raw.a = ld_ef_u32_al2(bp + 2 + 4 * ib, pol);
        raw.b = ld_ef_u32_al2(bp + 34 + 4 * ib, pol);
        raw.c = ld_ef_u16(bp, pol)
              | (ld_ef_u8(bp + 66 + ib, pol) << 16)
              | (ld_ef_u8(bp + 74 + ib, pol) << 24);
        raw.d = 0u;
    } else if constexpr (WT == T_IQ1_M) {
        raw.a = ld_ef_u32_al2(bp + 4 * ib, pol);
        raw.b = ld_ef_u16(bp + 32 + 2 * ib, pol);
        raw.c = ld_ef_u32_al2(bp + 48, pol);
        raw.d = ld_ef_u32_al2(bp + 52, pol);
    }
}

template <int WT>
__device__ __forceinline__ void iq_store_from_raw(const IqRaw<WT>& raw, int s_stage, int ur, int uj,
                                                  const uint8_t* __restrict__ sgrid,
                                                  uint8_t* __restrict__ wt_buf,
                                                  float* __restrict__ fsc_buf) {
    const int sw = (ur >> 1) & 3;
    const int wt_off0 = ur * 64 + 16 * ((2 * uj) ^ sw);
    uint32_t q0 = 0, q1 = 0, q2 = 0, q3 = 0;

    if constexpr (WT == T_IQ3_S) {
        constexpr uint32_t kLut0 = 0x07050301u;
        constexpr uint32_t kLut1 = 0x0F0D0B09u;
        const uint16_t* g = reinterpret_cast<const uint16_t*>(sgrid);
        const uint32_t qh = (raw.d >> 16) & 0xFFu;
        const uint32_t sg = raw.c;
        signed8_nz(__byte_perm(kLut0, kLut1, g[(raw.a & 255u) | ((qh << 8) & 256u)]),
                   __byte_perm(kLut0, kLut1, g[((raw.a >> 8) & 255u) | ((qh << 7) & 256u)]),
                   sg & 0xFFu, q0, q1);
        signed8_nz(__byte_perm(kLut0, kLut1, g[((raw.a >> 16) & 255u) | ((qh << 6) & 256u)]),
                   __byte_perm(kLut0, kLut1, g[(raw.a >> 24) | ((qh << 5) & 256u)]),
                   (sg >> 8) & 0xFFu, q2, q3);
        *reinterpret_cast<uint4*>(wt_buf + wt_off0) = make_uint4(q0, q1, q2, q3);
        signed8_nz(__byte_perm(kLut0, kLut1, g[(raw.b & 255u) | ((qh << 4) & 256u)]),
                   __byte_perm(kLut0, kLut1, g[((raw.b >> 8) & 255u) | ((qh << 3) & 256u)]),
                   (sg >> 16) & 0xFFu, q0, q1);
        signed8_nz(__byte_perm(kLut0, kLut1, g[((raw.b >> 16) & 255u) | ((qh << 2) & 256u)]),
                   __byte_perm(kLut0, kLut1, g[(raw.b >> 24) | ((qh << 1) & 256u)]),
                   sg >> 24, q2, q3);
        *reinterpret_cast<uint4*>(wt_buf + (wt_off0 ^ 16)) = make_uint4(q0, q1, q2, q3);
        const uint32_t sc4 = raw.d >> 24;
        fsc_buf[ur * 2 + uj] = half_at(raw.d) * static_cast<float>((sc4 << 1) | 1u);
    } else if constexpr (WT == T_IQ3_XXS) {
        constexpr uint32_t kLut0 = 0x1C140C04u;
        constexpr uint32_t kLut1 = 0x3E342C24u;
        const uint16_t* g = reinterpret_cast<const uint16_t*>(sgrid);
        const uint32_t aux = raw.c;
        signed8_nz_parity(__byte_perm(kLut0, kLut1, g[raw.a & 255u]),
                          __byte_perm(kLut0, kLut1, g[(raw.a >> 8) & 255u]),
                          aux, q0, q1);
        signed8_nz_parity(__byte_perm(kLut0, kLut1, g[(raw.a >> 16) & 255u]),
                          __byte_perm(kLut0, kLut1, g[raw.a >> 24]),
                          aux >> 7, q2, q3);
        *reinterpret_cast<uint4*>(wt_buf + wt_off0) = make_uint4(q0, q1, q2, q3);
        signed8_nz_parity(__byte_perm(kLut0, kLut1, g[raw.b & 255u]),
                          __byte_perm(kLut0, kLut1, g[(raw.b >> 8) & 255u]),
                          aux >> 14, q0, q1);
        signed8_nz_parity(__byte_perm(kLut0, kLut1, g[(raw.b >> 16) & 255u]),
                          __byte_perm(kLut0, kLut1, g[raw.b >> 24]),
                          aux >> 21, q2, q3);
        *reinterpret_cast<uint4*>(wt_buf + (wt_off0 ^ 16)) = make_uint4(q0, q1, q2, q3);
        fsc_buf[ur * 2 + uj] = half_at(raw.d) * 0.25f * static_cast<float>((aux >> 27) | 1u);
    } else if constexpr (WT == T_IQ2_XXS) {
        constexpr uint32_t kLut = 0x002B1908u;
        const uint32_t* g = reinterpret_cast<const uint32_t*>(sgrid);
        const uint32_t aux = raw.b;
        const uint32_t p0 = g[raw.a & 255u];
        const uint32_t p1 = g[(raw.a >> 8) & 255u];
        signed8_nz_parity(__byte_perm(kLut, 0u, p0), __byte_perm(kLut, 0u, p0 >> 16), aux, q0, q1);
        signed8_nz_parity(__byte_perm(kLut, 0u, p1), __byte_perm(kLut, 0u, p1 >> 16), aux >> 7, q2, q3);
        *reinterpret_cast<uint4*>(wt_buf + wt_off0) = make_uint4(q0, q1, q2, q3);
        const uint32_t p2 = g[(raw.a >> 16) & 255u];
        const uint32_t p3 = g[raw.a >> 24];
        signed8_nz_parity(__byte_perm(kLut, 0u, p2), __byte_perm(kLut, 0u, p2 >> 16), aux >> 14, q0, q1);
        signed8_nz_parity(__byte_perm(kLut, 0u, p3), __byte_perm(kLut, 0u, p3 >> 16), aux >> 21, q2, q3);
        *reinterpret_cast<uint4*>(wt_buf + (wt_off0 ^ 16)) = make_uint4(q0, q1, q2, q3);
        fsc_buf[ur * 2 + uj] = half_at(raw.c) * 0.125f * static_cast<float>((aux >> 27) | 1u);
    } else if constexpr (WT == T_IQ2_XS) {
        constexpr uint32_t kLut = 0x002B1908u;
        const uint32_t* g = reinterpret_cast<const uint32_t*>(sgrid);
        const uint32_t c0 = raw.a & 0xFFFFu;
        const uint32_t c1 = raw.a >> 16;
        const uint32_t p0 = g[c0 & 511u];
        const uint32_t p1 = g[c1 & 511u];
        signed8_nz_parity(__byte_perm(kLut, 0u, p0), __byte_perm(kLut, 0u, p0 >> 16), c0 >> 9, q0, q1);
        signed8_nz_parity(__byte_perm(kLut, 0u, p1), __byte_perm(kLut, 0u, p1 >> 16), c1 >> 9, q2, q3);
        *reinterpret_cast<uint4*>(wt_buf + wt_off0) = make_uint4(q0, q1, q2, q3);
        const uint32_t c2 = raw.b & 0xFFFFu;
        const uint32_t c3 = raw.b >> 16;
        const uint32_t p2 = g[c2 & 511u];
        const uint32_t p3 = g[c3 & 511u];
        signed8_nz_parity(__byte_perm(kLut, 0u, p2), __byte_perm(kLut, 0u, p2 >> 16), c2 >> 9, q0, q1);
        signed8_nz_parity(__byte_perm(kLut, 0u, p3), __byte_perm(kLut, 0u, p3 >> 16), c3 >> 9, q2, q3);
        *reinterpret_cast<uint4*>(wt_buf + (wt_off0 ^ 16)) = make_uint4(q0, q1, q2, q3);
        const float d_sb = half_at(raw.c) * 0.125f;
        const uint32_t scb = (raw.c >> 16) & 0xFFu;
        reinterpret_cast<float2*>(fsc_buf)[ur * 2 + uj] = make_float2(
            d_sb * static_cast<float>(((scb & 15u) << 1) | 1u),
            d_sb * static_cast<float>((((scb >> 4) & 15u) << 1) | 1u));
    } else if constexpr (WT == T_IQ2_S) {
        constexpr uint32_t kLut = 0x002B1908u;
        const uint32_t* g = reinterpret_cast<const uint32_t*>(sgrid);
        const uint32_t qh = (raw.c >> 16) & 0xFFu;
        const uint32_t sg = raw.b;
        const uint32_t p0 = g[(raw.a & 255u) | ((qh << 8) & 0x300u)];
        const uint32_t p1 = g[((raw.a >> 8) & 255u) | ((qh << 6) & 0x300u)];
        signed8_nz(__byte_perm(kLut, 0u, p0), __byte_perm(kLut, 0u, p0 >> 16), sg & 0xFFu, q0, q1);
        signed8_nz(__byte_perm(kLut, 0u, p1), __byte_perm(kLut, 0u, p1 >> 16), (sg >> 8) & 0xFFu, q2, q3);
        *reinterpret_cast<uint4*>(wt_buf + wt_off0) = make_uint4(q0, q1, q2, q3);
        const uint32_t p2 = g[((raw.a >> 16) & 255u) | ((qh << 4) & 0x300u)];
        const uint32_t p3 = g[(raw.a >> 24) | ((qh << 2) & 0x300u)];
        signed8_nz(__byte_perm(kLut, 0u, p2), __byte_perm(kLut, 0u, p2 >> 16), (sg >> 16) & 0xFFu, q0, q1);
        signed8_nz(__byte_perm(kLut, 0u, p3), __byte_perm(kLut, 0u, p3 >> 16), sg >> 24, q2, q3);
        *reinterpret_cast<uint4*>(wt_buf + (wt_off0 ^ 16)) = make_uint4(q0, q1, q2, q3);
        const float d_sb = half_at(raw.c) * 0.125f;
        const uint32_t scb = raw.c >> 24;
        reinterpret_cast<float2*>(fsc_buf)[ur * 2 + uj] = make_float2(
            d_sb * static_cast<float>(((scb & 15u) << 1) | 1u),
            d_sb * static_cast<float>((((scb >> 4) & 15u) << 1) | 1u));
    } else if constexpr (WT == T_IQ1_M) {
        // Exact 8*(grid + delta) in {-9,-7,-1,+1,+7,+9} via SMEM 2-bit packed iq1s_grid_gpu + 1-cycle PRMT.
        constexpr uint32_t kPosLut = 0x000901F9u;  // {-7, +1, +9, 0}  (delta = +0.125)
        constexpr uint32_t kNegLut = 0x0007FFF7u;  // {-9, -1, +7, 0}  (delta = -0.125)
        const uint16_t* g = reinterpret_cast<const uint16_t*>(sgrid);
        auto dec8 = [&](uint32_t qs_b, uint32_t qh4, uint32_t& o0, uint32_t& o1) {
            const uint32_t p16 = g[qs_b | ((qh4 & 7u) << 8)];
            const uint32_t lut = (qh4 & 8u) ? kNegLut : kPosLut;
            o0 = __byte_perm(lut, 0u, iq2bit_byte_to_prmt_sel(p16 & 0xFFu));
            o1 = __byte_perm(lut, 0u, iq2bit_byte_to_prmt_sel(p16 >> 8));
        };
        dec8(raw.a & 0xFFu, raw.b & 0xFu, q0, q1);
        dec8((raw.a >> 8) & 0xFFu, (raw.b >> 4) & 0xFu, q2, q3);
        *reinterpret_cast<uint4*>(wt_buf + wt_off0) = make_uint4(q0, q1, q2, q3);
        dec8((raw.a >> 16) & 0xFFu, (raw.b >> 8) & 0xFu, q0, q1);
        dec8(raw.a >> 24, (raw.b >> 12) & 0xFu, q2, q3);
        *reinterpret_cast<uint4*>(wt_buf + (wt_off0 ^ 16)) = make_uint4(q0, q1, q2, q3);
        const uint32_t s01 = raw.c;
        const uint32_t s23 = raw.d;
        const uint32_t d16 = ((s01 >> 12) & 0x000Fu)
                           | ((s01 >> 24) & 0x00F0u)
                           | ((s23 >> 4) & 0x0F00u)
                           | ((s23 >> 16) & 0xF000u);
        const int ib = 2 * (s_stage & 3) + uj;
        const uint32_t sc_word = (ib < 4) ? s01 : s23;
        const uint32_t sc_ib = (sc_word >> (16 * ((ib >> 1) & 1))) & 0xFFFFu;
        const uint32_t tmp6 = (sc_ib >> (6 * uj)) & 0x3Fu;
        const float d_sb = half_at(d16) * 0.125f;
        reinterpret_cast<float2*>(fsc_buf)[ur * 2 + uj] = make_float2(
            d_sb * static_cast<float>(((tmp6 & 7u) << 1) | 1u),
            d_sb * static_cast<float>((((tmp6 >> 3) & 7u) << 1) | 1u));
    }
}

// Coalesced down epilogue supporting both FP32 (DM16=false, float4) and NaN-clamped FP16 (DM16=true, uint2).
template <int WW, bool DM16 = false>
__device__ __forceinline__ void iq_down_epilogue_coalesced(
    uint8_t* __restrict__ smem_base, float* __restrict__ dm, const float (&acc)[4][4][4],
    int row0, int nrows, int rbase) {
    static_assert((kDRowsN & 7) == 0, "iq_down_epilogue_coalesced requires kDRowsN % 8 == 0");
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
    for (int n = 0; n < 4; ++n) {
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

// Warp-level Sylvester-Walsh-Hadamard transform of length 128 (matches moe_fused_iq.cu fwht128_warp bit-for-bit).
__device__ __forceinline__ void fwht128_warp_agx(float (&v)[4], int lane) {
#pragma unroll
    for (int st = 1; st < 32; st <<= 1) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float o = __shfl_xor_sync(0xffffffffu, v[k], st);
            v[k] = (lane & st) ? (o - v[k]) : (v[k] + o);
        }
    }
    const float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    v[0] = (a0 + a2) * kInvSqrt128;
    v[1] = (a1 + a3) * kInvSqrt128;
    v[2] = (a0 - a2) * kInvSqrt128;
    v[3] = (a1 - a3) * kInvSqrt128;
}

#endif  // __CUDA_ARCH__ >= 800

// =================================================================================================
// 1. Signed-IQ 2-CTA/SM INT8 TC Kernel (IQ3_S, IQ3_XXS, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_M)
//    NT=256, 2 CTAs/SM, WR=128, TR=128, <= 48.00 KiB SMEM, 0 STACK/LOCAL spills on sm_86 & sm_89.
//    Reads canonical 80 B/64-elem Q8_1 activations directly; GU outputs canonical 80 B Q8_1 into
//    `out` (or FP32 H into `dm` when `dm != nullptr` for FWHT-128 down_rot).
// =================================================================================================

template <int WT, bool GU, bool DM16 = false>
__global__ void __launch_bounds__(256, 2)
iq_signed_i8tc_tr128_kernel(const IqBlobBatch b, const IqGeomParam geo,
                            const int32_t* __restrict__ off,
                            const uint8_t* __restrict__ act_u8,
                            const int32_t* __restrict__ src,
                            uint8_t* __restrict__ out,
                            float* __restrict__ dm) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(is_signed_iq_type(WT), "iq_signed_i8tc_tr128_kernel supports signed-IQ formats");
    static_assert(!GU || !DM16, "DM16 applies only to Down projection");
    constexpr int NT = 256, WW = 2, WR = 128, TR = 128, WLD_E8 = 64, AB_E8 = 64;
    constexpr bool IS_PER16 = iq_is_per16(WT);
    constexpr int AST = iq_ast_stages(WT);
    constexpr int FSC_STRIDE = IS_PER16 ? 4 : 2;
    constexpr int WT_BYTES = WR * WLD_E8;                    // 8,192 B (2x = 16,384 B)
    constexpr int FSC_FLOATS = WR * FSC_STRIDE;              // 256 or 512 floats/stage
    constexpr int ACT_HALF = 64 * AB_E8;                     // 4,096 B
    constexpr int ACT_STAGE = 2 * ACT_HALF;                  // 8,192 B
    constexpr int META_HALF = 64 * 8;                        //   512 B (64 x float2{d0, d1})
    constexpr int META_STAGE = 2 * META_HALF;                // 1,024 B
    constexpr int OFF_FSC = 2 * WT_BYTES;
    constexpr int OFF_AQ = OFF_FSC + 2 * FSC_FLOATS * static_cast<int>(sizeof(float));
    constexpr int OFF_AM = OFF_AQ + AST * ACT_STAGE;
    constexpr int OFF_GRID = OFF_AM + AST * META_STAGE;
    constexpr int GRID_B = static_cast<int>(iq_packed_grid_bytes(WT));
    constexpr int OFF_PS = OFF_GRID + GRID_B;
    constexpr int OFF_SR = OFF_PS + static_cast<int>(kBatchCap) * static_cast<int>(sizeof(int32_t));
    constexpr int OFF_META = OFF_SR + (IS_PER16 ? 128 * static_cast<int>(sizeof(int32_t)) : 0);
    constexpr int EXTRA_B = IS_PER16 ? (128 * static_cast<int>(sizeof(int32_t)) + 16) : 0;
    constexpr int KD = GU ? kGuRowsK : kDRowsK;
    constexpr int NS = KD / 64;
    constexpr int NSB = KD / 256;
    constexpr int NFB = (GU ? kGuRowsN : kDRowsN) / WR;
    constexpr int BS = iq_block_bytes(WT);
    constexpr int PF = 2;

    static_assert(static_cast<size_t>(OFF_PS) + static_cast<size_t>(kBatchCap) * sizeof(int32_t) +
                  static_cast<size_t>(EXTRA_B) == iq_tr128_smem_bytes(WT), "SMEM layout mismatch");
    static_assert(static_cast<size_t>(TR) * 64u * sizeof(float) <= static_cast<size_t>(OFF_GRID),
                  "GU ep_h[128][64] overlaps sgrid");
    static_assert(static_cast<size_t>(NT / 32) * kDownEpBytes <= static_cast<size_t>(OFF_GRID),
                  "Down epilogue overlaps sgrid");

    extern __shared__ __align__(16) uint8_t smem[];
    const uint64_t ef_pol = make_l2_evict_first_policy();

    // One-time CTA initialization of PRMT-compressed SMEM codebook + heaviest-first 2-bucket expert tile scan.
    // Packs pair_ps_heavy[512] + pair_ps_tiny[512] as uint16_t inside the exact same 2,048 B OFF_PS slot
    // (+0 B SMEM -> IQ3_S stays exact 49,152 B <= 48 KiB at 2 CTAs/SM, 0 extra GPRs via packed total_pairs!).
    // Bucket 0 (heavy): nrows > 64 (full 2-half AB=0+1 tiles) FIRST; Bucket 1 (tiny): nrows <= 64 (AB=0 only) LAST!
    int total_pairs = 0;
    {
        const int tid0 = fresh_tid(), lane0 = tid0 & 31, warp0 = __shfl_sync(0xffffffffu, tid0 >> 5, 0);
        iq_init_packed_grid<WT>(smem + OFF_GRID, tid0);

        const int n_exp = b.e1 - b.e0;
        uint16_t* const pair_ps_heavy = reinterpret_cast<uint16_t*>(smem + OFF_PS);
        uint16_t* const pair_ps_tiny  = pair_ps_heavy + kBatchCap;
        int32_t* scan_tmp = reinterpret_cast<int32_t*>(smem);
        constexpr int kTinyOff = 544;  // disjoint from heavy scan [0..528], well inside 16 KiB wt_b
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int idx = c * NT + tid0;
            const int32_t cnt = (idx < n_exp) ? (off[b.e0 + idx + 1] - off[b.e0 + idx]) : 0;
            const int32_t vh = (cnt > 0) ? ((cnt + 63) >> 7) : 0;
            const int32_t vt = (cnt > 0 && ((cnt - 1) & 127) < 64) ? 1 : 0;
            int32_t inch = vh;
            int32_t inct = vt;
#pragma unroll
            for (int off_s = 1; off_s < 32; off_s <<= 1) {
                const int32_t uh = __shfl_up_sync(0xffffffffu, inch, off_s);
                const int32_t ut = __shfl_up_sync(0xffffffffu, inct, off_s);
                if (lane0 >= off_s) { inch += uh; inct += ut; }
            }
            if (lane0 == 31) {
                scan_tmp[c * 8 + warp0] = inch;
                scan_tmp[kTinyOff + c * 8 + warp0] = inct;
            }
            if (idx < n_exp) {
                scan_tmp[16 + idx] = inch - vh;
                scan_tmp[kTinyOff + 16 + idx] = inct - vt;
            }
        }
        __syncthreads();
        if (tid0 < 16) {
            const int32_t wvh = scan_tmp[tid0];
            const int32_t wvt = scan_tmp[kTinyOff + tid0];
            int32_t winch = wvh;
            int32_t winct = wvt;
#pragma unroll
            for (int off_s = 1; off_s < 16; off_s <<= 1) {
                const int32_t uh = __shfl_up_sync(0x0000ffffu, winch, off_s);
                const int32_t ut = __shfl_up_sync(0x0000ffffu, winct, off_s);
                if (tid0 >= off_s) { winch += uh; winct += ut; }
            }
            scan_tmp[tid0] = winch - wvh;
            scan_tmp[kTinyOff + tid0] = winct - wvt;
            if (tid0 == 15) {
                scan_tmp[16 + kBatchCap] = winch;
                scan_tmp[kTinyOff + 16 + kBatchCap] = winct;
            }
        }
        __syncthreads();
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int idx = c * NT + tid0;
            if (idx < n_exp) {
                pair_ps_heavy[idx] = static_cast<uint16_t>(scan_tmp[c * 8 + warp0] + scan_tmp[16 + idx]);
                pair_ps_tiny[idx]  = static_cast<uint16_t>(scan_tmp[kTinyOff + c * 8 + warp0] + scan_tmp[kTinyOff + 16 + idx]);
            }
        }
        const int tot_h = scan_tmp[16 + kBatchCap];
        const int tot_all = tot_h + scan_tmp[kTinyOff + 16 + kBatchCap];
        if constexpr (IS_PER16 && GU) {
            if (tid0 == 0) {
                volatile int32_t* meta = reinterpret_cast<volatile int32_t*>(smem + OFF_META);
                meta[0] = tot_all * NFB;
                meta[3] = tot_h;
            }
        } else {
            total_pairs = (tot_h << 16) | (tot_all & 0xFFFF);
        }
        __syncthreads();
    }

    constexpr size_t ROW_BYTES = static_cast<size_t>(NS) * static_cast<size_t>(kActBlockBytes);

    auto tile_work_limit = [&]() __attribute__((always_inline)) -> int {
        if constexpr (IS_PER16 && GU) {
            return reinterpret_cast<volatile const int32_t*>(smem + OFF_META)[0];
        } else {
            return (total_pairs & 0xFFFF) * NFB;
        }
    };

    for (int work = blockIdx.x; work < tile_work_limit(); work += gridDim.x) {
        if constexpr (IS_PER16 && GU) {
            if (work != static_cast<int>(blockIdx.x)) __syncthreads();
        }
        const int n_exp = b.e1 - b.e0;
        const uint16_t* const pair_ps_heavy = reinterpret_cast<const uint16_t*>(smem + OFF_PS);
        const uint16_t* const pair_ps_tiny  = pair_ps_heavy + kBatchCap;
        const int total_heavy = [&]() __attribute__((always_inline)) -> int {
            if constexpr (IS_PER16 && GU) {
                return reinterpret_cast<volatile const int32_t*>(smem + OFF_META)[3];
            } else {
                return total_pairs >> 16;
            }
        }();
        const int pair_idx = work / NFB;
        const int fb = work - pair_idx * NFB;
        int lo = 0, hi = n_exp;
        int row0 = 0;
        if (pair_idx < total_heavy) {
            while (lo + 1 < hi) {
                const int mid = (lo + hi) >> 1;
                if (static_cast<int>(pair_ps_heavy[mid]) <= pair_idx) lo = mid;
                else hi = mid;
            }
            row0 = off[b.e0 + lo] + (pair_idx - static_cast<int>(pair_ps_heavy[lo])) * TR;
        } else {
            const int tiny_idx = pair_idx - total_heavy;
            while (lo + 1 < hi) {
                const int mid = (lo + hi) >> 1;
                if (static_cast<int>(pair_ps_tiny[mid]) <= tiny_idx) lo = mid;
                else hi = mid;
            }
            const int e_s = off[b.e0 + lo];
            const int cnt_e = off[b.e0 + lo + 1] - e_s;
            row0 = e_s + ((cnt_e + 63) >> 7) * TR;
        }
        const int e = b.e0 + lo;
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

        // Linearized activation row IDs cached once per work tile (zero src[] LDGs inside K-loop).
        // For per-16 GU (AST=2), stash sr[128] + {row0, work} in spare SMEM (<48 KiB) to free 5 GPRs across K-loop.
        int32_t sr0_cached, sr1_cached;
        if constexpr (IS_PER16 && GU) {
            const int t_sr = fresh_tid();
            if (t_sr == 0) {
                volatile int32_t* meta = reinterpret_cast<volatile int32_t*>(smem + OFF_META);
                meta[1] = row0;
                meta[2] = work;
            }
            if ((t_sr & 3) == 0) {
                const int dr0 = t_sr >> 2;
                int32_t* const sr_sm = reinterpret_cast<int32_t*>(smem + OFF_SR);
                sr_sm[dr0] = (dr0 < nrows) ? __ldg(src + row0 + dr0) : -1;
                sr_sm[64 + dr0] = (64 + dr0 < nrows) ? __ldg(src + row0 + 64 + dr0) : -1;
            }
            __syncwarp();
            sr0_cached = -1;
            sr1_cached = -1;
        } else {
            const int dr0 = fresh_tid() >> 2;
            sr0_cached = (dr0 < nrows) ? (GU ? __ldg(src + row0 + dr0) : (row0 + dr0)) : -1;
            sr1_cached = (64 + dr0 < nrows) ? (GU ? __ldg(src + row0 + 64 + dr0) : (row0 + 64 + dr0)) : -1;
        }

        auto prefetch_sb = [&](int sb) {
            if (sb >= NSB) return;
            const uint8_t* p = wrow + static_cast<size_t>(sb) * BS;
            pf_l2(p);
            if constexpr (BS > 64) pf_l2(p + 64);
        };
        if constexpr (GU) {
            if ((fresh_tid() & 1) == 0) { prefetch_sb(0); prefetch_sb(1); }
        } else if ((fresh_tid() & 1) == 0) {
            for (int o = 0; o < static_cast<int>(geo.d_row) + 127; o += 256) {
                pf_l2(wrow + min(o, static_cast<int>(geo.d_row) - 1));
            }
        }

        if constexpr (!(IS_PER16 && GU)) {
            if (work != static_cast<int>(blockIdx.x)) __syncthreads();
        }

        auto load_act_slot = [&](int s, int slot) {
            const int t_la = fresh_tid();
            const int dr = t_la >> 2, dq = t_la & 3;
            const int act_dst_off = dr * AB_E8 + 16 * (dq ^ ((dr >> 1) & 3));
            uint8_t* dst_q0 = smem + OFF_AQ + slot * ACT_STAGE + act_dst_off;
            uint8_t* dst_m0 = smem + OFF_AM + slot * META_STAGE + dr * 8;
            int32_t sr0;
            if constexpr (IS_PER16 && GU) {
                sr0 = reinterpret_cast<const int32_t*>(smem + OFF_SR)[dr];
            } else {
                sr0 = sr0_cached;
            }
            if (sr0 >= 0) {
                const uint8_t* blk = act_u8 + static_cast<size_t>(sr0) * ROW_BYTES +
                                     static_cast<size_t>(s) * kActBlockBytes;
                cp16(dst_q0, blk + dq * 16);
                if (dq == 0) cp8(dst_m0, blk + 64);
            } else {
                *reinterpret_cast<uint4*>(dst_q0) = make_uint4(0u, 0u, 0u, 0u);
                if (dq == 0) *reinterpret_cast<uint2*>(dst_m0) = make_uint2(0u, 0u);
            }
            if (nrows > 64) {
                uint8_t* dst_q1 = dst_q0 + ACT_HALF;
                uint8_t* dst_m1 = dst_m0 + META_HALF;
                int32_t sr1;
                if constexpr (IS_PER16 && GU) {
                    sr1 = reinterpret_cast<const int32_t*>(smem + OFF_SR)[64 + dr];
                } else {
                    sr1 = sr1_cached;
                }
                if (sr1 >= 0) {
                    const uint8_t* blk = act_u8 + static_cast<size_t>(sr1) * ROW_BYTES +
                                         static_cast<size_t>(s) * kActBlockBytes;
                    cp16(dst_q1, blk + dq * 16);
                    if (dq == 0) cp8(dst_m1, blk + 64);
                } else {
                    *reinterpret_cast<uint4*>(dst_q1) = make_uint4(0u, 0u, 0u, 0u);
                    if (dq == 0) *reinterpret_cast<uint2*>(dst_m1) = make_uint2(0u, 0u);
                }
            }
        };

        // Prime circular cp.async activation ring (AST-1 stages in flight).
#pragma unroll
        for (int p = 0; p < AST - 1; ++p) {
            if (p < NS) load_act_slot(p, p);
            cp_commit();
        }
        // Prime stage 0 weights into wt[0] + fsc[0].
        {
            const int t_w0 = fresh_tid();
            const int ur = t_w0 >> 1, uj = t_w0 & 1;
            IqRaw<WT> raw0;
            iq_issue_raw<WT>(wrow, 0, uj, ef_pol, raw0);
            iq_store_from_raw<WT>(raw0, 0, ur, uj, smem + OFF_GRID, smem,
                                  reinterpret_cast<float*>(smem + OFF_FSC));
        }

        float acc[4][4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int n = 0; n < 4; ++n)
#pragma unroll
                for (int q = 0; q < 4; ++q) acc[i][n][q] = 0.0f;

        int cur_slot = 0;
#pragma unroll 1
        for (int s = 0; s < NS; ++s) {
            cp_wait<AST - 2>();
            __syncthreads();

            const int cur_buf = s & 1;
            const int nxt_buf = cur_buf ^ 1;

            const int load_s = s + (AST - 1);
            if (load_s < NS) {
                const int load_slot = (AST == 3) ? (cur_slot == 0 ? 2 : cur_slot - 1) : (cur_slot ^ 1);
                load_act_slot(load_s, load_slot);
            }
            cp_commit();
            if constexpr (GU) {
                if ((s & 3) == 0 && (fresh_tid() & 1) == 0) prefetch_sb((s >> 2) + PF);
            }

            // Decoupled weight prefetch: issue L2::evict_first loads for s+1 BEFORE all IMMAs!
            IqRaw<WT> raw_next;
            if (s + 1 < NS) {
                iq_issue_raw<WT>(wrow, s + 1, fresh_tid() & 1, ef_pol, raw_next);
            }

            auto mma_half_abuf = [&](auto h_tag, auto ab_tag) {
                constexpr int H = decltype(h_tag)::value;
                constexpr int AB = decltype(ab_tag)::value;
                const int t_m = fresh_tid(), lane_m = t_m & 31, warp_m = __shfl_sync(0xffffffffu, t_m >> 5, 0);
                const int wf_m = warp_m & 1, nb0_m = 16 * (warp_m >> 1);
                if (64 * AB + nb0_m >= nrows) return;
                const bool on1 = (64 * AB + nb0_m + 8) < nrows;
                const int g_m = lane_m >> 2, tig_m = lane_m & 3;
                const int lm = lane_m >> 3, l8 = lane_m & 7, sw8 = l8 >> 1;
                const int a_off = (64 * wf_m + 8 * (lm & 1) + l8) * WLD_E8 + 16 * ((lm >> 1) ^ sw8);
                const int b_off = (nb0_m + 8 * (lm >> 1) + l8) * AB_E8 + 16 * ((lm & 1) ^ sw8);
                const uint8_t* W = smem + cur_buf * WT_BYTES + (a_off ^ (H * 32));
                const float* Fsc = reinterpret_cast<const float*>(smem + OFF_FSC) + cur_buf * FSC_FLOATS;
                const uint8_t* Ab = smem + OFF_AQ + cur_slot * ACT_STAGE + AB * ACT_HALF;
                const uint8_t* Mbuf = smem + OFF_AM + cur_slot * META_STAGE + AB * META_HALF;
                uint32_t bq[4];
                ldsm4(bq, Ab + (b_off ^ (H * 32)));

                const int tr_a = nb0_m + 2 * tig_m;
                const int tr_b = nb0_m + 8 + 2 * tig_m;
                const float dx00 = *reinterpret_cast<const float*>(Mbuf + tr_a * 8 + (H == 0 ? 0 : 4));
                const float dx01 = *reinterpret_cast<const float*>(Mbuf + (tr_a + 1) * 8 + (H == 0 ? 0 : 4));
                const float dx10 = on1 ? *reinterpret_cast<const float*>(Mbuf + tr_b * 8 + (H == 0 ? 0 : 4)) : 0.0f;
                const float dx11 = on1 ? *reinterpret_cast<const float*>(Mbuf + (tr_b + 1) * 8 + (H == 0 ? 0 : 4)) : 0.0f;

#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    uint32_t a[4];
                    ldsm4(a, W + 16 * i * WLD_E8);
                    const int ra = 64 * wf_m + 16 * i + g_m;
                    const int rb = ra + 8;
                    if constexpr (!IS_PER16) {
                        const float fa = Fsc[ra * 2 + H];
                        const float fb_s = Fsc[rb * 2 + H];
                        {
                            int d[4];
                            mma32(d, a, bq[0], bq[1]);
                            acc[i][2 * AB + 0][0] = fmaf(fa * dx00, dotf(d[0]), acc[i][2 * AB + 0][0]);
                            acc[i][2 * AB + 0][1] = fmaf(fa * dx01, dotf(d[1]), acc[i][2 * AB + 0][1]);
                            acc[i][2 * AB + 0][2] = fmaf(fb_s * dx00, dotf(d[2]), acc[i][2 * AB + 0][2]);
                            acc[i][2 * AB + 0][3] = fmaf(fb_s * dx01, dotf(d[3]), acc[i][2 * AB + 0][3]);
                        }
                        if (on1) {
                            int d[4];
                            mma32(d, a, bq[2], bq[3]);
                            acc[i][2 * AB + 1][0] = fmaf(fa * dx10, dotf(d[0]), acc[i][2 * AB + 1][0]);
                            acc[i][2 * AB + 1][1] = fmaf(fa * dx11, dotf(d[1]), acc[i][2 * AB + 1][1]);
                            acc[i][2 * AB + 1][2] = fmaf(fb_s * dx10, dotf(d[2]), acc[i][2 * AB + 1][2]);
                            acc[i][2 * AB + 1][3] = fmaf(fb_s * dx11, dotf(d[3]), acc[i][2 * AB + 1][3]);
                        }
                    } else {
                        {
                            const float sa0 = Fsc[ra * 4 + 2 * H];
                            const float sb0 = Fsc[rb * 4 + 2 * H];
                            {
                                int d[4];
                                mma16(d, a[0], a[1], bq[0]);
                                acc[i][2 * AB + 0][0] = fmaf(sa0 * dx00, dotf(d[0]), acc[i][2 * AB + 0][0]);
                                acc[i][2 * AB + 0][1] = fmaf(sa0 * dx01, dotf(d[1]), acc[i][2 * AB + 0][1]);
                                acc[i][2 * AB + 0][2] = fmaf(sb0 * dx00, dotf(d[2]), acc[i][2 * AB + 0][2]);
                                acc[i][2 * AB + 0][3] = fmaf(sb0 * dx01, dotf(d[3]), acc[i][2 * AB + 0][3]);
                            }
                            if (on1) {
                                int d[4];
                                mma16(d, a[0], a[1], bq[2]);
                                acc[i][2 * AB + 1][0] = fmaf(sa0 * dx10, dotf(d[0]), acc[i][2 * AB + 1][0]);
                                acc[i][2 * AB + 1][1] = fmaf(sa0 * dx11, dotf(d[1]), acc[i][2 * AB + 1][1]);
                                acc[i][2 * AB + 1][2] = fmaf(sb0 * dx10, dotf(d[2]), acc[i][2 * AB + 1][2]);
                                acc[i][2 * AB + 1][3] = fmaf(sb0 * dx11, dotf(d[3]), acc[i][2 * AB + 1][3]);
                            }
                        }
                        {
                            const float sa1 = Fsc[ra * 4 + 2 * H + 1];
                            const float sb1 = Fsc[rb * 4 + 2 * H + 1];
                            {
                                int d[4];
                                mma16(d, a[2], a[3], bq[1]);
                                acc[i][2 * AB + 0][0] = fmaf(sa1 * dx00, dotf(d[0]), acc[i][2 * AB + 0][0]);
                                acc[i][2 * AB + 0][1] = fmaf(sa1 * dx01, dotf(d[1]), acc[i][2 * AB + 0][1]);
                                acc[i][2 * AB + 0][2] = fmaf(sb1 * dx00, dotf(d[2]), acc[i][2 * AB + 0][2]);
                                acc[i][2 * AB + 0][3] = fmaf(sb1 * dx01, dotf(d[3]), acc[i][2 * AB + 0][3]);
                            }
                            if (on1) {
                                int d[4];
                                mma16(d, a[2], a[3], bq[3]);
                                acc[i][2 * AB + 1][0] = fmaf(sa1 * dx10, dotf(d[0]), acc[i][2 * AB + 1][0]);
                                acc[i][2 * AB + 1][1] = fmaf(sa1 * dx11, dotf(d[1]), acc[i][2 * AB + 1][1]);
                                acc[i][2 * AB + 1][2] = fmaf(sb1 * dx10, dotf(d[2]), acc[i][2 * AB + 1][2]);
                                acc[i][2 * AB + 1][3] = fmaf(sb1 * dx11, dotf(d[3]), acc[i][2 * AB + 1][3]);
                            }
                        }
                    }
                }
            };

            mma_half_abuf(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
            if (nrows > 64) mma_half_abuf(std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});
            mma_half_abuf(std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{});
            if (nrows > 64) mma_half_abuf(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{});

            // Unpack prefetched s+1 weights (already in registers!) via PRMT codebook -> wt[nxt_buf] + fsc[nxt_buf].
            if (s + 1 < NS) {
                const int t_w = fresh_tid();
                const int ur = t_w >> 1, uj = t_w & 1;
                iq_store_from_raw<WT>(raw_next, s + 1, ur, uj, smem + OFF_GRID,
                                      smem + nxt_buf * WT_BYTES,
                                      reinterpret_cast<float*>(smem + OFF_FSC) + nxt_buf * FSC_FLOATS);
            }

            if constexpr (AST == 3) {
                if (++cur_slot == 3) cur_slot = 0;
            } else {
                cur_slot ^= 1;
            }
        }
        cp_wait<0>();

        __syncthreads();
        int ep_row0;
        if constexpr (IS_PER16 && GU) {
            work = reinterpret_cast<volatile const int32_t*>(smem + OFF_META)[2];
            ep_row0 = reinterpret_cast<volatile const int32_t*>(smem + OFF_META)[1];
        } else {
            ep_row0 = row0;
        }
        const int ep_fb = work % NFB;
        if constexpr (GU) {
            const int ep_tid = fresh_tid(), ep_lane = ep_tid & 31, ep_warp = ep_tid >> 5;
            const int ep_wf = ep_warp & 1, ep_nb0 = 16 * (ep_warp >> 1);
            const int ep_g = ep_lane >> 2, ep_tig = ep_lane & 3;
            float (*ep_h)[64] = reinterpret_cast<float (*)[64]>(smem);
            if (ep_nb0 < nrows) {
#pragma unroll
                for (int n = 0; n < 4; ++n) {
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

            if (dm != nullptr) {
                // FWHT-128 down_rot mode: write coalesced FP32 SwiGLU H rows into dm[ep_row0+r, ep_fb*64..+63]
                // so agx_iq_rot_quant_h_nat80_kernel can apply block-128 Hadamard rotation before Down!
                const int c4 = ep_lane & 15;
                const int r_sub = ep_lane >> 4;  // 0 or 1
                for (int r_base = ep_warp * 2; r_base < nrows; r_base += 16) {
                    const int r = r_base + r_sub;
                    if (r < nrows) {
                        const float4 v = *reinterpret_cast<const float4*>(&ep_h[r][4 * c4]);
                        *reinterpret_cast<float4*>(
                            dm + static_cast<size_t>(ep_row0 + r) * kDRowsN + static_cast<size_t>(ep_fb) * 64u + 4 * c4) = v;
                    }
                }
            } else {
                // Default fused SwiGLU -> canonical 80 B/64-elem Q8_1 (populates d0, d1, s0, s1 for all Down formats).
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
                    uint8_t* hblk = out + static_cast<size_t>(ep_row0 + r) * H_ROW_BYTES +
                                    static_cast<size_t>(ep_fb) * kActBlockBytes;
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
            }
            __syncthreads();
        } else {
            iq_down_epilogue_coalesced<WW, DM16>(smem, dm, acc, row0, nrows, ep_fb * WR);
            __syncthreads();
        }
    }
#else
    (void) b; (void) geo; (void) off; (void) act_u8; (void) src; (void) out; (void) dm;
#endif
}

// =================================================================================================
// 2. FWHT-128 Hadamard Rotation + Canonical 80 B/64-elem Q8_1 Quantization for down_rot=true
//    1 warp per 128-feature block across rows [off[e0], off[e1]), 0 spills on sm_86 & sm_89.
// =================================================================================================

__global__ void __launch_bounds__(256, 4)
agx_iq_rot_quant_h_nat80_kernel(const float* __restrict__ hf_dm,
                                const int32_t* __restrict__ off,
                                int e0, int e1, int64_t n_rows,
                                const float* __restrict__ signs,
                                uint8_t* __restrict__ ha) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int kBlocksPerRow = kDRowsK / 128;
    constexpr size_t kHRowBytes = static_cast<size_t>(kDRowsK / 64) * static_cast<size_t>(kActBlockBytes);
    const int lane = threadIdx.x & 31;
    const int64_t warps_per_blk = static_cast<int64_t>(blockDim.x >> 5);
    const int64_t stride = static_cast<int64_t>(gridDim.x) * warps_per_blk;
    const int32_t r_beg = off[e0];
    const int32_t r_end = off[e1];
    const int64_t active_rows = (r_end > r_beg) ? static_cast<int64_t>(r_end - r_beg) : 0ll;
    const int64_t total = active_rows * kBlocksPerRow;

    for (int64_t w = static_cast<int64_t>(blockIdx.x) * warps_per_blk + (threadIdx.x >> 5); w < total; w += stride) {
        const int64_t rel_row = w / kBlocksPerRow;
        const int64_t row = static_cast<int64_t>(r_beg) + rel_row;
        if (row < 0 || row >= n_rows) continue;
        const int b = static_cast<int>(w - rel_row * kBlocksPerRow);
        const float* p = hf_dm + row * kDRowsN + 128 * b;
        float v[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float sv = (signs != nullptr) ? __ldg(signs + 128 * b + 32 * k + lane) : 1.0f;
            const float rv = __ldg(p + 32 * k + lane) * sv;
            v[k] = isfinite(rv) ? rv : 0.0f;
        }
        fwht128_warp_agx(v, lane);
#pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
            const float v0 = isfinite(v[2 * pair + 0]) ? v[2 * pair + 0] : 0.0f;
            const float v1 = isfinite(v[2 * pair + 1]) ? v[2 * pair + 1] : 0.0f;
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
            int s0 = q0, s1 = q1;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                s0 += __shfl_xor_sync(0xffffffffu, s0, o);
                s1 += __shfl_xor_sync(0xffffffffu, s1, o);
            }
            uint8_t* hblk = ha + row * kHRowBytes + static_cast<size_t>(2 * b + pair) * kActBlockBytes;
            hblk[lane] = static_cast<uint8_t>(static_cast<int8_t>(q0));
            hblk[32 + lane] = static_cast<uint8_t>(static_cast<int8_t>(q1));
            if (lane == 0) {
                *reinterpret_cast<float4*>(hblk + 64) = make_float4(
                    isfinite(a0) ? __fdiv_rn(a0, 127.0f) : 0.0f,
                    isfinite(a1) ? __fdiv_rn(a1, 127.0f) : 0.0f,
                    static_cast<float>(s0),
                    static_cast<float>(s1));
            }
        }
    }
#else
    (void) hf_dm; (void) off; (void) e0; (void) e1; (void) n_rows; (void) signs; (void) ha;
#endif
}

// =================================================================================================
// 3. Per-Device Occupancy Probe & Dispatch
// =================================================================================================

struct DevIq2CtaState {
    bool probed = false;
    bool sm80_ok = false;
    int cc = 0;
    int sms = 0;
    int occ_iq = 0;
};

std::mutex g_iq2cta_mu;
DevIq2CtaState g_iq2cta_dev[32];

template <int WT, bool GU, bool DM16 = false>
bool setup_iq_one(int& min_occ) {
    constexpr size_t sm = iq_tr128_smem_bytes(WT);
    cudaFuncAttributes fa{};
    if (cudaFuncGetAttributes(&fa, iq_signed_i8tc_tr128_kernel<WT, GU, DM16>) != cudaSuccess || fa.ptxVersion < 80) {
        (void) cudaGetLastError();
        return false;
    }
    if (cudaFuncSetAttribute(iq_signed_i8tc_tr128_kernel<WT, GU, DM16>,
                             cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared) != cudaSuccess) {
        (void) cudaGetLastError();
    }
    if (sm > 49152 &&
        cudaFuncSetAttribute(iq_signed_i8tc_tr128_kernel<WT, GU, DM16>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sm)) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    int o = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, iq_signed_i8tc_tr128_kernel<WT, GU, DM16>, 256, sm) != cudaSuccess || o < 1) {
        (void) cudaGetLastError();
        return false;
    }
    min_occ = std::min(min_occ, o);
    return true;
}

const DevIq2CtaState& get_iq_dev_state() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) {
        (void) cudaGetLastError();
        static const DevIq2CtaState kEmpty{};
        return kEmpty;
    }
    std::lock_guard<std::mutex> lk(g_iq2cta_mu);
    DevIq2CtaState& d = g_iq2cta_dev[dev];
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

    int o_iq = 1 << 20;
    const bool ok =
        setup_iq_one<T_IQ3_S,   true>(o_iq) && setup_iq_one<T_IQ3_S,   false, false>(o_iq) && setup_iq_one<T_IQ3_S,   false, true>(o_iq) &&
        setup_iq_one<T_IQ3_XXS, true>(o_iq) && setup_iq_one<T_IQ3_XXS, false, false>(o_iq) && setup_iq_one<T_IQ3_XXS, false, true>(o_iq) &&
        setup_iq_one<T_IQ2_XXS, true>(o_iq) && setup_iq_one<T_IQ2_XXS, false, false>(o_iq) && setup_iq_one<T_IQ2_XXS, false, true>(o_iq) &&
        setup_iq_one<T_IQ2_XS,  true>(o_iq) && setup_iq_one<T_IQ2_XS,  false, false>(o_iq) && setup_iq_one<T_IQ2_XS,  false, true>(o_iq) &&
        setup_iq_one<T_IQ2_S,   true>(o_iq) && setup_iq_one<T_IQ2_S,   false, false>(o_iq) && setup_iq_one<T_IQ2_S,   false, true>(o_iq) &&
        setup_iq_one<T_IQ1_M,   true>(o_iq) && setup_iq_one<T_IQ1_M,   false, false>(o_iq) && setup_iq_one<T_IQ1_M,   false, true>(o_iq);
    d.occ_iq = ok ? o_iq : 0;
    return d;
}

void build_iq_params(const AgxMoeNativeArgs& args, IqBlobBatch& b, IqGeomParam& g) {
    b.e0 = args.e0;
    b.e1 = args.e1;
    const int n_exp = args.e1 - args.e0;
    for (int i = 0; i < n_exp; ++i) b.blob[i] = args.blobs[i];
    g.gu_row = args.gu_row;
    g.d_row = args.d_row;
    g.up_off = args.up_off;
    g.down_off = args.down_off;
}

void launch_iq_gu_kernel(int wt, unsigned grid, const IqBlobBatch& b, const IqGeomParam& g,
                         const int32_t* off, const uint8_t* xa, const int32_t* src,
                         uint8_t* ha, float* fp32_h_dm, cudaStream_t s) {
    switch (wt) {
        case T_IQ3_S:   iq_signed_i8tc_tr128_kernel<T_IQ3_S,   true><<<grid, 256, iq_tr128_smem_bytes(T_IQ3_S),   s>>>(b, g, off, xa, src, ha, fp32_h_dm); break;
        case T_IQ3_XXS: iq_signed_i8tc_tr128_kernel<T_IQ3_XXS, true><<<grid, 256, iq_tr128_smem_bytes(T_IQ3_XXS), s>>>(b, g, off, xa, src, ha, fp32_h_dm); break;
        case T_IQ2_XXS: iq_signed_i8tc_tr128_kernel<T_IQ2_XXS, true><<<grid, 256, iq_tr128_smem_bytes(T_IQ2_XXS), s>>>(b, g, off, xa, src, ha, fp32_h_dm); break;
        case T_IQ2_XS:  iq_signed_i8tc_tr128_kernel<T_IQ2_XS,  true><<<grid, 256, iq_tr128_smem_bytes(T_IQ2_XS),  s>>>(b, g, off, xa, src, ha, fp32_h_dm); break;
        case T_IQ2_S:   iq_signed_i8tc_tr128_kernel<T_IQ2_S,   true><<<grid, 256, iq_tr128_smem_bytes(T_IQ2_S),   s>>>(b, g, off, xa, src, ha, fp32_h_dm); break;
        case T_IQ1_M:   iq_signed_i8tc_tr128_kernel<T_IQ1_M,   true><<<grid, 256, iq_tr128_smem_bytes(T_IQ1_M),   s>>>(b, g, off, xa, src, ha, fp32_h_dm); break;
        default: break;
    }
}

void launch_iq_down_kernel(int wt, bool dm16, unsigned grid, const IqBlobBatch& b, const IqGeomParam& g,
                           const int32_t* off, const uint8_t* ha, const int32_t* src,
                           float* dm, cudaStream_t s) {
    if (!dm16) {
        switch (wt) {
            case T_IQ3_S:   iq_signed_i8tc_tr128_kernel<T_IQ3_S,   false, false><<<grid, 256, iq_tr128_smem_bytes(T_IQ3_S),   s>>>(b, g, off, ha, src, nullptr, dm); break;
            case T_IQ3_XXS: iq_signed_i8tc_tr128_kernel<T_IQ3_XXS, false, false><<<grid, 256, iq_tr128_smem_bytes(T_IQ3_XXS), s>>>(b, g, off, ha, src, nullptr, dm); break;
            case T_IQ2_XXS: iq_signed_i8tc_tr128_kernel<T_IQ2_XXS, false, false><<<grid, 256, iq_tr128_smem_bytes(T_IQ2_XXS), s>>>(b, g, off, ha, src, nullptr, dm); break;
            case T_IQ2_XS:  iq_signed_i8tc_tr128_kernel<T_IQ2_XS,  false, false><<<grid, 256, iq_tr128_smem_bytes(T_IQ2_XS),  s>>>(b, g, off, ha, src, nullptr, dm); break;
            case T_IQ2_S:   iq_signed_i8tc_tr128_kernel<T_IQ2_S,   false, false><<<grid, 256, iq_tr128_smem_bytes(T_IQ2_S),   s>>>(b, g, off, ha, src, nullptr, dm); break;
            case T_IQ1_M:   iq_signed_i8tc_tr128_kernel<T_IQ1_M,   false, false><<<grid, 256, iq_tr128_smem_bytes(T_IQ1_M),   s>>>(b, g, off, ha, src, nullptr, dm); break;
            default: break;
        }
    } else {
        switch (wt) {
            case T_IQ3_S:   iq_signed_i8tc_tr128_kernel<T_IQ3_S,   false, true><<<grid, 256, iq_tr128_smem_bytes(T_IQ3_S),   s>>>(b, g, off, ha, src, nullptr, dm); break;
            case T_IQ3_XXS: iq_signed_i8tc_tr128_kernel<T_IQ3_XXS, false, true><<<grid, 256, iq_tr128_smem_bytes(T_IQ3_XXS), s>>>(b, g, off, ha, src, nullptr, dm); break;
            case T_IQ2_XXS: iq_signed_i8tc_tr128_kernel<T_IQ2_XXS, false, true><<<grid, 256, iq_tr128_smem_bytes(T_IQ2_XXS), s>>>(b, g, off, ha, src, nullptr, dm); break;
            case T_IQ2_XS:  iq_signed_i8tc_tr128_kernel<T_IQ2_XS,  false, true><<<grid, 256, iq_tr128_smem_bytes(T_IQ2_XS),  s>>>(b, g, off, ha, src, nullptr, dm); break;
            case T_IQ2_S:   iq_signed_i8tc_tr128_kernel<T_IQ2_S,   false, true><<<grid, 256, iq_tr128_smem_bytes(T_IQ2_S),   s>>>(b, g, off, ha, src, nullptr, dm); break;
            case T_IQ1_M:   iq_signed_i8tc_tr128_kernel<T_IQ1_M,   false, true><<<grid, 256, iq_tr128_smem_bytes(T_IQ1_M),   s>>>(b, g, off, ha, src, nullptr, dm); break;
            default: break;
        }
    }
}

}  // namespace

bool moe_prefill_iq_ready_agx() noexcept {
    const DevIq2CtaState& d = get_iq_dev_state();
    return d.sm80_ok && d.occ_iq > 0;
}

bool try_moe_prefill_iq_gu_stage_agx(const AgxMoeNativeArgs& args, bool fp32_h_to_dm) noexcept {
    if (!is_signed_iq_type(args.gu_type)) return false;
    if (args.e1 <= args.e0 || (args.e1 - args.e0) > kBatchCap || args.n_rows <= 0 || args.n_rows > 4194304) return false;
    if (args.blobs == nullptr || args.off == nullptr || args.xa == nullptr || args.src == nullptr) return false;
    if (!fp32_h_to_dm && args.ha == nullptr) return false;
    if (fp32_h_to_dm && args.dm == nullptr) return false;

    const DevIq2CtaState& d = get_iq_dev_state();
    if (!d.sm80_ok || d.occ_iq <= 0) return false;

    IqBlobBatch b{};
    IqGeomParam g{};
    build_iq_params(args, b, g);
    const int n_exp = args.e1 - args.e0;
    const int64_t pair_tiles = (args.n_rows + 127) / 128 + n_exp;
    const unsigned grid = static_cast<unsigned>(
        std::min<int64_t>(pair_tiles * (kGuRowsN / 128), static_cast<int64_t>(d.sms) * d.occ_iq));
    if (grid == 0) return false;

    launch_iq_gu_kernel(args.gu_type, grid, b, g, args.off,
                        static_cast<const uint8_t*>(args.xa), args.src,
                        static_cast<uint8_t*>(args.ha),
                        fp32_h_to_dm ? args.dm : nullptr,
                        static_cast<cudaStream_t>(args.stream));
    return cudaGetLastError() == cudaSuccess;
}

bool try_moe_prefill_iq_rot_quant_h_agx(const AgxMoeNativeArgs& args) noexcept {
    if (args.e1 <= args.e0 || args.n_rows <= 0 || args.off == nullptr ||
        args.dm == nullptr || args.ha == nullptr) {
        return false;
    }
    const DevIq2CtaState& d = get_iq_dev_state();
    if (!d.sm80_ok) return false;
    const int64_t nw = args.n_rows * (kDRowsK / 128);
    const unsigned grid = static_cast<unsigned>(std::min<int64_t>((nw + 7) / 8, static_cast<int64_t>(d.sms) * 8));
    if (grid == 0) return false;
    agx_iq_rot_quant_h_nat80_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(args.stream)>>>(
        args.dm, args.off, args.e0, args.e1, args.n_rows,
        args.down_rot_signs, static_cast<uint8_t*>(args.ha));
    return cudaGetLastError() == cudaSuccess;
}

bool try_moe_prefill_iq_down_stage_agx(const AgxMoeNativeArgs& args, bool use_dm16) noexcept {
    if (!is_signed_iq_type(args.d_type)) return false;
    if (args.e1 <= args.e0 || (args.e1 - args.e0) > kBatchCap || args.n_rows <= 0 || args.n_rows > 4194304) return false;
    if (args.blobs == nullptr || args.off == nullptr || args.ha == nullptr ||
        args.src == nullptr || args.dm == nullptr) {
        return false;
    }

    const DevIq2CtaState& d = get_iq_dev_state();
    if (!d.sm80_ok || d.occ_iq <= 0) return false;

    IqBlobBatch b{};
    IqGeomParam g{};
    build_iq_params(args, b, g);
    const int n_exp = args.e1 - args.e0;
    const int64_t pair_tiles = (args.n_rows + 127) / 128 + n_exp;
    const unsigned grid = static_cast<unsigned>(
        std::min<int64_t>(pair_tiles * (kDRowsN / 128), static_cast<int64_t>(d.sms) * d.occ_iq));
    if (grid == 0) return false;

    launch_iq_down_kernel(args.d_type, use_dm16, grid, b, g, args.off,
                          static_cast<const uint8_t*>(args.ha), args.src, args.dm,
                          static_cast<cudaStream_t>(args.stream));
    return cudaGetLastError() == cudaSuccess;
}

bool moe_prefill_iq_i8_2cta_native_supported(int gu_type, int d_type) noexcept {
    if (!strata::agx::prefill_env().pf_moe_iq_i8_2cta) return false;
    const bool gu_iq = is_signed_iq_type(gu_type);
    const bool d_iq = is_signed_iq_type(d_type);
    if (!gu_iq && !d_iq) return false;
    const bool gu_ks = is_kscalar_compat_type(gu_type);
    const bool d_ks = is_kscalar_compat_type(d_type);
    if (!(gu_iq || gu_ks) || !(d_iq || d_ks)) return false;
    if (!moe_prefill_iq_ready_agx()) return false;
    if ((gu_ks || d_ks) && !moe_prefill_kscalar_ready_agx()) return false;
    return true;
}

bool try_moe_prefill_iq_i8_2cta_native(const AgxMoeNativeArgs& args) noexcept {
    if (!strata::agx::prefill_env().pf_moe_iq_i8_2cta) return false;
    if (args.e1 <= args.e0 || (args.e1 - args.e0) > kBatchCap || args.n_rows <= 0 || args.n_rows > 4194304) return false;
    if (args.blobs == nullptr || args.off == nullptr || args.xa == nullptr || args.src == nullptr ||
        args.ha == nullptr || args.dm == nullptr) {
        return false;
    }

    const bool gu_iq = is_signed_iq_type(args.gu_type);
    const bool d_iq = is_signed_iq_type(args.d_type);
    if (!gu_iq && !d_iq) return false;
    const bool gu_ks = is_kscalar_compat_type(args.gu_type);
    const bool d_ks = is_kscalar_compat_type(args.d_type);
    if (!(gu_iq || gu_ks) || !(d_iq || d_ks)) return false;

    // FWHT-128 down_rot requires GU to emit FP32 H into dm before rotation; fall through if GU is K-scalar.
    if (args.down_rot && !gu_iq) return false;
    if (!moe_prefill_iq_ready_agx()) return false;
    if ((gu_ks || d_ks) && !moe_prefill_kscalar_ready_agx()) return false;

    const int64_t dm16_min_rows = strata::agx::prefill_env().pf_dm16_min_t *
                                  static_cast<int64_t>(strata::core::kCompiledGeometry.n_expert_used);
    const bool use_dm16 = args.dm16_want && (args.n_rows >= dm16_min_rows);

    const bool gu_ok = gu_iq ? try_moe_prefill_iq_gu_stage_agx(args, args.down_rot)
                             : try_moe_prefill_kscalar_gu_stage_agx(args);
    if (!gu_ok) return false;

    if (args.down_rot) {
        if (!try_moe_prefill_iq_rot_quant_h_agx(args)) return false;
    }

    const bool d_ok = d_iq ? try_moe_prefill_iq_down_stage_agx(args, use_dm16)
                           : try_moe_prefill_kscalar_down_stage_agx(args, use_dm16);
    if (!d_ok) return false;

    if (args.dm16_used != nullptr) *args.dm16_used = use_dm16;
    return true;
}

}  // namespace strata::agx::cuda
