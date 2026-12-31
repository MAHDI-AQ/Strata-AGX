// src/agx/cuda/moe_prefill_kscalar_v4_agx.cu - prefill-v4 Stage 1A: 3-Bucket Dynamic Work-Stealing
// INT8 Tensor Core MoE Prefill Sidecar for ALL 40/40 layers (IQ4_XS, Q4_K, Q3_K, Q2_K) on sm_86 & sm_89
// (`STRATA_PF_MOE_I8TC_MODE=3`, legacy aliases `STRATA_PF_MOE_KSCALAR_V3=3` / `STRATA_PF_MOE_KSCALAR_V4=1`, default 0).
//
// Verified Architecture (<= 45 KiB SMEM, 2 CTAs/SM, 0 B ptxas reg-spills on sm_86;sm_89,
// 0 .L2::cache_hint on cp.async, 0-ULP exact IMMA.16832.S8, CUDA-Graph safe via cudaMemsetAsync):
//   - Dynamic 3-bucket heaviest-first schedule + atomic work-stealing (zero static straggler tail):
//       * Bucket 0 (`cnt > 64`, `BM=64, BN=128`): unpacks `a[4]` ONCE, feeds 8x IMMA.16832 (2x hot-expert
//         weight DRAM & dequant ALU cut).
//       * Bucket 1 (`33..64`, `BM=64, BN=64`): standard 4x IMMA.
//       * Bucket 2 (`1..32`, `BM=64, BN=32` split-K over K=128): `4W x 2T` split across K_lo (j64=0,1) and
//         K_hi (j64=2,3) inside each BK=256 superblock -> 0% idle warps, identical 18.4 KiB W_raw & kNFB.
//   - Split `LDGSTS` (`load_w_raw_sb_slice`) spread across `j64 = 0, 1, 2` (eliminates bursty 576x cp.async
//     stall at `j64 == 0`) + hoisted superblock headers.
//   - `a_cur`/`a_nxt[4]` double-buffered `LOP3+PRMT` triple-pipe pinned with `asm volatile` strictly for
//     `WT == T_IQ4_XS` (single `a[4]` for Q4_K/Q3_K/Q2_K -> 0 B ptxas reg-spills across sm_86;sm_89).
//   - 2x64-token streamed Down epilogue (`ep_d[64][68] = 17,408 B`, never overlaps `pair_ps` even on Q2_K).
//   - Stage 1B (`DOWN_RED_BO`) omitted (net-negative on roofline; Down writes directly).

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
constexpr int      kKsv4MaxDevs    = 64;
constexpr int      kKsv4MaxStreams = 16;
constexpr uint32_t kWorkCtrRingSlots = 512u;
constexpr uint32_t kWorkCtrRingMask  = kWorkCtrRingSlots - 1u;

constexpr int T_Q2_K   = static_cast<int>(strata::quant::Type::Q2_K);    // 10
constexpr int T_Q3_K   = static_cast<int>(strata::quant::Type::Q3_K);    // 11
constexpr int T_Q4_K   = static_cast<int>(strata::quant::Type::Q4_K);    // 12
constexpr int T_IQ4_XS = static_cast<int>(strata::quant::Type::IQ4_XS);  // 23

static_assert(sizeof(block_iq4_xs) == 136 && sizeof(block_q4_K) == 144 &&
              sizeof(block_q3_K) == 110 && sizeof(block_q2_K) == 84,
              "kscalar v4 expects 136B IQ4_XS, 144B Q4_K, 110B Q3_K, 84B Q2_K");

struct alignas(16) Ksv4BlobBatch {
    int e0 = 0;
    int e1 = 0;
    const uint8_t* blob[kBatchCap] = {};
};

struct Ksv4GeomParam {
    size_t gu_row = 0;
    size_t d_row = 0;
    size_t up_off = 0;
    size_t down_off = 0;
};

__host__ __device__ constexpr bool ksv4_type_ok(int t) {
    return t == T_IQ4_XS || t == T_Q4_K || t == T_Q3_K || t == T_Q2_K;
}

template <int WT>
__host__ __device__ constexpr size_t ksv4_block_bytes() {
    if constexpr (WT == T_IQ4_XS) return 136u;
    else if constexpr (WT == T_Q4_K) return 144u;
    else if constexpr (WT == T_Q3_K) return 110u;
    else return 84u;  // T_Q2_K
}

template <int WT>
__host__ __device__ constexpr size_t ksv4_w_row_bytes() {
    if constexpr (WT == T_IQ4_XS || WT == T_Q4_K) return 144u;  // 9 x 16B
    else if constexpr (WT == T_Q3_K) return 128u;               // 8 x 16B
    else return 96u;                                            // 6 x 16B
}

template <int WT>
__host__ __device__ constexpr size_t ksv4_w_row_stride() {
    if constexpr (WT == T_Q2_K) return 96u;
    else return 144u;
}

template <int WT>
__host__ __device__ constexpr size_t ksv4_meta_elem_bytes() {
    return (WT == T_IQ4_XS || WT == T_Q3_K) ? 8u : 16u;
}

template <int WT>
__host__ __device__ constexpr size_t ksv4_smem_bytes() {
    constexpr size_t w_raw_b = 2u * 64u * ksv4_w_row_stride<WT>();     // 18,432 / 18,432 / 18,432 / 12,288 B
    constexpr size_t a_q_b   = 2u * 128u * 64u;                        // 16,384 B (2-stage BN=128 K=64 ring)
    constexpr size_t a_m_b   = 2u * 128u * ksv4_meta_elem_bytes<WT>(); //  2,048 B (IQ4/Q3) or 4,096 B (Q4/Q2)
    constexpr size_t ps_one  = (((kBatchCap + 1u) * sizeof(int32_t)) + 15u) & ~size_t(15u);  // 2,064 B
    constexpr size_t ps_b    = 3u * ps_one;                            //  6,192 B (ps0, ps1, ps2)
    return w_raw_b + a_q_b + a_m_b + ps_b;                             // 43,056 / 45,104 / 43,056 / 38,960 B (<= 48 KiB)
}

static_assert(ksv4_smem_bytes<T_IQ4_XS>() <= 49152u &&
              ksv4_smem_bytes<T_Q4_K>()   <= 49152u &&
              ksv4_smem_bytes<T_Q3_K>()   <= 49152u &&
              ksv4_smem_bytes<T_Q2_K>()   <= 49152u,
              "kscalar v4 dynamic SMEM must stay <= 48 KiB for 2 CTAs/SM on sm_86 and sm_89");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

__device__ __forceinline__ int ksv4_fresh_tid() {
    int t = threadIdx.x;
    asm("" : "+r"(t));
    return t;
}

__device__ __forceinline__ float ksv4_half_at(uint32_t bits) {
    return __half2float(__ushort_as_half(static_cast<uint16_t>(bits)));
}

__device__ __forceinline__ float ksv4_dotf(int d) {
    return __int_as_float(d) - kMagicF;
}

__device__ __forceinline__ uint32_t ksv4_lds_u16(const uint8_t* p) {
    return static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(p));
}

__device__ __forceinline__ uint32_t ksv4_lds_u32_al2(const uint8_t* p, bool al4) {
    if (al4) return *reinterpret_cast<const uint32_t*>(p);
    return ksv4_lds_u16(p) | (ksv4_lds_u16(p + 2) << 16);
}

// Strictly plain cp.async.cg/ca: ZERO .L2::cache_hint or .L1::no_allocate modifiers on cp.async.
__device__ __forceinline__ void ksv4_cp16_cg(void* dst_smem, const void* src_glob, int z_bytes) {
    const uint32_t sm = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(sm), "l"(src_glob), "r"(z_bytes) : "memory");
}

__device__ __forceinline__ void ksv4_cp16_ca(void* dst_smem, const void* src_glob, int z_bytes) {
    const uint32_t sm = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(sm), "l"(src_glob), "r"(z_bytes) : "memory");
}

__device__ __forceinline__ void ksv4_cp8_ca(void* dst_smem, const void* src_glob, int z_bytes) {
    const uint32_t sm = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
                 :: "r"(sm), "l"(src_glob), "r"(z_bytes) : "memory");
}

__device__ __forceinline__ void ksv4_cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void ksv4_cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void ksv4_ldsm4(uint32_t (&r)[4], const void* smem_ptr) {
    const uint32_t sm = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(sm) : "memory");
}

__device__ __forceinline__ void ksv4_mma32_s8_s8(int (&d)[4], const uint32_t (&a)[4],
                                                 uint32_t b0, uint32_t b1, int magic_i) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
          "r"(magic_i), "r"(magic_i), "r"(magic_i), "r"(magic_i));
}

__device__ __forceinline__ void ksv4_mma32_u8_s8(int (&d)[4], const uint32_t (&a)[4],
                                                 uint32_t b0, uint32_t b1, int magic_i) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
          "r"(magic_i), "r"(magic_i), "r"(magic_i), "r"(magic_i));
}

__device__ __forceinline__ uint32_t ksv4_lop3_or_and(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xF8;\n" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ uint32_t ksv4_lop3_and_or(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;\n" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ uint32_t ksv4_fold3_u32(uint32_t r4, int s) {
    const uint32_t a = static_cast<uint32_t>(s < 0 ? -s : s);
    const uint32_t flip = s < 0 ? 0u : 0x07070707u;
    const uint32_t bias = 0x01010101u * (128u - (s < 0 ? 4u : 3u) * a);
    return (((r4 ^ flip) * a) + bias) ^ 0x80808080u;
}

__device__ __forceinline__ void ksv4_q3k_scale_pair_regs(uint32_t s0, uint32_t s1, uint32_t s2,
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

__device__ __forceinline__ void ksv4_iq4nl_lookup_pair(uint32_t q4, uint32_t& lo_out, uint32_t& hi_out) {
    constexpr uint32_t kKv0 = 0xBFAD9881u;
    constexpr uint32_t kKv1 = 0xF6EADDCFu;
    constexpr uint32_t kKv2 = 0x26190D01u;
    constexpr uint32_t kKv3 = 0x71594535u;
    // Mask bit 3 (sign-extend flag in PTX prmt.b32) on all 8 nibbles before indexing bytes 0..7.
    const uint32_t q4_m = q4 & 0x77777777u;
    const uint32_t sel  = ksv4_lop3_and_or(q4 >> 1, 0x44444444u, 0x32103210u);
    const uint32_t lo0  = __byte_perm(kKv0, kKv1, q4_m);
    const uint32_t hi0  = __byte_perm(kKv2, kKv3, q4_m);
    const uint32_t t0   = __byte_perm(lo0, hi0, sel);
    const uint32_t q4h  = q4_m >> 16;
    const uint32_t lo1  = __byte_perm(kKv0, kKv1, q4h);
    const uint32_t hi1  = __byte_perm(kKv2, kKv3, q4h);
    const uint32_t t1   = __byte_perm(lo1, hi1, sel >> 16);
    lo_out = __byte_perm(t0, t1, 0x6420u);
    hi_out = __byte_perm(t0, t1, 0x7531u);
}

__device__ __forceinline__ void ksv4_q4k_scale_min(uint32_t s0, uint32_t s1, uint32_t s2,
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

template <int WT>
struct Ksv4HdrCache {};

template <>
struct Ksv4HdrCache<T_IQ4_XS> {
    float d_a = 0.0f, d_b = 0.0f;
    uint32_t sh_ab = 0u, sl_a = 0u, sl_b = 0u;
};

template <>
struct Ksv4HdrCache<T_Q4_K> {
    float d_a = 0.0f, dm_a = 0.0f, d_b = 0.0f, dm_b = 0.0f;
    uint32_t s0_a = 0u, s1_a = 0u, s2_a = 0u;
    uint32_t s0_b = 0u, s1_b = 0u, s2_b = 0u;
};

template <>
struct Ksv4HdrCache<T_Q3_K> {
    float sa = 0.0f, sb_f = 0.0f;
    uint32_t ha0 = 0u, ha1 = 0u, hb0 = 0u, hb1 = 0u;
    uint32_t sa0 = 0u, sa1 = 0u, sa2 = 0u;
    uint32_t sb0 = 0u, sb1 = 0u, sb2 = 0u;
    uint32_t qa0 = 0u, qa1 = 0u, qb0 = 0u, qb1 = 0u;
};

template <>
struct Ksv4HdrCache<T_Q2_K> {
    uint32_t ddm_a = 0u, ddm_b = 0u;
};

#endif  // __CUDA_ARCH__ >= 800

#if !defined(__HIPCC__) && defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 1))
#define STRATA_KSV3_GRID_CONSTANT const __grid_constant__
#else
#define STRATA_KSV3_GRID_CONSTANT const
#endif

template <int WT, bool GU, bool DM16 = false>
__global__ void __launch_bounds__(256, 2)
moe_prefill_kscalar_v4_kernel(STRATA_KSV3_GRID_CONSTANT Ksv4BlobBatch b,
                              Ksv4GeomParam g,
                              const int32_t* __restrict__ off,
                              const uint8_t* __restrict__ act_in,
                              const int32_t* __restrict__ src,
                              uint8_t* __restrict__ out,
                              uint32_t* __restrict__ work_ctr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(ksv4_type_ok(WT), "kscalar v4 supports IQ4_XS, Q4_K, Q3_K, and Q2_K");
    constexpr int kRowsK         = GU ? kEmbd : kFF;
    constexpr int kNSB           = kRowsK / 256;               // 8 (GU) or 2 (Down)
    constexpr int kNSteps        = kRowsK / 64;                // 32 (GU) or 8 (Down)
    constexpr int kNFB           = GU ? (kFF / 32) : (kEmbd / 64);  // 16 (GU) or 32 (Down)
    constexpr int kNFBShift      = GU ? 4 : 5;
    static_assert((1 << kNFBShift) == kNFB, "kNFB must be power-of-2 (16 or 32)");
    constexpr size_t kBS         = ksv4_block_bytes<WT>();
    constexpr size_t kWRowLoadB  = ksv4_w_row_bytes<WT>();     // 144 / 144 / 128 / 96 B
    constexpr size_t kWRowStride = ksv4_w_row_stride<WT>();    // 144 / 144 / 144 / 96 B
    constexpr int kWSegs         = static_cast<int>(kWRowLoadB / 16u);  // 9 / 9 / 8 / 6
    constexpr int kWChunks       = 64 * kWSegs;                // 576 / 576 / 512 / 384
    constexpr int kWIters        = (kWChunks + 255) / 256;     // 3 / 3 / 2 / 2
    constexpr size_t kWStageB    = 64u * kWRowStride;
    constexpr size_t kWRawB      = 2u * kWStageB;
    constexpr size_t kAqStageB   = 128u * 64u;                 // 8,192 B
    constexpr size_t kAqB        = 2u * kAqStageB;             // 16,384 B
    constexpr size_t kMetaElem   = ksv4_meta_elem_bytes<WT>(); // 8 or 16 B
    constexpr size_t kAmStageB   = 128u * kMetaElem;           // 1,024 or 2,048 B
    constexpr size_t kAmB        = 2u * kAmStageB;             // 2,048 or 4,096 B
    constexpr size_t kPsOneB     = (((kBatchCap + 1u) * sizeof(int32_t)) + 15u) & ~size_t(15u);
    static_assert(64u * 68u * sizeof(float) <= kWRawB + kAqB + kAmB,
                  "Streamed 2x64 ep_d[64][68] (17,408 B) must never overlap pair_ps");
    static_assert(2u * 32u * 68u * sizeof(float) <= kWRawB + kAqB + kAmB,
                  "Bucket 2 split-K ep_b2[2][32][68] (17,408 B) must never overlap pair_ps");

    extern __shared__ __align__(16) uint8_t smem[];
    __shared__ int s_work_shared;

    uint8_t* const w_raw_base = smem;
    uint8_t* const a_q_base   = w_raw_base + kWRawB;
    uint8_t* const a_m_base   = a_q_base + kAqB;
    int32_t* const ps0        = reinterpret_cast<int32_t*>(a_m_base + kAmB);
    int32_t* const ps1        = reinterpret_cast<int32_t*>(a_m_base + kAmB + kPsOneB);
    int32_t* const ps2        = reinterpret_cast<int32_t*>(a_m_base + kAmB + 2u * kPsOneB);

    const int n_exp = b.e1 - b.e0;
    const int tid0 = ksv4_fresh_tid();

    // Build exact heaviest-first 3-bucket prefix sums in SMEM (0 global atomics):
    //   Bucket 0 (BN=128): n0 = (cnt + 63) >> 7   (covers 65..128 per tile, 2x weight reuse)
    //   Bucket 1 (BN=64) : rem = cnt - (n0 << 7); n1 = (rem >= 33) ? 1 : 0  (33..64 tail)
    //   Bucket 2 (BN=32) : n2 = (rem >= 1 && rem <= 32) ? 1 : 0             (1..32 split-K tail)
    {
        int32_t* const s_wt = reinterpret_cast<int32_t*>(w_raw_base);
        const int lane_ps = tid0 & 31;
        const int warp_ps = tid0 >> 5;
        if (tid0 == 0) {
            ps0[0] = 0;
            ps1[0] = 0;
            ps2[0] = 0;
        }
        int32_t base0 = 0, base1 = 0, base2 = 0;
        for (int blk0 = 0; blk0 < n_exp; blk0 += 256) {
            const int e = blk0 + tid0;
            const int32_t cnt = (e < n_exp) ? (off[b.e0 + e + 1] - off[b.e0 + e]) : 0;
            const int32_t v0 = (cnt > 0) ? ((cnt + 63) >> 7) : 0;
            const int32_t rem = cnt - (v0 << 7);
            const int32_t v1 = (rem >= 33) ? 1 : 0;
            const int32_t v2 = (rem >= 1 && rem <= 32) ? 1 : 0;
            int32_t p0 = v0, p1 = v1, p2 = v2;
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const int32_t u0 = __shfl_up_sync(0xFFFFFFFFu, p0, d);
                const int32_t u1 = __shfl_up_sync(0xFFFFFFFFu, p1, d);
                const int32_t u2 = __shfl_up_sync(0xFFFFFFFFu, p2, d);
                if (lane_ps >= d) { p0 += u0; p1 += u1; p2 += u2; }
            }
            if (lane_ps == 31) {
                s_wt[0 + warp_ps]  = p0;
                s_wt[8 + warp_ps]  = p1;
                s_wt[16 + warp_ps] = p2;
            }
            __syncthreads();
            if (warp_ps == 0) {
                const int32_t wt0 = (lane_ps < 8) ? s_wt[0 + lane_ps]  : 0;
                const int32_t wt1 = (lane_ps < 8) ? s_wt[8 + lane_ps]  : 0;
                const int32_t wt2 = (lane_ps < 8) ? s_wt[16 + lane_ps] : 0;
                int32_t wp0 = wt0, wp1 = wt1, wp2 = wt2;
#pragma unroll
                for (int d = 1; d < 8; d <<= 1) {
                    const int32_t u0 = __shfl_up_sync(0xFFFFFFFFu, wp0, d);
                    const int32_t u1 = __shfl_up_sync(0xFFFFFFFFu, wp1, d);
                    const int32_t u2 = __shfl_up_sync(0xFFFFFFFFu, wp2, d);
                    if (lane_ps >= d) { wp0 += u0; wp1 += u1; wp2 += u2; }
                }
                if (lane_ps < 8) {
                    s_wt[0 + lane_ps]  = wp0 - wt0;
                    s_wt[8 + lane_ps]  = wp1 - wt1;
                    s_wt[16 + lane_ps] = wp2 - wt2;
                }
            }
            __syncthreads();
            if (e < n_exp) {
                ps0[e + 1] = base0 + p0 + s_wt[0 + warp_ps];
                ps1[e + 1] = base1 + p1 + s_wt[8 + warp_ps];
                ps2[e + 1] = base2 + p2 + s_wt[16 + warp_ps];
            }
            __syncthreads();
            const int end_i = min(blk0 + 256, n_exp);
            base0 = ps0[end_i];
            base1 = ps1[end_i];
            base2 = ps2[end_i];
        }
    }
    const int tot_b0 = ps0[n_exp];
    const int tot_b1 = ps1[n_exp];
    const int tot_b2 = ps2[n_exp];
    const int total_tiles = tot_b0 + tot_b1 + tot_b2;
    const int total_work = total_tiles << kNFBShift;
    if (total_work <= 0) return;

    int magic_i = kMagicI;
    asm("" : "+r"(magic_i));

    const int warp0 = __shfl_sync(0xFFFFFFFFu, tid0 >> 5, 0);  // 0..7
    const int lane0 = tid0 & 31;
    const int ww    = warp0 & 3;   // 0..3 (weight warp: 16 rows/warp)
    const int tw    = warp0 >> 2;  // 0..1 (token/split-K warp)
    const int g_m   = lane0 >> 2;  // 0..7
    const int tig_m = lane0 & 3;   // 0..3
    const int lm    = lane0 >> 3;  // 0..3
    const int l8    = lane0 & 7;   // 0..7
    const int sw8   = l8 >> 1;     // 0..3
    // Base offset within a 16-row swizzled block (row stride = 64 B; +16 rows = +1024 B preserves swizzle).
    uint32_t b_off_base = static_cast<uint32_t>((8 * (lm >> 1) + l8) * 64 + 16 * ((lm & 1) ^ sw8));
    asm("" : "+r"(b_off_base));

    // Dynamic work-stealing loop (work_ctr pre-zeroed by cudaMemsetAsync graph node).
    for (;;) {
        if (tid0 == 0) {
            s_work_shared = static_cast<int>(atomicAdd(work_ctr, 1u));
        }
        __syncthreads();
        const int work = s_work_shared;
        __syncthreads();
        if (work >= total_work) break;

        const int pair_tile = work >> kNFBShift;
        const int fb = work & (kNFB - 1);

        int bucket = 0;
        int e = 0;
        int tile_in_e = 0;
        if (pair_tile < tot_b0) {
            bucket = 0;
            int lo = 0, hi = n_exp;
            while (lo + 1 < hi) {
                const int mid = (lo + hi) >> 1;
                if (ps0[mid] <= pair_tile) lo = mid;
                else hi = mid;
            }
            e = lo;
            tile_in_e = pair_tile - ps0[e];
        } else if (pair_tile < tot_b0 + tot_b1) {
            bucket = 1;
            const int idx1 = pair_tile - tot_b0;
            int lo = 0, hi = n_exp;
            while (lo + 1 < hi) {
                const int mid = (lo + hi) >> 1;
                if (ps1[mid] <= idx1) lo = mid;
                else hi = mid;
            }
            e = lo;
            tile_in_e = ps0[e + 1] - ps0[e];
        } else {
            bucket = 2;
            const int idx2 = pair_tile - tot_b0 - tot_b1;
            int lo = 0, hi = n_exp;
            while (lo + 1 < hi) {
                const int mid = (lo + hi) >> 1;
                if (ps2[mid] <= idx2) lo = mid;
                else hi = mid;
            }
            e = lo;
            tile_in_e = ps0[e + 1] - ps0[e];
        }

        const int e_start = off[b.e0 + e];
        const int e_end   = off[b.e0 + e + 1];
        const int row0    = e_start + tile_in_e * 128;
        const int max_bn  = (bucket == 0) ? 128 : ((bucket == 1) ? 64 : 32);
        const int nrows   = min(max_bn, e_end - row0);
        if (nrows <= 0) continue;

        const uint8_t* const blob = b.blob[e];
        const uintptr_t blob_u = reinterpret_cast<uintptr_t>(blob);

        // Cache activation source rows ONCE per tile (0 src[] LDGs inside K-loop).
        const int r_act_init = tid0 >> 2;
        const int r_act_eff = (bucket == 2) ? (r_act_init & 31) : r_act_init;
        const int arow0 = (r_act_eff < nrows) ? (GU ? __ldg(src + row0 + r_act_eff) : (row0 + r_act_eff)) : -1;
        const int arow1 = (bucket == 0 && (r_act_init + 64) < nrows)
            ? (GU ? __ldg(src + row0 + r_act_init + 64) : (row0 + r_act_init + 64))
            : -1;

        // Split-slice 16B cp.async.cg weight loader (spreads LDGSTS across j64=0,1,2).
        auto load_w_raw_sb_slice = [&](int sb, int stage, int iter) {
            uint8_t (*sw)[kWRowStride] = reinterpret_cast<uint8_t (*)[kWRowStride]>(
                w_raw_base + static_cast<size_t>(stage) * kWStageB);
            const int idx = ksv4_fresh_tid() + iter * 256;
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
                const uintptr_t safe16 = (mat_lo + 15u) & ~uintptr_t(15);
                ksv4_cp16_cg(&sw[sr][seg * 16],
                             reinterpret_cast<const void*>(full16 ? addr : safe16),
                             full16 ? 16 : 0);
            }
        };

        auto load_w_raw_sb_all = [&](int sb, int stage) {
#pragma unroll
            for (int iter = 0; iter < kWIters; ++iter) {
                load_w_raw_sb_slice(sb, stage, iter);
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
                    const int tid = ksv4_fresh_tid();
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

        auto load_act_row_one = [&](int s_step, int slot, int sm_r, int arow) {
            constexpr size_t kActRowBytes = static_cast<size_t>(kNSteps) * static_cast<size_t>(kActBlockBytes);
            const int c_act_l = tid0 & 3;
            const int sw_c_act_l = c_act_l ^ ((sm_r >> 1) & 3);
            const bool ok = (arow >= 0);
            uint8_t* const dst_q = a_q_base + static_cast<size_t>(slot) * kAqStageB +
                                   static_cast<size_t>(sm_r) * 64u + static_cast<size_t>(sw_c_act_l) * 16u;
            const uint8_t* const blk_p = ok
                ? (act_in + static_cast<size_t>(arow) * kActRowBytes +
                   static_cast<size_t>(s_step) * static_cast<size_t>(kActBlockBytes))
                : act_in;
            ksv4_cp16_ca(dst_q, ok ? (blk_p + static_cast<size_t>(c_act_l) * 16u) : act_in, ok ? 16 : 0);
            if (c_act_l == 0) {
                uint8_t* const dst_m = a_m_base + static_cast<size_t>(slot) * kAmStageB +
                                       static_cast<size_t>(sm_r) * kMetaElem;
                const uint8_t* const src_m = ok ? (blk_p + 64u) : act_in;
                if constexpr (WT == T_Q4_K) {
                    ksv4_cp16_ca(dst_m, src_m, ok ? 16 : 0);
                } else {
                    ksv4_cp8_ca(dst_m, src_m, ok ? 8 : 0);
                }
            }
        };

        auto load_act_b01 = [&](int s_step, int slot) {
            const int r_act_l = tid0 >> 2;
            load_act_row_one(s_step, slot, r_act_l, arow0);
            if (bucket == 0) {
                load_act_row_one(s_step, slot, r_act_l + 64, arow1);
            }
        };

        auto load_act_b2_pair = [&](int sb, int jl, int slot) {
            const int r_act_l = tid0 >> 2;
            const int k_half = r_act_l >> 5;  // 0 for rows 0..31 (j64=jl), 1 for rows 32..63 (j64=2+jl)
            load_act_row_one(sb * 4 + k_half * 2 + jl, slot, r_act_l, arow0);
        };

        auto compute_q2_s16 = [&](int slot, bool is_b0, bool is_b2) {
            if constexpr (WT == T_Q2_K) {
                const int t_q2 = ksv4_fresh_tid();
                const int r_q2 = t_q2 >> 2;
                const int q_q2 = t_q2 & 3;
                const int sw_q2 = (r_q2 >> 1) & 3;
                auto do_row = [&](int sm_r, bool active) {
                    int16_t* const s16_dst = reinterpret_cast<int16_t*>(
                        a_m_base + static_cast<size_t>(slot) * kAmStageB + static_cast<size_t>(sm_r) * 16u + 8u);
                    if (active) {
                        const uint4 v = *reinterpret_cast<const uint4*>(
                            a_q_base + static_cast<size_t>(slot) * kAqStageB +
                            static_cast<size_t>(sm_r) * 64u + static_cast<size_t>(q_q2 ^ sw_q2) * 16u);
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
                do_row(r_q2, is_b2 ? ((r_q2 & 31) < nrows) : (r_q2 < nrows));
                if (is_b0) {
                    do_row(r_q2 + 64, (r_q2 + 64) < nrows);
                }
                __syncthreads();
            }
        };

        float acc[8][4];
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            acc[n][0] = 0.0f; acc[n][1] = 0.0f; acc[n][2] = 0.0f; acc[n][3] = 0.0f;
        }

        const uint32_t rp_lo4 = [&]() -> uint32_t {
            const int ra_l = ww * 16 + g_m;
            const uintptr_t rp_a = GU
                ? (blob_u + static_cast<size_t>(fb * 32 + ww * 8 + g_m) * g.gu_row)
                : (blob_u + g.down_off + static_cast<size_t>(fb * 64 + ra_l) * g.d_row);
            const uintptr_t rp_b = GU
                ? (blob_u + g.up_off + static_cast<size_t>(fb * 32 + ww * 8 + g_m) * g.gu_row)
                : (blob_u + g.down_off + static_cast<size_t>(fb * 64 + ra_l + 8) * g.d_row);
            return static_cast<uint32_t>((rp_a & 15u) | ((rp_b & 15u) << 4));
        }();

        // Base row in A_q / A_m owned by this warp `tw`:
        //   Bucket 0: tw=0 -> 0..63 (n=0..7), tw=1 -> 64..127 (n=0..7)
        //   Bucket 1: tw=0 -> 0..31 (n=0..3), tw=1 -> 32..63  (n=0..3)
        //   Bucket 2: tw=0 -> 0..31 (K_lo),   tw=1 -> 32..63  (K_hi)
        const int tok_base = (bucket == 0) ? (tw * 64) : (tw * 32);
        const uint32_t b_off_w = b_off_base + static_cast<uint32_t>(tok_base * 64);

        Ksv4HdrCache<WT> hdr{};

        // Core compute body for ONE K=64 step (j64 in 0..3, superblock sb, active A slot `cur_slot`).
        // Reused identically across Bucket 0 (8x IMMA), Bucket 1 (4x IMMA), and Bucket 2 (4x IMMA split-K)
        auto compute_step = [&](int sb, int j64, bool load_hdr, int w_cur, int cur_slot, bool is_b0) {
            const int ra_l = ww * 16 + g_m;
            const int rb_l = ra_l + 8;
            const uint8_t (*sw)[kWRowStride] = reinterpret_cast<const uint8_t (*)[kWRowStride]>(
                w_raw_base + static_cast<size_t>(w_cur) * kWStageB);
            const uint32_t sb_off = static_cast<uint32_t>(sb) * static_cast<uint32_t>(kBS);
            const int off_a = (WT == T_Q4_K) ? 0 : static_cast<int>(((rp_lo4 & 15u) + sb_off) & 15u);
            const int off_b = (WT == T_Q4_K) ? 0 : static_cast<int>((((rp_lo4 >> 4) & 15u) + sb_off) & 15u);
            const uint8_t* const blk_a = &sw[ra_l][off_a];
            const uint8_t* const blk_b = &sw[rb_l][off_b];
            const uint8_t* const Aq = a_q_base + static_cast<size_t>(cur_slot) * kAqStageB;

            if constexpr (WT == T_IQ4_XS) {
                // Hoisted superblock header (loaded ONCE per BK=256 superblock).
                if (load_hdr) {
                    const uint16_t* const ha16 = reinterpret_cast<const uint16_t*>(blk_a);
                    const uint16_t* const hb16 = reinterpret_cast<const uint16_t*>(blk_b);
                    hdr.d_a   = ksv4_half_at(ha16[0]);
                    hdr.d_b   = ksv4_half_at(hb16[0]);
                    hdr.sh_ab = static_cast<uint32_t>(ha16[1]) | (static_cast<uint32_t>(hb16[1]) << 16);
                    hdr.sl_a  = static_cast<uint32_t>(ha16[2]) | (static_cast<uint32_t>(ha16[3]) << 16);
                    hdr.sl_b  = static_cast<uint32_t>(hb16[2]) | (static_cast<uint32_t>(hb16[3]) << 16);
                }
                const float2* const Am = reinterpret_cast<const float2*>(
                    a_m_base + static_cast<size_t>(cur_slot) * kAmStageB);

                // Double-buffered a_cur/a_nxt[4] LOP3+PRMT unpack pipeline strictly for WT == T_IQ4_XS.
                const int js0 = 2 * j64;
                const int js1 = js0 + 1;
                uint32_t a_cur[4], a_nxt[4];
                {
                    const uint32_t qa0 = *reinterpret_cast<const uint32_t*>(blk_a + 8 + js0 * 16 + 4 * tig_m);
                    const uint32_t qb0 = *reinterpret_cast<const uint32_t*>(blk_b + 8 + js0 * 16 + 4 * tig_m);
                    ksv4_iq4nl_lookup_pair(qa0, a_cur[0], a_cur[2]);
                    ksv4_iq4nl_lookup_pair(qb0, a_cur[1], a_cur[3]);
                }

                auto run_iq4_half = [&](int H, int js, const uint32_t (&a)[4], bool overlap_nxt) {
                    const int ls_a = static_cast<int>(((hdr.sl_a >> (4 * js)) & 0xFu) | (((hdr.sh_ab >> (2 * js)) & 0x3u) << 4)) - 32;
                    const int ls_b = static_cast<int>(((hdr.sl_b >> (4 * js)) & 0xFu) | (((hdr.sh_ab >> (16 + 2 * js)) & 0x3u) << 4)) - 32;
                    const float sa   = hdr.d_a * static_cast<float>(ls_a);
                    const float sb_f = hdr.d_b * static_cast<float>(ls_b);
                    const uint32_t h_xor = static_cast<uint32_t>(H * 32);

                    auto mma_quad = [&](auto nb_tag, uint32_t off_add, bool do_unpack_mid) {
                        constexpr int n_base = decltype(nb_tag)::value;
                        uint32_t bq0[4];
                        ksv4_ldsm4(bq0, Aq + ((b_off_w + off_add) ^ h_xor));
                        int d0[4], d1[4];
                        ksv4_mma32_s8_s8(d0, a, bq0[0], bq0[1], magic_i);
                        ksv4_mma32_s8_s8(d1, a, bq0[2], bq0[3], magic_i);
                        if (do_unpack_mid) {
                            // Overlap H=1 LOP3+PRMT unpack right inside H=0 IMMA latency shadow.
                            const uint32_t qa1_raw = *reinterpret_cast<const uint32_t*>(blk_a + 8 + js1 * 16 + 4 * tig_m);
                            ksv4_iq4nl_lookup_pair(qa1_raw, a_nxt[0], a_nxt[2]);
                            const uint32_t qb1_raw = *reinterpret_cast<const uint32_t*>(blk_b + 8 + js1 * 16 + 4 * tig_m);
                            ksv4_iq4nl_lookup_pair(qb1_raw, a_nxt[1], a_nxt[3]);
                        }
                        ksv4_ldsm4(bq0, Aq + ((b_off_w + off_add + 1024u) ^ h_xor));
                        const int tb0 = tok_base + n_base * 8 + 2 * tig_m;
                        {
                            const float dx0 = (H == 0) ? Am[tb0].x : Am[tb0].y;
                            const float dx1 = (H == 0) ? Am[tb0 + 1].x : Am[tb0 + 1].y;
                            acc[n_base + 0][0] = fmaf(sa   * dx0, ksv4_dotf(d0[0]), acc[n_base + 0][0]);
                            acc[n_base + 0][1] = fmaf(sa   * dx1, ksv4_dotf(d0[1]), acc[n_base + 0][1]);
                            acc[n_base + 0][2] = fmaf(sb_f * dx0, ksv4_dotf(d0[2]), acc[n_base + 0][2]);
                            acc[n_base + 0][3] = fmaf(sb_f * dx1, ksv4_dotf(d0[3]), acc[n_base + 0][3]);
                        }
                        ksv4_mma32_s8_s8(d0, a, bq0[0], bq0[1], magic_i);
                        {
                            const float dx0 = (H == 0) ? Am[tb0 + 8].x : Am[tb0 + 8].y;
                            const float dx1 = (H == 0) ? Am[tb0 + 9].x : Am[tb0 + 9].y;
                            acc[n_base + 1][0] = fmaf(sa   * dx0, ksv4_dotf(d1[0]), acc[n_base + 1][0]);
                            acc[n_base + 1][1] = fmaf(sa   * dx1, ksv4_dotf(d1[1]), acc[n_base + 1][1]);
                            acc[n_base + 1][2] = fmaf(sb_f * dx0, ksv4_dotf(d1[2]), acc[n_base + 1][2]);
                            acc[n_base + 1][3] = fmaf(sb_f * dx1, ksv4_dotf(d1[3]), acc[n_base + 1][3]);
                        }
                        ksv4_mma32_s8_s8(d1, a, bq0[2], bq0[3], magic_i);
                        {
                            const float dx0 = (H == 0) ? Am[tb0 + 16].x : Am[tb0 + 16].y;
                            const float dx1 = (H == 0) ? Am[tb0 + 17].x : Am[tb0 + 17].y;
                            acc[n_base + 2][0] = fmaf(sa   * dx0, ksv4_dotf(d0[0]), acc[n_base + 2][0]);
                            acc[n_base + 2][1] = fmaf(sa   * dx1, ksv4_dotf(d0[1]), acc[n_base + 2][1]);
                            acc[n_base + 2][2] = fmaf(sb_f * dx0, ksv4_dotf(d0[2]), acc[n_base + 2][2]);
                            acc[n_base + 2][3] = fmaf(sb_f * dx1, ksv4_dotf(d0[3]), acc[n_base + 2][3]);
                        }
                        {
                            const float dx0 = (H == 0) ? Am[tb0 + 24].x : Am[tb0 + 24].y;
                            const float dx1 = (H == 0) ? Am[tb0 + 25].x : Am[tb0 + 25].y;
                            acc[n_base + 3][0] = fmaf(sa   * dx0, ksv4_dotf(d1[0]), acc[n_base + 3][0]);
                            acc[n_base + 3][1] = fmaf(sa   * dx1, ksv4_dotf(d1[1]), acc[n_base + 3][1]);
                            acc[n_base + 3][2] = fmaf(sb_f * dx0, ksv4_dotf(d1[2]), acc[n_base + 3][2]);
                            acc[n_base + 3][3] = fmaf(sb_f * dx1, ksv4_dotf(d1[3]), acc[n_base + 3][3]);
                        }
                    };

                    mma_quad(std::integral_constant<int, 0>{}, 0u, overlap_nxt);
                    if (is_b0) {
                        mma_quad(std::integral_constant<int, 4>{}, 2048u, false);
                    }
                };

                run_iq4_half(0, js0, a_cur, true);
                run_iq4_half(1, js1, a_nxt, false);
            } else if constexpr (WT == T_Q4_K) {
                const uint32_t* const ha32 = reinterpret_cast<const uint32_t*>(blk_a);
                const uint32_t* const hb32 = reinterpret_cast<const uint32_t*>(blk_b);
                if (load_hdr) {
                    hdr.d_a = ksv4_half_at(ha32[0]); hdr.dm_a = ksv4_half_at(ha32[0] >> 16);
                    hdr.d_b = ksv4_half_at(hb32[0]); hdr.dm_b = ksv4_half_at(hb32[0] >> 16);
                    hdr.s0_a = ha32[1]; hdr.s1_a = ha32[2]; hdr.s2_a = ha32[3];
                    hdr.s0_b = hb32[1]; hdr.s1_b = hb32[2]; hdr.s2_b = hb32[3];
                }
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
                    uint32_t a[4] = { qa0 & kMask, qb0 & kMask, qa1 & kMask, qb1 & kMask };
                    uint32_t sc_a, mn_a, sc_b, mn_b;
                    ksv4_q4k_scale_min(hdr.s0_a, hdr.s1_a, hdr.s2_a, js, sc_a, mn_a);
                    ksv4_q4k_scale_min(hdr.s0_b, hdr.s1_b, hdr.s2_b, js, sc_b, mn_b);
                    const float sc_mul = (H == 0) ? 1.0f : 0.0625f;
                    const float sa   = (hdr.d_a * sc_mul) * static_cast<float>(sc_a);
                    const float ma   = -hdr.dm_a * static_cast<float>(mn_a);
                    const float sb_f = (hdr.d_b * sc_mul) * static_cast<float>(sc_b);
                    const float mb_f = -hdr.dm_b * static_cast<float>(mn_b);
                    const uint32_t h_xor = static_cast<uint32_t>(H * 32);

                    auto mma_quad_q4 = [&](auto nb_tag, uint32_t off_add) {
                        constexpr int nb = decltype(nb_tag)::value;
                        uint32_t bq0[4], bq1[4];
                        ksv4_ldsm4(bq0, Aq + ((b_off_w + off_add) ^ h_xor));
                        ksv4_ldsm4(bq1, Aq + ((b_off_w + off_add + 1024u) ^ h_xor));
                        int d0[4], d1[4];
                        const int tb0 = tok_base + nb * 8 + 2 * tig_m;

                        auto flush_q4 = [&](auto sl_tag, int tr_row, const int (&dv)[4]) {
                            constexpr int slot_idx = decltype(sl_tag)::value;
                            const float4 m0 = Am[tr_row];
                            const float4 m1 = Am[tr_row + 1];
                            const float dx0 = (H == 0) ? m0.x : m0.y;
                            const float dx1 = (H == 0) ? m1.x : m1.y;
                            const float sm0 = (H == 0) ? m0.z : m0.w;
                            const float sm1 = (H == 0) ? m1.z : m1.w;
                            acc[slot_idx][0] = fmaf(dx0, fmaf(sa,   ksv4_dotf(dv[0]), ma   * sm0), acc[slot_idx][0]);
                            acc[slot_idx][1] = fmaf(dx1, fmaf(sa,   ksv4_dotf(dv[1]), ma   * sm1), acc[slot_idx][1]);
                            acc[slot_idx][2] = fmaf(dx0, fmaf(sb_f, ksv4_dotf(dv[2]), mb_f * sm0), acc[slot_idx][2]);
                            acc[slot_idx][3] = fmaf(dx1, fmaf(sb_f, ksv4_dotf(dv[3]), mb_f * sm1), acc[slot_idx][3]);
                        };

                        ksv4_mma32_u8_s8(d0, a, bq0[0], bq0[1], magic_i);
                        ksv4_mma32_u8_s8(d1, a, bq0[2], bq0[3], magic_i);
                        flush_q4(std::integral_constant<int, nb + 0>{}, tb0 + 0, d0);
                        ksv4_mma32_u8_s8(d0, a, bq1[0], bq1[1], magic_i);
                        flush_q4(std::integral_constant<int, nb + 1>{}, tb0 + 8, d1);
                        ksv4_mma32_u8_s8(d1, a, bq1[2], bq1[3], magic_i);
                        flush_q4(std::integral_constant<int, nb + 2>{}, tb0 + 16, d0);
                        flush_q4(std::integral_constant<int, nb + 3>{}, tb0 + 24, d1);
                    };
                    mma_quad_q4(std::integral_constant<int, 0>{}, 0u);
                    if (is_b0) {
                        mma_quad_q4(std::integral_constant<int, 4>{}, 2048u);
                    }
                }
            } else if constexpr (WT == T_Q3_K) {
                const bool al4_a = ((off_a & 2) == 0);
                const bool al4_b = ((off_b & 2) == 0);
                if (load_hdr) {
                    hdr.sa   = -ksv4_half_at(ksv4_lds_u16(blk_a + 108));
                    hdr.sb_f = -ksv4_half_at(ksv4_lds_u16(blk_b + 108));
                    hdr.ha0  = ksv4_lds_u32_al2(blk_a + 4 * tig_m, al4_a);
                    hdr.ha1  = ksv4_lds_u32_al2(blk_a + 16 + 4 * tig_m, al4_a);
                    hdr.hb0  = ksv4_lds_u32_al2(blk_b + 4 * tig_m, al4_b);
                    hdr.hb1  = ksv4_lds_u32_al2(blk_b + 16 + 4 * tig_m, al4_b);
                    hdr.sa0  = ksv4_lds_u32_al2(blk_a + 96, al4_a);
                    hdr.sa1  = ksv4_lds_u32_al2(blk_a + 100, al4_a);
                    hdr.sa2  = ksv4_lds_u32_al2(blk_a + 104, al4_a);
                    hdr.sb0  = ksv4_lds_u32_al2(blk_b + 96, al4_b);
                    hdr.sb1  = ksv4_lds_u32_al2(blk_b + 100, al4_b);
                    hdr.sb2  = ksv4_lds_u32_al2(blk_b + 104, al4_b);
                }
                if (load_hdr || (j64 & 1) == 0) {
                    const int n = j64 >> 1;
                    hdr.qa0 = ksv4_lds_u32_al2(blk_a + 32 + 32 * n + 4 * tig_m, al4_a);
                    hdr.qa1 = ksv4_lds_u32_al2(blk_a + 32 + 32 * n + 16 + 4 * tig_m, al4_a);
                    hdr.qb0 = ksv4_lds_u32_al2(blk_b + 32 + 32 * n + 4 * tig_m, al4_b);
                    hdr.qb1 = ksv4_lds_u32_al2(blk_b + 32 + 32 * n + 16 + 4 * tig_m, al4_b);
                }
                const float2* const Am = reinterpret_cast<const float2*>(
                    a_m_base + static_cast<size_t>(cur_slot) * kAmStageB);
#pragma unroll 1
                for (int H = 0; H < 2; ++H) {
                    const int ib = 2 * j64 + H;
                    const int shift = 2 * (ib & 3);
                    int sc0_a, sc1_a, sc0_b, sc1_b;
                    ksv4_q3k_scale_pair_regs(hdr.sa0, hdr.sa1, hdr.sa2, ib, sc0_a, sc1_a);
                    ksv4_q3k_scale_pair_regs(hdr.sb0, hdr.sb1, hdr.sb2, ib, sc0_b, sc1_b);
                    uint32_t a[4];
                    a[0] = ksv4_fold3_u32(ksv4_lop3_or_and((hdr.qa0 >> shift) & 0x03030303u, (hdr.ha0 >> ib) << 2, 0x04040404u), sc0_a);
                    a[1] = ksv4_fold3_u32(ksv4_lop3_or_and((hdr.qb0 >> shift) & 0x03030303u, (hdr.hb0 >> ib) << 2, 0x04040404u), sc0_b);
                    a[2] = ksv4_fold3_u32(ksv4_lop3_or_and((hdr.qa1 >> shift) & 0x03030303u, (hdr.ha1 >> ib) << 2, 0x04040404u), sc1_a);
                    a[3] = ksv4_fold3_u32(ksv4_lop3_or_and((hdr.qb1 >> shift) & 0x03030303u, (hdr.hb1 >> ib) << 2, 0x04040404u), sc1_b);
                    const uint32_t h_xor = static_cast<uint32_t>(H * 32);

                    auto mma_quad_q3 = [&](auto nb_tag, uint32_t off_add) {
                        constexpr int nb = decltype(nb_tag)::value;
                        uint32_t bq0[4], bq1[4];
                        ksv4_ldsm4(bq0, Aq + ((b_off_w + off_add) ^ h_xor));
                        ksv4_ldsm4(bq1, Aq + ((b_off_w + off_add + 1024u) ^ h_xor));
                        int d0[4], d1[4];
                        const int tb0 = tok_base + nb * 8 + 2 * tig_m;

                        auto flush_q3 = [&](auto sl_tag, int tr_row, const int (&dv)[4]) {
                            constexpr int slot_idx = decltype(sl_tag)::value;
                            const float dx0 = (H == 0) ? Am[tr_row].x : Am[tr_row].y;
                            const float dx1 = (H == 0) ? Am[tr_row + 1].x : Am[tr_row + 1].y;
                            acc[slot_idx][0] = fmaf(hdr.sa   * dx0, ksv4_dotf(dv[0]), acc[slot_idx][0]);
                            acc[slot_idx][1] = fmaf(hdr.sa   * dx1, ksv4_dotf(dv[1]), acc[slot_idx][1]);
                            acc[slot_idx][2] = fmaf(hdr.sb_f * dx0, ksv4_dotf(dv[2]), acc[slot_idx][2]);
                            acc[slot_idx][3] = fmaf(hdr.sb_f * dx1, ksv4_dotf(dv[3]), acc[slot_idx][3]);
                        };

                        ksv4_mma32_s8_s8(d0, a, bq0[0], bq0[1], magic_i);
                        ksv4_mma32_s8_s8(d1, a, bq0[2], bq0[3], magic_i);
                        flush_q3(std::integral_constant<int, nb + 0>{}, tb0 + 0, d0);
                        ksv4_mma32_s8_s8(d0, a, bq1[0], bq1[1], magic_i);
                        flush_q3(std::integral_constant<int, nb + 1>{}, tb0 + 8, d1);
                        ksv4_mma32_s8_s8(d1, a, bq1[2], bq1[3], magic_i);
                        flush_q3(std::integral_constant<int, nb + 2>{}, tb0 + 16, d0);
                        flush_q3(std::integral_constant<int, nb + 3>{}, tb0 + 24, d1);
                    };
                    mma_quad_q3(std::integral_constant<int, 0>{}, 0u);
                    if (is_b0) {
                        mma_quad_q3(std::integral_constant<int, 4>{}, 2048u);
                    }
                }
            } else {
                // T_Q2_K: coalesced 16B cp.async + exact dp2a.lo min term (0-ULP vs v3, 0 B ptxas reg-spills).
                if (load_hdr) {
                    hdr.ddm_a = *reinterpret_cast<const uint32_t*>(blk_a + 80);
                    hdr.ddm_b = *reinterpret_cast<const uint32_t*>(blk_b + 80);
                }
                const uint32_t* const Am32 = reinterpret_cast<const uint32_t*>(
                    a_m_base + static_cast<size_t>(cur_slot) * kAmStageB);
                const int n = j64 >> 1;
#pragma unroll 1
                for (int H = 0; H < 2; ++H) {
                    const int ib = 2 * j64 + H;
                    const int shift = 2 * (ib & 3);
                    const uint32_t sp_a = ksv4_lds_u16(blk_a + 2 * ib);
                    const uint32_t sp_b = ksv4_lds_u16(blk_b + 2 * ib);
                    const uint32_t qa0 = *reinterpret_cast<const uint32_t*>(blk_a + 16 + 32 * n + 4 * tig_m);
                    const uint32_t qb0 = *reinterpret_cast<const uint32_t*>(blk_b + 16 + 32 * n + 4 * tig_m);
                    const uint32_t qa1 = *reinterpret_cast<const uint32_t*>(blk_a + 16 + 32 * n + 16 + 4 * tig_m);
                    const uint32_t qb1 = *reinterpret_cast<const uint32_t*>(blk_b + 16 + 32 * n + 16 + 4 * tig_m);

                    uint32_t a[4] = {
                        ((qa0 >> shift) & 0x03030303u) * (sp_a & 0xFu),
                        ((qb0 >> shift) & 0x03030303u) * (sp_b & 0xFu),
                        ((qa1 >> shift) & 0x03030303u) * ((sp_a >> 8) & 0xFu),
                        ((qb1 >> shift) & 0x03030303u) * ((sp_b >> 8) & 0xFu)
                    };
                    const uint32_t mpa = ((sp_a >> 4) & 0xFu) | (((sp_a >> 12) & 0xFu) << 8);
                    const uint32_t mpb = ((sp_b >> 4) & 0xFu) | (((sp_b >> 12) & 0xFu) << 8);
                    const uint32_t h_xor = static_cast<uint32_t>(H * 32);

                    auto mma_quad_q2 = [&](auto nb_tag, uint32_t off_add) {
                        constexpr int nb = decltype(nb_tag)::value;
                        const float dw_a = ksv4_half_at(hdr.ddm_a), nm_a = -ksv4_half_at(hdr.ddm_a >> 16);
                        const float dw_b = ksv4_half_at(hdr.ddm_b), nm_b = -ksv4_half_at(hdr.ddm_b >> 16);
                        const int tb0 = tok_base + nb * 8 + 2 * tig_m;

                        auto flush_q2 = [&](auto sl_tag, int tr_row, const int (&dv)[4]) {
                            constexpr int slot_idx = decltype(sl_tag)::value;
                            {
                                const float dx0 = __uint_as_float(Am32[tr_row * 4 + H]);
                                const uint32_t sp0 = Am32[tr_row * 4 + 2 + H];
                                int ms = magic_i;
                                asm("dp2a.lo.s32.u32 %0, %1, %2, %0;" : "+r"(ms) : "r"(sp0), "r"(mpa));
                                acc[slot_idx][0] = fmaf(dx0, fmaf(nm_a, ksv4_dotf(ms), dw_a * ksv4_dotf(dv[0])), acc[slot_idx][0]);
                                ms = magic_i;
                                asm("dp2a.lo.s32.u32 %0, %1, %2, %0;" : "+r"(ms) : "r"(sp0), "r"(mpb));
                                acc[slot_idx][2] = fmaf(dx0, fmaf(nm_b, ksv4_dotf(ms), dw_b * ksv4_dotf(dv[2])), acc[slot_idx][2]);
                            }
                            {
                                const float dx1 = __uint_as_float(Am32[(tr_row + 1) * 4 + H]);
                                const uint32_t sp1 = Am32[(tr_row + 1) * 4 + 2 + H];
                                int ms = magic_i;
                                asm("dp2a.lo.s32.u32 %0, %1, %2, %0;" : "+r"(ms) : "r"(sp1), "r"(mpa));
                                acc[slot_idx][1] = fmaf(dx1, fmaf(nm_a, ksv4_dotf(ms), dw_a * ksv4_dotf(dv[1])), acc[slot_idx][1]);
                                ms = magic_i;
                                asm("dp2a.lo.s32.u32 %0, %1, %2, %0;" : "+r"(ms) : "r"(sp1), "r"(mpb));
                                acc[slot_idx][3] = fmaf(dx1, fmaf(nm_b, ksv4_dotf(ms), dw_b * ksv4_dotf(dv[3])), acc[slot_idx][3]);
                            }
                        };

                        uint32_t bq[4];
                        int d0[4];
                        ksv4_ldsm4(bq, Aq + ((b_off_w + off_add) ^ h_xor));
                        ksv4_mma32_s8_s8(d0, a, bq[0], bq[1], magic_i);
                        flush_q2(std::integral_constant<int, nb + 0>{}, tb0 + 0, d0);
                        ksv4_mma32_s8_s8(d0, a, bq[2], bq[3], magic_i);
                        flush_q2(std::integral_constant<int, nb + 1>{}, tb0 + 8, d0);
                        ksv4_ldsm4(bq, Aq + ((b_off_w + off_add + 1024u) ^ h_xor));
                        ksv4_mma32_s8_s8(d0, a, bq[0], bq[1], magic_i);
                        flush_q2(std::integral_constant<int, nb + 2>{}, tb0 + 16, d0);
                        ksv4_mma32_s8_s8(d0, a, bq[2], bq[3], magic_i);
                        flush_q2(std::integral_constant<int, nb + 3>{}, tb0 + 24, d0);
                    };
                    mma_quad_q2(std::integral_constant<int, 0>{}, 0u);
                    if (is_b0) {
                        mma_quad_q2(std::integral_constant<int, 4>{}, 2048u);
                    }
                }
            }
        };

        if (bucket != 2) {
            // ---- Buckets 0 (BN=128) & 1 (BN=64): 2-stage double-buffered A_q + split LDGSTS W_raw ----
            const bool is_b0 = (bucket == 0);
            load_w_raw_sb_all(0, 0);
            load_act_b01(0, 0);
            ksv4_cp_commit();

#pragma unroll 1
            for (int s = 0; s < kNSteps; ++s) {
                const int sb = s >> 2;
                const int j64 = s & 3;
                const int w_cur = sb & 1;
                const int cur_slot = s & 1;
                const int nxt_slot = cur_slot ^ 1;

                ksv4_cp_wait<0>();
                __syncthreads();
                if (j64 == 0) fixup_w_raw_edge(sb, w_cur);

                // Overlap A[s+1] + split-slice W[sb+1] right behind current IMMA compute.
                if (s + 1 < kNSteps) {
                    load_act_b01(s + 1, nxt_slot);
                }
                if (sb + 1 < kNSB && j64 < kWIters) {
                    load_w_raw_sb_slice(sb + 1, w_cur ^ 1, j64);
                }
                ksv4_cp_commit();

                compute_q2_s16(cur_slot, is_b0, false);
                compute_step(sb, j64, j64 == 0, w_cur, cur_slot, is_b0);
                __syncthreads();
            }
            ksv4_cp_wait<0>();
            __syncthreads();

            // ---- Epilogue for Buckets 0 & 1: 2x64 streamed passes (never overlaps pair_ps) ----
            if constexpr (GU) {
                float (*ep_h)[36] = reinterpret_cast<float (*)[36]>(w_raw_base);
                constexpr size_t kHRowBytes = static_cast<size_t>(kFF / 64) * static_cast<size_t>(kActBlockBytes);
                const int fb64 = fb >> 1;
                const int half = fb & 1;
                const int feat = ww * 8 + g_m;
                const int n_ep_passes = is_b0 ? 2 : 1;
#pragma unroll 1
                for (int ep_p = 0; ep_p < n_ep_passes; ++ep_p) {
                    const int p_row0 = ep_p * 64;
                    const int p_nrows = min(64, nrows - p_row0);
                    if (p_nrows <= 0) break;
                    if (is_b0) {
                        if (tw == ep_p) {
#pragma unroll
                            for (int n = 0; n < 8; ++n) {
                                const int r_base = n * 8 + 2 * tig_m;
#pragma unroll
                                for (int c = 0; c < 2; ++c) {
                                    const int r = r_base + c;
                                    if (r < p_nrows) {
                                        const float gv = acc[n][c];
                                        const float uv = acc[n][2 + c];
                                        const float hv = __fdiv_rn(gv, 1.0f + __expf(-gv)) * uv;
                                        ep_h[r][feat] = isfinite(hv) ? hv : 0.0f;
                                    }
                                }
                            }
                        }
                    } else {
#pragma unroll
                        for (int n = 0; n < 4; ++n) {
                            const int r_base = tw * 32 + n * 8 + 2 * tig_m;
#pragma unroll
                            for (int c = 0; c < 2; ++c) {
                                const int r = r_base + c;
                                if (r < p_nrows) {
                                    const float gv = acc[n][c];
                                    const float uv = acc[n][2 + c];
                                    const float hv = __fdiv_rn(gv, 1.0f + __expf(-gv)) * uv;
                                    ep_h[r][feat] = isfinite(hv) ? hv : 0.0f;
                                }
                            }
                        }
                    }
                    __syncthreads();
                    for (int r = warp0; r < p_nrows; r += 8) {
                        const float v = ep_h[r][lane0];
                        float am = fabsf(v);
#pragma unroll
                        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, o));
                        const float inv = (am > 0.0f && isfinite(am)) ? __fdiv_rn(127.0f, am) : 0.0f;
                        const int q = (inv != 0.0f) ? max(-127, min(127, __float2int_rn(v * inv))) : 0;
                        uint8_t* const hblk = out + static_cast<size_t>(row0 + p_row0 + r) * kHRowBytes +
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
                }
            } else {
                // Stream Down epilogue in two 64-token passes (ep_d[64][68] = 17,408 B).
                float (*ep_d)[68] = reinterpret_cast<float (*)[68]>(w_raw_base);
                const int col0 = ww * 16 + g_m;
                const int col1 = col0 + 8;
                const int col_base = fb * 64;
                const int n_ep_passes = is_b0 ? 2 : 1;
#pragma unroll 1
                for (int ep_p = 0; ep_p < n_ep_passes; ++ep_p) {
                    const int p_row0 = ep_p * 64;
                    const int p_nrows = min(64, nrows - p_row0);
                    if (p_nrows <= 0) break;
                    if (is_b0) {
                        if (tw == ep_p) {
#pragma unroll
                            for (int n = 0; n < 8; ++n) {
                                const int r_base = n * 8 + 2 * tig_m;
#pragma unroll
                                for (int c = 0; c < 2; ++c) {
                                    const int r = r_base + c;
                                    if (r < p_nrows) {
                                        ep_d[r][col0] = acc[n][c];
                                        ep_d[r][col1] = acc[n][2 + c];
                                    }
                                }
                            }
                        }
                    } else {
#pragma unroll
                        for (int n = 0; n < 4; ++n) {
                            const int r_base = tw * 32 + n * 8 + 2 * tig_m;
#pragma unroll
                            for (int c = 0; c < 2; ++c) {
                                const int r = r_base + c;
                                if (r < p_nrows) {
                                    ep_d[r][col0] = acc[n][c];
                                    ep_d[r][col1] = acc[n][2 + c];
                                }
                            }
                        }
                    }
                    __syncthreads();
                    if constexpr (!DM16) {
                        float* const dm_f = reinterpret_cast<float*>(out);
#pragma unroll 1
                        for (int r = warp0; r < p_nrows; r += 8) {
                            if (lane0 < 16) {
                                const int c4 = lane0 * 4;
                                float4 v = make_float4(ep_d[r][c4 + 0], ep_d[r][c4 + 1], ep_d[r][c4 + 2], ep_d[r][c4 + 3]);
                                *reinterpret_cast<float4*>(dm_f + static_cast<size_t>(row0 + p_row0 + r) * kEmbd + col_base + c4) = v;
                            }
                        }
                    } else {
                        auto pack_h2 = [](float a, float b_v) -> uint32_t {
                            const float ca = isfinite(a) ? fminf(fmaxf(a, -65504.0f), 65504.0f) : 0.0f;
                            const float cb = isfinite(b_v) ? fminf(fmaxf(b_v, -65504.0f), 65504.0f) : 0.0f;
                            const __half2 h = __halves2half2(__float2half_rn(ca), __float2half_rn(cb));
                            return *reinterpret_cast<const uint32_t*>(&h);
                        };
                        uint16_t* const dm_h = reinterpret_cast<uint16_t*>(out);
                        const int r_lane = tid0 >> 3;
                        const int c8 = (tid0 & 7) << 3;
#pragma unroll
                        for (int r = r_lane; r < p_nrows; r += 32) {
                            const uint4 v128 = make_uint4(
                                pack_h2(ep_d[r][c8 + 0], ep_d[r][c8 + 1]),
                                pack_h2(ep_d[r][c8 + 2], ep_d[r][c8 + 3]),
                                pack_h2(ep_d[r][c8 + 4], ep_d[r][c8 + 5]),
                                pack_h2(ep_d[r][c8 + 6], ep_d[r][c8 + 7]));
                            *reinterpret_cast<uint4*>(dm_h + static_cast<size_t>(row0 + p_row0 + r) * kEmbd + col_base + c8) = v128;
                        }
                    }
                    __syncthreads();
                }
            }
        } else {
            // ---- Bucket 2 (BM=64, BN=32, 4W x 2T split-K over K=128 -> 0% idle warps) ----
            // tw=0 processes j64 = 0, 1 (K_lo); tw=1 processes j64 = 2, 3 (K_hi) on the SAME W_raw[w_cur]
            constexpr int kNStepsB2 = kNSteps / 2;  // 16 (GU) or 4 (Down)
            load_w_raw_sb_all(0, 0);
            load_act_b2_pair(0, 0, 0);
            ksv4_cp_commit();

#pragma unroll 1
            for (int s2 = 0; s2 < kNStepsB2; ++s2) {
                const int sb = s2 >> 1;
                const int jl = s2 & 1;
                const int w_cur = sb & 1;
                const int cur_slot = s2 & 1;
                const int nxt_slot = cur_slot ^ 1;

                ksv4_cp_wait<0>();
                __syncthreads();
                if (jl == 0) fixup_w_raw_edge(sb, w_cur);

                if (s2 + 1 < kNStepsB2) {
                    load_act_b2_pair((s2 + 1) >> 1, (s2 + 1) & 1, nxt_slot);
                }
                if (sb + 1 < kNSB) {
                    if (jl == 0) {
                        load_w_raw_sb_slice(sb + 1, w_cur ^ 1, 0);
                        if constexpr (kWIters == 3) {
                            load_w_raw_sb_slice(sb + 1, w_cur ^ 1, 1);
                        }
                    } else {
                        load_w_raw_sb_slice(sb + 1, w_cur ^ 1, kWIters - 1);
                    }
                }
                ksv4_cp_commit();

                compute_q2_s16(cur_slot, false, true);
                compute_step(sb, tw * 2 + jl, jl == 0, w_cur, cur_slot, false);
                __syncthreads();
            }
            ksv4_cp_wait<0>();
            __syncthreads();

            // Reduce tw=0 (K_lo) + tw=1 (K_hi) via ep_b2[2][32][68] (17,408 B <= 32,768 B, never overlaps pair_ps).
            float (*ep_b2)[32][68] = reinterpret_cast<float (*)[32][68]>(w_raw_base);
            if constexpr (GU) {
                const int feat = ww * 8 + g_m;  // 0..31 (gate at feat, up at 32+feat)
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const int r_base = n * 8 + 2 * tig_m;
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int r = r_base + c;
                        if (r < nrows) {
                            ep_b2[tw][r][feat]      = acc[n][c];
                            ep_b2[tw][r][32 + feat] = acc[n][2 + c];
                        }
                    }
                }
                __syncthreads();

                constexpr size_t kHRowBytes = static_cast<size_t>(kFF / 64) * static_cast<size_t>(kActBlockBytes);
                const int fb64 = fb >> 1;
                const int half = fb & 1;
                for (int r = warp0; r < nrows; r += 8) {
                    const float gv = ep_b2[0][r][lane0]      + ep_b2[1][r][lane0];
                    const float uv = ep_b2[0][r][32 + lane0] + ep_b2[1][r][32 + lane0];
                    const float hv_raw = __fdiv_rn(gv, 1.0f + __expf(-gv)) * uv;
                    const float v = isfinite(hv_raw) ? hv_raw : 0.0f;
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
                const int col0 = ww * 16 + g_m;
                const int col1 = col0 + 8;
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const int r_base = n * 8 + 2 * tig_m;
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int r = r_base + c;
                        if (r < nrows) {
                            ep_b2[tw][r][col0] = acc[n][c];
                            ep_b2[tw][r][col1] = acc[n][2 + c];
                        }
                    }
                }
                __syncthreads();

                const int col_base = fb * 64;
                if constexpr (!DM16) {
                    float* const dm_f = reinterpret_cast<float*>(out);
#pragma unroll 1
                    for (int r = warp0; r < nrows; r += 8) {
                        if (lane0 < 16) {
                            const int c4 = lane0 * 4;
                            float4 v = make_float4(
                                ep_b2[0][r][c4 + 0] + ep_b2[1][r][c4 + 0],
                                ep_b2[0][r][c4 + 1] + ep_b2[1][r][c4 + 1],
                                ep_b2[0][r][c4 + 2] + ep_b2[1][r][c4 + 2],
                                ep_b2[0][r][c4 + 3] + ep_b2[1][r][c4 + 3]);
                            *reinterpret_cast<float4*>(dm_f + static_cast<size_t>(row0 + r) * kEmbd + col_base + c4) = v;
                        }
                    }
                } else {
                    auto pack_h2 = [](float a, float b_v) -> uint32_t {
                        const float ca = isfinite(a) ? fminf(fmaxf(a, -65504.0f), 65504.0f) : 0.0f;
                        const float cb = isfinite(b_v) ? fminf(fmaxf(b_v, -65504.0f), 65504.0f) : 0.0f;
                        const __half2 h = __halves2half2(__float2half_rn(ca), __float2half_rn(cb));
                        return *reinterpret_cast<const uint32_t*>(&h);
                    };
                    uint16_t* const dm_h = reinterpret_cast<uint16_t*>(out);
                    const int r_lane = tid0 >> 3;
                    const int c8 = (tid0 & 7) << 3;
                    if (r_lane < nrows) {
                        const uint4 v128 = make_uint4(
                            pack_h2(ep_b2[0][r_lane][c8 + 0] + ep_b2[1][r_lane][c8 + 0],
                                    ep_b2[0][r_lane][c8 + 1] + ep_b2[1][r_lane][c8 + 1]),
                            pack_h2(ep_b2[0][r_lane][c8 + 2] + ep_b2[1][r_lane][c8 + 2],
                                    ep_b2[0][r_lane][c8 + 3] + ep_b2[1][r_lane][c8 + 3]),
                            pack_h2(ep_b2[0][r_lane][c8 + 4] + ep_b2[1][r_lane][c8 + 4],
                                    ep_b2[0][r_lane][c8 + 5] + ep_b2[1][r_lane][c8 + 5]),
                            pack_h2(ep_b2[0][r_lane][c8 + 6] + ep_b2[1][r_lane][c8 + 6],
                                    ep_b2[0][r_lane][c8 + 7] + ep_b2[1][r_lane][c8 + 7]));
                        *reinterpret_cast<uint4*>(dm_h + static_cast<size_t>(row0 + r_lane) * kEmbd + col_base + c8) = v128;
                    }
                }
                __syncthreads();
            }
        }
    }
#else
    (void) b; (void) g; (void) off; (void) act_in; (void) src; (void) out; (void) work_ctr;
#endif
}

struct Ksv4DevState {
    bool inited = false;
    bool sm80_ok = false;
    int sms = 0;
    int cc = 0;
    int occ_iq4 = 0;
    int occ_q4k = 0;
    int occ_q3k = 0;
    int occ_q2k = 0;
};

struct Ksv4WorkStreamRing {
    uintptr_t   stream_key      = 0u;
    uint32_t*   base            = nullptr;  // kWorkCtrRingSlots x 4 u32 (8 KiB/stream, 16B-stride slots)
    uint32_t    cursor          = 0u;
    uint64_t    last_use        = 0u;
    cudaEvent_t done_ev         = nullptr;
    int         active_launches = 0;        // prevents LRU recycling between acquire and event record
    bool        pinned_capture  = false;
};

constexpr uint32_t kKsv4CapRingSlots = 1024u;
constexpr uint32_t kKsv4CapRingMask  = kKsv4CapRingSlots - 1u;

struct Ksv4WorkDevTable {
    std::mutex         mu;
    uint64_t           tick = 0u;
    Ksv4WorkStreamRing slots[kKsv4MaxStreams]{};
    // Pre-allocated capture-safe work-counter ring (1024 x 16B = 16 KiB/dev), disjoint from
    // eager stream slots so CUDA Graph capture on a fresh stream succeeds with zero cudaMalloc,
    // zero cudaEvent*, and zero aliasing against eager streams.
    uint32_t*          cap_base   = nullptr;
    uint32_t           cap_cursor = 0u;
};

Ksv4WorkDevTable& ksv4_work_dev_table(int dev) noexcept {
    static Ksv4WorkDevTable tables[kKsv4MaxDevs];
    return tables[dev];
}

void ensure_ksv4_cap_ring_locked(Ksv4WorkDevTable& tbl) noexcept {
    if (tbl.cap_base != nullptr) return;
    uint32_t* p = nullptr;
    if (cudaMalloc(&p, static_cast<size_t>(kKsv4CapRingSlots) * 4u * sizeof(uint32_t)) == cudaSuccess &&
        p != nullptr) {
        tbl.cap_base = p;
    } else {
        (void) cudaGetLastError();
    }
}

bool ksv4_stream_is_capturing(cudaStream_t s, bool& capturing_out) noexcept {
    capturing_out = false;
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cap_st) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;  // query error -> caller must fail closed
    }
    capturing_out = (cap_st != cudaStreamCaptureStatusNone);
    return true;
}

int ksv4_occ_for(const Ksv4DevState& d, int wt) noexcept {
    switch (wt) {
        case T_IQ4_XS: return d.occ_iq4;
        case T_Q4_K:   return d.occ_q4k;
        case T_Q3_K:   return d.occ_q3k;
        case T_Q2_K:   return d.occ_q2k;
        default:       return 0;
    }
}

Ksv4DevState& get_ksv4_dev_state_mut(int& dev_out, cudaStream_t s = nullptr) noexcept {
    static std::mutex mu;
    static std::atomic<bool> inited[kKsv4MaxDevs]{};
    static Ksv4DevState states[kKsv4MaxDevs];
    static Ksv4DevState kEmpty{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kKsv4MaxDevs) {
        (void) cudaGetLastError();
        dev_out = -1;
        return kEmpty;
    }
    dev_out = dev;
    if (inited[dev].load(std::memory_order_acquire)) return states[dev];
    std::lock_guard<std::mutex> lk(mu);
    if (inited[dev].load(std::memory_order_relaxed)) return states[dev];

    bool cap = false;
    if (!ksv4_stream_is_capturing(s, cap) || cap) {
        return kEmpty;  // fail closed without caching during capture so post-capture init succeeds
    }

    Ksv4DevState st{};
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
        (prop.major * 10 + prop.minor) >= 80 && prop.multiProcessorCount > 0) {
        st.sms = prop.multiProcessorCount;
        st.cc = prop.major * 10 + prop.minor;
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
            constexpr size_t sm = ksv4_smem_bytes<WT>();
            const int o_gu = prep(moe_prefill_kscalar_v4_kernel<WT, true, false>, sm);
            const int o_dn = prep(moe_prefill_kscalar_v4_kernel<WT, false, false>, sm);
            const int o_dh = prep(moe_prefill_kscalar_v4_kernel<WT, false, true>, sm);
            return std::min(o_gu, std::min(o_dn, o_dh));
        };
        st.occ_iq4 = prep_wt(std::integral_constant<int, T_IQ4_XS>{});
        st.occ_q4k = prep_wt(std::integral_constant<int, T_Q4_K>{});
        st.occ_q3k = prep_wt(std::integral_constant<int, T_Q3_K>{});
        st.occ_q2k = prep_wt(std::integral_constant<int, T_Q2_K>{});
        st.sm80_ok = (st.occ_iq4 > 0 && st.occ_q4k > 0 && st.occ_q3k > 0 && st.occ_q2k > 0);
        if (st.sm80_ok) {
            Ksv4WorkDevTable& tbl = ksv4_work_dev_table(dev);
            std::lock_guard<std::mutex> tbl_lk(tbl.mu);
            ensure_ksv4_cap_ring_locked(tbl);
        }
    } else {
        (void) cudaGetLastError();
    }
    st.inited = true;
    states[dev] = st;
    inited[dev].store(true, std::memory_order_release);
    return states[dev];
}

uint32_t* next_ksv4_work_ctr(int dev, cudaStream_t s, int& slot_idx_out, bool& capturing_out) noexcept {
    slot_idx_out  = -1;
    capturing_out = false;
    if (dev < 0 || dev >= kKsv4MaxDevs) return nullptr;
    if (!ksv4_stream_is_capturing(s, capturing_out)) return nullptr;  // fail closed on query error

    const uintptr_t key = reinterpret_cast<uintptr_t>(s) + 1u;
    Ksv4WorkDevTable& tbl = ksv4_work_dev_table(dev);
    std::lock_guard<std::mutex> lk(tbl.mu);

    int found = -1;
    for (int i = 0; i < kKsv4MaxStreams; ++i) {
        if (tbl.slots[i].stream_key == key && tbl.slots[i].base != nullptr) {
            found = i;
            break;
        }
    }

    if (found < 0) {
        // During active CUDA Graph capture on a fresh stream, NEVER cudaMalloc or create/record events.
        // Serve a disjoint slot from the pre-allocated capture-safe ring pool instead.
        if (capturing_out) {
            if (tbl.cap_base == nullptr) return nullptr;  // fail closed if pre-alloc unavailable
            const uint32_t idx = (tbl.cap_cursor++) & kKsv4CapRingMask;
            uint32_t* ctr = tbl.cap_base + static_cast<size_t>(idx) * 4u;
            if (cudaMemsetAsync(ctr, 0, sizeof(uint32_t), s) != cudaSuccess) {
                (void) cudaGetLastError();
                return nullptr;
            }
            // slot_idx_out remains -1 (capture-pool slot: never LRU-recycled, no done_ev).
            return ctr;
        }

        int empty_idx = -1;
        for (int i = 0; i < kKsv4MaxStreams; ++i) {
            if (tbl.slots[i].stream_key == 0u) {
                empty_idx = i;
                break;
            }
        }

        int prev_dev = -1;
        const bool had_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
        const bool restore_dev = had_prev && (prev_dev != dev);
        if (restore_dev && cudaSetDevice(dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return nullptr;
        }
        struct DevRestorer {
            int prev = -1;
            bool restore = false;
            ~DevRestorer() noexcept { if (restore) (void) cudaSetDevice(prev); }
        } dev_guard{prev_dev, restore_dev};

        ensure_ksv4_cap_ring_locked(tbl);

        if (empty_idx >= 0) {
            auto& sl = tbl.slots[empty_idx];
            if (sl.base == nullptr) {
                uint32_t* p = nullptr;
                if (cudaMalloc(&p, static_cast<size_t>(kWorkCtrRingSlots) * 4u * sizeof(uint32_t)) != cudaSuccess ||
                    p == nullptr) {
                    (void) cudaGetLastError();
                    return nullptr;
                }
                sl.base = p;
            }
            if (sl.done_ev == nullptr) {
                if (cudaEventCreateWithFlags(&sl.done_ev, cudaEventDisableTiming) != cudaSuccess) {
                    (void) cudaGetLastError();
                    sl.done_ev = nullptr;
                }
            }
            sl.stream_key     = key;
            sl.cursor         = 0u;
            sl.pinned_capture = false;
            found             = empty_idx;
        } else {
            // Recycle LRU non-captured stream slot whose owned done_ev is idle.
            int lru_idx = -1;
            uint64_t lru_tick = ~uint64_t(0u);
            for (int i = 0; i < kKsv4MaxStreams; ++i) {
                const auto& sl = tbl.slots[i];
                if (sl.base == nullptr || sl.pinned_capture || sl.active_launches > 0 || sl.done_ev == nullptr) continue;
                const cudaError_t qe = cudaEventQuery(sl.done_ev);
                if (qe == cudaSuccess) {
                    if (sl.last_use < lru_tick) {
                        lru_tick = sl.last_use;
                        lru_idx  = i;
                    }
                } else if (qe != cudaErrorNotReady) {
                    (void) cudaGetLastError();
                }
            }
            if (lru_idx < 0) return nullptr;  // all 16 streams busy or capture-pinned -> fail closed
            auto& sl      = tbl.slots[lru_idx];
            sl.stream_key = key;
            sl.cursor     = 0u;
            found         = lru_idx;
        }
    }

    auto& sl = tbl.slots[found];
    if (capturing_out) sl.pinned_capture = true;
    sl.last_use = ++tbl.tick;
    const uint32_t idx = (sl.cursor++) & kWorkCtrRingMask;
    uint32_t* ctr = sl.base + static_cast<size_t>(idx) * 4u;
    // Always zero atomic work-stealer via cudaMemsetAsync (native CUDA Graph node).
    if (cudaMemsetAsync(ctr, 0, sizeof(uint32_t), s) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    ++sl.active_launches;
    slot_idx_out = found;
    return ctr;
}

void release_ksv4_work_ring_slot(int dev, int slot_idx, cudaStream_t s, bool capturing) noexcept {
    if (dev < 0 || dev >= kKsv4MaxDevs ||
        slot_idx < 0 || slot_idx >= kKsv4MaxStreams) {
        return;
    }
    Ksv4WorkDevTable& tbl = ksv4_work_dev_table(dev);
    std::lock_guard<std::mutex> lk(tbl.mu);
    auto& sl = tbl.slots[slot_idx];
    // Always record done_ev outside capture (cudaMemsetAsync already touched this slot even on launch error).
    if (!capturing && sl.done_ev != nullptr) {
        if (cudaEventRecord(sl.done_ev, s) != cudaSuccess) {
            (void) cudaGetLastError();
            // Never leave a stale signaled event that could allow premature LRU reclaim.
            (void) cudaEventDestroy(sl.done_ev);
            (void) cudaGetLastError();
            sl.done_ev = nullptr;
        }
    }
    if (sl.active_launches > 0) --sl.active_launches;
}

struct ScopedKsv4RingSlot {
    int dev = -1;
    int slot_idx = -1;
    cudaStream_t stream = nullptr;
    bool capturing = false;

    ~ScopedKsv4RingSlot() noexcept {
        if (slot_idx >= 0) {
            release_ksv4_work_ring_slot(dev, slot_idx, stream, capturing);
        }
    }
};

void log_ksv4_active_once(const Ksv4DevState& d, int gu_type, int d_type, bool dm16) noexcept {
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        int dev = 0;
        (void) cudaGetDevice(&dev);
        std::fprintf(stderr,
                     "[strata-agx] moe_kscalar_v4: active (dev=%d, cc=%d, gu=%d, d=%d, dm16=%d, sms=%d, "
                     "occ_iq4=%d, occ_q4k=%d, occ_q3k=%d, occ_q2k=%d, 3-bucket BN=128/64/32 splitK)\n",
                     dev, d.cc, gu_type, d_type, dm16 ? 1 : 0,
                     d.sms, d.occ_iq4, d.occ_q4k, d.occ_q3k, d.occ_q2k);
    }
}

bool blobs_aligned_for_ksv4(const uint8_t* const* blobs, int n_exp, int wt, bool is_gu,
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

bool moe_prefill_kscalar_v4_supported_agx(int gu_type, int d_type, bool force_enable) noexcept {
    if (!force_enable && !moe_kqp_marlin_env().pf_moe_kscalar_v3_mode) return false;
    if (!force_enable && moe_kqp_marlin_env().pf_moe_kscalar_v3_mode < 3) return false;
    if (!ksv4_type_ok(gu_type) || !ksv4_type_ok(d_type)) return false;
    int dev = -1;
    return get_ksv4_dev_state_mut(dev).sm80_ok;
}

bool try_moe_prefill_kscalar_v4_gu_stage_agx(const AgxMoeNativeArgs& args) noexcept {
    if (!ksv4_type_ok(args.gu_type)) return false;
    if (args.e1 <= args.e0 || (args.e1 - args.e0) > kBatchCap || args.n_rows <= 0) return false;
    if (!args.blobs || !args.off || !args.xa || !args.src || !args.ha) return false;
    const int n_exp = args.e1 - args.e0;
    if (!blobs_aligned_for_ksv4(args.blobs, n_exp, args.gu_type, true,
                                args.gu_row, args.d_row, args.up_off, args.down_off)) {
        return false;
    }
    const cudaStream_t s = static_cast<cudaStream_t>(args.stream);
    int dev = -1;
    const Ksv4DevState& d = get_ksv4_dev_state_mut(dev, s);
    if (!d.sm80_ok) return false;
    log_ksv4_active_once(d, args.gu_type, args.d_type, args.dm16_want);

    int slot_idx = -1;
    bool capturing = false;
    uint32_t* ctr = next_ksv4_work_ctr(dev, s, slot_idx, capturing);
    if (!ctr) return false;
    ScopedKsv4RingSlot slot_guard{dev, slot_idx, s, capturing};

    Ksv4BlobBatch b{};
    b.e0 = args.e0;
    b.e1 = args.e1;
    for (int i = 0; i < n_exp; ++i) b.blob[i] = args.blobs[i];
    const Ksv4GeomParam g{args.gu_row, args.d_row, args.up_off, args.down_off};
    const int64_t upper_tiles = (args.n_rows + 127) / 128 + n_exp;
    const int occ = ksv4_occ_for(d, args.gu_type);
    const unsigned grid = static_cast<unsigned>(
        std::min<int64_t>(upper_tiles * (kFF / 32), static_cast<int64_t>(d.sms) * occ));
    if (grid == 0) return false;

    switch (args.gu_type) {
        case T_IQ4_XS:
            moe_prefill_kscalar_v4_kernel<T_IQ4_XS, true, false>
                <<<grid, 256u, ksv4_smem_bytes<T_IQ4_XS>(), s>>>(
                    b, g, args.off, static_cast<const uint8_t*>(args.xa), args.src,
                    static_cast<uint8_t*>(args.ha), ctr);
            break;
        case T_Q4_K:
            moe_prefill_kscalar_v4_kernel<T_Q4_K, true, false>
                <<<grid, 256u, ksv4_smem_bytes<T_Q4_K>(), s>>>(
                    b, g, args.off, static_cast<const uint8_t*>(args.xa), args.src,
                    static_cast<uint8_t*>(args.ha), ctr);
            break;
        case T_Q3_K:
            moe_prefill_kscalar_v4_kernel<T_Q3_K, true, false>
                <<<grid, 256u, ksv4_smem_bytes<T_Q3_K>(), s>>>(
                    b, g, args.off, static_cast<const uint8_t*>(args.xa), args.src,
                    static_cast<uint8_t*>(args.ha), ctr);
            break;
        case T_Q2_K:
            moe_prefill_kscalar_v4_kernel<T_Q2_K, true, false>
                <<<grid, 256u, ksv4_smem_bytes<T_Q2_K>(), s>>>(
                    b, g, args.off, static_cast<const uint8_t*>(args.xa), args.src,
                    static_cast<uint8_t*>(args.ha), ctr);
            break;
        default:
            return false;
    }
    if (cudaGetLastError() != cudaSuccess) return false;
    return true;
}

bool try_moe_prefill_kscalar_v4_down_stage_agx(const AgxMoeNativeArgs& args, bool use_dm16) noexcept {
    if (!ksv4_type_ok(args.d_type)) return false;
    if (args.e1 <= args.e0 || (args.e1 - args.e0) > kBatchCap || args.n_rows <= 0) return false;
    if (!args.blobs || !args.off || !args.ha || !args.src || !args.dm) return false;
    const int n_exp = args.e1 - args.e0;
    if (!blobs_aligned_for_ksv4(args.blobs, n_exp, args.d_type, false,
                                args.gu_row, args.d_row, args.up_off, args.down_off)) {
        return false;
    }
    const cudaStream_t s = static_cast<cudaStream_t>(args.stream);
    int dev = -1;
    const Ksv4DevState& d = get_ksv4_dev_state_mut(dev, s);
    if (!d.sm80_ok) return false;
    // Guard: never allow DM16 on sm_86.
    const bool eff_dm16 = use_dm16 && (d.cc >= 89);
    log_ksv4_active_once(d, args.gu_type, args.d_type, eff_dm16);

    int slot_idx = -1;
    bool capturing = false;
    uint32_t* ctr = next_ksv4_work_ctr(dev, s, slot_idx, capturing);
    if (!ctr) return false;
    ScopedKsv4RingSlot slot_guard{dev, slot_idx, s, capturing};

    Ksv4BlobBatch b{};
    b.e0 = args.e0;
    b.e1 = args.e1;
    for (int i = 0; i < n_exp; ++i) b.blob[i] = args.blobs[i];
    const Ksv4GeomParam g{args.gu_row, args.d_row, args.up_off, args.down_off};
    const int64_t upper_tiles = (args.n_rows + 127) / 128 + n_exp;
    const int occ = ksv4_occ_for(d, args.d_type);
    const unsigned grid = static_cast<unsigned>(
        std::min<int64_t>(upper_tiles * (kEmbd / 64), static_cast<int64_t>(d.sms) * occ));
    if (grid == 0) return false;

    auto launch_down = [&](auto tag) {
        constexpr int WT = decltype(tag)::value;
        if (eff_dm16) {
            moe_prefill_kscalar_v4_kernel<WT, false, true>
                <<<grid, 256u, ksv4_smem_bytes<WT>(), s>>>(
                    b, g, args.off, static_cast<const uint8_t*>(args.ha), args.src,
                    reinterpret_cast<uint8_t*>(args.dm), ctr);
        } else {
            moe_prefill_kscalar_v4_kernel<WT, false, false>
                <<<grid, 256u, ksv4_smem_bytes<WT>(), s>>>(
                    b, g, args.off, static_cast<const uint8_t*>(args.ha), args.src,
                    reinterpret_cast<uint8_t*>(args.dm), ctr);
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
    return true;
}

bool try_moe_prefill_kscalar_v4_native_agx(const AgxMoeNativeArgs& args, bool force_enable) noexcept {
    if (!force_enable && moe_kqp_marlin_env().pf_moe_kscalar_v3_mode < 3) return false;
    if (args.down_rot || !ksv4_type_ok(args.gu_type) || !ksv4_type_ok(args.d_type)) return false;
    if (args.e1 <= args.e0 || (args.e1 - args.e0) > kBatchCap || args.n_rows <= 0) return false;
    if (!args.blobs || !args.off || !args.xa || !args.src || !args.ha || !args.dm) return false;
    const int n_exp = args.e1 - args.e0;
    if (!blobs_aligned_for_ksv4(args.blobs, n_exp, args.gu_type, true,
                                args.gu_row, args.d_row, args.up_off, args.down_off) ||
        !blobs_aligned_for_ksv4(args.blobs, n_exp, args.d_type, false,
                                args.gu_row, args.d_row, args.up_off, args.down_off)) {
        return false;
    }

    int dev = -1;
    const Ksv4DevState& d = get_ksv4_dev_state_mut(dev, static_cast<cudaStream_t>(args.stream));
    if (!d.sm80_ok) return false;
    const bool sm89_ok = (d.cc >= 89);
    const int64_t dm16_min_rows = prefill_env().pf_dm16_min_t *
                                  static_cast<int64_t>(strata::core::kCompiledGeometry.n_expert_used);
    const bool use_dm16 = sm89_ok && args.dm16_want && (args.n_rows >= dm16_min_rows);

    if (!try_moe_prefill_kscalar_v4_gu_stage_agx(args)) return false;
    if (!try_moe_prefill_kscalar_v4_down_stage_agx(args, use_dm16)) return false;
    if (args.dm16_used != nullptr) *args.dm16_used = use_dm16;
    return true;
}

}  // namespace strata::agx::cuda
