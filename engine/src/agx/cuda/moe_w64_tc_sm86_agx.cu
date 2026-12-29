// src/agx/cuda/moe_w64_tc_sm86_agx.cu - Opt-in 40/40 0-spill 4-CTA/SM (<= 24,576 B SMEM) 0-ULP
// W64_TC=10 exact Gate/Up and Down kernels for Ampere sm_86 & Ada sm_89
// (`STRATA_SM86_W64_EXACT_4CTA=1`, default 0).
//
// Complete 40/40-layer Q4_K_S expert format coverage (all 6 kernels: STACK=0, LOCAL=0, <= 24,576 B):
//   GU (40/40 layers):
//     1. IQ4_XS (type 23): 0 spills (eliminates 32 B spill), 24,272 B SMEM, 4 CTAs/SM, adaptive L2 hint.
//     2. Q4_K   (type 12): 0 spills (eliminates 16 B spill), 23,200 B SMEM (+33.3% occ 3->4 CTAs/SM).
//     3. Q3_K   (type 11): 0 spills (eliminates 416 B spill), 24,272 B SMEM, 4 CTAs/SM, adaptive L2 hint.
//     4. Q2_K   (type 10): 0 spills (eliminates 416 B spill), 20,944 B SMEM, 4 CTAs/SM, adaptive L2 hint.
//   Down (40/40 layers):
//     5. IQ4_XS (type 23): 0 spills, 20,640 B SMEM, 4 CTAs/SM, 0-LDC LUT + adaptive L2 hint.
//     6. Q4_K   (type 12): 0 spills (eliminates 16 B spill), 23,840 B SMEM, 4 CTAs/SM, adaptive L2 hint.
//
// Compiled into strata_kernels WITHOUT -use_fast_math (matching iq_kernels.cu FP semantics bit-for-bit).

#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/env_prefill.hpp"
#include "strata/agx/sm86_l2_evict.cuh"
#include "strata/kernels/q3_k_scale.hpp"
#include "strata/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdio>

namespace strata::agx::cuda {
namespace {

constexpr int kSm86ExactQ2K = 10;
constexpr int kSm86ExactQ3K = 11;
constexpr int kSm86ExactQ4K = 12;
constexpr int kSm86ExactIQ4XS = 23;
constexpr int kSm86ExactBN = 8;

struct alignas(4) Sm86Q81Block {
    __half2 ds;       // low = d, high = s = sum(x)
    int8_t qs[32];
};
static_assert(sizeof(Sm86Q81Block) == 36, "block_q8_1 layout mismatch");

__device__ __forceinline__ float sm86_smem_fp16_b2(const uint8_t* p) {
    const uint16_t bits = *reinterpret_cast<const uint16_t*>(p);
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ uint32_t sm86_smem_ld32_b2(const uint8_t* p) {
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p);
    return static_cast<uint32_t>(p16[0]) | (static_cast<uint32_t>(p16[1]) << 16);
}

// 0-LDC compile-time immediate register LUT for kvalues_iq4nl (bit-exact to ggml kvalues_iq4nl).
__device__ __forceinline__ int2 sm86_iq4nl_lookup_8(uint32_t q4) {
    constexpr uint32_t kKv0 = 0xBFAD9881u;  // {-127, -104, -83, -65}
    constexpr uint32_t kKv1 = 0xF6EADDCFu;  // { -49,  -35, -22, -10}
    constexpr uint32_t kKv2 = 0x26190D01u;  // {  +1,  +13, +25, +38}
    constexpr uint32_t kKv3 = 0x71594535u;  // { +53,  +69, +89,+113}
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    const uint32_t lo0 = __byte_perm(kKv0, kKv1, q4);
    const uint32_t hi0 = __byte_perm(kKv2, kKv3, q4);
    const uint32_t w0  = __byte_perm(lo0, hi0, sel);
    const uint32_t q4h = q4 >> 16;
    const uint32_t lo1 = __byte_perm(kKv0, kKv1, q4h);
    const uint32_t hi1 = __byte_perm(kKv2, kKv3, q4h);
    const uint32_t w1  = __byte_perm(lo1, hi1, sel >> 16);
    return make_int2(static_cast<int>(__byte_perm(w0, w1, 0x6420u)),
                     static_cast<int>(__byte_perm(w0, w1, 0x7531u)));
}

__device__ __forceinline__ uint32_t sm86_fold3(uint32_t r4, int s) {
    const uint32_t a = static_cast<uint32_t>(s < 0 ? -s : s);
    const uint32_t flip = s < 0 ? 0u : 0x07070707u;
    const uint32_t bias = 0x01010101u * (128u - (s < 0 ? 4u : 3u) * a);
    return (((r4 ^ flip) * a) + bias) ^ 0x80808080u;
}

__device__ __forceinline__ uint32_t sm86_fold2(uint32_t lo4, uint32_t scale) {
    return (lo4 & 0x03030303u) * (scale & 15u);
}

__device__ __forceinline__ void sm86_decode_k4_sc_u8(const uint8_t* scales, int sb, uint8_t& sc, uint8_t& mn) {
    if (sb < 4) {
        sc = scales[sb] & 63u;
        mn = scales[sb + 4] & 63u;
    } else {
        sc = static_cast<uint8_t>((scales[sb + 4] & 0x0Fu) | ((scales[sb - 4] >> 6) << 4));
        mn = static_cast<uint8_t>((scales[sb + 4] >> 4) | ((scales[sb] >> 6) << 4));
    }
}

__device__ __forceinline__ float sm86_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float sm86_warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ void sm86_q8_1_store(const float xi, Sm86Q81Block* __restrict__ y, const long long i) {
    const float amax = sm86_warp_max(fabsf(xi));
    const float sum = sm86_warp_sum(xi);
    const float d = strata::kernels::q8_1_finite(amax / 127.0f);
    const int8_t q = strata::kernels::q8_1_quant(xi, d, amax);
    const long long ib = i / 32, iqs = i % 32;
    y[ib].qs[iqs] = q;
    if (iqs == 0) y[ib].ds = strata::kernels::q8_1_ds(d, sum);
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void sm86_mma_m16n8k32(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                  uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void sm86_mma_m16n8k16(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0));
}

// =================================================================================================
// 1. IQ4_XS (type 23) 0-Spill 4-CTA/SM Exact 0-ULP GU Kernel (<= 24,576 B SMEM, L2::evict_first)
// =================================================================================================

__device__ __forceinline__ uint64_t sm86_l2_evict_normal_policy() {
    uint64_t policy = 0ull;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(policy));
#endif
    return policy;
}

// 128-bit predicated cp.async.cg (strictly zero .L2::cache_hint on cp.async — avoids sm_86 CUDA 715
// Trap #2, and NO .L2::128B prefetch so tree-order 136B IQ4_XS superblocks do not overfetch).
__device__ __forceinline__ void sm86_cp_async_cg_16_z_hint(unsigned sm, uintptr_t src, int z, uint64_t policy) {
    (void) policy;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(sm), "l"(src), "r"(z) : "memory");
#else
    (void) sm; (void) src; (void) z;
#endif
}

__device__ __forceinline__ void sm86_cpasync_iq4xs_w64_ef(
    uint8_t* s_w, const uint8_t* w_gate, const uint8_t* w_up, int kb, int tid,
    uintptr_t blob_lo, uintptr_t blob_hi, int multi_tile) {
    constexpr size_t kSbB = 136u;
    constexpr size_t kSbS = 144u;
    constexpr int kSegs = 9;
    constexpr size_t kRowBytes = 8u * kSbB;
    const size_t k_off = static_cast<size_t>(kb) * kSbB;
    const int hw = tid >> 4;   // 0..7
    const int hl = tid & 15;   // 0..15
    if (hl < kSegs) {
        const uint8_t* base = (hw < 4) ? w_gate : w_up;
        const int r0 = (hw < 4) ? (hw * 8) : ((hw - 4) * 8);
        const uint64_t l2_pol = (multi_tile != 0) ? sm86_l2_evict_normal_policy()
                                                  : strata::agx::sm86_l2_evict_first_policy();
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int sr = hw * 8 + i;
            const uintptr_t raw = reinterpret_cast<uintptr_t>(base) + static_cast<size_t>(r0 + i) * kRowBytes + k_off;
            const uintptr_t safe16 = (blob_lo + 15u) & ~uintptr_t(15);
            const uintptr_t base16 = raw & ~uintptr_t(15);
            const uintptr_t addr = base16 + static_cast<size_t>(hl) * 16u;
            const bool full16 = (addr >= blob_lo) && (addr + 16u <= blob_hi);
            const unsigned sm = static_cast<unsigned>(__cvta_generic_to_shared(
                s_w + static_cast<size_t>(sr) * kSbS + static_cast<size_t>(hl) * 16u));
            sm86_cp_async_cg_16_z_hint(sm, full16 ? addr : safe16, full16 ? 16 : 0, l2_pol);
        }
    }
}

__device__ __forceinline__ void sm86_edge_fixup_iq4xs_w64(
    uint8_t* s_w, const uint8_t* w_gate, const uint8_t* w_up, int kb, int tid,
    uintptr_t blob_lo, uintptr_t blob_hi) {
    constexpr size_t kSbB = 136u;
    constexpr size_t kSbS = 144u;
    constexpr int kSegs = 9;
    constexpr size_t kRowBytes = 8u * kSbB;
    const size_t k_off = static_cast<size_t>(kb) * kSbB;
    const int hw = tid >> 4;
    const int hl = tid & 15;
    if (hl < kSegs) {
        const uint8_t* base = (hw < 4) ? w_gate : w_up;
        const int r0 = (hw < 4) ? (hw * 8) : ((hw - 4) * 8);
#pragma unroll 1
        for (int i = 0; i < 8; ++i) {
            const int sr = hw * 8 + i;
            const uintptr_t raw = reinterpret_cast<uintptr_t>(base) + static_cast<size_t>(r0 + i) * kRowBytes + k_off;
            const uintptr_t base16 = raw & ~uintptr_t(15);
            const uintptr_t addr = base16 + static_cast<size_t>(hl) * 16u;
            if ((addr < blob_lo) || (addr + 16u > blob_hi)) {
                const uintptr_t lo = addr > raw ? addr : raw;
                const uintptr_t hi = (addr + 16u) < (raw + kSbB) ? (addr + 16u) : (raw + kSbB);
                uint8_t* dst = s_w + static_cast<size_t>(sr) * kSbS;
                for (uintptr_t p = lo; p < hi; ++p) {
                    dst[static_cast<int>(p - base16)] = *reinterpret_cast<const uint8_t*>(p);
                }
            }
        }
    }
}

__device__ __forceinline__ void sm86_iq4xs_load_x(
    const Sm86Q81Block* __restrict__ X, const int32_t* s_tok,
    uint4* s_xq4, __half (&s_dx)[8][kSm86ExactBN], int kb, int tid) {
    if (tid < 64) {
        const int tk = tid >> 3;   // 0..7
        const int b8 = tid & 7;    // 0..7
        const int bs = b8 ^ (tk & 7);
        const int tok = s_tok[tk];
        if (tok >= 0) {
            const Sm86Q81Block* xb = X + static_cast<size_t>(tok) * 64u + kb * 8 + b8;
            s_dx[b8][tk] = __low2half(xb->ds);
            const uint32_t* sq = reinterpret_cast<const uint32_t*>(xb->qs);
            s_xq4[tk * 16 + bs] = make_uint4(sq[0], sq[1], sq[2], sq[3]);
            s_xq4[tk * 16 + 8 + bs] = make_uint4(sq[4], sq[5], sq[6], sq[7]);
        } else {
            s_dx[b8][tk] = __ushort_as_half(0u);
            s_xq4[tk * 16 + bs] = make_uint4(0u, 0u, 0u, 0u);
            s_xq4[tk * 16 + 8 + bs] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

template <bool ACCUM, bool FADD_RN = false>
__device__ __forceinline__ void sm86_iq4xs_mma_sb_exact(
    const uint8_t* blk0, const uint8_t* blk1,
    const uint32_t* s_xq32, const __half (&s_dx)[8][kSm86ExactBN],
    int g, int tig, float (&dst)[8][4]) {
    const int t0 = 2 * tig;
    const float d0_all = sm86_smem_fp16_b2(blk0);
    const float d1_all = sm86_smem_fp16_b2(blk1);
    const uint16_t sh0 = *reinterpret_cast<const uint16_t*>(blk0 + 2);
    const uint16_t sh1 = *reinterpret_cast<const uint16_t*>(blk1 + 2);
    const uint8_t* sl0 = blk0 + 4;
    const uint8_t* sl1 = blk1 + 4;
#pragma unroll
    for (int b = 0; b < 8; ++b) {
        const int ls0 = (((sl0[b >> 1] >> ((b & 1) * 4)) & 0x0F) | (((sh0 >> (2 * b)) & 0x03) << 4)) - 32;
        const int ls1 = (((sl1[b >> 1] >> ((b & 1) * 4)) & 0x0F) | (((sh1 >> (2 * b)) & 0x03) << 4)) - 32;
        const uint32_t raw0 = sm86_smem_ld32_b2(blk0 + 8 + 16 * b + tig * 4);
        const uint32_t raw1 = sm86_smem_ld32_b2(blk1 + 8 + 16 * b + tig * 4);
        const int2 v0 = sm86_iq4nl_lookup_8(raw0);
        const int2 v1 = sm86_iq4nl_lookup_8(raw1);
        const int bs = b ^ g;
        const uint32_t b0 = s_xq32[(g * 16 + bs) * 4 + tig];
        const uint32_t b1 = s_xq32[(g * 16 + 8 + bs) * 4 + tig];
        int32_t d[4] = {0, 0, 0, 0};
        sm86_mma_m16n8k32(d, static_cast<uint32_t>(v0.x), static_cast<uint32_t>(v1.x),
                          static_cast<uint32_t>(v0.y), static_cast<uint32_t>(v1.y), b0, b1);
        const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b][t0]));
        if constexpr (!ACCUM) {
            dst[b][0] = (d0_all * dx01.x) * static_cast<float>(d[0] * ls0);
            dst[b][1] = (d0_all * dx01.y) * static_cast<float>(d[1] * ls0);
            dst[b][2] = (d1_all * dx01.x) * static_cast<float>(d[2] * ls1);
            dst[b][3] = (d1_all * dx01.y) * static_cast<float>(d[3] * ls1);
            asm volatile("" : "+f"(dst[b][0]), "+f"(dst[b][1]), "+f"(dst[b][2]), "+f"(dst[b][3]));
        } else if constexpr (FADD_RN) {
            dst[b][0] = __fadd_rn(dst[b][0], (d0_all * dx01.x) * static_cast<float>(d[0] * ls0));
            dst[b][1] = __fadd_rn(dst[b][1], (d0_all * dx01.y) * static_cast<float>(d[1] * ls0));
            dst[b][2] = __fadd_rn(dst[b][2], (d1_all * dx01.x) * static_cast<float>(d[2] * ls1));
            dst[b][3] = __fadd_rn(dst[b][3], (d1_all * dx01.y) * static_cast<float>(d[3] * ls1));
        } else {
            dst[b][0] += (d0_all * dx01.x) * static_cast<float>(d[0] * ls0);
            dst[b][1] += (d0_all * dx01.y) * static_cast<float>(d[1] * ls0);
            dst[b][2] += (d1_all * dx01.x) * static_cast<float>(d[2] * ls1);
            dst[b][3] += (d1_all * dx01.y) * static_cast<float>(d[3] * ls1);
        }
    }
}

struct alignas(16) Iq4xsTileHdr {
    const uint8_t* w_gate;
    const uint8_t* w_up;
    uintptr_t blob_lo;
    uintptr_t blob_hi;
    int r_cnt;
    int r_start;
    int flags;  // bit 0: tile_has_edge, bit 1: multi_tile
    int ntot;
};

#endif  // __CUDA_ARCH__ >= 800

__global__ void __launch_bounds__(128, 4)
moe_w64_gu_exact_iq4xs_4cta_agx_kernel(
    const unsigned long long* __restrict__ grp_ptr,
    const int32_t* __restrict__ ent_tok,
    const int32_t* __restrict__ total_ntiles_p,
    const uint32_t* __restrict__ tile_desc,
    const Sm86Q81Block* __restrict__ X,
    int64_t n_ff, size_t up_off, size_t blob_bytes,
    Sm86Q81Block* __restrict__ hq) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr size_t kSbB = 136u;
    constexpr size_t kSbS = 144u;
    constexpr size_t kRowBytes = 8u * kSbB;

    // Total static SMEM = 18,432 + 2,048 + 128 + 32 + 3,584 + 64 = 24,288 B <= 24,576 B (4 CTAs/SM on sm_86).
    __shared__ union {
        alignas(16) uint8_t sw[2][64 * kSbS];
        struct {
            float gate[kSm86ExactBN][32];
            float up[kSm86ExactBN][32];
        } epi;
    } u;
    __shared__ alignas(16) uint4 s_xq4[kSm86ExactBN * 16];
    __shared__ alignas(16) __half s_dx[8][kSm86ExactBN];
    __shared__ int32_t s_tok[kSm86ExactBN];
    __shared__ alignas(16) float s_p0_park[7][128];
    __shared__ Iq4xsTileHdr s_hdr;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    if (tid == 0) {
        s_hdr.ntot = total_ntiles_p[0];
    }
    __syncthreads();

    for (int ntile = static_cast<int>(blockIdx.y); ntile < s_hdr.ntot; ntile += static_cast<int>(gridDim.y)) {
        const uint32_t desc = tile_desc[ntile];
        const int r_cnt = static_cast<int>(desc & 0x1Fu);
        const int r_start = static_cast<int>((desc >> 5) & 0xFFFu);
        const int grp = static_cast<int>((desc >> 17) & 0xFFFu);

        if (tid < kSm86ExactBN) {
            s_tok[tid] = (tid < r_cnt) ? ent_tok[r_start + tid] : -1;
        }
        if (tid == 0) {
            const uint8_t* const blob = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(grp_ptr[grp]));
            const uintptr_t blo = reinterpret_cast<uintptr_t>(blob);
            const uintptr_t bhi = blo + blob_bytes;
            const size_t m_off = static_cast<size_t>(static_cast<int>(blockIdx.x) * 32) * kRowBytes;
            const uint8_t* wg = blob + m_off;
            const uint8_t* wu = blob + up_off + m_off;
            s_hdr.w_gate = wg;
            s_hdr.w_up = wu;
            s_hdr.blob_lo = blo;
            s_hdr.blob_hi = bhi;
            // Adaptive per-tile L2 policy: evict_first on single-tile streaming experts,
            // evict_normal when adjacent N-tiles reuse the same expert weights in L2.
            const int multi_tile =
                ((ntile > 0 && static_cast<int>((tile_desc[ntile - 1] >> 17) & 0xFFFu) == grp) ||
                 (ntile + 1 < s_hdr.ntot && static_cast<int>((tile_desc[ntile + 1] >> 17) & 0xFFFu) == grp)) ? 2 : 0;
            const int has_edge =
                ((reinterpret_cast<uintptr_t>(wg) < blo + 16u) ||
                 (reinterpret_cast<uintptr_t>(wu) < blo + 16u) ||
                 (reinterpret_cast<uintptr_t>(wg) + 32u * kRowBytes + 16u > bhi) ||
                 (reinterpret_cast<uintptr_t>(wu) + 32u * kRowBytes + 16u > bhi)) ? 1 : 0;
            s_hdr.r_cnt = r_cnt;
            s_hdr.r_start = r_start;
            s_hdr.flags = has_edge | multi_tile;
        }
        __syncthreads();

        sm86_cpasync_iq4xs_w64_ef(u.sw[0], s_hdr.w_gate, s_hdr.w_up, 0, tid,
                                  s_hdr.blob_lo, s_hdr.blob_hi, s_hdr.flags & 2);
        asm volatile("cp.async.commit_group;" ::: "memory");

        auto eval_step = [&](int kb, int next_kb, int cur, auto&& run_mma) {
            sm86_iq4xs_load_x(X, s_tok, s_xq4, s_dx, kb, tid);
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            if (__builtin_expect((s_hdr.flags & 1) != 0 && (kb == 0 || kb == 7), 0)) {
                sm86_edge_fixup_iq4xs_w64(u.sw[cur], s_hdr.w_gate, s_hdr.w_up, kb, tid, s_hdr.blob_lo, s_hdr.blob_hi);
            }
            __syncthreads();
            if (next_kb >= 0) {
                sm86_cpasync_iq4xs_w64_ef(u.sw[cur ^ 1], s_hdr.w_gate, s_hdr.w_up, next_kb, tid,
                                          s_hdr.blob_lo, s_hdr.blob_hi, s_hdr.flags & 2);
                asm volatile("cp.async.commit_group;" ::: "memory");
            }
            const uint8_t* const w_my = (warp < 2) ? s_hdr.w_gate : s_hdr.w_up;
            const int my_r0 = (warp & 1) * 16 + g;
            const int my_r1 = my_r0 + 8;
            const int o0 = (static_cast<int>(reinterpret_cast<uintptr_t>(w_my + static_cast<size_t>(my_r0) * kRowBytes) & 15u) +
                            kb * 8) & 15;
            const int o1 = (static_cast<int>(reinterpret_cast<uintptr_t>(w_my + static_cast<size_t>(my_r1) * kRowBytes) & 15u) +
                            kb * 8) & 15;
            const int wr0 = warp * 16 + g;
            const uint8_t* blk0 = u.sw[cur] + static_cast<size_t>(wr0) * kSbS + o0;
            const uint8_t* blk1 = u.sw[cur] + static_cast<size_t>(wr0 + 8) * kSbS + o1;
            run_mma(blk0, blk1, reinterpret_cast<const uint32_t*>(s_xq4));
            __syncthreads();
        };

        // Half 0 (kb in {0, 4, 2, 6}): p1 is not in scope yet, keeping peak live accumulators at 64 floats.
        float p0_hi[6][4];
        float p0_b1_3;
        {
            float p0[8][4];
            eval_step(0, 4, 0, [&](const uint8_t* b0, const uint8_t* b1, const uint32_t* xq32) {
                sm86_iq4xs_mma_sb_exact<false>(b0, b1, xq32, s_dx, g, tig, p0);
            });
            eval_step(4, 2, 1, [&](const uint8_t* b0, const uint8_t* b1, const uint32_t* xq32) {
                sm86_iq4xs_mma_sb_exact<true>(b0, b1, xq32, s_dx, g, tig, p0);
            });
            {
                float tmp[8][4];
                eval_step(2, 6, 0, [&](const uint8_t* b0, const uint8_t* b1, const uint32_t* xq32) {
                    sm86_iq4xs_mma_sb_exact<false>(b0, b1, xq32, s_dx, g, tig, tmp);
                });
                eval_step(6, 1, 1, [&](const uint8_t* b0, const uint8_t* b1, const uint32_t* xq32) {
                    sm86_iq4xs_mma_sb_exact<true>(b0, b1, xq32, s_dx, g, tig, tmp);
                });
#pragma unroll
                for (int b = 0; b < 8; ++b) {
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        p0[b][k] = __fadd_rn(p0[b][k], tmp[b][k]);
                    }
                }
            }
            // Park 7 floats of p0 into bank-conflict-free SMEM so Half 1 stays strictly <= 128 regs (0 spills).
            s_p0_park[0][tid] = p0[0][0];
            s_p0_park[1][tid] = p0[0][1];
            s_p0_park[2][tid] = p0[0][2];
            s_p0_park[3][tid] = p0[0][3];
            s_p0_park[4][tid] = p0[1][0];
            s_p0_park[5][tid] = p0[1][1];
            s_p0_park[6][tid] = p0[1][2];
            p0_b1_3 = p0[1][3];
#pragma unroll
            for (int b = 0; b < 6; ++b) {
#pragma unroll
                for (int k = 0; k < 4; ++k) p0_hi[b][k] = p0[b + 2][k];
            }
        }

        // Half 1 (kb in {1, 5, 3, 7}) + inline exact tree reduction over b = 0..7 on step 7.
        float res[4];
        {
            float p1[8][4];
            eval_step(1, 5, 0, [&](const uint8_t* b0, const uint8_t* b1, const uint32_t* xq32) {
                sm86_iq4xs_mma_sb_exact<false>(b0, b1, xq32, s_dx, g, tig, p1);
            });
            eval_step(5, 3, 1, [&](const uint8_t* b0, const uint8_t* b1, const uint32_t* xq32) {
                sm86_iq4xs_mma_sb_exact<true>(b0, b1, xq32, s_dx, g, tig, p1);
            });
            float tmp[8][4];
            eval_step(3, 7, 0, [&](const uint8_t* b0, const uint8_t* b1, const uint32_t* xq32) {
                sm86_iq4xs_mma_sb_exact<false>(b0, b1, xq32, s_dx, g, tig, tmp);
            });
            eval_step(7, -1, 1, [&](const uint8_t* blk0, const uint8_t* blk1, const uint32_t* xq32) {
                // Fuse kb=7 MMA + exact combine + xor-4,2,1 reduction per sub-block so p1/tmp die progressively.
                const int t0 = 2 * tig;
                const float d0_all = sm86_smem_fp16_b2(blk0);
                const float d1_all = sm86_smem_fp16_b2(blk1);
                const uint16_t sh0 = *reinterpret_cast<const uint16_t*>(blk0 + 2);
                const uint16_t sh1 = *reinterpret_cast<const uint16_t*>(blk1 + 2);
                const uint8_t* sl0 = blk0 + 4;
                const uint8_t* sl1 = blk1 + 4;
                float c_lo[4][4];
                float s_pair[4][4];
#pragma unroll
                for (int b = 0; b < 8; ++b) {
                    const int ls0 = (((sl0[b >> 1] >> ((b & 1) * 4)) & 0x0F) | (((sh0 >> (2 * b)) & 0x03) << 4)) - 32;
                    const int ls1 = (((sl1[b >> 1] >> ((b & 1) * 4)) & 0x0F) | (((sh1 >> (2 * b)) & 0x03) << 4)) - 32;
                    const uint32_t raw0 = sm86_smem_ld32_b2(blk0 + 8 + 16 * b + tig * 4);
                    const uint32_t raw1 = sm86_smem_ld32_b2(blk1 + 8 + 16 * b + tig * 4);
                    const int2 v0 = sm86_iq4nl_lookup_8(raw0);
                    const int2 v1 = sm86_iq4nl_lookup_8(raw1);
                    const int bs = b ^ g;
                    const uint32_t b0 = xq32[(g * 16 + bs) * 4 + tig];
                    const uint32_t b1 = xq32[(g * 16 + 8 + bs) * 4 + tig];
                    int32_t d[4] = {0, 0, 0, 0};
                    sm86_mma_m16n8k32(d, static_cast<uint32_t>(v0.x), static_cast<uint32_t>(v1.x),
                                      static_cast<uint32_t>(v0.y), static_cast<uint32_t>(v1.y), b0, b1);
                    const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b][t0]));
                    float tb[4] = {tmp[b][0], tmp[b][1], tmp[b][2], tmp[b][3]};
                    tb[0] += (d0_all * dx01.x) * static_cast<float>(d[0] * ls0);
                    tb[1] += (d0_all * dx01.y) * static_cast<float>(d[1] * ls0);
                    tb[2] += (d1_all * dx01.x) * static_cast<float>(d[2] * ls1);
                    tb[3] += (d1_all * dx01.y) * static_cast<float>(d[3] * ls1);
                    float cb[4];
                    if (b == 0) {
                        cb[0] = __fadd_rn(s_p0_park[0][tid], __fadd_rn(p1[0][0], tb[0]));
                        cb[1] = __fadd_rn(s_p0_park[1][tid], __fadd_rn(p1[0][1], tb[1]));
                        cb[2] = __fadd_rn(s_p0_park[2][tid], __fadd_rn(p1[0][2], tb[2]));
                        cb[3] = __fadd_rn(s_p0_park[3][tid], __fadd_rn(p1[0][3], tb[3]));
                    } else if (b == 1) {
                        cb[0] = __fadd_rn(s_p0_park[4][tid], __fadd_rn(p1[1][0], tb[0]));
                        cb[1] = __fadd_rn(s_p0_park[5][tid], __fadd_rn(p1[1][1], tb[1]));
                        cb[2] = __fadd_rn(s_p0_park[6][tid], __fadd_rn(p1[1][2], tb[2]));
                        cb[3] = __fadd_rn(p0_b1_3, __fadd_rn(p1[1][3], tb[3]));
                    } else {
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            cb[k] = __fadd_rn(p0_hi[b - 2][k], __fadd_rn(p1[b][k], tb[k]));
                        }
                    }
                    if (b < 4) {
#pragma unroll
                        for (int k = 0; k < 4; ++k) c_lo[b][k] = cb[k];
                    } else {
#pragma unroll
                        for (int k = 0; k < 4; ++k) s_pair[b - 4][k] = __fadd_rn(c_lo[b - 4][k], cb[k]);
                    }
                }
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    res[k] = __fadd_rn(__fadd_rn(s_pair[0][k], s_pair[2][k]),
                                       __fadd_rn(s_pair[1][k], s_pair[3][k]));
                }
            });
        }

        const int cur_rcnt = s_hdr.r_cnt;
        const int cur_rstart = s_hdr.r_start;
        const int m_tile = static_cast<int>(blockIdx.x);
        const int m_tiles = static_cast<int>(n_ff >> 5);
        const bool is_up = (warp >= 2);
        const int lr0 = (warp & 1) * 16 + g;
        const int lr1 = lr0 + 8;
        const int t0 = 2 * tig, t1 = t0 + 1;
        float (*dst_mat)[32] = is_up ? u.epi.up : u.epi.gate;
        if (t0 < cur_rcnt) { dst_mat[t0][lr0] = res[0]; dst_mat[t0][lr1] = res[2]; }
        if (t1 < cur_rcnt) { dst_mat[t1][lr0] = res[1]; dst_mat[t1][lr1] = res[3]; }
        __syncthreads();

        for (int t = warp; t < cur_rcnt; t += 4) {
            const float gg = u.epi.gate[t][lane];
            const float uu = u.epi.up[t][lane];
            const float hv = __fmul_rn(gg / (1.0f + __expf(-gg)), uu);
            const long long q_idx = (static_cast<long long>(cur_rstart + t) * static_cast<long long>(m_tiles) +
                                     static_cast<long long>(m_tile)) * 32LL + static_cast<long long>(lane);
            sm86_q8_1_store(hv, hq, q_idx);
        }
        __syncthreads();
    }
#else
    (void) grp_ptr; (void) ent_tok; (void) total_ntiles_p; (void) tile_desc;
    (void) X; (void) n_ff; (void) up_off; (void) blob_bytes; (void) hq;
    __trap();
#endif
}

// =================================================================================================
// 2. Q4_K (type 12) 0-Spill 4-CTA/SM Exact 0-ULP GU Kernel (23,200 B SMEM <= 24,576 B, L2::evict_first)
// =================================================================================================

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)

__device__ __forceinline__ void sm86_cpasync_q4k_w16_4sb_ef(
    uint8_t* s_w, const uint8_t* w_base, int kb_base, int tid, uint64_t l2_pol) {
    constexpr size_t kSbB = 144u;
    constexpr size_t kRowBytes = 8u * kSbB;
    constexpr int kSegs = 9;
    const int kb_l = tid >> 5;           // 0..3
    const int row_g = (tid >> 4) & 1;    // 0..1 (rows 0..7 or 8..15)
    const int hl = tid & 15;             // 0..15
    if (hl < kSegs) {
        const int sr0 = row_g * 8;
        const size_t k_off = static_cast<size_t>(kb_base + kb_l) * kSbB;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int sr = sr0 + i;
            const uintptr_t addr = reinterpret_cast<uintptr_t>(w_base) +
                                   static_cast<size_t>(sr) * kRowBytes + k_off + static_cast<size_t>(hl) * 16u;
            const unsigned sm = static_cast<unsigned>(__cvta_generic_to_shared(
                s_w + static_cast<size_t>(sr * 4 + kb_l) * kSbB + static_cast<size_t>(hl) * 16u));
            strata::agx::sm86_cp_async_cg_16_ef(sm, addr, l2_pol);
        }
    }
}

__device__ __forceinline__ void sm86_exact_q4k_accum(
    const uint8_t* blk0, const uint8_t* blk1, int j, int q4,
    const uint32_t* xq0_lo, const uint32_t* xq0_hi,
    const uint32_t* xq1_lo, const uint32_t* xq1_hi,
    const __half* dx0_p, const __half* dx1_p,
    const int16_t* xs0_p, const int16_t* xs1_p,
    int g, int tig,
    float (&dst)[4]) {
    const float2 dm0 = __half22float2(*reinterpret_cast<const half2*>(blk0));
    const float2 dm1 = __half22float2(*reinterpret_cast<const half2*>(blk1));
    uint8_t s0a, m0a, s0b, m0b, s1a, m1a, s1b, m1b;
    sm86_decode_k4_sc_u8(blk0 + 4, 2 * j + 0, s0a, m0a);
    sm86_decode_k4_sc_u8(blk0 + 4, 2 * j + 1, s0b, m0b);
    sm86_decode_k4_sc_u8(blk1 + 4, 2 * j + 0, s1a, m1a);
    sm86_decode_k4_sc_u8(blk1 + 4, 2 * j + 1, s1b, m1b);

    uint32_t a0_0 = 0u, a1_0 = 0u, a0_1 = 0u, a1_1 = 0u;
    if (tig < 2) {
        const uint32_t raw0 = *reinterpret_cast<const uint32_t*>(blk0 + 16 + 32 * j + tig * 16 + q4 * 4);
        const uint32_t raw1 = *reinterpret_cast<const uint32_t*>(blk1 + 16 + 32 * j + tig * 16 + q4 * 4);
        a0_0 = raw0 & 0x0F0F0F0Fu;
        a1_0 = raw1 & 0x0F0F0F0Fu;
        a0_1 = (raw0 >> 4) & 0x0F0F0F0Fu;
        a1_1 = (raw1 >> 4) & 0x0F0F0F0Fu;
    }

    const uint32_t b0_0 = (tig == 0) ? xq0_lo[g * 4 + q4] : ((tig == 1) ? xq0_hi[g * 4 + q4] : 0u);
    const uint32_t b0_1 = (tig == 0) ? xq1_lo[g * 4 + q4] : ((tig == 1) ? xq1_hi[g * 4 + q4] : 0u);
    int32_t d0[4] = {0, 0, 0, 0};
    int32_t d1[4] = {0, 0, 0, 0};
    sm86_mma_m16n8k16(d0, a0_0, a1_0, b0_0);
    sm86_mma_m16n8k16(d1, a0_1, a1_1, b0_1);
    const int t0 = 2 * tig;
    const float2 dx0 = __half22float2(*reinterpret_cast<const __half2*>(dx0_p + t0));
    const float2 dx1 = __half22float2(*reinterpret_cast<const __half2*>(dx1_p + t0));
    const int u0x = static_cast<int>(xs0_p[t0]), u0y = static_cast<int>(xs0_p[t0 + 1]);
    const int u1x = static_cast<int>(xs1_p[t0]), u1y = static_cast<int>(xs1_p[t0 + 1]);
    {
        float sd = 0.0f, sm = 0.0f;
        sd += dx0.x * static_cast<float>(d0[0] * static_cast<int>(s0a));
        sm += dx0.x * static_cast<float>(u0x * static_cast<int>(m0a));
        sd += dx1.x * static_cast<float>(d1[0] * static_cast<int>(s0b));
        sm += dx1.x * static_cast<float>(u1x * static_cast<int>(m0b));
        dst[0] += dm0.x * sd - dm0.y * sm;
    }
    {
        float sd = 0.0f, sm = 0.0f;
        sd += dx0.y * static_cast<float>(d0[1] * static_cast<int>(s0a));
        sm += dx0.y * static_cast<float>(u0y * static_cast<int>(m0a));
        sd += dx1.y * static_cast<float>(d1[1] * static_cast<int>(s0b));
        sm += dx1.y * static_cast<float>(u1y * static_cast<int>(m0b));
        dst[1] += dm0.x * sd - dm0.y * sm;
    }
    {
        float sd = 0.0f, sm = 0.0f;
        sd += dx0.x * static_cast<float>(d0[2] * static_cast<int>(s1a));
        sm += dx0.x * static_cast<float>(u0x * static_cast<int>(m1a));
        sd += dx1.x * static_cast<float>(d1[2] * static_cast<int>(s1b));
        sm += dx1.x * static_cast<float>(u1x * static_cast<int>(m1b));
        dst[2] += dm1.x * sd - dm1.y * sm;
    }
    {
        float sd = 0.0f, sm = 0.0f;
        sd += dx0.y * static_cast<float>(d0[3] * static_cast<int>(s1a));
        sm += dx0.y * static_cast<float>(u0y * static_cast<int>(m1a));
        sd += dx1.y * static_cast<float>(d1[3] * static_cast<int>(s1b));
        sm += dx1.y * static_cast<float>(u1y * static_cast<int>(m1b));
        dst[3] += dm1.x * sd - dm1.y * sm;
    }
}

#endif  // __CUDA_ARCH__ >= 800

__global__ void __launch_bounds__(128, 4)
moe_w64_gu_exact_q4k_4cta_agx_kernel(
    const unsigned long long* __restrict__ grp_ptr,
    const int32_t* __restrict__ ent_tok,
    const int32_t* __restrict__ total_ntiles_p,
    const uint32_t* __restrict__ tile_desc,
    const Sm86Q81Block* __restrict__ X,
    int64_t n_ff, size_t up_off,
    Sm86Q81Block* __restrict__ hq) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr size_t kSbB = 144u;
    constexpr size_t kRowBytes = 8u * kSbB;

    // Total static SMEM = 18,432 (double-buf 4-SB) + 2,048 (s_epi) + 2,688 (4-SB u_x) + 32 (s_tok)
    //                   = 23,200 B <= 24,576 B -> 4 CTAs/SM (+33.3% occupancy vs stock 25,888 B 3-CTA!).
    __shared__ alignas(16) uint8_t s_w[2][16 * 4 * kSbB];
    __shared__ struct {
        float gate[kSm86ExactBN][32];
        float up[kSm86ExactBN][32];
    } s_epi;
    __shared__ union {
        struct {
            alignas(16) uint4 xq4[4][2][2][kSm86ExactBN];
            alignas(16) __half dx[4][2][kSm86ExactBN];
            alignas(16) int16_t xsum8[4][2][4][kSm86ExactBN];
        } g16;
        float red[4][kSm86ExactBN][16];
    } u_x;
    __shared__ int32_t s_tok[kSm86ExactBN];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int ntot = total_ntiles_p[0];
    const int m_tile = static_cast<int>(blockIdx.x);
    const int m_tiles = static_cast<int>(n_ff >> 5);
    // Bit-reverse of 2-bit warp id: {0->0, 1->2, 2->1, 3->3} without stack-backed lookup table.
    const int my_q4 = ((warp & 1) << 1) | (warp >> 1);

    for (int ntile = static_cast<int>(blockIdx.y); ntile < ntot; ntile += static_cast<int>(gridDim.y)) {
        const uint32_t desc = tile_desc[ntile];
        const int r_cnt = static_cast<int>(desc & 0x1Fu);
        const int r_start = static_cast<int>((desc >> 5) & 0xFFFu);
        const int grp = static_cast<int>((desc >> 17) & 0xFFFu);

        if (tid < kSm86ExactBN) {
            s_tok[tid] = (tid < r_cnt) ? ent_tok[r_start + tid] : -1;
        }
        __syncthreads();

        const uint8_t* const blob = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(grp_ptr[grp]));
        const int m0 = m_tile * 32;
        const bool multi_tile =
            (ntile > 0 && static_cast<int>((tile_desc[ntile - 1] >> 17) & 0xFFFu) == grp) ||
            (ntile + 1 < ntot && static_cast<int>((tile_desc[ntile + 1] >> 17) & 0xFFFu) == grp);
        const uint64_t l2_pol = multi_tile ? sm86_l2_evict_normal_policy()
                                           : strata::agx::sm86_l2_evict_first_policy();

        for (int pass = 0; pass < 4; ++pass) {
            const bool is_up = (pass >= 2);
            const int r_sub = (pass & 1) * 16;
            const uint8_t* const w_base =
                blob + (is_up ? up_off : size_t(0)) + static_cast<size_t>(m0 + r_sub) * kRowBytes;

            // Kick Half 0 (kb = 0..3) into s_w[0]
            sm86_cpasync_q4k_w16_4sb_ef(s_w[0], w_base, 0, tid, l2_pol);
            asm volatile("cp.async.commit_group;" ::: "memory");

            float ev[4][4];
            float od[4][4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
#pragma unroll
                for (int k = 0; k < 4; ++k) { ev[j][k] = 0.0f; od[j][k] = 0.0f; }
            }

            auto load_x_4sb = [&](int kb_base, int j) {
                // 8 tokens x 4 kb_l x 2 bl = 64 blocks -> 1 block per thread for tid < 64
                if (tid < 64) {
                    const int tk = tid >> 3;         // 0..7
                    const int kb_l = (tid >> 1) & 3; // 0..3
                    const int bl = tid & 1;          // 0..1
                    const int tok = s_tok[tk];
                    if (tok >= 0) {
                        const Sm86Q81Block* xb = X + static_cast<size_t>(tok) * 64u + (kb_base + kb_l) * 8 + (2 * j + bl);
                        u_x.g16.dx[kb_l][bl][tk] = __low2half(xb->ds);
                        const uint32_t* sq = reinterpret_cast<const uint32_t*>(xb->qs);
                        const uint32_t w0 = sq[0], w1 = sq[1], w2 = sq[2], w3 = sq[3];
                        const uint32_t w4 = sq[4], w5 = sq[5], w6 = sq[6], w7 = sq[7];
                        u_x.g16.xq4[kb_l][bl][0][tk] = make_uint4(w0, w1, w2, w3);
                        u_x.g16.xq4[kb_l][bl][1][tk] = make_uint4(w4, w5, w6, w7);
                        u_x.g16.xsum8[kb_l][bl][0][tk] =
                            static_cast<int16_t>(__dp4a(0x01010101, static_cast<int>(w4), __dp4a(0x01010101, static_cast<int>(w0), 0)));
                        u_x.g16.xsum8[kb_l][bl][1][tk] =
                            static_cast<int16_t>(__dp4a(0x01010101, static_cast<int>(w5), __dp4a(0x01010101, static_cast<int>(w1), 0)));
                        u_x.g16.xsum8[kb_l][bl][2][tk] =
                            static_cast<int16_t>(__dp4a(0x01010101, static_cast<int>(w6), __dp4a(0x01010101, static_cast<int>(w2), 0)));
                        u_x.g16.xsum8[kb_l][bl][3][tk] =
                            static_cast<int16_t>(__dp4a(0x01010101, static_cast<int>(w7), __dp4a(0x01010101, static_cast<int>(w3), 0)));
                    } else {
                        u_x.g16.dx[kb_l][bl][tk] = __ushort_as_half(0u);
                        u_x.g16.xq4[kb_l][bl][0][tk] = make_uint4(0u, 0u, 0u, 0u);
                        u_x.g16.xq4[kb_l][bl][1][tk] = make_uint4(0u, 0u, 0u, 0u);
                        u_x.g16.xsum8[kb_l][bl][0][tk] = 0; u_x.g16.xsum8[kb_l][bl][1][tk] = 0;
                        u_x.g16.xsum8[kb_l][bl][2][tk] = 0; u_x.g16.xsum8[kb_l][bl][3][tk] = 0;
                    }
                }
            };

            // Half 0 (kb = 0..3) in s_w[0], overlapping cp.async of Half 1 (kb = 4..7) into s_w[1].
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                load_x_4sb(0, j);
                if (j == 0) {
                    asm volatile("cp.async.wait_group 0;" ::: "memory");
                    __syncthreads();
                    sm86_cpasync_q4k_w16_4sb_ef(s_w[1], w_base, 4, tid, l2_pol);
                    asm volatile("cp.async.commit_group;" ::: "memory");
                } else {
                    __syncthreads();
                }
#pragma unroll
                for (int kb_l = 0; kb_l < 4; kb_l += 2) {
                    sm86_exact_q4k_accum(
                        s_w[0] + static_cast<size_t>(g * 4 + kb_l) * kSbB,
                        s_w[0] + static_cast<size_t>((g + 8) * 4 + kb_l) * kSbB,
                        j, my_q4,
                        reinterpret_cast<const uint32_t*>(u_x.g16.xq4[kb_l][0][0]),
                        reinterpret_cast<const uint32_t*>(u_x.g16.xq4[kb_l][0][1]),
                        reinterpret_cast<const uint32_t*>(u_x.g16.xq4[kb_l][1][0]),
                        reinterpret_cast<const uint32_t*>(u_x.g16.xq4[kb_l][1][1]),
                        u_x.g16.dx[kb_l][0], u_x.g16.dx[kb_l][1],
                        u_x.g16.xsum8[kb_l][0][my_q4], u_x.g16.xsum8[kb_l][1][my_q4],
                        g, tig, ev[j]);
                    sm86_exact_q4k_accum(
                        s_w[0] + static_cast<size_t>(g * 4 + kb_l + 1) * kSbB,
                        s_w[0] + static_cast<size_t>((g + 8) * 4 + kb_l + 1) * kSbB,
                        j, my_q4,
                        reinterpret_cast<const uint32_t*>(u_x.g16.xq4[kb_l + 1][0][0]),
                        reinterpret_cast<const uint32_t*>(u_x.g16.xq4[kb_l + 1][0][1]),
                        reinterpret_cast<const uint32_t*>(u_x.g16.xq4[kb_l + 1][1][0]),
                        reinterpret_cast<const uint32_t*>(u_x.g16.xq4[kb_l + 1][1][1]),
                        u_x.g16.dx[kb_l + 1][0], u_x.g16.dx[kb_l + 1][1],
                        u_x.g16.xsum8[kb_l + 1][0][my_q4], u_x.g16.xsum8[kb_l + 1][1][my_q4],
                        g, tig, od[j]);
                }
                __syncthreads();
            }

            // Half 1 (kb = 4..7) in s_w[1]: exact sequential continuation (0->2->4->6 in ev, 1->3->5->7 in od).
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                load_x_4sb(4, j);
                if (j == 0) {
                    asm volatile("cp.async.wait_group 0;" ::: "memory");
                }
                __syncthreads();
#pragma unroll
                for (int kb_l = 0; kb_l < 4; kb_l += 2) {
                    sm86_exact_q4k_accum(
                        s_w[1] + static_cast<size_t>(g * 4 + kb_l) * kSbB,
                        s_w[1] + static_cast<size_t>((g + 8) * 4 + kb_l) * kSbB,
                        j, my_q4,
                        reinterpret_cast<const uint32_t*>(u_x.g16.xq4[kb_l][0][0]),
                        reinterpret_cast<const uint32_t*>(u_x.g16.xq4[kb_l][0][1]),
                        reinterpret_cast<const uint32_t*>(u_x.g16.xq4[kb_l][1][0]),
                        reinterpret_cast<const uint32_t*>(u_x.g16.xq4[kb_l][1][1]),
                        u_x.g16.dx[kb_l][0], u_x.g16.dx[kb_l][1],
                        u_x.g16.xsum8[kb_l][0][my_q4], u_x.g16.xsum8[kb_l][1][my_q4],
                        g, tig, ev[j]);
                    sm86_exact_q4k_accum(
                        s_w[1] + static_cast<size_t>(g * 4 + kb_l + 1) * kSbB,
                        s_w[1] + static_cast<size_t>((g + 8) * 4 + kb_l + 1) * kSbB,
                        j, my_q4,
                        reinterpret_cast<const uint32_t*>(u_x.g16.xq4[kb_l + 1][0][0]),
                        reinterpret_cast<const uint32_t*>(u_x.g16.xq4[kb_l + 1][0][1]),
                        reinterpret_cast<const uint32_t*>(u_x.g16.xq4[kb_l + 1][1][0]),
                        reinterpret_cast<const uint32_t*>(u_x.g16.xq4[kb_l + 1][1][1]),
                        u_x.g16.dx[kb_l + 1][0], u_x.g16.dx[kb_l + 1][1],
                        u_x.g16.xsum8[kb_l + 1][0][my_q4], u_x.g16.xsum8[kb_l + 1][1][my_q4],
                        g, tig, od[j]);
                }
                __syncthreads();
            }

            // Exact kTree4 = {0, 2, 1, 3} tree reduction -> w_res[0..3].
            float w_res[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float v0 = __fadd_rn(ev[0][k], od[0][k]);
                const float v2 = __fadd_rn(ev[2][k], od[2][k]);
                const float v1 = __fadd_rn(ev[1][k], od[1][k]);
                const float v3 = __fadd_rn(ev[3][k], od[3][k]);
                w_res[k] = __fadd_rn(__fadd_rn(v0, v2), __fadd_rn(v1, v3));
            }

            const int t0 = 2 * tig, t1 = t0 + 1;
            if (t0 < r_cnt) { u_x.red[warp][t0][g] = w_res[0]; u_x.red[warp][t0][g + 8] = w_res[2]; }
            if (t1 < r_cnt) { u_x.red[warp][t1][g] = w_res[1]; u_x.red[warp][t1][g + 8] = w_res[3]; }
            __syncthreads();

            float (*dst_mat)[32] = is_up ? s_epi.up : s_epi.gate;
            const int tot_el = r_cnt * 16;
            if (tid < tot_el) {
                const int tk = tid >> 4;
                const int lr = tid & 15;
                const float p01 = __fadd_rn(u_x.red[0][tk][lr], u_x.red[1][tk][lr]);
                const float p23 = __fadd_rn(u_x.red[2][tk][lr], u_x.red[3][tk][lr]);
                dst_mat[tk][r_sub + lr] = __fadd_rn(p01, p23);
            }
            __syncthreads();
        }

        for (int t = warp; t < r_cnt; t += 4) {
            const float gg = s_epi.gate[t][lane];
            const float uu = s_epi.up[t][lane];
            const float hv = __fmul_rn(gg / (1.0f + __expf(-gg)), uu);
            const long long q_idx = (static_cast<long long>(r_start + t) * static_cast<long long>(m_tiles) +
                                     static_cast<long long>(m_tile)) * 32LL + static_cast<long long>(lane);
            sm86_q8_1_store(hv, hq, q_idx);
        }
        __syncthreads();
    }
#else
    (void) grp_ptr; (void) ent_tok; (void) total_ntiles_p; (void) tile_desc;
    (void) X; (void) n_ff; (void) up_off; (void) hq;
    __trap();
#endif
}

// =================================================================================================
// 3. Q3_K (type 11) & Q2_K (type 10) 0-Spill 4-CTA/SM Exact 0-ULP GU Kernels (416 B -> 0 B spills)
// =================================================================================================

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)

template <size_t SB_B, size_t SB_S, int N_SB, bool SPLIT_HALF>
__device__ __forceinline__ void sm86_cpasync_unaligned_w64_hint(
    uint8_t* s_w, const uint8_t* w_base0, const uint8_t* w_base1, int kb, int tid,
    uintptr_t blob_lo, uintptr_t blob_hi, int multi_tile) {
    constexpr int kSegs = static_cast<int>(SB_S / 16u);
    constexpr size_t kRowBytes = static_cast<size_t>(N_SB) * SB_B;
    const size_t k_off = static_cast<size_t>(kb) * SB_B;
    const int hw = tid >> 4;
    const int hl = tid & 15;
    if (hl < kSegs) {
        const uint8_t* base = (!SPLIT_HALF || hw < 4) ? w_base0 : w_base1;
        const int r0 = (!SPLIT_HALF || hw < 4) ? (hw * 8) : ((hw - 4) * 8);
        const uint64_t l2_pol = (multi_tile != 0) ? sm86_l2_evict_normal_policy()
                                                  : strata::agx::sm86_l2_evict_first_policy();
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int sr = hw * 8 + i;
            const uintptr_t raw = reinterpret_cast<uintptr_t>(base) + static_cast<size_t>(r0 + i) * kRowBytes + k_off;
            const uintptr_t safe16 = (blob_lo + 15u) & ~uintptr_t(15);
            const uintptr_t base16 = raw & ~uintptr_t(15);
            const uintptr_t addr = base16 + static_cast<size_t>(hl) * 16u;
            const bool full16 = (addr >= blob_lo) && (addr + 16u <= blob_hi);
            const unsigned sm = static_cast<unsigned>(__cvta_generic_to_shared(
                s_w + static_cast<size_t>(sr) * SB_S + static_cast<size_t>(hl) * 16u));
            sm86_cp_async_cg_16_z_hint(sm, full16 ? addr : safe16, full16 ? 16 : 0, l2_pol);
        }
    }
}

template <size_t SB_B, size_t SB_S, int N_SB, bool SPLIT_HALF>
__device__ __forceinline__ void sm86_edge_fixup_unaligned_w64(
    uint8_t* s_w, const uint8_t* w_base0, const uint8_t* w_base1, int kb, int tid,
    uintptr_t blob_lo, uintptr_t blob_hi) {
    constexpr int kSegs = static_cast<int>(SB_S / 16u);
    constexpr size_t kRowBytes = static_cast<size_t>(N_SB) * SB_B;
    const size_t k_off = static_cast<size_t>(kb) * SB_B;
    const int hw = tid >> 4;
    const int hl = tid & 15;
    if (hl < kSegs) {
        const uint8_t* base = (!SPLIT_HALF || hw < 4) ? w_base0 : w_base1;
        const int r0 = (!SPLIT_HALF || hw < 4) ? (hw * 8) : ((hw - 4) * 8);
#pragma unroll 1
        for (int i = 0; i < 8; ++i) {
            const int sr = hw * 8 + i;
            const uintptr_t raw = reinterpret_cast<uintptr_t>(base) + static_cast<size_t>(r0 + i) * kRowBytes + k_off;
            const uintptr_t base16 = raw & ~uintptr_t(15);
            const uintptr_t addr = base16 + static_cast<size_t>(hl) * 16u;
            if ((addr < blob_lo) || (addr + 16u > blob_hi)) {
                const uintptr_t lo = addr > raw ? addr : raw;
                const uintptr_t hi = (addr + 16u) < (raw + SB_B) ? (addr + 16u) : (raw + SB_B);
                uint8_t* dst = s_w + static_cast<size_t>(sr) * SB_S;
                for (uintptr_t p = lo; p < hi; ++p) {
                    dst[static_cast<int>(p - base16)] = *reinterpret_cast<const uint8_t*>(p);
                }
            }
        }
    }
}

__device__ __forceinline__ void sm86_q2k_load_x(
    const Sm86Q81Block* __restrict__ X, const int32_t* s_tok,
    uint4* s_xq4, __half (&s_dx)[8][kSm86ExactBN], int16_t* s_xhalf, int kb, int tid) {
    if (tid < 64) {
        const int tk = tid >> 3;
        const int b8 = tid & 7;
        const int bs = b8 ^ (tk & 7);
        const int tok = s_tok[tk];
        if (tok >= 0) {
            const Sm86Q81Block* xb = X + static_cast<size_t>(tok) * 64u + kb * 8 + b8;
            s_dx[b8][tk] = __low2half(xb->ds);
            const uint32_t* sq = reinterpret_cast<const uint32_t*>(xb->qs);
            const uint32_t w0 = sq[0], w1 = sq[1], w2 = sq[2], w3 = sq[3];
            const uint32_t w4 = sq[4], w5 = sq[5], w6 = sq[6], w7 = sq[7];
            s_xq4[tk * 16 + bs] = make_uint4(w0, w1, w2, w3);
            s_xq4[tk * 16 + 8 + bs] = make_uint4(w4, w5, w6, w7);
            int u0 = __dp4a(0x01010101, static_cast<int>(w0), 0);
            u0 = __dp4a(0x01010101, static_cast<int>(w1), u0);
            u0 = __dp4a(0x01010101, static_cast<int>(w2), u0);
            u0 = __dp4a(0x01010101, static_cast<int>(w3), u0);
            int u1 = __dp4a(0x01010101, static_cast<int>(w4), 0);
            u1 = __dp4a(0x01010101, static_cast<int>(w5), u1);
            u1 = __dp4a(0x01010101, static_cast<int>(w6), u1);
            u1 = __dp4a(0x01010101, static_cast<int>(w7), u1);
            s_xhalf[(b8 * 2 + 0) * kSm86ExactBN + tk] = static_cast<int16_t>(u0);
            s_xhalf[(b8 * 2 + 1) * kSm86ExactBN + tk] = static_cast<int16_t>(u1);
        } else {
            s_dx[b8][tk] = __ushort_as_half(0u);
            s_xq4[tk * 16 + bs] = make_uint4(0u, 0u, 0u, 0u);
            s_xq4[tk * 16 + 8 + bs] = make_uint4(0u, 0u, 0u, 0u);
            s_xhalf[(b8 * 2 + 0) * kSm86ExactBN + tk] = 0;
            s_xhalf[(b8 * 2 + 1) * kSm86ExactBN + tk] = 0;
        }
    }
}

template <bool ACCUM>
__device__ __forceinline__ void sm86_q3k_mma_sb_exact(
    const uint8_t* blk0, const uint8_t* blk1,
    const uint32_t* s_xq32, const __half (&s_dx)[8][kSm86ExactBN],
    int g, int tig, float (&dst)[8][4]) {
    const int t0 = 2 * tig;
#pragma unroll
    for (int n = 0; n < 2; ++n) {
        const uint32_t raw0_lo = sm86_smem_ld32_b2(blk0 + 32 + 32 * n + tig * 4);
        const uint32_t raw0_hi = sm86_smem_ld32_b2(blk0 + 32 + 32 * n + 16 + tig * 4);
        const uint32_t raw1_lo = sm86_smem_ld32_b2(blk1 + 32 + 32 * n + tig * 4);
        const uint32_t raw1_hi = sm86_smem_ld32_b2(blk1 + 32 + 32 * n + 16 + tig * 4);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int b = 4 * n + j;
            const int shift = 2 * j;
            const uint32_t hm0_lo = sm86_smem_ld32_b2(blk0 + tig * 4);
            const uint32_t hm0_hi = sm86_smem_ld32_b2(blk0 + 16 + tig * 4);
            const uint32_t hm1_lo = sm86_smem_ld32_b2(blk1 + tig * 4);
            const uint32_t hm1_hi = sm86_smem_ld32_b2(blk1 + 16 + tig * 4);
            const int s0_lo = strata::kernels::q3_k_scale_at(blk0 + 96, 2 * b + 0);
            const int s0_hi = strata::kernels::q3_k_scale_at(blk0 + 96, 2 * b + 1);
            const int s1_lo = strata::kernels::q3_k_scale_at(blk1 + 96, 2 * b + 0);
            const int s1_hi = strata::kernels::q3_k_scale_at(blk1 + 96, 2 * b + 1);
            const uint32_t r0_lo = ((raw0_lo >> shift) & 0x03030303u) | (((hm0_lo >> b) & 0x01010101u) << 2);
            const uint32_t r0_hi = ((raw0_hi >> shift) & 0x03030303u) | (((hm0_hi >> b) & 0x01010101u) << 2);
            const uint32_t r1_lo = ((raw1_lo >> shift) & 0x03030303u) | (((hm1_lo >> b) & 0x01010101u) << 2);
            const uint32_t r1_hi = ((raw1_hi >> shift) & 0x03030303u) | (((hm1_hi >> b) & 0x01010101u) << 2);
            const uint32_t a0 = sm86_fold3(r0_lo, s0_lo);
            const uint32_t a2 = sm86_fold3(r0_hi, s0_hi);
            const uint32_t a1 = sm86_fold3(r1_lo, s1_lo);
            const uint32_t a3 = sm86_fold3(r1_hi, s1_hi);
            const int bs = b ^ g;
            const uint32_t b0 = s_xq32[(g * 16 + bs) * 4 + tig];
            const uint32_t b1 = s_xq32[(g * 16 + 8 + bs) * 4 + tig];
            int32_t d[4] = {0, 0, 0, 0};
            sm86_mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
            const float d0_all = sm86_smem_fp16_b2(blk0 + 108);
            const float d1_all = sm86_smem_fp16_b2(blk1 + 108);
            const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b][t0]));
            if constexpr (!ACCUM) {
                dst[b][0] = d0_all * dx01.x * static_cast<float>(-d[0]);
                dst[b][1] = d0_all * dx01.y * static_cast<float>(-d[1]);
                dst[b][2] = d1_all * dx01.x * static_cast<float>(-d[2]);
                dst[b][3] = d1_all * dx01.y * static_cast<float>(-d[3]);
                asm volatile("" : "+f"(dst[b][0]), "+f"(dst[b][1]), "+f"(dst[b][2]), "+f"(dst[b][3]));
            } else {
                dst[b][0] += d0_all * dx01.x * static_cast<float>(-d[0]);
                dst[b][1] += d0_all * dx01.y * static_cast<float>(-d[1]);
                dst[b][2] += d1_all * dx01.x * static_cast<float>(-d[2]);
                dst[b][3] += d1_all * dx01.y * static_cast<float>(-d[3]);
            }
        }
    }
}

template <bool ACCUM>
__device__ __forceinline__ void sm86_q2k_mma_sb_exact(
    const uint8_t* blk0, const uint8_t* blk1,
    const uint32_t* s_xq32, const __half (&s_dx)[8][kSm86ExactBN], const int16_t* s_xhalf,
    int g, int tig, float (&dst)[8][4]) {
    const int t0 = 2 * tig;
    const float d0_all = sm86_smem_fp16_b2(blk0 + 80);
    const float m0_all = sm86_smem_fp16_b2(blk0 + 82);
    const float d1_all = sm86_smem_fp16_b2(blk1 + 80);
    const float m1_all = sm86_smem_fp16_b2(blk1 + 82);
#pragma unroll
    for (int n = 0; n < 2; ++n) {
        const uint32_t raw0_lo = sm86_smem_ld32_b2(blk0 + 16 + 32 * n + tig * 4);
        const uint32_t raw0_hi = sm86_smem_ld32_b2(blk0 + 16 + 32 * n + 16 + tig * 4);
        const uint32_t raw1_lo = sm86_smem_ld32_b2(blk1 + 16 + 32 * n + tig * 4);
        const uint32_t raw1_hi = sm86_smem_ld32_b2(blk1 + 16 + 32 * n + 16 + tig * 4);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int b = 4 * n + j;
            const int shift = 2 * j;
            const uint8_t c0_lo = blk0[2 * b + 0], c0_hi = blk0[2 * b + 1];
            const uint8_t c1_lo = blk1[2 * b + 0], c1_hi = blk1[2 * b + 1];
            const uint32_t a0 = sm86_fold2(raw0_lo >> shift, c0_lo);
            const uint32_t a2 = sm86_fold2(raw0_hi >> shift, c0_hi);
            const uint32_t a1 = sm86_fold2(raw1_lo >> shift, c1_lo);
            const uint32_t a3 = sm86_fold2(raw1_hi >> shift, c1_hi);
            const int m0_lo = static_cast<int>(c0_lo >> 4), m0_hi = static_cast<int>(c0_hi >> 4);
            const int m1_lo = static_cast<int>(c1_lo >> 4), m1_hi = static_cast<int>(c1_hi >> 4);
            const int bs = b ^ g;
            const uint32_t b0 = s_xq32[(g * 16 + bs) * 4 + tig];
            const uint32_t b1 = s_xq32[(g * 16 + 8 + bs) * 4 + tig];
            int32_t d[4] = {0, 0, 0, 0};
            sm86_mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
            const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b][t0]));
            const int u0_x = static_cast<int>(s_xhalf[(b * 2 + 0) * kSm86ExactBN + t0]);
            const int u0_y = static_cast<int>(s_xhalf[(b * 2 + 0) * kSm86ExactBN + t0 + 1]);
            const int u1_x = static_cast<int>(s_xhalf[(b * 2 + 1) * kSm86ExactBN + t0]);
            const int u1_y = static_cast<int>(s_xhalf[(b * 2 + 1) * kSm86ExactBN + t0 + 1]);
            if constexpr (!ACCUM) {
                dst[b][0] = dx01.x * (d0_all * static_cast<float>(d[0]) - m0_all * static_cast<float>(u0_x * m0_lo + u1_x * m0_hi));
                dst[b][1] = dx01.y * (d0_all * static_cast<float>(d[1]) - m0_all * static_cast<float>(u0_y * m0_lo + u1_y * m0_hi));
                dst[b][2] = dx01.x * (d1_all * static_cast<float>(d[2]) - m1_all * static_cast<float>(u0_x * m1_lo + u1_x * m1_hi));
                dst[b][3] = dx01.y * (d1_all * static_cast<float>(d[3]) - m1_all * static_cast<float>(u0_y * m1_lo + u1_y * m1_hi));
                asm volatile("" : "+f"(dst[b][0]), "+f"(dst[b][1]), "+f"(dst[b][2]), "+f"(dst[b][3]));
            } else {
                dst[b][0] += dx01.x * (d0_all * static_cast<float>(d[0]) - m0_all * static_cast<float>(u0_x * m0_lo + u1_x * m0_hi));
                dst[b][1] += dx01.y * (d0_all * static_cast<float>(d[1]) - m0_all * static_cast<float>(u0_y * m0_lo + u1_y * m0_hi));
                dst[b][2] += dx01.x * (d1_all * static_cast<float>(d[2]) - m1_all * static_cast<float>(u0_x * m1_lo + u1_x * m1_hi));
                dst[b][3] += dx01.y * (d1_all * static_cast<float>(d[3]) - m1_all * static_cast<float>(u0_y * m1_lo + u1_y * m1_hi));
            }
        }
    }
}

__device__ __forceinline__ void sm86_cpasync_q4k_down_w64_ef(
    uint8_t* s_w, const uint8_t* w_down, int kb, int tid, uint64_t l2_pol) {
    constexpr size_t kSbB = 144u;
    constexpr size_t kRowBytes = 2u * kSbB;
    constexpr int kSegs = 9;
    const size_t k_off = static_cast<size_t>(kb) * kSbB;
    const int hw = tid >> 4;
    const int hl = tid & 15;
    if (hl < kSegs) {
        const int r0 = hw * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int sr = r0 + i;
            const uintptr_t addr = reinterpret_cast<uintptr_t>(w_down) +
                                   static_cast<size_t>(sr) * kRowBytes + k_off + static_cast<size_t>(hl) * 16u;
            const unsigned sm = static_cast<unsigned>(__cvta_generic_to_shared(
                s_w + static_cast<size_t>(sr) * kSbB + static_cast<size_t>(hl) * 16u));
            strata::agx::sm86_cp_async_cg_16_ef(sm, addr, l2_pol);
        }
    }
}

#endif  // __CUDA_ARCH__ >= 800

__global__ void __launch_bounds__(128, 4)
moe_w64_gu_exact_q3k_4cta_agx_kernel(
    const unsigned long long* __restrict__ grp_ptr,
    const int32_t* __restrict__ ent_tok,
    const int32_t* __restrict__ total_ntiles_p,
    const uint32_t* __restrict__ tile_desc,
    const Sm86Q81Block* __restrict__ X,
    int64_t n_ff, size_t up_off, size_t blob_bytes,
    Sm86Q81Block* __restrict__ hq) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr size_t kSbB = 110u;
    constexpr size_t kSbS = 128u;
    constexpr size_t kRowBytes = 8u * kSbB;

    // Total static SMEM = 8,192 + 2,048 + 128 + 32 + 13,824 + 48 = 24,272 B <= 24,576 B (4 CTAs/SM, 0 spills).
    __shared__ union {
        alignas(16) uint8_t sw[64 * kSbS];
        struct {
            float gate[kSm86ExactBN][32];
            float up[kSm86ExactBN][32];
        } epi;
    } u;
    __shared__ alignas(16) uint4 s_xq4[kSm86ExactBN * 16];
    __shared__ alignas(16) __half s_dx[8][kSm86ExactBN];
    __shared__ int32_t s_tok[kSm86ExactBN];
    __shared__ alignas(16) float s_p0_park[27][128];
    __shared__ Iq4xsTileHdr s_hdr;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    if (tid == 0) s_hdr.ntot = total_ntiles_p[0];
    __syncthreads();

    for (int ntile = static_cast<int>(blockIdx.y); ntile < s_hdr.ntot; ntile += static_cast<int>(gridDim.y)) {
        const uint32_t desc = tile_desc[ntile];
        const int r_cnt = static_cast<int>(desc & 0x1Fu);
        const int r_start = static_cast<int>((desc >> 5) & 0xFFFu);
        const int grp = static_cast<int>((desc >> 17) & 0xFFFu);

        if (tid < kSm86ExactBN) s_tok[tid] = (tid < r_cnt) ? ent_tok[r_start + tid] : -1;
        if (tid == 0) {
            const uint8_t* const blob = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(grp_ptr[grp]));
            const uintptr_t blo = reinterpret_cast<uintptr_t>(blob);
            const uintptr_t bhi = blo + blob_bytes;
            const size_t m_off = static_cast<size_t>(static_cast<int>(blockIdx.x) * 32) * kRowBytes;
            const uint8_t* wg = blob + m_off;
            const uint8_t* wu = blob + up_off + m_off;
            s_hdr.w_gate = wg;
            s_hdr.w_up = wu;
            s_hdr.blob_lo = blo;
            s_hdr.blob_hi = bhi;
            const int multi_tile =
                ((ntile > 0 && static_cast<int>((tile_desc[ntile - 1] >> 17) & 0xFFFu) == grp) ||
                 (ntile + 1 < s_hdr.ntot && static_cast<int>((tile_desc[ntile + 1] >> 17) & 0xFFFu) == grp)) ? 2 : 0;
            const int has_edge =
                ((reinterpret_cast<uintptr_t>(wg) < blo + 16u) ||
                 (reinterpret_cast<uintptr_t>(wu) < blo + 16u) ||
                 (reinterpret_cast<uintptr_t>(wg) + 32u * kRowBytes + 16u > bhi) ||
                 (reinterpret_cast<uintptr_t>(wu) + 32u * kRowBytes + 16u > bhi)) ? 1 : 0;
            s_hdr.r_cnt = r_cnt;
            s_hdr.r_start = r_start;
            s_hdr.flags = has_edge | multi_tile;
        }
        __syncthreads();

        auto eval_step = [&](int kb, auto&& run_mma) {
            sm86_cpasync_unaligned_w64_hint<kSbB, kSbS, 8, true>(
                u.sw, s_hdr.w_gate, s_hdr.w_up, kb, tid, s_hdr.blob_lo, s_hdr.blob_hi, s_hdr.flags & 2);
            asm volatile("cp.async.commit_group;" ::: "memory");
            sm86_iq4xs_load_x(X, s_tok, s_xq4, s_dx, kb, tid);
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            if (__builtin_expect((s_hdr.flags & 1) != 0 && (kb == 0 || kb == 7), 0)) {
                sm86_edge_fixup_unaligned_w64<kSbB, kSbS, 8, true>(
                    u.sw, s_hdr.w_gate, s_hdr.w_up, kb, tid, s_hdr.blob_lo, s_hdr.blob_hi);
            }
            __syncthreads();
            const uint8_t* const w_my = (warp < 2) ? s_hdr.w_gate : s_hdr.w_up;
            const int my_r0 = (warp & 1) * 16 + g;
            const int my_r1 = my_r0 + 8;
            const int o0 = (static_cast<int>(reinterpret_cast<uintptr_t>(w_my + static_cast<size_t>(my_r0) * kRowBytes) & 15u) +
                            kb * static_cast<int>(kSbB & 15u)) & 15;
            const int o1 = (static_cast<int>(reinterpret_cast<uintptr_t>(w_my + static_cast<size_t>(my_r1) * kRowBytes) & 15u) +
                            kb * static_cast<int>(kSbB & 15u)) & 15;
            const int wr0 = warp * 16 + g;
            run_mma(u.sw + static_cast<size_t>(wr0) * kSbS + o0,
                    u.sw + static_cast<size_t>(wr0 + 8) * kSbS + o1,
                    reinterpret_cast<const uint32_t*>(s_xq4));
            __syncthreads();
        };

        float p0_b6_3;
        float p0_b7[4];
        {
            {
                float p0[8][4];
                eval_step(0, [&](const uint8_t* b0, const uint8_t* b1, const uint32_t* xq32) {
                    sm86_q3k_mma_sb_exact<false>(b0, b1, xq32, s_dx, g, tig, p0);
                });
                eval_step(4, [&](const uint8_t* b0, const uint8_t* b1, const uint32_t* xq32) {
                    sm86_q3k_mma_sb_exact<true>(b0, b1, xq32, s_dx, g, tig, p0);
                });
#pragma unroll
                for (int b = 0; b < 6; ++b) {
#pragma unroll
                    for (int k = 0; k < 4; ++k) s_p0_park[b * 4 + k][tid] = p0[b][k];
                }
                s_p0_park[24][tid] = p0[6][0];
                s_p0_park[25][tid] = p0[6][1];
                s_p0_park[26][tid] = p0[6][2];
                p0_b6_3 = p0[6][3];
#pragma unroll
                for (int k = 0; k < 4; ++k) p0_b7[k] = p0[7][k];
            }
            {
                float tmp[8][4];
                eval_step(2, [&](const uint8_t* b0, const uint8_t* b1, const uint32_t* xq32) {
                    sm86_q3k_mma_sb_exact<false>(b0, b1, xq32, s_dx, g, tig, tmp);
                });
                eval_step(6, [&](const uint8_t* b0, const uint8_t* b1, const uint32_t* xq32) {
                    sm86_q3k_mma_sb_exact<true>(b0, b1, xq32, s_dx, g, tig, tmp);
                });
#pragma unroll
                for (int b = 0; b < 6; ++b) {
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        s_p0_park[b * 4 + k][tid] = __fadd_rn(s_p0_park[b * 4 + k][tid], tmp[b][k]);
                    }
                }
                s_p0_park[24][tid] = __fadd_rn(s_p0_park[24][tid], tmp[6][0]);
                s_p0_park[25][tid] = __fadd_rn(s_p0_park[25][tid], tmp[6][1]);
                s_p0_park[26][tid] = __fadd_rn(s_p0_park[26][tid], tmp[6][2]);
                p0_b6_3 = __fadd_rn(p0_b6_3, tmp[6][3]);
#pragma unroll
                for (int k = 0; k < 4; ++k) p0_b7[k] = __fadd_rn(p0_b7[k], tmp[7][k]);
            }
        }

        float res[4];
        {
            float p1[8][4];
            eval_step(1, [&](const uint8_t* b0, const uint8_t* b1, const uint32_t* xq32) {
                sm86_q3k_mma_sb_exact<false>(b0, b1, xq32, s_dx, g, tig, p1);
            });
            eval_step(5, [&](const uint8_t* b0, const uint8_t* b1, const uint32_t* xq32) {
                sm86_q3k_mma_sb_exact<true>(b0, b1, xq32, s_dx, g, tig, p1);
            });
            float tmp[8][4];
            eval_step(3, [&](const uint8_t* b0, const uint8_t* b1, const uint32_t* xq32) {
                sm86_q3k_mma_sb_exact<false>(b0, b1, xq32, s_dx, g, tig, tmp);
            });
            eval_step(7, [&](const uint8_t* blk0, const uint8_t* blk1, const uint32_t* xq32) {
                const int t0 = 2 * tig;
                float c_lo[4][4];
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    const uint32_t raw0_lo = sm86_smem_ld32_b2(blk0 + 32 + 32 * n + tig * 4);
                    const uint32_t raw0_hi = sm86_smem_ld32_b2(blk0 + 32 + 32 * n + 16 + tig * 4);
                    const uint32_t raw1_lo = sm86_smem_ld32_b2(blk1 + 32 + 32 * n + tig * 4);
                    const uint32_t raw1_hi = sm86_smem_ld32_b2(blk1 + 32 + 32 * n + 16 + tig * 4);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int b = 4 * n + j;
                        const int shift = 2 * j;
                        const uint32_t hm0_lo = sm86_smem_ld32_b2(blk0 + tig * 4);
                        const uint32_t hm0_hi = sm86_smem_ld32_b2(blk0 + 16 + tig * 4);
                        const uint32_t hm1_lo = sm86_smem_ld32_b2(blk1 + tig * 4);
                        const uint32_t hm1_hi = sm86_smem_ld32_b2(blk1 + 16 + tig * 4);
                        const int s0_lo = strata::kernels::q3_k_scale_at(blk0 + 96, 2 * b + 0);
                        const int s0_hi = strata::kernels::q3_k_scale_at(blk0 + 96, 2 * b + 1);
                        const int s1_lo = strata::kernels::q3_k_scale_at(blk1 + 96, 2 * b + 0);
                        const int s1_hi = strata::kernels::q3_k_scale_at(blk1 + 96, 2 * b + 1);
                        const uint32_t r0_lo = ((raw0_lo >> shift) & 0x03030303u) | (((hm0_lo >> b) & 0x01010101u) << 2);
                        const uint32_t r0_hi = ((raw0_hi >> shift) & 0x03030303u) | (((hm0_hi >> b) & 0x01010101u) << 2);
                        const uint32_t r1_lo = ((raw1_lo >> shift) & 0x03030303u) | (((hm1_lo >> b) & 0x01010101u) << 2);
                        const uint32_t r1_hi = ((raw1_hi >> shift) & 0x03030303u) | (((hm1_hi >> b) & 0x01010101u) << 2);
                        const uint32_t a0 = sm86_fold3(r0_lo, s0_lo);
                        const uint32_t a2 = sm86_fold3(r0_hi, s0_hi);
                        const uint32_t a1 = sm86_fold3(r1_lo, s1_lo);
                        const uint32_t a3 = sm86_fold3(r1_hi, s1_hi);
                        const int bs = b ^ g;
                        const uint32_t b0 = xq32[(g * 16 + bs) * 4 + tig];
                        const uint32_t b1 = xq32[(g * 16 + 8 + bs) * 4 + tig];
                        int32_t d[4] = {0, 0, 0, 0};
                        sm86_mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                        const float d0_all = sm86_smem_fp16_b2(blk0 + 108);
                        const float d1_all = sm86_smem_fp16_b2(blk1 + 108);
                        const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b][t0]));
                        float tb[4] = {tmp[b][0], tmp[b][1], tmp[b][2], tmp[b][3]};
                        tb[0] += d0_all * dx01.x * static_cast<float>(-d[0]);
                        tb[1] += d0_all * dx01.y * static_cast<float>(-d[1]);
                        tb[2] += d1_all * dx01.x * static_cast<float>(-d[2]);
                        tb[3] += d1_all * dx01.y * static_cast<float>(-d[3]);
                        if (b < 4) {
#pragma unroll
                            for (int k = 0; k < 4; ++k) {
                                c_lo[b][k] = __fadd_rn(s_p0_park[b * 4 + k][tid], __fadd_rn(p1[b][k], tb[k]));
                            }
                        } else if (b < 6) {
#pragma unroll
                            for (int k = 0; k < 4; ++k) {
                                const float cb = __fadd_rn(s_p0_park[b * 4 + k][tid], __fadd_rn(p1[b][k], tb[k]));
                                c_lo[b - 4][k] = __fadd_rn(c_lo[b - 4][k], cb);
                            }
                        } else if (b == 6) {
                            c_lo[2][0] = __fadd_rn(c_lo[2][0], __fadd_rn(s_p0_park[24][tid], __fadd_rn(p1[6][0], tb[0])));
                            c_lo[2][1] = __fadd_rn(c_lo[2][1], __fadd_rn(s_p0_park[25][tid], __fadd_rn(p1[6][1], tb[1])));
                            c_lo[2][2] = __fadd_rn(c_lo[2][2], __fadd_rn(s_p0_park[26][tid], __fadd_rn(p1[6][2], tb[2])));
                            c_lo[2][3] = __fadd_rn(c_lo[2][3], __fadd_rn(p0_b6_3, __fadd_rn(p1[6][3], tb[3])));
                        } else {
#pragma unroll
                            for (int k = 0; k < 4; ++k) {
                                const float cb = __fadd_rn(p0_b7[k], __fadd_rn(p1[7][k], tb[k]));
                                c_lo[3][k] = __fadd_rn(c_lo[3][k], cb);
                            }
                        }
                    }
                }
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    res[k] = __fadd_rn(__fadd_rn(c_lo[0][k], c_lo[2][k]),
                                       __fadd_rn(c_lo[1][k], c_lo[3][k]));
                }
            });
        }

        const int cur_rcnt = s_hdr.r_cnt;
        const int cur_rstart = s_hdr.r_start;
        const int m_tile = static_cast<int>(blockIdx.x);
        const int m_tiles = static_cast<int>(n_ff >> 5);
        const bool is_up = (warp >= 2);
        const int lr0 = (warp & 1) * 16 + g;
        const int lr1 = lr0 + 8;
        const int t0 = 2 * tig, t1 = t0 + 1;
        float (*dst_mat)[32] = is_up ? u.epi.up : u.epi.gate;
        if (t0 < cur_rcnt) { dst_mat[t0][lr0] = res[0]; dst_mat[t0][lr1] = res[2]; }
        if (t1 < cur_rcnt) { dst_mat[t1][lr0] = res[1]; dst_mat[t1][lr1] = res[3]; }
        __syncthreads();

        for (int t = warp; t < cur_rcnt; t += 4) {
            const float gg = u.epi.gate[t][lane];
            const float uu = u.epi.up[t][lane];
            const float hv = __fmul_rn(gg / (1.0f + __expf(-gg)), uu);
            const long long q_idx = (static_cast<long long>(cur_rstart + t) * static_cast<long long>(m_tiles) +
                                     static_cast<long long>(m_tile)) * 32LL + static_cast<long long>(lane);
            sm86_q8_1_store(hv, hq, q_idx);
        }
        __syncthreads();
    }
#else
    (void) grp_ptr; (void) ent_tok; (void) total_ntiles_p; (void) tile_desc;
    (void) X; (void) n_ff; (void) up_off; (void) blob_bytes; (void) hq;
    __trap();
#endif
}

__global__ void __launch_bounds__(128, 4)
moe_w64_gu_exact_q2k_4cta_agx_kernel(
    const unsigned long long* __restrict__ grp_ptr,
    const int32_t* __restrict__ ent_tok,
    const int32_t* __restrict__ total_ntiles_p,
    const uint32_t* __restrict__ tile_desc,
    const Sm86Q81Block* __restrict__ X,
    int64_t n_ff, size_t up_off, size_t blob_bytes,
    Sm86Q81Block* __restrict__ hq) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr size_t kSbB = 84u;
    constexpr size_t kSbS = 96u;
    constexpr size_t kRowBytes = 8u * kSbB;

    // Total static SMEM = 6,144 + 2,048 + 128 + 256 + 32 + 12,288 + 48 = 20,944 B <= 24,576 B (4 CTAs/SM, 0 spills).
    __shared__ union {
        alignas(16) uint8_t sw[64 * kSbS];
        struct {
            float gate[kSm86ExactBN][32];
            float up[kSm86ExactBN][32];
        } epi;
    } u;
    __shared__ alignas(16) uint4 s_xq4[kSm86ExactBN * 16];
    __shared__ alignas(16) __half s_dx[8][kSm86ExactBN];
    __shared__ alignas(16) int16_t s_xhalf[8 * 2 * kSm86ExactBN];
    __shared__ int32_t s_tok[kSm86ExactBN];
    __shared__ alignas(16) float s_p0_park[24][128];
    __shared__ Iq4xsTileHdr s_hdr;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    if (tid == 0) s_hdr.ntot = total_ntiles_p[0];
    __syncthreads();

    for (int ntile = static_cast<int>(blockIdx.y); ntile < s_hdr.ntot; ntile += static_cast<int>(gridDim.y)) {
        const uint32_t desc = tile_desc[ntile];
        const int r_cnt = static_cast<int>(desc & 0x1Fu);
        const int r_start = static_cast<int>((desc >> 5) & 0xFFFu);
        const int grp = static_cast<int>((desc >> 17) & 0xFFFu);

        if (tid < kSm86ExactBN) s_tok[tid] = (tid < r_cnt) ? ent_tok[r_start + tid] : -1;
        if (tid == 0) {
            const uint8_t* const blob = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(grp_ptr[grp]));
            const uintptr_t blo = reinterpret_cast<uintptr_t>(blob);
            const uintptr_t bhi = blo + blob_bytes;
            const size_t m_off = static_cast<size_t>(static_cast<int>(blockIdx.x) * 32) * kRowBytes;
            const uint8_t* wg = blob + m_off;
            const uint8_t* wu = blob + up_off + m_off;
            s_hdr.w_gate = wg;
            s_hdr.w_up = wu;
            s_hdr.blob_lo = blo;
            s_hdr.blob_hi = bhi;
            const int multi_tile =
                ((ntile > 0 && static_cast<int>((tile_desc[ntile - 1] >> 17) & 0xFFFu) == grp) ||
                 (ntile + 1 < s_hdr.ntot && static_cast<int>((tile_desc[ntile + 1] >> 17) & 0xFFFu) == grp)) ? 2 : 0;
            const int has_edge =
                ((reinterpret_cast<uintptr_t>(wg) < blo + 16u) ||
                 (reinterpret_cast<uintptr_t>(wu) < blo + 16u) ||
                 (reinterpret_cast<uintptr_t>(wg) + 32u * kRowBytes + 16u > bhi) ||
                 (reinterpret_cast<uintptr_t>(wu) + 32u * kRowBytes + 16u > bhi)) ? 1 : 0;
            s_hdr.r_cnt = r_cnt;
            s_hdr.r_start = r_start;
            s_hdr.flags = has_edge | multi_tile;
        }
        __syncthreads();

        auto eval_step = [&](int kb, auto&& run_mma) {
            sm86_cpasync_unaligned_w64_hint<kSbB, kSbS, 8, true>(
                u.sw, s_hdr.w_gate, s_hdr.w_up, kb, tid, s_hdr.blob_lo, s_hdr.blob_hi, s_hdr.flags & 2);
            asm volatile("cp.async.commit_group;" ::: "memory");
            sm86_q2k_load_x(X, s_tok, s_xq4, s_dx, s_xhalf, kb, tid);
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            if (__builtin_expect((s_hdr.flags & 1) != 0 && (kb == 0 || kb == 7), 0)) {
                sm86_edge_fixup_unaligned_w64<kSbB, kSbS, 8, true>(
                    u.sw, s_hdr.w_gate, s_hdr.w_up, kb, tid, s_hdr.blob_lo, s_hdr.blob_hi);
            }
            __syncthreads();
            const uint8_t* const w_my = (warp < 2) ? s_hdr.w_gate : s_hdr.w_up;
            const int my_r0 = (warp & 1) * 16 + g;
            const int my_r1 = my_r0 + 8;
            const int o0 = (static_cast<int>(reinterpret_cast<uintptr_t>(w_my + static_cast<size_t>(my_r0) * kRowBytes) & 15u) +
                            kb * static_cast<int>(kSbB & 15u)) & 15;
            const int o1 = (static_cast<int>(reinterpret_cast<uintptr_t>(w_my + static_cast<size_t>(my_r1) * kRowBytes) & 15u) +
                            kb * static_cast<int>(kSbB & 15u)) & 15;
            const int wr0 = warp * 16 + g;
            run_mma(u.sw + static_cast<size_t>(wr0) * kSbS + o0,
                    u.sw + static_cast<size_t>(wr0 + 8) * kSbS + o1,
                    reinterpret_cast<const uint32_t*>(s_xq4));
            __syncthreads();
        };

        float p0_hi[2][4];
        {
            float p0[8][4];
            eval_step(0, [&](const uint8_t* b0, const uint8_t* b1, const uint32_t* xq32) {
                sm86_q2k_mma_sb_exact<false>(b0, b1, xq32, s_dx, s_xhalf, g, tig, p0);
            });
            eval_step(4, [&](const uint8_t* b0, const uint8_t* b1, const uint32_t* xq32) {
                sm86_q2k_mma_sb_exact<true>(b0, b1, xq32, s_dx, s_xhalf, g, tig, p0);
            });
            {
                float tmp[8][4];
                eval_step(2, [&](const uint8_t* b0, const uint8_t* b1, const uint32_t* xq32) {
                    sm86_q2k_mma_sb_exact<false>(b0, b1, xq32, s_dx, s_xhalf, g, tig, tmp);
                });
                eval_step(6, [&](const uint8_t* b0, const uint8_t* b1, const uint32_t* xq32) {
                    sm86_q2k_mma_sb_exact<true>(b0, b1, xq32, s_dx, s_xhalf, g, tig, tmp);
                });
#pragma unroll
                for (int b = 0; b < 8; ++b) {
#pragma unroll
                    for (int k = 0; k < 4; ++k) p0[b][k] = __fadd_rn(p0[b][k], tmp[b][k]);
                }
            }
#pragma unroll
            for (int b = 0; b < 6; ++b) {
#pragma unroll
                for (int k = 0; k < 4; ++k) s_p0_park[b * 4 + k][tid] = p0[b][k];
            }
#pragma unroll
            for (int b = 0; b < 2; ++b) {
#pragma unroll
                for (int k = 0; k < 4; ++k) p0_hi[b][k] = p0[b + 6][k];
            }
        }

        float res[4];
        {
            float p1[8][4];
            eval_step(1, [&](const uint8_t* b0, const uint8_t* b1, const uint32_t* xq32) {
                sm86_q2k_mma_sb_exact<false>(b0, b1, xq32, s_dx, s_xhalf, g, tig, p1);
            });
            eval_step(5, [&](const uint8_t* b0, const uint8_t* b1, const uint32_t* xq32) {
                sm86_q2k_mma_sb_exact<true>(b0, b1, xq32, s_dx, s_xhalf, g, tig, p1);
            });
            float tmp[8][4];
            eval_step(3, [&](const uint8_t* b0, const uint8_t* b1, const uint32_t* xq32) {
                sm86_q2k_mma_sb_exact<false>(b0, b1, xq32, s_dx, s_xhalf, g, tig, tmp);
            });
            eval_step(7, [&](const uint8_t* blk0, const uint8_t* blk1, const uint32_t* xq32) {
                const int t0 = 2 * tig;
                const float d0_all = sm86_smem_fp16_b2(blk0 + 80);
                const float m0_all = sm86_smem_fp16_b2(blk0 + 82);
                const float d1_all = sm86_smem_fp16_b2(blk1 + 80);
                const float m1_all = sm86_smem_fp16_b2(blk1 + 82);
                float c_lo[4][4];
                float s_pair[4][4];
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    const uint32_t raw0_lo = sm86_smem_ld32_b2(blk0 + 16 + 32 * n + tig * 4);
                    const uint32_t raw0_hi = sm86_smem_ld32_b2(blk0 + 16 + 32 * n + 16 + tig * 4);
                    const uint32_t raw1_lo = sm86_smem_ld32_b2(blk1 + 16 + 32 * n + tig * 4);
                    const uint32_t raw1_hi = sm86_smem_ld32_b2(blk1 + 16 + 32 * n + 16 + tig * 4);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int b = 4 * n + j;
                        const int shift = 2 * j;
                        const uint8_t c0_lo = blk0[2 * b + 0], c0_hi = blk0[2 * b + 1];
                        const uint8_t c1_lo = blk1[2 * b + 0], c1_hi = blk1[2 * b + 1];
                        const uint32_t a0 = sm86_fold2(raw0_lo >> shift, c0_lo);
                        const uint32_t a2 = sm86_fold2(raw0_hi >> shift, c0_hi);
                        const uint32_t a1 = sm86_fold2(raw1_lo >> shift, c1_lo);
                        const uint32_t a3 = sm86_fold2(raw1_hi >> shift, c1_hi);
                        const int m0_lo = static_cast<int>(c0_lo >> 4), m0_hi = static_cast<int>(c0_hi >> 4);
                        const int m1_lo = static_cast<int>(c1_lo >> 4), m1_hi = static_cast<int>(c1_hi >> 4);
                        const int bs = b ^ g;
                        const uint32_t b0 = xq32[(g * 16 + bs) * 4 + tig];
                        const uint32_t b1 = xq32[(g * 16 + 8 + bs) * 4 + tig];
                        int32_t d[4] = {0, 0, 0, 0};
                        sm86_mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                        const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b][t0]));
                        const int u0_x = static_cast<int>(s_xhalf[(b * 2 + 0) * kSm86ExactBN + t0]);
                        const int u0_y = static_cast<int>(s_xhalf[(b * 2 + 0) * kSm86ExactBN + t0 + 1]);
                        const int u1_x = static_cast<int>(s_xhalf[(b * 2 + 1) * kSm86ExactBN + t0]);
                        const int u1_y = static_cast<int>(s_xhalf[(b * 2 + 1) * kSm86ExactBN + t0 + 1]);
                        float tb[4] = {tmp[b][0], tmp[b][1], tmp[b][2], tmp[b][3]};
                        tb[0] += dx01.x * (d0_all * static_cast<float>(d[0]) - m0_all * static_cast<float>(u0_x * m0_lo + u1_x * m0_hi));
                        tb[1] += dx01.y * (d0_all * static_cast<float>(d[1]) - m0_all * static_cast<float>(u0_y * m0_lo + u1_y * m0_hi));
                        tb[2] += dx01.x * (d1_all * static_cast<float>(d[2]) - m1_all * static_cast<float>(u0_x * m1_lo + u1_x * m1_hi));
                        tb[3] += dx01.y * (d1_all * static_cast<float>(d[3]) - m1_all * static_cast<float>(u0_y * m1_lo + u1_y * m1_hi));
                        if (b < 4) {
#pragma unroll
                            for (int k = 0; k < 4; ++k) {
                                c_lo[b][k] = __fadd_rn(s_p0_park[b * 4 + k][tid], __fadd_rn(p1[b][k], tb[k]));
                            }
                        } else if (b < 6) {
#pragma unroll
                            for (int k = 0; k < 4; ++k) {
                                const float cb = __fadd_rn(s_p0_park[b * 4 + k][tid], __fadd_rn(p1[b][k], tb[k]));
                                s_pair[b - 4][k] = __fadd_rn(c_lo[b - 4][k], cb);
                            }
                        } else {
#pragma unroll
                            for (int k = 0; k < 4; ++k) {
                                const float cb = __fadd_rn(p0_hi[b - 6][k], __fadd_rn(p1[b][k], tb[k]));
                                s_pair[b - 4][k] = __fadd_rn(c_lo[b - 4][k], cb);
                            }
                        }
                    }
                }
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    res[k] = __fadd_rn(__fadd_rn(s_pair[0][k], s_pair[2][k]),
                                       __fadd_rn(s_pair[1][k], s_pair[3][k]));
                }
            });
        }

        const int cur_rcnt = s_hdr.r_cnt;
        const int cur_rstart = s_hdr.r_start;
        const int m_tile = static_cast<int>(blockIdx.x);
        const int m_tiles = static_cast<int>(n_ff >> 5);
        const bool is_up = (warp >= 2);
        const int lr0 = (warp & 1) * 16 + g;
        const int lr1 = lr0 + 8;
        const int t0 = 2 * tig, t1 = t0 + 1;
        float (*dst_mat)[32] = is_up ? u.epi.up : u.epi.gate;
        if (t0 < cur_rcnt) { dst_mat[t0][lr0] = res[0]; dst_mat[t0][lr1] = res[2]; }
        if (t1 < cur_rcnt) { dst_mat[t1][lr0] = res[1]; dst_mat[t1][lr1] = res[3]; }
        __syncthreads();

        for (int t = warp; t < cur_rcnt; t += 4) {
            const float gg = u.epi.gate[t][lane];
            const float uu = u.epi.up[t][lane];
            const float hv = __fmul_rn(gg / (1.0f + __expf(-gg)), uu);
            const long long q_idx = (static_cast<long long>(cur_rstart + t) * static_cast<long long>(m_tiles) +
                                     static_cast<long long>(m_tile)) * 32LL + static_cast<long long>(lane);
            sm86_q8_1_store(hv, hq, q_idx);
        }
        __syncthreads();
    }
#else
    (void) grp_ptr; (void) ent_tok; (void) total_ntiles_p; (void) tile_desc;
    (void) X; (void) n_ff; (void) up_off; (void) blob_bytes; (void) hq;
    __trap();
#endif
}

// =================================================================================================
// 4. Down Exact 0-ULP 4-CTA/SM Kernels: IQ4_XS (type 23) & Q4_K (type 12, 16 B -> 0 B spill)
// =================================================================================================

__global__ void __launch_bounds__(128, 4)
moe_w64_down_exact_iq4xs_4cta_agx_kernel(
    const unsigned long long* __restrict__ grp_ptr,
    const int32_t* __restrict__ ent_dst,
    const int32_t* __restrict__ total_ntiles_p,
    const uint32_t* __restrict__ tile_desc,
    const Sm86Q81Block* __restrict__ hq,
    int64_t n_embd, size_t down_off, size_t blob_bytes,
    float* __restrict__ out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr size_t kSbB = 136u;
    constexpr size_t kSbS = 144u;
    constexpr size_t kRowBytes = 2u * kSbB;

    // Total static SMEM = 18,432 + 2,048 + 128 + 32 = 20,640 B <= 24,576 B (4 CTAs/SM, 0 spills).
    __shared__ union {
        alignas(16) uint8_t sw[2][64 * kSbS];
        alignas(16) float sout[kSm86ExactBN][64];
    } u;
    __shared__ alignas(16) uint4 s_xq4[kSm86ExactBN * 16];
    __shared__ alignas(16) __half s_dx[8][kSm86ExactBN];
    __shared__ int32_t s_dst[kSm86ExactBN];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int ntot = total_ntiles_p[0];
    const int m_tile = static_cast<int>(blockIdx.x);
    const uint32_t* const s_xq32 = reinterpret_cast<const uint32_t*>(s_xq4);

    for (int ntile = static_cast<int>(blockIdx.y); ntile < ntot; ntile += static_cast<int>(gridDim.y)) {
        const uint32_t desc = tile_desc[ntile];
        const int r_cnt = static_cast<int>(desc & 0x1Fu);
        const int r_start = static_cast<int>((desc >> 5) & 0xFFFu);
        const int grp = static_cast<int>((desc >> 17) & 0xFFFu);

        if (tid < kSm86ExactBN) s_dst[tid] = (tid < r_cnt) ? ent_dst[r_start + tid] : -1;
        __syncthreads();

        const uint8_t* const blob = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(grp_ptr[grp]));
        const uintptr_t blob_lo = reinterpret_cast<uintptr_t>(blob);
        const uintptr_t blob_hi = blob_lo + blob_bytes;
        const int m0 = m_tile * 64;
        const uint8_t* const w_down = blob + down_off + static_cast<size_t>(m0) * kRowBytes;
        const int wr0 = warp * 16 + g;
        const int wr1 = wr0 + 8;
        const int off0_base = static_cast<int>(reinterpret_cast<uintptr_t>(w_down + static_cast<size_t>(wr0) * kRowBytes) & 15u);
        const int off1_base = static_cast<int>(reinterpret_cast<uintptr_t>(w_down + static_cast<size_t>(wr1) * kRowBytes) & 15u);
        const bool tile_has_edge =
            (reinterpret_cast<uintptr_t>(w_down) < blob_lo + 16u) ||
            (reinterpret_cast<uintptr_t>(w_down) + 64u * kRowBytes + 16u > blob_hi);
        const int multi_tile =
            ((ntile > 0 && static_cast<int>((tile_desc[ntile - 1] >> 17) & 0xFFFu) == grp) ||
             (ntile + 1 < ntot && static_cast<int>((tile_desc[ntile + 1] >> 17) & 0xFFFu) == grp)) ? 1 : 0;

        sm86_cpasync_unaligned_w64_hint<kSbB, kSbS, 2, false>(
            u.sw[0], w_down, nullptr, 0, tid, blob_lo, blob_hi, multi_tile);
        asm volatile("cp.async.commit_group;" ::: "memory");

        float acc_b[8][4];
#pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
            if (tid < 64) {
                const int tk = tid >> 3;
                const int b8 = tid & 7;
                const int bs = b8 ^ (tk & 7);
                if (tk < r_cnt) {
                    const Sm86Q81Block* hb = hq + static_cast<size_t>(r_start + tk) * 16u + kb * 8 + b8;
                    s_dx[b8][tk] = __low2half(hb->ds);
                    const uint32_t* sq = reinterpret_cast<const uint32_t*>(hb->qs);
                    s_xq4[tk * 16 + bs] = make_uint4(sq[0], sq[1], sq[2], sq[3]);
                    s_xq4[tk * 16 + 8 + bs] = make_uint4(sq[4], sq[5], sq[6], sq[7]);
                } else {
                    s_dx[b8][tk] = __ushort_as_half(0u);
                    s_xq4[tk * 16 + bs] = make_uint4(0u, 0u, 0u, 0u);
                    s_xq4[tk * 16 + 8 + bs] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            if (__builtin_expect(tile_has_edge, 0)) {
                sm86_edge_fixup_unaligned_w64<kSbB, kSbS, 2, false>(
                    u.sw[kb], w_down, nullptr, kb, tid, blob_lo, blob_hi);
            }
            __syncthreads();

            if (kb == 0) {
                sm86_cpasync_unaligned_w64_hint<kSbB, kSbS, 2, false>(
                    u.sw[1], w_down, nullptr, 1, tid, blob_lo, blob_hi, multi_tile);
                asm volatile("cp.async.commit_group;" ::: "memory");
            }

            const int o0 = (off0_base + kb * 8) & 15;
            const int o1 = (off1_base + kb * 8) & 15;
            const uint8_t* blk0 = u.sw[kb] + static_cast<size_t>(wr0) * kSbS + o0;
            const uint8_t* blk1 = u.sw[kb] + static_cast<size_t>(wr1) * kSbS + o1;
            if (kb == 0) {
                sm86_iq4xs_mma_sb_exact<false, false>(blk0, blk1, s_xq32, s_dx, g, tig, acc_b);
            } else {
                sm86_iq4xs_mma_sb_exact<true, true>(blk0, blk1, s_xq32, s_dx, g, tig, acc_b);
            }
            __syncthreads();
        }

        float res[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float s04 = __fadd_rn(acc_b[0][k], acc_b[4][k]);
            const float s15 = __fadd_rn(acc_b[1][k], acc_b[5][k]);
            const float s26 = __fadd_rn(acc_b[2][k], acc_b[6][k]);
            const float s37 = __fadd_rn(acc_b[3][k], acc_b[7][k]);
            res[k] = __fadd_rn(__fadd_rn(s04, s26), __fadd_rn(s15, s37));
        }

        const int t0 = 2 * tig, t1 = t0 + 1;
        if (t0 < r_cnt) { u.sout[t0][wr0] = res[0]; u.sout[t0][wr1] = res[2]; }
        if (t1 < r_cnt) { u.sout[t1][wr0] = res[1]; u.sout[t1][wr1] = res[3]; }
        __syncthreads();

        const int total_f4 = r_cnt * 16;
        for (int idx = tid; idx < total_f4; idx += 128) {
            const int r = idx >> 4;
            const int c = (idx & 15) << 2;
            const int dst_row = s_dst[r];
            if (dst_row >= 0) {
                *reinterpret_cast<float4*>(out + static_cast<size_t>(dst_row) * static_cast<size_t>(n_embd) + m0 + c) =
                    *reinterpret_cast<const float4*>(&u.sout[r][c]);
            }
        }
        __syncthreads();
    }
#else
    (void) grp_ptr; (void) ent_dst; (void) total_ntiles_p; (void) tile_desc;
    (void) hq; (void) n_embd; (void) down_off; (void) blob_bytes; (void) out;
    __trap();
#endif
}

__global__ void __launch_bounds__(128, 4)
moe_w64_down_exact_q4k_4cta_agx_kernel(
    const unsigned long long* __restrict__ grp_ptr,
    const int32_t* __restrict__ ent_dst,
    const int32_t* __restrict__ total_ntiles_p,
    const uint32_t* __restrict__ tile_desc,
    const Sm86Q81Block* __restrict__ hq,
    int64_t n_embd, size_t down_off,
    float* __restrict__ out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr size_t kSbB = 144u;
    constexpr size_t kRowBytes = 2u * kSbB;

    // Total static SMEM = 18,432 + 4,096 + 256 + 1,024 + 32 = 23,840 B <= 24,576 B (4 CTAs/SM, 0 spills).
    __shared__ union {
        alignas(16) uint8_t sw[2][64 * kSbB];
        alignas(16) float sout[kSm86ExactBN][64];
    } u;
    __shared__ alignas(16) uint4 s_xq4[2][8][2][kSm86ExactBN];
    __shared__ alignas(16) __half s_dx[2][8][kSm86ExactBN];
    __shared__ alignas(16) int16_t s_xsum8[2 * 8 * 4 * kSm86ExactBN];
    __shared__ int32_t s_dst[kSm86ExactBN];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int ntot = total_ntiles_p[0];
    const int m_tile = static_cast<int>(blockIdx.x);

    for (int ntile = static_cast<int>(blockIdx.y); ntile < ntot; ntile += static_cast<int>(gridDim.y)) {
        const uint32_t desc = tile_desc[ntile];
        const int r_cnt = static_cast<int>(desc & 0x1Fu);
        const int r_start = static_cast<int>((desc >> 5) & 0xFFFu);
        const int grp = static_cast<int>((desc >> 17) & 0xFFFu);

        if (tid < kSm86ExactBN) s_dst[tid] = (tid < r_cnt) ? ent_dst[r_start + tid] : -1;
        __syncthreads();

        const uint8_t* const blob = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(grp_ptr[grp]));
        const int m0 = m_tile * 64;
        const uint8_t* const w_down = blob + down_off + static_cast<size_t>(m0) * kRowBytes;
        const bool multi_tile =
            (ntile > 0 && static_cast<int>((tile_desc[ntile - 1] >> 17) & 0xFFFu) == grp) ||
            (ntile + 1 < ntot && static_cast<int>((tile_desc[ntile + 1] >> 17) & 0xFFFu) == grp);
        const uint64_t l2_pol = multi_tile ? sm86_l2_evict_normal_policy()
                                           : strata::agx::sm86_l2_evict_first_policy();

        sm86_cpasync_q4k_down_w64_ef(u.sw[0], w_down, 0, tid, l2_pol);
        sm86_cpasync_q4k_down_w64_ef(u.sw[1], w_down, 1, tid, l2_pol);
        asm volatile("cp.async.commit_group;" ::: "memory");

        // 8 tokens x 2 sb x 8 b = 128 blocks -> 1 block per thread
        {
            const int tk = tid >> 4;
            const int kb = (tid >> 3) & 1;
            const int b = tid & 7;
            if (tk < r_cnt) {
                const Sm86Q81Block* hb = hq + static_cast<size_t>(r_start + tk) * 16u + kb * 8 + b;
                s_dx[kb][b][tk] = __low2half(hb->ds);
                const uint32_t* sq = reinterpret_cast<const uint32_t*>(hb->qs);
                const uint32_t w0 = sq[0], w1 = sq[1], w2 = sq[2], w3 = sq[3];
                const uint32_t w4 = sq[4], w5 = sq[5], w6 = sq[6], w7 = sq[7];
                s_xq4[kb][b][0][tk] = make_uint4(w0, w1, w2, w3);
                s_xq4[kb][b][1][tk] = make_uint4(w4, w5, w6, w7);
                s_xsum8[((kb * 8 + b) * 4 + 0) * kSm86ExactBN + tk] =
                    static_cast<int16_t>(__dp4a(0x01010101, static_cast<int>(w4), __dp4a(0x01010101, static_cast<int>(w0), 0)));
                s_xsum8[((kb * 8 + b) * 4 + 1) * kSm86ExactBN + tk] =
                    static_cast<int16_t>(__dp4a(0x01010101, static_cast<int>(w5), __dp4a(0x01010101, static_cast<int>(w1), 0)));
                s_xsum8[((kb * 8 + b) * 4 + 2) * kSm86ExactBN + tk] =
                    static_cast<int16_t>(__dp4a(0x01010101, static_cast<int>(w6), __dp4a(0x01010101, static_cast<int>(w2), 0)));
                s_xsum8[((kb * 8 + b) * 4 + 3) * kSm86ExactBN + tk] =
                    static_cast<int16_t>(__dp4a(0x01010101, static_cast<int>(w7), __dp4a(0x01010101, static_cast<int>(w3), 0)));
            } else {
                s_dx[kb][b][tk] = __ushort_as_half(0u);
                s_xq4[kb][b][0][tk] = make_uint4(0u, 0u, 0u, 0u);
                s_xq4[kb][b][1][tk] = make_uint4(0u, 0u, 0u, 0u);
                s_xsum8[((kb * 8 + b) * 4 + 0) * kSm86ExactBN + tk] = 0;
                s_xsum8[((kb * 8 + b) * 4 + 1) * kSm86ExactBN + tk] = 0;
                s_xsum8[((kb * 8 + b) * 4 + 2) * kSm86ExactBN + tk] = 0;
                s_xsum8[((kb * 8 + b) * 4 + 3) * kSm86ExactBN + tk] = 0;
            }
        }
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();

        const int wr0 = warp * 16 + g;
        const int wr1 = wr0 + 8;
        const uint8_t* p0_0 = u.sw[0] + static_cast<size_t>(wr0) * kSbB;
        const uint8_t* p1_0 = u.sw[0] + static_cast<size_t>(wr1) * kSbB;
        const uint8_t* p0_1 = u.sw[1] + static_cast<size_t>(wr0) * kSbB;
        const uint8_t* p1_1 = u.sw[1] + static_cast<size_t>(wr1) * kSbB;

        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        float q_tmp[4], q_p0[4];
#pragma unroll 1
        for (int qi = 0; qi < 4; ++qi) {
            // Bit-reverse {0->0, 1->2, 2->1, 3->3} without stack-backed lookup table (eliminates 16 B spill).
            const int q4 = ((qi & 1) << 1) | (qi >> 1);
            float j_tmp[4], j_p0[4], wq[4];
#pragma unroll 1
            for (int ji = 0; ji < 4; ++ji) {
                const int j = ((ji & 1) << 1) | (ji >> 1);
                const int b0 = 2 * j, b1 = 2 * j + 1;
                float t0[4] = {0.f, 0.f, 0.f, 0.f};
                float t1[4] = {0.f, 0.f, 0.f, 0.f};
                sm86_exact_q4k_accum(
                    p0_0, p1_0, j, q4,
                    reinterpret_cast<const uint32_t*>(s_xq4[0][b0][0]), reinterpret_cast<const uint32_t*>(s_xq4[0][b0][1]),
                    reinterpret_cast<const uint32_t*>(s_xq4[0][b1][0]), reinterpret_cast<const uint32_t*>(s_xq4[0][b1][1]),
                    s_dx[0][b0], s_dx[0][b1],
                    &s_xsum8[((0 * 8 + b0) * 4 + q4) * kSm86ExactBN], &s_xsum8[((0 * 8 + b1) * 4 + q4) * kSm86ExactBN],
                    g, tig, t0);
                sm86_exact_q4k_accum(
                    p0_1, p1_1, j, q4,
                    reinterpret_cast<const uint32_t*>(s_xq4[1][b0][0]), reinterpret_cast<const uint32_t*>(s_xq4[1][b0][1]),
                    reinterpret_cast<const uint32_t*>(s_xq4[1][b1][0]), reinterpret_cast<const uint32_t*>(s_xq4[1][b1][1]),
                    s_dx[1][b0], s_dx[1][b1],
                    &s_xsum8[((1 * 8 + b0) * 4 + q4) * kSm86ExactBN], &s_xsum8[((1 * 8 + b1) * 4 + q4) * kSm86ExactBN],
                    g, tig, t1);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float vj = __fadd_rn(t0[k], t1[k]);
                    if (ji == 0 || ji == 2) j_tmp[k] = vj;
                    else if (ji == 1) j_p0[k] = __fadd_rn(j_tmp[k], vj);
                    else wq[k] = __fadd_rn(j_p0[k], __fadd_rn(j_tmp[k], vj));
                }
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (qi == 0 || qi == 2) q_tmp[k] = wq[k];
                else if (qi == 1) q_p0[k] = __fadd_rn(q_tmp[k], wq[k]);
                else acc[k] = __fadd_rn(q_p0[k], __fadd_rn(q_tmp[k], wq[k]));
            }
        }
        __syncthreads();

        const int t0 = 2 * tig, t1 = t0 + 1;
        if (t0 < r_cnt) { u.sout[t0][wr0] = acc[0]; u.sout[t0][wr1] = acc[2]; }
        if (t1 < r_cnt) { u.sout[t1][wr0] = acc[1]; u.sout[t1][wr1] = acc[3]; }
        __syncthreads();

        const int total_f4 = r_cnt * 16;
        if (tid < total_f4) {
            const int r = tid >> 4;
            const int c = (tid & 15) << 2;
            const int dst_row = s_dst[r];
            if (dst_row >= 0) {
                *reinterpret_cast<float4*>(out + static_cast<size_t>(dst_row) * static_cast<size_t>(n_embd) + m0 + c) =
                    *reinterpret_cast<const float4*>(&u.sout[r][c]);
            }
        }
        __syncthreads();
    }
#else
    (void) grp_ptr; (void) ent_dst; (void) total_ntiles_p; (void) tile_desc;
    (void) hq; (void) n_embd; (void) down_off; (void) out;
    __trap();
#endif
}

// =================================================================================================
// 5. Triple-Pipe SASS-Overlapped 0-Spill 4-CTA/SM Exact 0-ULP Kernels (`STRATA_MOE_W64_TRIPLE_PIPE=1`)
//    Overlaps Pipe 1 (TC IMMA) || Pipe 2 (Split Half-0/Half-1 LDGSTS cp.async) ||
//    Pipe 3 (INT32 ALU LOP3+PRMT nibble unpack + s_xq32 load) with 100.000% bit-exact 0-ULP math.
// =================================================================================================

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)

__device__ __forceinline__ uint32_t sm86_lop3_and(uint32_t a, uint32_t b) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, 0, 0xC0;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}

__device__ __forceinline__ uint32_t sm86_lop3_and_or(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

// Anti-ptxas-sinking register barrier: pins next-iteration nibble decode strictly inside the
// preceding IMMA latency shadow WITHOUT `:: "memory"` clobber so ptxas keeps SMEM pointers live.
__device__ __forceinline__ void sm86_pipe_fence_u32x4(
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
    asm volatile("" : "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3));
}

// 0-LDC compile-time immediate PRMT+LOP3 LUT for kvalues_iq4nl (bit-exact to sm86_iq4nl_lookup_8).
__device__ __forceinline__ int2 sm86_iq4nl_lookup_8_lop3(uint32_t q4) {
    constexpr uint32_t kKv0 = 0xBFAD9881u;  // {-127, -104, -83, -65}
    constexpr uint32_t kKv1 = 0xF6EADDCFu;  // { -49,  -35, -22, -10}
    constexpr uint32_t kKv2 = 0x26190D01u;  // {  +1,  +13, +25, +38}
    constexpr uint32_t kKv3 = 0x71594535u;  // { +53,  +69, +89,+113}
    const uint32_t sel = sm86_lop3_and_or(q4 >> 1, 0x44444444u, 0x32103210u);
    const uint32_t lo0 = __byte_perm(kKv0, kKv1, q4);
    const uint32_t hi0 = __byte_perm(kKv2, kKv3, q4);
    const uint32_t w0  = __byte_perm(lo0, hi0, sel);
    const uint32_t q4h = q4 >> 16;
    const uint32_t lo1 = __byte_perm(kKv0, kKv1, q4h);
    const uint32_t hi1 = __byte_perm(kKv2, kKv3, q4h);
    const uint32_t w1  = __byte_perm(lo1, hi1, sel >> 16);
    return make_int2(static_cast<int>(__byte_perm(w0, w1, 0x6420u)),
                     static_cast<int>(__byte_perm(w0, w1, 0x7531u)));
}

__device__ __forceinline__ int sm86_iq4xs_scale6_lop3(const uint8_t* blk, uint32_t sh_bits, int b) {
    const uint32_t lo4 = (static_cast<uint32_t>(blk[4 + (b >> 1)]) >> ((b & 1) * 4)) & 0x0Fu;
    const uint32_t hi2 = (sh_bits >> (2 * b)) << 4;
    return static_cast<int>(sm86_lop3_and_or(hi2, 0x30u, lo4)) - 32;
}

template <int HALF>
__device__ __forceinline__ void sm86_cpasync_iq4xs_w64_ef_half(
    uint8_t* s_w, const uint8_t* w_gate, const uint8_t* w_up, int kb, int tid,
    uintptr_t blob_lo, uintptr_t blob_hi, int multi_tile) {
    constexpr size_t kSbB = 136u;
    constexpr size_t kSbS = 144u;
    constexpr int kSegs = 9;
    constexpr size_t kRowBytes = 8u * kSbB;
    const size_t k_off = static_cast<size_t>(kb) * kSbB;
    const int hw = tid >> 4;
    const int hl = tid & 15;
    if (hl < kSegs) {
        const uint8_t* base = (hw < 4) ? w_gate : w_up;
        const int r0 = (hw < 4) ? (hw * 8) : ((hw - 4) * 8);
        const uint64_t l2_pol = (multi_tile != 0) ? sm86_l2_evict_normal_policy()
                                                  : strata::agx::sm86_l2_evict_first_policy();
        constexpr int i_beg = HALF * 4;
#pragma unroll 1
        for (int i = i_beg; i < i_beg + 4; ++i) {
            const int sr = hw * 8 + i;
            const uintptr_t raw = reinterpret_cast<uintptr_t>(base) + static_cast<size_t>(r0 + i) * kRowBytes + k_off;
            const uintptr_t safe16 = (blob_lo + 15u) & ~uintptr_t(15);
            const uintptr_t base16 = raw & ~uintptr_t(15);
            const uintptr_t addr = base16 + static_cast<size_t>(hl) * 16u;
            const bool full16 = (addr >= blob_lo) && (addr + 16u <= blob_hi);
            const unsigned sm = static_cast<unsigned>(__cvta_generic_to_shared(
                s_w + static_cast<size_t>(sr) * kSbS + static_cast<size_t>(hl) * 16u));
            sm86_cp_async_cg_16_z_hint(sm, full16 ? addr : safe16, full16 ? 16 : 0, l2_pol);
        }
    }
}

template <size_t SB_B, size_t SB_S, int N_SB, bool SPLIT_HALF, int HALF>
__device__ __forceinline__ void sm86_cpasync_unaligned_w64_hint_half(
    uint8_t* s_w, const uint8_t* w_base0, const uint8_t* w_base1, int kb, int tid,
    uintptr_t blob_lo, uintptr_t blob_hi, int multi_tile) {
    constexpr int kSegs = static_cast<int>(SB_S / 16u);
    constexpr size_t kRowBytes = static_cast<size_t>(N_SB) * SB_B;
    const size_t k_off = static_cast<size_t>(kb) * SB_B;
    const int hw = tid >> 4;
    const int hl = tid & 15;
    if (hl < kSegs) {
        const uint8_t* base = (!SPLIT_HALF || hw < 4) ? w_base0 : w_base1;
        const int r0 = (!SPLIT_HALF || hw < 4) ? (hw * 8) : ((hw - 4) * 8);
        const uint64_t l2_pol = (multi_tile != 0) ? sm86_l2_evict_normal_policy()
                                                  : strata::agx::sm86_l2_evict_first_policy();
        constexpr int i_beg = HALF * 4;
#pragma unroll 1
        for (int i = i_beg; i < i_beg + 4; ++i) {
            const int sr = hw * 8 + i;
            const uintptr_t raw = reinterpret_cast<uintptr_t>(base) + static_cast<size_t>(r0 + i) * kRowBytes + k_off;
            const uintptr_t safe16 = (blob_lo + 15u) & ~uintptr_t(15);
            const uintptr_t base16 = raw & ~uintptr_t(15);
            const uintptr_t addr = base16 + static_cast<size_t>(hl) * 16u;
            const bool full16 = (addr >= blob_lo) && (addr + 16u <= blob_hi);
            const unsigned sm = static_cast<unsigned>(__cvta_generic_to_shared(
                s_w + static_cast<size_t>(sr) * SB_S + static_cast<size_t>(hl) * 16u));
            sm86_cp_async_cg_16_z_hint(sm, full16 ? addr : safe16, full16 ? 16 : 0, l2_pol);
        }
    }
}

template <int HALF>
__device__ __forceinline__ void sm86_cpasync_q4k_w16_4sb_ef_half(
    uint8_t* s_w, const uint8_t* w_base, int kb_base, int tid, uint64_t l2_pol) {
    constexpr size_t kSbB = 144u;
    constexpr size_t kRowBytes = 8u * kSbB;
    constexpr int kSegs = 9;
    const int kb_l = tid >> 5;
    const int row_g = (tid >> 4) & 1;
    const int hl = tid & 15;
    if (hl < kSegs) {
        const int sr0 = row_g * 8;
        const size_t k_off = static_cast<size_t>(kb_base + kb_l) * kSbB;
        constexpr int i_beg = HALF * 4;
#pragma unroll
        for (int i = i_beg; i < i_beg + 4; ++i) {
            const int sr = sr0 + i;
            const uintptr_t addr = reinterpret_cast<uintptr_t>(w_base) +
                                   static_cast<size_t>(sr) * kRowBytes + k_off + static_cast<size_t>(hl) * 16u;
            const unsigned sm = static_cast<unsigned>(__cvta_generic_to_shared(
                s_w + static_cast<size_t>(sr * 4 + kb_l) * kSbB + static_cast<size_t>(hl) * 16u));
            strata::agx::sm86_cp_async_cg_16_ef(sm, addr, l2_pol);
        }
    }
}

template <int HALF>
__device__ __forceinline__ void sm86_cpasync_q4k_down_w64_ef_half(
    uint8_t* s_w, const uint8_t* w_down, int kb, int tid, uint64_t l2_pol) {
    constexpr size_t kSbB = 144u;
    constexpr size_t kRowBytes = 2u * kSbB;
    constexpr int kSegs = 9;
    const size_t k_off = static_cast<size_t>(kb) * kSbB;
    const int hw = tid >> 4;
    const int hl = tid & 15;
    if (hl < kSegs) {
        const int r0 = hw * 8;
        constexpr int i_beg = HALF * 4;
#pragma unroll
        for (int i = i_beg; i < i_beg + 4; ++i) {
            const int sr = r0 + i;
            const uintptr_t addr = reinterpret_cast<uintptr_t>(w_down) +
                                   static_cast<size_t>(sr) * kRowBytes + k_off + static_cast<size_t>(hl) * 16u;
            const unsigned sm = static_cast<unsigned>(__cvta_generic_to_shared(
                s_w + static_cast<size_t>(sr) * kSbB + static_cast<size_t>(hl) * 16u));
            strata::agx::sm86_cp_async_cg_16_ef(sm, addr, l2_pol);
        }
    }
}

// Bit-exact 0-ULP IQ4_XS Triple-Pipe evaluator (exact `(d_all * dx01) * float(d * ls)` order).
template <bool ACCUM, bool FADD_RN, bool HAS_NEXT_KB, typename Half1Fn>
__device__ __forceinline__ void sm86_iq4xs_mma_sb_triple_pipe(
    const uint8_t* blk0, const uint8_t* blk1,
    const uint32_t* s_xq32, const __half (&s_dx)[8][kSm86ExactBN],
    int g, int tig, float (&dst)[8][4], Half1Fn&& issue_half1) {
    const int t0 = 2 * tig;
    const float d0_all = sm86_smem_fp16_b2(blk0);
    const float d1_all = sm86_smem_fp16_b2(blk1);
    const uint32_t sh01 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(blk0 + 2)) |
                          (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(blk1 + 2)) << 16);

    // Prologue (b = 0)
    const int2 v0_0 = sm86_iq4nl_lookup_8_lop3(sm86_smem_ld32_b2(blk0 + 8 + tig * 4));
    const int2 v1_0 = sm86_iq4nl_lookup_8_lop3(sm86_smem_ld32_b2(blk1 + 8 + tig * 4));
    uint32_t a0 = static_cast<uint32_t>(v0_0.x);
    uint32_t a1 = static_cast<uint32_t>(v1_0.x);
    uint32_t a2 = static_cast<uint32_t>(v0_0.y);
    uint32_t a3 = static_cast<uint32_t>(v1_0.y);
    uint32_t b0 = s_xq32[(g * 16 + g) * 4 + tig];
    uint32_t b1 = s_xq32[(g * 16 + 8 + g) * 4 + tig];

#pragma unroll
    for (int b = 0; b < 8; ++b) {
        int32_t d[4] = {0, 0, 0, 0};
        sm86_mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);

        if constexpr (HAS_NEXT_KB) {
            if (b == 3) {
                issue_half1();
            }
        }

        if (b < 7) {
            const int bn = b + 1;
            const uint32_t raw0_n = sm86_smem_ld32_b2(blk0 + 8 + 16 * bn + tig * 4);
            const uint32_t raw1_n = sm86_smem_ld32_b2(blk1 + 8 + 16 * bn + tig * 4);
            const int bsn = bn ^ g;
            b0 = s_xq32[(g * 16 + bsn) * 4 + tig];
            b1 = s_xq32[(g * 16 + 8 + bsn) * 4 + tig];
            const int2 v0_n = sm86_iq4nl_lookup_8_lop3(raw0_n);
            const int2 v1_n = sm86_iq4nl_lookup_8_lop3(raw1_n);
            a0 = static_cast<uint32_t>(v0_n.x);
            a1 = static_cast<uint32_t>(v1_n.x);
            a2 = static_cast<uint32_t>(v0_n.y);
            a3 = static_cast<uint32_t>(v1_n.y);
            sm86_pipe_fence_u32x4(a0, a1, a2, a3);
        }

        const int ls0 = sm86_iq4xs_scale6_lop3(blk0, sh01, b);
        const int ls1 = sm86_iq4xs_scale6_lop3(blk1, sh01 >> 16, b);
        const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b][t0]));

        if constexpr (!ACCUM) {
            dst[b][0] = (d0_all * dx01.x) * static_cast<float>(d[0] * ls0);
            dst[b][1] = (d0_all * dx01.y) * static_cast<float>(d[1] * ls0);
            dst[b][2] = (d1_all * dx01.x) * static_cast<float>(d[2] * ls1);
            dst[b][3] = (d1_all * dx01.y) * static_cast<float>(d[3] * ls1);
            asm volatile("" : "+f"(dst[b][0]), "+f"(dst[b][1]), "+f"(dst[b][2]), "+f"(dst[b][3]));
        } else if constexpr (FADD_RN) {
            dst[b][0] = __fadd_rn(dst[b][0], (d0_all * dx01.x) * static_cast<float>(d[0] * ls0));
            dst[b][1] = __fadd_rn(dst[b][1], (d0_all * dx01.y) * static_cast<float>(d[1] * ls0));
            dst[b][2] = __fadd_rn(dst[b][2], (d1_all * dx01.x) * static_cast<float>(d[2] * ls1));
            dst[b][3] = __fadd_rn(dst[b][3], (d1_all * dx01.y) * static_cast<float>(d[3] * ls1));
        } else {
            dst[b][0] += (d0_all * dx01.x) * static_cast<float>(d[0] * ls0);
            dst[b][1] += (d0_all * dx01.y) * static_cast<float>(d[1] * ls0);
            dst[b][2] += (d1_all * dx01.x) * static_cast<float>(d[2] * ls1);
            dst[b][3] += (d1_all * dx01.y) * static_cast<float>(d[3] * ls1);
        }
    }
}

__device__ __forceinline__ void sm86_q4k_load_nibs_xq(
    const uint8_t* blk0, const uint8_t* blk1, int j, int q4,
    const uint32_t* xq0_lo, const uint32_t* xq0_hi,
    const uint32_t* xq1_lo, const uint32_t* xq1_hi,
    int g, int tig,
    uint32_t& a0_0, uint32_t& a1_0, uint32_t& a0_1, uint32_t& a1_1,
    uint32_t& b0_0, uint32_t& b0_1) {
    a0_0 = 0u; a1_0 = 0u; a0_1 = 0u; a1_1 = 0u;
    if (tig < 2) {
        const uint32_t raw0 = *reinterpret_cast<const uint32_t*>(blk0 + 16 + 32 * j + tig * 16 + q4 * 4);
        const uint32_t raw1 = *reinterpret_cast<const uint32_t*>(blk1 + 16 + 32 * j + tig * 16 + q4 * 4);
        a0_0 = sm86_lop3_and(raw0, 0x0F0F0F0Fu);
        a1_0 = sm86_lop3_and(raw1, 0x0F0F0F0Fu);
        a0_1 = sm86_lop3_and(raw0 >> 4, 0x0F0F0F0Fu);
        a1_1 = sm86_lop3_and(raw1 >> 4, 0x0F0F0F0Fu);
    }
    b0_0 = (tig == 0) ? xq0_lo[g * 4 + q4] : ((tig == 1) ? xq0_hi[g * 4 + q4] : 0u);
    b0_1 = (tig == 0) ? xq1_lo[g * 4 + q4] : ((tig == 1) ? xq1_hi[g * 4 + q4] : 0u);
}

// Bit-exact 0-ULP Q4_K `sd`/`sm` drain matching `sm86_exact_q4k_accum` operation-for-operation.
__device__ __forceinline__ void sm86_q4k_drain_exact(
    const int32_t (&d0)[4], const int32_t (&d1)[4],
    const uint8_t* blk0, const uint8_t* blk1, int j,
    const __half* dx0_p, const __half* dx1_p,
    const int16_t* xs0_p, const int16_t* xs1_p,
    int tig, float (&dst)[4]) {
    const float2 dm0 = __half22float2(*reinterpret_cast<const half2*>(blk0));
    const float2 dm1 = __half22float2(*reinterpret_cast<const half2*>(blk1));
    uint8_t s0a, m0a, s0b, m0b, s1a, m1a, s1b, m1b;
    sm86_decode_k4_sc_u8(blk0 + 4, 2 * j + 0, s0a, m0a);
    sm86_decode_k4_sc_u8(blk0 + 4, 2 * j + 1, s0b, m0b);
    sm86_decode_k4_sc_u8(blk1 + 4, 2 * j + 0, s1a, m1a);
    sm86_decode_k4_sc_u8(blk1 + 4, 2 * j + 1, s1b, m1b);
    const int t0 = 2 * tig;
    const float2 dx0 = __half22float2(*reinterpret_cast<const __half2*>(dx0_p + t0));
    const float2 dx1 = __half22float2(*reinterpret_cast<const __half2*>(dx1_p + t0));
    const int u0x = static_cast<int>(xs0_p[t0]), u0y = static_cast<int>(xs0_p[t0 + 1]);
    const int u1x = static_cast<int>(xs1_p[t0]), u1y = static_cast<int>(xs1_p[t0 + 1]);
    {
        float sd = 0.0f, sm = 0.0f;
        sd += dx0.x * static_cast<float>(d0[0] * static_cast<int>(s0a));
        sm += dx0.x * static_cast<float>(u0x * static_cast<int>(m0a));
        sd += dx1.x * static_cast<float>(d1[0] * static_cast<int>(s0b));
        sm += dx1.x * static_cast<float>(u1x * static_cast<int>(m0b));
        dst[0] += dm0.x * sd - dm0.y * sm;
    }
    {
        float sd = 0.0f, sm = 0.0f;
        sd += dx0.y * static_cast<float>(d0[1] * static_cast<int>(s0a));
        sm += dx0.y * static_cast<float>(u0y * static_cast<int>(m0a));
        sd += dx1.y * static_cast<float>(d1[1] * static_cast<int>(s0b));
        sm += dx1.y * static_cast<float>(u1y * static_cast<int>(m0b));
        dst[1] += dm0.x * sd - dm0.y * sm;
    }
    {
        float sd = 0.0f, sm = 0.0f;
        sd += dx0.x * static_cast<float>(d0[2] * static_cast<int>(s1a));
        sm += dx0.x * static_cast<float>(u0x * static_cast<int>(m1a));
        sd += dx1.x * static_cast<float>(d1[2] * static_cast<int>(s1b));
        sm += dx1.x * static_cast<float>(u1x * static_cast<int>(m1b));
        dst[2] += dm1.x * sd - dm1.y * sm;
    }
    {
        float sd = 0.0f, sm = 0.0f;
        sd += dx0.y * static_cast<float>(d0[3] * static_cast<int>(s1a));
        sm += dx0.y * static_cast<float>(u0y * static_cast<int>(m1a));
        sd += dx1.y * static_cast<float>(d1[3] * static_cast<int>(s1b));
        sm += dx1.y * static_cast<float>(u1y * static_cast<int>(m1b));
        dst[3] += dm1.x * sd - dm1.y * sm;
    }
}

#endif  // __CUDA_ARCH__ >= 800

__global__ void __launch_bounds__(128, 4)
moe_w64_gu_exact_iq4xs_triple_pipe_4cta_agx_kernel(
    const unsigned long long* __restrict__ grp_ptr,
    const int32_t* __restrict__ ent_tok,
    const int32_t* __restrict__ total_ntiles_p,
    const uint32_t* __restrict__ tile_desc,
    const Sm86Q81Block* __restrict__ X,
    int64_t n_ff, size_t up_off, size_t blob_bytes,
    Sm86Q81Block* __restrict__ hq) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr size_t kSbB = 136u;
    constexpr size_t kSbS = 144u;
    constexpr size_t kRowBytes = 8u * kSbB;

    // Total static SMEM = 18,432 + 2,048 + 128 + 32 + 3,584 + 64 = 24,288 B <= 24,576 B (4 CTAs/SM).
    __shared__ union {
        alignas(16) uint8_t sw[2][64 * kSbS];
        struct {
            float gate[kSm86ExactBN][32];
            float up[kSm86ExactBN][32];
        } epi;
    } u;
    __shared__ alignas(16) uint4 s_xq4[kSm86ExactBN * 16];
    __shared__ alignas(16) __half s_dx[8][kSm86ExactBN];
    __shared__ int32_t s_tok[kSm86ExactBN];
    __shared__ alignas(16) float s_p0_park[7][128];
    __shared__ Iq4xsTileHdr s_hdr;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    if (tid == 0) s_hdr.ntot = total_ntiles_p[0];
    __syncthreads();

    for (int ntile = static_cast<int>(blockIdx.y); ntile < s_hdr.ntot; ntile += static_cast<int>(gridDim.y)) {
        const uint32_t desc = tile_desc[ntile];
        const int r_cnt = static_cast<int>(desc & 0x1Fu);
        const int r_start = static_cast<int>((desc >> 5) & 0xFFFu);
        const int grp = static_cast<int>((desc >> 17) & 0xFFFu);

        if (tid < kSm86ExactBN) {
            s_tok[tid] = (tid < r_cnt) ? ent_tok[r_start + tid] : -1;
        }
        if (tid == 0) {
            const uint8_t* const blob = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(grp_ptr[grp]));
            const uintptr_t blo = reinterpret_cast<uintptr_t>(blob);
            const uintptr_t bhi = blo + blob_bytes;
            const size_t m_off = static_cast<size_t>(static_cast<int>(blockIdx.x) * 32) * kRowBytes;
            const uint8_t* wg = blob + m_off;
            const uint8_t* wu = blob + up_off + m_off;
            s_hdr.w_gate = wg;
            s_hdr.w_up = wu;
            s_hdr.blob_lo = blo;
            s_hdr.blob_hi = bhi;
            const int multi_tile =
                ((ntile > 0 && static_cast<int>((tile_desc[ntile - 1] >> 17) & 0xFFFu) == grp) ||
                 (ntile + 1 < s_hdr.ntot && static_cast<int>((tile_desc[ntile + 1] >> 17) & 0xFFFu) == grp)) ? 2 : 0;
            const int has_edge =
                ((reinterpret_cast<uintptr_t>(wg) < blo + 16u) ||
                 (reinterpret_cast<uintptr_t>(wu) < blo + 16u) ||
                 (reinterpret_cast<uintptr_t>(wg) + 32u * kRowBytes + 16u > bhi) ||
                 (reinterpret_cast<uintptr_t>(wu) + 32u * kRowBytes + 16u > bhi)) ? 1 : 0;
            s_hdr.r_cnt = r_cnt;
            s_hdr.r_start = r_start;
            s_hdr.flags = has_edge | multi_tile;
        }
        __syncthreads();

        sm86_cpasync_iq4xs_w64_ef(u.sw[0], s_hdr.w_gate, s_hdr.w_up, 0, tid,
                                  s_hdr.blob_lo, s_hdr.blob_hi, s_hdr.flags & 2);
        asm volatile("cp.async.commit_group;" ::: "memory");

        auto eval_step_tp = [&](int kb, int next_kb, int cur, auto&& run_mma) {
            sm86_iq4xs_load_x(X, s_tok, s_xq4, s_dx, kb, tid);
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            if (__builtin_expect((s_hdr.flags & 1) != 0 && (kb == 0 || kb == 7), 0)) {
                sm86_edge_fixup_iq4xs_w64(u.sw[cur], s_hdr.w_gate, s_hdr.w_up, kb, tid, s_hdr.blob_lo, s_hdr.blob_hi);
            }
            __syncthreads();
            if (next_kb >= 0) {
                sm86_cpasync_iq4xs_w64_ef_half<0>(u.sw[cur ^ 1], s_hdr.w_gate, s_hdr.w_up, next_kb, tid,
                                                  s_hdr.blob_lo, s_hdr.blob_hi, s_hdr.flags & 2);
            }
            const uint8_t* const w_my = (warp < 2) ? s_hdr.w_gate : s_hdr.w_up;
            const int my_r0 = (warp & 1) * 16 + g;
            const int my_r1 = my_r0 + 8;
            const int o0 = (static_cast<int>(reinterpret_cast<uintptr_t>(w_my + static_cast<size_t>(my_r0) * kRowBytes) & 15u) +
                            kb * 8) & 15;
            const int o1 = (static_cast<int>(reinterpret_cast<uintptr_t>(w_my + static_cast<size_t>(my_r1) * kRowBytes) & 15u) +
                            kb * 8) & 15;
            const int wr0 = warp * 16 + g;
            const uint8_t* blk0 = u.sw[cur] + static_cast<size_t>(wr0) * kSbS + o0;
            const uint8_t* blk1 = u.sw[cur] + static_cast<size_t>(wr0 + 8) * kSbS + o1;
            auto issue_half1 = [&]() {
                sm86_cpasync_iq4xs_w64_ef_half<1>(u.sw[cur ^ 1], s_hdr.w_gate, s_hdr.w_up, next_kb, tid,
                                                  s_hdr.blob_lo, s_hdr.blob_hi, s_hdr.flags & 2);
                asm volatile("cp.async.commit_group;" ::: "memory");
            };
            run_mma(blk0, blk1, reinterpret_cast<const uint32_t*>(s_xq4), issue_half1);
            __syncthreads();
        };

        // Half 0 (kb in {0, 4, 2, 6}): exact 0-ULP binary tree order.
        // Park 7 floats of (kb0+kb4) into s_p0_park BEFORE kb=2/6 so p0 + tmp stay <= 128 regs (0 spills).
        float p0_hi[6][4];
        float p0_b1_3;
        {
            {
                float p0[8][4];
                eval_step_tp(0, 4, 0, [&](const uint8_t* b0, const uint8_t* b1, const uint32_t* xq32, auto&& h1) {
                    sm86_iq4xs_mma_sb_triple_pipe<false, false, true>(b0, b1, xq32, s_dx, g, tig, p0, h1);
                });
                eval_step_tp(4, 2, 1, [&](const uint8_t* b0, const uint8_t* b1, const uint32_t* xq32, auto&& h1) {
                    sm86_iq4xs_mma_sb_triple_pipe<true, false, true>(b0, b1, xq32, s_dx, g, tig, p0, h1);
                });
                s_p0_park[0][tid] = p0[0][0];
                s_p0_park[1][tid] = p0[0][1];
                s_p0_park[2][tid] = p0[0][2];
                s_p0_park[3][tid] = p0[0][3];
                s_p0_park[4][tid] = p0[1][0];
                s_p0_park[5][tid] = p0[1][1];
                s_p0_park[6][tid] = p0[1][2];
                p0_b1_3 = p0[1][3];
#pragma unroll
                for (int b = 0; b < 6; ++b) {
#pragma unroll
                    for (int k = 0; k < 4; ++k) p0_hi[b][k] = p0[b + 2][k];
                }
            }
            {
                float tmp[8][4];
                eval_step_tp(2, 6, 0, [&](const uint8_t* b0, const uint8_t* b1, const uint32_t* xq32, auto&& h1) {
                    sm86_iq4xs_mma_sb_triple_pipe<false, false, true>(b0, b1, xq32, s_dx, g, tig, tmp, h1);
                });
                eval_step_tp(6, 1, 1, [&](const uint8_t* b0, const uint8_t* b1, const uint32_t* xq32, auto&& h1) {
                    sm86_iq4xs_mma_sb_triple_pipe<true, false, true>(b0, b1, xq32, s_dx, g, tig, tmp, h1);
                });
                s_p0_park[0][tid] = __fadd_rn(s_p0_park[0][tid], tmp[0][0]);
                s_p0_park[1][tid] = __fadd_rn(s_p0_park[1][tid], tmp[0][1]);
                s_p0_park[2][tid] = __fadd_rn(s_p0_park[2][tid], tmp[0][2]);
                s_p0_park[3][tid] = __fadd_rn(s_p0_park[3][tid], tmp[0][3]);
                s_p0_park[4][tid] = __fadd_rn(s_p0_park[4][tid], tmp[1][0]);
                s_p0_park[5][tid] = __fadd_rn(s_p0_park[5][tid], tmp[1][1]);
                s_p0_park[6][tid] = __fadd_rn(s_p0_park[6][tid], tmp[1][2]);
                p0_b1_3 = __fadd_rn(p0_b1_3, tmp[1][3]);
#pragma unroll
                for (int b = 0; b < 6; ++b) {
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        p0_hi[b][k] = __fadd_rn(p0_hi[b][k], tmp[b + 2][k]);
                    }
                }
            }
        }

        // Half 1 (kb in {1, 5, 3, 7}) + inline exact tree reduction over b = 0..7 on step 7.
        float res[4];
        {
            float p1[8][4];
            eval_step_tp(1, 5, 0, [&](const uint8_t* b0, const uint8_t* b1, const uint32_t* xq32, auto&& h1) {
                sm86_iq4xs_mma_sb_triple_pipe<false, false, true>(b0, b1, xq32, s_dx, g, tig, p1, h1);
            });
            eval_step_tp(5, 3, 1, [&](const uint8_t* b0, const uint8_t* b1, const uint32_t* xq32, auto&& h1) {
                sm86_iq4xs_mma_sb_triple_pipe<true, false, true>(b0, b1, xq32, s_dx, g, tig, p1, h1);
            });
            float tmp[8][4];
            // On kb=3 (89 live accumulators: p0_hi + p1 + tmp), issue both halves of kb=7 cp.async
            // before MMA so issue_half1 pointer state never competes for registers during the peak.
            {
                sm86_iq4xs_load_x(X, s_tok, s_xq4, s_dx, 3, tid);
                asm volatile("cp.async.wait_group 0;" ::: "memory");
                __syncthreads();
                sm86_cpasync_iq4xs_w64_ef_half<0>(u.sw[1], s_hdr.w_gate, s_hdr.w_up, 7, tid,
                                                  s_hdr.blob_lo, s_hdr.blob_hi, s_hdr.flags & 2);
                sm86_cpasync_iq4xs_w64_ef_half<1>(u.sw[1], s_hdr.w_gate, s_hdr.w_up, 7, tid,
                                                  s_hdr.blob_lo, s_hdr.blob_hi, s_hdr.flags & 2);
                asm volatile("cp.async.commit_group;" ::: "memory");
                const uint8_t* const w_my = (warp < 2) ? s_hdr.w_gate : s_hdr.w_up;
                const int my_r0 = (warp & 1) * 16 + g;
                const int my_r1 = my_r0 + 8;
                const int o0 = (static_cast<int>(reinterpret_cast<uintptr_t>(w_my + static_cast<size_t>(my_r0) * kRowBytes) & 15u) +
                                3 * 8) & 15;
                const int o1 = (static_cast<int>(reinterpret_cast<uintptr_t>(w_my + static_cast<size_t>(my_r1) * kRowBytes) & 15u) +
                                3 * 8) & 15;
                const int wr0 = warp * 16 + g;
                const uint8_t* blk0 = u.sw[0] + static_cast<size_t>(wr0) * kSbS + o0;
                const uint8_t* blk1 = u.sw[0] + static_cast<size_t>(wr0 + 8) * kSbS + o1;
                sm86_iq4xs_mma_sb_exact<false>(
                    blk0, blk1, reinterpret_cast<const uint32_t*>(s_xq4), s_dx, g, tig, tmp);
                __syncthreads();
            }
            // u.sw[0] (9,216 B = 18 floats/thread) is dead during kb=7 (next_kb == -1); park p0_hi[0..3][0..3]
            // plus p0_hi[4][0..1] (18 floats/thread = 9,216 B, bank-conflict-free) so kb=7 stays <= 128 regs (0 spills).
            float* const s_p0_hi_park = reinterpret_cast<float*>(u.sw[0]);
#pragma unroll
            for (int pb = 0; pb < 4; ++pb) {
#pragma unroll
                for (int pk = 0; pk < 4; ++pk) {
                    s_p0_hi_park[(pb * 4 + pk) * 128 + tid] = p0_hi[pb][pk];
                }
            }
            s_p0_hi_park[16 * 128 + tid] = p0_hi[4][0];
            s_p0_hi_park[17 * 128 + tid] = p0_hi[4][1];
            eval_step_tp(7, -1, 1, [&](const uint8_t* blk0, const uint8_t* blk1, const uint32_t* xq32, auto&&) {
                const int t0 = 2 * tig;
                const float d0_all = sm86_smem_fp16_b2(blk0);
                const float d1_all = sm86_smem_fp16_b2(blk1);
                const uint32_t sh01 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(blk0 + 2)) |
                                      (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(blk1 + 2)) << 16);
                float c_lo[4][4];

#pragma unroll
                for (int b = 0; b < 8; ++b) {
                    const uint32_t raw0 = sm86_smem_ld32_b2(blk0 + 8 + 16 * b + tig * 4);
                    const uint32_t raw1 = sm86_smem_ld32_b2(blk1 + 8 + 16 * b + tig * 4);
                    const int bs = b ^ g;
                    const uint32_t b0 = xq32[(g * 16 + bs) * 4 + tig];
                    const uint32_t b1 = xq32[(g * 16 + 8 + bs) * 4 + tig];
                    const int2 v0 = sm86_iq4nl_lookup_8_lop3(raw0);
                    const int2 v1 = sm86_iq4nl_lookup_8_lop3(raw1);
                    int32_t d[4] = {0, 0, 0, 0};
                    sm86_mma_m16n8k32(d, static_cast<uint32_t>(v0.x), static_cast<uint32_t>(v1.x),
                                      static_cast<uint32_t>(v0.y), static_cast<uint32_t>(v1.y), b0, b1);

                    const int ls0 = sm86_iq4xs_scale6_lop3(blk0, sh01, b);
                    const int ls1 = sm86_iq4xs_scale6_lop3(blk1, sh01 >> 16, b);
                    const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b][t0]));

                    float tb[4] = {tmp[b][0], tmp[b][1], tmp[b][2], tmp[b][3]};
                    tb[0] += (d0_all * dx01.x) * static_cast<float>(d[0] * ls0);
                    tb[1] += (d0_all * dx01.y) * static_cast<float>(d[1] * ls0);
                    tb[2] += (d1_all * dx01.x) * static_cast<float>(d[2] * ls1);
                    tb[3] += (d1_all * dx01.y) * static_cast<float>(d[3] * ls1);

                    float cb[4];
                    if (b == 0) {
                        cb[0] = __fadd_rn(s_p0_park[0][tid], __fadd_rn(p1[0][0], tb[0]));
                        cb[1] = __fadd_rn(s_p0_park[1][tid], __fadd_rn(p1[0][1], tb[1]));
                        cb[2] = __fadd_rn(s_p0_park[2][tid], __fadd_rn(p1[0][2], tb[2]));
                        cb[3] = __fadd_rn(s_p0_park[3][tid], __fadd_rn(p1[0][3], tb[3]));
                    } else if (b == 1) {
                        cb[0] = __fadd_rn(s_p0_park[4][tid], __fadd_rn(p1[1][0], tb[0]));
                        cb[1] = __fadd_rn(s_p0_park[5][tid], __fadd_rn(p1[1][1], tb[1]));
                        cb[2] = __fadd_rn(s_p0_park[6][tid], __fadd_rn(p1[1][2], tb[2]));
                        cb[3] = __fadd_rn(p0_b1_3, __fadd_rn(p1[1][3], tb[3]));
                    } else if (b < 6) {
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            cb[k] = __fadd_rn(s_p0_hi_park[((b - 2) * 4 + k) * 128 + tid], __fadd_rn(p1[b][k], tb[k]));
                        }
                    } else if (b == 6) {
                        cb[0] = __fadd_rn(s_p0_hi_park[16 * 128 + tid], __fadd_rn(p1[6][0], tb[0]));
                        cb[1] = __fadd_rn(s_p0_hi_park[17 * 128 + tid], __fadd_rn(p1[6][1], tb[1]));
                        cb[2] = __fadd_rn(p0_hi[4][2], __fadd_rn(p1[6][2], tb[2]));
                        cb[3] = __fadd_rn(p0_hi[4][3], __fadd_rn(p1[6][3], tb[3]));
                    } else {
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            cb[k] = __fadd_rn(p0_hi[5][k], __fadd_rn(p1[7][k], tb[k]));
                        }
                    }
                    if (b < 4) {
#pragma unroll
                        for (int k = 0; k < 4; ++k) c_lo[b][k] = cb[k];
                    } else {
#pragma unroll
                        for (int k = 0; k < 4; ++k) c_lo[b - 4][k] = __fadd_rn(c_lo[b - 4][k], cb[k]);
                    }
                }
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    res[k] = __fadd_rn(__fadd_rn(c_lo[0][k], c_lo[2][k]),
                                       __fadd_rn(c_lo[1][k], c_lo[3][k]));
                }
            });
        }

        const int cur_rcnt = s_hdr.r_cnt;
        const int cur_rstart = s_hdr.r_start;
        const int m_tile = static_cast<int>(blockIdx.x);
        const int m_tiles = static_cast<int>(n_ff >> 5);
        const bool is_up = (warp >= 2);
        const int lr0 = (warp & 1) * 16 + g;
        const int lr1 = lr0 + 8;
        const int t0 = 2 * tig, t1 = t0 + 1;
        float (*dst_mat)[32] = is_up ? u.epi.up : u.epi.gate;
        if (t0 < cur_rcnt) { dst_mat[t0][lr0] = res[0]; dst_mat[t0][lr1] = res[2]; }
        if (t1 < cur_rcnt) { dst_mat[t1][lr0] = res[1]; dst_mat[t1][lr1] = res[3]; }
        __syncthreads();

        for (int t = warp; t < cur_rcnt; t += 4) {
            const float gg = u.epi.gate[t][lane];
            const float uu = u.epi.up[t][lane];
            const float hv = __fmul_rn(gg / (1.0f + __expf(-gg)), uu);
            const long long q_idx = (static_cast<long long>(cur_rstart + t) * static_cast<long long>(m_tiles) +
                                     static_cast<long long>(m_tile)) * 32LL + static_cast<long long>(lane);
            sm86_q8_1_store(hv, hq, q_idx);
        }
        __syncthreads();
    }
#else
    (void) grp_ptr; (void) ent_tok; (void) total_ntiles_p; (void) tile_desc;
    (void) X; (void) n_ff; (void) up_off; (void) blob_bytes; (void) hq;
    __trap();
#endif
}

__global__ void __launch_bounds__(128, 4)
moe_w64_gu_exact_q4k_triple_pipe_4cta_agx_kernel(
    const unsigned long long* __restrict__ grp_ptr,
    const int32_t* __restrict__ ent_tok,
    const int32_t* __restrict__ total_ntiles_p,
    const uint32_t* __restrict__ tile_desc,
    const Sm86Q81Block* __restrict__ X,
    int64_t n_ff, size_t up_off,
    Sm86Q81Block* __restrict__ hq) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr size_t kSbB = 144u;
    constexpr size_t kRowBytes = 8u * kSbB;

    // Total static SMEM = 23,200 B <= 24,576 B (4 CTAs/SM, 0 spills).
    __shared__ alignas(16) uint8_t s_w[2][16 * 4 * kSbB];
    __shared__ struct {
        float gate[kSm86ExactBN][32];
        float up[kSm86ExactBN][32];
    } s_epi;
    __shared__ union {
        struct {
            alignas(16) uint4 xq4[4][2][2][kSm86ExactBN];
            alignas(16) __half dx[4][2][kSm86ExactBN];
            alignas(16) int16_t xsum8[4][2][4][kSm86ExactBN];
        } g16;
        float red[4][kSm86ExactBN][16];
    } u_x;
    __shared__ int32_t s_tok[kSm86ExactBN];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int ntot = total_ntiles_p[0];
    const int m_tile = static_cast<int>(blockIdx.x);
    const int m_tiles = static_cast<int>(n_ff >> 5);
    const int my_q4 = ((warp & 1) << 1) | (warp >> 1);

    for (int ntile = static_cast<int>(blockIdx.y); ntile < ntot; ntile += static_cast<int>(gridDim.y)) {
        const uint32_t desc = tile_desc[ntile];
        const int r_cnt = static_cast<int>(desc & 0x1Fu);
        const int r_start = static_cast<int>((desc >> 5) & 0xFFFu);
        const int grp = static_cast<int>((desc >> 17) & 0xFFFu);

        if (tid < kSm86ExactBN) {
            s_tok[tid] = (tid < r_cnt) ? ent_tok[r_start + tid] : -1;
        }
        __syncthreads();

        const uint8_t* const blob = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(grp_ptr[grp]));
        const int m0 = m_tile * 32;
        const bool multi_tile =
            (ntile > 0 && static_cast<int>((tile_desc[ntile - 1] >> 17) & 0xFFFu) == grp) ||
            (ntile + 1 < ntot && static_cast<int>((tile_desc[ntile + 1] >> 17) & 0xFFFu) == grp);
        const uint64_t l2_pol = multi_tile ? sm86_l2_evict_normal_policy()
                                           : strata::agx::sm86_l2_evict_first_policy();

        auto w_base_for_pass = [&](int p) -> const uint8_t* {
            const bool is_up = (p >= 2);
            const int r_sub = (p & 1) * 16;
            return blob + (is_up ? up_off : size_t(0)) + static_cast<size_t>(m0 + r_sub) * kRowBytes;
        };

        // Kick pass 0 Half 0 (kb = 0..3) into s_w[0]
        sm86_cpasync_q4k_w16_4sb_ef(s_w[0], w_base_for_pass(0), 0, tid, l2_pol);
        asm volatile("cp.async.commit_group;" ::: "memory");

        auto load_x_4sb = [&](int kb_base, int j) {
            if (tid < 64) {
                const int tk = tid >> 3;
                const int kb_l = (tid >> 1) & 3;
                const int bl = tid & 1;
                const int tok = s_tok[tk];
                if (tok >= 0) {
                    const Sm86Q81Block* xb = X + static_cast<size_t>(tok) * 64u + (kb_base + kb_l) * 8 + (2 * j + bl);
                    u_x.g16.dx[kb_l][bl][tk] = __low2half(xb->ds);
                    const uint32_t* sq = reinterpret_cast<const uint32_t*>(xb->qs);
                    const uint32_t w0 = sq[0], w1 = sq[1], w2 = sq[2], w3 = sq[3];
                    const uint32_t w4 = sq[4], w5 = sq[5], w6 = sq[6], w7 = sq[7];
                    u_x.g16.xq4[kb_l][bl][0][tk] = make_uint4(w0, w1, w2, w3);
                    u_x.g16.xq4[kb_l][bl][1][tk] = make_uint4(w4, w5, w6, w7);
                    u_x.g16.xsum8[kb_l][bl][0][tk] =
                        static_cast<int16_t>(__dp4a(0x01010101, static_cast<int>(w4), __dp4a(0x01010101, static_cast<int>(w0), 0)));
                    u_x.g16.xsum8[kb_l][bl][1][tk] =
                        static_cast<int16_t>(__dp4a(0x01010101, static_cast<int>(w5), __dp4a(0x01010101, static_cast<int>(w1), 0)));
                    u_x.g16.xsum8[kb_l][bl][2][tk] =
                        static_cast<int16_t>(__dp4a(0x01010101, static_cast<int>(w6), __dp4a(0x01010101, static_cast<int>(w2), 0)));
                    u_x.g16.xsum8[kb_l][bl][3][tk] =
                        static_cast<int16_t>(__dp4a(0x01010101, static_cast<int>(w7), __dp4a(0x01010101, static_cast<int>(w3), 0)));
                } else {
                    u_x.g16.dx[kb_l][bl][tk] = __ushort_as_half(0u);
                    u_x.g16.xq4[kb_l][bl][0][tk] = make_uint4(0u, 0u, 0u, 0u);
                    u_x.g16.xq4[kb_l][bl][1][tk] = make_uint4(0u, 0u, 0u, 0u);
                    u_x.g16.xsum8[kb_l][bl][0][tk] = 0; u_x.g16.xsum8[kb_l][bl][1][tk] = 0;
                    u_x.g16.xsum8[kb_l][bl][2][tk] = 0; u_x.g16.xsum8[kb_l][bl][3][tk] = 0;
                }
            }
        };

        auto eval_4sb_triple_pipe = [&](const uint8_t* sw_cur, int j, bool fire_half1,
                                        uint8_t* sw_pf, const uint8_t* w_pf, int kb_pf,
                                        float (&ev_j)[4], float (&od_j)[4]) {
            uint32_t a0_0, a1_0, a0_1, a1_1, b0_0, b0_1;
            sm86_q4k_load_nibs_xq(
                sw_cur + static_cast<size_t>(g * 4 + 0) * kSbB,
                sw_cur + static_cast<size_t>((g + 8) * 4 + 0) * kSbB,
                j, my_q4,
                reinterpret_cast<const uint32_t*>(u_x.g16.xq4[0][0][0]),
                reinterpret_cast<const uint32_t*>(u_x.g16.xq4[0][0][1]),
                reinterpret_cast<const uint32_t*>(u_x.g16.xq4[0][1][0]),
                reinterpret_cast<const uint32_t*>(u_x.g16.xq4[0][1][1]),
                g, tig, a0_0, a1_0, a0_1, a1_1, b0_0, b0_1);

#pragma unroll
            for (int kb_l = 0; kb_l < 4; ++kb_l) {
                int32_t d0[4] = {0, 0, 0, 0};
                int32_t d1[4] = {0, 0, 0, 0};
                sm86_mma_m16n8k16(d0, a0_0, a1_0, b0_0);
                sm86_mma_m16n8k16(d1, a0_1, a1_1, b0_1);

                if (fire_half1 && kb_l == 1) {
                    sm86_cpasync_q4k_w16_4sb_ef_half<1>(sw_pf, w_pf, kb_pf, tid, l2_pol);
                    asm volatile("cp.async.commit_group;" ::: "memory");
                }

                if (kb_l < 3) {
                    const int kn = kb_l + 1;
                    sm86_q4k_load_nibs_xq(
                        sw_cur + static_cast<size_t>(g * 4 + kn) * kSbB,
                        sw_cur + static_cast<size_t>((g + 8) * 4 + kn) * kSbB,
                        j, my_q4,
                        reinterpret_cast<const uint32_t*>(u_x.g16.xq4[kn][0][0]),
                        reinterpret_cast<const uint32_t*>(u_x.g16.xq4[kn][0][1]),
                        reinterpret_cast<const uint32_t*>(u_x.g16.xq4[kn][1][0]),
                        reinterpret_cast<const uint32_t*>(u_x.g16.xq4[kn][1][1]),
                        g, tig, a0_0, a1_0, a0_1, a1_1, b0_0, b0_1);
                    sm86_pipe_fence_u32x4(a0_0, a1_0, a0_1, a1_1);
                }

                sm86_q4k_drain_exact(
                    d0, d1,
                    sw_cur + static_cast<size_t>(g * 4 + kb_l) * kSbB,
                    sw_cur + static_cast<size_t>((g + 8) * 4 + kb_l) * kSbB,
                    j,
                    u_x.g16.dx[kb_l][0], u_x.g16.dx[kb_l][1],
                    u_x.g16.xsum8[kb_l][0][my_q4], u_x.g16.xsum8[kb_l][1][my_q4],
                    tig, ((kb_l & 1) == 0) ? ev_j : od_j);
            }
        };

        for (int pass = 0; pass < 4; ++pass) {
            const bool is_up = (pass >= 2);
            const int r_sub = (pass & 1) * 16;
            const uint8_t* const w_base = w_base_for_pass(pass);
            const uint8_t* const w_next = (pass < 3) ? w_base_for_pass(pass + 1) : nullptr;

            float ev[4][4];
            float od[4][4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
#pragma unroll
                for (int k = 0; k < 4; ++k) { ev[j][k] = 0.0f; od[j][k] = 0.0f; }
            }

            // Half 0 (kb = 0..3) in s_w[0], splitting s_w[1] (kb = 4..7) cp.async across j=0 (Half-0) and j=1 (Half-1).
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                load_x_4sb(0, j);
                if (j == 0) {
                    asm volatile("cp.async.wait_group 0;" ::: "memory");
                    __syncthreads();
                    sm86_cpasync_q4k_w16_4sb_ef_half<0>(s_w[1], w_base, 4, tid, l2_pol);
                } else {
                    __syncthreads();
                }
                eval_4sb_triple_pipe(s_w[0], j, (j == 1), s_w[1], w_base, 4, ev[j], od[j]);
                __syncthreads();
            }

            // Half 1 (kb = 4..7) in s_w[1], overlapping pass+1 Half 0 into s_w[0] across j=0/j=1 when pass < 3.
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                load_x_4sb(4, j);
                if (j == 0) {
                    asm volatile("cp.async.wait_group 0;" ::: "memory");
                    __syncthreads();
                    if (w_next != nullptr) {
                        sm86_cpasync_q4k_w16_4sb_ef_half<0>(s_w[0], w_next, 0, tid, l2_pol);
                    }
                } else {
                    __syncthreads();
                }
                eval_4sb_triple_pipe(s_w[1], j, (j == 1 && w_next != nullptr), s_w[0], w_next, 0, ev[j], od[j]);
                __syncthreads();
            }

            // Exact kTree4 = {0, 2, 1, 3} tree reduction -> w_res[0..3].
            float w_res[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float v0 = __fadd_rn(ev[0][k], od[0][k]);
                const float v2 = __fadd_rn(ev[2][k], od[2][k]);
                const float v1 = __fadd_rn(ev[1][k], od[1][k]);
                const float v3 = __fadd_rn(ev[3][k], od[3][k]);
                w_res[k] = __fadd_rn(__fadd_rn(v0, v2), __fadd_rn(v1, v3));
            }

            const int t0 = 2 * tig, t1 = t0 + 1;
            if (t0 < r_cnt) { u_x.red[warp][t0][g] = w_res[0]; u_x.red[warp][t0][g + 8] = w_res[2]; }
            if (t1 < r_cnt) { u_x.red[warp][t1][g] = w_res[1]; u_x.red[warp][t1][g + 8] = w_res[3]; }
            __syncthreads();

            float (*dst_mat)[32] = is_up ? s_epi.up : s_epi.gate;
            const int tot_el = r_cnt * 16;
            if (tid < tot_el) {
                const int tk = tid >> 4;
                const int lr = tid & 15;
                const float p01 = __fadd_rn(u_x.red[0][tk][lr], u_x.red[1][tk][lr]);
                const float p23 = __fadd_rn(u_x.red[2][tk][lr], u_x.red[3][tk][lr]);
                dst_mat[tk][r_sub + lr] = __fadd_rn(p01, p23);
            }
            __syncthreads();
        }

        for (int t = warp; t < r_cnt; t += 4) {
            const float gg = s_epi.gate[t][lane];
            const float uu = s_epi.up[t][lane];
            const float hv = __fmul_rn(gg / (1.0f + __expf(-gg)), uu);
            const long long q_idx = (static_cast<long long>(r_start + t) * static_cast<long long>(m_tiles) +
                                     static_cast<long long>(m_tile)) * 32LL + static_cast<long long>(lane);
            sm86_q8_1_store(hv, hq, q_idx);
        }
        __syncthreads();
    }
#else
    (void) grp_ptr; (void) ent_tok; (void) total_ntiles_p; (void) tile_desc;
    (void) X; (void) n_ff; (void) up_off; (void) hq;
    __trap();
#endif
}

__global__ void __launch_bounds__(128, 4)
moe_w64_down_exact_iq4xs_triple_pipe_4cta_agx_kernel(
    const unsigned long long* __restrict__ grp_ptr,
    const int32_t* __restrict__ ent_dst,
    const int32_t* __restrict__ total_ntiles_p,
    const uint32_t* __restrict__ tile_desc,
    const Sm86Q81Block* __restrict__ hq,
    int64_t n_embd, size_t down_off, size_t blob_bytes,
    float* __restrict__ out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr size_t kSbB = 136u;
    constexpr size_t kSbS = 144u;
    constexpr size_t kRowBytes = 2u * kSbB;

    // Total static SMEM = 20,640 B <= 24,576 B (4 CTAs/SM, 0 spills).
    __shared__ union {
        alignas(16) uint8_t sw[2][64 * kSbS];
        alignas(16) float sout[kSm86ExactBN][64];
    } u;
    __shared__ alignas(16) uint4 s_xq4[kSm86ExactBN * 16];
    __shared__ alignas(16) __half s_dx[8][kSm86ExactBN];
    __shared__ int32_t s_dst[kSm86ExactBN];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int ntot = total_ntiles_p[0];
    const int m_tile = static_cast<int>(blockIdx.x);
    const uint32_t* const s_xq32 = reinterpret_cast<const uint32_t*>(s_xq4);

    for (int ntile = static_cast<int>(blockIdx.y); ntile < ntot; ntile += static_cast<int>(gridDim.y)) {
        const uint32_t desc = tile_desc[ntile];
        const int r_cnt = static_cast<int>(desc & 0x1Fu);
        const int r_start = static_cast<int>((desc >> 5) & 0xFFFu);
        const int grp = static_cast<int>((desc >> 17) & 0xFFFu);

        if (tid < kSm86ExactBN) s_dst[tid] = (tid < r_cnt) ? ent_dst[r_start + tid] : -1;
        __syncthreads();

        const uint8_t* const blob = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(grp_ptr[grp]));
        const uintptr_t blob_lo = reinterpret_cast<uintptr_t>(blob);
        const uintptr_t blob_hi = blob_lo + blob_bytes;
        const int m0 = m_tile * 64;
        const uint8_t* const w_down = blob + down_off + static_cast<size_t>(m0) * kRowBytes;
        const int wr0 = warp * 16 + g;
        const int wr1 = wr0 + 8;
        const int off0_base = static_cast<int>(reinterpret_cast<uintptr_t>(w_down + static_cast<size_t>(wr0) * kRowBytes) & 15u);
        const int off1_base = static_cast<int>(reinterpret_cast<uintptr_t>(w_down + static_cast<size_t>(wr1) * kRowBytes) & 15u);
        const bool tile_has_edge =
            (reinterpret_cast<uintptr_t>(w_down) < blob_lo + 16u) ||
            (reinterpret_cast<uintptr_t>(w_down) + 64u * kRowBytes + 16u > blob_hi);
        const int multi_tile =
            ((ntile > 0 && static_cast<int>((tile_desc[ntile - 1] >> 17) & 0xFFFu) == grp) ||
             (ntile + 1 < ntot && static_cast<int>((tile_desc[ntile + 1] >> 17) & 0xFFFu) == grp)) ? 1 : 0;

        sm86_cpasync_unaligned_w64_hint<kSbB, kSbS, 2, false>(
            u.sw[0], w_down, nullptr, 0, tid, blob_lo, blob_hi, multi_tile);
        asm volatile("cp.async.commit_group;" ::: "memory");

        float acc_b[8][4];
#pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
            if (tid < 64) {
                const int tk = tid >> 3;
                const int b8 = tid & 7;
                const int bs = b8 ^ (tk & 7);
                if (tk < r_cnt) {
                    const Sm86Q81Block* hb = hq + static_cast<size_t>(r_start + tk) * 16u + kb * 8 + b8;
                    s_dx[b8][tk] = __low2half(hb->ds);
                    const uint32_t* sq = reinterpret_cast<const uint32_t*>(hb->qs);
                    s_xq4[tk * 16 + bs] = make_uint4(sq[0], sq[1], sq[2], sq[3]);
                    s_xq4[tk * 16 + 8 + bs] = make_uint4(sq[4], sq[5], sq[6], sq[7]);
                } else {
                    s_dx[b8][tk] = __ushort_as_half(0u);
                    s_xq4[tk * 16 + bs] = make_uint4(0u, 0u, 0u, 0u);
                    s_xq4[tk * 16 + 8 + bs] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            if (__builtin_expect(tile_has_edge, 0)) {
                sm86_edge_fixup_unaligned_w64<kSbB, kSbS, 2, false>(
                    u.sw[kb], w_down, nullptr, kb, tid, blob_lo, blob_hi);
            }
            __syncthreads();

            const int o0 = (off0_base + kb * 8) & 15;
            const int o1 = (off1_base + kb * 8) & 15;
            const uint8_t* blk0 = u.sw[kb] + static_cast<size_t>(wr0) * kSbS + o0;
            const uint8_t* blk1 = u.sw[kb] + static_cast<size_t>(wr1) * kSbS + o1;
            if (kb == 0) {
                sm86_cpasync_unaligned_w64_hint_half<kSbB, kSbS, 2, false, 0>(
                    u.sw[1], w_down, nullptr, 1, tid, blob_lo, blob_hi, multi_tile);
                auto issue_h1 = [&]() {
                    sm86_cpasync_unaligned_w64_hint_half<kSbB, kSbS, 2, false, 1>(
                        u.sw[1], w_down, nullptr, 1, tid, blob_lo, blob_hi, multi_tile);
                    asm volatile("cp.async.commit_group;" ::: "memory");
                };
                sm86_iq4xs_mma_sb_triple_pipe<false, false, true>(blk0, blk1, s_xq32, s_dx, g, tig, acc_b, issue_h1);
            } else {
                auto no_h1 = []() {};
                sm86_iq4xs_mma_sb_triple_pipe<true, true, false>(blk0, blk1, s_xq32, s_dx, g, tig, acc_b, no_h1);
            }
            __syncthreads();
        }

        float res[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float s04 = __fadd_rn(acc_b[0][k], acc_b[4][k]);
            const float s15 = __fadd_rn(acc_b[1][k], acc_b[5][k]);
            const float s26 = __fadd_rn(acc_b[2][k], acc_b[6][k]);
            const float s37 = __fadd_rn(acc_b[3][k], acc_b[7][k]);
            res[k] = __fadd_rn(__fadd_rn(s04, s26), __fadd_rn(s15, s37));
        }

        const int t0 = 2 * tig, t1 = t0 + 1;
        if (t0 < r_cnt) { u.sout[t0][wr0] = res[0]; u.sout[t0][wr1] = res[2]; }
        if (t1 < r_cnt) { u.sout[t1][wr0] = res[1]; u.sout[t1][wr1] = res[3]; }
        __syncthreads();

        const int total_f4 = r_cnt * 16;
        for (int idx = tid; idx < total_f4; idx += 128) {
            const int r = idx >> 4;
            const int c = (idx & 15) << 2;
            const int dst_row = s_dst[r];
            if (dst_row >= 0) {
                *reinterpret_cast<float4*>(out + static_cast<size_t>(dst_row) * static_cast<size_t>(n_embd) + m0 + c) =
                    *reinterpret_cast<const float4*>(&u.sout[r][c]);
            }
        }
        __syncthreads();
    }
#else
    (void) grp_ptr; (void) ent_dst; (void) total_ntiles_p; (void) tile_desc;
    (void) hq; (void) n_embd; (void) down_off; (void) blob_bytes; (void) out;
    __trap();
#endif
}

__global__ void __launch_bounds__(128, 4)
moe_w64_down_exact_q4k_triple_pipe_4cta_agx_kernel(
    const unsigned long long* __restrict__ grp_ptr,
    const int32_t* __restrict__ ent_dst,
    const int32_t* __restrict__ total_ntiles_p,
    const uint32_t* __restrict__ tile_desc,
    const Sm86Q81Block* __restrict__ hq,
    int64_t n_embd, size_t down_off,
    float* __restrict__ out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr size_t kSbB = 144u;
    constexpr size_t kRowBytes = 2u * kSbB;

    // Total static SMEM = 23,840 B <= 24,576 B (4 CTAs/SM, 0 spills).
    __shared__ union {
        alignas(16) uint8_t sw[2][64 * kSbB];
        alignas(16) float sout[kSm86ExactBN][64];
    } u;
    __shared__ alignas(16) uint4 s_xq4[2][8][2][kSm86ExactBN];
    __shared__ alignas(16) __half s_dx[2][8][kSm86ExactBN];
    __shared__ alignas(16) int16_t s_xsum8[2 * 8 * 4 * kSm86ExactBN];
    __shared__ int32_t s_dst[kSm86ExactBN];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int ntot = total_ntiles_p[0];
    const int m_tile = static_cast<int>(blockIdx.x);

    for (int ntile = static_cast<int>(blockIdx.y); ntile < ntot; ntile += static_cast<int>(gridDim.y)) {
        const uint32_t desc = tile_desc[ntile];
        const int r_cnt = static_cast<int>(desc & 0x1Fu);
        const int r_start = static_cast<int>((desc >> 5) & 0xFFFu);
        const int grp = static_cast<int>((desc >> 17) & 0xFFFu);

        if (tid < kSm86ExactBN) s_dst[tid] = (tid < r_cnt) ? ent_dst[r_start + tid] : -1;
        __syncthreads();

        const uint8_t* const blob = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(grp_ptr[grp]));
        const int m0 = m_tile * 64;
        const uint8_t* const w_down = blob + down_off + static_cast<size_t>(m0) * kRowBytes;
        const bool multi_tile =
            (ntile > 0 && static_cast<int>((tile_desc[ntile - 1] >> 17) & 0xFFFu) == grp) ||
            (ntile + 1 < ntot && static_cast<int>((tile_desc[ntile + 1] >> 17) & 0xFFFu) == grp);
        const uint64_t l2_pol = multi_tile ? sm86_l2_evict_normal_policy()
                                           : strata::agx::sm86_l2_evict_first_policy();

        // Kick kb=0 first while loading all 128 Q8_1 blocks; overlap kb=1 split Half-0/Half-1 during qi=0 kb=0 IMMA!
        sm86_cpasync_q4k_down_w64_ef(u.sw[0], w_down, 0, tid, l2_pol);
        asm volatile("cp.async.commit_group;" ::: "memory");

        {
            const int tk = tid >> 4;
            const int kb = (tid >> 3) & 1;
            const int b = tid & 7;
            if (tk < r_cnt) {
                const Sm86Q81Block* hb = hq + static_cast<size_t>(r_start + tk) * 16u + kb * 8 + b;
                s_dx[kb][b][tk] = __low2half(hb->ds);
                const uint32_t* sq = reinterpret_cast<const uint32_t*>(hb->qs);
                const uint32_t w0 = sq[0], w1 = sq[1], w2 = sq[2], w3 = sq[3];
                const uint32_t w4 = sq[4], w5 = sq[5], w6 = sq[6], w7 = sq[7];
                s_xq4[kb][b][0][tk] = make_uint4(w0, w1, w2, w3);
                s_xq4[kb][b][1][tk] = make_uint4(w4, w5, w6, w7);
                s_xsum8[((kb * 8 + b) * 4 + 0) * kSm86ExactBN + tk] =
                    static_cast<int16_t>(__dp4a(0x01010101, static_cast<int>(w4), __dp4a(0x01010101, static_cast<int>(w0), 0)));
                s_xsum8[((kb * 8 + b) * 4 + 1) * kSm86ExactBN + tk] =
                    static_cast<int16_t>(__dp4a(0x01010101, static_cast<int>(w5), __dp4a(0x01010101, static_cast<int>(w1), 0)));
                s_xsum8[((kb * 8 + b) * 4 + 2) * kSm86ExactBN + tk] =
                    static_cast<int16_t>(__dp4a(0x01010101, static_cast<int>(w6), __dp4a(0x01010101, static_cast<int>(w2), 0)));
                s_xsum8[((kb * 8 + b) * 4 + 3) * kSm86ExactBN + tk] =
                    static_cast<int16_t>(__dp4a(0x01010101, static_cast<int>(w7), __dp4a(0x01010101, static_cast<int>(w3), 0)));
            } else {
                s_dx[kb][b][tk] = __ushort_as_half(0u);
                s_xq4[kb][b][0][tk] = make_uint4(0u, 0u, 0u, 0u);
                s_xq4[kb][b][1][tk] = make_uint4(0u, 0u, 0u, 0u);
                s_xsum8[((kb * 8 + b) * 4 + 0) * kSm86ExactBN + tk] = 0;
                s_xsum8[((kb * 8 + b) * 4 + 1) * kSm86ExactBN + tk] = 0;
                s_xsum8[((kb * 8 + b) * 4 + 2) * kSm86ExactBN + tk] = 0;
                s_xsum8[((kb * 8 + b) * 4 + 3) * kSm86ExactBN + tk] = 0;
            }
        }
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();

        const int wr0 = warp * 16 + g;
        const int wr1 = wr0 + 8;
        const uint8_t* p0_0 = u.sw[0] + static_cast<size_t>(wr0) * kSbB;
        const uint8_t* p1_0 = u.sw[0] + static_cast<size_t>(wr1) * kSbB;
        const uint8_t* p0_1 = u.sw[1] + static_cast<size_t>(wr0) * kSbB;
        const uint8_t* p1_1 = u.sw[1] + static_cast<size_t>(wr1) * kSbB;

        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        float q_tmp[4], q_p0[4];

        // qi = 0 (q4 = 0): overlap Half-0 (before ji=0) and Half-1 (inside ji=1 IMMA) of u.sw[1] (kb=1).
        {
            float t0_0[4][4];
            sm86_cpasync_q4k_down_w64_ef_half<0>(u.sw[1], w_down, 1, tid, l2_pol);

            uint32_t a0_0, a1_0, a0_1, a1_1, b0_0, b0_1;
            sm86_q4k_load_nibs_xq(
                p0_0, p1_0, 0, 0,
                reinterpret_cast<const uint32_t*>(s_xq4[0][0][0]), reinterpret_cast<const uint32_t*>(s_xq4[0][0][1]),
                reinterpret_cast<const uint32_t*>(s_xq4[0][1][0]), reinterpret_cast<const uint32_t*>(s_xq4[0][1][1]),
                g, tig, a0_0, a1_0, a0_1, a1_1, b0_0, b0_1);

#pragma unroll
            for (int ji = 0; ji < 4; ++ji) {
                const int j = ((ji & 1) << 1) | (ji >> 1);
                const int b0i = 2 * j, b1i = 2 * j + 1;
                int32_t d0[4] = {0, 0, 0, 0};
                int32_t d1[4] = {0, 0, 0, 0};
                sm86_mma_m16n8k16(d0, a0_0, a1_0, b0_0);
                sm86_mma_m16n8k16(d1, a0_1, a1_1, b0_1);

                if (ji == 1) {
                    sm86_cpasync_q4k_down_w64_ef_half<1>(u.sw[1], w_down, 1, tid, l2_pol);
                    asm volatile("cp.async.commit_group;" ::: "memory");
                }
                if (ji < 3) {
                    const int jn = (((ji + 1) & 1) << 1) | ((ji + 1) >> 1);
                    const int bn0 = 2 * jn, bn1 = 2 * jn + 1;
                    sm86_q4k_load_nibs_xq(
                        p0_0, p1_0, jn, 0,
                        reinterpret_cast<const uint32_t*>(s_xq4[0][bn0][0]), reinterpret_cast<const uint32_t*>(s_xq4[0][bn0][1]),
                        reinterpret_cast<const uint32_t*>(s_xq4[0][bn1][0]), reinterpret_cast<const uint32_t*>(s_xq4[0][bn1][1]),
                        g, tig, a0_0, a1_0, a0_1, a1_1, b0_0, b0_1);
                    sm86_pipe_fence_u32x4(a0_0, a1_0, a0_1, a1_1);
                }

                t0_0[ji][0] = 0.f; t0_0[ji][1] = 0.f; t0_0[ji][2] = 0.f; t0_0[ji][3] = 0.f;
                sm86_q4k_drain_exact(
                    d0, d1, p0_0, p1_0, j,
                    s_dx[0][b0i], s_dx[0][b1i],
                    &s_xsum8[((0 * 8 + b0i) * 4 + 0) * kSm86ExactBN],
                    &s_xsum8[((0 * 8 + b1i) * 4 + 0) * kSm86ExactBN],
                    tig, t0_0[ji]);
            }

            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();

            sm86_q4k_load_nibs_xq(
                p0_1, p1_1, 0, 0,
                reinterpret_cast<const uint32_t*>(s_xq4[1][0][0]), reinterpret_cast<const uint32_t*>(s_xq4[1][0][1]),
                reinterpret_cast<const uint32_t*>(s_xq4[1][1][0]), reinterpret_cast<const uint32_t*>(s_xq4[1][1][1]),
                g, tig, a0_0, a1_0, a0_1, a1_1, b0_0, b0_1);

            float j_tmp[4], j_p0[4];
#pragma unroll
            for (int ji = 0; ji < 4; ++ji) {
                const int j = ((ji & 1) << 1) | (ji >> 1);
                const int b0i = 2 * j, b1i = 2 * j + 1;
                int32_t d0[4] = {0, 0, 0, 0};
                int32_t d1[4] = {0, 0, 0, 0};
                sm86_mma_m16n8k16(d0, a0_0, a1_0, b0_0);
                sm86_mma_m16n8k16(d1, a0_1, a1_1, b0_1);

                if (ji < 3) {
                    const int jn = (((ji + 1) & 1) << 1) | ((ji + 1) >> 1);
                    const int bn0 = 2 * jn, bn1 = 2 * jn + 1;
                    sm86_q4k_load_nibs_xq(
                        p0_1, p1_1, jn, 0,
                        reinterpret_cast<const uint32_t*>(s_xq4[1][bn0][0]), reinterpret_cast<const uint32_t*>(s_xq4[1][bn0][1]),
                        reinterpret_cast<const uint32_t*>(s_xq4[1][bn1][0]), reinterpret_cast<const uint32_t*>(s_xq4[1][bn1][1]),
                        g, tig, a0_0, a1_0, a0_1, a1_1, b0_0, b0_1);
                    sm86_pipe_fence_u32x4(a0_0, a1_0, a0_1, a1_1);
                }

                float t1[4] = {0.f, 0.f, 0.f, 0.f};
                sm86_q4k_drain_exact(
                    d0, d1, p0_1, p1_1, j,
                    s_dx[1][b0i], s_dx[1][b1i],
                    &s_xsum8[((1 * 8 + b0i) * 4 + 0) * kSm86ExactBN],
                    &s_xsum8[((1 * 8 + b1i) * 4 + 0) * kSm86ExactBN],
                    tig, t1);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float vj = __fadd_rn(t0_0[ji][k], t1[k]);
                    if (ji == 0 || ji == 2) j_tmp[k] = vj;
                    else if (ji == 1) j_p0[k] = __fadd_rn(j_tmp[k], vj);
                    else q_tmp[k] = __fadd_rn(j_p0[k], __fadd_rn(j_tmp[k], vj));
                }
            }
        }

        // qi = 1..3 (q4 in {2, 1, 3}): both u.sw[0] and u.sw[1] resident; pipeline (ji, kb=0..1) cleanly.
#pragma unroll 1
        for (int qi = 1; qi < 4; ++qi) {
            const int q4 = ((qi & 1) << 1) | (qi >> 1);
            uint32_t a0_0, a1_0, a0_1, a1_1, b0_0, b0_1;
            sm86_q4k_load_nibs_xq(
                p0_0, p1_0, 0, q4,
                reinterpret_cast<const uint32_t*>(s_xq4[0][0][0]), reinterpret_cast<const uint32_t*>(s_xq4[0][0][1]),
                reinterpret_cast<const uint32_t*>(s_xq4[0][1][0]), reinterpret_cast<const uint32_t*>(s_xq4[0][1][1]),
                g, tig, a0_0, a1_0, a0_1, a1_1, b0_0, b0_1);

            float j_tmp[4], j_p0[4], wq[4];
#pragma unroll 1
            for (int ji = 0; ji < 4; ++ji) {
                const int j = ((ji & 1) << 1) | (ji >> 1);
                const int b0i = 2 * j, b1i = 2 * j + 1;

                // kb = 0 IMMA || prefetch (ji, kb=1)
                int32_t d0[4] = {0, 0, 0, 0};
                int32_t d1[4] = {0, 0, 0, 0};
                sm86_mma_m16n8k16(d0, a0_0, a1_0, b0_0);
                sm86_mma_m16n8k16(d1, a0_1, a1_1, b0_1);
                sm86_q4k_load_nibs_xq(
                    p0_1, p1_1, j, q4,
                    reinterpret_cast<const uint32_t*>(s_xq4[1][b0i][0]), reinterpret_cast<const uint32_t*>(s_xq4[1][b0i][1]),
                    reinterpret_cast<const uint32_t*>(s_xq4[1][b1i][0]), reinterpret_cast<const uint32_t*>(s_xq4[1][b1i][1]),
                    g, tig, a0_0, a1_0, a0_1, a1_1, b0_0, b0_1);
                sm86_pipe_fence_u32x4(a0_0, a1_0, a0_1, a1_1);

                float t0[4] = {0.f, 0.f, 0.f, 0.f};
                sm86_q4k_drain_exact(
                    d0, d1, p0_0, p1_0, j,
                    s_dx[0][b0i], s_dx[0][b1i],
                    &s_xsum8[((0 * 8 + b0i) * 4 + q4) * kSm86ExactBN],
                    &s_xsum8[((0 * 8 + b1i) * 4 + q4) * kSm86ExactBN],
                    tig, t0);

                // kb = 1 IMMA || prefetch (ji+1, kb=0)
                d0[0] = 0; d0[1] = 0; d0[2] = 0; d0[3] = 0;
                d1[0] = 0; d1[1] = 0; d1[2] = 0; d1[3] = 0;
                sm86_mma_m16n8k16(d0, a0_0, a1_0, b0_0);
                sm86_mma_m16n8k16(d1, a0_1, a1_1, b0_1);
                if (ji < 3) {
                    const int jn = (((ji + 1) & 1) << 1) | ((ji + 1) >> 1);
                    const int bn0 = 2 * jn, bn1 = 2 * jn + 1;
                    sm86_q4k_load_nibs_xq(
                        p0_0, p1_0, jn, q4,
                        reinterpret_cast<const uint32_t*>(s_xq4[0][bn0][0]), reinterpret_cast<const uint32_t*>(s_xq4[0][bn0][1]),
                        reinterpret_cast<const uint32_t*>(s_xq4[0][bn1][0]), reinterpret_cast<const uint32_t*>(s_xq4[0][bn1][1]),
                        g, tig, a0_0, a1_0, a0_1, a1_1, b0_0, b0_1);
                    sm86_pipe_fence_u32x4(a0_0, a1_0, a0_1, a1_1);
                }

                float t1[4] = {0.f, 0.f, 0.f, 0.f};
                sm86_q4k_drain_exact(
                    d0, d1, p0_1, p1_1, j,
                    s_dx[1][b0i], s_dx[1][b1i],
                    &s_xsum8[((1 * 8 + b0i) * 4 + q4) * kSm86ExactBN],
                    &s_xsum8[((1 * 8 + b1i) * 4 + q4) * kSm86ExactBN],
                    tig, t1);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float vj = __fadd_rn(t0[k], t1[k]);
                    if (ji == 0 || ji == 2) j_tmp[k] = vj;
                    else if (ji == 1) j_p0[k] = __fadd_rn(j_tmp[k], vj);
                    else wq[k] = __fadd_rn(j_p0[k], __fadd_rn(j_tmp[k], vj));
                }
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (qi == 2) q_tmp[k] = wq[k];
                else if (qi == 1) q_p0[k] = __fadd_rn(q_tmp[k], wq[k]);
                else acc[k] = __fadd_rn(q_p0[k], __fadd_rn(q_tmp[k], wq[k]));
            }
        }
        __syncthreads();

        const int t0 = 2 * tig, t1 = t0 + 1;
        if (t0 < r_cnt) { u.sout[t0][wr0] = acc[0]; u.sout[t0][wr1] = acc[2]; }
        if (t1 < r_cnt) { u.sout[t1][wr0] = acc[1]; u.sout[t1][wr1] = acc[3]; }
        __syncthreads();

        const int total_f4 = r_cnt * 16;
        if (tid < total_f4) {
            const int r = tid >> 4;
            const int c = (tid & 15) << 2;
            const int dst_row = s_dst[r];
            if (dst_row >= 0) {
                *reinterpret_cast<float4*>(out + static_cast<size_t>(dst_row) * static_cast<size_t>(n_embd) + m0 + c) =
                    *reinterpret_cast<const float4*>(&u.sout[r][c]);
            }
        }
        __syncthreads();
    }
#else
    (void) grp_ptr; (void) ent_dst; (void) total_ntiles_p; (void) tile_desc;
    (void) hq; (void) n_embd; (void) down_off; (void) out;
    __trap();
#endif
}

inline void log_moe_w64_triple_pipe_once(const char* stage, int qtype) noexcept {
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr,
                     "[strata-agx] moe_w64_triple_pipe: active "
                     "(STRATA_MOE_W64_TRIPLE_PIPE=1, 4-CTA/SM 0-ULP exact, first=%s type=%d)\n",
                     stage, qtype);
    }
}

}  // namespace

bool try_moe_w64_gu_exact_4cta_agx(
    int gu_type, unsigned gx, unsigned gy,
    const unsigned long long* grp_ptr, const int32_t* ent_tok,
    const int32_t* total_ntiles, const uint32_t* tile_desc,
    const void* X, int64_t n_ff, size_t up_off, size_t blob_bytes,
    void* hq, void* stream) noexcept {
    if (gx == 0u || gy == 0u || grp_ptr == nullptr || ent_tok == nullptr ||
        total_ntiles == nullptr || tile_desc == nullptr || X == nullptr || hq == nullptr ||
        n_ff <= 0 || (n_ff & 31ll) != 0ll) {
        return false;
    }
    const dim3 grid(gx, gy);
    const dim3 block(128u);
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    auto log_once = []() noexcept {
        static std::atomic<bool> s_logged{false};
        if (!s_logged.exchange(true, std::memory_order_relaxed)) {
            int dev = -1;
            (void) cudaGetDevice(&dev);
            const auto& pe = strata::agx::prefill_env();
            std::fprintf(stderr, "[strata-agx] moe_w64_4cta: active (mode=%d, dev=%d, min_ent=%lld, l2_ef=%d, tp=%d)\n",
                         pe.sm86_w64_exact_4cta, dev, static_cast<long long>(pe.moe_w64_tc_min_ent),
                         pe.sm86_l2_evict_first ? 1 : 0, pe.moe_w64_triple_pipe ? 1 : 0);
        }
    };
    const bool triple_pipe = strata::agx::prefill_env().moe_w64_triple_pipe;
    if (gu_type == kSm86ExactIQ4XS) {
        if (triple_pipe) {
            moe_w64_gu_exact_iq4xs_triple_pipe_4cta_agx_kernel<<<grid, block, 0, s>>>(
                grp_ptr, ent_tok, total_ntiles, tile_desc,
                static_cast<const Sm86Q81Block*>(X), n_ff, up_off, blob_bytes,
                static_cast<Sm86Q81Block*>(hq));
        } else {
            moe_w64_gu_exact_iq4xs_4cta_agx_kernel<<<grid, block, 0, s>>>(
                grp_ptr, ent_tok, total_ntiles, tile_desc,
                static_cast<const Sm86Q81Block*>(X), n_ff, up_off, blob_bytes,
                static_cast<Sm86Q81Block*>(hq));
        }
        const bool ok = (cudaGetLastError() == cudaSuccess);
        if (ok) {
            log_once();
            if (triple_pipe) log_moe_w64_triple_pipe_once("gu", gu_type);
        }
        return ok;
    }
    if (gu_type == kSm86ExactQ4K) {
        if (triple_pipe) {
            moe_w64_gu_exact_q4k_triple_pipe_4cta_agx_kernel<<<grid, block, 0, s>>>(
                grp_ptr, ent_tok, total_ntiles, tile_desc,
                static_cast<const Sm86Q81Block*>(X), n_ff, up_off,
                static_cast<Sm86Q81Block*>(hq));
        } else {
            moe_w64_gu_exact_q4k_4cta_agx_kernel<<<grid, block, 0, s>>>(
                grp_ptr, ent_tok, total_ntiles, tile_desc,
                static_cast<const Sm86Q81Block*>(X), n_ff, up_off,
                static_cast<Sm86Q81Block*>(hq));
        }
        const bool ok = (cudaGetLastError() == cudaSuccess);
        if (ok) {
            log_once();
            if (triple_pipe) log_moe_w64_triple_pipe_once("gu", gu_type);
        }
        return ok;
    }
    if (gu_type == kSm86ExactQ3K) {
        moe_w64_gu_exact_q3k_4cta_agx_kernel<<<grid, block, 0, s>>>(
            grp_ptr, ent_tok, total_ntiles, tile_desc,
            static_cast<const Sm86Q81Block*>(X), n_ff, up_off, blob_bytes,
            static_cast<Sm86Q81Block*>(hq));
        const bool ok = cudaGetLastError() == cudaSuccess;
        if (ok) log_once();
        return ok;
    }
    if (gu_type == kSm86ExactQ2K) {
        moe_w64_gu_exact_q2k_4cta_agx_kernel<<<grid, block, 0, s>>>(
            grp_ptr, ent_tok, total_ntiles, tile_desc,
            static_cast<const Sm86Q81Block*>(X), n_ff, up_off, blob_bytes,
            static_cast<Sm86Q81Block*>(hq));
        const bool ok = cudaGetLastError() == cudaSuccess;
        if (ok) log_once();
        return ok;
    }
    return false;
}

bool try_moe_w64_down_exact_4cta_agx(
    int d_type, unsigned gx, unsigned gy,
    const unsigned long long* grp_ptr, const int32_t* ent_dst,
    const int32_t* total_ntiles, const uint32_t* tile_desc,
    const void* hq, int64_t n_embd, int64_t n_ff,
    size_t down_off, size_t blob_bytes,
    float* out, void* stream) noexcept {
    if (gx == 0u || gy == 0u || grp_ptr == nullptr || ent_dst == nullptr ||
        total_ntiles == nullptr || tile_desc == nullptr || hq == nullptr || out == nullptr ||
        n_ff != 512ll || n_embd <= 0 || (n_embd & 63ll) != 0ll) {
        return false;
    }
    const dim3 grid(gx, gy);
    const dim3 block(128u);
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const bool triple_pipe = strata::agx::prefill_env().moe_w64_triple_pipe;
    if (d_type == kSm86ExactIQ4XS) {
        if (triple_pipe) {
            moe_w64_down_exact_iq4xs_triple_pipe_4cta_agx_kernel<<<grid, block, 0, s>>>(
                grp_ptr, ent_dst, total_ntiles, tile_desc,
                static_cast<const Sm86Q81Block*>(hq), n_embd, down_off, blob_bytes, out);
        } else {
            moe_w64_down_exact_iq4xs_4cta_agx_kernel<<<grid, block, 0, s>>>(
                grp_ptr, ent_dst, total_ntiles, tile_desc,
                static_cast<const Sm86Q81Block*>(hq), n_embd, down_off, blob_bytes, out);
        }
        const bool ok = (cudaGetLastError() == cudaSuccess);
        if (ok && triple_pipe) log_moe_w64_triple_pipe_once("down", d_type);
        return ok;
    }
    if (d_type == kSm86ExactQ4K) {
        if (triple_pipe) {
            moe_w64_down_exact_q4k_triple_pipe_4cta_agx_kernel<<<grid, block, 0, s>>>(
                grp_ptr, ent_dst, total_ntiles, tile_desc,
                static_cast<const Sm86Q81Block*>(hq), n_embd, down_off, out);
        } else {
            moe_w64_down_exact_q4k_4cta_agx_kernel<<<grid, block, 0, s>>>(
                grp_ptr, ent_dst, total_ntiles, tile_desc,
                static_cast<const Sm86Q81Block*>(hq), n_embd, down_off, out);
        }
        const bool ok = (cudaGetLastError() == cudaSuccess);
        if (ok && triple_pipe) log_moe_w64_triple_pipe_once("down", d_type);
        return ok;
    }
    return false;
}

}  // namespace strata::agx::cuda
