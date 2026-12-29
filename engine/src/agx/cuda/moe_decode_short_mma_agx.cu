// src/agx/cuda/moe_decode_short_mma_agx.cu - 40/40-Layer Short-Batch INT8 Tensor Core Decode MoE
// Sidecar (`STRATA_DEC_SHORT_BATCH_MMA=1`, default 0; sub-gate `STRATA_DEC_SHORT_BATCH_MMA_EXT`)
// for 2-8 active rows/expert (T in [2, 16+]) on NVIDIA Ampere (sm_86) and Ada (sm_89).
//
// Full 40/40-layer 0.000000-ULP bit-exact coverage across BOTH Q4_K_S and IQ3_S / IQ3_XXS packs:
//   - Q4_K_S (40/40 trunk + L40 MTP):
//       (IQ4_XS, IQ4_XS) [22], (IQ4_XS, Q4_K) [10], (Q3_K, IQ4_XS) [3], (Q4_K, Q4_K) [2+1],
//       (Q2_K, IQ4_XS) [1, L00], (Q3_K, Q4_K) [1], (Q4_K, IQ4_XS) [1].
//   - IQ3_S / IQ3_XXS (40/40 trunk + L40 MTP):
//       all combinations of {IQ3_S, IQ3_XXS, IQ4_XS, Q4_K, Q3_K, Q2_K}.
//
// Key silicon properties (Iteration 2b — 0-ULP exact tree + PTX-strict Split-GU + 0 B spills @ 4 CTAs/SM):
//   - Self-contained -rdc=false CUDA TU in strata_kernels (NO -use_fast_math; 0 B STACK / 0 B LOCAL spills on sm_86;sm_89).
//   - 0.000000-ULP bit-exact match to iq_kernels.cu (`native_gu_fused_kernel` / `native_down_lds_kernel`):
//       * ipb=8 formats (Q2_K, Q3_K, IQ3_XXS, IQ3_S, IQ4_XS): exact bit-reversed kb tree {0,4,2,6,1,5,3,7}
//         with Split-b (warps 0,2 own b=0..3; warps 1,3 own b=4..7), exact per-subblock FP32 expressions,
//         exact __fadd_rn warp_sum xor {16,8,4,2,1} reduction, and 40-float peak register budget via 4 KiB s_park.
//       * Q4_K (ipb=16): exact 4-warp q4-split m16n8k16 (2 passes of 16 rows) matching vec_dot_q4_K_q8_1_impl_vmmq
//         and warp_sum xor {16,8,4,2,1} bit-for-bit (zero ds.y reads -> poison-safe).
//       * IQ3_XXS: exact signed integer truncation (ls * sumi + sumi / 2) / 2 matching Split<18>::apply.
//   - Split-GU (half=0: 32 Gate rows, half=1: 32 Up rows) with PTX-strict all-warp fence.acq_rel.gpu +
//     atom.acq_rel.gpu + ld.acquire.gpu handoff in existing 3*fa scratch (0 extra VRAM, 100% CUDA-Graph safe).
//   - 100% coalesced 16-lane half-warp cp.async.cg weights (zero .L2::cache_hint Trap #2 hazard, zero magic-div,
//     hoisted pointers, UR warp pins) + overlapped 16-lane coalesced cp.async.ca SMEM X/hq (bank-free 76-word stride).
//   - __launch_bounds__(128, 4) (128 GPRs/thread -> 0 B spills across ALL GU, DOWN, and cold_ef kernels!).
//   - Flat 1D persistent grids across GU, DOWN, cold_ef_gu, and cold_ef_down (eliminates ~580K empty CTAs/step),
//     plus 0-ULP bitrev3/even-odd cold_ef with L1::no_allocate.L2::cache_hint.L2::256B on regular weight LDGs.

#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/env.hpp"
#include "strata/kernels/q3_k_scale.hpp"
#include "strata/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "strata/quant/strata-quant-common.h"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace strata::agx::cuda {
namespace {

constexpr int kShortMmaQ2K    = 10;
constexpr int kShortMmaQ3K    = 11;
constexpr int kShortMmaQ4K    = 12;
constexpr int kShortMmaIQ3XXS = 18;
constexpr int kShortMmaIQ3S   = 21;
constexpr int kShortMmaIQ4XS  = 23;
constexpr int kShortMmaBN     = 8;
constexpr int kShortMmaXStrideW = 76;  // 72 words (8 x 36B q8_1) + 4 pad -> 76 mod 32 = 12 (0-way SMEM bank conflicts!)

struct alignas(4) ShortMmaQ81Block {
    __half2 ds;       // low = d, high = s = sum(x)
    int8_t  qs[32];
};
static_assert(sizeof(ShortMmaQ81Block) == 36, "block_q8_1 layout mismatch");
static_assert(sizeof(block_q2_K) == 84 && sizeof(block_q3_K) == 110 &&
              sizeof(block_q4_K) == 144 && sizeof(block_iq3_xxs) == 98 &&
              sizeof(block_iq3_s) == 110 && sizeof(block_iq4_xs) == 136,
              "short_mma block byte size invariants");

struct alignas(16) ShortMmaTileHdr {
    const uint8_t* w_base;
    uintptr_t blob_lo;
    uintptr_t blob_hi;
    int r_cnt;
    int r_start;
    int has_edge;
    int pad0;
    int pad1;
    int pad2;
};
static_assert(sizeof(ShortMmaTileHdr) == 48, "ShortMmaTileHdr size invariant");

constexpr size_t host_sb_bytes_of(int t) noexcept {
    switch (t) {
        case kShortMmaQ2K:    return 84u;
        case kShortMmaQ3K:    return 110u;
        case kShortMmaQ4K:    return 144u;
        case kShortMmaIQ3XXS: return 98u;
        case kShortMmaIQ3S:   return 110u;
        case kShortMmaIQ4XS:  return 136u;
        default:              return 0u;
    }
}

template <int GTYPE>
__device__ __forceinline__ constexpr int sb_bytes_of() {
    if constexpr (GTYPE == kShortMmaQ2K) return 84;
    else if constexpr (GTYPE == kShortMmaQ3K) return 110;
    else if constexpr (GTYPE == kShortMmaQ4K) return 144;
    else if constexpr (GTYPE == kShortMmaIQ3XXS) return 98;
    else if constexpr (GTYPE == kShortMmaIQ3S) return 110;
    else return 136;  // kShortMmaIQ4XS
}

template <int GTYPE>
__device__ __forceinline__ constexpr int sb_stride_of() {
    // Bank-conflict-free 16B-aligned SMEM slab strides:
    //   112 B = 28 words (-4 mod 32 banks) and 144 B = 36 words (+4 mod 32 banks)
    //   map lane = 4*g + tig bijectively across all 32 banks (0 LD bank conflicts).
    if constexpr (GTYPE == kShortMmaQ2K || GTYPE == kShortMmaIQ3XXS) return 112;
    else return 144;
}

template <int GTYPE>
__device__ __forceinline__ constexpr int sb_copy_segs_of() {
    if constexpr (GTYPE == kShortMmaQ2K || GTYPE == kShortMmaIQ3XXS) return 7;
    else if constexpr (GTYPE == kShortMmaQ3K || GTYPE == kShortMmaIQ3S) return 8;
    else return 9;
}

template <int GTYPE>
__device__ __forceinline__ constexpr bool sb_unaligned_of() {
    return (sb_bytes_of<GTYPE>() & 15) != 0;
}

template <int GTYPE>
__device__ __forceinline__ constexpr int grid_elems_of() {
    if constexpr (GTYPE == kShortMmaIQ3S) return 512;
    else if constexpr (GTYPE == kShortMmaIQ3XXS) return 256;
    else return 1;
}

__device__ __forceinline__ float smem_ld_fp16_b2(const uint8_t* p) {
    const uint16_t bits = *reinterpret_cast<const uint16_t*>(p);
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ uint32_t smem_ld32_b2(const uint8_t* p) {
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p);
    return static_cast<uint32_t>(p16[0]) | (static_cast<uint32_t>(p16[1]) << 16);
}

// 0-LDC register-immediate 16-entry signed-int8 kvalues_iq4nl lookup (prmt only, zero constant-cache loads).
__device__ __forceinline__ int2 iq4nl_lookup_8(uint32_t q4) {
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

__device__ __forceinline__ void decode_q4k_sc_mn(const uint8_t* sc, int b, int& s_out, int& m_out) {
    uint32_t s, m;
    if (b < 4) {
        s = sc[b] & 63u;
        m = sc[b + 4] & 63u;
    } else {
        s = (sc[b + 4] & 0x0Fu) | ((sc[b - 4] >> 6) << 4);
        m = (sc[b + 4] >> 4) | ((sc[b] >> 6) << 4);
    }
    s_out = static_cast<int>(s);
    m_out = static_cast<int>(m);
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
// Single-cycle PTX lop3.b32 (0xF8 = a | (b & c)).
__device__ __forceinline__ uint32_t lop3_or_and(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xF8;\n" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

// Exact 4-lane signed int8 fold for Q3_K: -s * (r - 4) in [-128, +124] (0 overflow, 0 carry).
__device__ __forceinline__ uint32_t fold3_u32(uint32_t r4, int s) {
    const uint32_t a = static_cast<uint32_t>(s < 0 ? -s : s);
    const uint32_t flip = s < 0 ? 0u : 0x07070707u;
    const uint32_t bias = 0x01010101u * (128u - (s < 0 ? 4u : 3u) * a);
    return (((r4 ^ flip) * a) + bias) ^ 0x80808080u;
}

// Exact 4-lane unsigned->signed int8 fold for Q2_K: sc * q in [0, 45].
__device__ __forceinline__ uint32_t fold2_u32(uint32_t lo4, uint32_t sc_byte) {
    return (lo4 & 0x03030303u) * (sc_byte & 0x0Fu);
}

// Exact int16x2 . uint8x2 dot product (u0 * m0 + u1 * m1) in 1 SASS instruction.
__device__ __forceinline__ int32_t dp2a_lo_s16_u8(uint32_t s16_pair, uint32_t u8_pair) {
    int32_t res = 0;
    asm("dp2a.lo.s32.u32 %0, %1, %2, %0;" : "+r"(res) : "r"(s16_pair), "r"(u8_pair));
    return res;
}

// Branchless in-register sign negation for 4 non-zero magnitude bytes (g_i in [1, 62]).
__device__ __forceinline__ uint32_t signed4_fast(uint32_t g, uint32_t s4) {
    const uint32_t m = __vcmpne4(((s4 & 15u) * 0x01010101u) & 0x08040201u, 0u);
    return (g ^ m) + (m & 0x01010101u);
}

// 0-load in-register ksigns_iq2xs parity expansion for IQ3_XXS.
__device__ __forceinline__ uint32_t iq3xxs_sign4(uint32_t aux, int sh7, int nib_sh) {
    uint32_t sg = (aux >> sh7) & 0x7Fu;
    sg |= static_cast<uint32_t>(__popc(sg) & 1) << 7;
    return (sg >> nib_sh) & 0x0Fu;
}

__device__ __forceinline__ uint64_t short_mma_l2_evict_first_policy() {
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
    return pol;
}

__device__ __forceinline__ uint64_t short_mma_l2_evict_normal_policy() {
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;\n" : "=l"(pol));
    return pol;
}

// Regular LDG read-once L1-bypass + L2::cache_hint + L2::256B prefetch (cold_ef ONLY — NEVER on cp.async!).
__device__ __forceinline__ uint4 short_mma_ld_ef_u128(const void* p, uint64_t pol) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], %5;\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ uint2 short_mma_ld_ef_u64(const void* p, uint64_t pol) {
    uint2 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v2.u32 {%0,%1}, [%2], %3;\n"
                 : "=r"(v.x), "=r"(v.y) : "l"(p), "l"(pol));
    return v;
}

// PTX-strict GPU-scope release/acquire helpers for cross-CTA Split-GU partner handoff:
//   - Producer warps 0..3: st.global.cg.f32 -> ALL-warp fence.acq_rel.gpu -> __syncthreads() -> tid 0 atom.acq_rel.gpu
//   - Consumer warps 0..3: __syncthreads() -> ld.acquire.gpu.global.f32 (bypasses L1 + formal GPU acquire edge!)
__device__ __forceinline__ void short_mma_st_cg_f32(float* p, float v) {
    asm volatile("st.global.cg.f32 [%0], %1;\n" :: "l"(p), "f"(v) : "memory");
}

__device__ __forceinline__ float short_mma_ld_acquire_gpu_f32(const float* p) {
    float v;
    asm volatile("ld.acquire.gpu.global.f32 %0, [%1];\n" : "=f"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ uint32_t short_mma_atomic_add_acq_rel_gpu(uint32_t* p, uint32_t val) {
    uint32_t old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;\n"
                 : "=r"(old) : "l"(p), "r"(val) : "memory");
    return old;
}

__device__ __forceinline__ void short_mma_fence_acq_rel_gpu() {
    asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
}

__device__ __forceinline__ void mma_s8_m16n8k32(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_s8_m16n8k16(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0));
}

// 100% coalesced 16-lane half-warp cp.async.cg weight staging for NROWS in {16, 32} rows.
// Zero magic-div: 8 half-warps (hw = tid >> 4) each load kSegs contiguous 16B chunks of 1 row per iter.
// Strictly plain cp.async.cg.shared.global (ZERO .L1::no_allocate / .L2::cache_hint -> Dossier Trap #2 safe!).
template <int GTYPE, int NROWS>
__device__ __forceinline__ void cpasync_w_slab(uint8_t* sw, const uint8_t* w_base,
                                               size_t row_bytes, int kb, int hw, int seg,
                                               uintptr_t blob_lo, uintptr_t blob_hi) {
    constexpr int SB_B = sb_bytes_of<GTYPE>();
    constexpr int SB_S = sb_stride_of<GTYPE>();
    constexpr int kSegs = sb_copy_segs_of<GTYPE>();
    constexpr bool kUnaligned = sb_unaligned_of<GTYPE>();
    constexpr int kIters = NROWS / 8;
    if (seg >= kSegs) return;
    const uintptr_t safe16 = (blob_lo + 15u) & ~uintptr_t(15);
    uintptr_t raw = reinterpret_cast<uintptr_t>(w_base) + static_cast<size_t>(hw) * row_bytes +
                    static_cast<size_t>(kb) * static_cast<size_t>(SB_B);
    const size_t row_step = static_cast<size_t>(8) * row_bytes;
    uint8_t* dst = sw + static_cast<size_t>(hw) * SB_S + static_cast<size_t>(seg) * 16u;
    constexpr size_t kDstStep = static_cast<size_t>(8) * SB_S;
#pragma unroll
    for (int p = 0; p < kIters; ++p) {
        const unsigned sm = static_cast<unsigned>(__cvta_generic_to_shared(dst));
        if constexpr (kUnaligned) {
            const uintptr_t base16 = raw & ~uintptr_t(15);
            const uintptr_t addr = base16 + static_cast<size_t>(seg) * 16u;
            const bool full16 = (addr >= blob_lo) && (addr + 16u <= blob_hi);
            const uintptr_t src = full16 ? addr : safe16;
            const int z = full16 ? 16 : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(sm), "l"(src), "r"(z) : "memory");
        } else {
            const uintptr_t addr = raw + static_cast<size_t>(seg) * 16u;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                         :: "r"(sm), "l"(addr) : "memory");
        }
        raw += row_step;
        dst += kDstStep;
    }
}

template <int GTYPE, int NROWS>
__device__ __forceinline__ void edge_fixup_w_slab(uint8_t* sw, const uint8_t* w_base,
                                                  size_t row_bytes, int kb, int hw, int seg,
                                                  uintptr_t blob_lo, uintptr_t blob_hi) {
    constexpr int SB_B = sb_bytes_of<GTYPE>();
    constexpr int SB_S = sb_stride_of<GTYPE>();
    constexpr int kSegs = sb_copy_segs_of<GTYPE>();
    constexpr int kIters = NROWS / 8;
    if (seg >= kSegs) return;
    const size_t k_off = static_cast<size_t>(kb) * static_cast<size_t>(SB_B);
    for (int p = 0; p < kIters; ++p) {
        const int row = p * 8 + hw;
        const uintptr_t raw = reinterpret_cast<uintptr_t>(w_base) + static_cast<size_t>(row) * row_bytes + k_off;
        const uintptr_t base16 = raw & ~uintptr_t(15);
        const uintptr_t addr = base16 + static_cast<size_t>(seg) * 16u;
        if ((addr < blob_lo) || (addr + 16u > blob_hi)) {
            const uintptr_t lo = addr > raw ? addr : raw;
            const uintptr_t hi = (addr + 16u) < (raw + static_cast<size_t>(SB_B)) ? (addr + 16u)
                                                                                  : (raw + static_cast<size_t>(SB_B));
            uint8_t* dst = sw + static_cast<size_t>(row) * SB_S;
            for (uintptr_t ptr = lo; ptr < hi; ++ptr) {
                dst[static_cast<int>(ptr - base16)] = *reinterpret_cast<const uint8_t*>(ptr);
            }
        }
    }
}

// 100% coalesced 16-lane half-warp cp.async.ca SMEM activation stager (8 tokens x 8 q8_1 blocks -> 76-word stride).
// Zero scattered __ldg, zero bank conflicts on read, overlapped with weight cp.async.cg.
__device__ __forceinline__ void cpasync_x_slab(uint32_t* s_xw_stage,
                                               const ShortMmaQ81Block* X,
                                               const int32_t* s_tok,
                                               int r_cnt, int r_start, bool use_tok_lut,
                                               int nb_blocks, int kb, int hw, int lane16) {
    const int tk = hw;  // 0..7 (8 half-warps = 8 tokens!)
    int row_idx = -1;
    if (tk < r_cnt) {
        row_idx = use_tok_lut ? s_tok[tk] : (r_start + tk);
    }
    const bool ok = (row_idx >= 0);
    const uintptr_t safe_p = reinterpret_cast<uintptr_t>(X);
    const uintptr_t src_base = ok
        ? reinterpret_cast<uintptr_t>(X + static_cast<size_t>(row_idx) * static_cast<size_t>(nb_blocks) +
                                      static_cast<size_t>(kb) * 8u)
        : safe_p;
    const int z = ok ? 4 : 0;
    uint32_t* const dst_row = s_xw_stage + tk * kShortMmaXStrideW;
#pragma unroll
    for (int p = 0; p < 5; ++p) {
        const int w = p * 16 + lane16;
        if (w < 72) {
            const unsigned sm = static_cast<unsigned>(__cvta_generic_to_shared(dst_row + w));
            const uintptr_t addr = ok ? (src_base + static_cast<size_t>(w) * 4u) : safe_p;
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"
                         :: "r"(sm), "l"(addr), "r"(z) : "memory");
        }
    }
}

// Compile-time constant-index 4x4 accumulator writer: keeps #pragma unroll 1 loops compact while
// guaranteeing 100% SROA promotion of dst[4][4] into GPRs (0 B .local stack on sm_86/sm_89!).
template <bool ACCUM, bool FADD_RN, bool BARRIER = true>
__device__ __forceinline__ void store_4x4_slot(float (&dst)[4][4], int bi,
                                               float v0, float v1, float v2, float v3) {
    auto upd = [&](float& a0, float& a1, float& a2, float& a3) {
        if constexpr (!ACCUM) {
            a0 = v0; a1 = v1; a2 = v2; a3 = v3;
            if constexpr (BARRIER) {
                asm volatile("" : "+f"(a0), "+f"(a1), "+f"(a2), "+f"(a3));
            }
        } else if constexpr (FADD_RN) {
            a0 = __fadd_rn(a0, v0);
            a1 = __fadd_rn(a1, v1);
            a2 = __fadd_rn(a2, v2);
            a3 = __fadd_rn(a3, v3);
        } else {
            a0 += v0;
            a1 += v1;
            a2 += v2;
            a3 += v3;
        }
    };
    switch (bi) {
        case 0: upd(dst[0][0], dst[0][1], dst[0][2], dst[0][3]); break;
        case 1: upd(dst[1][0], dst[1][1], dst[1][2], dst[1][3]); break;
        case 2: upd(dst[2][0], dst[2][1], dst[2][2], dst[2][3]); break;
        default: upd(dst[3][0], dst[3][1], dst[3][2], dst[3][3]); break;
    }
}

// Exact 0.000000-ULP 4-subblock (b = b_base .. b_base + 3) INT8 TC evaluator for ipb=8 formats:
// {IQ4_XS=23, Q3_K=11, Q2_K=10, IQ3_S=21, IQ3_XXS=18}.
// Matches iq_kernels.cu Split<GTYPE>::apply FP32 expression and FMA/FADD semantics bit-for-bit!
template <int GTYPE, bool ACCUM, bool FADD_RN>
__device__ __forceinline__ void eval_sb_exact_4b(const uint8_t* blk0, const uint8_t* blk1,
                                                 const uint32_t* s_xw, const uint32_t* s_grid,
                                                 int b_base, int g, int tig, float (&dst)[4][4]) {
    const int tk0_off = (2 * tig) * kShortMmaXStrideW;
    const int tk1_off = (2 * tig + 1) * kShortMmaXStrideW;
    const int g_off = g * kShortMmaXStrideW;

    if constexpr (GTYPE == kShortMmaIQ4XS) {
        (void) s_grid;
        const float d0_all = smem_ld_fp16_b2(blk0);
        const float d1_all = smem_ld_fp16_b2(blk1);
        const uint16_t sh0 = *reinterpret_cast<const uint16_t*>(blk0 + 2);
        const uint16_t sh1 = *reinterpret_cast<const uint16_t*>(blk1 + 2);
        const uint8_t* sl0 = blk0 + 4;
        const uint8_t* sl1 = blk1 + 4;
#pragma unroll 1
        for (int bi = 0; bi < 4; ++bi) {
            const int b = b_base + bi;
            const int ls0 = (((sl0[b >> 1] >> ((b & 1) * 4)) & 0x0F) | (((sh0 >> (2 * b)) & 0x03) << 4)) - 32;
            const int ls1 = (((sl1[b >> 1] >> ((b & 1) * 4)) & 0x0F) | (((sh1 >> (2 * b)) & 0x03) << 4)) - 32;
            const uint32_t raw0 = smem_ld32_b2(blk0 + 8 + 16 * b + tig * 4);
            const uint32_t raw1 = smem_ld32_b2(blk1 + 8 + 16 * b + tig * 4);
            const int2 v0 = iq4nl_lookup_8(raw0);
            const int2 v1 = iq4nl_lookup_8(raw1);
            const int b9 = b * 9;
            const uint32_t b0 = s_xw[g_off + b9 + 1 + tig];
            const uint32_t b1 = s_xw[g_off + b9 + 5 + tig];
            int32_t d[4] = {0, 0, 0, 0};
            mma_s8_m16n8k32(d, static_cast<uint32_t>(v0.x), static_cast<uint32_t>(v1.x),
                            static_cast<uint32_t>(v0.y), static_cast<uint32_t>(v1.y), b0, b1);
            const uint32_t ds0_u = s_xw[tk0_off + b9];
            const uint32_t ds1_u = s_xw[tk1_off + b9];
            const float dx0 = __low2float(*reinterpret_cast<const __half2*>(&ds0_u));
            const float dx1 = __low2float(*reinterpret_cast<const __half2*>(&ds1_u));
            store_4x4_slot<ACCUM, FADD_RN>(
                dst, bi,
                (d0_all * dx0) * static_cast<float>(d[0] * ls0),
                (d0_all * dx1) * static_cast<float>(d[1] * ls0),
                (d1_all * dx0) * static_cast<float>(d[2] * ls1),
                (d1_all * dx1) * static_cast<float>(d[3] * ls1));
        }
    } else if constexpr (GTYPE == kShortMmaQ3K) {
        (void) s_grid;
        const float d0_all = smem_ld_fp16_b2(blk0 + 108);
        const float d1_all = smem_ld_fp16_b2(blk1 + 108);
        const int n = b_base >> 2;  // 0 for b=0..3, 1 for b=4..7
        const uint32_t raw0_lo = smem_ld32_b2(blk0 + 32 + 32 * n + tig * 4);
        const uint32_t raw0_hi = smem_ld32_b2(blk0 + 48 + 32 * n + tig * 4);
        const uint32_t raw1_lo = smem_ld32_b2(blk1 + 32 + 32 * n + tig * 4);
        const uint32_t raw1_hi = smem_ld32_b2(blk1 + 48 + 32 * n + tig * 4);
#pragma unroll 1
        for (int j = 0; j < 4; ++j) {
            const int b = b_base + j;
            const int shift = 2 * j;
            const uint32_t hm0_lo = smem_ld32_b2(blk0 + tig * 4);
            const uint32_t hm0_hi = smem_ld32_b2(blk0 + 16 + tig * 4);
            const uint32_t hm1_lo = smem_ld32_b2(blk1 + tig * 4);
            const uint32_t hm1_hi = smem_ld32_b2(blk1 + 16 + tig * 4);
            const int s0_lo = strata::kernels::q3_k_scale_at(blk0 + 96, 2 * b + 0);
            const int s0_hi = strata::kernels::q3_k_scale_at(blk0 + 96, 2 * b + 1);
            const int s1_lo = strata::kernels::q3_k_scale_at(blk1 + 96, 2 * b + 0);
            const int s1_hi = strata::kernels::q3_k_scale_at(blk1 + 96, 2 * b + 1);
            const uint32_t r0_lo = lop3_or_and((raw0_lo >> shift) & 0x03030303u, (hm0_lo >> b) << 2, 0x04040404u);
            const uint32_t r0_hi = lop3_or_and((raw0_hi >> shift) & 0x03030303u, (hm0_hi >> b) << 2, 0x04040404u);
            const uint32_t r1_lo = lop3_or_and((raw1_lo >> shift) & 0x03030303u, (hm1_lo >> b) << 2, 0x04040404u);
            const uint32_t r1_hi = lop3_or_and((raw1_hi >> shift) & 0x03030303u, (hm1_hi >> b) << 2, 0x04040404u);
            const uint32_t a0 = fold3_u32(r0_lo, s0_lo);
            const uint32_t a2 = fold3_u32(r0_hi, s0_hi);
            const uint32_t a1 = fold3_u32(r1_lo, s1_lo);
            const uint32_t a3 = fold3_u32(r1_hi, s1_hi);
            const int b9 = b * 9;
            const uint32_t b0 = s_xw[g_off + b9 + 1 + tig];
            const uint32_t b1 = s_xw[g_off + b9 + 5 + tig];
            int32_t d[4] = {0, 0, 0, 0};
            mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
            const uint32_t ds0_u = s_xw[tk0_off + b9];
            const uint32_t ds1_u = s_xw[tk1_off + b9];
            const float dx0 = __low2float(*reinterpret_cast<const __half2*>(&ds0_u));
            const float dx1 = __low2float(*reinterpret_cast<const __half2*>(&ds1_u));
            store_4x4_slot<ACCUM, FADD_RN>(
                dst, j,
                d0_all * dx0 * static_cast<float>(-d[0]),
                d0_all * dx1 * static_cast<float>(-d[1]),
                d1_all * dx0 * static_cast<float>(-d[2]),
                d1_all * dx1 * static_cast<float>(-d[3]));
        }
    } else if constexpr (GTYPE == kShortMmaQ2K) {
        (void) s_grid;
        const float d0_all = smem_ld_fp16_b2(blk0 + 80);
        const float m0_all = smem_ld_fp16_b2(blk0 + 82);
        const float d1_all = smem_ld_fp16_b2(blk1 + 80);
        const float m1_all = smem_ld_fp16_b2(blk1 + 82);
        const int n = b_base >> 2;
        const uint32_t raw0_lo = smem_ld32_b2(blk0 + 16 + 32 * n + tig * 4);
        const uint32_t raw0_hi = smem_ld32_b2(blk0 + 32 + 32 * n + tig * 4);
        const uint32_t raw1_lo = smem_ld32_b2(blk1 + 16 + 32 * n + tig * 4);
        const uint32_t raw1_hi = smem_ld32_b2(blk1 + 32 + 32 * n + tig * 4);
#pragma unroll 1
        for (int j = 0; j < 4; ++j) {
            const int b = b_base + j;
            const int shift = 2 * j;
            const uint32_t c0_p = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(blk0 + 2 * b));
            const uint32_t c1_p = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(blk1 + 2 * b));
            const uint32_t c0_lo = c0_p & 0xFFu, c0_hi = c0_p >> 8;
            const uint32_t c1_lo = c1_p & 0xFFu, c1_hi = c1_p >> 8;
            const uint32_t a0 = fold2_u32(raw0_lo >> shift, c0_lo);
            const uint32_t a2 = fold2_u32(raw0_hi >> shift, c0_hi);
            const uint32_t a1 = fold2_u32(raw1_lo >> shift, c1_lo);
            const uint32_t a3 = fold2_u32(raw1_hi >> shift, c1_hi);
            const int b9 = b * 9;
            const uint32_t b0 = s_xw[g_off + b9 + 1 + tig];
            const uint32_t b1 = s_xw[g_off + b9 + 5 + tig];
            int h0 = __dp4a(0x01010101, static_cast<int>(b0), 0);
            int h1 = __dp4a(0x01010101, static_cast<int>(b1), 0);
            h0 += __shfl_xor_sync(0xFFFFFFFFu, h0, 1);
            h0 += __shfl_xor_sync(0xFFFFFFFFu, h0, 2);
            h1 += __shfl_xor_sync(0xFFFFFFFFu, h1, 1);
            h1 += __shfl_xor_sync(0xFFFFFFFFu, h1, 2);
            const uint32_t xh_g = static_cast<uint32_t>(static_cast<uint16_t>(static_cast<int16_t>(h0))) |
                                  (static_cast<uint32_t>(static_cast<uint16_t>(static_cast<int16_t>(h1))) << 16);
            const uint32_t sp0 = __shfl_sync(0xFFFFFFFFu, xh_g, (2 * tig) << 2);
            const uint32_t sp1 = __shfl_sync(0xFFFFFFFFu, xh_g, ((2 * tig) + 1) << 2);
            int32_t d[4] = {0, 0, 0, 0};
            mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
            const uint32_t m0_p = (c0_lo >> 4) | ((c0_hi >> 4) << 8);
            const uint32_t m1_p = (c1_lo >> 4) | ((c1_hi >> 4) << 8);
            const int32_t u00 = dp2a_lo_s16_u8(sp0, m0_p);
            const int32_t u01 = dp2a_lo_s16_u8(sp1, m0_p);
            const int32_t u10 = dp2a_lo_s16_u8(sp0, m1_p);
            const int32_t u11 = dp2a_lo_s16_u8(sp1, m1_p);
            const uint32_t ds0_u = s_xw[tk0_off + b9];
            const uint32_t ds1_u = s_xw[tk1_off + b9];
            const float dx0 = __low2float(*reinterpret_cast<const __half2*>(&ds0_u));
            const float dx1 = __low2float(*reinterpret_cast<const __half2*>(&ds1_u));
            store_4x4_slot<ACCUM, FADD_RN>(
                dst, j,
                dx0 * (d0_all * static_cast<float>(d[0]) - m0_all * static_cast<float>(u00)),
                dx1 * (d0_all * static_cast<float>(d[1]) - m0_all * static_cast<float>(u01)),
                dx0 * (d1_all * static_cast<float>(d[2]) - m1_all * static_cast<float>(u10)),
                dx1 * (d1_all * static_cast<float>(d[3]) - m1_all * static_cast<float>(u11)));
        }
    } else if constexpr (GTYPE == kShortMmaIQ3S) {
        const float d0_all = smem_ld_fp16_b2(blk0);
        const float d1_all = smem_ld_fp16_b2(blk1);
        const uint32_t sc0_all = smem_ld32_b2(blk0 + 106);
        const uint32_t sc1_all = smem_ld32_b2(blk1 + 106);
        const int sg_sh_lo = 4 * tig;
        const int sg_sh_hi = 16 + sg_sh_lo;
#pragma unroll 1
        for (int bi = 0; bi < 4; ++bi) {
            const int b = b_base + bi;
            const uint32_t qh0 = static_cast<uint32_t>(blk0[66 + b]);
            const uint32_t qh1 = static_cast<uint32_t>(blk1[66 + b]);
            const uint32_t idx0_lo = static_cast<uint32_t>(blk0[2 + 8 * b + tig]) | (((qh0 >> tig) & 1u) << 8);
            const uint32_t idx0_hi = static_cast<uint32_t>(blk0[2 + 8 * b + 4 + tig]) | (((qh0 >> (4 + tig)) & 1u) << 8);
            const uint32_t idx1_lo = static_cast<uint32_t>(blk1[2 + 8 * b + tig]) | (((qh1 >> tig) & 1u) << 8);
            const uint32_t idx1_hi = static_cast<uint32_t>(blk1[2 + 8 * b + 4 + tig]) | (((qh1 >> (4 + tig)) & 1u) << 8);
            const uint32_t sg0 = smem_ld32_b2(blk0 + 74 + 4 * b);
            const uint32_t sg1 = smem_ld32_b2(blk1 + 74 + 4 * b);
            const uint32_t a0 = signed4_fast(s_grid[idx0_lo], sg0 >> sg_sh_lo);
            const uint32_t a2 = signed4_fast(s_grid[idx0_hi], sg0 >> sg_sh_hi);
            const uint32_t a1 = signed4_fast(s_grid[idx1_lo], sg1 >> sg_sh_lo);
            const uint32_t a3 = signed4_fast(s_grid[idx1_hi], sg1 >> sg_sh_hi);
            const int b9 = b * 9;
            const uint32_t b0 = s_xw[g_off + b9 + 1 + tig];
            const uint32_t b1 = s_xw[g_off + b9 + 5 + tig];
            int32_t d[4] = {0, 0, 0, 0};
            mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
            const int ls0 = static_cast<int>((((sc0_all >> (4 * b)) & 0x0Fu) << 1) | 1u);
            const int ls1 = static_cast<int>((((sc1_all >> (4 * b)) & 0x0Fu) << 1) | 1u);
            const uint32_t ds0_u = s_xw[tk0_off + b9];
            const uint32_t ds1_u = s_xw[tk1_off + b9];
            const float dx0 = __low2float(*reinterpret_cast<const __half2*>(&ds0_u));
            const float dx1 = __low2float(*reinterpret_cast<const __half2*>(&ds1_u));
            store_4x4_slot<ACCUM, FADD_RN>(
                dst, bi,
                (d0_all * dx0) * static_cast<float>(d[0] * ls0),
                (d0_all * dx1) * static_cast<float>(d[1] * ls0),
                (d1_all * dx0) * static_cast<float>(d[2] * ls1),
                (d1_all * dx1) * static_cast<float>(d[3] * ls1));
        }
    } else {
        // IQ3_XXS (98 B): exact signed integer truncation (ls * sumi + sumi / 2) / 2 matching Split<18>::apply!
        const float d0_all = smem_ld_fp16_b2(blk0);
        const float d1_all = smem_ld_fp16_b2(blk1);
        const int sh_lo = 7 * (tig >> 1);
        const int sh_hi = 14 + sh_lo;
        const int nib_sh = (tig & 1) * 4;
#pragma unroll 1
        for (int bi = 0; bi < 4; ++bi) {
            const int b = b_base + bi;
            const uint32_t aux0 = smem_ld32_b2(blk0 + 66 + 4 * b);
            const uint32_t aux1 = smem_ld32_b2(blk1 + 66 + 4 * b);
            const uint32_t a0 = signed4_fast(s_grid[blk0[2 + 8 * b + tig]],     iq3xxs_sign4(aux0, sh_lo, nib_sh));
            const uint32_t a2 = signed4_fast(s_grid[blk0[2 + 8 * b + 4 + tig]], iq3xxs_sign4(aux0, sh_hi, nib_sh));
            const uint32_t a1 = signed4_fast(s_grid[blk1[2 + 8 * b + tig]],     iq3xxs_sign4(aux1, sh_lo, nib_sh));
            const uint32_t a3 = signed4_fast(s_grid[blk1[2 + 8 * b + 4 + tig]], iq3xxs_sign4(aux1, sh_hi, nib_sh));
            const int b9 = b * 9;
            const uint32_t b0 = s_xw[g_off + b9 + 1 + tig];
            const uint32_t b1 = s_xw[g_off + b9 + 5 + tig];
            int32_t d[4] = {0, 0, 0, 0};
            mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
            const int ls0 = static_cast<int>(aux0 >> 28);
            const int ls1 = static_cast<int>(aux1 >> 28);
            const int s00 = (ls0 * d[0] + d[0] / 2) / 2;
            const int s01 = (ls0 * d[1] + d[1] / 2) / 2;
            const int s10 = (ls1 * d[2] + d[2] / 2) / 2;
            const int s11 = (ls1 * d[3] + d[3] / 2) / 2;
            const uint32_t ds0_u = s_xw[tk0_off + b9];
            const uint32_t ds1_u = s_xw[tk1_off + b9];
            const float dx0 = __low2float(*reinterpret_cast<const __half2*>(&ds0_u));
            const float dx1 = __low2float(*reinterpret_cast<const __half2*>(&ds1_u));
            store_4x4_slot<ACCUM, FADD_RN>(
                dst, bi,
                (d0_all * dx0) * static_cast<float>(s00),
                (d0_all * dx1) * static_cast<float>(s01),
                (d1_all * dx0) * static_cast<float>(s10),
                (d1_all * dx1) * static_cast<float>(s11));
        }
    }
}

// Exact 0.000000-ULP Q4_K (ipb=16) single-slice evaluator matching vec_dot_q4_K_q8_1_impl_vmmq bit-for-bit.
// Outputs into scalar refs (r0..r3) so callers update 4x4 accumulators via store_4x4_slot (0 B .local stack!).
__device__ __forceinline__ void eval_sb_exact_q4k_j(const uint8_t* blk0, const uint8_t* blk1,
                                                    int j, int q4, const uint32_t* s_xw,
                                                    int g, int tig,
                                                    float& r0, float& r1, float& r2, float& r3) {
    const float2 dm0 = __half22float2(*reinterpret_cast<const __half2*>(blk0));
    const float2 dm1 = __half22float2(*reinterpret_cast<const __half2*>(blk1));
    const int b0_idx = 2 * j;
    const int b1_idx = 2 * j + 1;
    int s0a, m0a, s0b, m0b, s1a, m1a, s1b, m1b;
    decode_q4k_sc_mn(blk0 + 4, b0_idx, s0a, m0a);
    decode_q4k_sc_mn(blk0 + 4, b1_idx, s0b, m0b);
    decode_q4k_sc_mn(blk1 + 4, b0_idx, s1a, m1a);
    decode_q4k_sc_mn(blk1 + 4, b1_idx, s1b, m1b);

    uint32_t a0_0 = 0u, a1_0 = 0u, a0_1 = 0u, a1_1 = 0u;
    if (tig < 2) {
        const uint32_t raw0 = *reinterpret_cast<const uint32_t*>(blk0 + 16 + 32 * j + tig * 16 + q4 * 4);
        const uint32_t raw1 = *reinterpret_cast<const uint32_t*>(blk1 + 16 + 32 * j + tig * 16 + q4 * 4);
        a0_0 = raw0 & 0x0F0F0F0Fu;
        a1_0 = raw1 & 0x0F0F0F0Fu;
        a0_1 = (raw0 >> 4) & 0x0F0F0F0Fu;
        a1_1 = (raw1 >> 4) & 0x0F0F0F0Fu;
    }

    const int g_off = g * kShortMmaXStrideW;
    const uint32_t w0_lo = s_xw[g_off + b0_idx * 9 + 1 + q4];
    const uint32_t w0_hi = s_xw[g_off + b0_idx * 9 + 5 + q4];
    const uint32_t w1_lo = s_xw[g_off + b1_idx * 9 + 1 + q4];
    const uint32_t w1_hi = s_xw[g_off + b1_idx * 9 + 5 + q4];

    const uint32_t b0_0 = (tig == 0) ? w0_lo : ((tig == 1) ? w0_hi : 0u);
    const uint32_t b0_1 = (tig == 0) ? w1_lo : ((tig == 1) ? w1_hi : 0u);
    int32_t d0[4] = {0, 0, 0, 0};
    int32_t d1[4] = {0, 0, 0, 0};
    mma_s8_m16n8k16(d0, a0_0, a1_0, b0_0);
    mma_s8_m16n8k16(d1, a0_1, a1_1, b0_1);

    const int u0_g = __dp4a(0x01010101, static_cast<int>(w0_hi), __dp4a(0x01010101, static_cast<int>(w0_lo), 0));
    const int u1_g = __dp4a(0x01010101, static_cast<int>(w1_hi), __dp4a(0x01010101, static_cast<int>(w1_lo), 0));
    const int lane_t0 = (2 * tig) << 2;
    const int lane_t1 = ((2 * tig) + 1) << 2;
    const int u0x = __shfl_sync(0xFFFFFFFFu, u0_g, lane_t0);
    const int u0y = __shfl_sync(0xFFFFFFFFu, u0_g, lane_t1);
    const int u1x = __shfl_sync(0xFFFFFFFFu, u1_g, lane_t0);
    const int u1y = __shfl_sync(0xFFFFFFFFu, u1_g, lane_t1);

    const int tk0_off = (2 * tig) * kShortMmaXStrideW;
    const int tk1_off = (2 * tig + 1) * kShortMmaXStrideW;
    const uint32_t ds0_x = s_xw[tk0_off + b0_idx * 9];
    const uint32_t ds0_y = s_xw[tk1_off + b0_idx * 9];
    const uint32_t ds1_x = s_xw[tk0_off + b1_idx * 9];
    const uint32_t ds1_y = s_xw[tk1_off + b1_idx * 9];
    const float dx0_x = __low2float(*reinterpret_cast<const __half2*>(&ds0_x));
    const float dx0_y = __low2float(*reinterpret_cast<const __half2*>(&ds0_y));
    const float dx1_x = __low2float(*reinterpret_cast<const __half2*>(&ds1_x));
    const float dx1_y = __low2float(*reinterpret_cast<const __half2*>(&ds1_y));

    {
        float sd = 0.0f, sm = 0.0f;
        sd += dx0_x * static_cast<float>(d0[0] * s0a);
        sm += dx0_x * static_cast<float>(u0x * m0a);
        sd += dx1_x * static_cast<float>(d1[0] * s0b);
        sm += dx1_x * static_cast<float>(u1x * m0b);
        r0 = dm0.x * sd - dm0.y * sm;
    }
    {
        float sd = 0.0f, sm = 0.0f;
        sd += dx0_y * static_cast<float>(d0[1] * s0a);
        sm += dx0_y * static_cast<float>(u0y * m0a);
        sd += dx1_y * static_cast<float>(d1[1] * s0b);
        sm += dx1_y * static_cast<float>(u1y * m0b);
        r1 = dm0.x * sd - dm0.y * sm;
    }
    {
        float sd = 0.0f, sm = 0.0f;
        sd += dx0_x * static_cast<float>(d0[2] * s1a);
        sm += dx0_x * static_cast<float>(u0x * m1a);
        sd += dx1_x * static_cast<float>(d1[2] * s1b);
        sm += dx1_x * static_cast<float>(u1x * m1b);
        r2 = dm1.x * sd - dm1.y * sm;
    }
    {
        float sd = 0.0f, sm = 0.0f;
        sd += dx0_y * static_cast<float>(d0[3] * s1a);
        sm += dx0_y * static_cast<float>(u0y * m1a);
        sd += dx1_y * static_cast<float>(d1[3] * s1b);
        sm += dx1_y * static_cast<float>(u1y * m1b);
        r3 = dm1.x * sd - dm1.y * sm;
    }
}

__device__ __forceinline__ void short_mma_store_q8_1(float xi, ShortMmaQ81Block* dst, long long idx) {
    float amax = fabsf(xi);
    float sum = xi;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    }
    const float d = strata::kernels::q8_1_finite(amax / 127.0f);
    const int8_t q = strata::kernels::q8_1_quant(xi, d, amax);
    const long long ib = idx >> 5;
    const int lane = static_cast<int>(idx & 31);
    dst[ib].qs[lane] = q;
    if (lane == 0) {
        dst[ib].ds = strata::kernels::q8_1_ds(d, sum);
    }
}

// 3-bit bit-reversal for exact warp_sum kb order {0, 4, 2, 6, 1, 5, 3, 7} (zero stack LUT).
__device__ __forceinline__ int bitrev3(int s) {
    return ((s & 1) << 2) | (s & 2) | ((s >> 2) & 1);
}
#endif

// Stage 0: 1-CTA deterministic tile, cold-group & Split-GU arrive_cnt builder (0 atomics, 0 extra VRAM, graph-safe).
__global__ void __launch_bounds__(512)
short_mma_build_tiles_kernel(const int32_t* __restrict__ grp_start,
                             const int32_t* __restrict__ n_groups,
                             int32_t* __restrict__ total_ntiles,
                             uint32_t* __restrict__ tile_desc,
                             int32_t* __restrict__ total_ncold,
                             int32_t* __restrict__ cold_grp_idx,
                             int32_t* __restrict__ overflow_flag,
                             uint32_t* __restrict__ arrive_cnt,
                             int cap_groups, int max_tiles, int m_tiles_gu, int min_cnt) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;   // 0..15

    int ng = n_groups[0];
    const bool ng_ovf = (ng < 0 || ng > cap_groups || ng > 1024);
    if (ng < 0) ng = 0;
    if (ng > cap_groups) ng = cap_groups;
    if (ng > 1024) ng = 1024;

    const int g0 = tid;
    const int g1 = tid + 512;

    int s0 = 0, c0 = 0, nt0 = 0, nc0 = 0;
    if (g0 < ng) {
        s0 = grp_start[g0];
        c0 = grp_start[g0 + 1] - s0;
        if (c0 >= min_cnt) nt0 = (c0 + kShortMmaBN - 1) / kShortMmaBN;
        else if (c0 > 0 && cold_grp_idx != nullptr) nc0 = 1;
    }
    int s1 = 0, c1 = 0, nt1 = 0, nc1 = 0;
    if (g1 < ng) {
        s1 = grp_start[g1];
        c1 = grp_start[g1 + 1] - s1;
        if (c1 >= min_cnt) nt1 = (c1 + kShortMmaBN - 1) / kShortMmaBN;
        else if (c1 > 0 && cold_grp_idx != nullptr) nc1 = 1;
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
        if (total_ncold != nullptr) total_ncold[0] = ovf ? 0 : tot_c;
    }
    if (ovf) return;

    // Deterministically zero Split-GU arrival counters (initcheck-clean & CUDA-Graph replay-safe).
    if (arrive_cnt != nullptr && tot_t > 0) {
        const int total_pairs = tot_t * m_tiles_gu;
        for (int i = tid; i < total_pairs; i += 512) {
            arrive_cnt[i] = 0u;
        }
    }

    const int base_t0 = (warp > 0 ? s_wt[warp - 1] : 0) + (pt0 - nt0);
    const int base_t1 = s_wt[warp + 15] + (pt1 - nt1);
    const int base_c0 = (warp > 0 ? s_wc[warp - 1] : 0) + (pc0 - nc0);
    const int base_c1 = s_wc[warp + 15] + (pc1 - nc1);

    if (nt0 > 0) {
        for (int t = 0; t < nt0; ++t) {
            const int r_start = s0 + t * kShortMmaBN;
            const int r_cnt = min(kShortMmaBN, c0 - t * kShortMmaBN);
            tile_desc[base_t0 + t] = static_cast<uint32_t>(r_cnt & 0x1F) |
                                     (static_cast<uint32_t>(r_start & 0xFFF) << 5) |
                                     (static_cast<uint32_t>(g0 & 0xFFF) << 17);
        }
    } else if (nc0 > 0 && cold_grp_idx != nullptr) {
        cold_grp_idx[base_c0] = g0;
    }

    if (nt1 > 0) {
        for (int t = 0; t < nt1; ++t) {
            const int r_start = s1 + t * kShortMmaBN;
            const int r_cnt = min(kShortMmaBN, c1 - t * kShortMmaBN);
            tile_desc[base_t1 + t] = static_cast<uint32_t>(r_cnt & 0x1F) |
                                     (static_cast<uint32_t>(r_start & 0xFFF) << 5) |
                                     (static_cast<uint32_t>(g1 & 0xFFF) << 17);
        }
    } else if (nc1 > 0 && cold_grp_idx != nullptr) {
        cold_grp_idx[base_c1] = g1;
    }
}

// =================================================================================================
// Stage 1A: 0-ULP Exact Split-GU Gate/Up + SwiGLU + Q8_1 for ipb=8 formats
//           {Q2_K=10, Q3_K=11, IQ3_XXS=18, IQ3_S=21, IQ4_XS=23}.
//   - Flat 1D persistent grid (half=0 Gate 32 rows, half=1 Up 32 rows; adjacent pairing).
//   - Split-b (warps 0,2 own b=0..3; warps 1,3 own b=4..7), 16-slot bank-free s_park -> peak 32 live floats!
//   - <= 23.9 KiB static SMEM & 128 regs/thread -> 4 CTAs/SM & 0 B STACK/LOCAL spills across ALL 5 ipb=8 formats!
// =================================================================================================
template <int TG, bool FAST_NB8>
__global__ void __launch_bounds__(128, 4)
short_mma_gu_kernel(const unsigned long long* __restrict__ grp_ptr,
                    const int32_t* __restrict__ ent_tok,
                    const int32_t* __restrict__ total_ntiles,
                    const uint32_t* __restrict__ tile_desc,
                    const ShortMmaQ81Block* __restrict__ X,
                    size_t gu_row_bytes, size_t up_off, size_t blob_bytes,
                    int n_embd, int n_ff,
                    float* __restrict__ part_g,
                    float* __restrict__ part_u,
                    uint32_t* __restrict__ arrive_cnt,
                    ShortMmaQ81Block* __restrict__ hq) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    static_assert(TG != kShortMmaQ4K, "Q4_K uses short_mma_gu_q4k_kernel");
    constexpr int SB_B = sb_bytes_of<TG>();
    constexpr int SB_S = sb_stride_of<TG>();
    constexpr int kSegs = sb_copy_segs_of<TG>();
    constexpr bool kUnaligned = sb_unaligned_of<TG>();
    constexpr int kGridElems = grid_elems_of<TG>();

    __shared__ union {
        alignas(16) uint8_t sw[2][32 * SB_S];
        alignas(16) float red[2][32][4][4];
    } u;
    __shared__ union {
        alignas(16) uint32_t xw[2][kShortMmaBN * kShortMmaXStrideW];
        alignas(16) float my_epi[kShortMmaBN][36];
    } u_x;
    __shared__ alignas(16) float s_park[16][128];
    __shared__ alignas(16) uint32_t s_grid[kGridElems];
    __shared__ int32_t s_tok[kShortMmaBN];
    __shared__ ShortMmaTileHdr s_hdr;
    __shared__ uint32_t s_prev;

    const int ntot = total_ntiles[0];
    if (ntot <= 0) return;

    const int m_tiles = n_ff >> 5;
    const int work_per_tile = m_tiles << 1;
    const int total_work = ntot * work_per_tile;
    if (static_cast<int>(blockIdx.x) >= total_work) return;

    const int tid = static_cast<int>(threadIdx.x);
    if constexpr (TG == kShortMmaIQ3S) {
#pragma unroll
        for (int i = tid; i < 512; i += 128) s_grid[i] = iq3s_grid[i];
        __syncthreads();
    } else if constexpr (TG == kShortMmaIQ3XXS) {
#pragma unroll
        for (int i = tid; i < 256; i += 128) s_grid[i] = iq3xxs_grid[i];
        __syncthreads();
    }

    // Pin warp id in a Uniform Register (UR) via warp-0 broadcast.
    const int warp = __shfl_sync(0xFFFFFFFFu, tid >> 5, 0);
    const int lane = tid & 31;
    const int hw = (warp << 1) | (lane >> 4);   // 0..7
    const int lane16 = lane & 15;               // 0..15
    const int g = lane >> 2;                    // 0..7
    const int tig = lane & 3;                   // 0..3
    const int warp_row = warp >> 1;             // 0: rows 0..15, 1: rows 16..31
    const int b_base = (warp & 1) << 2;         // 0 or 4
    const int my_r0 = warp_row * 16 + g;
    const int my_r1 = my_r0 + 8;

    const int nb256 = n_embd >> 8;
    (void) nb256;
    const int nb_x = n_embd >> 5;
    constexpr size_t kEdgePad = static_cast<size_t>(kSegs * 16 - SB_B + 16);

    for (int work = static_cast<int>(blockIdx.x); work < total_work; work += static_cast<int>(gridDim.x)) {
        const int ntile = work / work_per_tile;
        const int rem = work - ntile * work_per_tile;
        const int half = rem & 1;       // 0 = Gate, 1 = Up (adjacent pairing keeps L2 hot!)
        const int m_tile = rem >> 1;
        const int m0 = m_tile * 32;

        const uint32_t desc = tile_desc[ntile];
        const int r_cnt = static_cast<int>(desc & 0x1Fu);
        const int r_start = static_cast<int>((desc >> 5) & 0xFFFu);
        const int grp = static_cast<int>((desc >> 17) & 0xFFFu);

        if (tid < kShortMmaBN) {
            s_tok[tid] = (tid < r_cnt) ? __ldg(ent_tok + r_start + tid) : -1;
        }
        if (tid == 0) {
            const uint8_t* const blob = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(grp_ptr[grp]));
            const uintptr_t blo = reinterpret_cast<uintptr_t>(blob);
            const uintptr_t bhi = blo + blob_bytes;
            const uint8_t* const wb = blob + (half == 0 ? size_t(0) : up_off) + static_cast<size_t>(m0) * gu_row_bytes;
            const int has_edge = (kUnaligned &&
                ((reinterpret_cast<uintptr_t>(wb) < blo + 16u) ||
                 (reinterpret_cast<uintptr_t>(wb) + static_cast<size_t>(32) * gu_row_bytes + kEdgePad > bhi))) ? 1 : 0;
            s_hdr.w_base = wb;
            s_hdr.blob_lo = blo;
            s_hdr.blob_hi = bhi;
            s_hdr.r_cnt = r_cnt;
            s_hdr.r_start = r_start;
            s_hdr.has_edge = has_edge;
        }
        __syncthreads();

        const int off0_base = kUnaligned
            ? static_cast<int>(reinterpret_cast<uintptr_t>(s_hdr.w_base + static_cast<size_t>(my_r0) * gu_row_bytes) & 15u) : 0;
        const int off1_base = kUnaligned
            ? static_cast<int>(reinterpret_cast<uintptr_t>(s_hdr.w_base + static_cast<size_t>(my_r1) * gu_row_bytes) & 15u) : 0;

        float p_even[4][4];
        float acc_pair[4][4];

        if constexpr (FAST_NB8) {
            // Fast 0-ULP path for Qwen4 n_embd=2048 (nb256=8): exact bitrev3 kb={0,4,2,6,1,5,3,7}
            // with 2-stage wait_group 1 overlapped cp.async.cg (weights) + cp.async.ca (X).
            cpasync_w_slab<TG, 32>(u.sw[0], s_hdr.w_base, gu_row_bytes, 0, hw, lane16, s_hdr.blob_lo, s_hdr.blob_hi);
            cpasync_x_slab(u_x.xw[0], X, s_tok, s_hdr.r_cnt, s_hdr.r_start, true, nb_x, 0, hw, lane16);
            asm volatile("cp.async.commit_group;" ::: "memory");

            cpasync_w_slab<TG, 32>(u.sw[1], s_hdr.w_base, gu_row_bytes, 4, hw, lane16, s_hdr.blob_lo, s_hdr.blob_hi);
            cpasync_x_slab(u_x.xw[1], X, s_tok, s_hdr.r_cnt, s_hdr.r_start, true, nb_x, 4, hw, lane16);
            asm volatile("cp.async.commit_group;" ::: "memory");

            auto run_step = [&](int step, auto accum_tag, float (&acc_dst)[4][4]) {
                constexpr bool kAccum = decltype(accum_tag)::value;
                const int cur = step & 1;
                const int kb = bitrev3(step);
                if (step < 7) {
                    asm volatile("cp.async.wait_group 1;" ::: "memory");
                } else {
                    asm volatile("cp.async.wait_group 0;" ::: "memory");
                }
                if constexpr (kUnaligned) {
                    if (__builtin_expect(s_hdr.has_edge != 0 && (kb == 0 || kb == 7), 0)) {
                        edge_fixup_w_slab<TG, 32>(u.sw[cur], s_hdr.w_base, gu_row_bytes, kb, hw, lane16,
                                                  s_hdr.blob_lo, s_hdr.blob_hi);
                    }
                }
                __syncthreads();

                const int o0 = kUnaligned ? ((off0_base + kb * (SB_B & 15)) & 15) : 0;
                const int o1 = kUnaligned ? ((off1_base + kb * (SB_B & 15)) & 15) : 0;
                const uint8_t* const blk0 = u.sw[cur] + static_cast<size_t>(my_r0) * SB_S + o0;
                const uint8_t* const blk1 = u.sw[cur] + static_cast<size_t>(my_r1) * SB_S + o1;
                eval_sb_exact_4b<TG, kAccum, false>(blk0, blk1, u_x.xw[cur], s_grid, b_base, g, tig, acc_dst);

                if (step < 6) {
                    __syncthreads();
                    const int next_kb = bitrev3(step + 2);
                    cpasync_w_slab<TG, 32>(u.sw[cur], s_hdr.w_base, gu_row_bytes, next_kb, hw, lane16,
                                           s_hdr.blob_lo, s_hdr.blob_hi);
                    cpasync_x_slab(u_x.xw[cur], X, s_tok, s_hdr.r_cnt, s_hdr.r_start, true, nb_x, next_kb, hw, lane16);
                    asm volatile("cp.async.commit_group;" ::: "memory");
                }
            };

#pragma unroll 1
            for (int half_idx = 0; half_idx < 2; ++half_idx) {
#pragma unroll 1
                for (int pair_idx = 0; pair_idx < 2; ++pair_idx) {
                    const int step_base = (half_idx << 2) | (pair_idx << 1);
                    run_step(step_base, std::false_type{}, acc_pair);
                    run_step(step_base + 1, std::true_type{}, acc_pair);
                    if (pair_idx == 0) {
                        if (half_idx == 0) {
#pragma unroll
                            for (int bi = 0; bi < 4; ++bi)
#pragma unroll
                                for (int k = 0; k < 4; ++k) s_park[bi * 4 + k][tid] = acc_pair[bi][k];
                        } else {
#pragma unroll
                            for (int bi = 0; bi < 4; ++bi)
#pragma unroll
                                for (int k = 0; k < 4; ++k) p_even[bi][k] = acc_pair[bi][k];
                        }
                    } else if (half_idx == 0) {
#pragma unroll
                        for (int bi = 0; bi < 4; ++bi)
#pragma unroll
                            for (int k = 0; k < 4; ++k) {
                                s_park[bi * 4 + k][tid] = __fadd_rn(s_park[bi * 4 + k][tid], acc_pair[bi][k]);
                            }
                    } else {
#pragma unroll
                        for (int bi = 0; bi < 4; ++bi)
#pragma unroll
                            for (int k = 0; k < 4; ++k) {
                                acc_pair[bi][k] = __fadd_rn(s_park[bi * 4 + k][tid],
                                                            __fadd_rn(p_even[bi][k], acc_pair[bi][k]));
                            }
                    }
                }
            }
        } else {
            // General 0-ULP path for any nb256 != 8 (e.g. N=512 -> nb256=2, N=1024 -> nb256=4, N=4096 -> nb256=16).
#pragma unroll 1
            for (int half_idx = 0; half_idx < 2; ++half_idx) {
#pragma unroll 1
                for (int pair_idx = 0; pair_idx < 2; ++pair_idx) {
                    const int r_mod = (pair_idx << 1) | half_idx;  // {0, 2, 1, 3}
                    if (r_mod >= nb256) {
#pragma unroll
                        for (int bi = 0; bi < 4; ++bi)
#pragma unroll
                            for (int k = 0; k < 4; ++k) acc_pair[bi][k] = 0.0f;
                    } else {
                        for (int kb = r_mod; kb < nb256; kb += 4) {
                            cpasync_w_slab<TG, 32>(u.sw[0], s_hdr.w_base, gu_row_bytes, kb, hw, lane16,
                                                   s_hdr.blob_lo, s_hdr.blob_hi);
                            cpasync_x_slab(u_x.xw[0], X, s_tok, s_hdr.r_cnt, s_hdr.r_start, true, nb_x, kb, hw, lane16);
                            asm volatile("cp.async.commit_group;" ::: "memory");
                            asm volatile("cp.async.wait_group 0;" ::: "memory");
                            if constexpr (kUnaligned) {
                                if (__builtin_expect(s_hdr.has_edge != 0 && (kb == 0 || kb == nb256 - 1), 0)) {
                                    edge_fixup_w_slab<TG, 32>(u.sw[0], s_hdr.w_base, gu_row_bytes, kb, hw, lane16,
                                                              s_hdr.blob_lo, s_hdr.blob_hi);
                                }
                            }
                            __syncthreads();
                            const int o0 = kUnaligned ? ((off0_base + kb * (SB_B & 15)) & 15) : 0;
                            const int o1 = kUnaligned ? ((off1_base + kb * (SB_B & 15)) & 15) : 0;
                            const uint8_t* const blk0 = u.sw[0] + static_cast<size_t>(my_r0) * SB_S + o0;
                            const uint8_t* const blk1 = u.sw[0] + static_cast<size_t>(my_r1) * SB_S + o1;
                            if (kb == r_mod) {
                                eval_sb_exact_4b<TG, false, false>(blk0, blk1, u_x.xw[0], s_grid, b_base, g, tig, acc_pair);
                            } else {
                                eval_sb_exact_4b<TG, true, false>(blk0, blk1, u_x.xw[0], s_grid, b_base, g, tig, acc_pair);
                            }
                            __syncthreads();
                        }
                    }
                    if (pair_idx == 0) {
                        if (half_idx == 0) {
#pragma unroll
                            for (int bi = 0; bi < 4; ++bi)
#pragma unroll
                                for (int k = 0; k < 4; ++k) s_park[bi * 4 + k][tid] = acc_pair[bi][k];
                        } else {
#pragma unroll
                            for (int bi = 0; bi < 4; ++bi)
#pragma unroll
                                for (int k = 0; k < 4; ++k) p_even[bi][k] = acc_pair[bi][k];
                        }
                    } else if (half_idx == 0) {
#pragma unroll
                        for (int bi = 0; bi < 4; ++bi)
#pragma unroll
                            for (int k = 0; k < 4; ++k) {
                                s_park[bi * 4 + k][tid] = __fadd_rn(s_park[bi * 4 + k][tid], acc_pair[bi][k]);
                            }
                    } else {
#pragma unroll
                        for (int bi = 0; bi < 4; ++bi)
#pragma unroll
                            for (int k = 0; k < 4; ++k) {
                                acc_pair[bi][k] = __fadd_rn(s_park[bi * 4 + k][tid],
                                                            __fadd_rn(p_even[bi][k], acc_pair[bi][k]));
                            }
                    }
                }
            }
        }

        // Exact cross-warp xor 4, 2, 1 reduction over b = 0..7 (u.red disjoint from u_x.my_epi).
        __syncthreads();
        if ((warp & 1) != 0) {
#pragma unroll
            for (int bi = 0; bi < 4; ++bi)
#pragma unroll
                for (int k = 0; k < 4; ++k) u.red[warp_row][lane][bi][k] = acc_pair[bi][k];
        }
        __syncthreads();

        const int cur_rcnt = s_hdr.r_cnt;
        const int cur_rstart = s_hdr.r_start;
        if ((warp & 1) == 0) {
            float res[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float c0 = __fadd_rn(acc_pair[0][k], u.red[warp_row][lane][0][k]);
                const float c1 = __fadd_rn(acc_pair[1][k], u.red[warp_row][lane][1][k]);
                const float c2 = __fadd_rn(acc_pair[2][k], u.red[warp_row][lane][2][k]);
                const float c3 = __fadd_rn(acc_pair[3][k], u.red[warp_row][lane][3][k]);
                res[k] = __fadd_rn(__fadd_rn(c0, c2), __fadd_rn(c1, c3));
            }
            const int t0 = 2 * tig, t1 = t0 + 1;
            if (t0 < cur_rcnt) { u_x.my_epi[t0][my_r0] = res[0]; u_x.my_epi[t0][my_r1] = res[2]; }
            if (t1 < cur_rcnt) { u_x.my_epi[t1][my_r0] = res[1]; u_x.my_epi[t1][my_r1] = res[3]; }
        }
        __syncthreads();

        // PTX-strict lock-free Split-GU handoff:
        // ALL 4 warps store to L2 (st.global.cg.f32) and execute GPU-scope fence.acq_rel.gpu BEFORE __syncthreads(),
        // ensuring warps 1..3's rows (t=1..7) are globally visible before tid==0 fires atom.acq_rel.gpu!
        float* const my_part = (half == 0) ? part_g : part_u;
        const float* const other_part = (half == 0) ? part_u : part_g;
        for (int t = warp; t < cur_rcnt; t += 4) {
            short_mma_st_cg_f32(
                my_part + static_cast<size_t>(cur_rstart + t) * static_cast<size_t>(n_ff) +
                static_cast<size_t>(m0) + static_cast<size_t>(lane),
                u_x.my_epi[t][lane]);
        }
        short_mma_fence_acq_rel_gpu();
        __syncthreads();
        const int pair_id = ntile * m_tiles + m_tile;
        if (tid == 0) {
            s_prev = short_mma_atomic_add_acq_rel_gpu(arrive_cnt + pair_id, 1u);
        }
        __syncthreads();

        if (s_prev == 1u) {
            for (int t = warp; t < cur_rcnt; t += 4) {
                const float my_v = u_x.my_epi[t][lane];
                const float ot_v = short_mma_ld_acquire_gpu_f32(
                    other_part + static_cast<size_t>(cur_rstart + t) * static_cast<size_t>(n_ff) +
                    static_cast<size_t>(m0) + static_cast<size_t>(lane));
                const float gg = (half == 0) ? my_v : ot_v;
                const float uu = (half == 0) ? ot_v : my_v;
                const float hv = __fmul_rn(gg / (1.0f + __expf(-gg)), uu);
                const long long q_idx = (static_cast<long long>(cur_rstart + t) * static_cast<long long>(m_tiles) +
                                         static_cast<long long>(m_tile)) * 32LL + static_cast<long long>(lane);
                short_mma_store_q8_1(hv, hq, q_idx);
            }
            if (tid == 0) {
                arrive_cnt[pair_id] = 0u;
            }
        }
        __syncthreads();
    }
#else
    (void) grp_ptr; (void) ent_tok; (void) total_ntiles; (void) tile_desc; (void) X;
    (void) gu_row_bytes; (void) up_off; (void) blob_bytes; (void) n_embd; (void) n_ff;
    (void) part_g; (void) part_u; (void) arrive_cnt; (void) hq;
#endif
}

// =================================================================================================
// Stage 1B: 0-ULP Exact Split-GU Gate/Up + SwiGLU + Q8_1 for Q4_K (type 12, ipb=16).
//   - 2 passes of 16 rows, 4 warps split q4 = bitrev2(warp), sequential kb=0..nb256-1, 10.5 KiB SMEM -> 4 CTAs/SM (0 spills)!
// =================================================================================================
__global__ void __launch_bounds__(128, 4)
short_mma_gu_q4k_kernel(const unsigned long long* __restrict__ grp_ptr,
                        const int32_t* __restrict__ ent_tok,
                        const int32_t* __restrict__ total_ntiles,
                        const uint32_t* __restrict__ tile_desc,
                        const ShortMmaQ81Block* __restrict__ X,
                        size_t gu_row_bytes, size_t up_off, size_t blob_bytes,
                        int n_embd, int n_ff,
                        float* __restrict__ part_g,
                        float* __restrict__ part_u,
                        uint32_t* __restrict__ arrive_cnt,
                        ShortMmaQ81Block* __restrict__ hq) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    (void) blob_bytes;
    constexpr int SB_S = 144;

    __shared__ union {
        alignas(16) uint8_t sw[2][16 * SB_S];
        alignas(16) float red[4][kShortMmaBN][16];
    } u;
    __shared__ alignas(16) uint32_t s_xw[2][kShortMmaBN * kShortMmaXStrideW];
    __shared__ alignas(16) float s_my[kShortMmaBN][36];
    __shared__ int32_t s_tok[kShortMmaBN];
    __shared__ ShortMmaTileHdr s_hdr;
    __shared__ uint32_t s_prev;

    const int ntot = total_ntiles[0];
    if (ntot <= 0) return;

    const int m_tiles = n_ff >> 5;
    const int work_per_tile = m_tiles << 1;
    const int total_work = ntot * work_per_tile;
    if (static_cast<int>(blockIdx.x) >= total_work) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = __shfl_sync(0xFFFFFFFFu, tid >> 5, 0);
    const int lane = tid & 31;
    const int hw = (warp << 1) | (lane >> 4);
    const int lane16 = lane & 15;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int my_q4 = ((warp & 1) << 1) | (warp >> 1);  // {0->0, 1->2, 2->1, 3->3}

    const int nb256 = n_embd >> 8;
    (void) nb256;
    const int nb_x = n_embd >> 5;

    for (int work = static_cast<int>(blockIdx.x); work < total_work; work += static_cast<int>(gridDim.x)) {
        const int ntile = work / work_per_tile;
        const int rem = work - ntile * work_per_tile;
        const int half = rem & 1;
        const int m_tile = rem >> 1;
        const int m0 = m_tile * 32;

        const uint32_t desc = tile_desc[ntile];
        const int r_cnt = static_cast<int>(desc & 0x1Fu);
        const int r_start = static_cast<int>((desc >> 5) & 0xFFFu);
        const int grp = static_cast<int>((desc >> 17) & 0xFFFu);

        if (tid < kShortMmaBN) {
            s_tok[tid] = (tid < r_cnt) ? __ldg(ent_tok + r_start + tid) : -1;
        }
        if (tid == 0) {
            const uint8_t* const blob = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(grp_ptr[grp]));
            s_hdr.w_base = blob + (half == 0 ? size_t(0) : up_off) + static_cast<size_t>(m0) * gu_row_bytes;
            s_hdr.blob_lo = reinterpret_cast<uintptr_t>(blob);
            s_hdr.blob_hi = s_hdr.blob_lo + blob_bytes;
            s_hdr.r_cnt = r_cnt;
            s_hdr.r_start = r_start;
            s_hdr.has_edge = 0;
        }
        __syncthreads();

        const int cur_rcnt = s_hdr.r_cnt;
        const int cur_rstart = s_hdr.r_start;

        for (int pass = 0; pass < 2; ++pass) {
            const int r_sub = pass * 16;
            const uint8_t* const w_pass = s_hdr.w_base + static_cast<size_t>(r_sub) * gu_row_bytes;

            cpasync_w_slab<kShortMmaQ4K, 16>(u.sw[0], w_pass, gu_row_bytes, 0, hw, lane16,
                                             s_hdr.blob_lo, s_hdr.blob_hi);
            cpasync_x_slab(s_xw[0], X, s_tok, cur_rcnt, cur_rstart, true, nb_x, 0, hw, lane16);
            asm volatile("cp.async.commit_group;" ::: "memory");
            if (nb256 > 1) {
                cpasync_w_slab<kShortMmaQ4K, 16>(u.sw[1], w_pass, gu_row_bytes, 1, hw, lane16,
                                                 s_hdr.blob_lo, s_hdr.blob_hi);
                cpasync_x_slab(s_xw[1], X, s_tok, cur_rcnt, cur_rstart, true, nb_x, 1, hw, lane16);
                asm volatile("cp.async.commit_group;" ::: "memory");
            }

            float ev[4][4];
            float od[4][4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
#pragma unroll
                for (int k = 0; k < 4; ++k) { ev[j][k] = 0.0f; od[j][k] = 0.0f; }
            }

            for (int kb = 0; kb < nb256; ++kb) {
                const int cur = kb & 1;
                if (kb + 1 < nb256) {
                    asm volatile("cp.async.wait_group 1;" ::: "memory");
                } else {
                    asm volatile("cp.async.wait_group 0;" ::: "memory");
                }
                __syncthreads();

                const uint8_t* const blk0 = u.sw[cur] + static_cast<size_t>(g) * SB_S;
                const uint8_t* const blk1 = u.sw[cur] + static_cast<size_t>(g + 8) * SB_S;
                if (cur == 0) {
#pragma unroll 1
                    for (int j = 0; j < 4; ++j) {
                        float r0, r1, r2, r3;
                        eval_sb_exact_q4k_j(blk0, blk1, j, my_q4, s_xw[0], g, tig, r0, r1, r2, r3);
                        store_4x4_slot<true, false, false>(ev, j, r0, r1, r2, r3);
                    }
                } else {
#pragma unroll 1
                    for (int j = 0; j < 4; ++j) {
                        float r0, r1, r2, r3;
                        eval_sb_exact_q4k_j(blk0, blk1, j, my_q4, s_xw[1], g, tig, r0, r1, r2, r3);
                        store_4x4_slot<true, false, false>(od, j, r0, r1, r2, r3);
                    }
                }

                if (kb + 2 < nb256) {
                    __syncthreads();
                    cpasync_w_slab<kShortMmaQ4K, 16>(u.sw[cur], w_pass, gu_row_bytes, kb + 2, hw, lane16,
                                                     s_hdr.blob_lo, s_hdr.blob_hi);
                    cpasync_x_slab(s_xw[cur], X, s_tok, cur_rcnt, cur_rstart, true, nb_x, kb + 2, hw, lane16);
                    asm volatile("cp.async.commit_group;" ::: "memory");
                }
            }
            __syncthreads();  // Separate u.sw reads from u.red writes.

            float w_res[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float v0 = __fadd_rn(ev[0][k], od[0][k]);
                const float v1 = __fadd_rn(ev[1][k], od[1][k]);
                const float v2 = __fadd_rn(ev[2][k], od[2][k]);
                const float v3 = __fadd_rn(ev[3][k], od[3][k]);
                w_res[k] = __fadd_rn(__fadd_rn(v0, v2), __fadd_rn(v1, v3));
            }
            const int t0 = 2 * tig, t1 = t0 + 1;
            if (t0 < cur_rcnt) { u.red[warp][t0][g] = w_res[0]; u.red[warp][t0][g + 8] = w_res[2]; }
            if (t1 < cur_rcnt) { u.red[warp][t1][g] = w_res[1]; u.red[warp][t1][g + 8] = w_res[3]; }
            __syncthreads();

            const int tot_el = cur_rcnt * 16;
            if (tid < tot_el) {
                const int tk = tid >> 4;
                const int lr = tid & 15;
                const float p01 = __fadd_rn(u.red[0][tk][lr], u.red[1][tk][lr]);
                const float p23 = __fadd_rn(u.red[2][tk][lr], u.red[3][tk][lr]);
                s_my[tk][r_sub + lr] = __fadd_rn(p01, p23);
            }
            __syncthreads();
        }

        float* const my_part = (half == 0) ? part_g : part_u;
        const float* const other_part = (half == 0) ? part_u : part_g;
        for (int t = warp; t < cur_rcnt; t += 4) {
            short_mma_st_cg_f32(
                my_part + static_cast<size_t>(cur_rstart + t) * static_cast<size_t>(n_ff) +
                static_cast<size_t>(m0) + static_cast<size_t>(lane),
                s_my[t][lane]);
        }
        short_mma_fence_acq_rel_gpu();
        __syncthreads();
        const int pair_id = ntile * m_tiles + m_tile;
        if (tid == 0) {
            s_prev = short_mma_atomic_add_acq_rel_gpu(arrive_cnt + pair_id, 1u);
        }
        __syncthreads();

        if (s_prev == 1u) {
            for (int t = warp; t < cur_rcnt; t += 4) {
                const float my_v = s_my[t][lane];
                const float ot_v = short_mma_ld_acquire_gpu_f32(
                    other_part + static_cast<size_t>(cur_rstart + t) * static_cast<size_t>(n_ff) +
                    static_cast<size_t>(m0) + static_cast<size_t>(lane));
                const float gg = (half == 0) ? my_v : ot_v;
                const float uu = (half == 0) ? ot_v : my_v;
                const float hv = __fmul_rn(gg / (1.0f + __expf(-gg)), uu);
                const long long q_idx = (static_cast<long long>(cur_rstart + t) * static_cast<long long>(m_tiles) +
                                         static_cast<long long>(m_tile)) * 32LL + static_cast<long long>(lane);
                short_mma_store_q8_1(hv, hq, q_idx);
            }
            if (tid == 0) {
                arrive_cnt[pair_id] = 0u;
            }
        }
        __syncthreads();
    }
#else
    (void) grp_ptr; (void) ent_tok; (void) total_ntiles; (void) tile_desc; (void) X;
    (void) gu_row_bytes; (void) up_off; (void) blob_bytes; (void) n_embd; (void) n_ff;
    (void) part_g; (void) part_u; (void) arrive_cnt; (void) hq;
#endif
}

// =================================================================================================
// Stage 2A: 0-ULP Lock-Free Short-Batch Down Projection for ipb=8 formats
//           {Q2_K=10, Q3_K=11, IQ3_XXS=18, IQ3_S=21, IQ4_XS=23}.
//   - Flat 1D persistent grid, 32 output rows/CTA (64 m_tiles @ n_embd=2048 -> zero tail underfill).
//   - Single-shot simultaneous kb=0 + kb=1 cp.async.cg (weights) + cp.async.ca (hq) at n_ff=512 (nb256=2).
//   - 16-slot bank-free s_park holds b=0..3 so ONLY 16 accumulator floats stay live in GPRs!
//   - <= 23.9 KiB static SMEM & 128 regs/thread -> 4 CTAs/SM & 0 B STACK/LOCAL spills across ALL 5 formats!
// =================================================================================================
template <int TD, bool FAST_NB2>
__global__ void __launch_bounds__(128, 4)
short_mma_down_kernel(const unsigned long long* __restrict__ grp_ptr,
                      const int32_t* __restrict__ ent_dst,
                      const int32_t* __restrict__ total_ntiles,
                      const uint32_t* __restrict__ tile_desc,
                      const ShortMmaQ81Block* __restrict__ hq,
                      size_t d_row_bytes, size_t down_off, size_t blob_bytes,
                      int n_embd, int n_ff,
                      float* __restrict__ out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    static_assert(TD != kShortMmaQ4K, "Q4_K uses short_mma_down_q4k_kernel");
    constexpr int SB_B = sb_bytes_of<TD>();
    constexpr int SB_S = sb_stride_of<TD>();
    constexpr int kSegs = sb_copy_segs_of<TD>();
    constexpr bool kUnaligned = sb_unaligned_of<TD>();
    constexpr int kGridElems = grid_elems_of<TD>();

    __shared__ union {
        alignas(16) uint8_t sw[2][32 * SB_S];
        alignas(16) float red[2][32][8][4];
    } u;
    __shared__ union {
        alignas(16) uint32_t xw[2][kShortMmaBN * kShortMmaXStrideW];
        alignas(16) float sout[kShortMmaBN][36];
    } u_x;
    __shared__ alignas(16) float s_park[16][128];
    __shared__ alignas(16) uint32_t s_grid[kGridElems];
    __shared__ int32_t s_dst[kShortMmaBN];
    __shared__ ShortMmaTileHdr s_hdr;

    const int ntot = total_ntiles[0];
    if (ntot <= 0) return;

    const int m_tiles = n_embd >> 5;  // 32 output rows/CTA
    const int total_work = ntot * m_tiles;
    if (static_cast<int>(blockIdx.x) >= total_work) return;

    const int tid = static_cast<int>(threadIdx.x);
    if constexpr (TD == kShortMmaIQ3S) {
#pragma unroll
        for (int i = tid; i < 512; i += 128) s_grid[i] = iq3s_grid[i];
        __syncthreads();
    } else if constexpr (TD == kShortMmaIQ3XXS) {
#pragma unroll
        for (int i = tid; i < 256; i += 128) s_grid[i] = iq3xxs_grid[i];
        __syncthreads();
    }

    const int warp = __shfl_sync(0xFFFFFFFFu, tid >> 5, 0);
    const int lane = tid & 31;
    const int hw = (warp << 1) | (lane >> 4);
    const int lane16 = lane & 15;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int warp_row = warp >> 1;   // 0: rows 0..15, 1: rows 16..31
    const int warp_kb = warp & 1;     // 0: kb=0 (even), 1: kb=1 (odd)
    const int my_r0 = warp_row * 16 + g;
    const int my_r1 = my_r0 + 8;

    const int nb256 = n_ff >> 8;
    (void) nb256;
    const int nb_h = n_ff >> 5;
    constexpr size_t kEdgePad = static_cast<size_t>(kSegs * 16 - SB_B + 16);

    for (int work = static_cast<int>(blockIdx.x); work < total_work; work += static_cast<int>(gridDim.x)) {
        const int ntile = work / m_tiles;
        const int m_tile = work - ntile * m_tiles;
        const int m0 = m_tile * 32;

        const uint32_t desc = tile_desc[ntile];
        const int r_cnt = static_cast<int>(desc & 0x1Fu);
        const int r_start = static_cast<int>((desc >> 5) & 0xFFFu);
        const int grp = static_cast<int>((desc >> 17) & 0xFFFu);

        if (tid < kShortMmaBN) {
            s_dst[tid] = (tid < r_cnt) ? __ldg(ent_dst + r_start + tid) : -1;
        }
        if (tid == 0) {
            const uint8_t* const blob = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(grp_ptr[grp]));
            const uintptr_t blo = reinterpret_cast<uintptr_t>(blob);
            const uintptr_t bhi = blo + blob_bytes;
            const uint8_t* const wb = blob + down_off + static_cast<size_t>(m0) * d_row_bytes;
            const int has_edge = (kUnaligned &&
                ((reinterpret_cast<uintptr_t>(wb) < blo + 16u) ||
                 (reinterpret_cast<uintptr_t>(wb) + static_cast<size_t>(32) * d_row_bytes + kEdgePad > bhi))) ? 1 : 0;
            s_hdr.w_base = wb;
            s_hdr.blob_lo = blo;
            s_hdr.blob_hi = bhi;
            s_hdr.r_cnt = r_cnt;
            s_hdr.r_start = r_start;
            s_hdr.has_edge = has_edge;
        }
        __syncthreads();

        const int off0_base = kUnaligned
            ? static_cast<int>(reinterpret_cast<uintptr_t>(s_hdr.w_base + static_cast<size_t>(my_r0) * d_row_bytes) & 15u) : 0;
        const int off1_base = kUnaligned
            ? static_cast<int>(reinterpret_cast<uintptr_t>(s_hdr.w_base + static_cast<size_t>(my_r1) * d_row_bytes) & 15u) : 0;

        float acc[4][4];

        if constexpr (FAST_NB2) {
            // Single-shot simultaneous kb=0 + kb=1 DRAM fetch (100% of n_ff=512 weights & hq in flight together!).
            cpasync_w_slab<TD, 32>(u.sw[0], s_hdr.w_base, d_row_bytes, 0, hw, lane16, s_hdr.blob_lo, s_hdr.blob_hi);
            cpasync_w_slab<TD, 32>(u.sw[1], s_hdr.w_base, d_row_bytes, 1, hw, lane16, s_hdr.blob_lo, s_hdr.blob_hi);
            cpasync_x_slab(u_x.xw[0], hq, nullptr, s_hdr.r_cnt, s_hdr.r_start, false, nb_h, 0, hw, lane16);
            cpasync_x_slab(u_x.xw[1], hq, nullptr, s_hdr.r_cnt, s_hdr.r_start, false, nb_h, 1, hw, lane16);
            asm volatile("cp.async.commit_group;" ::: "memory");
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            if constexpr (kUnaligned) {
                if (__builtin_expect(s_hdr.has_edge != 0, 0)) {
                    edge_fixup_w_slab<TD, 32>(u.sw[0], s_hdr.w_base, d_row_bytes, 0, hw, lane16, s_hdr.blob_lo, s_hdr.blob_hi);
                    edge_fixup_w_slab<TD, 32>(u.sw[1], s_hdr.w_base, d_row_bytes, 1, hw, lane16, s_hdr.blob_lo, s_hdr.blob_hi);
                }
            }
            __syncthreads();

            const int o0 = kUnaligned ? ((off0_base + warp_kb * (SB_B & 15)) & 15) : 0;
            const int o1 = kUnaligned ? ((off1_base + warp_kb * (SB_B & 15)) & 15) : 0;
            const uint8_t* const blk0 = u.sw[warp_kb] + static_cast<size_t>(my_r0) * SB_S + o0;
            const uint8_t* const blk1 = u.sw[warp_kb] + static_cast<size_t>(my_r1) * SB_S + o1;
            eval_sb_exact_4b<TD, false, false>(blk0, blk1, u_x.xw[warp_kb], s_grid, 0, g, tig, acc);
#pragma unroll
            for (int bi = 0; bi < 4; ++bi)
#pragma unroll
                for (int k = 0; k < 4; ++k) s_park[bi * 4 + k][tid] = acc[bi][k];
            eval_sb_exact_4b<TD, false, false>(blk0, blk1, u_x.xw[warp_kb], s_grid, 4, g, tig, acc);
        } else {
            // General 0-ULP path for nb256 == 1 (F=256 tests) or nb256 > 2: two b-halves keep only 16 floats live!
#pragma unroll 1
            for (int half_b = 0; half_b < 2; ++half_b) {
                const int b_base = half_b << 2;
#pragma unroll
                for (int bi = 0; bi < 4; ++bi)
#pragma unroll
                    for (int k = 0; k < 4; ++k) acc[bi][k] = 0.0f;
                for (int kb_base = 0; kb_base < nb256; kb_base += 2) {
                    const bool has_odd = (kb_base + 1 < nb256);
                    cpasync_w_slab<TD, 32>(u.sw[0], s_hdr.w_base, d_row_bytes, kb_base, hw, lane16,
                                           s_hdr.blob_lo, s_hdr.blob_hi);
                    cpasync_x_slab(u_x.xw[0], hq, nullptr, s_hdr.r_cnt, s_hdr.r_start, false, nb_h, kb_base, hw, lane16);
                    if (has_odd) {
                        cpasync_w_slab<TD, 32>(u.sw[1], s_hdr.w_base, d_row_bytes, kb_base + 1, hw, lane16,
                                               s_hdr.blob_lo, s_hdr.blob_hi);
                        cpasync_x_slab(u_x.xw[1], hq, nullptr, s_hdr.r_cnt, s_hdr.r_start, false, nb_h, kb_base + 1, hw, lane16);
                    }
                    asm volatile("cp.async.commit_group;" ::: "memory");
                    asm volatile("cp.async.wait_group 0;" ::: "memory");
                    if constexpr (kUnaligned) {
                        if (__builtin_expect(s_hdr.has_edge != 0, 0)) {
                            edge_fixup_w_slab<TD, 32>(u.sw[0], s_hdr.w_base, d_row_bytes, kb_base, hw, lane16,
                                                      s_hdr.blob_lo, s_hdr.blob_hi);
                            if (has_odd) {
                                edge_fixup_w_slab<TD, 32>(u.sw[1], s_hdr.w_base, d_row_bytes, kb_base + 1, hw, lane16,
                                                          s_hdr.blob_lo, s_hdr.blob_hi);
                            }
                        }
                    }
                    __syncthreads();
                    const int kb = kb_base + warp_kb;
                    if (kb < nb256) {
                        const int o0 = kUnaligned ? ((off0_base + kb * (SB_B & 15)) & 15) : 0;
                        const int o1 = kUnaligned ? ((off1_base + kb * (SB_B & 15)) & 15) : 0;
                        const uint8_t* const blk0 = u.sw[warp_kb] + static_cast<size_t>(my_r0) * SB_S + o0;
                        const uint8_t* const blk1 = u.sw[warp_kb] + static_cast<size_t>(my_r1) * SB_S + o1;
                        if (kb_base == 0) {
                            eval_sb_exact_4b<TD, false, false>(blk0, blk1, u_x.xw[warp_kb], s_grid, b_base, g, tig, acc);
                        } else {
                            eval_sb_exact_4b<TD, true, true>(blk0, blk1, u_x.xw[warp_kb], s_grid, b_base, g, tig, acc);
                        }
                    }
                    __syncthreads();
                }
                if (half_b == 0) {
#pragma unroll
                    for (int bi = 0; bi < 4; ++bi)
#pragma unroll
                        for (int k = 0; k < 4; ++k) s_park[bi * 4 + k][tid] = acc[bi][k];
                }
            }
        }

        // Exact cross-warp xor 8 (kb=0 + kb=1) followed by xor 4, 2, 1 over b = 0..7!
        __syncthreads();
        if (warp_kb != 0) {
#pragma unroll
            for (int bi = 0; bi < 4; ++bi) {
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    u.red[warp_row][lane][bi][k] = s_park[bi * 4 + k][tid];
                    u.red[warp_row][lane][4 + bi][k] = acc[bi][k];
                }
            }
        }
        __syncthreads();

        const int cur_rcnt = s_hdr.r_cnt;
        if (warp_kb == 0) {
            float res[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float b0 = __fadd_rn(s_park[0 * 4 + k][tid], u.red[warp_row][lane][0][k]);
                const float b1 = __fadd_rn(s_park[1 * 4 + k][tid], u.red[warp_row][lane][1][k]);
                const float b2 = __fadd_rn(s_park[2 * 4 + k][tid], u.red[warp_row][lane][2][k]);
                const float b3 = __fadd_rn(s_park[3 * 4 + k][tid], u.red[warp_row][lane][3][k]);
                const float b4 = __fadd_rn(acc[0][k], u.red[warp_row][lane][4][k]);
                const float b5 = __fadd_rn(acc[1][k], u.red[warp_row][lane][5][k]);
                const float b6 = __fadd_rn(acc[2][k], u.red[warp_row][lane][6][k]);
                const float b7 = __fadd_rn(acc[3][k], u.red[warp_row][lane][7][k]);
                const float s04 = __fadd_rn(b0, b4);
                const float s15 = __fadd_rn(b1, b5);
                const float s26 = __fadd_rn(b2, b6);
                const float s37 = __fadd_rn(b3, b7);
                res[k] = __fadd_rn(__fadd_rn(s04, s26), __fadd_rn(s15, s37));
            }
            const int t0 = 2 * tig, t1 = t0 + 1;
            if (t0 < cur_rcnt) { u_x.sout[t0][my_r0] = res[0]; u_x.sout[t0][my_r1] = res[2]; }
            if (t1 < cur_rcnt) { u_x.sout[t1][my_r0] = res[1]; u_x.sout[t1][my_r1] = res[3]; }
        }
        __syncthreads();

        // 128-byte coalesced float4 global stores (32 floats = 8 float4/token -> <= 64 threads).
        const int total_f4 = cur_rcnt * 8;
        if (tid < total_f4) {
            const int r = tid >> 3;
            const int c = (tid & 7) << 2;
            const int dst_row = s_dst[r];
            if (dst_row >= 0) {
                *reinterpret_cast<float4*>(out + static_cast<size_t>(dst_row) * static_cast<size_t>(n_embd) + m0 + c) =
                    *reinterpret_cast<const float4*>(&u_x.sout[r][c]);
            }
        }
        __syncthreads();
    }
#else
    (void) grp_ptr; (void) ent_dst; (void) total_ntiles; (void) tile_desc; (void) hq;
    (void) d_row_bytes; (void) down_off; (void) blob_bytes; (void) n_embd; (void) n_ff; (void) out;
#endif
}

// =================================================================================================
// Stage 2B: 0-ULP Lock-Free Short-Batch Down Projection for Q4_K (type 12, ipb=16).
//   - Flat 1D persistent grid, 32 rows/CTA (2 passes of 16 rows, 4 warps split q4 = bitrev2(warp)).
//   - Single-shot simultaneous kb=0 + kb=1 weights & hq load (16.7 KiB SMEM, 128 regs -> 4 CTAs/SM, 0 spills!).
// =================================================================================================
template <bool FAST_NB2>
__global__ void __launch_bounds__(128, 4)
short_mma_down_q4k_kernel(const unsigned long long* __restrict__ grp_ptr,
                          const int32_t* __restrict__ ent_dst,
                          const int32_t* __restrict__ total_ntiles,
                          const uint32_t* __restrict__ tile_desc,
                          const ShortMmaQ81Block* __restrict__ hq,
                          size_t d_row_bytes, size_t down_off, size_t blob_bytes,
                          int n_embd, int n_ff,
                          float* __restrict__ out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    (void) blob_bytes;
    constexpr int SB_S = 144;

    __shared__ alignas(16) uint8_t s_w[2][32 * SB_S];
    __shared__ alignas(16) uint32_t s_xw[2][kShortMmaBN * kShortMmaXStrideW];
    __shared__ alignas(16) float s_red[4][kShortMmaBN][16];
    __shared__ alignas(16) float s_sout[kShortMmaBN][16];
    __shared__ int32_t s_dst[kShortMmaBN];
    __shared__ ShortMmaTileHdr s_hdr;

    const int ntot = total_ntiles[0];
    if (ntot <= 0) return;

    const int m_tiles = n_embd >> 5;
    const int total_work = ntot * m_tiles;
    if (static_cast<int>(blockIdx.x) >= total_work) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = __shfl_sync(0xFFFFFFFFu, tid >> 5, 0);
    const int lane = tid & 31;
    const int hw = (warp << 1) | (lane >> 4);
    const int lane16 = lane & 15;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int my_q4 = ((warp & 1) << 1) | (warp >> 1);

    const int nb256 = n_ff >> 8;
    (void) nb256;
    const int nb_h = n_ff >> 5;

    for (int work = static_cast<int>(blockIdx.x); work < total_work; work += static_cast<int>(gridDim.x)) {
        const int ntile = work / m_tiles;
        const int m_tile = work - ntile * m_tiles;
        const int m0 = m_tile * 32;

        const uint32_t desc = tile_desc[ntile];
        const int r_cnt = static_cast<int>(desc & 0x1Fu);
        const int r_start = static_cast<int>((desc >> 5) & 0xFFFu);
        const int grp = static_cast<int>((desc >> 17) & 0xFFFu);

        if (tid < kShortMmaBN) {
            s_dst[tid] = (tid < r_cnt) ? __ldg(ent_dst + r_start + tid) : -1;
        }
        if (tid == 0) {
            const uint8_t* const blob = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(grp_ptr[grp]));
            s_hdr.w_base = blob + down_off + static_cast<size_t>(m0) * d_row_bytes;
            s_hdr.blob_lo = reinterpret_cast<uintptr_t>(blob);
            s_hdr.blob_hi = s_hdr.blob_lo + blob_bytes;
            s_hdr.r_cnt = r_cnt;
            s_hdr.r_start = r_start;
            s_hdr.has_edge = 0;
        }
        __syncthreads();

        const int cur_rcnt = s_hdr.r_cnt;
        const int cur_rstart = s_hdr.r_start;

        if constexpr (FAST_NB2) {
            const bool has_odd = (nb256 > 1);
            cpasync_w_slab<kShortMmaQ4K, 32>(s_w[0], s_hdr.w_base, d_row_bytes, 0, hw, lane16,
                                             s_hdr.blob_lo, s_hdr.blob_hi);
            cpasync_x_slab(s_xw[0], hq, nullptr, cur_rcnt, cur_rstart, false, nb_h, 0, hw, lane16);
            if (has_odd) {
                cpasync_w_slab<kShortMmaQ4K, 32>(s_w[1], s_hdr.w_base, d_row_bytes, 1, hw, lane16,
                                                 s_hdr.blob_lo, s_hdr.blob_hi);
                cpasync_x_slab(s_xw[1], hq, nullptr, cur_rcnt, cur_rstart, false, nb_h, 1, hw, lane16);
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();

            for (int pass = 0; pass < 2; ++pass) {
                const int r_sub = pass * 16;
                const uint8_t* const p0_0 = s_w[0] + static_cast<size_t>(r_sub + g) * SB_S;
                const uint8_t* const p1_0 = s_w[0] + static_cast<size_t>(r_sub + g + 8) * SB_S;
                const uint8_t* const p0_1 = s_w[1] + static_cast<size_t>(r_sub + g) * SB_S;
                const uint8_t* const p1_1 = s_w[1] + static_cast<size_t>(r_sub + g + 8) * SB_S;

                float vj[4][4];
#pragma unroll 1
                for (int j = 0; j < 4; ++j) {
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
                    eval_sb_exact_q4k_j(p0_0, p1_0, j, my_q4, s_xw[0], g, tig, a0, a1, a2, a3);
                    if (has_odd) {
                        eval_sb_exact_q4k_j(p0_1, p1_1, j, my_q4, s_xw[1], g, tig, b0, b1, b2, b3);
                    }
                    store_4x4_slot<false, false, false>(
                        vj, j,
                        __fadd_rn(a0, b0), __fadd_rn(a1, b1), __fadd_rn(a2, b2), __fadd_rn(a3, b3));
                }

                float w_res[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    w_res[k] = __fadd_rn(__fadd_rn(vj[0][k], vj[2][k]), __fadd_rn(vj[1][k], vj[3][k]));
                }
                const int t0_i = 2 * tig, t1_i = t0_i + 1;
                if (t0_i < cur_rcnt) { s_red[warp][t0_i][g] = w_res[0]; s_red[warp][t0_i][g + 8] = w_res[2]; }
                if (t1_i < cur_rcnt) { s_red[warp][t1_i][g] = w_res[1]; s_red[warp][t1_i][g + 8] = w_res[3]; }
                __syncthreads();

                const int tot_el = cur_rcnt * 16;
                if (tid < tot_el) {
                    const int tk = tid >> 4;
                    const int lr = tid & 15;
                    const float p01 = __fadd_rn(s_red[0][tk][lr], s_red[1][tk][lr]);
                    const float p23 = __fadd_rn(s_red[2][tk][lr], s_red[3][tk][lr]);
                    s_sout[tk][lr] = __fadd_rn(p01, p23);
                }
                __syncthreads();

                const int tot_f4 = cur_rcnt * 4;
                if (tid < tot_f4) {
                    const int r = tid >> 2;
                    const int c = (tid & 3) << 2;
                    const int dst_row = s_dst[r];
                    if (dst_row >= 0) {
                        *reinterpret_cast<float4*>(out + static_cast<size_t>(dst_row) * static_cast<size_t>(n_embd) +
                                                   m0 + r_sub + c) = *reinterpret_cast<const float4*>(&s_sout[r][c]);
                    }
                }
                __syncthreads();
            }
        } else {
            // General Q4_K down for nb256 > 2: exact sequential even/odd accumulation per 16-row pass.
            for (int pass = 0; pass < 2; ++pass) {
                const int r_sub = pass * 16;
                float ev[4][4], od[4][4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
#pragma unroll
                    for (int k = 0; k < 4; ++k) { ev[j][k] = 0.0f; od[j][k] = 0.0f; }
                }
                for (int kb_pair = 0; kb_pair < nb256; kb_pair += 2) {
                    const bool has_odd = (kb_pair + 1 < nb256);
                    cpasync_w_slab<kShortMmaQ4K, 32>(s_w[0], s_hdr.w_base, d_row_bytes, kb_pair, hw, lane16,
                                                     s_hdr.blob_lo, s_hdr.blob_hi);
                    cpasync_x_slab(s_xw[0], hq, nullptr, cur_rcnt, cur_rstart, false, nb_h, kb_pair, hw, lane16);
                    if (has_odd) {
                        cpasync_w_slab<kShortMmaQ4K, 32>(s_w[1], s_hdr.w_base, d_row_bytes, kb_pair + 1, hw, lane16,
                                                         s_hdr.blob_lo, s_hdr.blob_hi);
                        cpasync_x_slab(s_xw[1], hq, nullptr, cur_rcnt, cur_rstart, false, nb_h, kb_pair + 1, hw, lane16);
                    }
                    asm volatile("cp.async.commit_group;" ::: "memory");
                    asm volatile("cp.async.wait_group 0;" ::: "memory");
                    __syncthreads();

                    const uint8_t* const p0_0 = s_w[0] + static_cast<size_t>(r_sub + g) * SB_S;
                    const uint8_t* const p1_0 = s_w[0] + static_cast<size_t>(r_sub + g + 8) * SB_S;
                    const uint8_t* const p0_1 = s_w[1] + static_cast<size_t>(r_sub + g) * SB_S;
                    const uint8_t* const p1_1 = s_w[1] + static_cast<size_t>(r_sub + g + 8) * SB_S;
#pragma unroll 1
                    for (int j = 0; j < 4; ++j) {
                        float r0, r1, r2, r3;
                        eval_sb_exact_q4k_j(p0_0, p1_0, j, my_q4, s_xw[0], g, tig, r0, r1, r2, r3);
                        store_4x4_slot<true, false, false>(ev, j, r0, r1, r2, r3);
                        if (has_odd) {
                            eval_sb_exact_q4k_j(p0_1, p1_1, j, my_q4, s_xw[1], g, tig, r0, r1, r2, r3);
                            store_4x4_slot<true, false, false>(od, j, r0, r1, r2, r3);
                        }
                    }
                    __syncthreads();
                }

                float w_res[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float v0 = __fadd_rn(ev[0][k], od[0][k]);
                    const float v1 = __fadd_rn(ev[1][k], od[1][k]);
                    const float v2 = __fadd_rn(ev[2][k], od[2][k]);
                    const float v3 = __fadd_rn(ev[3][k], od[3][k]);
                    w_res[k] = __fadd_rn(__fadd_rn(v0, v2), __fadd_rn(v1, v3));
                }
                const int t0_i = 2 * tig, t1_i = t0_i + 1;
                if (t0_i < cur_rcnt) { s_red[warp][t0_i][g] = w_res[0]; s_red[warp][t0_i][g + 8] = w_res[2]; }
                if (t1_i < cur_rcnt) { s_red[warp][t1_i][g] = w_res[1]; s_red[warp][t1_i][g + 8] = w_res[3]; }
                __syncthreads();

                const int tot_el = cur_rcnt * 16;
                if (tid < tot_el) {
                    const int tk = tid >> 4;
                    const int lr = tid & 15;
                    const float p01 = __fadd_rn(s_red[0][tk][lr], s_red[1][tk][lr]);
                    const float p23 = __fadd_rn(s_red[2][tk][lr], s_red[3][tk][lr]);
                    s_sout[tk][lr] = __fadd_rn(p01, p23);
                }
                __syncthreads();

                const int tot_f4 = cur_rcnt * 4;
                if (tid < tot_f4) {
                    const int r = tid >> 2;
                    const int c = (tid & 3) << 2;
                    const int dst_row = s_dst[r];
                    if (dst_row >= 0) {
                        *reinterpret_cast<float4*>(out + static_cast<size_t>(dst_row) * static_cast<size_t>(n_embd) +
                                                   m0 + r_sub + c) = *reinterpret_cast<const float4*>(&s_sout[r][c]);
                    }
                }
                __syncthreads();
            }
        }
    }
#else
    (void) grp_ptr; (void) ent_dst; (void) total_ntiles; (void) tile_desc; (void) hq;
    (void) d_row_bytes; (void) down_off; (void) blob_bytes; (void) n_embd; (void) n_ff; (void) out;
#endif
}

// =================================================================================================
// Stage 3 (Opt-In STRATA_DEC_COLD_EF_GEMV=1): Zero-VRAM, 0-Spill Vectorized Read-Once Cold
// Expert GEMV (cnt < min_cnt) for Q4_K & IQ4_XS with Flat 1D Persistent Grids (kills ~580K empty CTAs/step)
// and L1::no_allocate.L2::cache_hint.L2::256B on regular weight LDGs.
// =================================================================================================

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
template <int GTYPE, int R, bool ACCUM = true, bool FADD_RN = false>
__device__ __forceinline__ void cold_ef_eval_sb_row_r(const uint8_t* __restrict__ bp,
                                                      const uint4 (&s_xq)[4][8][2],
                                                      const float (&s_d8)[4][8],
                                                      const int32_t (&s_qsum)[4][8],
                                                      int k_lane, int src_lane,
                                                      uint64_t ef_pol,
                                                      float (&acc)[R]) {
    if constexpr (GTYPE == kShortMmaQ4K) {
        uint4 hdr{};
        if (k_lane == 0) hdr = short_mma_ld_ef_u128(bp, ef_pol);
        hdr.x = __shfl_sync(0xFFFFFFFFu, hdr.x, src_lane);
        hdr.y = __shfl_sync(0xFFFFFFFFu, hdr.y, src_lane);
        hdr.z = __shfl_sync(0xFFFFFFFFu, hdr.z, src_lane);
        hdr.w = __shfl_sync(0xFFFFFFFFu, hdr.w, src_lane);

        const uint4 qw = short_mma_ld_ef_u128(bp + 16 + 16 * k_lane, ef_pol);
        const int j = k_lane >> 1;      // 0..3
        const int half = k_lane & 1;    // 0..1
        const int ib0 = 2 * j;
        const int ib1 = ib0 + 1;

        float d_all = 0.0f, m_all = 0.0f;
        int s0 = 0, mn0 = 0, s1 = 0, mn1 = 0;
        if (half == 0) {
            const float2 dm = __half22float2(*reinterpret_cast<const __half2*>(&hdr.x));
            d_all = dm.x;
            m_all = dm.y;
            auto decode_ib = [&](int ib, int& sc_i, int& mn_i) {
                const uint32_t sh8 = static_cast<uint32_t>((ib & 3) * 8);
                const uint32_t b0 = (hdr.y >> sh8) & 0xFFu;
                const uint32_t b1 = (hdr.z >> sh8) & 0xFFu;
                const uint32_t b2 = (hdr.w >> sh8) & 0xFFu;
                const uint32_t sc = (ib < 4) ? (b0 & 63u) : ((b2 & 0xFu) | ((b0 >> 6) << 4));
                const uint32_t mn = (ib < 4) ? (b1 & 63u) : ((b2 >> 4) | ((b1 >> 6) << 4));
                sc_i = static_cast<int>(sc);
                mn_i = static_cast<int>(mn);
            };
            decode_ib(ib0, s0, mn0);
            decode_ib(ib1, s1, mn1);
        }

        const uint32_t ql_x = qw.x & 0x0F0F0F0Fu, ql_y = qw.y & 0x0F0F0F0Fu;
        const uint32_t ql_z = qw.z & 0x0F0F0F0Fu, ql_w = qw.w & 0x0F0F0F0Fu;
        const uint32_t qh_x = (qw.x >> 4) & 0x0F0F0F0Fu, qh_y = (qw.y >> 4) & 0x0F0F0F0Fu;
        const uint32_t qh_z = (qw.z >> 4) & 0x0F0F0F0Fu, qh_w = (qw.w >> 4) & 0x0F0F0F0Fu;
#pragma unroll
        for (int ri = 0; ri < R; ++ri) {
            const uint4 x0 = s_xq[ri][ib0][half];
            int dot0 = __dp4a(static_cast<int>(ql_x), static_cast<int>(x0.x), 0);
            dot0 = __dp4a(static_cast<int>(ql_y), static_cast<int>(x0.y), dot0);
            dot0 = __dp4a(static_cast<int>(ql_z), static_cast<int>(x0.z), dot0);
            dot0 = __dp4a(static_cast<int>(ql_w), static_cast<int>(x0.w), dot0);
            dot0 += __shfl_xor_sync(0xFFFFFFFFu, dot0, 1);

            const uint4 x1 = s_xq[ri][ib1][half];
            int dot1 = __dp4a(static_cast<int>(qh_x), static_cast<int>(x1.x), 0);
            dot1 = __dp4a(static_cast<int>(qh_y), static_cast<int>(x1.y), dot1);
            dot1 = __dp4a(static_cast<int>(qh_z), static_cast<int>(x1.z), dot1);
            dot1 = __dp4a(static_cast<int>(qh_w), static_cast<int>(x1.w), dot1);
            dot1 += __shfl_xor_sync(0xFFFFFFFFu, dot1, 1);

            if (half == 0) {
                const float dx0 = s_d8[ri][ib0];
                const float dx1 = s_d8[ri][ib1];
                float sd = 0.0f, sm = 0.0f;
                sd += dx0 * static_cast<float>(dot0 * s0);
                sm += dx0 * static_cast<float>(s_qsum[ri][ib0] * mn0);
                sd += dx1 * static_cast<float>(dot1 * s1);
                sm += dx1 * static_cast<float>(s_qsum[ri][ib1] * mn1);
                const float term = d_all * sd - m_all * sm;
                if constexpr (!ACCUM) {
                    acc[ri] = term;
                    asm volatile("" : "+f"(acc[ri]));
                } else if constexpr (FADD_RN) {
                    acc[ri] = __fadd_rn(acc[ri], term);
                } else {
                    acc[ri] += term;
                }
            } else if constexpr (!ACCUM) {
                acc[ri] = 0.0f;
            }
        }
    } else {
        (void) s_qsum;
        uint2 hdr{};
        if (k_lane == 0) hdr = short_mma_ld_ef_u64(bp, ef_pol);
        hdr.x = __shfl_sync(0xFFFFFFFFu, hdr.x, src_lane);
        hdr.y = __shfl_sync(0xFFFFFFFFu, hdr.y, src_lane);

        const int b = k_lane;
        const uint2 q01 = short_mma_ld_ef_u64(bp + 8 + 16 * b, ef_pol);
        const uint2 q23 = short_mma_ld_ef_u64(bp + 8 + 16 * b + 8, ef_pol);
        const int2 v0 = iq4nl_lookup_8(q01.x);
        const int2 v1 = iq4nl_lookup_8(q01.y);
        const int2 v2 = iq4nl_lookup_8(q23.x);
        const int2 v3 = iq4nl_lookup_8(q23.y);

        const float d_all = __half2float(__ushort_as_half(static_cast<uint16_t>(hdr.x)));
        const int ls = static_cast<int>(((hdr.y >> (4 * b)) & 0xFu) | (((hdr.x >> (16 + 2 * b)) & 3u) << 4)) - 32;

#pragma unroll
        for (int ri = 0; ri < R; ++ri) {
            const uint4 xlo = s_xq[ri][b][0];
            const uint4 xhi = s_xq[ri][b][1];
            int dot = __dp4a(v0.x, static_cast<int>(xlo.x), 0);
            dot = __dp4a(v1.x, static_cast<int>(xlo.y), dot);
            dot = __dp4a(v2.x, static_cast<int>(xlo.z), dot);
            dot = __dp4a(v3.x, static_cast<int>(xlo.w), dot);
            dot = __dp4a(v0.y, static_cast<int>(xhi.x), dot);
            dot = __dp4a(v1.y, static_cast<int>(xhi.y), dot);
            dot = __dp4a(v2.y, static_cast<int>(xhi.z), dot);
            dot = __dp4a(v3.y, static_cast<int>(xhi.w), dot);
            const float term = (d_all * s_d8[ri][b]) * static_cast<float>(dot * ls);
            if constexpr (!ACCUM) {
                acc[ri] = term;
                asm volatile("" : "+f"(acc[ri]));
            } else if constexpr (FADD_RN) {
                acc[ri] = __fadd_rn(acc[ri], term);
            } else {
                acc[ri] += term;
            }
        }
    }
}

template <int GTYPE, int R>
__device__ __forceinline__ void cold_ef_stage_x_r(
    uint4 (&s_xq)[4][8][2], float (&s_d8)[4][8], int32_t (&s_qsum)[4][8],
    const ShortMmaQ81Block* __restrict__ X,
    const int32_t* __restrict__ ent_tok, int r0, int rc, int nb_x, int kb, int tid) {
#pragma unroll
    for (int p = 0; p < ((R * 64 + 127) / 128); ++p) {
        const int idx = p * 128 + tid;
        if (idx < R * 64) {
            const int ri = idx >> 6;
            const int b = (idx >> 3) & 7;
            const int w = idx & 7;
            const int r_eff = r0 + (ri < rc ? ri : (rc - 1));
            const int tok = (ent_tok != nullptr) ? ent_tok[r_eff] : r_eff;
            const ShortMmaQ81Block* hb = X + static_cast<size_t>(tok) * static_cast<size_t>(nb_x) + kb * 8 + b;
            const uint32_t wv = reinterpret_cast<const uint32_t*>(hb->qs)[w];
            reinterpret_cast<uint32_t*>(s_xq[ri][b])[w] = wv;
            if (w == 0) s_d8[ri][b] = __low2float(hb->ds);
            if constexpr (GTYPE == kShortMmaQ4K) {
                int qs = __dp4a(0x01010101, static_cast<int>(wv), 0);
                qs += __shfl_xor_sync(0xFFFFFFFFu, qs, 1);
                qs += __shfl_xor_sync(0xFFFFFFFFu, qs, 2);
                qs += __shfl_xor_sync(0xFFFFFFFFu, qs, 4);
                if (w == 0) s_qsum[ri][b] = qs;
            } else {
                (void) s_qsum;
            }
        }
    }
}
#endif

template <int TG>
__global__ void __launch_bounds__(128, 4)
short_mma_cold_ef_gu_kernel(const unsigned long long* __restrict__ grp_ptr,
                            const int32_t* __restrict__ grp_start,
                            const int32_t* __restrict__ ent_tok,
                            const int32_t* __restrict__ total_ncold,
                            const int32_t* __restrict__ cold_grp_idx,
                            const ShortMmaQ81Block* __restrict__ X,
                            size_t gu_row_bytes, size_t up_off,
                            int n_embd, int n_ff,
                            ShortMmaQ81Block* __restrict__ hq) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    static_assert(TG == kShortMmaQ4K || TG == kShortMmaIQ4XS, "cold_ef_gu supports Q4_K & IQ4_XS");
    const int ncold = total_ncold[0];
    if (ncold <= 0) return;

    const int m_tiles = n_ff >> 5;
    const int total_work = ncold * m_tiles;
    if (static_cast<int>(blockIdx.x) >= total_work) return;

    __shared__ alignas(16) uint4 s_xq[4][8][2];
    __shared__ alignas(16) float s_d8[4][8];
    __shared__ alignas(16) int32_t s_qsum[4][8];
    __shared__ float s_g[4][32];
    __shared__ float s_u[4][32];
    // 16 KiB bank-free SMEM park ([slot][arr][ri][tid]) for 0-ULP bitrev3 / even-odd reduction with < 64 GPRs!
    __shared__ alignas(16) float s_park[2][4][4][128];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = __shfl_sync(0xFFFFFFFFu, tid >> 5, 0);
    const int lane = tid & 31;
    const int sub = tid >> 3;        // 0..15 (16 sub-warps of 8 threads, 2 rows/sub-warp -> 32 rows/CTA)
    const int k_lane = tid & 7;      // 0..7
    const int src_lane = lane & ~7;
    const int nb256 = n_embd >> 8;
    (void) nb256;
    const int nb_x = n_embd >> 5;
    constexpr int SB_B = sb_bytes_of<TG>();
    const uint64_t ef_base = short_mma_l2_evict_first_policy();
    const uint64_t norm_pol = short_mma_l2_evict_normal_policy();

    for (int work = static_cast<int>(blockIdx.x); work < total_work; work += static_cast<int>(gridDim.x)) {
        const int ci = work / m_tiles;
        const int m_tile = work - ci * m_tiles;
        const int m0 = m_tile * 32;
        const int grp = cold_grp_idx[ci];
        const int r_start = grp_start[grp];
        const int r_end = grp_start[grp + 1];
        if (r_start >= r_end) continue;
        const uint8_t* const blob = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(grp_ptr[grp]));
        const uint8_t* const w_g0 = blob + static_cast<size_t>(m0 + sub) * gu_row_bytes;
        const size_t row16_off = static_cast<size_t>(16) * gu_row_bytes;
        const uint64_t ef_pol = ((r_end - r_start) > 4) ? norm_pol : ef_base;

        for (int r0 = r_start; r0 < r_end; r0 += 4) {
            const int rc = min(4, r_end - r0);
            auto run_gu = [&](auto r_tag) {
                constexpr int R = decltype(r_tag)::value;
                float g0[R], g1[R], u0[R], u1[R];

                if constexpr (TG == kShortMmaIQ4XS) {
                    // Exact 0-ULP bitrev3 tree {0,4,2,6,1,5,3,7} matching native_gu_fused_kernel<23>!
#pragma unroll 1
                    for (int half_idx = 0; half_idx < 2; ++half_idx) {
#pragma unroll 1
                        for (int pair_idx = 0; pair_idx < 2; ++pair_idx) {
                            const int r_mod = (pair_idx << 1) | half_idx;  // {0, 2, 1, 3}
                            if (r_mod >= nb256) {
#pragma unroll
                                for (int ri = 0; ri < R; ++ri) {
                                    g0[ri] = 0.0f; g1[ri] = 0.0f; u0[ri] = 0.0f; u1[ri] = 0.0f;
                                }
                            } else {
                                for (int kb = r_mod; kb < nb256; kb += 4) {
                                    cold_ef_stage_x_r<TG, R>(s_xq, s_d8, s_qsum, X, ent_tok, r0, rc, nb_x, kb, tid);
                                    __syncthreads();
                                    const size_t koff = static_cast<size_t>(kb) * static_cast<size_t>(SB_B);
                                    const uint8_t* const pg0 = w_g0 + koff;
                                    if (kb == r_mod) {
                                        cold_ef_eval_sb_row_r<TG, R, false, false>(pg0, s_xq, s_d8, s_qsum, k_lane, src_lane, ef_pol, g0);
                                        cold_ef_eval_sb_row_r<TG, R, false, false>(pg0 + up_off, s_xq, s_d8, s_qsum, k_lane, src_lane, ef_pol, u0);
                                        cold_ef_eval_sb_row_r<TG, R, false, false>(pg0 + row16_off, s_xq, s_d8, s_qsum, k_lane, src_lane, ef_pol, g1);
                                        cold_ef_eval_sb_row_r<TG, R, false, false>(pg0 + up_off + row16_off, s_xq, s_d8, s_qsum, k_lane, src_lane, ef_pol, u1);
                                    } else {
                                        cold_ef_eval_sb_row_r<TG, R, true, false>(pg0, s_xq, s_d8, s_qsum, k_lane, src_lane, ef_pol, g0);
                                        cold_ef_eval_sb_row_r<TG, R, true, false>(pg0 + up_off, s_xq, s_d8, s_qsum, k_lane, src_lane, ef_pol, u0);
                                        cold_ef_eval_sb_row_r<TG, R, true, false>(pg0 + row16_off, s_xq, s_d8, s_qsum, k_lane, src_lane, ef_pol, g1);
                                        cold_ef_eval_sb_row_r<TG, R, true, false>(pg0 + up_off + row16_off, s_xq, s_d8, s_qsum, k_lane, src_lane, ef_pol, u1);
                                    }
                                    __syncthreads();
                                }
                            }
                            if (pair_idx == 0) {
#pragma unroll
                                for (int ri = 0; ri < R; ++ri) {
                                    s_park[0][0][ri][tid] = g0[ri];
                                    s_park[0][1][ri][tid] = u0[ri];
                                    s_park[0][2][ri][tid] = g1[ri];
                                    s_park[0][3][ri][tid] = u1[ri];
                                }
                            } else if (half_idx == 0) {
#pragma unroll
                                for (int ri = 0; ri < R; ++ri) {
                                    s_park[1][0][ri][tid] = __fadd_rn(s_park[0][0][ri][tid], g0[ri]);
                                    s_park[1][1][ri][tid] = __fadd_rn(s_park[0][1][ri][tid], u0[ri]);
                                    s_park[1][2][ri][tid] = __fadd_rn(s_park[0][2][ri][tid], g1[ri]);
                                    s_park[1][3][ri][tid] = __fadd_rn(s_park[0][3][ri][tid], u1[ri]);
                                }
                            } else {
#pragma unroll
                                for (int ri = 0; ri < R; ++ri) {
                                    g0[ri] = __fadd_rn(s_park[1][0][ri][tid], __fadd_rn(s_park[0][0][ri][tid], g0[ri]));
                                    u0[ri] = __fadd_rn(s_park[1][1][ri][tid], __fadd_rn(s_park[0][1][ri][tid], u0[ri]));
                                    g1[ri] = __fadd_rn(s_park[1][2][ri][tid], __fadd_rn(s_park[0][2][ri][tid], g1[ri]));
                                    u1[ri] = __fadd_rn(s_park[1][3][ri][tid], __fadd_rn(s_park[0][3][ri][tid], u1[ri]));
                                }
                            }
                        }
                    }
                } else {
                    // Exact even-kb + odd-kb Q4_K accumulation matching short_mma_gu_q4k_kernel!
#pragma unroll 1
                    for (int par = 0; par < 2; ++par) {
#pragma unroll
                        for (int ri = 0; ri < R; ++ri) {
                            g0[ri] = 0.0f; g1[ri] = 0.0f; u0[ri] = 0.0f; u1[ri] = 0.0f;
                        }
                        for (int kb = par; kb < nb256; kb += 2) {
                            cold_ef_stage_x_r<TG, R>(s_xq, s_d8, s_qsum, X, ent_tok, r0, rc, nb_x, kb, tid);
                            __syncthreads();
                            const size_t koff = static_cast<size_t>(kb) * static_cast<size_t>(SB_B);
                            const uint8_t* const pg0 = w_g0 + koff;
                            cold_ef_eval_sb_row_r<TG, R, true, false>(pg0, s_xq, s_d8, s_qsum, k_lane, src_lane, ef_pol, g0);
                            cold_ef_eval_sb_row_r<TG, R, true, false>(pg0 + up_off, s_xq, s_d8, s_qsum, k_lane, src_lane, ef_pol, u0);
                            cold_ef_eval_sb_row_r<TG, R, true, false>(pg0 + row16_off, s_xq, s_d8, s_qsum, k_lane, src_lane, ef_pol, g1);
                            cold_ef_eval_sb_row_r<TG, R, true, false>(pg0 + up_off + row16_off, s_xq, s_d8, s_qsum, k_lane, src_lane, ef_pol, u1);
                            __syncthreads();
                        }
                        if (par == 0) {
#pragma unroll
                            for (int ri = 0; ri < R; ++ri) {
                                s_park[0][0][ri][tid] = g0[ri];
                                s_park[0][1][ri][tid] = u0[ri];
                                s_park[0][2][ri][tid] = g1[ri];
                                s_park[0][3][ri][tid] = u1[ri];
                            }
                        } else {
#pragma unroll
                            for (int ri = 0; ri < R; ++ri) {
                                g0[ri] = __fadd_rn(s_park[0][0][ri][tid], g0[ri]);
                                u0[ri] = __fadd_rn(s_park[0][1][ri][tid], u0[ri]);
                                g1[ri] = __fadd_rn(s_park[0][2][ri][tid], g1[ri]);
                                u1[ri] = __fadd_rn(s_park[0][3][ri][tid], u1[ri]);
                            }
                        }
                    }
                }

#pragma unroll
                for (int ri = 0; ri < R; ++ri) {
                    g0[ri] = __fadd_rn(g0[ri], __shfl_xor_sync(0xFFFFFFFFu, g0[ri], 4));
                    u0[ri] = __fadd_rn(u0[ri], __shfl_xor_sync(0xFFFFFFFFu, u0[ri], 4));
                    g1[ri] = __fadd_rn(g1[ri], __shfl_xor_sync(0xFFFFFFFFu, g1[ri], 4));
                    u1[ri] = __fadd_rn(u1[ri], __shfl_xor_sync(0xFFFFFFFFu, u1[ri], 4));
                    g0[ri] = __fadd_rn(g0[ri], __shfl_xor_sync(0xFFFFFFFFu, g0[ri], 2));
                    u0[ri] = __fadd_rn(u0[ri], __shfl_xor_sync(0xFFFFFFFFu, u0[ri], 2));
                    g1[ri] = __fadd_rn(g1[ri], __shfl_xor_sync(0xFFFFFFFFu, g1[ri], 2));
                    u1[ri] = __fadd_rn(u1[ri], __shfl_xor_sync(0xFFFFFFFFu, u1[ri], 2));
                    if constexpr (TG == kShortMmaIQ4XS) {
                        g0[ri] = __fadd_rn(g0[ri], __shfl_xor_sync(0xFFFFFFFFu, g0[ri], 1));
                        u0[ri] = __fadd_rn(u0[ri], __shfl_xor_sync(0xFFFFFFFFu, u0[ri], 1));
                        g1[ri] = __fadd_rn(g1[ri], __shfl_xor_sync(0xFFFFFFFFu, g1[ri], 1));
                        u1[ri] = __fadd_rn(u1[ri], __shfl_xor_sync(0xFFFFFFFFu, u1[ri], 1));
                    }
                    if (k_lane == 0) {
                        s_g[ri][sub] = g0[ri];
                        s_u[ri][sub] = u0[ri];
                        s_g[ri][sub + 16] = g1[ri];
                        s_u[ri][sub + 16] = u1[ri];
                    }
                }
                __syncthreads();

                if (warp < rc) {
                    const int ri = warp;
                    const float gg = s_g[ri][lane];
                    const float uu = s_u[ri][lane];
                    const float hv = __fmul_rn(gg / (1.0f + __expf(-gg)), uu);
                    const long long q_idx = (static_cast<long long>(r0 + ri) * static_cast<long long>(m_tiles) +
                                             static_cast<long long>(m_tile)) * 32LL + static_cast<long long>(lane);
                    short_mma_store_q8_1(hv, hq, q_idx);
                }
                __syncthreads();
            };

            if (rc == 1) run_gu(std::integral_constant<int, 1>{});
            else if (rc == 2) run_gu(std::integral_constant<int, 2>{});
            else run_gu(std::integral_constant<int, 4>{});
        }
    }
#else
    (void) grp_ptr; (void) grp_start; (void) ent_tok; (void) total_ncold; (void) cold_grp_idx;
    (void) X; (void) gu_row_bytes; (void) up_off; (void) n_embd; (void) n_ff; (void) hq;
#endif
}

template <int TD>
__global__ void __launch_bounds__(128, 4)
short_mma_cold_ef_down_kernel(const unsigned long long* __restrict__ grp_ptr,
                              const int32_t* __restrict__ grp_start,
                              const int32_t* __restrict__ ent_dst,
                              const int32_t* __restrict__ total_ncold,
                              const int32_t* __restrict__ cold_grp_idx,
                              const ShortMmaQ81Block* __restrict__ hq,
                              size_t d_row_bytes, size_t down_off,
                              int n_embd, int n_ff,
                              float* __restrict__ out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    static_assert(TD == kShortMmaQ4K || TD == kShortMmaIQ4XS, "cold_ef_down supports Q4_K & IQ4_XS");
    const int ncold = total_ncold[0];
    if (ncold <= 0) return;

    const int m_tiles = n_embd >> 4;
    const int total_work = ncold * m_tiles;
    if (static_cast<int>(blockIdx.x) >= total_work) return;

    __shared__ alignas(16) uint4 s_xq[4][8][2];
    __shared__ alignas(16) float s_d8[4][8];
    __shared__ alignas(16) int32_t s_qsum[4][8];
    __shared__ alignas(16) float s_out[4][16];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int sub = tid >> 3;        // 0..15 -> 16 output rows/CTA
    const int k_lane = tid & 7;      // 0..7
    const int src_lane = lane & ~7;
    const int nb256 = n_ff >> 8;
    (void) nb256;
    const int nb_h = n_ff >> 5;
    constexpr int SB_B = sb_bytes_of<TD>();
    const uint64_t ef_base = short_mma_l2_evict_first_policy();
    const uint64_t norm_pol = short_mma_l2_evict_normal_policy();

    for (int work = static_cast<int>(blockIdx.x); work < total_work; work += static_cast<int>(gridDim.x)) {
        const int ci = work / m_tiles;
        const int m_tile = work - ci * m_tiles;
        const int m0 = m_tile * 16;
        const int grp = cold_grp_idx[ci];
        const int r_start = grp_start[grp];
        const int r_end = grp_start[grp + 1];
        if (r_start >= r_end) continue;
        const uint8_t* const blob = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(grp_ptr[grp]));
        const uint8_t* const w_d = blob + down_off + static_cast<size_t>(m0 + sub) * d_row_bytes;
        const uint64_t ef_pol = ((r_end - r_start) > 4) ? norm_pol : ef_base;

        for (int r0 = r_start; r0 < r_end; r0 += 4) {
            const int rc = min(4, r_end - r0);
            auto run_dn = [&](auto r_tag) {
                constexpr int R = decltype(r_tag)::value;
                float ev[R], od[R];
#pragma unroll
                for (int ri = 0; ri < R; ++ri) { ev[ri] = 0.0f; od[ri] = 0.0f; }

                for (int kb = 0; kb < nb256; ++kb) {
                    cold_ef_stage_x_r<TD, R>(s_xq, s_d8, s_qsum, hq, nullptr, r0, rc, nb_h, kb, tid);
                    __syncthreads();

                    const uint8_t* const bp = w_d + static_cast<size_t>(kb) * static_cast<size_t>(SB_B);
                    if ((kb & 1) == 0) {
                        if (kb == 0) {
                            cold_ef_eval_sb_row_r<TD, R, false, false>(bp, s_xq, s_d8, s_qsum, k_lane, src_lane, ef_pol, ev);
                        } else {
                            cold_ef_eval_sb_row_r<TD, R, true, true>(bp, s_xq, s_d8, s_qsum, k_lane, src_lane, ef_pol, ev);
                        }
                    } else {
                        if (kb == 1) {
                            cold_ef_eval_sb_row_r<TD, R, false, false>(bp, s_xq, s_d8, s_qsum, k_lane, src_lane, ef_pol, od);
                        } else {
                            cold_ef_eval_sb_row_r<TD, R, true, true>(bp, s_xq, s_d8, s_qsum, k_lane, src_lane, ef_pol, od);
                        }
                    }
                    __syncthreads();
                }

#pragma unroll
                for (int ri = 0; ri < R; ++ri) {
                    float acc_v = __fadd_rn(ev[ri], od[ri]);
                    acc_v = __fadd_rn(acc_v, __shfl_xor_sync(0xFFFFFFFFu, acc_v, 4));
                    acc_v = __fadd_rn(acc_v, __shfl_xor_sync(0xFFFFFFFFu, acc_v, 2));
                    if constexpr (TD == kShortMmaIQ4XS) {
                        acc_v = __fadd_rn(acc_v, __shfl_xor_sync(0xFFFFFFFFu, acc_v, 1));
                    }
                    if (k_lane == 0) s_out[ri][sub] = acc_v;
                }
                __syncthreads();

                if (tid < rc * 4) {
                    const int ri = tid >> 2;
                    const int c = (tid & 3) * 4;
                    const int dst_row = ent_dst[r0 + ri];
                    if (dst_row >= 0) {
                        *reinterpret_cast<float4*>(out + static_cast<size_t>(dst_row) * static_cast<size_t>(n_embd) + m0 + c) =
                            *reinterpret_cast<const float4*>(&s_out[ri][c]);
                    }
                }
                __syncthreads();
            };

            if (rc == 1) run_dn(std::integral_constant<int, 1>{});
            else if (rc == 2) run_dn(std::integral_constant<int, 2>{});
            else run_dn(std::integral_constant<int, 4>{});
        }
    }
#else
    (void) grp_ptr; (void) grp_start; (void) ent_dst; (void) total_ncold; (void) cold_grp_idx;
    (void) hq; (void) d_row_bytes; (void) down_off; (void) n_embd; (void) n_ff; (void) out;
#endif
}

// Returns cached SM count (> 0) if device supports sm_80+ short_mma kernels, else 0.
int short_mma_sm80_sms() noexcept {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return 0;
    }
    static std::atomic<int> cap_sms[64]{};
    int v = cap_sms[dev].load(std::memory_order_acquire);
    if (v == 0) {
        int maj = 0, sms = 0;
        cudaFuncAttributes fa0{}, fa1{};
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
                        maj >= 8 && sms > 0 &&
                        cudaFuncGetAttributes(&fa0, short_mma_gu_kernel<kShortMmaIQ4XS, true>) == cudaSuccess &&
                        fa0.binaryVersion >= 80 && fa0.ptxVersion >= 80 &&
                        cudaFuncGetAttributes(&fa1, short_mma_down_q4k_kernel<true>) == cudaSuccess &&
                        fa1.binaryVersion >= 80 && fa1.ptxVersion >= 80;
        if (ok) {
            // Guarantee 100 KiB SMEM carveout on sm_86/sm_89 so <= 24.4 KiB + 1 KiB reserve hits 4 CTAs/SM.
            auto set_max_smem = [](const void* fn) {
                (void) cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                            cudaSharedmemCarveoutMaxShared);
            };
            set_max_smem(reinterpret_cast<const void*>(short_mma_gu_kernel<kShortMmaQ2K, true>));
            set_max_smem(reinterpret_cast<const void*>(short_mma_gu_kernel<kShortMmaQ2K, false>));
            set_max_smem(reinterpret_cast<const void*>(short_mma_gu_kernel<kShortMmaQ3K, true>));
            set_max_smem(reinterpret_cast<const void*>(short_mma_gu_kernel<kShortMmaQ3K, false>));
            set_max_smem(reinterpret_cast<const void*>(short_mma_gu_q4k_kernel));
            set_max_smem(reinterpret_cast<const void*>(short_mma_gu_kernel<kShortMmaIQ3XXS, true>));
            set_max_smem(reinterpret_cast<const void*>(short_mma_gu_kernel<kShortMmaIQ3XXS, false>));
            set_max_smem(reinterpret_cast<const void*>(short_mma_gu_kernel<kShortMmaIQ3S, true>));
            set_max_smem(reinterpret_cast<const void*>(short_mma_gu_kernel<kShortMmaIQ3S, false>));
            set_max_smem(reinterpret_cast<const void*>(short_mma_gu_kernel<kShortMmaIQ4XS, true>));
            set_max_smem(reinterpret_cast<const void*>(short_mma_gu_kernel<kShortMmaIQ4XS, false>));
            set_max_smem(reinterpret_cast<const void*>(short_mma_down_kernel<kShortMmaQ2K, true>));
            set_max_smem(reinterpret_cast<const void*>(short_mma_down_kernel<kShortMmaQ2K, false>));
            set_max_smem(reinterpret_cast<const void*>(short_mma_down_kernel<kShortMmaQ3K, true>));
            set_max_smem(reinterpret_cast<const void*>(short_mma_down_kernel<kShortMmaQ3K, false>));
            set_max_smem(reinterpret_cast<const void*>(short_mma_down_q4k_kernel<true>));
            set_max_smem(reinterpret_cast<const void*>(short_mma_down_q4k_kernel<false>));
            set_max_smem(reinterpret_cast<const void*>(short_mma_down_kernel<kShortMmaIQ3XXS, true>));
            set_max_smem(reinterpret_cast<const void*>(short_mma_down_kernel<kShortMmaIQ3XXS, false>));
            set_max_smem(reinterpret_cast<const void*>(short_mma_down_kernel<kShortMmaIQ3S, true>));
            set_max_smem(reinterpret_cast<const void*>(short_mma_down_kernel<kShortMmaIQ3S, false>));
            set_max_smem(reinterpret_cast<const void*>(short_mma_down_kernel<kShortMmaIQ4XS, true>));
            set_max_smem(reinterpret_cast<const void*>(short_mma_down_kernel<kShortMmaIQ4XS, false>));
            set_max_smem(reinterpret_cast<const void*>(short_mma_cold_ef_gu_kernel<kShortMmaQ4K>));
            set_max_smem(reinterpret_cast<const void*>(short_mma_cold_ef_gu_kernel<kShortMmaIQ4XS>));
            (void) cudaGetLastError();
        } else {
            (void) cudaGetLastError();
        }
        v = ok ? sms : -1;
        cap_sms[dev].store(v, std::memory_order_release);
    }
    return v > 0 ? v : 0;
}

}  // namespace

int try_moe_decode_short_mma_agx(const MoeDecodeShortMmaArgs& a) noexcept {
    const auto& ef = env();
    if (!ef.dec_short_batch_mma) return 0;
    if (!moe_decode_short_mma_type_supported(a.gu_type, ef.dec_short_batch_mma_ext) ||
        !moe_decode_short_mma_type_supported(a.d_type, ef.dec_short_batch_mma_ext)) {
        return 0;
    }
    if (a.n_embd <= 0 || a.n_ff <= 0 || (a.n_embd % 256) != 0 || (a.n_ff % 256) != 0) return 0;
    if ((a.up_off & 15u) != 0 || (a.down_off & 15u) != 0) return 0;
    if ((reinterpret_cast<uintptr_t>(a.out) & 15u) != 0) return 0;
    const size_t exp_gu_rb = static_cast<size_t>(a.n_embd >> 8) * host_sb_bytes_of(a.gu_type);
    const size_t exp_d_rb  = static_cast<size_t>(a.n_ff >> 8) * host_sb_bytes_of(a.d_type);
    if (a.gu_row_bytes != exp_gu_rb || a.d_row_bytes != exp_d_rb) return 0;
    if (a.blob_bytes < 32u ||
        a.up_off + static_cast<size_t>(a.n_ff) * a.gu_row_bytes > a.blob_bytes ||
        a.down_off + static_cast<size_t>(a.n_embd) * a.d_row_bytes > a.blob_bytes) {
        return 0;
    }
    if (ef.dec_short_batch_mma_min_entries > 0 && a.cap_entries < ef.dec_short_batch_mma_min_entries) return 0;
    if (a.cap_entries < 16 || a.cap_entries > 4095 || a.cap_groups <= 0 || a.cap_groups > 1024) return 0;
    if (!a.grp_ptr || !a.grp_start || !a.n_groups || !a.ent_dst || !a.ent_tok || !a.x_q8_1 || !a.scratch || !a.out) {
        return 0;
    }
    const int sms = short_mma_sm80_sms();
    if (sms <= 0) return 0;

    int min_cnt = (a.min_cnt >= 1 && a.min_cnt <= 8) ? a.min_cnt : ef.dec_short_batch_mma_min;
    const bool caller_cold_ok = moe_decode_short_mma_cold_dp4a_supported(a.gu_type) &&
                                moe_decode_short_mma_cold_dp4a_supported(a.d_type);
    const bool self_cold_ef_ok = ef.dec_cold_ef_gemv &&
                                 (a.gu_type == kShortMmaQ4K || a.gu_type == kShortMmaIQ4XS) &&
                                 (a.d_type == kShortMmaQ4K || a.d_type == kShortMmaIQ4XS);
    const bool can_hot_cold = (a.hot_cold_ok && caller_cold_ok &&
                               a.cold_count_out != nullptr && a.cold_idx_out != nullptr) ||
                              self_cold_ef_ok;
    if (min_cnt > 1 && !can_hot_cold) {
        min_cnt = 1;
    }
    const bool hot_only = (min_cnt > 1);

    const size_t f = static_cast<size_t>(a.cap_entries) * static_cast<size_t>(a.n_ff) * sizeof(float);
    const size_t fa = (f + 255u) & ~size_t(255u);
    const int max_tiles = static_cast<int>(a.cap_entries);
    const int m_tiles_gu = static_cast<int>(a.n_ff >> 5);
    const size_t desc_bytes = (static_cast<size_t>(max_tiles) * sizeof(uint32_t) + 15u) & ~size_t(15u);
    const size_t cold_bytes = hot_only ? (static_cast<size_t>(a.cap_groups) * sizeof(int32_t)) : 0u;
    const size_t meta_end = (16u + desc_bytes + cold_bytes + 15u) & ~size_t(15u);
    const size_t arrive_bytes =
        (static_cast<size_t>(max_tiles) * static_cast<size_t>(m_tiles_gu) * sizeof(uint32_t) + 15u) & ~size_t(15u);
    const size_t part_off = (meta_end + arrive_bytes + 255u) & ~size_t(255u);
    if (part_off + 2u * fa > 3u * fa) return 0;

    auto* scratch_u8 = static_cast<uint8_t*>(a.scratch);
    auto* total_ntiles = reinterpret_cast<int32_t*>(scratch_u8);
    auto* total_ncold = hot_only ? (total_ntiles + 1) : nullptr;
    auto* overflow_flag = total_ntiles + 2;
    auto* tile_desc = reinterpret_cast<uint32_t*>(scratch_u8 + 16u);
    auto* cold_grp_idx = hot_only ? reinterpret_cast<int32_t*>(scratch_u8 + 16u + desc_bytes) : nullptr;
    auto* arrive_cnt = reinterpret_cast<uint32_t*>(scratch_u8 + meta_end);
    auto* part_g = reinterpret_cast<float*>(scratch_u8 + part_off);
    auto* part_u = reinterpret_cast<float*>(scratch_u8 + part_off + fa);
    auto* hq = reinterpret_cast<ShortMmaQ81Block*>(scratch_u8 + 3u * fa);

    if (a.cold_count_out != nullptr) *a.cold_count_out = total_ncold;
    if (a.cold_idx_out != nullptr) *a.cold_idx_out = cold_grp_idx;

    const int gu_max_work = max_tiles * m_tiles_gu * 2;
    const int gu_grid = (gu_max_work < sms * 4) ? gu_max_work : (sms * 4);

    const int m_tiles_dn = static_cast<int>(a.n_embd >> 5);
    const int dn_max_work = max_tiles * m_tiles_dn;
    const int dn_grid = (dn_max_work < sms * 4) ? dn_max_work : (sms * 4);

    const cudaStream_t s = static_cast<cudaStream_t>(a.stream);

    short_mma_build_tiles_kernel<<<1u, 512u, 0, s>>>(
        a.grp_start, a.n_groups, total_ntiles, tile_desc, total_ncold, cold_grp_idx, overflow_flag,
        arrive_cnt, static_cast<int>(a.cap_groups), max_tiles, m_tiles_gu, min_cnt);

    const auto* X = static_cast<const ShortMmaQ81Block*>(a.x_q8_1);
    const bool fast_nb8 = (a.n_embd == 2048);
    auto launch_gu = [&](auto tag) {
        constexpr int TG = decltype(tag)::value;
        if (fast_nb8) {
            short_mma_gu_kernel<TG, true><<<static_cast<unsigned>(gu_grid), 128u, 0, s>>>(
                a.grp_ptr, a.ent_tok, total_ntiles, tile_desc, X,
                a.gu_row_bytes, a.up_off, a.blob_bytes, static_cast<int>(a.n_embd), static_cast<int>(a.n_ff),
                part_g, part_u, arrive_cnt, hq);
        } else {
            short_mma_gu_kernel<TG, false><<<static_cast<unsigned>(gu_grid), 128u, 0, s>>>(
                a.grp_ptr, a.ent_tok, total_ntiles, tile_desc, X,
                a.gu_row_bytes, a.up_off, a.blob_bytes, static_cast<int>(a.n_embd), static_cast<int>(a.n_ff),
                part_g, part_u, arrive_cnt, hq);
        }
    };
    switch (a.gu_type) {
        case kShortMmaQ2K:    launch_gu(std::integral_constant<int, kShortMmaQ2K>{}); break;
        case kShortMmaQ3K:    launch_gu(std::integral_constant<int, kShortMmaQ3K>{}); break;
        case kShortMmaQ4K:
            short_mma_gu_q4k_kernel<<<static_cast<unsigned>(gu_grid), 128u, 0, s>>>(
                a.grp_ptr, a.ent_tok, total_ntiles, tile_desc, X,
                a.gu_row_bytes, a.up_off, a.blob_bytes, static_cast<int>(a.n_embd), static_cast<int>(a.n_ff),
                part_g, part_u, arrive_cnt, hq);
            break;
        case kShortMmaIQ3XXS: launch_gu(std::integral_constant<int, kShortMmaIQ3XXS>{}); break;
        case kShortMmaIQ3S:   launch_gu(std::integral_constant<int, kShortMmaIQ3S>{}); break;
        case kShortMmaIQ4XS:  launch_gu(std::integral_constant<int, kShortMmaIQ4XS>{}); break;
        default:
            return 0;
    }

    const bool fast_nb2 = (a.n_ff == 512);
    const bool fast_q4k_dn = (a.n_ff <= 512);
    auto launch_dn = [&](auto tag) {
        constexpr int TD = decltype(tag)::value;
        if (fast_nb2) {
            short_mma_down_kernel<TD, true><<<static_cast<unsigned>(dn_grid), 128u, 0, s>>>(
                a.grp_ptr, a.ent_dst, total_ntiles, tile_desc, hq,
                a.d_row_bytes, a.down_off, a.blob_bytes, static_cast<int>(a.n_embd), static_cast<int>(a.n_ff), a.out);
        } else {
            short_mma_down_kernel<TD, false><<<static_cast<unsigned>(dn_grid), 128u, 0, s>>>(
                a.grp_ptr, a.ent_dst, total_ntiles, tile_desc, hq,
                a.d_row_bytes, a.down_off, a.blob_bytes, static_cast<int>(a.n_embd), static_cast<int>(a.n_ff), a.out);
        }
    };
    switch (a.d_type) {
        case kShortMmaQ2K:    launch_dn(std::integral_constant<int, kShortMmaQ2K>{}); break;
        case kShortMmaQ3K:    launch_dn(std::integral_constant<int, kShortMmaQ3K>{}); break;
        case kShortMmaQ4K:
            if (fast_q4k_dn) {
                short_mma_down_q4k_kernel<true><<<static_cast<unsigned>(dn_grid), 128u, 0, s>>>(
                    a.grp_ptr, a.ent_dst, total_ntiles, tile_desc, hq,
                    a.d_row_bytes, a.down_off, a.blob_bytes, static_cast<int>(a.n_embd), static_cast<int>(a.n_ff), a.out);
            } else {
                short_mma_down_q4k_kernel<false><<<static_cast<unsigned>(dn_grid), 128u, 0, s>>>(
                    a.grp_ptr, a.ent_dst, total_ntiles, tile_desc, hq,
                    a.d_row_bytes, a.down_off, a.blob_bytes, static_cast<int>(a.n_embd), static_cast<int>(a.n_ff), a.out);
            }
            break;
        case kShortMmaIQ3XXS: launch_dn(std::integral_constant<int, kShortMmaIQ3XXS>{}); break;
        case kShortMmaIQ3S:   launch_dn(std::integral_constant<int, kShortMmaIQ3S>{}); break;
        case kShortMmaIQ4XS:  launch_dn(std::integral_constant<int, kShortMmaIQ4XS>{}); break;
        default:
            return 0;
    }

    const bool run_cold_ef =
        ef.dec_cold_ef_gemv && hot_only &&
        (a.gu_type == kShortMmaQ4K || a.gu_type == kShortMmaIQ4XS) &&
        (a.d_type == kShortMmaQ4K || a.d_type == kShortMmaIQ4XS);
    if (run_cold_ef) {
        const int cgu_max_work = static_cast<int>(a.cap_groups) * m_tiles_gu;
        const int cgu_grid = (cgu_max_work < sms * 4) ? cgu_max_work : (sms * 4);
        const int m_tiles_cdn = static_cast<int>(a.n_embd >> 4);
        const int cdn_max_work = static_cast<int>(a.cap_groups) * m_tiles_cdn;
        const int cdn_grid = (cdn_max_work < sms * 4) ? cdn_max_work : (sms * 4);

        if (a.gu_type == kShortMmaQ4K) {
            short_mma_cold_ef_gu_kernel<kShortMmaQ4K><<<static_cast<unsigned>(cgu_grid), 128u, 0, s>>>(
                a.grp_ptr, a.grp_start, a.ent_tok, total_ncold, cold_grp_idx, X,
                a.gu_row_bytes, a.up_off, static_cast<int>(a.n_embd), static_cast<int>(a.n_ff), hq);
        } else {
            short_mma_cold_ef_gu_kernel<kShortMmaIQ4XS><<<static_cast<unsigned>(cgu_grid), 128u, 0, s>>>(
                a.grp_ptr, a.grp_start, a.ent_tok, total_ncold, cold_grp_idx, X,
                a.gu_row_bytes, a.up_off, static_cast<int>(a.n_embd), static_cast<int>(a.n_ff), hq);
        }
        if (a.d_type == kShortMmaQ4K) {
            short_mma_cold_ef_down_kernel<kShortMmaQ4K><<<static_cast<unsigned>(cdn_grid), 128u, 0, s>>>(
                a.grp_ptr, a.grp_start, a.ent_dst, total_ncold, cold_grp_idx, hq,
                a.d_row_bytes, a.down_off, static_cast<int>(a.n_embd), static_cast<int>(a.n_ff), a.out);
        } else {
            short_mma_cold_ef_down_kernel<kShortMmaIQ4XS><<<static_cast<unsigned>(cdn_grid), 128u, 0, s>>>(
                a.grp_ptr, a.grp_start, a.ent_dst, total_ncold, cold_grp_idx, hq,
                a.d_row_bytes, a.down_off, static_cast<int>(a.n_embd), static_cast<int>(a.n_ff), a.out);
        }
        if (cudaGetLastError() != cudaSuccess) return 0;
        return 1;
    }

    if (cudaGetLastError() != cudaSuccess) return 0;
    return hot_only ? 3 : 1;
}

}  // namespace strata::agx::cuda
