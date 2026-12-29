// src/agx/cuda/moe_prefill_ws_agx.cu - 2P/8C (320T, BM=64, BN=64, BK=256) Warp-Specialized
// INT8 Tensor Core MoE Prefill Sidecar for ALL 40/40 layers (IQ4_XS, Q4_K, Q3_K, Q2_K) on
// sm_86 & sm_89 (`STRATA_PF_MOE_WS=1`, default 0 = OFF).
//
// Forked strictly from `moe_prefill_kscalar_v3_agx.cu` (never reuses kscalar_v3 mode 2/3):
//   - 320 threads = 2 Producer warps (Warps 0..1, 64T) + 8 Consumer warps (Warps 2..9, 4W x 2T):
//       * Producers execute 16B coalesced plain cp.async.cg/ca (ZERO .L2::cache_hint!) into
//         1-stage W_raw[1][64][kWRowStride] + 3-stage XOR-swizzled A_q[3][64][64] & A_m[3][64],
//         run optional non-16B boundary fixup, unpack weights into 3-stage XOR-swizzled
//         W_u8[3][64][64] + compact 8B W_meta[3][64] (0.0-ULP lossless), and compute Q2_K s16[4].
//       * Consumers run pure zero-conflict ldmatrix.x4 + back-to-back IMMA.16832 + exact 0-ULP FMA
//         using kscalar_v3's 16-reg acc[4][4] & epilogue (ZERO __syncthreads() inside K-loop!).
//   - Exact SMEM <= 42.5 KiB (0 static SMEM, guaranteed >= 2 CTAs/SM on sm_89 & sm_86, fail-closed):
//       * IQ4_XS: 40,992 B | Q4_K: 42,528 B | Q3_K: 40,992 B | Q2_K: 39,456 B
//   - Deadlock-free Named Barriers (bar 0..7) across persistent work tiles:
//       * bar 0: __syncthreads() ONLY for prefix-sum init and epilogue union.
//       * bar 1..3 (FULL[0..2],  320T): Producers bar.arrive, Consumers bar.sync.
//       * bar 4..6 (EMPTY[0..2], 320T): Consumers predicate-fenced bar.arrive ONLY when s+3 < kNSteps;
//         Producers bar.sync ONLY when next_s >= 3 (exact 1:1 count per tile, 0 dangling arrivals!).
//       * bar 7 (PROD_ONLY, 64T): syncs Producer Warps 0..1 around 1-stage W_raw[0].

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

constexpr int kWsEmbd         = static_cast<int>(strata::core::kCompiledGeometry.n_embd);  // 2048
constexpr int kWsFF           = static_cast<int>(strata::core::kCompiledGeometry.n_ff);    // 512
constexpr int kWsBatchCap     = 512;
constexpr int kWsActBlockB    = 80;
constexpr int kWsThreads      = 320;
constexpr int kWsProdThreads  = 64;
constexpr int kWsMagicI       = 0x4B400000;
constexpr float kWsMagicF     = 12582912.0f;

constexpr int kWsT_Q2_K   = static_cast<int>(strata::quant::Type::Q2_K);    // 10
constexpr int kWsT_Q3_K   = static_cast<int>(strata::quant::Type::Q3_K);    // 11
constexpr int kWsT_Q4_K   = static_cast<int>(strata::quant::Type::Q4_K);    // 12
constexpr int kWsT_IQ4_XS = static_cast<int>(strata::quant::Type::IQ4_XS);  // 23

static_assert(sizeof(block_iq4_xs) == 136 && sizeof(block_q4_K) == 144 &&
              sizeof(block_q3_K) == 110 && sizeof(block_q2_K) == 84,
              "moe_prefill_ws expects 136B IQ4_XS, 144B Q4_K, 110B Q3_K, 84B Q2_K");

struct alignas(16) WsBlobBatch {
    int e0 = 0;
    int e1 = 0;
    const uint8_t* blob[kWsBatchCap] = {};
};

struct WsGeomParam {
    size_t gu_row   = 0;
    size_t d_row    = 0;
    size_t up_off   = 0;
    size_t down_off = 0;
};

__host__ __device__ constexpr bool ws_type_ok(int t) {
    return t == kWsT_IQ4_XS || t == kWsT_Q4_K || t == kWsT_Q3_K || t == kWsT_Q2_K;
}

template <int WT>
__host__ __device__ constexpr size_t ws_block_bytes() {
    if constexpr (WT == kWsT_IQ4_XS) return 136u;
    else if constexpr (WT == kWsT_Q4_K) return 144u;
    else if constexpr (WT == kWsT_Q3_K) return 110u;
    else return 84u;  // kWsT_Q2_K
}

template <int WT>
__host__ __device__ constexpr size_t ws_w_row_load_bytes() {
    if constexpr (WT == kWsT_IQ4_XS || WT == kWsT_Q4_K) return 144u;  // 9 x 16B
    else if constexpr (WT == kWsT_Q3_K) return 128u;                  // 8 x 16B
    else return 96u;                                                  // 6 x 16B
}

template <int WT>
__host__ __device__ constexpr size_t ws_w_row_stride() {
    if constexpr (WT == kWsT_Q2_K) return 96u;
    else return 144u;  // Conflict-free stride for IQ4_XS, Q4_K, Q3_K
}

template <int WT>
__host__ __device__ constexpr size_t ws_am_elem_bytes() {
    return (WT == kWsT_IQ4_XS || WT == kWsT_Q3_K) ? 8u : 16u;
}

template <int WT>
__host__ __device__ constexpr size_t ws_smem_bytes() {
    constexpr size_t w_raw_b  = 1u * 64u * ws_w_row_stride<WT>();     //  9,216 /  9,216 /  9,216 /  6,144 B
    constexpr size_t w_u8_b   = 3u * 64u * 64u;                       // 12,288 B
    constexpr size_t a_q_b    = 3u * 64u * 64u;                       // 12,288 B
    constexpr size_t a_m_b    = 3u * 64u * ws_am_elem_bytes<WT>();    //  1,536 /  3,072 /  1,536 /  3,072 B
    constexpr size_t w_meta_b = 3u * 64u * 8u;                        //  1,536 B (8B uint2/float2 per row)
    constexpr size_t ps_one   = (((kWsBatchCap + 1u) * sizeof(int32_t)) + 15u) & ~size_t(15u);  // 2,064 B
    constexpr size_t ps_b     = 2u * ps_one;                          //  4,128 B
    return w_raw_b + w_u8_b + a_q_b + a_m_b + w_meta_b + ps_b;        // 40,992 / 42,528 / 40,992 / 39,456 B
}

static_assert(ws_smem_bytes<kWsT_IQ4_XS>() == 40992u, "IQ4_XS SMEM must equal 40,992 B");
static_assert(ws_smem_bytes<kWsT_Q4_K>()   == 42528u, "Q4_K SMEM must equal 42,528 B");
static_assert(ws_smem_bytes<kWsT_Q3_K>()   == 40992u, "Q3_K SMEM must equal 40,992 B");
static_assert(ws_smem_bytes<kWsT_Q2_K>()   == 39456u, "Q2_K SMEM must equal 39,456 B");
static_assert(ws_smem_bytes<kWsT_Q4_K>()   <= 43520u, "WS MoE SMEM must stay <= 42.5 KiB");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

__device__ __forceinline__ int ws_fresh_tid() {
    int t = threadIdx.x;
    asm("" : "+r"(t));
    return t;
}

__device__ __forceinline__ float ws_half_at(uint32_t bits) {
    return __half2float(__ushort_as_half(static_cast<uint16_t>(bits)));
}

__device__ __forceinline__ float ws_dotf(int d) {
    return __int_as_float(d) - kWsMagicF;
}

__device__ __forceinline__ uint32_t ws_lds_u16(const uint8_t* p) {
    return static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(p));
}

__device__ __forceinline__ uint32_t ws_lds_u32_al2(const uint8_t* p, bool al4) {
    if (al4) {
        return *reinterpret_cast<const uint32_t*>(p);
    }
    return ws_lds_u16(p) | (ws_lds_u16(p + 2) << 16);
}

// Plain cp.async without cache_hint (avoids Trap #2 CUDA 715 illegal instruction).
__device__ __forceinline__ void ws_cp16_cg(void* dst_smem, const void* src_glob, int z_bytes) {
    const uint32_t sm = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(sm), "l"(src_glob), "r"(z_bytes) : "memory");
}

__device__ __forceinline__ void ws_cp16_ca(void* dst_smem, const void* src_glob, int z_bytes) {
    const uint32_t sm = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(sm), "l"(src_glob), "r"(z_bytes) : "memory");
}

__device__ __forceinline__ void ws_cp8_ca(void* dst_smem, const void* src_glob, int z_bytes) {
    const uint32_t sm = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
                 :: "r"(sm), "l"(src_glob), "r"(z_bytes) : "memory");
}

__device__ __forceinline__ void ws_cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void ws_cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

template <int BAR_ID, int THREADS>
__device__ __forceinline__ void ws_bar_arrive() {
    asm volatile("bar.arrive %0, %1;\n" :: "n"(BAR_ID), "n"(THREADS) : "memory");
}

template <int BAR_ID, int THREADS>
__device__ __forceinline__ void ws_bar_sync() {
    asm volatile("bar.sync %0, %1;\n" :: "n"(BAR_ID), "n"(THREADS) : "memory");
}

// Predicate-fenced bar.arrive preventing ptxas from hoisting BAR.ARV above LDSM/IMMA/FFMA.
template <int BAR_ID, int THREADS>
__device__ __forceinline__ void ws_bar_arrive_retire(unsigned dep_mask) {
    asm volatile(
        "{\n\t"
        ".reg .pred %%p_ret;\n\t"
        "setp.ne.u32 %%p_ret, %0, 0;\n\t"
        "@%%p_ret  bar.arrive %1, %2;\n\t"
        "@!%%p_ret bar.arrive %1, %2;\n\t"
        "}\n"
        :: "r"(dep_mask), "n"(BAR_ID), "n"(THREADS)
        : "memory");
}

__device__ __forceinline__ void ws_bar_arrive_full(int slot) {
    if (slot == 0)      ws_bar_arrive<1, kWsThreads>();
    else if (slot == 1) ws_bar_arrive<2, kWsThreads>();
    else                ws_bar_arrive<3, kWsThreads>();
}

__device__ __forceinline__ void ws_bar_sync_full(int slot) {
    if (slot == 0)      ws_bar_sync<1, kWsThreads>();
    else if (slot == 1) ws_bar_sync<2, kWsThreads>();
    else                ws_bar_sync<3, kWsThreads>();
}

__device__ __forceinline__ void ws_bar_arrive_empty_retire(int slot, unsigned dep_mask) {
    if (slot == 0)      ws_bar_arrive_retire<4, kWsThreads>(dep_mask);
    else if (slot == 1) ws_bar_arrive_retire<5, kWsThreads>(dep_mask);
    else                ws_bar_arrive_retire<6, kWsThreads>(dep_mask);
}

__device__ __forceinline__ void ws_bar_sync_empty(int slot) {
    if (slot == 0)      ws_bar_sync<4, kWsThreads>();
    else if (slot == 1) ws_bar_sync<5, kWsThreads>();
    else                ws_bar_sync<6, kWsThreads>();
}

__device__ __forceinline__ void ws_bar_sync_prod() {
    ws_bar_sync<7, kWsProdThreads>();
}

__device__ __forceinline__ void ws_ldsm4(uint32_t (&r)[4], const void* smem_ptr) {
    const uint32_t sm = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(sm) : "memory");
}

__device__ __forceinline__ void ws_mma32_s8_s8(int (&d)[4], const uint32_t (&a)[4],
                                               uint32_t b0, uint32_t b1, int magic_i) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
          "r"(magic_i), "r"(magic_i), "r"(magic_i), "r"(magic_i));
}

__device__ __forceinline__ void ws_mma32_u8_s8(int (&d)[4], const uint32_t (&a)[4],
                                               uint32_t b0, uint32_t b1, int magic_i) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
          "r"(magic_i), "r"(magic_i), "r"(magic_i), "r"(magic_i));
}

__device__ __forceinline__ uint32_t ws_lop3_mux(uint32_t a, uint32_t b, uint32_t mask) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xE4;\n" : "=r"(d) : "r"(a), "r"(b), "r"(mask));
    return d;
}

__device__ __forceinline__ uint32_t ws_lop3_or_and(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xF8;\n" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ uint32_t ws_lop3_and_or(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;\n" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

// Exact 4-lane signed int8 fold for Q3_K: -s * (r4 - 4) in [-128, +124] (0 int8 overflow).
__device__ __forceinline__ uint32_t ws_fold3_u32(uint32_t r4, int s) {
    const uint32_t a = static_cast<uint32_t>(s < 0 ? -s : s);
    const uint32_t flip = s < 0 ? 0u : 0x07070707u;
    const uint32_t bias = 0x01010101u * (128u - (s < 0 ? 4u : 3u) * a);
    return (((r4 ^ flip) * a) + bias) ^ 0x80808080u;
}

__device__ __forceinline__ void ws_q3k_scale_pair_regs(uint32_t s0, uint32_t s1, uint32_t s2,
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

// 13-op dual-half 16-entry signed-int8 kvalues_iq4nl LUT unpack (exact match with kscalar_v3).
__device__ __forceinline__ void ws_iq4nl_lookup_pair(uint32_t q4, uint32_t& lo_out, uint32_t& hi_out) {
    constexpr uint32_t kKv0 = 0xBFAD9881u;  // {-127, -104, -83, -65}
    constexpr uint32_t kKv1 = 0xF6EADDCFu;  // { -49,  -35, -22, -10}
    constexpr uint32_t kKv2 = 0x26190D01u;  // {  +1,  +13, +25, +38}
    constexpr uint32_t kKv3 = 0x71594535u;  // { +53,  +69, +89,+113}
    const uint32_t s4 = q4 >> 4;
    const uint32_t s8 = q4 >> 8;
    const uint32_t t0 = ws_lop3_mux(q4, s4, 0x0F0F0F0Fu);
    const uint32_t t1 = ws_lop3_mux(s4, s8, 0x0F0F0F0Fu);
    const uint32_t nib01 = __byte_perm(t0, t1, 0x6420u);
    const uint32_t idx01 = nib01 & 0x77777777u;
    const uint32_t sel01 = ws_lop3_and_or(nib01 >> 1, 0x44444444u, 0x32103210u);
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

__device__ __forceinline__ void ws_q4k_scale_min(uint32_t s0, uint32_t s1, uint32_t s2,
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
struct WsProdQ3Cache {};

template <>
struct WsProdQ3Cache<kWsT_Q3_K> {
    float    neg_d = 0.0f;
    uint32_t s0 = 0u, s1 = 0u, s2 = 0u;
    uint32_t h[8] = {};
    uint32_t q[8] = {};
};

#endif  // __CUDA_ARCH__ >= 800

template <int WT, bool GU, bool DM16 = false>
__global__ void __launch_bounds__(kWsThreads, 2)
moe_prefill_ws_kernel(const __grid_constant__ WsBlobBatch b,
                      WsGeomParam g,
                      const int32_t* __restrict__ off,
                      const uint8_t* __restrict__ act_in,
                      const int32_t* __restrict__ src,
                      uint8_t* __restrict__ out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(ws_type_ok(WT), "moe_prefill_ws supports IQ4_XS, Q4_K, Q3_K, and Q2_K");
    constexpr int kRowsK         = GU ? kWsEmbd : kWsFF;
    constexpr int kNSB           = kRowsK / 256;                     // 8 (GU) or 2 (Down)
    constexpr int kNSteps        = kRowsK / 64;                      // 32 (GU) or 8 (Down)
    constexpr int kNFB           = GU ? (kWsFF / 32) : (kWsEmbd / 64);  // 16 (GU) or 32 (Down)
    constexpr int kNFBShift      = GU ? 4 : 5;
    static_assert((1 << kNFBShift) == kNFB, "kNFB must be power-of-2 (16 or 32)");
    static_assert(kNSteps >= 8, "3-stage pipeline assumes kNSteps >= 3");

    constexpr size_t kBS         = ws_block_bytes<WT>();
    constexpr size_t kWRowLoadB  = ws_w_row_load_bytes<WT>();        // 144 / 144 / 128 / 96 B
    constexpr size_t kWRowStride = ws_w_row_stride<WT>();            // 144 / 144 / 144 / 96 B
    constexpr int kWSegs         = static_cast<int>(kWRowLoadB / 16u);  // 9 / 9 / 8 / 6
    constexpr size_t kWRawB      = 1u * 64u * kWRowStride;           // 1-stage W_raw!
    constexpr size_t kWu8StageB  = 64u * 64u;                        // 4,096 B
    constexpr size_t kWu8B       = 3u * kWu8StageB;                  // 12,288 B
    constexpr size_t kAqStageB   = 64u * 64u;                        // 4,096 B
    constexpr size_t kAqB        = 3u * kAqStageB;                   // 12,288 B
    constexpr size_t kAmElem     = ws_am_elem_bytes<WT>();           // 8 or 16 B
    constexpr size_t kAmStageB   = 64u * kAmElem;                    // 512 or 1,024 B
    constexpr size_t kAmB        = 3u * kAmStageB;                   // 1,536 or 3,072 B
    constexpr size_t kWmStageB   = 64u * 8u;                         // 512 B (8B/row)
    constexpr size_t kWmB        = 3u * kWmStageB;                   // 1,536 B
    constexpr size_t kPsOneB     = (((kWsBatchCap + 1u) * sizeof(int32_t)) + 15u) & ~size_t(15u);
    static_assert(64u * 68u * sizeof(float) <= kWRawB + kWu8B + kAqB + kAmB + kWmB,
                  "Down epilogue ep_d[64][68] must not overlap pair_ps");

    extern __shared__ __align__(16) uint8_t smem[];
    constexpr size_t kOffWu8     = kWRawB;
    constexpr size_t kOffAq      = kOffWu8 + kWu8B;
    constexpr size_t kOffAm      = kOffAq  + kAqB;
    constexpr size_t kOffWm      = kOffAm  + kAmB;
    constexpr size_t kOffPsHeavy = kOffWm  + kWmB;
    constexpr size_t kOffPsTiny  = kOffPsHeavy + kPsOneB;
    int32_t* const pair_ps_heavy = reinterpret_cast<int32_t*>(smem + kOffPsHeavy);
    int32_t* const pair_ps_tiny  = reinterpret_cast<int32_t*>(smem + kOffPsTiny);

    const int n_exp = b.e1 - b.e0;
    const int tid0  = ws_fresh_tid();
    const int warp0 = __shfl_sync(0xFFFFFFFFu, tid0 >> 5, 0);  // 0..9 (UR uniform)
    const int lane0 = tid0 & 31;

    // Heaviest-first 2-bucket per-expert 64-token tile prefix sums in SMEM (identical to kscalar_v3).
    // Active threads: tid0 < 256 (Warps 0..7); Warps 8..9 participate in every __syncthreads() cleanly.
    {
        int32_t* const s_wt = reinterpret_cast<int32_t*>(smem);
        if (tid0 == 0) {
            pair_ps_heavy[0] = 0;
            pair_ps_tiny[0]  = 0;
        }
        int32_t base_h = 0;
        int32_t base_t = 0;
        for (int blk0 = 0; blk0 < n_exp; blk0 += 256) {
            int32_t ph = 0, pt = 0;
            const int e = blk0 + tid0;
            if (tid0 < 256) {
                const int32_t cnt = (e < n_exp) ? (off[b.e0 + e + 1] - off[b.e0 + e]) : 0;
                const int32_t vh  = (cnt > 0) ? ((cnt + 31) >> 6) : 0;
                const int32_t vt  = (cnt > 0 && ((cnt - 1) & 63) < 32) ? 1 : 0;
                ph = vh;
                pt = vt;
#pragma unroll
                for (int d = 1; d < 32; d <<= 1) {
                    const int32_t uh = __shfl_up_sync(0xFFFFFFFFu, ph, d);
                    const int32_t ut = __shfl_up_sync(0xFFFFFFFFu, pt, d);
                    if (lane0 >= d) { ph += uh; pt += ut; }
                }
                if (lane0 == 31) {
                    s_wt[warp0]     = ph;
                    s_wt[8 + warp0] = pt;
                }
            }
            __syncthreads();
            if (warp0 == 0) {
                const int32_t wth = (lane0 < 8) ? s_wt[lane0] : 0;
                const int32_t wtt = (lane0 < 8) ? s_wt[8 + lane0] : 0;
                int32_t wph = wth;
                int32_t wpt = wtt;
#pragma unroll
                for (int d = 1; d < 8; d <<= 1) {
                    const int32_t uh = __shfl_up_sync(0xFFFFFFFFu, wph, d);
                    const int32_t ut = __shfl_up_sync(0xFFFFFFFFu, wpt, d);
                    if (lane0 >= d) { wph += uh; wpt += ut; }
                }
                if (lane0 < 8) {
                    s_wt[lane0]     = wph - wth;
                    s_wt[8 + lane0] = wpt - wtt;
                }
            }
            __syncthreads();
            if (tid0 < 256 && e < n_exp) {
                pair_ps_heavy[e + 1] = base_h + ph + s_wt[warp0];
                pair_ps_tiny[e + 1]  = base_t + pt + s_wt[8 + warp0];
            }
            __syncthreads();
            const int end_i = min(blk0 + 256, n_exp);
            base_h = pair_ps_heavy[end_i];
            base_t = pair_ps_tiny[end_i];
        }
    }
    const int total_heavy      = pair_ps_heavy[n_exp];
    const int total_pair_tiles = total_heavy + pair_ps_tiny[n_exp];
    const int total_work       = total_pair_tiles << kNFBShift;
    if (total_work <= 0) return;

    int magic_i = kWsMagicI;
    asm("" : "+r"(magic_i));

    const bool is_producer = (warp0 < 2);

    // Precomputed Consumer indices (Warps 2..9 -> c_warp 0..7 = 4W x 2T).
    const int c_warp = is_producer ? 0 : (warp0 - 2);
    const int ww     = c_warp & 3;               // 0..3 (16 weight rows/warp)
    const int tw     = c_warp >> 2;              // 0..1 (32 token rows/warp)
    const int g_m    = lane0 >> 2;               // 0..7
    const int tig_m  = lane0 & 3;                // 0..3
    const int lm     = lane0 >> 3;               // 0..3
    const int l8     = lane0 & 7;                // 0..7
    const int sw8    = l8 >> 1;                  // 0..3
    uint32_t w_off0_u32 = static_cast<uint32_t>((ww * 16 + 8 * (lm & 1) + l8) * 64 + 16 * ((lm >> 1) ^ sw8));
    uint32_t b_off0_u32 = static_cast<uint32_t>((tw * 32 +  0 + 8 * (lm >> 1) + l8) * 64 + 16 * ((lm & 1) ^ sw8));
    uint32_t b_off1_u32 = static_cast<uint32_t>((tw * 32 + 16 + 8 * (lm >> 1) + l8) * 64 + 16 * ((lm & 1) ^ sw8));
    asm("" : "+r"(w_off0_u32));
    asm("" : "+r"(b_off0_u32));
    asm("" : "+r"(b_off1_u32));
    const int tr0 = tw * 32 + 2 * tig_m;

    for (int work = static_cast<int>(blockIdx.x); work < total_work; work += static_cast<int>(gridDim.x)) {
        const int pair_tile = work >> kNFBShift;
        const int fb        = work & (kNFB - 1);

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

        float acc[4][4];
        if (!is_producer) {
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                acc[n][0] = 0.0f; acc[n][1] = 0.0f; acc[n][2] = 0.0f; acc[n][3] = 0.0f;
            }
        }

        const bool tok_active = (tw * 32) < nrows;

        if (is_producer) {
            // =========================================================================
            // PRODUCER WARPS (Warps 0..1, 64 threads):
            //   - 16B coalesced plain cp.async.cg/ca (ZERO .L2::cache_hint)
            //   - 1-stage W_raw[0] + 3-stage W_u8[0..2] / W_meta[0..2] / A_q[0..2] / A_m[0..2]
            //   - Exact 1:1 thread-to-row unpack (sr = p_tid in 0..63), 0 bank conflicts
            // =========================================================================
            const int p_tid = tid0;  // 0..63
            const uint8_t* const blob = b.blob[e];
            const uintptr_t blob_u = reinterpret_cast<uintptr_t>(blob);
            const uintptr_t safe_mat_lo = GU ? blob_u : (blob_u + g.down_off);
            const uintptr_t safe16 = (safe_mat_lo + 15u) & ~uintptr_t(15);

            // Cache 4 activation source row IDs in scalar registers (0 src[] LDGs, 0 stack frame!).
            const int r_act0 = p_tid >> 2;   // 0..15
            const int c_act  = p_tid & 3;    // 0..3
            auto fetch_arow = [&](int r) -> int {
                return (r < nrows) ? (GU ? __ldg(src + row0 + r) : (row0 + r)) : -1;
            };
            const int arow0 = fetch_arow( 0 + r_act0);
            const int arow1 = fetch_arow(16 + r_act0);
            const int arow2 = fetch_arow(32 + r_act0);
            const int arow3 = fetch_arow(48 + r_act0);

            // Precompute this producer thread's unpack weight-row base pointer (sr = p_tid).
            uintptr_t rp_sr;
            if constexpr (GU) {
                const int is_up   = (p_tid >> 3) & 1;
                const int local_f = (p_tid >> 4) * 8 + (p_tid & 7);
                const uintptr_t m_lo = is_up ? (blob_u + g.up_off) : blob_u;
                rp_sr = m_lo + static_cast<size_t>(fb * 32 + local_f) * g.gu_row;
            } else {
                rp_sr = blob_u + g.down_off + static_cast<size_t>(fb * 64 + p_tid) * g.d_row;
            }
            const int sw_sr = (p_tid >> 1) & 3;

            uint8_t (*const sw)[kWRowStride] = reinterpret_cast<uint8_t (*)[kWRowStride]>(smem);

            auto load_w_raw_sb = [&](int sb) {
                // Exact 64 * kWSegs chunks across 64 threads -> kWSegs passes, coalesced 16B cp.async.cg.
                // #pragma unroll 1 keeps Producer peak registers well below 96 -> 0 B spills on sm_86/sm_89!
#pragma unroll 1
                for (int iter = 0; iter < kWSegs; ++iter) {
                    const int idx = p_tid + iter * kWsProdThreads;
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
                        const int is_up   = (sr >> 3) & 1;
                        const int local_f = (sr >> 4) * 8 + (sr & 7);
                        mat_lo = is_up ? (blob_u + g.up_off) : blob_u;
                        mat_hi = mat_lo + static_cast<size_t>(kWsFF) * g.gu_row;
                        rp     = mat_lo + static_cast<size_t>(fb * 32 + local_f) * g.gu_row;
                    } else {
                        mat_lo = blob_u + g.down_off;
                        mat_hi = mat_lo + static_cast<size_t>(kWsEmbd) * g.d_row;
                        rp     = mat_lo + static_cast<size_t>(fb * 64 + sr) * g.d_row;
                    }
                    const uintptr_t bp    = rp + static_cast<size_t>(sb) * kBS;
                    const uintptr_t bp_al = bp & ~uintptr_t(15);
                    const uintptr_t addr  = bp_al + static_cast<size_t>(seg) * 16u;
                    const bool full16 = (addr >= mat_lo) && (addr + 16u <= mat_hi);
                    ws_cp16_cg(&sw[sr][seg * 16],
                               reinterpret_cast<const void*>(full16 ? addr : safe16),
                               full16 ? 16 : 0);
                }
            };

            auto fixup_w_raw_edge = [&](int sb) {
                if constexpr (WT != kWsT_Q4_K) {
                    const uintptr_t mat_align = (blob_u | static_cast<uintptr_t>(g.up_off) |
                                                 static_cast<uintptr_t>(g.down_off) |
                                                 (static_cast<uintptr_t>(kWsFF) * g.gu_row) |
                                                 (static_cast<uintptr_t>(kWsEmbd) * g.d_row)) & 15u;
                    if (__builtin_expect(mat_align != 0u, 0)) {
#pragma unroll 1
                        for (int iter = 0; iter < kWSegs; ++iter) {
                            const int idx = p_tid + iter * kWsProdThreads;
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
                                const int is_up   = (sr >> 3) & 1;
                                const int local_f = (sr >> 4) * 8 + (sr & 7);
                                mat_lo = is_up ? (blob_u + g.up_off) : blob_u;
                                mat_hi = mat_lo + static_cast<size_t>(kWsFF) * g.gu_row;
                                rp     = mat_lo + static_cast<size_t>(fb * 32 + local_f) * g.gu_row;
                            } else {
                                mat_lo = blob_u + g.down_off;
                                mat_hi = mat_lo + static_cast<size_t>(kWsEmbd) * g.d_row;
                                rp     = mat_lo + static_cast<size_t>(fb * 64 + sr) * g.d_row;
                            }
                            const uintptr_t bp    = rp + static_cast<size_t>(sb) * kBS;
                            const uintptr_t bp_al = bp & ~uintptr_t(15);
                            const uintptr_t addr  = bp_al + static_cast<size_t>(seg) * 16u;
                            if (addr < mat_lo || addr + 16u > mat_hi) {
                                const uintptr_t c_lo = addr > bp ? addr : bp;
                                const uintptr_t c_hi = (addr + 16u) < (bp + kBS) ? (addr + 16u) : (bp + kBS);
                                for (uintptr_t p = c_lo; p < c_hi; ++p) {
                                    sw[sr][static_cast<int>(p - bp_al)] = *reinterpret_cast<const uint8_t*>(p);
                                }
                            }
                        }
                        ws_bar_sync_prod();
                    }
                }
            };

            auto load_act_step = [&](int s_step, int slot) {
                constexpr size_t kActRowBytes = static_cast<size_t>(kNSteps) * static_cast<size_t>(kWsActBlockB);
                uint8_t* const aq_slot = smem + kOffAq + static_cast<size_t>(slot) * kAqStageB;
                uint8_t* const am_slot = smem + kOffAm + static_cast<size_t>(slot) * kAmStageB;
                auto do_row = [&](int r, int arow) {
                    const int sw_c = c_act ^ ((r >> 1) & 3);
                    const bool ok  = (arow >= 0);
                    uint8_t* const dst_q = aq_slot + static_cast<size_t>(r) * 64u + static_cast<size_t>(sw_c) * 16u;
                    const uint8_t* const blk_p = ok
                        ? (act_in + static_cast<size_t>(arow) * kActRowBytes +
                           static_cast<size_t>(s_step) * static_cast<size_t>(kWsActBlockB))
                        : act_in;
                    ws_cp16_ca(dst_q, ok ? (blk_p + static_cast<size_t>(c_act) * 16u) : act_in, ok ? 16 : 0);
                    if (c_act == 0) {
                        uint8_t* const dst_m = am_slot + static_cast<size_t>(r) * kAmElem;
                        const uint8_t* const src_m = ok ? (blk_p + 64u) : act_in;
                        if constexpr (WT == kWsT_Q4_K) {
                            ws_cp16_ca(dst_m, src_m, ok ? 16 : 0);
                        } else {
                            ws_cp8_ca(dst_m, src_m, ok ? 8 : 0);
                        }
                    }
                };
                do_row( 0 + r_act0, arow0);
                do_row(16 + r_act0, arow1);
                do_row(32 + r_act0, arow2);
                do_row(48 + r_act0, arow3);
            };

            // Prologue: issue Group 0 = W_raw(0) + A(0) into initially empty slot 0.
            load_w_raw_sb(0);
            load_act_step(0, 0);
            ws_cp_commit();

            WsProdQ3Cache<WT> q3p{};
            int slot = 0;

#pragma unroll 1
            for (int s = 0; s < kNSteps; ++s) {
                const int sb  = s >> 2;
                const int j64 = s & 3;

                if (j64 == 0) {
                    if (sb == 0) {
                        ws_cp_wait<0>();
                    } else {
                        // W_raw(sb) was committed before A(s); keep A(s) in flight while unpacking!
                        ws_cp_wait<1>();
                    }
                    ws_bar_sync_prod();
                    fixup_w_raw_edge(sb);
                }

                // Unpack W_raw(sb), j64 -> W_u8[slot][p_tid] + W_meta[slot][p_tid] (overlaps A(s) DMA!).
                {
                    const int off_sr = (WT == kWsT_Q4_K) ? 0
                        : static_cast<int>((rp_sr + static_cast<size_t>(sb) * kBS) & 15u);
                    const uint8_t* const blk = &sw[p_tid][off_sr];
                    uint8_t* const wu_row = smem + kOffWu8 + static_cast<size_t>(slot) * kWu8StageB +
                                            static_cast<size_t>(p_tid) * 64u;
                    uint8_t* const wm_dst = smem + kOffWm + static_cast<size_t>(slot) * kWmStageB +
                                            static_cast<size_t>(p_tid) * 8u;

                    if constexpr (WT == kWsT_IQ4_XS) {
                        const uint16_t* const h16 = reinterpret_cast<const uint16_t*>(blk);
                        const float d = ws_half_at(h16[0]);
                        const uint32_t sh = h16[1];
                        const uint32_t sl = static_cast<uint32_t>(h16[2]) | (static_cast<uint32_t>(h16[3]) << 16);
                        float sa_pair[2];
#pragma unroll
                        for (int H = 0; H < 2; ++H) {
                            const int js = 2 * j64 + H;
                            const uint32_t* const qp = reinterpret_cast<const uint32_t*>(blk + 8 + js * 16);
                            uint4 w_lo, w_hi;
                            ws_iq4nl_lookup_pair(qp[0], w_lo.x, w_hi.x);
                            ws_iq4nl_lookup_pair(qp[1], w_lo.y, w_hi.y);
                            ws_iq4nl_lookup_pair(qp[2], w_lo.z, w_hi.z);
                            ws_iq4nl_lookup_pair(qp[3], w_lo.w, w_hi.w);
                            *reinterpret_cast<uint4*>(wu_row + static_cast<size_t>((2 * H + 0) ^ sw_sr) * 16u) = w_lo;
                            *reinterpret_cast<uint4*>(wu_row + static_cast<size_t>((2 * H + 1) ^ sw_sr) * 16u) = w_hi;
                            const int ls = static_cast<int>(((sl >> (4 * js)) & 0xFu) |
                                                            (((sh >> (2 * js)) & 0x3u) << 4)) - 32;
                            sa_pair[H] = d * static_cast<float>(ls);
                        }
                        *reinterpret_cast<float2*>(wm_dst) = make_float2(sa_pair[0], sa_pair[1]);
                    } else if constexpr (WT == kWsT_Q4_K) {
                        const uint32_t* const h32 = reinterpret_cast<const uint32_t*>(blk);
                        const uint32_t ddm = h32[0];
                        const uint32_t s0 = h32[1], s1 = h32[2], s2 = h32[3];
                        uint32_t sc0, mn0, sc1, mn1;
                        ws_q4k_scale_min(s0, s1, s2, 2 * j64 + 0, sc0, mn0);
                        ws_q4k_scale_min(s0, s1, s2, 2 * j64 + 1, sc1, mn1);
                        const uint32_t packed_sm =
                            (sc0 & 0xFFu) | ((mn0 & 0xFFu) << 8) | ((sc1 & 0xFFu) << 16) | ((mn1 & 0xFFu) << 24);
                        *reinterpret_cast<uint2*>(wm_dst) = make_uint2(ddm, packed_sm);

                        const uint4 v0 = *reinterpret_cast<const uint4*>(blk + 16 + j64 * 32);
                        const uint4 v1 = *reinterpret_cast<const uint4*>(blk + 16 + j64 * 32 + 16);
                        const uint4 lo0 = make_uint4(v0.x & 0x0F0F0F0Fu, v0.y & 0x0F0F0F0Fu,
                                                     v0.z & 0x0F0F0F0Fu, v0.w & 0x0F0F0F0Fu);
                        const uint4 lo1 = make_uint4(v1.x & 0x0F0F0F0Fu, v1.y & 0x0F0F0F0Fu,
                                                     v1.z & 0x0F0F0F0Fu, v1.w & 0x0F0F0F0Fu);
                        const uint4 hi0 = make_uint4(v0.x & 0xF0F0F0F0u, v0.y & 0xF0F0F0F0u,
                                                     v0.z & 0xF0F0F0F0u, v0.w & 0xF0F0F0F0u);
                        const uint4 hi1 = make_uint4(v1.x & 0xF0F0F0F0u, v1.y & 0xF0F0F0F0u,
                                                     v1.z & 0xF0F0F0F0u, v1.w & 0xF0F0F0F0u);
                        *reinterpret_cast<uint4*>(wu_row + static_cast<size_t>(0 ^ sw_sr) * 16u) = lo0;
                        *reinterpret_cast<uint4*>(wu_row + static_cast<size_t>(1 ^ sw_sr) * 16u) = lo1;
                        *reinterpret_cast<uint4*>(wu_row + static_cast<size_t>(2 ^ sw_sr) * 16u) = hi0;
                        *reinterpret_cast<uint4*>(wu_row + static_cast<size_t>(3 ^ sw_sr) * 16u) = hi1;
                    } else if constexpr (WT == kWsT_Q3_K) {
                        const bool al4 = ((off_sr & 2) == 0);
                        if (j64 == 0) {
                            q3p.neg_d = -ws_half_at(ws_lds_u16(blk + 108));
                            q3p.s0 = ws_lds_u32_al2(blk + 96,  al4);
                            q3p.s1 = ws_lds_u32_al2(blk + 100, al4);
                            q3p.s2 = ws_lds_u32_al2(blk + 104, al4);
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                q3p.h[i] = ws_lds_u32_al2(blk + i * 4, al4);
                            }
                        }
                        if ((j64 & 1) == 0) {
                            const int n = j64 >> 1;
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                q3p.q[i] = ws_lds_u32_al2(blk + 32 + 32 * n + i * 4, al4);
                            }
                        }
                        *reinterpret_cast<float2*>(wm_dst) = make_float2(q3p.neg_d, 0.0f);
#pragma unroll
                        for (int H = 0; H < 2; ++H) {
                            const int ib = 2 * j64 + H;
                            const int shift = 2 * (ib & 3);
                            int sc0, sc1;
                            ws_q3k_scale_pair_regs(q3p.s0, q3p.s1, q3p.s2, ib, sc0, sc1);
                            uint4 w_lo, w_hi;
                            w_lo.x = ws_fold3_u32(ws_lop3_or_and((q3p.q[0] >> shift) & 0x03030303u, (q3p.h[0] >> ib) << 2, 0x04040404u), sc0);
                            w_lo.y = ws_fold3_u32(ws_lop3_or_and((q3p.q[1] >> shift) & 0x03030303u, (q3p.h[1] >> ib) << 2, 0x04040404u), sc0);
                            w_lo.z = ws_fold3_u32(ws_lop3_or_and((q3p.q[2] >> shift) & 0x03030303u, (q3p.h[2] >> ib) << 2, 0x04040404u), sc0);
                            w_lo.w = ws_fold3_u32(ws_lop3_or_and((q3p.q[3] >> shift) & 0x03030303u, (q3p.h[3] >> ib) << 2, 0x04040404u), sc0);
                            w_hi.x = ws_fold3_u32(ws_lop3_or_and((q3p.q[4] >> shift) & 0x03030303u, (q3p.h[4] >> ib) << 2, 0x04040404u), sc1);
                            w_hi.y = ws_fold3_u32(ws_lop3_or_and((q3p.q[5] >> shift) & 0x03030303u, (q3p.h[5] >> ib) << 2, 0x04040404u), sc1);
                            w_hi.z = ws_fold3_u32(ws_lop3_or_and((q3p.q[6] >> shift) & 0x03030303u, (q3p.h[6] >> ib) << 2, 0x04040404u), sc1);
                            w_hi.w = ws_fold3_u32(ws_lop3_or_and((q3p.q[7] >> shift) & 0x03030303u, (q3p.h[7] >> ib) << 2, 0x04040404u), sc1);
                            *reinterpret_cast<uint4*>(wu_row + static_cast<size_t>((2 * H + 0) ^ sw_sr) * 16u) = w_lo;
                            *reinterpret_cast<uint4*>(wu_row + static_cast<size_t>((2 * H + 1) ^ sw_sr) * 16u) = w_hi;
                        }
                    } else {
                        // kWsT_Q2_K: exact lossless {ddm_u32, mp_H0 | (mp_H1 << 16)} in 8B W_meta.
                        const uint32_t ddm = *reinterpret_cast<const uint32_t*>(blk + 80);
                        const int n = j64 >> 1;
                        const uint32_t* const qp = reinterpret_cast<const uint32_t*>(blk + 16 + 32 * n);
                        uint32_t mp_pair = 0u;
#pragma unroll
                        for (int H = 0; H < 2; ++H) {
                            const int ib = 2 * j64 + H;
                            const int shift = 2 * (ib & 3);
                            const uint32_t sp = ws_lds_u16(blk + 2 * ib);
                            const uint32_t sc0 = sp & 0xFu;
                            const uint32_t sc1 = (sp >> 8) & 0xFu;
                            const uint32_t mp  = ((sp >> 4) & 0xFu) | (((sp >> 12) & 0xFu) << 8);
                            mp_pair |= (mp << (16 * H));
                            uint4 w_lo, w_hi;
                            w_lo.x = ((qp[0] >> shift) & 0x03030303u) * sc0;
                            w_lo.y = ((qp[1] >> shift) & 0x03030303u) * sc0;
                            w_lo.z = ((qp[2] >> shift) & 0x03030303u) * sc0;
                            w_lo.w = ((qp[3] >> shift) & 0x03030303u) * sc0;
                            w_hi.x = ((qp[4] >> shift) & 0x03030303u) * sc1;
                            w_hi.y = ((qp[5] >> shift) & 0x03030303u) * sc1;
                            w_hi.z = ((qp[6] >> shift) & 0x03030303u) * sc1;
                            w_hi.w = ((qp[7] >> shift) & 0x03030303u) * sc1;
                            *reinterpret_cast<uint4*>(wu_row + static_cast<size_t>((2 * H + 0) ^ sw_sr) * 16u) = w_lo;
                            *reinterpret_cast<uint4*>(wu_row + static_cast<size_t>((2 * H + 1) ^ sw_sr) * 16u) = w_hi;
                        }
                        *reinterpret_cast<uint2*>(wm_dst) = make_uint2(ddm, mp_pair);
                    }
                }

                // At j64==3, W_raw(sb) is fully consumed -> issue W_raw(sb+1) immediately while waiting on A(s)!
                if (j64 == 3 && (sb + 1) < kNSB) {
                    ws_bar_sync_prod();
                    load_w_raw_sb(sb + 1);
                    ws_cp_commit();
                    ws_cp_wait<1>();  // Lands A(s); keeps W_raw(sb+1) in flight!
                } else if (s > 0) {
                    ws_cp_wait<0>();  // Lands A(s) (s==0 already landed above)
                }

                // For kWsT_Q2_K, compute exact 16-elem signed code sums from A_q[slot] into A_m[slot] + 8
                // using the exact same (r, c_act) thread ownership as load_act_step (0 extra barrier!).
                if constexpr (WT == kWsT_Q2_K) {
                    const uint8_t* const aq_slot = smem + kOffAq + static_cast<size_t>(slot) * kAqStageB;
                    uint8_t* const am_slot       = smem + kOffAm + static_cast<size_t>(slot) * kAmStageB;
                    auto do_q2_s16 = [&](int r, int arow) {
                        int16_t* const s16_dst = reinterpret_cast<int16_t*>(
                            am_slot + static_cast<size_t>(r) * 16u + 8u);
                        if (arow >= 0) {
                            const int sw_c = c_act ^ ((r >> 1) & 3);
                            const uint4 v = *reinterpret_cast<const uint4*>(
                                aq_slot + static_cast<size_t>(r) * 64u + static_cast<size_t>(sw_c) * 16u);
                            int s16 = 0;
                            s16 = __dp4a(static_cast<int>(v.x), 0x01010101, s16);
                            s16 = __dp4a(static_cast<int>(v.y), 0x01010101, s16);
                            s16 = __dp4a(static_cast<int>(v.z), 0x01010101, s16);
                            s16 = __dp4a(static_cast<int>(v.w), 0x01010101, s16);
                            s16_dst[c_act] = static_cast<int16_t>(s16);
                        } else {
                            s16_dst[c_act] = 0;
                        }
                    };
                    do_q2_s16( 0 + r_act0, arow0);
                    do_q2_s16(16 + r_act0, arow1);
                    do_q2_s16(32 + r_act0, arow2);
                    do_q2_s16(48 + r_act0, arow3);
                }

                // Release completed slot to all 8 Consumer warps (bar 1..3, count 320).
                ws_bar_arrive_full(slot);

                // Prefetch next activation step s+1 into next_slot after confirming Consumers retired it.
                if (s + 1 < kNSteps) {
                    const int next_slot = (slot == 2) ? 0 : (slot + 1);
                    if (s + 1 >= 3) {
                        ws_bar_sync_empty(next_slot);
                    }
                    load_act_step(s + 1, next_slot);
                    ws_cp_commit();
                }

                if (++slot == 3) slot = 0;
            }
        } else {
            // =========================================================================
            // CONSUMER WARPS (Warps 2..9, 256 threads = 4W x 2T):
            //   - Pure zero-conflict ldmatrix.x4 (W_u8 + A_q) + back-to-back IMMA.16832
            //   - 0-ULP identical FMA contraction order to kscalar_v3
            //   - ZERO __syncthreads() inside K-loop!
            // =========================================================================
            const int ra = ww * 16 + g_m;
            const int rb = ra + 8;
            int slot = 0;

#pragma unroll 1
            for (int s = 0; s < kNSteps; ++s) {
                ws_bar_sync_full(slot);

                unsigned dep_mask = 0u;
                if (tok_active) {
                    const uint8_t* const Wu8 = smem + kOffWu8 + static_cast<size_t>(slot) * kWu8StageB;
                    const uint8_t* const Aq  = smem + kOffAq  + static_cast<size_t>(slot) * kAqStageB;
                    const uint8_t* const Wm  = smem + kOffWm  + static_cast<size_t>(slot) * kWmStageB;

                    if constexpr (WT == kWsT_IQ4_XS) {
                        const float2 ma = *reinterpret_cast<const float2*>(Wm + static_cast<size_t>(ra) * 8u);
                        const float2 mb = *reinterpret_cast<const float2*>(Wm + static_cast<size_t>(rb) * 8u);
                        const float2* const Am = reinterpret_cast<const float2*>(
                            smem + kOffAm + static_cast<size_t>(slot) * kAmStageB);
#pragma unroll
                        for (int H = 0; H < 2; ++H) {
                            const float sa   = (H == 0) ? ma.x : ma.y;
                            const float sb_f = (H == 0) ? mb.x : mb.y;
                            uint32_t a[4], bq[4];
                            ws_ldsm4(a,  Wu8 + (w_off0_u32 ^ static_cast<uint32_t>(H * 32)));
                            ws_ldsm4(bq, Aq  + (b_off0_u32 ^ static_cast<uint32_t>(H * 32)));

                            int d0[4], d1[4];
                            ws_mma32_s8_s8(d0, a, bq[0], bq[1], magic_i);
                            ws_mma32_s8_s8(d1, a, bq[2], bq[3], magic_i);
                            ws_ldsm4(bq, Aq  + (b_off1_u32 ^ static_cast<uint32_t>(H * 32)));
                            {
                                const float dx0 = (H == 0) ? Am[tr0].x : Am[tr0].y;
                                const float dx1 = (H == 0) ? Am[tr0 + 1].x : Am[tr0 + 1].y;
                                acc[0][0] = fmaf(sa   * dx0, ws_dotf(d0[0]), acc[0][0]);
                                acc[0][1] = fmaf(sa   * dx1, ws_dotf(d0[1]), acc[0][1]);
                                acc[0][2] = fmaf(sb_f * dx0, ws_dotf(d0[2]), acc[0][2]);
                                acc[0][3] = fmaf(sb_f * dx1, ws_dotf(d0[3]), acc[0][3]);
                            }
                            ws_mma32_s8_s8(d0, a, bq[0], bq[1], magic_i);
                            {
                                const float dx0 = (H == 0) ? Am[tr0 + 8].x : Am[tr0 + 8].y;
                                const float dx1 = (H == 0) ? Am[tr0 + 9].x : Am[tr0 + 9].y;
                                acc[1][0] = fmaf(sa   * dx0, ws_dotf(d1[0]), acc[1][0]);
                                acc[1][1] = fmaf(sa   * dx1, ws_dotf(d1[1]), acc[1][1]);
                                acc[1][2] = fmaf(sb_f * dx0, ws_dotf(d1[2]), acc[1][2]);
                                acc[1][3] = fmaf(sb_f * dx1, ws_dotf(d1[3]), acc[1][3]);
                            }
                            ws_mma32_s8_s8(d1, a, bq[2], bq[3], magic_i);
                            {
                                const float dx0 = (H == 0) ? Am[tr0 + 16].x : Am[tr0 + 16].y;
                                const float dx1 = (H == 0) ? Am[tr0 + 17].x : Am[tr0 + 17].y;
                                acc[2][0] = fmaf(sa   * dx0, ws_dotf(d0[0]), acc[2][0]);
                                acc[2][1] = fmaf(sa   * dx1, ws_dotf(d0[1]), acc[2][1]);
                                acc[2][2] = fmaf(sb_f * dx0, ws_dotf(d0[2]), acc[2][2]);
                                acc[2][3] = fmaf(sb_f * dx1, ws_dotf(d0[3]), acc[2][3]);
                            }
                            {
                                const float dx0 = (H == 0) ? Am[tr0 + 24].x : Am[tr0 + 24].y;
                                const float dx1 = (H == 0) ? Am[tr0 + 25].x : Am[tr0 + 25].y;
                                acc[3][0] = fmaf(sa   * dx0, ws_dotf(d1[0]), acc[3][0]);
                                acc[3][1] = fmaf(sa   * dx1, ws_dotf(d1[1]), acc[3][1]);
                                acc[3][2] = fmaf(sb_f * dx0, ws_dotf(d1[2]), acc[3][2]);
                                acc[3][3] = fmaf(sb_f * dx1, ws_dotf(d1[3]), acc[3][3]);
                            }
                        }
                    } else if constexpr (WT == kWsT_Q4_K) {
                        const uint2 wma = *reinterpret_cast<const uint2*>(Wm + static_cast<size_t>(ra) * 8u);
                        const uint2 wmb = *reinterpret_cast<const uint2*>(Wm + static_cast<size_t>(rb) * 8u);
                        const float d_a = ws_half_at(wma.x), dm_a = ws_half_at(wma.x >> 16);
                        const float d_b = ws_half_at(wmb.x), dm_b = ws_half_at(wmb.x >> 16);
                        const float4* const Am = reinterpret_cast<const float4*>(
                            smem + kOffAm + static_cast<size_t>(slot) * kAmStageB);
#pragma unroll
                        for (int H = 0; H < 2; ++H) {
                            const uint32_t sc_a = (wma.y >> (16 * H)) & 0xFFu;
                            const uint32_t mn_a = (wma.y >> (16 * H + 8)) & 0xFFu;
                            const uint32_t sc_b = (wmb.y >> (16 * H)) & 0xFFu;
                            const uint32_t mn_b = (wmb.y >> (16 * H + 8)) & 0xFFu;
                            const float sc_mul = (H == 0) ? 1.0f : 0.0625f;
                            const float sa   = (d_a * sc_mul) * static_cast<float>(sc_a);
                            const float ma   = -dm_a * static_cast<float>(mn_a);
                            const float sb_f = (d_b * sc_mul) * static_cast<float>(sc_b);
                            const float mb_f = -dm_b * static_cast<float>(mn_b);

                            uint32_t a[4], bq[4];
                            ws_ldsm4(a,  Wu8 + (w_off0_u32 ^ static_cast<uint32_t>(H * 32)));
                            ws_ldsm4(bq, Aq  + (b_off0_u32 ^ static_cast<uint32_t>(H * 32)));

                            int d0[4], d1[4];
                            ws_mma32_u8_s8(d0, a, bq[0], bq[1], magic_i);
                            ws_mma32_u8_s8(d1, a, bq[2], bq[3], magic_i);
                            ws_ldsm4(bq, Aq  + (b_off1_u32 ^ static_cast<uint32_t>(H * 32)));
                            {
                                const float4 m0 = Am[tr0];
                                const float4 m1 = Am[tr0 + 1];
                                const float dx0 = (H == 0) ? m0.x : m0.y;
                                const float dx1 = (H == 0) ? m1.x : m1.y;
                                const float sm0 = (H == 0) ? m0.z : m0.w;
                                const float sm1 = (H == 0) ? m1.z : m1.w;
                                acc[0][0] = fmaf(dx0, fmaf(sa,   ws_dotf(d0[0]), ma   * sm0), acc[0][0]);
                                acc[0][1] = fmaf(dx1, fmaf(sa,   ws_dotf(d0[1]), ma   * sm1), acc[0][1]);
                                acc[0][2] = fmaf(dx0, fmaf(sb_f, ws_dotf(d0[2]), mb_f * sm0), acc[0][2]);
                                acc[0][3] = fmaf(dx1, fmaf(sb_f, ws_dotf(d0[3]), mb_f * sm1), acc[0][3]);
                            }
                            ws_mma32_u8_s8(d0, a, bq[0], bq[1], magic_i);
                            {
                                const float4 m0 = Am[tr0 + 8];
                                const float4 m1 = Am[tr0 + 9];
                                const float dx0 = (H == 0) ? m0.x : m0.y;
                                const float dx1 = (H == 0) ? m1.x : m1.y;
                                const float sm0 = (H == 0) ? m0.z : m0.w;
                                const float sm1 = (H == 0) ? m1.z : m1.w;
                                acc[1][0] = fmaf(dx0, fmaf(sa,   ws_dotf(d1[0]), ma   * sm0), acc[1][0]);
                                acc[1][1] = fmaf(dx1, fmaf(sa,   ws_dotf(d1[1]), ma   * sm1), acc[1][1]);
                                acc[1][2] = fmaf(dx0, fmaf(sb_f, ws_dotf(d1[2]), mb_f * sm0), acc[1][2]);
                                acc[1][3] = fmaf(dx1, fmaf(sb_f, ws_dotf(d1[3]), mb_f * sm1), acc[1][3]);
                            }
                            ws_mma32_u8_s8(d1, a, bq[2], bq[3], magic_i);
                            {
                                const float4 m0 = Am[tr0 + 16];
                                const float4 m1 = Am[tr0 + 17];
                                const float dx0 = (H == 0) ? m0.x : m0.y;
                                const float dx1 = (H == 0) ? m1.x : m1.y;
                                const float sm0 = (H == 0) ? m0.z : m0.w;
                                const float sm1 = (H == 0) ? m1.z : m1.w;
                                acc[2][0] = fmaf(dx0, fmaf(sa,   ws_dotf(d0[0]), ma   * sm0), acc[2][0]);
                                acc[2][1] = fmaf(dx1, fmaf(sa,   ws_dotf(d0[1]), ma   * sm1), acc[2][1]);
                                acc[2][2] = fmaf(dx0, fmaf(sb_f, ws_dotf(d0[2]), mb_f * sm0), acc[2][2]);
                                acc[2][3] = fmaf(dx1, fmaf(sb_f, ws_dotf(d0[3]), mb_f * sm1), acc[2][3]);
                            }
                            {
                                const float4 m0 = Am[tr0 + 24];
                                const float4 m1 = Am[tr0 + 25];
                                const float dx0 = (H == 0) ? m0.x : m0.y;
                                const float dx1 = (H == 0) ? m1.x : m1.y;
                                const float sm0 = (H == 0) ? m0.z : m0.w;
                                const float sm1 = (H == 0) ? m1.z : m1.w;
                                acc[3][0] = fmaf(dx0, fmaf(sa,   ws_dotf(d1[0]), ma   * sm0), acc[3][0]);
                                acc[3][1] = fmaf(dx1, fmaf(sa,   ws_dotf(d1[1]), ma   * sm1), acc[3][1]);
                                acc[3][2] = fmaf(dx0, fmaf(sb_f, ws_dotf(d1[2]), mb_f * sm0), acc[3][2]);
                                acc[3][3] = fmaf(dx1, fmaf(sb_f, ws_dotf(d1[3]), mb_f * sm1), acc[3][3]);
                            }
                        }
                    } else if constexpr (WT == kWsT_Q3_K) {
                        const float sa   = reinterpret_cast<const float2*>(Wm + static_cast<size_t>(ra) * 8u)->x;
                        const float sb_f = reinterpret_cast<const float2*>(Wm + static_cast<size_t>(rb) * 8u)->x;
                        const float2* const Am = reinterpret_cast<const float2*>(
                            smem + kOffAm + static_cast<size_t>(slot) * kAmStageB);
#pragma unroll
                        for (int H = 0; H < 2; ++H) {
                            uint32_t a[4], bq[4];
                            ws_ldsm4(a,  Wu8 + (w_off0_u32 ^ static_cast<uint32_t>(H * 32)));
                            ws_ldsm4(bq, Aq  + (b_off0_u32 ^ static_cast<uint32_t>(H * 32)));

                            int d0[4], d1[4];
                            ws_mma32_s8_s8(d0, a, bq[0], bq[1], magic_i);
                            ws_mma32_s8_s8(d1, a, bq[2], bq[3], magic_i);
                            ws_ldsm4(bq, Aq  + (b_off1_u32 ^ static_cast<uint32_t>(H * 32)));
                            {
                                const float dx0 = (H == 0) ? Am[tr0].x : Am[tr0].y;
                                const float dx1 = (H == 0) ? Am[tr0 + 1].x : Am[tr0 + 1].y;
                                acc[0][0] = fmaf(sa   * dx0, ws_dotf(d0[0]), acc[0][0]);
                                acc[0][1] = fmaf(sa   * dx1, ws_dotf(d0[1]), acc[0][1]);
                                acc[0][2] = fmaf(sb_f * dx0, ws_dotf(d0[2]), acc[0][2]);
                                acc[0][3] = fmaf(sb_f * dx1, ws_dotf(d0[3]), acc[0][3]);
                            }
                            ws_mma32_s8_s8(d0, a, bq[0], bq[1], magic_i);
                            {
                                const float dx0 = (H == 0) ? Am[tr0 + 8].x : Am[tr0 + 8].y;
                                const float dx1 = (H == 0) ? Am[tr0 + 9].x : Am[tr0 + 9].y;
                                acc[1][0] = fmaf(sa   * dx0, ws_dotf(d1[0]), acc[1][0]);
                                acc[1][1] = fmaf(sa   * dx1, ws_dotf(d1[1]), acc[1][1]);
                                acc[1][2] = fmaf(sb_f * dx0, ws_dotf(d1[2]), acc[1][2]);
                                acc[1][3] = fmaf(sb_f * dx1, ws_dotf(d1[3]), acc[1][3]);
                            }
                            ws_mma32_s8_s8(d1, a, bq[2], bq[3], magic_i);
                            {
                                const float dx0 = (H == 0) ? Am[tr0 + 16].x : Am[tr0 + 16].y;
                                const float dx1 = (H == 0) ? Am[tr0 + 17].x : Am[tr0 + 17].y;
                                acc[2][0] = fmaf(sa   * dx0, ws_dotf(d0[0]), acc[2][0]);
                                acc[2][1] = fmaf(sa   * dx1, ws_dotf(d0[1]), acc[2][1]);
                                acc[2][2] = fmaf(sb_f * dx0, ws_dotf(d0[2]), acc[2][2]);
                                acc[2][3] = fmaf(sb_f * dx1, ws_dotf(d0[3]), acc[2][3]);
                            }
                            {
                                const float dx0 = (H == 0) ? Am[tr0 + 24].x : Am[tr0 + 24].y;
                                const float dx1 = (H == 0) ? Am[tr0 + 25].x : Am[tr0 + 25].y;
                                acc[3][0] = fmaf(sa   * dx0, ws_dotf(d1[0]), acc[3][0]);
                                acc[3][1] = fmaf(sa   * dx1, ws_dotf(d1[1]), acc[3][1]);
                                acc[3][2] = fmaf(sb_f * dx0, ws_dotf(d1[2]), acc[3][2]);
                                acc[3][3] = fmaf(sb_f * dx1, ws_dotf(d1[3]), acc[3][3]);
                            }
                        }
                    } else {
                        // kWsT_Q2_K: exact 0-ULP dp2a.lo min term matching kscalar_v3.
                        const uint2 wma = *reinterpret_cast<const uint2*>(Wm + static_cast<size_t>(ra) * 8u);
                        const uint2 wmb = *reinterpret_cast<const uint2*>(Wm + static_cast<size_t>(rb) * 8u);
                        const float dw_a = ws_half_at(wma.x), nm_a = -ws_half_at(wma.x >> 16);
                        const float dw_b = ws_half_at(wmb.x), nm_b = -ws_half_at(wmb.x >> 16);
                        const uint4* const Am = reinterpret_cast<const uint4*>(
                            smem + kOffAm + static_cast<size_t>(slot) * kAmStageB);
#pragma unroll
                        for (int H = 0; H < 2; ++H) {
                            const uint32_t mpa = (H == 0) ? (wma.y & 0xFFFFu) : (wma.y >> 16);
                            const uint32_t mpb = (H == 0) ? (wmb.y & 0xFFFFu) : (wmb.y >> 16);
                            uint32_t a[4], bq[4];
                            ws_ldsm4(a,  Wu8 + (w_off0_u32 ^ static_cast<uint32_t>(H * 32)));
                            ws_ldsm4(bq, Aq  + (b_off0_u32 ^ static_cast<uint32_t>(H * 32)));

                            auto flush_q2 = [&](int n_slot, int tr_base, const int (&dv)[4]) {
                                const uint4 m0 = Am[tr_base];
                                const uint4 m1 = Am[tr_base + 1];
                                const float dx0 = __uint_as_float(H == 0 ? m0.x : m0.y);
                                const float dx1 = __uint_as_float(H == 0 ? m1.x : m1.y);
                                const uint32_t sp0 = (H == 0) ? m0.z : m0.w;
                                const uint32_t sp1 = (H == 0) ? m1.z : m1.w;
                                int ms = magic_i;
                                asm("dp2a.lo.s32.u32 %0, %1, %2, %0;" : "+r"(ms) : "r"(sp0), "r"(mpa));
                                acc[n_slot][0] = fmaf(dx0, fmaf(nm_a, ws_dotf(ms), dw_a * ws_dotf(dv[0])), acc[n_slot][0]);
                                ms = magic_i;
                                asm("dp2a.lo.s32.u32 %0, %1, %2, %0;" : "+r"(ms) : "r"(sp0), "r"(mpb));
                                acc[n_slot][2] = fmaf(dx0, fmaf(nm_b, ws_dotf(ms), dw_b * ws_dotf(dv[2])), acc[n_slot][2]);
                                ms = magic_i;
                                asm("dp2a.lo.s32.u32 %0, %1, %2, %0;" : "+r"(ms) : "r"(sp1), "r"(mpa));
                                acc[n_slot][1] = fmaf(dx1, fmaf(nm_a, ws_dotf(ms), dw_a * ws_dotf(dv[1])), acc[n_slot][1]);
                                ms = magic_i;
                                asm("dp2a.lo.s32.u32 %0, %1, %2, %0;" : "+r"(ms) : "r"(sp1), "r"(mpb));
                                acc[n_slot][3] = fmaf(dx1, fmaf(nm_b, ws_dotf(ms), dw_b * ws_dotf(dv[3])), acc[n_slot][3]);
                            };

                            int d0[4], d1[4];
                            ws_mma32_s8_s8(d0, a, bq[0], bq[1], magic_i);
                            ws_mma32_s8_s8(d1, a, bq[2], bq[3], magic_i);
                            ws_ldsm4(bq, Aq  + (b_off1_u32 ^ static_cast<uint32_t>(H * 32)));
                            flush_q2(0, tr0,      d0);
                            ws_mma32_s8_s8(d0, a, bq[0], bq[1], magic_i);
                            flush_q2(1, tr0 + 8,  d1);
                            ws_mma32_s8_s8(d1, a, bq[2], bq[3], magic_i);
                            flush_q2(2, tr0 + 16, d0);
                            flush_q2(3, tr0 + 24, d1);
                        }
                    }

                    // Tie ALL accumulator outputs into a warp-uniform predicate dependency so ptxas
                    // cannot hoist BAR.ARV above any LDSM / LDS / IMMA / FFMA of this slot.
                    const uint32_t mix =
                        __float_as_uint(acc[0][0]) ^ __float_as_uint(acc[0][1]) ^
                        __float_as_uint(acc[0][2]) ^ __float_as_uint(acc[0][3]) ^
                        __float_as_uint(acc[1][0]) ^ __float_as_uint(acc[1][2]) ^
                        __float_as_uint(acc[2][0]) ^ __float_as_uint(acc[2][2]) ^
                        __float_as_uint(acc[3][0]) ^ __float_as_uint(acc[3][1]) ^
                        __float_as_uint(acc[3][2]) ^ __float_as_uint(acc[3][3]);
                    dep_mask = __ballot_sync(0xFFFFFFFFu, (mix & 1u) != 0u);
                }

                // Persistent-loop deadlock guard: ONLY retire slot when Producers will actually wait on it!
                if (s + 3 < kNSteps) {
                    ws_bar_arrive_empty_retire(slot, dep_mask);
                }
                if (++slot == 3) slot = 0;
            }
        }

        // Fence K-loop SMEM before overlaying epilogue union [w_raw_base .. pair_ps_heavy).
        __syncthreads();

        if constexpr (GU) {
            float (*ep_h)[36] = reinterpret_cast<float (*)[36]>(smem);
            if (!is_producer && tok_active) {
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

            // All 10 warps (320T) quantize & write disjoint 32-elem halves of canonical 80B Q8_1 blocks.
            constexpr size_t kHRowBytes = static_cast<size_t>(kWsFF / 64) * static_cast<size_t>(kWsActBlockB);
            const int fb64 = fb >> 1;
            const int half = fb & 1;
            for (int r = warp0; r < nrows; r += 10) {
                const float v = ep_h[r][lane0];
                float am = fabsf(v);
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, o));
                const float inv = (am > 0.0f && isfinite(am)) ? __fdiv_rn(127.0f, am) : 0.0f;
                const int q = (inv != 0.0f) ? max(-127, min(127, __float2int_rn(v * inv))) : 0;
                uint8_t* const hblk = out + static_cast<size_t>(row0 + r) * kHRowBytes +
                                      static_cast<size_t>(fb64) * static_cast<size_t>(kWsActBlockB);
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
            float (*ep_d)[68] = reinterpret_cast<float (*)[68]>(smem);
            if (!is_producer && tok_active) {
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
                for (int r = warp0; r < nrows; r += 10) {
                    if (lane0 < 16) {
                        const int c4 = lane0 * 4;
                        const float4 v = make_float4(ep_d[r][c4 + 0], ep_d[r][c4 + 1], ep_d[r][c4 + 2], ep_d[r][c4 + 3]);
                        *reinterpret_cast<float4*>(dm_f + static_cast<size_t>(row0 + r) * kWsEmbd + col_base + c4) = v;
                    }
                }
            } else {
                // Coalesced STG.128 (8 FP16s/lane, 40 rows/pass across 320 threads) matching kscalar_v3 bit-for-bit.
                auto pack_h2 = [](float a, float b) -> uint32_t {
                    const float ca = isfinite(a) ? fminf(fmaxf(a, -65504.0f), 65504.0f) : 0.0f;
                    const float cb = isfinite(b) ? fminf(fmaxf(b, -65504.0f), 65504.0f) : 0.0f;
                    const __half2 h = __halves2half2(__float2half_rn(ca), __float2half_rn(cb));
                    return *reinterpret_cast<const uint32_t*>(&h);
                };
                uint16_t* const dm_h = reinterpret_cast<uint16_t*>(out);
                const int r_lane = tid0 >> 3;    // 0..39 (40 rows/pass across 320T)
                const int c8     = (tid0 & 7) << 3;
#pragma unroll
                for (int r = r_lane; r < nrows; r += 40) {
                    const uint4 v128 = make_uint4(
                        pack_h2(ep_d[r][c8 + 0], ep_d[r][c8 + 1]),
                        pack_h2(ep_d[r][c8 + 2], ep_d[r][c8 + 3]),
                        pack_h2(ep_d[r][c8 + 4], ep_d[r][c8 + 5]),
                        pack_h2(ep_d[r][c8 + 6], ep_d[r][c8 + 7]));
                    *reinterpret_cast<uint4*>(dm_h + static_cast<size_t>(row0 + r) * kWsEmbd + col_base + c8) = v128;
                }
            }
            __syncthreads();
        }
    }
#else
    (void) b; (void) g; (void) off; (void) act_in; (void) src; (void) out;
#endif
}

struct WsDevState {
    bool inited  = false;
    bool sm80_ok = false;
    int  sms     = 0;
    int  occ_iq4 = 0;
    int  occ_q4k = 0;
    int  occ_q3k = 0;
    int  occ_q2k = 0;
};

int ws_occ_for(const WsDevState& d, int wt) noexcept {
    switch (wt) {
        case kWsT_IQ4_XS: return d.occ_iq4;
        case kWsT_Q4_K:   return d.occ_q4k;
        case kWsT_Q3_K:   return d.occ_q3k;
        case kWsT_Q2_K:   return d.occ_q2k;
        default:          return 0;
    }
}

const WsDevState& get_ws_dev_state() noexcept {
    static std::mutex mu;
    static WsDevState states[16];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) {
        (void) cudaGetLastError();
        static const WsDevState kEmpty{};
        return kEmpty;
    }
    if (states[dev].inited) return states[dev];
    std::lock_guard<std::mutex> lk(mu);
    if (states[dev].inited) return states[dev];

    WsDevState st{};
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
            if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     static_cast<int>(sm)) != cudaSuccess) {
                (void) cudaGetLastError();
                return 0;
            }
            int occ = 0;
            if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, fn, kWsThreads, sm) != cudaSuccess) {
                (void) cudaGetLastError();
                return 0;
            }
            // Fail-closed occupancy gate: MUST achieve >= 2 CTAs/SM on both sm_89 and sm_86.
            return (occ >= 2) ? occ : 0;
        };
        auto prep_wt = [&](auto tag) -> int {
            constexpr int WT = decltype(tag)::value;
            constexpr size_t sm = ws_smem_bytes<WT>();
            const int o_gu = prep(moe_prefill_ws_kernel<WT, true,  false>, sm);
            const int o_dn = prep(moe_prefill_ws_kernel<WT, false, false>, sm);
            const int o_dh = prep(moe_prefill_ws_kernel<WT, false, true>,  sm);
            return std::min(o_gu, std::min(o_dn, o_dh));
        };
        st.occ_iq4 = prep_wt(std::integral_constant<int, kWsT_IQ4_XS>{});
        st.occ_q4k = prep_wt(std::integral_constant<int, kWsT_Q4_K>{});
        st.occ_q3k = prep_wt(std::integral_constant<int, kWsT_Q3_K>{});
        st.occ_q2k = prep_wt(std::integral_constant<int, kWsT_Q2_K>{});
        st.sm80_ok = (st.occ_iq4 >= 2 && st.occ_q4k >= 2 && st.occ_q3k >= 2 && st.occ_q2k >= 2);
    } else {
        (void) cudaGetLastError();
    }
    if (swapped_cap) (void) cudaThreadExchangeStreamCaptureMode(&cap_mode);
    st.inited = true;
    states[dev] = st;
    return states[dev];
}

void log_ws_active_once(const WsDevState& d, int gu_type, int d_type, bool dm16) noexcept {
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        int dev = 0;
        (void) cudaGetDevice(&dev);
        std::fprintf(stderr,
                     "[strata-agx] moe_prefill_ws (2P/8C 320T): active (dev=%d, gu=%d, d=%d, dm16=%d, sms=%d, "
                     "occ_iq4=%d, occ_q4k=%d, occ_q3k=%d, occ_q2k=%d)\n",
                     dev, gu_type, d_type, dm16 ? 1 : 0,
                     d.sms, d.occ_iq4, d.occ_q4k, d.occ_q3k, d.occ_q2k);
    }
}

bool blobs_aligned_for_ws(const uint8_t* const* blobs, int n_exp, int wt, bool is_gu,
                          size_t gu_row, size_t d_row, size_t up_off, size_t down_off) noexcept {
    const uintptr_t mask = (wt == kWsT_Q4_K) ? 15u : (wt == kWsT_IQ4_XS) ? 7u : (wt == kWsT_Q2_K) ? 3u : 1u;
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

int ws_device_cc(int dev) noexcept {
    constexpr int kMaxDevs = 64;
    static std::atomic<int> s_cc[kMaxDevs];
    if (dev < 0 || dev >= kMaxDevs) return 80;
    int cc = s_cc[dev].load(std::memory_order_relaxed);
    if (cc != 0) return cc;
    int maj = 0, minr = 0;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
        cc = maj * 10 + minr;
    } else {
        (void) cudaGetLastError();
        cc = 80;
    }
    s_cc[dev].store(cc, std::memory_order_relaxed);
    return cc;
}

}  // namespace

bool moe_prefill_ws_supported_agx(int gu_type, int d_type, bool force_enable) noexcept {
    if (!force_enable && !moe_kqp_marlin_env().pf_moe_ws) return false;
    if (!ws_type_ok(gu_type) || !ws_type_ok(d_type)) return false;
    const WsDevState& d = get_ws_dev_state();
    return d.sm80_ok && ws_occ_for(d, gu_type) >= 2 && ws_occ_for(d, d_type) >= 2;
}

int moe_prefill_ws_occ_for_agx(int quant_type) noexcept {
    if (!ws_type_ok(quant_type)) return 0;
    return ws_occ_for(get_ws_dev_state(), quant_type);
}

bool try_moe_prefill_ws_gu_stage_agx(const AgxMoeNativeArgs& args) noexcept {
    if (!ws_type_ok(args.gu_type)) return false;
    if (args.e1 <= args.e0 || (args.e1 - args.e0) > kWsBatchCap || args.n_rows <= 0) return false;
    if (!args.blobs || !args.off || !args.xa || !args.src || !args.ha) return false;
    const int n_exp = args.e1 - args.e0;
    if (!blobs_aligned_for_ws(args.blobs, n_exp, args.gu_type, true,
                              args.gu_row, args.d_row, args.up_off, args.down_off)) {
        return false;
    }
    const WsDevState& d = get_ws_dev_state();
    const int occ = ws_occ_for(d, args.gu_type);
    if (!d.sm80_ok || occ < 2) return false;
    log_ws_active_once(d, args.gu_type, args.d_type, args.dm16_want);

    WsBlobBatch b{};
    b.e0 = args.e0;
    b.e1 = args.e1;
    for (int i = 0; i < n_exp; ++i) b.blob[i] = args.blobs[i];
    const WsGeomParam g{args.gu_row, args.d_row, args.up_off, args.down_off};
    const int64_t pair_tiles = (args.n_rows + 63) / 64 + n_exp;
    const unsigned grid = static_cast<unsigned>(
        std::min<int64_t>(pair_tiles * (kWsFF / 32), static_cast<int64_t>(d.sms) * occ));
    if (grid == 0) return false;
    const cudaStream_t s = static_cast<cudaStream_t>(args.stream);
    switch (args.gu_type) {
        case kWsT_IQ4_XS:
            moe_prefill_ws_kernel<kWsT_IQ4_XS, true, false>
                <<<grid, kWsThreads, ws_smem_bytes<kWsT_IQ4_XS>(), s>>>(
                    b, g, args.off, static_cast<const uint8_t*>(args.xa), args.src, static_cast<uint8_t*>(args.ha));
            break;
        case kWsT_Q4_K:
            moe_prefill_ws_kernel<kWsT_Q4_K, true, false>
                <<<grid, kWsThreads, ws_smem_bytes<kWsT_Q4_K>(), s>>>(
                    b, g, args.off, static_cast<const uint8_t*>(args.xa), args.src, static_cast<uint8_t*>(args.ha));
            break;
        case kWsT_Q3_K:
            moe_prefill_ws_kernel<kWsT_Q3_K, true, false>
                <<<grid, kWsThreads, ws_smem_bytes<kWsT_Q3_K>(), s>>>(
                    b, g, args.off, static_cast<const uint8_t*>(args.xa), args.src, static_cast<uint8_t*>(args.ha));
            break;
        case kWsT_Q2_K:
            moe_prefill_ws_kernel<kWsT_Q2_K, true, false>
                <<<grid, kWsThreads, ws_smem_bytes<kWsT_Q2_K>(), s>>>(
                    b, g, args.off, static_cast<const uint8_t*>(args.xa), args.src, static_cast<uint8_t*>(args.ha));
            break;
        default:
            return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

bool try_moe_prefill_ws_down_stage_agx(const AgxMoeNativeArgs& args, bool use_dm16) noexcept {
    if (!ws_type_ok(args.d_type)) return false;
    if (args.e1 <= args.e0 || (args.e1 - args.e0) > kWsBatchCap || args.n_rows <= 0) return false;
    if (!args.blobs || !args.off || !args.ha || !args.src || !args.dm) return false;
    const int n_exp = args.e1 - args.e0;
    if (!blobs_aligned_for_ws(args.blobs, n_exp, args.d_type, false,
                              args.gu_row, args.d_row, args.up_off, args.down_off)) {
        return false;
    }
    const WsDevState& d = get_ws_dev_state();
    const int occ = ws_occ_for(d, args.d_type);
    if (!d.sm80_ok || occ < 2) return false;
    log_ws_active_once(d, args.gu_type, args.d_type, use_dm16);

    WsBlobBatch b{};
    b.e0 = args.e0;
    b.e1 = args.e1;
    for (int i = 0; i < n_exp; ++i) b.blob[i] = args.blobs[i];
    const WsGeomParam g{args.gu_row, args.d_row, args.up_off, args.down_off};
    const int64_t pair_tiles = (args.n_rows + 63) / 64 + n_exp;
    const unsigned grid = static_cast<unsigned>(
        std::min<int64_t>(pair_tiles * (kWsEmbd / 64), static_cast<int64_t>(d.sms) * occ));
    if (grid == 0) return false;
    const cudaStream_t s = static_cast<cudaStream_t>(args.stream);
    auto launch_down = [&](auto tag) {
        constexpr int WT = decltype(tag)::value;
        if (use_dm16) {
            moe_prefill_ws_kernel<WT, false, true>
                <<<grid, kWsThreads, ws_smem_bytes<WT>(), s>>>(
                    b, g, args.off, static_cast<const uint8_t*>(args.ha), args.src, reinterpret_cast<uint8_t*>(args.dm));
        } else {
            moe_prefill_ws_kernel<WT, false, false>
                <<<grid, kWsThreads, ws_smem_bytes<WT>(), s>>>(
                    b, g, args.off, static_cast<const uint8_t*>(args.ha), args.src, reinterpret_cast<uint8_t*>(args.dm));
        }
    };
    switch (args.d_type) {
        case kWsT_IQ4_XS: launch_down(std::integral_constant<int, kWsT_IQ4_XS>{}); break;
        case kWsT_Q4_K:   launch_down(std::integral_constant<int, kWsT_Q4_K>{});   break;
        case kWsT_Q3_K:   launch_down(std::integral_constant<int, kWsT_Q3_K>{});   break;
        case kWsT_Q2_K:   launch_down(std::integral_constant<int, kWsT_Q2_K>{});   break;
        default:          return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

bool try_moe_prefill_ws_native_agx(const AgxMoeNativeArgs& args, bool force_enable) noexcept {
    if (!force_enable && !moe_kqp_marlin_env().pf_moe_ws) return false;
    if (args.down_rot || !ws_type_ok(args.gu_type) || !ws_type_ok(args.d_type)) return false;
    if (args.e1 <= args.e0 || (args.e1 - args.e0) > kWsBatchCap || args.n_rows <= 0) return false;
    if (!args.blobs || !args.off || !args.xa || !args.src || !args.ha || !args.dm) return false;
    const int n_exp = args.e1 - args.e0;
    if (!blobs_aligned_for_ws(args.blobs, n_exp, args.gu_type, true,
                              args.gu_row, args.d_row, args.up_off, args.down_off) ||
        !blobs_aligned_for_ws(args.blobs, n_exp, args.d_type, false,
                              args.gu_row, args.d_row, args.up_off, args.down_off)) {
        return false;
    }

    int dev = 0;
    const bool sm89_ok = (cudaGetDevice(&dev) == cudaSuccess) && (ws_device_cc(dev) >= 89);
    const int64_t dm16_min_rows = prefill_env().pf_dm16_min_t *
                                  static_cast<int64_t>(strata::core::kCompiledGeometry.n_expert_used);
    const bool use_dm16 = sm89_ok && args.dm16_want && (args.n_rows >= dm16_min_rows);

    if (!try_moe_prefill_ws_gu_stage_agx(args)) return false;
    if (!try_moe_prefill_ws_down_stage_agx(args, use_dm16)) return false;
    if (args.dm16_used != nullptr) *args.dm16_used = use_dm16;
    return true;
}

}  // namespace strata::agx::cuda
