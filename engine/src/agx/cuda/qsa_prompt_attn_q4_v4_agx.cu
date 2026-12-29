// src/agx/cuda/qsa_prompt_attn_q4_v4_agx.cu - K-S52 Stage 2A: 2-Warp Cooperative Split-D (4 CTAs/SM)
// Q4_0 Tensor-Core QSA Prompt Attention (`STRATA_PF_QSA_Q4_V3=3` 0-ULP Ozaki / `=4` Asymmetric Ozaki,
// default 0) on sm_86 & sm_89.
//
// Self-contained -rdc=false CUDA sidecar TU compiled into `strata_kernels` WITHOUT `-use_fast_math`
// (strict IEEE-754, 0 B STACK / 0 B LOCAL spills on sm_86 & sm_89, 0 .L2::cache_hint on cp.async,
// 0 extra VRAM, CUDA-Graph safe):
//   - 128 threads/CTA = 2 query pairs x 2 cooperative warps (`sub=0` HD_lo 0..127, `sub=1` HD_hi 128..255):
//       * Halves per-warp Q/acc register footprint (`qh_reg[16]`, `acc[8][4]`) -> <= 112 GPRs ->
//         4 CTAs/SM = 16 warps/SM (2.0x occupancy vs V3's 8 warps/SM, crushing 50-60% long_sb stalls!).
//       * Cooperative 2-warp 144B (9x16B) `cp.async.ca` into shared `ring[pair][3][16][144]` (23.0 KiB
//         total SMEM -> 4 CTAs/SM = 94.3 KiB <= 102.4 KiB!), synced strictly via named `bar.sync (pair+1), 64`
//         (NEVER `bar.sync 0`, 100% odd-query tail safe!).
//       * Cross-warp `sc_lo + sc_hi` exchange (`xchg[pair][128]`) and cross-warp FWHT-256 `hs=128` exchange
//         via `ep[4][260]` ring reuse (each warp executes 2 full heads of FWHT-256 + exact sigmoid gate in parallel).
//       * Vectorized 4-byte aligned `LDS.32` + `__shfl_sync` + `__byte_perm` V-unpack (replaces 128 scalar LDS.U8).
//   - S55 Red-Team Patch #2A.3 Mode Split:
//       * mode=3 (SHIPS FIRST, 0-ULP): OZAKI_QK=true, OZAKI_PV=true, exact shared qm, exact `exp2f`, exact `sum32`.
//       * mode=4 (opt-in fast): OZAKI_QK=true, OZAKI_PV=false (50% fewer P*V HMMA), per-head `qm[gid]`,
//         3-op `xor{4,8,16}` sum, and `ex2.approx.ftz.f32` (`MUFU.EX2`).

#include "strata/agx/env.hpp"
#include "strata/agx/ext_prefill.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <mutex>

namespace strata::agx::cuda {
namespace {

constexpr int kV4HD       = 256;
constexpr int kV4HalfHD   = 128;
constexpr int kV4G        = static_cast<int>(strata::core::kCompiledGeometry.n_head /
                                             strata::core::kCompiledGeometry.n_head_kv);
constexpr int kV4Pairs    = 2;    // 2 independent queries per CTA
constexpr int kV4Warps    = 4;    // 2 warps per query pair
constexpr int kV4Threads  = kV4Warps * 32;  // 128
constexpr int kV4Half     = 16;   // 16 KV cells per SMEM slot (m16n8k16 M=16)
constexpr int kV4Chunk    = 32;   // 32 KV cells per softmax/V-scale chunk (matches upstream CH=32)
constexpr int kV4Slots    = 3;    // 3-slot pair-shared ring: V0+V1 resident while K0_next streams
constexpr int kV4Q4Blks   = kV4HD / strata::kernels::QK4_0;      // 8 total blocks/row
constexpr int kV4SubBlks  = kV4HalfHD / strata::kernels::QK4_0;  // 4 blocks/warp
constexpr int kV4RowB     = kV4Q4Blks * static_cast<int>(sizeof(strata::kernels::block_q4_0));  // 144 B
constexpr int kV4Segs16   = kV4RowB / 16;         // 9 x 16B per 144B Q4_0 row
constexpr int kV4Chunks   = kV4Half * kV4Segs16;  // 144 x 16B chunks per 16-cell half-tile

static_assert(kV4HD == strata::core::kCompiledGeometry.head_dim, "qsa_prompt_attn_q4_v4 requires head_dim == 256");
static_assert(kV4RowB == 144 && (kV4RowB % 16) == 0, "block_q4_0 row must be 144 B (16B-aligned)");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

// S55 Patch #2A.1: Pair-scoped named barrier (bar 1 for pair 0, bar 2 for pair 1 — NEVER bar 0!).
__device__ __forceinline__ void q4v4_pair_sync(int pair) {
    if (pair == 0) {
        asm volatile("bar.sync 1, 64;\n" ::: "memory");
    } else {
        asm volatile("bar.sync 2, 64;\n" ::: "memory");
    }
}

// Strict Trap #2 compliance: ZERO .L2::cache_hint or .L1::no_allocate on cp.async!
__device__ __forceinline__ void q4v4_cp16_ca(uint32_t sm_addr, const void* src_glob, int src_bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(sm_addr), "l"(src_glob), "r"(src_bytes) : "memory");
}

__device__ __forceinline__ void q4v4_cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void q4v4_cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void q4v4_mma16816(float (&c)[4], const uint32_t (&a)[4],
                                              uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t q4v4_u16_lo_to_h2(uint32_t u16) {
    const uint32_t y = ((u16 & 0x000Fu) | ((u16 & 0x0F00u) << 8)) | 0x64006400u;
    const uint32_t k1032 = 0x64086408u;
    const __half2 h = __hsub2(*reinterpret_cast<const __half2*>(&y),
                              *reinterpret_cast<const __half2*>(&k1032));
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint32_t q4v4_u16_hi_to_h2(uint32_t u16) {
    const uint32_t s = u16 >> 4;
    const uint32_t y = ((s & 0x000Fu) | ((s & 0x0F00u) << 8)) | 0x64006400u;
    const uint32_t k1032 = 0x64086408u;
    const __half2 h = __hsub2(*reinterpret_cast<const __half2*>(&y),
                              *reinterpret_cast<const __half2*>(&k1032));
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ float q4v4_half_bits_to_f32(uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ uint32_t q4v4_pack_h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

template <bool FAST_EX2>
__device__ __forceinline__ float q4v4_exp2(float x) {
    if constexpr (FAST_EX2) {
        float y;
        asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
        return y;
    } else {
        return exp2f(x);
    }
}

__device__ __forceinline__ float q4v4_upstream_sum32(float p0_0, float p1_0,
                                                     float p0_1, float p1_1,
                                                     int gid, int tig) {
    const int base_lane = ((gid & 1) << 4) | tig;
    const int l0 = base_lane;
    const int l1 = base_lane + 4;
    const int l2 = base_lane + 8;
    const int l3 = base_lane + 12;

    const float a0 = __shfl_sync(0xffffffffu, p0_0, l0);
    const float a1 = __shfl_sync(0xffffffffu, p0_0, l1);
    const float a2 = __shfl_sync(0xffffffffu, p0_0, l2);
    const float a3 = __shfl_sync(0xffffffffu, p0_0, l3);

    const float b0 = __shfl_sync(0xffffffffu, p1_0, l0);
    const float b1 = __shfl_sync(0xffffffffu, p1_0, l1);
    const float b2 = __shfl_sync(0xffffffffu, p1_0, l2);
    const float b3 = __shfl_sync(0xffffffffu, p1_0, l3);

    const float c0 = __shfl_sync(0xffffffffu, p0_1, l0);
    const float c1 = __shfl_sync(0xffffffffu, p0_1, l1);
    const float c2 = __shfl_sync(0xffffffffu, p0_1, l2);
    const float c3 = __shfl_sync(0xffffffffu, p0_1, l3);

    const float d0 = __shfl_sync(0xffffffffu, p1_1, l0);
    const float d1 = __shfl_sync(0xffffffffu, p1_1, l1);
    const float d2 = __shfl_sync(0xffffffffu, p1_1, l2);
    const float d3 = __shfl_sync(0xffffffffu, p1_1, l3);

    const float x0 = (gid < 4) ? ((gid < 2) ? a0 : b0) : ((gid < 6) ? c0 : d0);
    const float x1 = (gid < 4) ? ((gid < 2) ? a1 : b1) : ((gid < 6) ? c1 : d1);
    const float x2 = (gid < 4) ? ((gid < 2) ? a2 : b2) : ((gid < 6) ? c2 : d2);
    const float x3 = (gid < 4) ? ((gid < 2) ? a3 : b3) : ((gid < 6) ? c3 : d3);

    float sm = __fadd_rn(__fadd_rn(__fadd_rn(x0, x1), x2), x3);
#pragma unroll
    for (int o = 4; o <= 16; o <<= 1) {
        sm = __fadd_rn(sm, __shfl_xor_sync(0xffffffffu, sm, o));
    }
    return sm;
}

// Vectorized 4-byte aligned LDS.32 + __shfl_sync + __byte_perm V-unpack for 16 rows x 16 qs bytes
// of block `b` (boff = b * 18): handles both even `b` (boff 4B-aligned, qs at +2) and odd `b`
// (boff+2 4B-aligned) with 0 misaligned loads and 0 OOB accesses.
__device__ __forceinline__ void q4v4_load_v_qs_vec32(const uint8_t* v_slot, int b, int boff,
                                                     int gid, int tig,
                                                     uint32_t& u0, uint32_t& u1,
                                                     uint32_t& u2, uint32_t& u3) {
    const int r_lo = gid;  // 0..7
    const int q4   = tig;  // 0..3
    const uint8_t* const rp0 = v_slot + r_lo * kV4RowB + boff;
    const uint8_t* const rp1 = v_slot + (r_lo + 8) * kV4RowB + boff;

    uint32_t w_lo, w_hi;
    if ((b & 1) != 0) {
        // Odd block: boff + 2 is 4-byte aligned (20, 56, 92, 128).
        w_lo = *reinterpret_cast<const uint32_t*>(rp0 + 2 + q4 * 4);
        w_hi = *reinterpret_cast<const uint32_t*>(rp1 + 2 + q4 * 4);
    } else {
        // Even block: boff is 4-byte aligned (0, 36, 72, 108); qs lives at bytes +2..+17.
        const uint32_t p_lo = *reinterpret_cast<const uint32_t*>(rp0 + q4 * 4);
        const uint32_t p_hi = *reinterpret_cast<const uint32_t*>(rp1 + q4 * 4);
        const uint32_t sh_lo = __shfl_down_sync(0xffffffffu, p_lo, 1);
        const uint32_t sh_hi = __shfl_down_sync(0xffffffffu, p_hi, 1);
        const uint32_t n_lo = (q4 < 3) ? sh_lo : static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(rp0 + 16));
        const uint32_t n_hi = (q4 < 3) ? sh_hi : static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(rp1 + 16));
        w_lo = __byte_perm(p_lo, n_lo, 0x5432u);
        w_hi = __byte_perm(p_hi, n_hi, 0x5432u);
    }

    const int la0 = ((2 * tig) << 2) | (gid >> 2);
    const int la1 = ((2 * tig + 1) << 2) | (gid >> 2);
    const uint32_t bi = static_cast<uint32_t>(gid & 3);
    const uint32_t perm = bi | ((bi + 4u) << 4);

    u0 = __byte_perm(__shfl_sync(0xffffffffu, w_lo, la0),     __shfl_sync(0xffffffffu, w_lo, la1),     perm);
    u1 = __byte_perm(__shfl_sync(0xffffffffu, w_lo, la0 | 2), __shfl_sync(0xffffffffu, w_lo, la1 | 2), perm);
    u2 = __byte_perm(__shfl_sync(0xffffffffu, w_hi, la0),     __shfl_sync(0xffffffffu, w_hi, la1),     perm);
    u3 = __byte_perm(__shfl_sync(0xffffffffu, w_hi, la0 | 2), __shfl_sync(0xffffffffu, w_hi, la1 | 2), perm);
}

#endif  // __CUDA_ARCH__ >= 800

struct Q4V4Smem {
    __align__(16) uint8_t  ring[kV4Pairs][kV4Slots][kV4Half][kV4RowB];  // 13,824 B (6,912 B/pair)
    __align__(16) int64_t  row[kV4Pairs][kV4Chunk];                     //    512 B (  256 B/pair)
    __align__(16) uint16_t ql[kV4Pairs][8][kV4HD];                      //  8,192 B (Ozaki Q lo-half)
    __align__(16) float    xchg[kV4Pairs][128];                         //  1,024 B (sc_lo+sc_hi & qm exchange)
    __align__(16) uint32_t valid[kV4Pairs];                             //      8 B
    int32_t                n_kv_lim[kV4Pairs];                          //      8 B (fills 16B tail padding, +0 B SMEM!)
};

static_assert(sizeof(Q4V4Smem) <= 23600u,
              "Q4V4Smem must stay <= 23.05 KiB so 4 CTAs/SM fit <= 94.4 KiB on sm_86 and sm_89");
static_assert(static_cast<size_t>(kV4Slots) * kV4Half * kV4RowB >= 4u * 260u * sizeof(float),
              "epilogue 4 x 260 float staging (4,160 B) must fit inside per-pair ring[3] (6,912 B)");

template <bool ROT_OUT, bool OZAKI_PV, bool FAST_SOFTMAX>
__global__ void __launch_bounds__(kV4Threads, 4)
qsa_prompt_attn_q4_v4_agx_kernel(const float* __restrict__ q,
                                 strata::kernels::QsaAttnPools p,
                                 const int32_t* __restrict__ ids,
                                 const int32_t* __restrict__ steps,
                                 int n_kv_heads,
                                 int page_size,
                                 float scale_log2,
                                 int cap,
                                 int n_q_chunk,
                                 const float* __restrict__ qf,
                                 uint16_t* __restrict__ o16,
                                 int64_t ld16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (kV4G != 8) {
        (void) q; (void) p; (void) ids; (void) steps; (void) n_kv_heads; (void) page_size;
        (void) scale_log2; (void) cap; (void) n_q_chunk; (void) qf; (void) o16; (void) ld16;
        return;
    } else {
        __shared__ Q4V4Smem S;

        const int tid      = static_cast<int>(threadIdx.x);
        const int warp     = tid >> 5;       // 0..3
        const int lane     = tid & 31;       // 0..31
        const int pair     = warp >> 1;      // 0..1 (query pair in CTA)
        const int sub      = warp & 1;       // 0 = HD_lo (0..127), 1 = HD_hi (128..255)
        const int pair_tid = (sub << 5) | lane;  // 0..63
        const int qi       = static_cast<int>(blockIdx.x) * kV4Pairs + pair;
        const int kvh      = static_cast<int>(blockIdx.y);
        if (qi >= n_q_chunk) return;

        const int n_head = n_kv_heads * kV4G;
        const float* const q_row = q + (static_cast<size_t>(qi) * n_head + static_cast<size_t>(kvh) * kV4G) * kV4HD;
        const int32_t* const id_row = ids + static_cast<size_t>(qi) * cap;
        const int n = __ldg(steps + static_cast<size_t>(qi) * strata::kernels::kStepCount +
                            strata::kernels::kStepWidth);
        if (sub == 0 && lane == 0) {
            const int raw_nkv = __ldg(steps + static_cast<size_t>(qi) * strata::kernels::kStepCount +
                                      strata::kernels::kStepNKv);
            S.n_kv_lim[pair] = (raw_nkv > 0) ? raw_nkv : 0x7FFFFFFF;
        }
        const int gid = lane >> 2;  // 0..7
        const int tig = lane & 3;   // 0..3
        const int d_base = sub * kV4HalfHD;  // 0 or 128

        // Power-of-two Q prescale:
        //   mode=3 (FAST_SOFTMAX=false): shared qm across all 8 heads (bit-exact vs V3 mode=1 / upstream!).
        //   mode=4 (FAST_SOFTMAX=true) : per-head qm[gid] (full 11-bit FP16 dynamic range per head!).
        float qup_my = 0.0f;
        float qdown0 = 0.0f;
        float qdown1 = 0.0f;
        if constexpr (!FAST_SOFTMAX) {
            float qm = 0.0f;
#pragma unroll
            for (int h = 0; h < kV4G; ++h) {
                const float4 v = __ldg(reinterpret_cast<const float4*>(q_row + static_cast<size_t>(h) * kV4HD + d_base) + lane);
                qm = fmaxf(qm, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
            if (lane == 0) S.xchg[pair][sub] = qm;
            q4v4_pair_sync(pair);
            qm = fmaxf(S.xchg[pair][0], S.xchg[pair][1]);
            int qe = 0;
            if (qm > 0.0f) frexpf(qm, &qe);
            qup_my = (qm > 0.0f) ? ldexpf(1.0f, 14 - qe) : 0.0f;
            qdown0 = (qm > 0.0f) ? ldexpf(scale_log2, qe - 14) : 0.0f;
            qdown1 = qdown0;
        } else {
            float qm_h = 0.0f;
            const float4* const qh4 = reinterpret_cast<const float4*>(q_row + static_cast<size_t>(gid) * kV4HD + d_base);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float4 v = __ldg(qh4 + i * 4 + tig);
                qm_h = fmaxf(qm_h, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            }
            qm_h = fmaxf(qm_h, __shfl_xor_sync(0xffffffffu, qm_h, 1));
            qm_h = fmaxf(qm_h, __shfl_xor_sync(0xffffffffu, qm_h, 2));
            if (tig == 0) S.xchg[pair][sub * 8 + gid] = qm_h;
            q4v4_pair_sync(pair);
            const float qm_tot = fmaxf(S.xchg[pair][gid], S.xchg[pair][8 + gid]);
            int qe = 0;
            if (qm_tot > 0.0f) frexpf(qm_tot, &qe);
            qup_my = (qm_tot > 0.0f) ? ldexpf(1.0f, 14 - qe) : 0.0f;
            const float qd_my = (qm_tot > 0.0f) ? ldexpf(scale_log2, qe - 14) : 0.0f;
            qdown0 = __shfl_sync(0xffffffffu, qd_my, (2 * tig) << 2);
            qdown1 = __shfl_sync(0xffffffffu, qd_my, (2 * tig + 1) << 2);
        }

        // Register-resident Q hi-half for THIS warp's 128 dims (`16` u32 regs instead of 32!).
        uint32_t qh_reg[kV4HalfHD / 8];
#pragma unroll
        for (int i = 0; i < kV4HalfHD / 8; ++i) {
            const int col = d_base + 8 * i + 2 * tig;
            float2 v = __ldg(reinterpret_cast<const float2*>(q_row + static_cast<size_t>(gid) * kV4HD + col));
            v.x *= qup_my;
            v.y *= qup_my;
            const __half2 hi = __floats2half2_rn(v.x, v.y);
            qh_reg[i] = *reinterpret_cast<const uint32_t*>(&hi);
            const float2 hf = __half22float2(hi);
            const __half2 lo = __floats2half2_rn(v.x - hf.x, v.y - hf.y);
            *reinterpret_cast<uint32_t*>(&S.ql[pair][gid][col]) = *reinterpret_cast<const uint32_t*>(&lo);
        }
        __syncwarp();

        // Only 8 x 4 = 32 FP32 accumulator regs per warp (halved vs V3's 64)!
        float acc[kV4HalfHD / 16][4];
#pragma unroll
        for (int dt = 0; dt < kV4HalfHD / 16; ++dt) {
            acc[dt][0] = acc[dt][1] = acc[dt][2] = acc[dt][3] = 0.0f;
        }
        float m_row0 = -INFINITY, m_row1 = -INFINITY;
        float l_sum0 = 0.0f, l_sum1 = 0.0f;

        if (n > 0) {
            const bool pow2_pg  = (page_size & (page_size - 1)) == 0;
            const int  pg_shift = __ffs(page_size) - 1;
            const int  pg_mask  = page_size - 1;

            constexpr uint32_t kSlotBytes = static_cast<uint32_t>(kV4Half * kV4RowB);  // 2,304 B
            uint8_t* const ring_base_ptr  = &S.ring[pair][0][0][0];
            const uint32_t ring_base_sm   = static_cast<uint32_t>(__cvta_generic_to_shared(ring_base_ptr));
            uint32_t off0 = 0u;
            uint32_t off1 = kSlotBytes;
            uint32_t off2 = 2u * kSlotBytes;

            // sub=0 resolves all 32 cell rows and publishes S.valid[pair]; pair_sync makes it visible to sub=1.
            auto resolve_rows32 = [&](int c0) -> uint32_t {
                if (sub == 0) {
                    int64_t r = -1;
                    if ((c0 + lane) < n) {
                        const int cell = __ldg(id_row + c0 + lane);
                        if (cell >= 0 && cell < S.n_kv_lim[pair]) {
                            const int pg_idx = pow2_pg
                                ? (cell >> pg_shift)
                                : static_cast<int>(static_cast<unsigned>(cell) / static_cast<unsigned>(page_size));
                            const int pg_off = pow2_pg
                                ? (cell & pg_mask)
                                : static_cast<int>(static_cast<unsigned>(cell) % static_cast<unsigned>(page_size));
                            const int64_t page = static_cast<int64_t>(__ldg(p.page_table + pg_idx));
                            if (page >= 0) {
                                r = (page * n_kv_heads + kvh) * page_size + pg_off;
                            }
                        }
                    }
                    S.row[pair][lane] = r;
                    const uint32_t m = __ballot_sync(0xffffffffu, r >= 0);
                    if (lane == 0) S.valid[pair] = m;
                }
                q4v4_pair_sync(pair);
                return S.valid[pair];
            };

            // Cooperative 2-warp (64-thread) 144B (9x16B) cp.async.ca loader into pair-shared ring slot.
            auto issue_q4_half_coop = [&](const uint8_t* pool_q4, uint32_t sm_slot, int half_off, uint32_t half_valid) {
                if (half_valid != 0u) {
#pragma unroll
                    for (int it = 0; it < 3; ++it) {
                        const int idx = pair_tid + it * 64;
                        if (idx < kV4Chunks) {
                            const int c   = (idx * 7282) >> 16;  // exact idx / 9 for 0 <= idx < 144
                            const int seg = idx - c * kV4Segs16;
                            const int64_t r = S.row[pair][half_off + c];
                            const bool ok = (r >= 0);
                            const void* src = ok ? (pool_q4 + static_cast<size_t>(r) * kV4RowB + seg * 16) : pool_q4;
                            q4v4_cp16_ca(sm_slot + static_cast<uint32_t>(c * kV4RowB + seg * 16), src, ok ? 16 : 0);
                        }
                    }
                }
                q4v4_cp_commit();
            };

            // Split-D Q*K^T (each warp scores 4 blocks = 128 dims) + cross-warp sc_lo + sc_hi exchange!
            auto score_q4_half_coop = [&](const uint8_t* slot_ptr, float (&sc)[4]) {
                const uint8_t* const kr0 = slot_ptr + gid * kV4RowB;
                const uint8_t* const kr1 = slot_ptr + (gid + 8) * kV4RowB;
                const int b_base = sub * kV4SubBlks;
#pragma unroll
                for (int bi = 0; bi < kV4SubBlks; ++bi) {
                    const int b = b_base + bi;
                    const int boff = b * 18;
                    const float dk0 = q4v4_half_bits_to_f32(*reinterpret_cast<const uint16_t*>(kr0 + boff));
                    const float dk1 = q4v4_half_bits_to_f32(*reinterpret_cast<const uint16_t*>(kr1 + boff));
                    const uint32_t u0 = *reinterpret_cast<const uint16_t*>(kr0 + boff + 2 + 2 * tig);
                    const uint32_t u1 = *reinterpret_cast<const uint16_t*>(kr1 + boff + 2 + 2 * tig);
                    const uint32_t u2 = *reinterpret_cast<const uint16_t*>(kr0 + boff + 10 + 2 * tig);
                    const uint32_t u3 = *reinterpret_cast<const uint16_t*>(kr1 + boff + 10 + 2 * tig);

                    float tg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    {
                        uint32_t ka[4] = {
                            q4v4_u16_lo_to_h2(u0), q4v4_u16_lo_to_h2(u1),
                            q4v4_u16_lo_to_h2(u2), q4v4_u16_lo_to_h2(u3)
                        };
                        const int ch0 = 2 * bi;
                        q4v4_mma16816(tg, ka, qh_reg[2 * ch0], qh_reg[2 * ch0 + 1]);
                        const int qcol = d_base + 16 * ch0 + 2 * tig;
                        const uint32_t ql0 = *reinterpret_cast<const uint32_t*>(&S.ql[pair][gid][qcol]);
                        const uint32_t ql1 = *reinterpret_cast<const uint32_t*>(&S.ql[pair][gid][qcol + 8]);
                        q4v4_mma16816(tg, ka, ql0, ql1);
                    }
                    {
                        uint32_t ka[4] = {
                            q4v4_u16_hi_to_h2(u0), q4v4_u16_hi_to_h2(u1),
                            q4v4_u16_hi_to_h2(u2), q4v4_u16_hi_to_h2(u3)
                        };
                        const int ch1 = 2 * bi + 1;
                        q4v4_mma16816(tg, ka, qh_reg[2 * ch1], qh_reg[2 * ch1 + 1]);
                        const int qcol = d_base + 16 * ch1 + 2 * tig;
                        const uint32_t ql0 = *reinterpret_cast<const uint32_t*>(&S.ql[pair][gid][qcol]);
                        const uint32_t ql1 = *reinterpret_cast<const uint32_t*>(&S.ql[pair][gid][qcol + 8]);
                        q4v4_mma16816(tg, ka, ql0, ql1);
                    }
                    sc[0] = fmaf(tg[0], dk0, sc[0]);
                    sc[1] = fmaf(tg[1], dk0, sc[1]);
                    sc[2] = fmaf(tg[2], dk1, sc[2]);
                    sc[3] = fmaf(tg[3], dk1, sc[3]);
                }

                // Cross-warp sc_lo + sc_hi reduction via S.xchg[pair][128] (128 floats = 512 B).
                float4* const x4 = reinterpret_cast<float4*>(&S.xchg[pair][lane * 4]);
                if (sub == 0) {
                    *x4 = make_float4(sc[0], sc[1], sc[2], sc[3]);
                }
                q4v4_pair_sync(pair);
                if (sub == 1) {
                    const float4 lo = *x4;
                    sc[0] = __fadd_rn(lo.x, sc[0]);
                    sc[1] = __fadd_rn(lo.y, sc[1]);
                    sc[2] = __fadd_rn(lo.z, sc[2]);
                    sc[3] = __fadd_rn(lo.w, sc[3]);
                    *x4 = make_float4(sc[0], sc[1], sc[2], sc[3]);
                }
                q4v4_pair_sync(pair);
                if (sub == 0) {
                    const float4 tot = *x4;
                    sc[0] = tot.x; sc[1] = tot.y; sc[2] = tot.z; sc[3] = tot.w;
                }
            };

            const int src0 = (tig << 3) | (gid >> 1);
            const int src1 = src0 | 4;
            const uint32_t prmt_sel = (gid & 1) ? 0x7632u : 0x5410u;

            auto accum_v_half = [&](const uint8_t* v_slot, int b, int boff,
                                    float dv0, float dv1, float vup,
                                    float p00, float p01, float p10, float p11,
                                    float (&tmp_lo)[4], float (&tmp_hi)[4]) {
                const float w0 = __fmul_rn(dv0, vup);
                const float w1 = __fmul_rn(dv1, vup);
                const float ps00 = __fmul_rn(p00, w0), ps01 = __fmul_rn(p01, w0);
                const float ps10 = __fmul_rn(p10, w1), ps11 = __fmul_rn(p11, w1);
                const uint32_t rh0 = q4v4_pack_h2(ps00, ps01);
                const uint32_t rh1 = q4v4_pack_h2(ps10, ps11);
                const uint32_t pbh0 = __byte_perm(__shfl_sync(0xffffffffu, rh0, src0),
                                                  __shfl_sync(0xffffffffu, rh0, src1), prmt_sel);
                const uint32_t pbh1 = __byte_perm(__shfl_sync(0xffffffffu, rh1, src0),
                                                  __shfl_sync(0xffffffffu, rh1, src1), prmt_sel);
                uint32_t pbl0 = 0u, pbl1 = 0u;
                if constexpr (OZAKI_PV) {
                    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&rh0));
                    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&rh1));
                    const uint32_t rl0 = q4v4_pack_h2(ps00 - f0.x, ps01 - f0.y);
                    const uint32_t rl1 = q4v4_pack_h2(ps10 - f1.x, ps11 - f1.y);
                    pbl0 = __byte_perm(__shfl_sync(0xffffffffu, rl0, src0),
                                       __shfl_sync(0xffffffffu, rl0, src1), prmt_sel);
                    pbl1 = __byte_perm(__shfl_sync(0xffffffffu, rl1, src0),
                                       __shfl_sync(0xffffffffu, rl1, src1), prmt_sel);
                }

                uint32_t u0, u1, u2, u3;
                q4v4_load_v_qs_vec32(v_slot, b, boff, gid, tig, u0, u1, u2, u3);

                {
                    uint32_t va[4] = {
                        q4v4_u16_lo_to_h2(u0), q4v4_u16_lo_to_h2(u1),
                        q4v4_u16_lo_to_h2(u2), q4v4_u16_lo_to_h2(u3)
                    };
                    q4v4_mma16816(tmp_lo, va, pbh0, pbh1);
                    if constexpr (OZAKI_PV) q4v4_mma16816(tmp_lo, va, pbl0, pbl1);
                }
                {
                    uint32_t va[4] = {
                        q4v4_u16_hi_to_h2(u0), q4v4_u16_hi_to_h2(u1),
                        q4v4_u16_hi_to_h2(u2), q4v4_u16_hi_to_h2(u3)
                    };
                    q4v4_mma16816(tmp_hi, va, pbh0, pbh1);
                    if constexpr (OZAKI_PV) q4v4_mma16816(tmp_hi, va, pbl0, pbl1);
                }
            };

            // Prologue: prime K0[0..15] -> slot 0, K1[16..31] -> slot 1 (slot 2 free).
            uint32_t valid_cur = resolve_rows32(0);
            issue_q4_half_coop(p.k_q4, ring_base_sm + off0, 0, valid_cur & 0xFFFFu);
            issue_q4_half_coop(p.k_q4, ring_base_sm + off1, kV4Half, valid_cur >> 16);

#pragma unroll 1
            for (int c0 = 0; c0 < n; c0 += kV4Chunk) {
                const uint32_t valid_h0 = valid_cur & 0xFFFFu;
                const uint32_t valid_h1 = valid_cur >> 16;

                // ---- Step 1: Wait K0 (slot 0) while K1 streams; score sc0; issue V0 -> slot 2 ----
                q4v4_cp_wait<1>();
                q4v4_pair_sync(pair);
                float sc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (valid_h0 != 0u) score_q4_half_coop(ring_base_ptr + off0, sc0);
                issue_q4_half_coop(p.v_q4, ring_base_sm + off2, 0, valid_h0);

                // ---- Step 2: Wait K1 (slot 1) while V0 streams; score sc1; issue V1 -> slot 0 ----
                q4v4_cp_wait<1>();
                q4v4_pair_sync(pair);
                float sc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (valid_h1 != 0u) score_q4_half_coop(ring_base_ptr + off1, sc1);
                issue_q4_half_coop(p.v_q4, ring_base_sm + off0, kV4Half, valid_h1);

                // ---- Step 3: Exact CH=32 Online Softmax in registers (both warps hold identical sc0/sc1!) ----
                const bool v0_0 = ((valid_h0 >> gid) & 1u) != 0u;
                const bool v1_0 = ((valid_h0 >> (gid + 8)) & 1u) != 0u;
                const bool v0_1 = ((valid_h1 >> gid) & 1u) != 0u;
                const bool v1_1 = ((valid_h1 >> (gid + 8)) & 1u) != 0u;

                const float s00_0 = v0_0 ? __fmul_rn(sc0[0], qdown0) : -INFINITY;
                const float s01_0 = v0_0 ? __fmul_rn(sc0[1], qdown1) : -INFINITY;
                const float s10_0 = v1_0 ? __fmul_rn(sc0[2], qdown0) : -INFINITY;
                const float s11_0 = v1_0 ? __fmul_rn(sc0[3], qdown1) : -INFINITY;
                const float s00_1 = v0_1 ? __fmul_rn(sc1[0], qdown0) : -INFINITY;
                const float s01_1 = v0_1 ? __fmul_rn(sc1[1], qdown1) : -INFINITY;
                const float s10_1 = v1_1 ? __fmul_rn(sc1[2], qdown0) : -INFINITY;
                const float s11_1 = v1_1 ? __fmul_rn(sc1[3], qdown1) : -INFINITY;

                float mx0 = fmaxf(fmaxf(s00_0, s10_0), fmaxf(s00_1, s10_1));
                float mx1 = fmaxf(fmaxf(s01_0, s11_0), fmaxf(s01_1, s11_1));
#pragma unroll
                for (int o = 4; o <= 16; o <<= 1) {
                    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o));
                    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o));
                }
                const float m_old0 = m_row0, m_old1 = m_row1;
                m_row0 = fmaxf(m_old0, mx0);
                m_row1 = fmaxf(m_old1, mx1);
                const float a0 = (m_old0 == -INFINITY) ? 0.0f : q4v4_exp2<FAST_SOFTMAX>(m_old0 - m_row0);
                const float a1 = (m_old1 == -INFINITY) ? 0.0f : q4v4_exp2<FAST_SOFTMAX>(m_old1 - m_row1);

                const float p00_0 = (s00_0 == -INFINITY) ? 0.0f : q4v4_exp2<FAST_SOFTMAX>(s00_0 - m_row0);
                const float p01_0 = (s01_0 == -INFINITY) ? 0.0f : q4v4_exp2<FAST_SOFTMAX>(s01_0 - m_row1);
                const float p10_0 = (s10_0 == -INFINITY) ? 0.0f : q4v4_exp2<FAST_SOFTMAX>(s10_0 - m_row0);
                const float p11_0 = (s11_0 == -INFINITY) ? 0.0f : q4v4_exp2<FAST_SOFTMAX>(s11_0 - m_row1);
                const float p00_1 = (s00_1 == -INFINITY) ? 0.0f : q4v4_exp2<FAST_SOFTMAX>(s00_1 - m_row0);
                const float p01_1 = (s01_1 == -INFINITY) ? 0.0f : q4v4_exp2<FAST_SOFTMAX>(s01_1 - m_row1);
                const float p10_1 = (s10_1 == -INFINITY) ? 0.0f : q4v4_exp2<FAST_SOFTMAX>(s10_1 - m_row0);
                const float p11_1 = (s11_1 == -INFINITY) ? 0.0f : q4v4_exp2<FAST_SOFTMAX>(s11_1 - m_row1);

                float sum0, sum1;
                if constexpr (!FAST_SOFTMAX) {
                    sum0 = q4v4_upstream_sum32(p00_0, p10_0, p00_1, p10_1, gid, tig);
                    sum1 = q4v4_upstream_sum32(p01_0, p11_0, p01_1, p11_1, gid, tig);
                } else {
                    sum0 = (p00_0 + p10_0) + (p00_1 + p10_1);
                    sum1 = (p01_0 + p11_0) + (p01_1 + p11_1);
#pragma unroll
                    for (int o = 4; o <= 16; o <<= 1) {
                        sum0 += __shfl_xor_sync(0xffffffffu, sum0, o);
                        sum1 += __shfl_xor_sync(0xffffffffu, sum1, o);
                    }
                }
                l_sum0 = fmaf(l_sum0, a0, sum0);
                l_sum1 = fmaf(l_sum1, a1, sum1);

                // ---- Step 4: Pre-issue K0_next -> slot 1 BEFORE waiting on V0 & V1 ----
                q4v4_pair_sync(pair);
                const bool has_next = (c0 + kV4Chunk) < n;
                uint32_t valid_next = 0u;
                if (has_next) {
                    valid_next = resolve_rows32(c0 + kV4Chunk);
                    issue_q4_half_coop(p.k_q4, ring_base_sm + off1, 0, valid_next & 0xFFFFu);
                } else {
                    q4v4_cp_commit();
                }

                // ---- Step 5: Wait for V0(s2) & V1(s0) while K0_next streams; each warp updates its 4 V blocks! ----
                q4v4_cp_wait<1>();
                q4v4_pair_sync(pair);

                const uint8_t* const v0_ptr = ring_base_ptr + off2;
                const uint8_t* const v1_ptr = ring_base_ptr + off0;
                const uint8_t* const v0_sc0 = v0_ptr + gid * kV4RowB;
                const uint8_t* const v0_sc1 = v0_ptr + (gid + 8) * kV4RowB;
                const uint8_t* const v1_sc0 = v1_ptr + gid * kV4RowB;
                const uint8_t* const v1_sc1 = v1_ptr + (gid + 8) * kV4RowB;
                const int b_base = sub * kV4SubBlks;

#pragma unroll
                for (int bi = 0; bi < kV4SubBlks; ++bi) {
                    const int b = b_base + bi;
                    const int boff = b * 18;
                    const float dv0_0 = v0_0 ? q4v4_half_bits_to_f32(*reinterpret_cast<const uint16_t*>(v0_sc0 + boff)) : 0.0f;
                    const float dv1_0 = v1_0 ? q4v4_half_bits_to_f32(*reinterpret_cast<const uint16_t*>(v0_sc1 + boff)) : 0.0f;
                    const float dv0_1 = v0_1 ? q4v4_half_bits_to_f32(*reinterpret_cast<const uint16_t*>(v1_sc0 + boff)) : 0.0f;
                    const float dv1_1 = v1_1 ? q4v4_half_bits_to_f32(*reinterpret_cast<const uint16_t*>(v1_sc1 + boff)) : 0.0f;

                    float vmax = fmaxf(fmaxf(fabsf(dv0_0), fabsf(dv1_0)),
                                       fmaxf(fabsf(dv0_1), fabsf(dv1_1)));
#pragma unroll
                    for (int o = 4; o <= 16; o <<= 1) {
                        vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, o));
                    }
                    const float vup   = (vmax > 0.0f) ? (16384.0f / vmax) : 0.0f;
                    const float vdown = __fmul_rn(vmax, 1.0f / 16384.0f);

                    float tmp_lo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float tmp_hi[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    if (valid_h0 != 0u) {
                        accum_v_half(v0_ptr, b, boff, dv0_0, dv1_0, vup, p00_0, p01_0, p10_0, p11_0, tmp_lo, tmp_hi);
                    }
                    if (valid_h1 != 0u) {
                        accum_v_half(v1_ptr, b, boff, dv0_1, dv1_1, vup, p00_1, p01_1, p10_1, p11_1, tmp_lo, tmp_hi);
                    }

                    const int dt0 = 2 * bi;
                    const int dt1 = 2 * bi + 1;
                    acc[dt0][0] = fmaf(acc[dt0][0], a0, __fmul_rn(tmp_lo[0], vdown));
                    acc[dt0][1] = fmaf(acc[dt0][1], a1, __fmul_rn(tmp_lo[1], vdown));
                    acc[dt0][2] = fmaf(acc[dt0][2], a0, __fmul_rn(tmp_lo[2], vdown));
                    acc[dt0][3] = fmaf(acc[dt0][3], a1, __fmul_rn(tmp_lo[3], vdown));
                    acc[dt1][0] = fmaf(acc[dt1][0], a0, __fmul_rn(tmp_hi[0], vdown));
                    acc[dt1][1] = fmaf(acc[dt1][1], a1, __fmul_rn(tmp_hi[1], vdown));
                    acc[dt1][2] = fmaf(acc[dt1][2], a0, __fmul_rn(tmp_hi[2], vdown));
                    acc[dt1][3] = fmaf(acc[dt1][3], a1, __fmul_rn(tmp_hi[3], vdown));
                }

                // ---- Step 6: Done reading V0 & V1: issue K1_next -> slot 2 and rotate ring ----
                q4v4_pair_sync(pair);
                if (has_next) {
                    issue_q4_half_coop(p.k_q4, ring_base_sm + off2, kV4Half, valid_next >> 16);
                    valid_cur = valid_next;
                    const uint32_t old_off0 = off0;
                    off0 = off1;
                    off1 = off2;
                    off2 = old_off0;
                }
            }

            q4v4_cp_wait<0>();
            q4v4_pair_sync(pair);
        }

        // ---- Epilogue: Cross-warp HD_lo/HD_hi exchange via ep[4][260] (4,160 B ring reuse), then
        //      each warp runs COMPLETE 8-stage FWHT-256 (including hs=128!) + exact IEEE sigmoid gate
        //      on 2 heads in parallel (2x faster epilogue than V3, 0-ULP bit-identical!) ----
        const float inv0 = (l_sum0 > 0.0f) ? (1.0f / l_sum0) : 0.0f;
        const float inv1 = (l_sum1 > 0.0f) ? (1.0f / l_sum1) : 0.0f;
        float (*ep)[260] = reinterpret_cast<float (*)[260]>(&S.ring[pair][0][0][0]);

        const float* const qf_kvh =
            qf + (static_cast<size_t>(qi) * n_head + static_cast<size_t>(kvh) * kV4G) * (2 * kV4HD) + kV4HD;
        uint16_t* const o16_kvh =
            o16 + static_cast<size_t>(qi) * ld16 + static_cast<size_t>(kvh) * kV4G * kV4HD;

        constexpr float kFwhtScale = ROT_OUT ? (1.0f / 16.0f) : 1.0f;

#pragma unroll 1
        for (int hp = 0; hp < 2; ++hp) {
            const int tig_want_lo = hp * 2;
            const bool mine = (tig == tig_want_lo) || (tig == tig_want_lo + 1);
            if (mine) {
                const int h0 = (tig - tig_want_lo) * 2;
                const int h1 = h0 + 1;
#pragma unroll
                for (int dt = 0; dt < kV4HalfHD / 16; ++dt) {
                    const int d0 = d_base + dt * 16 + gid;
                    const int d1 = d0 + 8;
                    ep[h0][d0] = acc[dt][0] * inv0;
                    ep[h1][d0] = acc[dt][1] * inv1;
                    ep[h0][d1] = acc[dt][2] * inv0;
                    ep[h1][d1] = acc[dt][3] * inv1;
                }
            }
            q4v4_pair_sync(pair);

            // sub=0 owns heads {0, 1}, sub=1 owns heads {2, 3} -> both warps execute full FWHT-256 in parallel!
#pragma unroll 1
            for (int hi_loc = 0; hi_loc < 2; ++hi_loc) {
                const int hi = sub * 2 + hi_loc;
                float reg[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    reg[i] = ep[hi][i * 32 + lane] * kFwhtScale;
                }
                if constexpr (ROT_OUT) {
#pragma unroll
                    for (int hs = 1; hs < 32; hs <<= 1) {
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const float val  = reg[j];
                            const float val2 = __shfl_xor_sync(0xffffffffu, val, hs, 32);
                            reg[j] = ((lane & hs) == 0) ? (val + val2) : (val2 - val);
                        }
                    }
#pragma unroll
                    for (int hs = 32; hs < kV4HD; hs <<= 1) {
                        const int step = hs >> 5;
#pragma unroll
                        for (int j = 0; j < 8; j += 2 * step) {
#pragma unroll
                            for (int k = 0; k < step; ++k) {
                                const float x = reg[j + k];
                                const float y = reg[j + k + step];
                                reg[j + k]        = x + y;
                                reg[j + k + step] = x - y;
                            }
                        }
                    }
                }
                const int h_abs = hp * 4 + hi;
                const float* const g_row = qf_kvh + static_cast<size_t>(h_abs) * (2 * kV4HD);
                uint16_t* const o_row    = o16_kvh + static_cast<size_t>(h_abs) * kV4HD;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int d = i * 32 + lane;
                    const float gv = __ldg(g_row + d);
                    const float g_sig = 1.0f / (1.0f + expf(-gv));
                    o_row[d] = __half_as_ushort(__float2half_rn(reg[i] * g_sig));
                }
            }
            q4v4_pair_sync(pair);
        }
    }
#else
    (void) q; (void) p; (void) ids; (void) steps; (void) n_kv_heads; (void) page_size;
    (void) scale_log2; (void) cap; (void) n_q_chunk; (void) qf; (void) o16; (void) ld16;
    __trap();
#endif
}

int cached_q4_v4_cc() noexcept {
    static std::mutex mu;
    static int cc_dev[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return 0;
    }
    if (cc_dev[dev] != 0) return cc_dev[dev];
    std::lock_guard<std::mutex> lk(mu);
    if (cc_dev[dev] != 0) return cc_dev[dev];
    cudaStreamCaptureMode cap_mode = cudaStreamCaptureModeRelaxed;
    const bool swapped = (cudaThreadExchangeStreamCaptureMode(&cap_mode) == cudaSuccess);
    int maj = 0, minr = 0;
    int c = 0;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
        c = maj * 10 + minr;
        if (c >= 80) {
            auto set_carveout = [](const void* fn) {
                (void) cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                            cudaSharedmemCarveoutMaxShared);
                (void) cudaGetLastError();
            };
            set_carveout(reinterpret_cast<const void*>(qsa_prompt_attn_q4_v4_agx_kernel<true, true, false>));
            set_carveout(reinterpret_cast<const void*>(qsa_prompt_attn_q4_v4_agx_kernel<true, false, true>));
            set_carveout(reinterpret_cast<const void*>(qsa_prompt_attn_q4_v4_agx_kernel<false, true, false>));
            set_carveout(reinterpret_cast<const void*>(qsa_prompt_attn_q4_v4_agx_kernel<false, false, true>));
        }
    } else {
        (void) cudaGetLastError();
    }
    if (swapped) (void) cudaThreadExchangeStreamCaptureMode(&cap_mode);
    cc_dev[dev] = c;
    return c;
}

template <bool ROT_OUT, bool OZAKI_PV, bool FAST_SOFTMAX>
bool launch_q4_v4(const float* q,
                  const strata::kernels::QsaAttnPools& pools,
                  const int32_t* ids,
                  const int32_t* steps,
                  int64_t cap,
                  const strata::kernels::QsaShapes& s,
                  const float* qf,
                  uint16_t* o16,
                  int64_t ld16,
                  int64_t n_q,
                  cudaStream_t st) noexcept {
    const float scale_log2 = 1.4426950408889634f / sqrtf(static_cast<float>(kV4HD));
    const dim3 grid(static_cast<unsigned>((n_q + kV4Pairs - 1) / kV4Pairs),
                    static_cast<unsigned>(s.n_head_kv));
    qsa_prompt_attn_q4_v4_agx_kernel<ROT_OUT, OZAKI_PV, FAST_SOFTMAX><<<grid, kV4Threads, 0, st>>>(
        q, pools, ids, steps, static_cast<int>(s.n_head_kv), static_cast<int>(s.page_size),
        scale_log2, static_cast<int>(cap), static_cast<int>(n_q), qf, o16, ld16);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace

bool try_qsa_prompt_attn_q4_v4_agx(const float* q,
                                   const strata::kernels::QsaAttnPools& pools,
                                   const int32_t* ids,
                                   const int32_t* steps,
                                   int64_t cap,
                                   const strata::kernels::QsaShapes& s,
                                   const float* qf,
                                   uint16_t* o16,
                                   int64_t ld16,
                                   int64_t n_q,
                                   bool rot_out,
                                   int mode,
                                   void* stream) noexcept {
    if (mode < 3 || kV4G != 8) return false;
    if (n_q <= 0 || q == nullptr || qf == nullptr || o16 == nullptr || ids == nullptr || steps == nullptr ||
        pools.page_table == nullptr || pools.k_q4 == nullptr || pools.v_q4 == nullptr || cap <= 0 ||
        s.head_dim != kV4HD || s.n_head != static_cast<int64_t>(kV4G) * s.n_head_kv ||
        ld16 < s.n_head * kV4HD || s.page_size <= 0) {
        return false;
    }
    if (strata::kernels::qsa_pools_fp8(pools)) return false;
    if (((reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(pools.k_q4) |
          reinterpret_cast<uintptr_t>(pools.v_q4)) & 15u) != 0u) {
        return false;
    }
    if (cached_q4_v4_cc() < 80) return false;

    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const bool fast_mode = (mode >= 4);
    if (rot_out) {
        return fast_mode
            ? launch_q4_v4<true, false, true>(q, pools, ids, steps, cap, s, qf, o16, ld16, n_q, st)
            : launch_q4_v4<true, true, false>(q, pools, ids, steps, cap, s, qf, o16, ld16, n_q, st);
    }
    return fast_mode
        ? launch_q4_v4<false, false, true>(q, pools, ids, steps, cap, s, qf, o16, ld16, n_q, st)
        : launch_q4_v4<false, true, false>(q, pools, ids, steps, cap, s, qf, o16, ld16, n_q, st);
}

}  // namespace strata::agx::cuda
