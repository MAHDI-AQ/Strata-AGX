// src/agx/cuda/qsa_prompt_attn_q4_v3_agx.cu - Warp-per-query Q4_0 Tensor-Core QSA prompt attention
// (`STRATA_PF_QSA_Q4_V3=1` Ozaki 0-ULP / `=2` 1-pass FP16, default 0) on sm_86 and sm_89.
// Compiled without `-use_fast_math` (0 B ptxas reg-spills, CUDA-Graph safe): 4 independent warps/CTA
// (zero `__syncthreads()` in K/V loop), CH=32 3-slot `cp.async.ca` Q4_0 SMEM ring, transposed
// `mma.m16n8k16` with `lop3.b32` Q4_0 unpack, and fused in-register FWHT-256 + sigmoid gate.

#include "strata/agx/env.hpp"
#include "strata/agx/ext_prefill.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <mutex>

namespace strata::agx::cuda {
namespace {

constexpr int kV3HD      = 256;
constexpr int kV3G       = static_cast<int>(strata::core::kCompiledGeometry.n_head /
                                            strata::core::kCompiledGeometry.n_head_kv);
constexpr int kV3Warps   = 4;
constexpr int kV3Threads = kV3Warps * 32;  // 128
constexpr int kV3Half    = 16;             // 16 KV cells per SMEM slot (matches m16n8k16 M=16)
constexpr int kV3Chunk   = 32;             // 32 KV cells per softmax/V-scale chunk (matches upstream CH=32)
constexpr int kV3Slots   = 3;              // 3-slot warp-private ring: V0+V1 resident while K0_next streams.
constexpr int kV3Q4Blks  = kV3HD / strata::kernels::QK4_0;  // 8
constexpr int kV3RowB    = kV3Q4Blks * static_cast<int>(sizeof(strata::kernels::block_q4_0));  // 144 B
constexpr int kV3Segs16  = kV3RowB / 16;   // 9 x 16B per 144B Q4_0 row
constexpr int kV3Chunks  = kV3Half * kV3Segs16;  // 144 x 16B chunks per 16-cell half-tile

static_assert(kV3HD == strata::core::kCompiledGeometry.head_dim, "qsa_prompt_attn_q4_v3 requires head_dim == 256");
static_assert(kV3RowB == 144 && (kV3RowB % 16) == 0, "block_q4_0 row must be 144 B (16B-aligned)");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

__device__ __forceinline__ void q4v3_cp16_ca(uint32_t sm_addr, const void* src_glob, int src_bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(sm_addr), "l"(src_glob), "r"(src_bytes) : "memory");
}

__device__ __forceinline__ void q4v3_cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void q4v3_cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void q4v3_mma16816(float (&c)[4], const uint32_t (&a)[4],
                                              uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t q4v3_movm_trans_b16(uint32_t x) {
    uint32_t y;
    asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(y) : "r"(x));
    return y;
}

// 2-op CUTLASS/Marlin exact conversion of two half2-spaced bytes (byte 0, byte 2 of x) ->
// half2(lo_nib(b0) - 8, lo_nib(b1) - 8). Exact 0-ULP for all nibbles n in 0..15.
__device__ __forceinline__ uint32_t q4v3_h2bytes_lo_to_h2(uint32_t x) {
    uint32_t y;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;\n" : "=r"(y) : "r"(x), "r"(0x000F000Fu), "r"(0x64006400u));
    const uint32_t k1032 = 0x64086408u;  // half2(1032.0h, 1032.0h)
    const __half2 h = __hsub2(*reinterpret_cast<const __half2*>(&y),
                              *reinterpret_cast<const __half2*>(&k1032));
    return *reinterpret_cast<const uint32_t*>(&h);
}

// 2-op CUTLASS/Marlin exact conversion of two half2-spaced bytes (byte 0, byte 2 of x) ->
// half2(hi_nib(b0) - 8, hi_nib(b1) - 8). Exact 0-ULP for all nibbles n in 0..15.
__device__ __forceinline__ uint32_t q4v3_h2bytes_hi_to_h2(uint32_t x) {
    uint32_t y, h;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;\n" : "=r"(y) : "r"(x), "r"(0x00F000F0u), "r"(0x64006400u));
    asm("fma.rn.f16x2 %0, %1, %2, %3;\n"   : "=r"(h) : "r"(y), "r"(0x2C002C00u), "r"(0xD480D480u));
    return h;
}

__device__ __forceinline__ float q4v3_half_bits_to_f32(uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ uint32_t q4v3_pack_h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

// 5-word (even b, boff+2 == 2 mod 4) / 4-word (odd b, boff+2 == 0 mod 4) aligned LDS.32 +
// movmatrix.m8n8.trans.b16 transpose of one 16-cell x 16-byte Q4_0 V-tile (0-way bank conflicts).
// Produces half2-spaced transposed byte registers for lane (gid = lane >> 2, tig = lane & 3):
//   d_top      bytes (0, 2) = (B[2*tig][2*gid],       B[2*tig + 1][2*gid])
//   d_top >> 8 bytes (0, 2) = (B[2*tig][2*gid + 1],   B[2*tig + 1][2*gid + 1])
//   d_bot      bytes (0, 2) = (B[2*tig + 8][2*gid],   B[2*tig + 9][2*gid])
//   d_bot >> 8 bytes (0, 2) = (B[2*tig + 8][2*gid+1], B[2*tig + 9][2*gid + 1])
// MMA output M-rows therefore map to dims d0 = dt*16 + 2*gid and d1 = d0 + 1 (0-ULP exact).
template <bool EVEN_B>
__device__ __forceinline__ void q4v3_load_v_trans(const uint8_t* v_slot, int boff,
                                                  int gid, int tig,
                                                  uint32_t& d_top, uint32_t& d_bot) {
    uint32_t a_top, a_bot;
    if constexpr (EVEN_B) {
        const uint32_t* const rw_top = reinterpret_cast<const uint32_t*>(v_slot + gid * kV3RowB + boff);
        const uint32_t* const rw_bot = reinterpret_cast<const uint32_t*>(v_slot + (gid + 8) * kV3RowB + boff);
        const uint32_t t0 = rw_top[tig];
        const uint32_t t1 = rw_top[tig + 1];
        const uint32_t b0 = rw_bot[tig];
        const uint32_t b1 = rw_bot[tig + 1];
        a_top = __funnelshift_r(t0, t1, 16);
        a_bot = __funnelshift_r(b0, b1, 16);
    } else {
        const uint32_t* const rw_top = reinterpret_cast<const uint32_t*>(v_slot + gid * kV3RowB + boff + 2);
        const uint32_t* const rw_bot = reinterpret_cast<const uint32_t*>(v_slot + (gid + 8) * kV3RowB + boff + 2);
        a_top = rw_top[tig];
        a_bot = rw_bot[tig];
    }
    d_top = q4v3_movm_trans_b16(a_top);
    d_bot = q4v3_movm_trans_b16(a_bot);
}

// Accumulate one 16-cell V half-tile for block `b` into `tmp_lo` (dims 0..15) and `tmp_hi` (16..31).
template <bool OZAKI, bool EVEN_B>
__device__ __forceinline__ void q4v3_accum_v_half(const uint8_t* v_slot, int boff,
                                                  int gid, int tig,
                                                  float dv0, float dv1, float vup,
                                                  float p00, float p01, float p10, float p11,
                                                  float (&tmp_lo)[4], float (&tmp_hi)[4]) {
    const float w0 = __fmul_rn(dv0, vup);
    const float w1 = __fmul_rn(dv1, vup);
    const float ps00 = __fmul_rn(p00, w0), ps01 = __fmul_rn(p01, w0);
    const float ps10 = __fmul_rn(p10, w1), ps11 = __fmul_rn(p11, w1);
    const uint32_t rh0  = q4v3_pack_h2(ps00, ps01);
    const uint32_t rh1  = q4v3_pack_h2(ps10, ps11);
    const uint32_t pbh0 = q4v3_movm_trans_b16(rh0);
    const uint32_t pbh1 = q4v3_movm_trans_b16(rh1);
    uint32_t pbl0 = 0u, pbl1 = 0u;
    if constexpr (OZAKI) {
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&rh0));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&rh1));
        const uint32_t rl0 = q4v3_pack_h2(ps00 - f0.x, ps01 - f0.y);
        const uint32_t rl1 = q4v3_pack_h2(ps10 - f1.x, ps11 - f1.y);
        pbl0 = q4v3_movm_trans_b16(rl0);
        pbl1 = q4v3_movm_trans_b16(rl1);
    }

    uint32_t d_top, d_bot;
    q4v3_load_v_trans<EVEN_B>(v_slot, boff, gid, tig, d_top, d_bot);
    const uint32_t d_top_s8 = d_top >> 8;
    const uint32_t d_bot_s8 = d_bot >> 8;

    {
        uint32_t va[4];
        va[0] = q4v3_h2bytes_lo_to_h2(d_top);
        va[1] = q4v3_h2bytes_lo_to_h2(d_top_s8);
        va[2] = q4v3_h2bytes_lo_to_h2(d_bot);
        va[3] = q4v3_h2bytes_lo_to_h2(d_bot_s8);
        q4v3_mma16816(tmp_lo, va, pbh0, pbh1);
        if constexpr (OZAKI) q4v3_mma16816(tmp_lo, va, pbl0, pbl1);
    }
    {
        uint32_t va[4];
        va[0] = q4v3_h2bytes_hi_to_h2(d_top);
        va[1] = q4v3_h2bytes_hi_to_h2(d_top_s8);
        va[2] = q4v3_h2bytes_hi_to_h2(d_bot);
        va[3] = q4v3_h2bytes_hi_to_h2(d_bot_s8);
        q4v3_mma16816(tmp_hi, va, pbh0, pbh1);
        if constexpr (OZAKI) q4v3_mma16816(tmp_hi, va, pbl0, pbl1);
    }
}

// Bit-exact match to upstream `qsa_prompt_attn.cu` CH=32 softmax sum reduction:
// lane (gid=sub, tig) forms (((0 + p[4*sub+0]) + p[4*sub+1]) + p[4*sub+2]) + p[4*sub+3]
// and reduces across sub=0..7 via xor {1, 2, 4} (lane xor {4, 8, 16}).
__device__ __forceinline__ float q4v3_upstream_sum32(float p0_0, float p1_0,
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

#endif  // __CUDA_ARCH__ >= 800

template <bool OZAKI>
struct Q4V3Smem;

template <>
struct Q4V3Smem<false> {
    __align__(16) uint8_t ring[kV3Warps][kV3Slots][kV3Half][kV3RowB];  // 27,648 B (6,912 B/warp)
    __align__(16) int64_t row[kV3Warps][kV3Chunk];                     //  1,024 B (  256 B/warp)
};

template <>
struct Q4V3Smem<true> {
    __align__(16) uint8_t  ring[kV3Warps][kV3Slots][kV3Half][kV3RowB];  // 27,648 B
    __align__(16) int64_t  row[kV3Warps][kV3Chunk];                     //  1,024 B
    __align__(16) uint16_t ql[kV3Warps][8][kV3HD];                      // 16,384 B (Ozaki Q lo-half)
};

static_assert(sizeof(Q4V3Smem<false>) == 28672u, "Q4V3Smem<false> must fit 3 CTAs/SM (<= 32 KiB)");
static_assert(sizeof(Q4V3Smem<true>)  == 45056u, "Q4V3Smem<true> must fit <= 48 KiB static SMEM (2 CTAs/SM)");
static_assert(static_cast<size_t>(kV3Slots) * kV3Half * kV3RowB >= 4u * 260u * sizeof(float),
              "epilogue 4 x 260 float staging must fit inside per-warp ring[3]");

template <bool ROT_OUT, bool OZAKI>
__global__ void __launch_bounds__(kV3Threads, 2)
qsa_prompt_attn_q4_v3_agx_kernel(const float* __restrict__ q,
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
    if constexpr (kV3G != 8) {
        (void) q; (void) p; (void) ids; (void) steps; (void) n_kv_heads; (void) page_size;
        (void) scale_log2; (void) cap; (void) n_q_chunk; (void) qf; (void) o16; (void) ld16;
        return;
    } else {
        __shared__ Q4V3Smem<OZAKI> S;

        const int warp = static_cast<int>(threadIdx.x) >> 5;
        const int lane = static_cast<int>(threadIdx.x) & 31;
        const int qi   = static_cast<int>(blockIdx.x) * kV3Warps + warp;
        const int kvh  = static_cast<int>(blockIdx.y);
        if (qi >= n_q_chunk) return;

        const int n_head = n_kv_heads * kV3G;
        const float* const q_row = q + (static_cast<size_t>(qi) * n_head + static_cast<size_t>(kvh) * kV3G) * kV3HD;
        const int32_t* const id_row = ids + static_cast<size_t>(qi) * cap;
        const int n = __ldg(steps + static_cast<size_t>(qi) * strata::kernels::kStepCount +
                            strata::kernels::kStepWidth);
        const int gid = lane >> 2;  // 0..7
        const int tig = lane & 3;   // 0..3

        // Exact power-of-two Q prescale into [8192, 16384) (keeps hi/lo out of FP16 subnormals).
        float qm = 0.0f;
#pragma unroll
        for (int i = 0; i < (kV3G * kV3HD) / (32 * 4); ++i) {
            const float4 v = __ldg(reinterpret_cast<const float4*>(q_row) + i * 32 + lane);
            qm = fmaxf(qm, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
        int qe = 0;
        if (qm > 0.0f) frexpf(qm, &qe);
        const float qup   = (qm > 0.0f) ? ldexpf(1.0f, 14 - qe) : 0.0f;
        const float qdown = (qm > 0.0f) ? ldexpf(scale_log2, qe - 14) : 0.0f;

        // Register-resident Q hi-half (`B` fragments for m16n8k16: head = gid, 256 dims across 32 u32 regs).
        uint32_t qh_reg[kV3HD / 8];
#pragma unroll
        for (int i = 0; i < kV3HD / 8; ++i) {
            const int col = 8 * i + 2 * tig;
            float2 v = __ldg(reinterpret_cast<const float2*>(q_row + static_cast<size_t>(gid) * kV3HD + col));
            v.x *= qup;
            v.y *= qup;
            const __half2 hi = __floats2half2_rn(v.x, v.y);
            qh_reg[i] = *reinterpret_cast<const uint32_t*>(&hi);
            if constexpr (OZAKI) {
                const float2 hf = __half22float2(hi);
                const __half2 lo = __floats2half2_rn(v.x - hf.x, v.y - hf.y);
                *reinterpret_cast<uint32_t*>(&S.ql[warp][gid][col]) = *reinterpret_cast<const uint32_t*>(&lo);
            }
        }
        if constexpr (OZAKI) __syncwarp();

        float acc[kV3HD / 16][4];
#pragma unroll
        for (int dt = 0; dt < kV3HD / 16; ++dt) {
            acc[dt][0] = acc[dt][1] = acc[dt][2] = acc[dt][3] = 0.0f;
        }
        float m_row0 = -INFINITY, m_row1 = -INFINITY;
        float l_sum0 = 0.0f, l_sum1 = 0.0f;

        if (n > 0) {
            const bool pow2_pg  = (page_size & (page_size - 1)) == 0;
            const int  pg_shift = __ffs(page_size) - 1;
            const int  pg_mask  = page_size - 1;

            constexpr uint32_t kSlotBytes = static_cast<uint32_t>(kV3Half * kV3RowB);  // 2,304 B
            uint8_t* const ring_base_ptr = &S.ring[warp][0][0][0];
            const uint32_t ring_base_sm  = static_cast<uint32_t>(__cvta_generic_to_shared(ring_base_ptr));
            uint32_t off0 = 0u;
            uint32_t off1 = kSlotBytes;
            uint32_t off2 = 2u * kSlotBytes;

            // All 32 lanes resolve all 32 cell rows of the CH=32 chunk in parallel (0 idle lanes).
            auto resolve_rows32 = [&](int c0) -> uint32_t {
                int64_t r = -1;
                if ((c0 + lane) < n) {
                    const int cell = __ldg(id_row + c0 + lane);
                    const int n_kv = __ldg(steps + static_cast<size_t>(qi) * strata::kernels::kStepCount +
                                           strata::kernels::kStepNKv);
                    if (cell >= 0 && (n_kv <= 0 || cell < n_kv)) {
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
                S.row[warp][lane] = r;
                __syncwarp();
                return __ballot_sync(0xffffffffu, r >= 0);
            };

            // Coalesced 9 x 16B cp.async.ca loader for one 16-row Q4_0 half-tile (`half_off` in {0, 16}).
            // Skips all 144 cp.async ops when `half_valid == 0` while still committing an empty group.
            auto issue_q4_half = [&](const uint8_t* pool_q4, uint32_t sm_slot, int half_off, uint32_t half_valid) {
                if (half_valid != 0u) {
#pragma unroll
                    for (int it = 0; it < 5; ++it) {
                        const int idx = lane + it * 32;
                        if (idx < kV3Chunks) {
                            const int c   = (idx * 7282) >> 16;  // exact idx / 9 for 0 <= idx < 144
                            const int seg = idx - c * kV3Segs16;
                            const int64_t r = S.row[warp][half_off + c];
                            const bool ok = (r >= 0);
                            const void* src = ok ? (pool_q4 + static_cast<size_t>(r) * kV3RowB + seg * 16) : pool_q4;
                            q4v3_cp16_ca(sm_slot + static_cast<uint32_t>(c * kV3RowB + seg * 16), src, ok ? 16 : 0);
                        }
                    }
                }
                q4v3_cp_commit();
            };

            // Exact Q * K^T over one 16-cell SMEM slot -> sc[4] = (cell={gid,gid+8} x head={2*tig,2*tig+1}).
            auto score_q4_half = [&](const uint8_t* slot_ptr, float (&sc)[4]) {
                const uint8_t* const kr0 = slot_ptr + gid * kV3RowB;
                const uint8_t* const kr1 = slot_ptr + (gid + 8) * kV3RowB;
#pragma unroll
                for (int b = 0; b < kV3Q4Blks; ++b) {
                    const int boff = b * 18;
                    const float dk0 = q4v3_half_bits_to_f32(*reinterpret_cast<const uint16_t*>(kr0 + boff));
                    const float dk1 = q4v3_half_bits_to_f32(*reinterpret_cast<const uint16_t*>(kr1 + boff));
                    const uint32_t u0 = *reinterpret_cast<const uint16_t*>(kr0 + boff + 2 + 2 * tig);
                    const uint32_t u1 = *reinterpret_cast<const uint16_t*>(kr1 + boff + 2 + 2 * tig);
                    const uint32_t u2 = *reinterpret_cast<const uint16_t*>(kr0 + boff + 10 + 2 * tig);
                    const uint32_t u3 = *reinterpret_cast<const uint16_t*>(kr1 + boff + 10 + 2 * tig);
                    const uint32_t x0 = __byte_perm(u0, 0u, 0x4140u);
                    const uint32_t x1 = __byte_perm(u1, 0u, 0x4140u);
                    const uint32_t x2 = __byte_perm(u2, 0u, 0x4140u);
                    const uint32_t x3 = __byte_perm(u3, 0u, 0x4140u);

                    float tg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    {
                        uint32_t ka[4];
                        ka[0] = q4v3_h2bytes_lo_to_h2(x0);
                        ka[1] = q4v3_h2bytes_lo_to_h2(x1);
                        ka[2] = q4v3_h2bytes_lo_to_h2(x2);
                        ka[3] = q4v3_h2bytes_lo_to_h2(x3);
                        const int ch0 = 2 * b;
                        q4v3_mma16816(tg, ka, qh_reg[2 * ch0], qh_reg[2 * ch0 + 1]);
                        if constexpr (OZAKI) {
                            const uint32_t ql0 = *reinterpret_cast<const uint32_t*>(&S.ql[warp][gid][16 * ch0 + 2 * tig]);
                            const uint32_t ql1 = *reinterpret_cast<const uint32_t*>(&S.ql[warp][gid][16 * ch0 + 8 + 2 * tig]);
                            q4v3_mma16816(tg, ka, ql0, ql1);
                        }
                    }
                    {
                        uint32_t ka[4];
                        ka[0] = q4v3_h2bytes_hi_to_h2(x0);
                        ka[1] = q4v3_h2bytes_hi_to_h2(x1);
                        ka[2] = q4v3_h2bytes_hi_to_h2(x2);
                        ka[3] = q4v3_h2bytes_hi_to_h2(x3);
                        const int ch1 = 2 * b + 1;
                        q4v3_mma16816(tg, ka, qh_reg[2 * ch1], qh_reg[2 * ch1 + 1]);
                        if constexpr (OZAKI) {
                            const uint32_t ql0 = *reinterpret_cast<const uint32_t*>(&S.ql[warp][gid][16 * ch1 + 2 * tig]);
                            const uint32_t ql1 = *reinterpret_cast<const uint32_t*>(&S.ql[warp][gid][16 * ch1 + 8 + 2 * tig]);
                            q4v3_mma16816(tg, ka, ql0, ql1);
                        }
                    }
                    sc[0] = fmaf(tg[0], dk0, sc[0]);
                    sc[1] = fmaf(tg[1], dk0, sc[1]);
                    sc[2] = fmaf(tg[2], dk1, sc[2]);
                    sc[3] = fmaf(tg[3], dk1, sc[3]);
                }
            };

            // Prologue: prime K0[0..15] -> slot 0, K1[16..31] -> slot 1 (slot 2 free). Queue: [K0, K1].
            uint32_t valid_cur = resolve_rows32(0);
            issue_q4_half(p.k_q4, ring_base_sm + off0, 0, valid_cur & 0xFFFFu);
            issue_q4_half(p.k_q4, ring_base_sm + off1, kV3Half, valid_cur >> 16);

#pragma unroll 1
            for (int c0 = 0; c0 < n; c0 += kV3Chunk) {
                const uint32_t valid_h0 = valid_cur & 0xFFFFu;
                const uint32_t valid_h1 = valid_cur >> 16;

                // ---- Step 1: Wait K0 (slot 0) while K1 (slot 1) streams; compute sc0; issue V0 -> slot 2 ----
                q4v3_cp_wait<1>();
                __syncwarp();
                float sc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (valid_h0 != 0u) score_q4_half(ring_base_ptr + off0, sc0);
                issue_q4_half(p.v_q4, ring_base_sm + off2, 0, valid_h0);  // Queue: [K1(s1), V0(s2)]

                // ---- Step 2: Wait K1 (slot 1) while V0 (slot 2) streams; compute sc1; issue V1 -> slot 0 ----
                q4v3_cp_wait<1>();
                __syncwarp();  // Also guarantees all lanes finished reading slot 0 (K0) in Step 1.
                float sc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (valid_h1 != 0u) score_q4_half(ring_base_ptr + off1, sc1);
                issue_q4_half(p.v_q4, ring_base_sm + off0, kV3Half, valid_h1);  // Queue: [V0(s2), V1(s0)]

                // ---- Step 3: Exact CH=32 Online Softmax in registers (overlaps V0 & V1 cp.async) ----
                const bool v0_0 = ((valid_h0 >> gid) & 1u) != 0u;
                const bool v1_0 = ((valid_h0 >> (gid + 8)) & 1u) != 0u;
                const bool v0_1 = ((valid_h1 >> gid) & 1u) != 0u;
                const bool v1_1 = ((valid_h1 >> (gid + 8)) & 1u) != 0u;

                const float s00_0 = v0_0 ? __fmul_rn(sc0[0], qdown) : -INFINITY;
                const float s01_0 = v0_0 ? __fmul_rn(sc0[1], qdown) : -INFINITY;
                const float s10_0 = v1_0 ? __fmul_rn(sc0[2], qdown) : -INFINITY;
                const float s11_0 = v1_0 ? __fmul_rn(sc0[3], qdown) : -INFINITY;
                const float s00_1 = v0_1 ? __fmul_rn(sc1[0], qdown) : -INFINITY;
                const float s01_1 = v0_1 ? __fmul_rn(sc1[1], qdown) : -INFINITY;
                const float s10_1 = v1_1 ? __fmul_rn(sc1[2], qdown) : -INFINITY;
                const float s11_1 = v1_1 ? __fmul_rn(sc1[3], qdown) : -INFINITY;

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
                const float a0 = (m_old0 == -INFINITY) ? 0.0f : exp2f(m_old0 - m_row0);
                const float a1 = (m_old1 == -INFINITY) ? 0.0f : exp2f(m_old1 - m_row1);

                const float p00_0 = (s00_0 == -INFINITY) ? 0.0f : exp2f(s00_0 - m_row0);
                const float p01_0 = (s01_0 == -INFINITY) ? 0.0f : exp2f(s01_0 - m_row1);
                const float p10_0 = (s10_0 == -INFINITY) ? 0.0f : exp2f(s10_0 - m_row0);
                const float p11_0 = (s11_0 == -INFINITY) ? 0.0f : exp2f(s11_0 - m_row1);
                const float p00_1 = (s00_1 == -INFINITY) ? 0.0f : exp2f(s00_1 - m_row0);
                const float p01_1 = (s01_1 == -INFINITY) ? 0.0f : exp2f(s01_1 - m_row1);
                const float p10_1 = (s10_1 == -INFINITY) ? 0.0f : exp2f(s10_1 - m_row0);
                const float p11_1 = (s11_1 == -INFINITY) ? 0.0f : exp2f(s11_1 - m_row1);

                float sum0, sum1;
                if constexpr (OZAKI) {
                    sum0 = q4v3_upstream_sum32(p00_0, p10_0, p00_1, p10_1, gid, tig);
                    sum1 = q4v3_upstream_sum32(p01_0, p11_0, p01_1, p11_1, gid, tig);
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

                // ---- Step 4: Pre-issue K0_next -> slot 1 BEFORE waiting on V0(s2) & V1(s0). ----
                __syncwarp();  // Ensures all lanes finished reading slot 1 (K1) & S.row before overwrite.
                const bool has_next = (c0 + kV3Chunk) < n;
                uint32_t valid_next = 0u;
                if (has_next) {
                    valid_next = resolve_rows32(c0 + kV3Chunk);
                    issue_q4_half(p.k_q4, ring_base_sm + off1, 0, valid_next & 0xFFFFu);  // Queue: [V0(s2), V1(s0), K0_next(s1)]
                } else {
                    q4v3_cp_commit();  // Queue: [V0(s2), V1(s0), empty]
                }

                // ---- Step 5: Wait for BOTH V0(s2) & V1(s0) while K0_next(s1) streams in. ----
                q4v3_cp_wait<1>();
                __syncwarp();

                const uint8_t* const v0_ptr = ring_base_ptr + off2;
                const uint8_t* const v1_ptr = ring_base_ptr + off0;
                const uint8_t* const v0_sc0 = v0_ptr + gid * kV3RowB;
                const uint8_t* const v0_sc1 = v0_ptr + (gid + 8) * kV3RowB;
                const uint8_t* const v1_sc0 = v1_ptr + gid * kV3RowB;
                const uint8_t* const v1_sc1 = v1_ptr + (gid + 8) * kV3RowB;

#pragma unroll
                for (int b = 0; b < kV3Q4Blks; ++b) {
                    const int boff = b * 18;
                    const float dv0_0 = v0_0 ? q4v3_half_bits_to_f32(*reinterpret_cast<const uint16_t*>(v0_sc0 + boff)) : 0.0f;
                    const float dv1_0 = v1_0 ? q4v3_half_bits_to_f32(*reinterpret_cast<const uint16_t*>(v0_sc1 + boff)) : 0.0f;
                    const float dv0_1 = v0_1 ? q4v3_half_bits_to_f32(*reinterpret_cast<const uint16_t*>(v1_sc0 + boff)) : 0.0f;
                    const float dv1_1 = v1_1 ? q4v3_half_bits_to_f32(*reinterpret_cast<const uint16_t*>(v1_sc1 + boff)) : 0.0f;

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
                        if ((b & 1) == 0) {
                            q4v3_accum_v_half<OZAKI, true>(v0_ptr, boff, gid, tig, dv0_0, dv1_0, vup,
                                                           p00_0, p01_0, p10_0, p11_0, tmp_lo, tmp_hi);
                        } else {
                            q4v3_accum_v_half<OZAKI, false>(v0_ptr, boff, gid, tig, dv0_0, dv1_0, vup,
                                                            p00_0, p01_0, p10_0, p11_0, tmp_lo, tmp_hi);
                        }
                    }
                    if (valid_h1 != 0u) {
                        if ((b & 1) == 0) {
                            q4v3_accum_v_half<OZAKI, true>(v1_ptr, boff, gid, tig, dv0_1, dv1_1, vup,
                                                           p00_1, p01_1, p10_1, p11_1, tmp_lo, tmp_hi);
                        } else {
                            q4v3_accum_v_half<OZAKI, false>(v1_ptr, boff, gid, tig, dv0_1, dv1_1, vup,
                                                            p00_1, p01_1, p10_1, p11_1, tmp_lo, tmp_hi);
                        }
                    }

                    // Single fused FMA per CH=32 chunk — bit-identical to upstream `qsa_prompt_attn.cu:527`!
                    const int dt0 = 2 * b;
                    const int dt1 = 2 * b + 1;
                    acc[dt0][0] = fmaf(acc[dt0][0], a0, __fmul_rn(tmp_lo[0], vdown));
                    acc[dt0][1] = fmaf(acc[dt0][1], a1, __fmul_rn(tmp_lo[1], vdown));
                    acc[dt0][2] = fmaf(acc[dt0][2], a0, __fmul_rn(tmp_lo[2], vdown));
                    acc[dt0][3] = fmaf(acc[dt0][3], a1, __fmul_rn(tmp_lo[3], vdown));
                    acc[dt1][0] = fmaf(acc[dt1][0], a0, __fmul_rn(tmp_hi[0], vdown));
                    acc[dt1][1] = fmaf(acc[dt1][1], a1, __fmul_rn(tmp_hi[1], vdown));
                    acc[dt1][2] = fmaf(acc[dt1][2], a0, __fmul_rn(tmp_hi[2], vdown));
                    acc[dt1][3] = fmaf(acc[dt1][3], a1, __fmul_rn(tmp_hi[3], vdown));
                }

                // ---- Step 6: Done reading V0(s2) & V1(s0): issue K1_next -> s2 and rotate slots. ----
                __syncwarp();
                if (has_next) {
                    issue_q4_half(p.k_q4, ring_base_sm + off2, kV3Half, valid_next >> 16);  // Queue: [K0_next(s1), K1_next(s2)]
                    valid_cur = valid_next;
                    const uint32_t old_off0 = off0;
                    off0 = off1;
                    off1 = off2;
                    off2 = old_off0;
                }
            }

            q4v3_cp_wait<0>();
            __syncwarp();
        }

        // Epilogue: 2 passes x 4 heads staged inside warp-private 6,912 B ring (4 x 260 floats = 4,160 B),
        // exact 8-stage orthonormal FWHT-256 + exact IEEE sigmoid attention gate -> coalesced FP16 o16.
        const float inv0 = (l_sum0 > 0.0f) ? (1.0f / l_sum0) : 0.0f;
        const float inv1 = (l_sum1 > 0.0f) ? (1.0f / l_sum1) : 0.0f;
        float (*ep)[260] = reinterpret_cast<float (*)[260]>(&S.ring[warp][0][0][0]);

        const float* const qf_kvh =
            qf + (static_cast<size_t>(qi) * n_head + static_cast<size_t>(kvh) * kV3G) * (2 * kV3HD) + kV3HD;
        uint16_t* const o16_kvh =
            o16 + static_cast<size_t>(qi) * ld16 + static_cast<size_t>(kvh) * kV3G * kV3HD;

        constexpr float kFwhtScale = ROT_OUT ? (1.0f / 16.0f) : 1.0f;

#pragma unroll 1
        for (int hp = 0; hp < 2; ++hp) {
            const int tig_want_lo = hp * 2;
            const bool mine = (tig == tig_want_lo) || (tig == tig_want_lo + 1);
            if (mine) {
                const int h0 = (tig - tig_want_lo) * 2;
                const int h1 = h0 + 1;
#pragma unroll
                for (int dt = 0; dt < kV3HD / 16; ++dt) {
                    const int d0 = dt * 16 + 2 * gid;
                    const int d1 = d0 + 1;
                    ep[h0][d0] = acc[dt][0] * inv0;
                    ep[h1][d0] = acc[dt][1] * inv1;
                    ep[h0][d1] = acc[dt][2] * inv0;
                    ep[h1][d1] = acc[dt][3] * inv1;
                }
            }
            __syncwarp();

#pragma unroll 1
            for (int hi = 0; hi < 4; ++hi) {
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
                    for (int hs = 32; hs < kV3HD; hs <<= 1) {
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
                const float* const g_row = qf_kvh + static_cast<size_t>(h_abs) * (2 * kV3HD);
                uint16_t* const o_row    = o16_kvh + static_cast<size_t>(h_abs) * kV3HD;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int d = i * 32 + lane;
                    const float gv = __ldg(g_row + d);
                    const float g_sig = 1.0f / (1.0f + expf(-gv));
                    o_row[d] = __half_as_ushort(__float2half_rn(reg[i] * g_sig));
                }
            }
            __syncwarp();
        }
    }
#else
    (void) q; (void) p; (void) ids; (void) steps; (void) n_kv_heads; (void) page_size;
    (void) scale_log2; (void) cap; (void) n_q_chunk; (void) qf; (void) o16; (void) ld16;
    __trap();
#endif
}

int cached_q4_v3_cc(cudaStream_t st) noexcept {
    static std::mutex mu;
    static std::atomic<int> cc_dev[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return 0;
    }
    int c = cc_dev[dev].load(std::memory_order_acquire);
    if (c != 0) return c;
    std::lock_guard<std::mutex> lk(mu);
    c = cc_dev[dev].load(std::memory_order_relaxed);
    if (c != 0) return c;
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) {
        (void) cudaGetLastError();
        return 0;  // fail closed without caching during capture so post-capture init succeeds
    }
    int maj = 0, minr = 0;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
        c = maj * 10 + minr;
        if (c >= 80) {
            auto set_carveout = [](const void* fn) {
                (void) cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                            cudaSharedmemCarveoutMaxShared);
                (void) cudaGetLastError();
            };
            set_carveout(reinterpret_cast<const void*>(qsa_prompt_attn_q4_v3_agx_kernel<true, false>));
            set_carveout(reinterpret_cast<const void*>(qsa_prompt_attn_q4_v3_agx_kernel<true, true>));
            set_carveout(reinterpret_cast<const void*>(qsa_prompt_attn_q4_v3_agx_kernel<false, false>));
            set_carveout(reinterpret_cast<const void*>(qsa_prompt_attn_q4_v3_agx_kernel<false, true>));
        }
    } else {
        (void) cudaGetLastError();
    }
    cc_dev[dev].store(c, std::memory_order_release);
    return c;
}

template <bool ROT_OUT, bool OZAKI>
bool launch_q4_v3(const float* q,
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
    const float scale_log2 = 1.4426950408889634f / sqrtf(static_cast<float>(kV3HD));
    const dim3 grid(static_cast<unsigned>((n_q + kV3Warps - 1) / kV3Warps),
                    static_cast<unsigned>(s.n_head_kv));
    qsa_prompt_attn_q4_v3_agx_kernel<ROT_OUT, OZAKI><<<grid, kV3Threads, 0, st>>>(
        q, pools, ids, steps, static_cast<int>(s.n_head_kv), static_cast<int>(s.page_size),
        scale_log2, static_cast<int>(cap), static_cast<int>(n_q), qf, o16, ld16);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace

bool try_qsa_prompt_attn_q4_v3_agx(const float* q,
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
    if (mode <= 0 || kV3G != 8) return false;
    if (n_q <= 0 || q == nullptr || qf == nullptr || o16 == nullptr || ids == nullptr || steps == nullptr ||
        pools.page_table == nullptr || pools.k_q4 == nullptr || pools.v_q4 == nullptr || cap <= 0 ||
        s.head_dim != kV3HD || s.n_head != static_cast<int64_t>(kV3G) * s.n_head_kv ||
        ld16 < s.n_head * kV3HD || s.page_size <= 0) {
        return false;
    }
    if (strata::kernels::qsa_pools_fp8(pools)) return false;
    if (((reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(pools.k_q4) |
          reinterpret_cast<uintptr_t>(pools.v_q4)) & 15u) != 0u) {
        return false;
    }
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (cached_q4_v3_cc(st) < 80) return false;

    const bool ozaki = (mode == 1 || mode == 3);
    if (rot_out) {
        return ozaki
            ? launch_q4_v3<true, true>(q, pools, ids, steps, cap, s, qf, o16, ld16, n_q, st)
            : launch_q4_v3<true, false>(q, pools, ids, steps, cap, s, qf, o16, ld16, n_q, st);
    }
    return ozaki
        ? launch_q4_v3<false, true>(q, pools, ids, steps, cap, s, qf, o16, ld16, n_q, st)
        : launch_q4_v3<false, false>(q, pools, ids, steps, cap, s, qf, o16, ld16, n_q, st);
}

}  // namespace strata::agx::cuda
